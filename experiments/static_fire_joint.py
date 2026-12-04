"""공통 계수 예측 검증 — TMS 3 시험(같은 배치·조성·형상)을 **한 계수 세트**로.

지금까지(§D)는 시험마다 (k, T_ig, α, σ_w, η_Cf) 를 따로 판정 지표로 맞췄다. 그 계수는
그 시험을 '설명'할 뿐이고, 다른 시험을 '예측'하는지는 따로 봐야 한다.

  * joint  : 학습 시험들에 **공통** (k, T_ig, α̂, σ_w) 하나, η_Cf 도 공통
             (= 학습 시험마다 총역적으로 닫힌 식으로 구한 값의 평균).
             목적 = 학습 시험별 [max(사양 오차) + 0.2·평균] 의 평균.
  * LOO    : TMS 둘로 joint 보정 → 남은 하나를 **재보정 없이** 예측.
             판정 지표(실제 BATES 사양 오차 5 개)와 곡선 오차(절대 시간축 압력 RMS).
  * 비교   : (a) 시험별 보정(표본 내, 상한), (b) 시험별 판정 보정 계수의 평균으로 예측,
             (c) 0-차원(k, η_Cf) 평균으로 예측.
  * all3   : TMS 3 시험 공통 보정 — 표본 내 비용(시험별 보정 대비 얼마나 잃나) +
             다른 배치 G03 외삽.

    PYTHONPATH=. python experiments/static_fire_joint.py --part fit --hold TMS-0531-1931
    PYTHONPATH=. python experiments/static_fire_joint.py --part fit --hold none
    PYTHONPATH=. python experiments/static_fire_joint.py --part report
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from scipy.optimize import minimize

from static_fire_q1d import (ALPHA_SCALE, AT, judge_bates, q1d_motor, run)  # noqa: E402
from static_fire_validation import (CURVES, OUT, R_CORE, TESTS, build_motor,  # noqa: E402
                                    curve_err, load_curve, measured_target)

TMS = [n for n in CURVES if n.startswith("TMS")]


def _score(e):
    return max(e.values()) + 0.2 * float(np.mean(list(e.values())))


def _cf_closed(name, x, target):
    """η_Cf 0.95 로 태워 총역적 비로 이 시험의 η_Cf (닫힌 식)."""
    k, tig, ah, sg = x
    m = q1d_motor(name, k, tig, ah * ALPHA_SCALE, 0.95, sg)
    with torch.no_grad():
        t, p, f, _ = m.simulate(torch.tensor(R_CORE), torch.zeros(1), torch.zeros(1),
                                TESTS[name]["L"], torch.tensor(AT))
    return 0.95 * float(torch.trapezoid(target.f, target.t)) / float(torch.trapezoid(f, t))


def evaluate_params(name, x, cf):
    """계수 (k, T_ig, α̂, σ_w) 와 η_Cf 를 **고정**해 시험 name 을 판정·곡선 비교."""
    k, tig, ah, sg = x
    target = measured_target(name)
    m = q1d_motor(name, k, tig, ah * ALPHA_SCALE, cf, sg)
    spec = judge_bates(m, name, target)
    tm, pm, fm = load_curve(name)
    return dict(spec=spec, worst=max(spec.values()), score=_score(spec),
                err=curve_err(tm, pm, fm, *run(m, name)))


def fit_joint(names, x0):
    targets = {n: measured_target(n) for n in names}
    hist = []

    def parts(x):
        cfs = {n: _cf_closed(n, x, targets[n]) for n in names}
        cf = float(np.mean(list(cfs.values())))
        k, tig, ah, sg = x
        specs = {n: judge_bates(q1d_motor(n, k, tig, ah * ALPHA_SCALE, cf, sg), n, targets[n])
                 for n in names}
        return specs, cf, cfs

    def obj(x):
        k, tig, ah, sg = x
        if not (0.3 < k < 1.2 and -0.05 < tig < 1.5 and -0.5 < ah < 50 and -0.2 < sg < 4.0):
            return 1e3
        x = np.array([k, max(tig, 0.0), max(ah, 0.0), max(sg, 0.0)])
        specs, _, _ = parts(x)
        v = float(np.mean([_score(e) for e in specs.values()]))
        hist.append((*map(float, x), v))
        if len(hist) % 10 == 0:
            print(f"  [{len(hist)}] x={np.round(x, 4)} obj={v:.2f}", flush=True)
        return v

    t0 = time.time()
    res = minimize(obj, np.asarray(x0, float), method="Nelder-Mead",
                   options=dict(xatol=2e-3, fatol=0.02, maxfev=140,
                                initial_simplex=np.asarray(x0) + np.array(
                                    [[0, 0, 0, 0], [0.05, 0, 0, 0], [0, 0.2, 0, 0],
                                     [0, 0, 2.0, 0], [0, 0, 0, 0.6]])))
    x = res.x.copy()
    x[1:] = np.maximum(x[1:], 0.0)
    specs, cf, cfs = parts(x)
    return dict(train=names, k=float(x[0]), t_ig=float(x[1]), alpha=float(x[2] * ALPHA_SCALE),
                sigma_w=float(x[3]), cf_eff=cf, cf_per_test=cfs, x=[float(v) for v in x],
                train_spec=specs, obj=float(res.fun), nfev=len(hist), s=time.time() - t0)


def per_test(name):
    return json.load(open(os.path.join(OUT, f"q1d_fit_{name}.json")))


def part_fit(hold):
    names = [n for n in TMS if n != hold]
    # 시작점: 학습 시험들의 시험별 판정 보정 계수 평균
    js = [per_test(n)["judge"] for n in names]
    x0 = (np.mean([j["k"] for j in js]), np.mean([j["t_ig"] for j in js]),
          max(np.mean([j["alpha"] for j in js]) / ALPHA_SCALE, 0.3),
          np.mean([j["sigma_w"] for j in js]))
    print("joint fit on", names, "x0", np.round(x0, 4), flush=True)
    fit = fit_joint(names, x0)
    out = dict(fit=fit)
    x, cf = fit["x"], fit["cf_eff"]
    preds = [hold] if hold in TMS else ["G03"]
    for n in preds:
        out[f"pred_{n}"] = evaluate_params(n, x, cf)
    # 학습 시험에 대한 곡선 오차도 (표본 내)
    out["train_eval"] = {n: evaluate_params(n, x, cf) for n in names}
    tag = hold if hold in TMS else "all3"
    json.dump(out, open(os.path.join(OUT, f"joint_{tag}.json"), "w"), indent=1, default=float)
    print("joint", {q: round(fit[q], 4) for q in ("k", "t_ig", "alpha", "sigma_w", "cf_eff", "obj")},
          f"{fit['s']:.0f}s", flush=True)
    for n in preds:
        p = out[f"pred_{n}"]
        print("PRED", n, "worst", round(p["worst"], 2),
              {q: round(v, 1) for q, v in p["spec"].items()}, "absP", round(p["err"]["abs_P"], 1))


def part_baselines():
    """재보정 없이 남은 시험을 예측하는 단순 기준선 둘 + 시험별 보정(상한)."""
    rows = {}
    for hold in TMS + ["G03"]:
        others = [n for n in TMS if n != hold]
        js = [per_test(n)["judge"] for n in others]
        x = [float(np.mean([j["k"] for j in js])), float(np.mean([j["t_ig"] for j in js])),
             float(np.mean([j["alpha"] for j in js])) / ALPHA_SCALE,
             float(np.mean([j["sigma_w"] for j in js]))]
        cf = float(np.mean([j["cf_eff"] for j in js]))
        mean_judge = evaluate_params(hold, x, cf)
        z = [per_test(n)["0d"] for n in others]
        target = measured_target(hold)
        m0 = build_motor(hold, float(np.mean([d["k"] for d in z])),
                         float(np.mean([d["cf_eff"] for d in z])))
        s0 = judge_bates(m0, hold, target)
        tm, pm, fm = load_curve(hold)
        zero = dict(spec=s0, worst=max(s0.values()), err=curve_err(tm, pm, fm, *run(m0, hold)))
        own = per_test(hold)["judge"]
        rows[hold] = dict(mean_judge=mean_judge, mean_0d=zero,
                          own=dict(spec=own["spec"], worst=own["worst"], err=own["err"]))
        print(hold, "own", round(own["worst"], 1), "| mean-of-fits", round(mean_judge["worst"], 1),
              "absP", round(mean_judge["err"]["abs_P"], 1), "| 0d mean", round(zero["worst"], 1),
              "absP", round(zero["err"]["abs_P"], 1), flush=True)
    json.dump(rows, open(os.path.join(OUT, "joint_baselines.json"), "w"), indent=1, default=float)


def part_report():
    base = json.load(open(os.path.join(OUT, "joint_baselines.json")))
    print(f"{'held-out':16s} {'own fit':>8s} {'0d mean':>8s} {'mean fits':>10s} {'joint':>8s}"
          f" | absP: {'own':>5s} {'0d':>5s} {'mean':>5s} {'joint':>5s}")
    for n in TMS + ["G03"]:
        tag = n if n in TMS else "all3"
        path = os.path.join(OUT, f"joint_{tag}.json")
        j = json.load(open(path))[f"pred_{n}"] if os.path.exists(path) else None
        b = base[n]
        jw = f"{j['worst']:8.1f}" if j else f"{'-':>8s}"
        ja = f"{j['err']['abs_P']:5.1f}" if j else f"{'-':>5s}"
        print(f"{n:16s} {b['own']['worst']:8.1f} {b['mean_0d']['worst']:8.1f} "
              f"{b['mean_judge']['worst']:10.1f} {jw} | {b['own']['err']['abs_P']:5.1f} "
              f"{b['mean_0d']['err']['abs_P']:5.1f} {b['mean_judge']['err']['abs_P']:5.1f} {ja}")


def part_inverse(name, tol_x, iters=60):
    """**예측 계수**(남긴 시험 제외 공통 보정)로 남긴 시험의 실측 곡선을 역설계.

    시험 전 설계(V2·V3)와 같은 조건: 그 시험의 곡선으로 계수를 맞추지 않았다.
    G03 는 TMS 3 개 공통 계수(다른 배치 외삽)."""
    from static_fire_validation import D_THROAT, _best, _judge
    from gre.library.match import match
    from gre.library.refine import library_search
    from gre.optimize.constraints import ManufacturingLimits, ThroatSpec
    from gre.optimize.loss import LossWeights, Tolerances

    tag = name if name in TMS else "all3"
    fit = json.load(open(os.path.join(OUT, f"joint_{tag}.json")))["fit"]
    m = q1d_motor(name, fit["k"], fit["t_ig"], fit["alpha"], fit["cf_eff"], fit["sigma_w"])
    c = TESTS[name]
    target = measured_target(name)
    th = ThroatSpec.fixed(D_THROAT)
    tol = Tolerances(shape=tol_x, impulse=tol_x, f_max=tol_x, p_shape=tol_x, p_max=tol_x)
    t0 = time.time()
    mres = match(target, m, c["L"], th, ManufacturingLimits(), tol, top_k=3)
    top = [dict(label=x.label, r0=x.r0, qs_gap=x.worst_gap_pp) for x in mres["candidates"]]
    res = library_search(m, target, ManufacturingLimits(), LossWeights(), tol, c["L"],
                         throat=th, top_k=3, iters=iters, lib=mres["library"])
    best = _best(res)
    judged = _judge(m, best, target, c["L"], tol)
    bates_ref = _judge(m, dict(r0=R_CORE, a=[0.0], b=[0.0], a_throat=AT), target, c["L"], tol)
    amp = float(np.sqrt(np.sum(np.square(best["a"])) + np.sum(np.square(best["b"]))))
    out = dict(test=name, coeffs_from=fit["train"], params={q: fit[q] for q in
               ("k", "t_ig", "alpha", "sigma_w", "cf_eff")}, tol=tol_x, iters=iters,
               match_top=top, best=best, r0=best["r0"], mode_rms_mm=amp, judged=judged,
               bates_judged=bates_ref, iters_total=res["iters_total"], s=time.time() - t0)
    print(name, f"tol={tol_x} top1={top[0]['label']} r0={best['r0']:.2f} |modes|={amp:.2f}"
          f" gap={judged['gap']:.2f} err={ {q: round(v, 1) for q, v in judged['err'].items() if v is not None} }"
          f" | BATES gap={bates_ref['gap']:.2f} iters={res['iters_total']} {time.time() - t0:.0f}s",
          flush=True)
    json.dump(out, open(os.path.join(OUT, f"joint_inverse_{name}_tol{round(tol_x * 100)}.json"), "w"),
              indent=1, default=float)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["fit", "base", "report", "inv"], default="fit")
    ap.add_argument("--hold", default="none")
    ap.add_argument("--test", default="TMS-0531-1931")
    ap.add_argument("--tol", type=float, default=0.10)
    a = ap.parse_args()
    {"fit": lambda: part_fit(a.hold), "base": part_baselines, "report": part_report,
     "inv": lambda: part_inverse(a.test, a.tol)}[a.part]()
