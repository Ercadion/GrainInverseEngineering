"""점화 전파 + 침식연소(준 1-차원) 모델의 실측 보정과 검증.

모델 (`DiffMotor` 의 `ignition_time`, `erosive_alpha`):
  * 세그먼트를 ~20 mm 축방향 스테이션으로 나누고 스테이션마다 웹을 따로 적분.
  * 점화 전파: 스테이션 s 는 t_s = T_ig · x_s / L 에 점화 (헤드 → 노즐).
  * 침식연소: Lenoir–Robillard, G = 상류 생성 유량 / 포트 면적.

보정 변수: k(연소속도 배율), T_ig, α — 절대 시간축 압력 RMS 최소 (Nelder–Mead).
η_Cf 는 총역적으로. 비교 기준은 k 하나만 맞춘 0-차원 모델.

검증: TMS 3 시험은 같은 배치·같은 형상이다. 한 시험을 빼고 나머지 둘의
**평균 계수**로 그 시험 곡선을 예측한다(leave-one-out). 0-차원 모델도 같은 방식.

    PYTHONPATH=. python experiments/static_fire_q1d.py --part fit --test G03
    PYTHONPATH=. python experiments/static_fire_q1d.py --part loo
    PYTHONPATH=. python experiments/static_fire_q1d.py --part inv --test G03 --tol 0.05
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

from static_fire_validation import (CURVES, D_THROAT, OUT, R_CORE, TESTS,  # noqa: E402
                                    _best, _judge, _onset_trim, bates, build_motor,
                                    curve_err, fit_curve, load_curve, measured_target)
from gre.library.match import match                                   # noqa: E402
from gre.library.refine import library_search                          # noqa: E402
from gre.optimize.constraints import ManufacturingLimits, ThroatSpec   # noqa: E402
from gre.optimize.loss import LossWeights, Tolerances                  # noqa: E402

AT = np.pi * (D_THROAT / 2) ** 2
ALPHA_SCALE = 1e-5          # 최적화 변수 α̂ = α / 이 값 (자릿수 맞춤)


def q1d_motor(name, k, t_ig, alpha, cf=0.95, sigma=0.0):
    return build_motor(name, k, cf, ignition_time=max(t_ig, 0.0),
                       erosive_alpha=max(alpha, 0.0), web_sigma=max(sigma, 0.0))


SPEC_KEYS = (("shape", "rms_shape_pct"), ("impulse", "I_err_pct"), ("f_max", "F_err_pct"),
             ("p_shape", "P_shape_pct"), ("p_max", "P_err_pct"))


def judge_bates(motor, name, target):
    """판정자(`runner.evaluate`)와 **같은 식**으로 실제 BATES 의 사양 오차 5 개 [%]."""
    from gre.optimize.runner import DesignVars, evaluate
    dv = DesignVars(r0=torch.tensor(R_CORE), a=torch.zeros(1), b=torch.zeros(1),
                    a_throat=torch.tensor(AT), lengths=list(TESTS[name]["L"]))
    with torch.no_grad():
        _, rep, _ = evaluate(motor, dv, target, ManufacturingLimits(), LossWeights(),
                             tol=Tolerances())
    return {k: float(rep.get(r) or 0.0) for k, r in SPEC_KEYS}


def fit_judge(name, x0):
    """보정 목적함수 = **판정 지표** — 실제 BATES 의 사양 오차 5 개 중 최악 (+ 평균 0.2).

    η_Cf 는 매 평가마다 총역적이 맞도록 닫힌 식으로 정한다 (F ∝ η_Cf, P 는 무관):
    η_Cf 0.95 로 한 번 태워 총역적 비를 얻고, 그 값으로 판정한다.
    변수: k, T_ig [s], α̂ = α/1e-5, σ_w [mm].
    """
    target = measured_target(name)
    i_t = float(torch.trapezoid(target.f, target.t))
    hist = []

    def run_all(x):
        k, tig, ah, sg = x
        m = q1d_motor(name, k, tig, ah * ALPHA_SCALE, 0.95, sg)
        with torch.no_grad():
            t, p, f, _ = m.simulate(torch.tensor(R_CORE), torch.zeros(1), torch.zeros(1),
                                    TESTS[name]["L"], torch.tensor(AT))
        cf = 0.95 * i_t / float(torch.trapezoid(f, t))
        m = q1d_motor(name, k, tig, ah * ALPHA_SCALE, cf, sg)
        return judge_bates(m, name, target), cf

    def obj(x):
        k, tig, ah, sg = x
        if not (0.3 < k < 1.2 and -0.05 < tig < 1.5 and -0.5 < ah < 50 and -0.2 < sg < 4.0):
            return 1e3
        e, _ = run_all(x)
        v = max(e.values()) + 0.2 * float(np.mean(list(e.values())))
        hist.append((*map(float, x), v))
        return v

    t0 = time.time()
    res = minimize(obj, np.asarray(x0, float), method="Nelder-Mead",
                   options=dict(xatol=2e-3, fatol=0.02, maxfev=140,
                                initial_simplex=np.asarray(x0) + np.array(
                                    [[0, 0, 0, 0], [0.05, 0, 0, 0], [0, 0.2, 0, 0],
                                     [0, 0, 2.0, 0], [0, 0, 0, 0.6]])))
    x = res.x.copy()
    x[1:] = np.maximum(x[1:], 0.0)
    e, cf = run_all(x)
    tm, pm, fm = load_curve(name)
    m = q1d_motor(name, x[0], x[1], x[2] * ALPHA_SCALE, cf, x[3])
    curve = curve_err(tm, pm, fm, *run(m, name))
    return dict(k=float(x[0]), t_ig=float(x[1]), alpha=float(x[2] * ALPHA_SCALE),
                sigma_w=float(x[3]), cf_eff=float(cf), spec=e, worst=max(e.values()),
                err=curve, nfev=len(hist), s=time.time() - t0)


def part_fit_judge(name):
    """(가) 지금까지의 (k, T_ig, α) 보정을 판정 지표로 다시 재고, (나) σ_w 를 더해
    판정 지표로 다시 맞춘다. 같은 판정자라 비교가 공정하다."""
    path = os.path.join(OUT, f"q1d_fit_{name}.json")
    d = json.load(open(path))
    old = d["q1d"]
    target = measured_target(name)
    m_old = q1d_motor(name, old["k"], old["t_ig"], old["alpha"], old["cf_eff"])
    d["q1d_spec"] = judge_bates(m_old, name, target)
    m0 = build_motor(name, d["0d"]["k"], d["0d"]["cf_eff"])
    d["0d_spec"] = judge_bates(m0, name, target)
    new = fit_judge(name, x0=(old["k"], max(old["t_ig"], 0.05),
                              old["alpha"] / ALPHA_SCALE, 0.5))
    d["judge"] = new
    print(name, "0d spec  ", {q: round(v, 1) for q, v in d["0d_spec"].items()})
    print(name, "q1d spec ", {q: round(v, 1) for q, v in d["q1d_spec"].items()})
    print(name, "judge fit", {q: (round(v, 6) if isinstance(v, float) else v)
                              for q, v in new.items() if q not in ("spec", "err")},
          {q: round(v, 1) for q, v in new["spec"].items()},
          "curve absP", round(new["err"]["abs_P"], 1), flush=True)
    json.dump(d, open(path, "w"), indent=1, default=float)


def run(motor, name):
    t, p, f, _ = bates(motor, TESTS[name]["L"], AT)
    return _onset_trim(t, p, f)


def fit_q1d(name, x0=(0.68, 0.2, 1.0)):
    tm, pm, fm = load_curve(name)
    hist = []

    def obj(x):
        k, tig, ah = x
        if not (0.3 < k < 1.2 and -0.05 < tig < 1.5 and -0.5 < ah < 50):
            return 1e3
        tq, pq, fq = run(q1d_motor(name, k, tig, ah * ALPHA_SCALE), name)
        e = curve_err(tm, pm, fm, tq, pq, fq)["abs_P"]
        hist.append((float(k), float(tig), float(ah), e))
        return e

    t0 = time.time()
    res = minimize(obj, np.asarray(x0, float), method="Nelder-Mead",
                   options=dict(xatol=2e-3, fatol=0.02, maxfev=90,
                                initial_simplex=np.asarray(x0) + np.array(
                                    [[0, 0, 0], [0.06, 0, 0], [0, 0.25, 0], [0, 0, 2.0]])))
    k, tig, ah = res.x
    tig, ah = max(tig, 0.0), max(ah, 0.0)
    tq, pq, fq = run(q1d_motor(name, k, tig, ah * ALPHA_SCALE), name)
    cf = 0.95 * np.trapezoid(fm, tm) / np.trapezoid(fq, tq)
    tq, pq, fq = run(q1d_motor(name, k, tig, ah * ALPHA_SCALE, cf), name)
    return dict(k=float(k), t_ig=float(tig), alpha=float(ah * ALPHA_SCALE), cf_eff=float(cf),
                err=curve_err(tm, pm, fm, tq, pq, fq), nfev=len(hist), s=time.time() - t0)


def part_fit(name):
    out = {"test": name}
    f0 = fit_curve(name, AT)
    out["0d"] = dict(k=f0["k"], cf_eff=f0["cf_eff"], err=f0["err"])
    out["q1d"] = fit_q1d(name, x0=(f0["k"], 0.2, 1.0))
    for m in ("0d", "q1d"):
        print(name, m, {q: round(v, 4) if isinstance(v, float) and abs(v) < 1 else v
                        for q, v in out[m].items() if q not in ("err",)},
              {q: round(v, 1) for q, v in out[m]["err"].items()}, flush=True)
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(os.path.join(OUT, f"q1d_fit_{name}.json"), "w"), indent=1, default=float)
    return out


def part_loo():
    tms = [n for n in CURVES if n.startswith("TMS")]
    fits = {n: json.load(open(os.path.join(OUT, f"q1d_fit_{n}.json"))) for n in CURVES}
    rows = {}
    for n in tms:
        others = [o for o in tms if o != n]
        tm, pm, fm = load_curve(n)
        mean = lambda m, q: float(np.mean([fits[o][m][q] for o in others]))
        m0 = build_motor(n, mean("0d", "k"), mean("0d", "cf_eff"))
        e0 = curve_err(tm, pm, fm, *run(m0, n))
        m1 = q1d_motor(n, mean("q1d", "k"), mean("q1d", "t_ig"), mean("q1d", "alpha"),
                       mean("q1d", "cf_eff"))
        e1 = curve_err(tm, pm, fm, *run(m1, n))
        rows[n] = {"0d": e0, "q1d": e1,
                   "params_q1d": {q: mean("q1d", q) for q in ("k", "t_ig", "alpha", "cf_eff")}}
        print(n, "LOO 0d ", {q: round(v, 1) for q, v in e0.items()})
        print(n, "LOO q1d", {q: round(v, 1) for q, v in e1.items()})
    # G03 를 TMS 3 시험 평균으로 (배치·조성·형상 길이가 다른 외삽)
    tm, pm, fm = load_curve("G03")
    mean = lambda m, q: float(np.mean([fits[o][m][q] for o in tms]))
    e0 = curve_err(tm, pm, fm, *run(build_motor("G03", mean("0d", "k"), mean("0d", "cf_eff")), "G03"))
    e1 = curve_err(tm, pm, fm, *run(q1d_motor("G03", mean("q1d", "k"), mean("q1d", "t_ig"),
                                              mean("q1d", "alpha"), mean("q1d", "cf_eff")), "G03"))
    rows["G03_from_TMS"] = {"0d": e0, "q1d": e1}
    print("G03 from TMS 0d ", {q: round(v, 1) for q, v in e0.items()})
    print("G03 from TMS q1d", {q: round(v, 1) for q, v in e1.items()})
    json.dump(rows, open(os.path.join(OUT, "q1d_loo.json"), "w"), indent=1, default=float)


def part_inverse(name, iters, tol_x, which="q1d"):
    """목표 = 실측 곡선, 모델 = 보정된 준 1-차원. 실제 BATES 를 되찾는가.

    which: 'q1d' (압력 RMS 보정, σ_w 없음) | 'judge' (판정 지표 보정 + σ_w)."""
    fit = json.load(open(os.path.join(OUT, f"q1d_fit_{name}.json")))[which]
    m = q1d_motor(name, fit["k"], fit["t_ig"], fit["alpha"], fit["cf_eff"],
                  fit.get("sigma_w", 0.0))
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
    out = dict(test=name, model=which, params=fit, tol=tol_x, iters=iters, match_top=top,
               best=best, r0=best["r0"], mode_rms_mm=amp, judged=judged,
               bates_judged=bates_ref, iters_total=res["iters_total"], s=time.time() - t0)
    print(name, f"{which} tol={tol_x} top1={top[0]['label']} r0={best['r0']:.2f} |modes|={amp:.2f}"
          f" gap={judged['gap']:.2f} err={ {q: round(v, 1) for q, v in judged['err'].items() if v is not None} }"
          f" | BATES gap={bates_ref['gap']:.2f} "
          f"{ {q: round(v, 1) for q, v in bates_ref['err'].items() if v is not None} }", flush=True)
    tag = "" if which == "q1d" else f"_{which}"
    json.dump(out, open(os.path.join(OUT, f"q1d_inverse_{name}_tol{round(tol_x * 100)}{tag}.json"), "w"),
              indent=1, default=float)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["fit", "loo", "inv", "fitj"], default="fit")
    ap.add_argument("--which", choices=["q1d", "judge"], default="q1d")
    ap.add_argument("--test", default="G03")
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--tol", type=float, default=0.05)
    a = ap.parse_args()
    {"fit": lambda: part_fit(a.test), "loo": part_loo, "fitj": lambda: part_fit_judge(a.test),
     "inv": lambda: part_inverse(a.test, a.iters, a.tol, a.which)}[a.part]()
