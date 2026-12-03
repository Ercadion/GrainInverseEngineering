"""실측 지상연소시험으로 정방향 보정 + 역설계 검증.

자료: 지상연소시험 사양서(docx) — G03(11g3, 기준 시험) 과 TMS 품질 A 시험 3 개.
**곡선 원자료는 받지 못했고 요약값(P_max·F_max·I·t_b·c*·C_f)만 있다.** 그래서

  ① 정방향 보정: 실제 하드웨어(BATES Ø40/15.5, 노즐목 Ø10.49, ε 8, 챔버 체적,
     밀도비)를 그대로 넣고 연소속도 배율 k 하나만 맞춘다 (`DiffMotor.rate_scale`).
     k 는 **최대압과 연소시간 두 값**의 로그 제곱합을 최소로 — 남는 I·F_max 는
     예측이다.
  ② 역설계 검증: 보정된 모델이 만든 곡선(= 요약값과 맞는 '측정 등가' 곡선)을
     목표로 형상 DB 매칭 → 미세조절을 돌려 BATES 원형 코어(r₀ = 7.75 mm)를
     되찾는지 본다. 그리고 **k 를 보정하지 않은 모델**(k = 1, Nakka 표 그대로)로
     같은 목표를 역설계하면 어떤 형상이 나오고, 그 형상을 실제(보정 모델)로
     태우면 사양에서 얼마나 빗나가는지 잰다.

    PYTHONPATH=. python experiments/static_fire_validation.py [--part fwd|inv|all]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

torch.set_default_dtype(torch.float64)

from gre.library.match import match                                   # noqa: E402
from gre.library.refine import library_search                          # noqa: E402
from gre.optimize.constraints import ManufacturingLimits, ThroatSpec   # noqa: E402
from gre.optimize.forward import DiffMotor, resample                   # noqa: E402
from gre.optimize.loss import LossWeights, Target, Tolerances          # noqa: E402
from gre.optimize.runner import DesignVars, final_report               # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "experiments", "static_fire")

D_THROAT = 10.49            # [mm]
EPS = 8.0                   # Ae/At
R_CORE = 15.5 / 2.0         # BATES 코어 반경 [mm]
GRID = dict(n_grid=121, n_w=200, h_max=5e-3)

#: 사양서의 시험별 값. meas = 실측 요약 (압력은 절대압, TMS 는 ×1.151 보정 후).
TESTS = {
    "G03": dict(L=[198.0], v_ch=299.1, rho=1.8438 * 0.98, cstar_ref=904.0,
                meas=dict(p_max=1.94, f_max=190.0, impulse=356.4, t_b=2.36,
                          c_star=844.2, cf=1.105, k_doc=0.995),
                p_amb=0.1013, note="11g3, 5 kHz, 기준 시험, KNSB+활성탄 0.525 %"),
    "TMS-0531-1931": dict(L=[74.0] * 3, v_ch=289.0, rho=1.8407 * 0.917, cstar_ref=908.0,
                          meas=dict(p_max=1.91, f_max=181.2, impulse=379.8, t_b=2.66,
                                    c_star=878.7, cf=1.080, k_doc=0.790)),
    "TMS-0531-1839": dict(L=[74.0] * 3, v_ch=289.0, rho=1.8407 * 0.917, cstar_ref=908.0,
                          meas=dict(p_max=1.98, f_max=188.9, impulse=372.0, t_b=2.53,
                                    c_star=861.1, cf=1.081, k_doc=0.833)),
    "TMS-0516-1947": dict(L=[74.0] * 3, v_ch=289.0, rho=1.8407 * 0.917, cstar_ref=908.0,
                          meas=dict(p_max=1.98, f_max=198.4, impulse=369.5, t_b=2.58,
                                    c_star=835.3, cf=1.104, k_doc=0.857)),
}


def build_motor(name, k=1.0, cf_eff=0.95, **kw):
    c = TESTS[name]
    m = c["meas"]
    v_prop = sum(np.pi * (20.0 ** 2 - R_CORE ** 2) * L for L in c["L"]) / 1000.0  # [cc]
    return DiffMotor(d_outer=40.0, density=c["rho"], c_star=c["cstar_ref"],
                     c_star_eff=m["c_star"] / c["cstar_ref"],
                     chamber_margin=c["v_ch"] / v_prop, expansion_ratio=EPS,
                     rate_scale=k, cf_eff=cf_eff, **GRID, **kw)


def bates(motor, lengths, at):
    with torch.no_grad():
        t, p, f, d = motor.simulate(torch.tensor(R_CORE), torch.zeros(1), torch.zeros(1),
                                    lengths, torch.tensor(at))
    return t.numpy(), p.numpy(), f.numpy(), d


def metrics(t, p, f):
    """사양서와 같은 정의 — 연소시간 = F > 5 % F_max 구간. cf = I / (A_t ∫P dt)."""
    on = f > 0.05 * f.max()
    idx = np.where(on)[0]
    at = np.pi * (D_THROAT / 2) ** 2
    return dict(p_max=float(p.max()), f_max=float(f.max()),
                impulse=float(np.trapezoid(f, t)),
                t_b=float(t[idx[-1]] - t[idx[0]]),
                cf=float(np.trapezoid(f, t) / (at * np.trapezoid(p, t))))


def fit_k(name, at):
    """ln P_max, ln t_b 오차 제곱합 최소 k — 황금분할."""
    meas = TESTS[name]["meas"]

    def cost(k):
        mt = metrics(*bates(build_motor(name, k), TESTS[name]["L"], at)[:3])
        return (np.log(mt["p_max"] / meas["p_max"]) ** 2
                + np.log(mt["t_b"] / meas["t_b"]) ** 2), mt

    lo, hi = 0.4, 1.2
    g = (np.sqrt(5) - 1) / 2
    a, b = hi - g * (hi - lo), lo + g * (hi - lo)
    fa, fb = cost(a)[0], cost(b)[0]
    for _ in range(22):
        if fa < fb:
            hi, b, fb = b, a, fa
            a = hi - g * (hi - lo)
            fa = cost(a)[0]
        else:
            lo, a, fa = a, b, fb
            b = lo + g * (hi - lo)
            fb = cost(b)[0]
    k = 0.5 * (lo + hi)
    return k, cost(k)[1]


def err(mt, meas):
    return {q: 100.0 * (mt[q] / meas[q] - 1.0)
            for q in ("p_max", "f_max", "impulse", "t_b", "cf")}


def part_forward():
    at = np.pi * (D_THROAT / 2) ** 2
    rows = {}
    for name, c in TESTS.items():
        t0 = time.time()
        raw = metrics(*bates(build_motor(name, 1.0), c["L"], at)[:3])
        k, mt_k = fit_k(name, at)
        # 노즐 효율: 측정 C_f 에 맞춘다 (박리·발산·2상 손실을 한 숫자로)
        cf_eff = 0.95 * c["meas"]["cf"] / mt_k["cf"]
        mt = metrics(*bates(build_motor(name, k, cf_eff), c["L"], at)[:3])
        rows[name] = dict(k=k, k_doc=c["meas"]["k_doc"], cf_eff=cf_eff,
                          cf_model_default=mt_k["cf"], uncal=raw,
                          uncal_err=err(raw, c["meas"]), k_only=mt_k,
                          k_only_err=err(mt_k, c["meas"]), cal=mt,
                          cal_err=err(mt, c["meas"]), s=time.time() - t0)
        print(name, f"k={k:.3f} cf_eff={cf_eff:.3f} (Cf model {mt_k['cf']:.3f})", {q: round(v, 1) for q, v in rows[name]["cal_err"].items()},
              "| k=1:", {q: round(v, 1) for q, v in rows[name]["uncal_err"].items()},
              flush=True)
    # TMS 3 개를 하나의 평균 k 로 — 시험 간 재현성(한 k 로 다른 시험을 예측)
    tms = [n for n in rows if n.startswith("TMS")]
    k_tms = float(np.mean([rows[n]["k"] for n in tms]))
    cf_tms = float(np.mean([rows[n]["cf_eff"] for n in tms]))
    for name in tms:
        # 한 시험을 빼고 나머지 둘의 평균 보정으로 예측 (leave-one-out)
        others = [o for o in tms if o != name]
        k_lo = float(np.mean([rows[o]["k"] for o in others]))
        cf_lo = float(np.mean([rows[o]["cf_eff"] for o in others]))
        mt = metrics(*bates(build_motor(name, k_lo, cf_lo), TESTS[name]["L"], at)[:3])
        rows[name].update(k_loo=k_lo, cf_loo=cf_lo, loo_err=err(mt, TESTS[name]["meas"]))
        print(name, "LOO", round(k_lo, 3), {q: round(v, 1) for q, v in rows[name]["loo_err"].items()})
    # G03 를 TMS 평균 보정으로 예측 (다른 배치·조성·온도로의 외삽)
    mt = metrics(*bates(build_motor("G03", k_tms, cf_tms), TESTS["G03"]["L"], at)[:3])
    rows["G03"].update(k_from_tms=k_tms, cf_from_tms=cf_tms,
                       from_tms_err=err(mt, TESTS["G03"]["meas"]))
    print("G03 from TMS", {q: round(v, 1) for q, v in rows["G03"]["from_tms_err"].items()})
    os.makedirs(OUT, exist_ok=True)
    json.dump(rows, open(os.path.join(OUT, "forward.json"), "w"), indent=1)
    return rows


def _target(motor, lengths, at):
    t, p, f, _ = bates(motor, lengths, at)
    g = torch.linspace(0.0, float(t[-1]), 320)
    tt = torch.as_tensor(t)
    return Target(t=g, f=resample(tt, torch.as_tensor(f), g).detach(),
                  p=resample(tt, torch.as_tensor(p), g).detach())


def _judge(motor, cand_or_best, target, lengths, tol):
    c = cand_or_best
    mk = lambda v: torch.tensor(np.asarray(v, float) if len(np.atleast_1d(v)) else [0.0])
    dv = DesignVars(r0=torch.tensor(float(c["r0"])), a=mk(c["a"]), b=mk(c["b"]),
                    a_throat=torch.tensor(float(c["a_throat"])), lengths=list(lengths))
    rep, _ = final_report(motor, dv, target, ManufacturingLimits(), LossWeights(), tol=tol)
    return dict(in_set=bool(rep["in_set"]), gap=rep["admissibility"]["worst_gap_pp"],
                err=dict(shape=rep["rms_shape_pct"], impulse=rep["I_err_pct"],
                         f_max=rep["F_err_pct"], p_max=rep["P_err_pct"],
                         p_shape=rep.get("P_shape_pct")))


def _best(res):
    b = res["best"]
    return dict(r0=float(b["r0"]), a=list(np.atleast_1d(b["a"])),
                b=list(np.atleast_1d(b["b"])), a_throat=float(b["a_throat"]))


def part_inverse(name, k_cal, iters, tol_x, cf_eff=0.95):
    """보정 k 로 만든 측정 등가 곡선을 목표로 — 보정 모델 vs 무보정 모델 역설계."""
    c = TESTS[name]
    at = np.pi * (D_THROAT / 2) ** 2
    th = ThroatSpec.fixed(D_THROAT)
    tol = Tolerances(shape=tol_x, impulse=tol_x, f_max=tol_x, p_shape=tol_x, p_max=tol_x)
    real = build_motor(name, k_cal, cf_eff)
    target = _target(real, c["L"], at)
    out = dict(test=name, k_cal=k_cal, tol=tol_x, iters=iters)
    for arm, k in (("calibrated", k_cal), ("uncalibrated", 1.0)):
        m = build_motor(name, k, cf_eff)
        t0 = time.time()
        mres = match(target, m, c["L"], th, ManufacturingLimits(), tol, top_k=3)
        top = [dict(label=x.label, r0=x.r0, a=list(x.a), b=list(x.b),
                    qs_gap=x.worst_gap_pp, qs_err=x.errors_pct) for x in mres["candidates"]]
        res = library_search(m, target, ManufacturingLimits(), LossWeights(), tol, c["L"],
                             throat=th, top_k=3, iters=iters, lib=mres["library"])
        best = _best(res)
        # 설계 모델 안에서의 판정, 그리고 그 형상을 **실제(보정) 모터**로 태운 판정
        own = _judge(m, best, target, c["L"], tol)
        actual = _judge(real, best, target, c["L"], tol)
        r = best["r0"]
        amp = float(np.sqrt(np.sum(np.square(best["a"])) + np.sum(np.square(best["b"]))))
        out[arm] = dict(k=k, match_top=top, best=best, r0=r, mode_rms_mm=amp,
                        r0_err_mm=r - R_CORE, judged_in_design_model=own,
                        judged_on_real_motor=actual, iters_total=res["iters_total"],
                        s=time.time() - t0)
        print(name, arm, f"top1={top[0]['label']} r0={r:.2f} (BATES {R_CORE}) "
              f"|modes|={amp:.2f} own_gap={own['gap']:.2f} real_gap={actual['gap']:.2f} "
              f"real_err={ {q: round(v, 1) for q, v in actual['err'].items() if v is not None} }",
              flush=True)
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(os.path.join(OUT, f"inverse_{name}.json"), "w"), indent=1,
              default=float)
    return out


# ═══════════════════════════════════════════ 실측 곡선 (두 번째 자료)
CURVES = {"G03": ("data/static_fire/G03_11g3_clean.csv", "pressure_bar_gauge"),
          # TMS 는 11g3 기준으로 교정한 압력 열(×1.151)을 쓴다 — 사양서 규약
          "TMS-0531-1931": ("data/static_fire/TMS_0531_1931.csv",
                            "pressure_bar_gauge_cal11g3"),
          "TMS-0531-1839": ("data/static_fire/TMS_0531_1839.csv",
                            "pressure_bar_gauge_cal11g3"),
          "TMS-0516-1947": ("data/static_fire/TMS_0516_1947.csv",
                            "pressure_bar_gauge_cal11g3")}
P_AMB = 0.1013


def load_curve(name):
    """실측 곡선 → (t, P_abs[MPa], F[N]). t = 0 은 **지속 점화** 시작.

    G03 는 점화기 첨두(t≈0) 뒤 0.6 s 지연이 있다. 그래서 '처음 5 % 를 넘는 점'이
    아니라 '처음 20 % 를 넘는 점 바로 앞의 5 % 교차'를 시작으로 잡는다. 끝은 마지막
    5 % 교차 — 사양서의 연소시간 정의와 같다.
    """
    path, pcol = CURVES[name]
    a = np.genfromtxt(os.path.join(ROOT, path), delimiter=",", names=True)
    t, f = a["time_s"], a["thrust_N"]
    p = a[pcol] / 10.0 + P_AMB
    fm = f.max()
    i20 = int(np.argmax(f > 0.2 * fm))
    i0 = i20
    while i0 > 0 and f[i0 - 1] > 0.05 * fm:
        i0 -= 1
    i1 = int(np.where(f > 0.05 * fm)[0][-1])
    s = slice(i0, i1 + 1)
    return t[s] - t[i0], p[s], f[s]


def _onset_trim(t, p, f):
    fm = f.max()
    idx = np.where(f > 0.05 * fm)[0]
    s = slice(idx[0], idx[-1] + 1)
    return t[s] - t[idx[0]], p[s], f[s]


def curve_err(tm, pm, fm, tq, pq, fq, n=300):
    """두 곡선(각자 점화 기준으로 정렬)의 차이 — 정규화 시간축 RMS 와 요약값.

    shape_* = 각자 연소시간으로 정규화한 시간축에서, 각자 최대값으로 나눈 곡선의 RMS
    차 [%]. 연소시간·최대값 오차는 따로 본다 — 모양과 크기를 섞지 않는다.
    """
    def norm(t, y):
        u = np.linspace(0, 1, n)
        return np.interp(u, t / t[-1], y / y.max())
    out = dict(shape_P=100 * float(np.sqrt(np.mean((norm(tq, pq) - norm(tm, pm)) ** 2))),
               shape_F=100 * float(np.sqrt(np.mean((norm(tq, fq) - norm(tm, fm)) ** 2))))
    # 절대 시간축 RMS (시간 오차까지 포함) — 측정 최대값으로 정규화
    tg = np.linspace(0, max(tm[-1], tq[-1]), n)
    pi = lambda t, y: np.interp(tg, t, y, right=0.0)
    out["abs_P"] = 100 * float(np.sqrt(np.mean((pi(tq, pq) - pi(tm, pm)) ** 2)) / pm.max())
    out["abs_F"] = 100 * float(np.sqrt(np.mean((pi(tq, fq) - pi(tm, fm)) ** 2)) / fm.max())
    for q, a, b in (("p_max", pq.max(), pm.max()), ("f_max", fq.max(), fm.max()),
                    ("impulse", np.trapezoid(fq, tq), np.trapezoid(fm, tm)),
                    ("t_b", tq[-1], tm[-1])):
        out[q] = 100.0 * (a / b - 1.0)
    return out


def fit_curve(name, at, ks=None):
    """k 를 **곡선 전체**(절대 시간축 압력 RMS)로 맞추고, cf_eff 는 총역적으로."""
    tm, pm, fm = load_curve(name)
    L = TESTS[name]["L"]

    def run(k, cf=0.95):
        t, p, f, _ = bates(build_motor(name, k, cf), L, at)
        return _onset_trim(t, p, f)

    best = None
    for k in (ks if ks is not None else np.arange(0.56, 0.80, 0.01)):
        tq, pq, fq = run(k)
        e = curve_err(tm, pm, fm, tq, pq, fq)
        if best is None or e["abs_P"] < best[1]["abs_P"]:
            best = (float(k), e)
    k = best[0]
    tq, pq, fq = run(k)
    cf = 0.95 * np.trapezoid(fm, tm) / np.trapezoid(fq, tq)
    tq, pq, fq = run(k, cf)
    return dict(k=k, cf_eff=float(cf), err=curve_err(tm, pm, fm, tq, pq, fq),
                model=(tq, pq, fq), meas=(tm, pm, fm))


def measured_target(name, smooth_s=0.015):
    tm, pm, fm = load_curve(name)
    dt = float(np.median(np.diff(tm)))
    w = max(1, int(round(smooth_s / dt)))
    if w > 1:                               # 5 kHz·1 kHz 잡음만 — TMS(85 Hz)는 그대로
        ker = np.ones(w) / w
        pm, fm = np.convolve(pm, ker, "same"), np.convolve(fm, ker, "same")
    g = torch.linspace(0.0, float(tm[-1]), 320)
    tt = torch.as_tensor(tm)
    return Target(t=g, f=resample(tt, torch.as_tensor(fm), g).detach(),
                  p=resample(tt, torch.as_tensor(pm), g).detach())


def inverse_measured(name, arm, iters, tol_x):
    """목표 = **실측 곡선**. arm: 'cal' (곡선 보정 k·cf) | 'raw' (k = 1, cf 0.95)."""
    c = TESTS[name]
    at = np.pi * (D_THROAT / 2) ** 2
    fw = fit_curve(name, at)
    k, cf = (fw["k"], fw["cf_eff"]) if arm == "cal" else (1.0, 0.95)
    m = build_motor(name, k, cf)
    target = measured_target(name)
    th = ThroatSpec.fixed(D_THROAT)
    tol = Tolerances(shape=tol_x, impulse=tol_x, f_max=tol_x, p_shape=tol_x, p_max=tol_x)
    t0 = time.time()
    mres = match(target, m, c["L"], th, ManufacturingLimits(), tol, top_k=3)
    top = [dict(label=x.label, r0=x.r0, a=list(x.a), b=list(x.b), qs_gap=x.worst_gap_pp,
                qs_err=x.errors_pct) for x in mres["candidates"]]
    res = library_search(m, target, ManufacturingLimits(), LossWeights(), tol, c["L"],
                         throat=th, top_k=3, iters=iters, lib=mres["library"])
    best = _best(res)
    judged = _judge(m, best, target, c["L"], tol)
    # 실제 BATES 를 같은 (보정) 모델·같은 판정자로 — 모델 자체의 한계선
    bates_ref = _judge(m, dict(r0=R_CORE, a=[0.0], b=[0.0], a_throat=at), target, c["L"], tol)
    amp = float(np.sqrt(np.sum(np.square(best["a"])) + np.sum(np.square(best["b"]))))
    out = dict(test=name, arm=arm, k=k, cf_eff=cf, tol=tol_x, iters=iters,
               fit_err=fw["err"], match_top=top, best=best, r0=best["r0"],
               r0_err_mm=best["r0"] - R_CORE, mode_rms_mm=amp, judged=judged,
               bates_judged=bates_ref, iters_total=res["iters_total"],
               s=time.time() - t0)
    print(name, arm, f"k={k:.3f} top1={top[0]['label']} r0={best['r0']:.2f} |modes|={amp:.2f}"
          f" gap={judged['gap']:.2f} err={ {q: round(v, 1) for q, v in judged['err'].items() if v is not None} }"
          f" | BATES gap={bates_ref['gap']:.2f}", flush=True)
    os.makedirs(OUT, exist_ok=True)
    tag = "" if abs(tol_x - 0.10) < 1e-9 else f"_tol{round(tol_x * 100)}"
    json.dump(out, open(os.path.join(OUT, f"measured_{name}_{arm}{tag}.json"), "w"), indent=1,
              default=float)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="fwd", choices=["fwd", "inv", "meas"])
    ap.add_argument("--arm", default="cal", choices=["cal", "raw"])
    ap.add_argument("--test", default="G03")
    ap.add_argument("--k", type=float, default=None)
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--tol", type=float, default=0.03)
    a = ap.parse_args()
    if a.part == "fwd":
        part_forward()
    elif a.part == "meas":
        inverse_measured(a.test, a.arm, a.iters, a.tol)
    else:
        fw = json.load(open(os.path.join(OUT, "forward.json")))[a.test]
        part_inverse(a.test, a.k or fw["k"], a.iters, a.tol, fw["cf_eff"])
