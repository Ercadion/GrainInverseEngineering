"""기준 시험 재보정 시나리오 — 시험 전 설계(V2·V3)를 흉내 낸다.

상황: 앞선 시험들에서 점화 전파 T_ig·웹 편차 σ_w·침식 α 를 얻어 두었고, 설계할 그레인과
**같은 배치**로 BATES 기준 시험을 1 회 태워 연소속도 배율 k(와 노즐 효율 η_Cf)만 다시 맞춘다.
그 계수로 목표 시험(곡선은 보정에 안 씀)을 역설계한다.

  * 같은 날(같은 배치로 보이는) 쌍: 1931 ↔ 1839 (2026-05-31)
  * 다른 날 쌍(대조): 1931·1839 → 1947 (2026-05-16), 1947 → 1931·1839
  * 비교: (A) 기준 시험의 시험별 판정 보정 계수를 통째로 옮김,
          (B) T_ig·σ_w·α 는 목표를 뺀 공통 보정(§E), k·η_Cf 만 기준 시험으로 재보정.

    PYTHONPATH=. python experiments/static_fire_reftest.py --part coeffs
    PYTHONPATH=. python experiments/static_fire_reftest.py --part inv --ref TMS-0531-1931 \
        --target TMS-0531-1839 --tol 0.05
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
from scipy.optimize import minimize_scalar

from static_fire_joint import evaluate_params                        # noqa: E402
from static_fire_q1d import ALPHA_SCALE, AT, judge_bates, q1d_motor   # noqa: E402
from static_fire_validation import OUT, R_CORE, TESTS, measured_target  # noqa: E402

PAIRS = [("TMS-0531-1931", "TMS-0531-1839"), ("TMS-0531-1839", "TMS-0531-1931"),
         ("TMS-0531-1931", "TMS-0516-1947"), ("TMS-0531-1839", "TMS-0516-1947"),
         ("TMS-0516-1947", "TMS-0531-1931"), ("TMS-0516-1947", "TMS-0531-1839")]


def _score(e):
    return max(e.values()) + 0.2 * float(np.mean(list(e.values())))


def refit_k(ref, tig, alpha, sigma):
    """기준 시험 ref 에서 k 하나만 판정 지표로 (η_Cf 는 총역적 닫힌 식). 나머지 고정."""
    target = measured_target(ref)
    i_t = float(torch.trapezoid(target.f, target.t))

    def cf_of(k):
        m = q1d_motor(ref, k, tig, alpha, 0.95, sigma)
        with torch.no_grad():
            t, p, f, _ = m.simulate(torch.tensor(R_CORE), torch.zeros(1), torch.zeros(1),
                                    TESTS[ref]["L"], torch.tensor(AT))
        return 0.95 * i_t / float(torch.trapezoid(f, t))

    def obj(k):
        return _score(judge_bates(q1d_motor(ref, k, tig, alpha, cf_of(k), sigma), ref, target))

    r = minimize_scalar(obj, bounds=(0.55, 0.95), method="bounded", options=dict(xatol=2e-3))
    return float(r.x), cf_of(float(r.x)), float(r.fun)


def scenario_params(ref, tgt, variant):
    if variant == "A":
        j = json.load(open(os.path.join(OUT, f"q1d_fit_{ref}.json")))["judge"]
        return dict(k=j["k"], t_ig=j["t_ig"], alpha=j["alpha"], sigma_w=j["sigma_w"],
                    cf_eff=j["cf_eff"])
    f = json.load(open(os.path.join(OUT, f"joint_{tgt}.json")))["fit"]   # 목표 제외 공통
    k, cf, _ = refit_k(ref, f["t_ig"], f["alpha"], f["sigma_w"])
    return dict(k=k, t_ig=f["t_ig"], alpha=f["alpha"], sigma_w=f["sigma_w"], cf_eff=cf)


def part_coeffs():
    rows = []
    for ref, tgt in PAIRS:
        for v in ("A", "B"):
            p = scenario_params(ref, tgt, v)
            x = [p["k"], p["t_ig"], p["alpha"] / ALPHA_SCALE, p["sigma_w"]]
            e = evaluate_params(tgt, x, p["cf_eff"])
            rows.append(dict(ref=ref, target=tgt, variant=v, params=p, spec=e["spec"],
                             worst=e["worst"], abs_P=e["err"]["abs_P"]))
            print(f"{ref} → {tgt} [{v}] k={p['k']:.3f} T_ig={p['t_ig']:.2f} σ={p['sigma_w']:.2f}"
                  f" cf={p['cf_eff']:.3f} | BATES worst {e['worst']:.1f} "
                  f"{ {q: round(w, 1) for q, w in e['spec'].items()} } absP {e['err']['abs_P']:.1f}",
                  flush=True)
    json.dump(rows, open(os.path.join(OUT, "reftest_coeffs.json"), "w"), indent=1, default=float)


def part_inverse(ref, tgt, variant, tol_x, iters=60):
    from static_fire_validation import D_THROAT, _best, _judge
    from gre.library.match import match
    from gre.library.refine import library_search
    from gre.optimize.constraints import ManufacturingLimits, ThroatSpec
    from gre.optimize.loss import LossWeights, Tolerances

    rows = json.load(open(os.path.join(OUT, "reftest_coeffs.json")))
    p = next(r["params"] for r in rows if r["ref"] == ref and r["target"] == tgt
             and r["variant"] == variant)
    m = q1d_motor(tgt, p["k"], p["t_ig"], p["alpha"], p["cf_eff"], p["sigma_w"])
    c = TESTS[tgt]
    target = measured_target(tgt)
    th = ThroatSpec.fixed(D_THROAT)
    tol = Tolerances(shape=tol_x, impulse=tol_x, f_max=tol_x, p_shape=tol_x, p_max=tol_x)
    t0 = time.time()
    mres = match(target, m, c["L"], th, ManufacturingLimits(), tol, top_k=3)
    res = library_search(m, target, ManufacturingLimits(), LossWeights(), tol, c["L"],
                         throat=th, top_k=3, iters=iters, lib=mres["library"])
    best = _best(res)
    judged = _judge(m, best, target, c["L"], tol)
    bates_ref = _judge(m, dict(r0=R_CORE, a=[0.0], b=[0.0], a_throat=AT), target, c["L"], tol)
    amp = float(np.sqrt(np.sum(np.square(best["a"])) + np.sum(np.square(best["b"]))))
    out = dict(ref=ref, target=tgt, variant=variant, params=p, tol=tol_x, best=best,
               r0=best["r0"], mode_rms_mm=amp, judged=judged, bates_judged=bates_ref,
               iters_total=res["iters_total"], s=time.time() - t0)
    print(f"{ref} → {tgt} [{variant}] tol={tol_x} r0={best['r0']:.2f} |modes|={amp:.2f}"
          f" gap={judged['gap']:.2f} | BATES gap={bates_ref['gap']:.2f}"
          f" iters={res['iters_total']} {time.time() - t0:.0f}s", flush=True)
    json.dump(out, open(os.path.join(
        OUT, f"reftest_inv_{ref[-4:]}_to_{tgt[-4:]}_{variant}_tol{round(tol_x * 100)}.json"), "w"),
        indent=1, default=float)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["coeffs", "inv"], default="coeffs")
    ap.add_argument("--ref", default="TMS-0531-1931")
    ap.add_argument("--target", default="TMS-0531-1839")
    ap.add_argument("--variant", default="B")
    ap.add_argument("--tol", type=float, default=0.05)
    a = ap.parse_args()
    if a.part == "coeffs":
        part_coeffs()
    else:
        part_inverse(a.ref, a.target, a.variant, a.tol)
