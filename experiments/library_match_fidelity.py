"""준정상 채점기(서로게이트)의 충실도 — DB 매칭 점수가 ODE 판정을 얼마나 예측하는가.

## 질문

`gre.library.match` 는 후보를 **준정상 정방향**으로 채점해 순위를 매긴다.
그 점수가 실제 판정자(챔버 ODE, `runner.final_report`)와 다르면 순위가
틀리고, 좋은 씨앗을 버리게 된다. 무작위 목표 여러 개에서 직접 잰다.

## 목표 생성

케이스 Ø·세그먼트·노즐목과 포트를 무작위로 뽑아 ODE 정방향으로 곡선을
만든다. 포트는 절반은 DB 족 **안**(격자에 없는 연속 파라미터), 절반은 족
**밖**(무작위 4~5 모드, sin 항 포함 비대칭)이다. 참 형상은 판정에 쓰지 않는다.

## 지표

    |QS − ODE| [%p]      사양별 오차의 절대 차이 (후보 전부)
    Spearman ρ           후보들의 '최대 사양 오차' 순위 상관 (QS vs ODE)
    top-1 통과율          매칭 1 등이 반복 0 으로 ODE 10 % 사양을 통과한 비율
    매칭 시간

    PYTHONPATH=. python experiments/library_match_fidelity.py --n 16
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
from gre.optimize.constraints import ManufacturingLimits, ThroatSpec   # noqa: E402
from gre.optimize.forward import DiffMotor, resample                   # noqa: E402
from gre.optimize.loss import LossWeights, Target, Tolerances          # noqa: E402
from gre.optimize.runner import DesignVars, final_report               # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
KEYS = ("shape", "impulse", "f_max", "p_shape", "p_max")


def _spearman(x, y):
    rx = np.argsort(np.argsort(x))
    ry = np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def random_case(rng, i):
    d = float(rng.choice([40.0, 50.0, 60.0]))
    R = d / 2
    nseg = int(rng.choice([1, 1, 2, 3]))
    L = [float(rng.uniform(1.6, 3.2) * R)] * nseg
    r0 = float(rng.uniform(0.32, 0.55) * R)
    if i % 2 == 0:                                   # 족 안 — 연속 파라미터
        k = int(rng.integers(3, 8))
        a = np.zeros(k)
        a[k - 1] = float(rng.uniform(0.1, 0.5)) * r0
        b = np.zeros(k)
        kind = f"족 안 k={k}"
    else:                                            # 족 밖 — 비대칭 다중 모드
        nm = int(rng.integers(4, 6))
        a = rng.normal(0.0, 0.05 * r0, nm)
        b = rng.normal(0.0, 0.05 * r0, nm)
        a[nm - 1] += 0.12 * r0
        kind = f"족 밖 {nm}-모드"
    # 노즐목: 포트 면적의 일부 — 압력이 대략 2~7 MPa 대역에 들도록
    port = np.pi * r0 ** 2
    at = float(rng.uniform(0.18, 0.32) * port)
    return dict(d=d, L=L, r0=r0, a=a, b=b, at=at, kind=kind)


def evaluate_case(c, top_k=3, n_grid=121):
    m = DiffMotor(d_outer=c["d"], n_grid=n_grid, n_w=200, h_max=10e-3)
    with torch.no_grad():
        t, p, f, _ = m.simulate(torch.tensor(c["r0"]), torch.tensor(c["a"]),
                                torch.tensor(c["b"]), c["L"], torch.tensor(c["at"]))
    g = torch.linspace(0.0, float(t[-1]), 320)
    tg = Target(t=g, f=resample(t, f, g).detach(), p=resample(t, p, g).detach())
    th = ThroatSpec.fixed(2.0 * np.sqrt(c["at"] / np.pi))
    t0 = time.time()
    res = match(tg, m, c["L"], th, ManufacturingLimits(), Tolerances(), top_k=top_k)
    el = time.time() - t0
    rows = []
    for cand in res["candidates"]:
        mk = lambda v: torch.tensor(np.asarray(v, float) if len(np.atleast_1d(v)) else [0.0])
        dv = DesignVars(r0=torch.tensor(cand.r0), a=mk(cand.a), b=mk(cand.b),
                        a_throat=torch.tensor(cand.a_throat), lengths=list(c["L"]))
        rep, _ = final_report(m, dv, tg, ManufacturingLimits(), LossWeights(),
                              tol=Tolerances())
        ode = {"shape": rep["rms_shape_pct"], "impulse": rep["I_err_pct"],
               "f_max": rep["F_err_pct"], "p_shape": rep["P_shape_pct"],
               "p_max": rep["P_err_pct"]}
        rows.append({"label": cand.label, "qs": cand.errors_pct, "ode": ode,
                     "ode_in_set": bool(rep["in_set"]),
                     "ode_spec_ok": bool(rep["admissibility"]["spec_ok"]),
                     "violated": rep["admissibility"]["violated_constraints"]})
    return {"case": {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                     for k, v in c.items()},
            "P_max": float(p.max()), "t_burn": float(t[-1]),
            "match_s": el, "best_qs_gap_pp": res["best_gap_pp"], "rows": rows}


def main(n, seed, top_k):
    torch.set_num_threads(int(os.environ.get("GRE_THREADS", "1")))
    rng = np.random.default_rng(seed)
    recs = []
    lim = ManufacturingLimits()
    for i in range(n):
        # ⚠ 목표 자체가 제작 한계 안이어야 한다. 초판은 이걸 안 봐서 2 세그먼트
        #   Ø60 목표가 장약 650~780 g (한계 400 g) 이 됐고, 매처가 곡선을 맞추는
        #   후보를 **전부 정당하게** 장약 질량으로 걸러 1 등 오차 41~49 % 가 나왔다.
        #   그건 '사전 경고' 가 맞게 동작한 것이지 충실도 측정이 아니다.
        while True:
            c = random_case(rng, i)
            mm = DiffMotor(d_outer=c["d"], n_grid=61)
            with torch.no_grad():
                _, _, v, _ = mm.tables(torch.tensor(c["r0"]), torch.tensor(c["a"]),
                                       torch.tensor(c["b"]), c["L"])
            if float(v[0]) * mm.density / 1000.0 <= 0.9 * lim.mass_max:
                break
        r = evaluate_case(c, top_k=top_k)
        recs.append(r)
        top = r["rows"][0]
        print(f"[{i:2d}] {c['kind']:<12} Ø{c['d']:.0f} ×{len(c['L'])}  P_max {r['P_max']:.2f}"
              f"  매칭 {r['match_s']:.1f}s{' ⚠먼 목표' if r['best_qs_gap_pp'] > 10 else ''}  1등 {top['label']:<34}"
              f" QS 최악 {max(top['qs'].values()):5.2f}%  ODE 최악 {max(top['ode'].values()):5.2f}%"
              f"  {'통과' if top['ode_in_set'] else ('사양통과/제작' + str(top['violated']) if top['ode_spec_ok'] else '불통과')}",
              flush=True)
    diffs = {k: [] for k in KEYS}
    qs_w, ode_w = [], []
    for r in recs:
        for row in r["rows"]:
            for k in KEYS:
                diffs[k].append(abs(row["qs"][k] - row["ode"][k]))
            qs_w.append(max(row["qs"].values()))
            ode_w.append(max(row["ode"].values()))
    summ = {
        "n_targets": n, "n_candidates": len(qs_w),
        "abs_diff_pp": {k: {"mean": float(np.mean(v)), "p90": float(np.percentile(v, 90)),
                            "max": float(np.max(v))} for k, v in diffs.items()},
        "worst_err_abs_diff_pp": {"mean": float(np.mean(np.abs(np.subtract(qs_w, ode_w)))),
                                  "max": float(np.max(np.abs(np.subtract(qs_w, ode_w))))},
        "spearman_worst": _spearman(np.array(qs_w), np.array(ode_w)),
        "top1_in_set": float(np.mean([r["rows"][0]["ode_in_set"] for r in recs])),
        "top1_spec_ok": float(np.mean([r["rows"][0]["ode_spec_ok"] for r in recs])),
        "any_topk_in_set": float(np.mean([any(x["ode_in_set"] for x in r["rows"])
                                          for r in recs])),
        "in_family_top1_in_set": float(np.mean([r["rows"][0]["ode_in_set"]
                                                for i, r in enumerate(recs) if i % 2 == 0])),
        "off_family_top1_in_set": float(np.mean([r["rows"][0]["ode_in_set"]
                                                 for i, r in enumerate(recs) if i % 2 == 1])),
        "match_s_mean": float(np.mean([r["match_s"] for r in recs])),
    }
    print(json.dumps(summ, ensure_ascii=False, indent=1))
    os.makedirs(OUT, exist_ok=True)
    json.dump({"summary": summ, "records": recs},
              open(os.path.join(OUT, "library_match_fidelity.json"), "w"),
              ensure_ascii=False, indent=1, default=float)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--top-k", type=int, default=3)
    a = ap.parse_args()
    main(a.n, a.seed, a.top_k)
