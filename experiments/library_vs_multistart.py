"""라이브러리 씨앗 vs 독립 다중출발 — **같은 총예산, 같은 씨앗 수**.

## 질문

DB 매칭으로 고른 씨앗(`gre.library.refine.library_search`)이 무작위 씨앗
(`runner.solution_family` 와 같은 생성 규칙)보다 실제로 낫는가.

## 공정 비교의 조건

  * 총예산 `B` 반복을 **씨앗 3 개가 나눠 쓴다** (씨앗당 `B/3`). 두 팔 모두 같다.
  * 쓴 반복은 **모든 씨앗**을 센다. 집합에 들어가면 그 씨앗은 멈춘다(`stop_in_set`).
  * 라이브러리 팔의 매칭 시간(준정상 채점 ~2 s)은 벽시계에 포함한다.
  * 판정은 두 팔 모두 같은 ODE 판정(`final_report → admissibility`)이다.
  * 같은 모터·격자·허용치. 노즐목은 고정 입력.

## 지표

    pass         어느 씨앗이든 허용 집합에 들어갔는가
    first_pass   첫 합격까지 쓴 누적 반복 (씨앗 순서대로) — 작을수록 좋다
    n_pass       합격 씨앗 수 / 3
    best_gap     집합까지 최소 거리 [%p] (합격이면 0)
    match_only   **반복 0** — 매칭 1 등을 ODE 로 판정만 했을 때 (10 % 기본 허용치와
                 실험 허용치 둘 다)

## 쓰는 법

    PYTHONPATH=. python experiments/library_vs_multistart.py --case T1 --budget 90 --tol 0.03
    (케이스마다 별도 프로세스로 돌리고 결과 JSON 을 experiments/out/ 에 쓴다)
    PYTHONPATH=. python experiments/library_vs_multistart.py --summarize
"""
from __future__ import annotations

import argparse
import glob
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
from gre.optimize.runner import (DesignVars, final_report, optimize,   # noqa: E402
                                 seed_design)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "experiments", "out")
GRID = dict(n_grid=121, n_w=200, h_max=10e-3)


def _csv_target(path):
    rows = [ln for ln in open(path, encoding="utf-8")
            if ln.strip() and not ln.lstrip().startswith("#")]
    data = []
    for ln in rows:
        try:
            data.append([float(x) for x in ln.replace("\t", ",").split(",")[:3]])
        except ValueError:
            continue                                          # 헤더 줄
    a = np.asarray(data)
    return a[:, 0], a[:, 2], a[:, 1]                          # t, P, F


def _forward_target(motor, r0, a, b, at, lengths):
    with torch.no_grad():
        t, p, f, _ = motor.simulate(torch.tensor(float(r0)), torch.tensor(a),
                                    torch.tensor(b), lengths, torch.tensor(float(at)))
    return t.numpy(), p.numpy(), f.numpy()


#: 목표 4 종. **참 설계는 판정에 쓰지 않는다** — 곡선을 만드는 데만 쓴다.
CASES = {
    "T1": dict(desc="6-로브 깊음 (왕복 검증 표준, 족 안)", d=60.0, L=[95.0],
               gen=(14.0, [0, 0, 0, 0, 0, 7.0], [0] * 6), at=90.0),
    "T2": dict(desc="예시 1 — 3-로브 Ø60×90 (CSV)", d=60.0, L=[90.0],
               csv="data/example_target_3lobe.csv", d_throat=6.20),
    "T3": dict(desc="예시 2 — 3-로브 Ø44×74×3 세그먼트 (CSV)", d=44.0,
               L=[74.0, 74.0, 74.0], csv="data/example_target_D44_3seg74.csv",
               d_throat=10.5),
    "T4": dict(desc="비대칭 5-모드 (족 밖)", d=60.0, L=[95.0],
               gen=(12.0, [0.6, -0.9, 1.4, 0.5, 1.0], [0.3, 0.5, -0.6, 0.8, -0.4]),
               at=80.0),
}


def build_case(name):
    c = CASES[name]
    motor = DiffMotor(d_outer=c["d"], **GRID)
    if "csv" in c:
        t, p, f = _csv_target(os.path.join(ROOT, c["csv"]))
        th = ThroatSpec.fixed(c["d_throat"])
    else:
        r0, a, b = c["gen"]
        t, p, f = _forward_target(motor, r0, a, b, c["at"], c["L"])
        th = ThroatSpec.fixed(2.0 * np.sqrt(c["at"] / np.pi))
    g = torch.linspace(0.0, float(t[-1]), 320)
    tt = torch.as_tensor(t)
    target = Target(t=g, f=resample(tt, torch.as_tensor(f), g).detach(),
                    p=resample(tt, torch.as_tensor(p), g).detach())
    return motor, target, th, c


def _tol(x):
    return Tolerances(shape=x, impulse=x, f_max=x, p_shape=x, p_max=x)


def match_only(motor, target, th, lengths, tol):
    """반복 0 — 매칭 1 등을 그대로 ODE 로 판정."""
    t0 = time.time()
    res = match(target, motor, lengths, th, ManufacturingLimits(), tol, top_k=3)
    el = time.time() - t0
    out = []
    for c in res["candidates"]:
        mk = lambda v: torch.tensor(np.asarray(v, float) if len(np.atleast_1d(v)) else [0.0])
        dv = DesignVars(r0=torch.tensor(c.r0), a=mk(c.a), b=mk(c.b),
                        a_throat=torch.tensor(c.a_throat), lengths=list(lengths))
        rep, _ = final_report(motor, dv, target, ManufacturingLimits(), LossWeights(),
                              tol=tol)
        out.append({"label": c.label, "qs_gap_pp": c.worst_gap_pp,
                    "ode_gap_pp": rep["admissibility"]["worst_gap_pp"],
                    "ode_in_set": bool(rep["in_set"]),
                    "qs_err": c.errors_pct,
                    "ode_err": {"shape": rep["rms_shape_pct"], "impulse": rep["I_err_pct"],
                                "f_max": rep["F_err_pct"],
                                "p_shape": rep.get("P_shape_pct"),
                                "p_max": rep["P_err_pct"]}})
    return {"match_s": el, "top": out}


def arm_multistart(motor, target, th, lengths, tol, budget, n_seeds=3):
    """`solution_family` 와 같은 씨앗 생성 규칙 — r₀ 는 케이스 반경에 비례해 옮긴다."""
    R = motor.ds.r_outer
    rng = np.random.default_rng(0)
    per = budget // n_seeds
    runs, cum, first = [], 0, None
    t0 = time.time()
    for s in range(n_seeds):
        # solution_family 의 r0_range (9, 14) 는 R=30 기준 — 케이스에 맞춰 비례
        dv = seed_design(r0=float(rng.uniform(9.0, 14.0)) * R / 30.0, n_modes=4,
                         lengths=lengths, seed_amplitude=0.4, seed=s, throat=th)
        dv, hist = optimize(motor, dv, target, ManufacturingLimits(), LossWeights(),
                            iters=per, verbose=False, tol=tol, throat=th)
        u = int(hist[-1].get("stop_iter", per - 1)) + 1
        cum += u
        rep, _ = final_report(motor, dv, target, ManufacturingLimits(), LossWeights(),
                              tol=tol)
        if rep["in_set"] and first is None:
            first = cum
        runs.append({"seed": s, "iters_used": u, "in_set": bool(rep["in_set"]),
                     "worst_gap_pp": rep["admissibility"]["worst_gap_pp"],
                     "complexity": rep["complexity"],
                     "violated": rep["admissibility"]["violated_constraints"]})
        print(f"   [MS] 씨앗 {s}: {u}/{per}  {'합격' if rep['in_set'] else '부족 %.2f %%p' % rep['admissibility']['worst_gap_pp']}",
              flush=True)
    return {"runs": runs, "iters_total": cum, "first_pass": first,
            "pass": first is not None, "n_pass": sum(r["in_set"] for r in runs),
            "best_gap_pp": min(r["worst_gap_pp"] if not r["in_set"] else 0.0 for r in runs),
            "elapsed_s": time.time() - t0}


def arm_library(motor, target, th, lengths, tol, budget, staged=True):
    res = library_search(motor, target, ManufacturingLimits(), LossWeights(), tol,
                         lengths, throat=th, top_k=3, iters=budget, staged=staged,
                         verbose=True)
    runs = [{"seed": r["seed"], "label": r["seed_label"], "iters_used": r["iters_used"],
             "in_set": bool(r["in_set"]), "stage_passed": r["stage_passed"],
             "worst_gap_pp": r["admissibility"]["worst_gap_pp"],
             "complexity": r["complexity"], "stages": r["stages"],
             "r0": r["r0"], "a": r["a"].tolist(), "b": r["b"].tolist(),
             "shape_note": r.get("shape_note"),
             "violated": r["admissibility"]["violated_constraints"]}
            for r in res["family"]]
    return {"runs": runs, "iters_total": res["iters_total"],
            "first_pass": res["first_pass_iters"], "pass": bool(res["accepted"]),
            "n_pass": len(res["accepted"]),
            "best_gap_pp": min(r["worst_gap_pp"] if not r["in_set"] else 0.0 for r in runs),
            "match_s": res["match_s"], "elapsed_s": res["elapsed_s"]}


def run_case(name, budget, tol_x, arms, tag=""):
    torch.set_num_threads(1)
    motor, target, th, c = build_case(name)
    tol = _tol(tol_x)
    print(f"== {name}: {c['desc']}  (예산 {budget}, 허용 {100 * tol_x:.0f} %)", flush=True)
    rec = {"case": name, "desc": c["desc"], "budget": budget, "tol": tol_x, "tag": tag,
           "throat": th.describe(), "d_outer": c["d"], "lengths": c["L"]}
    rec["match_only_default"] = match_only(motor, target, th, c["L"], Tolerances())
    rec["match_only_tol"] = match_only(motor, target, th, c["L"], tol)
    print(f"   매칭만 (10 %): 1 등 ODE {'합격' if rec['match_only_default']['top'][0]['ode_in_set'] else '부족'}"
          f" / ({100 * tol_x:.0f} %): {'합격' if rec['match_only_tol']['top'][0]['ode_in_set'] else '부족'}",
          flush=True)
    if "lib" in arms:
        rec["library"] = arm_library(motor, target, th, c["L"], tol, budget)
    if "ms" in arms:
        rec["multistart"] = arm_multistart(motor, target, th, c["L"], tol, budget)
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"libvms_{name}_b{budget}_t{round(100 * tol_x, 1):g}"
                             f"{'_' + tag if tag else ''}.json")
    json.dump(rec, open(path, "w"), ensure_ascii=False, indent=1, default=float)
    print(f"저장: {path}")
    return rec


def summarize():
    rows = []
    for p in sorted(glob.glob(os.path.join(OUT, "libvms_*.json"))):
        r = json.load(open(p))
        mo = r["match_only_default"]["top"][0]
        mt = r["match_only_tol"]["top"][0]
        line = (f"| {r['case']}{' (' + r['tag'] + ')' if r.get('tag') else ''} | {r['desc']} | "
                f"{100 * r['tol']:g} % | {r['budget']} | "
                f"{'O' if mo['ode_in_set'] else 'X'} ({mo['ode_gap_pp']:.2f}) | "
                f"{'O' if mt['ode_in_set'] else 'X'} ({mt['ode_gap_pp']:.2f}) |")
        for arm in ("library", "multistart"):
            a = r.get(arm)
            if a is None:
                line += " — |"
                continue
            line += (f" {'O' if a['pass'] else 'X'} {a['n_pass']}/3 · "
                     f"{a['first_pass'] if a['first_pass'] else '—'} · "
                     f"{a['best_gap_pp']:.2f} · {a['elapsed_s']:.0f}s |")
        rows.append(line)
    head = ("| 케이스 | 목표 | 허용 | 예산 | 매칭만 10 % (ODE 초과 %p) | 매칭만 실험허용 | "
            "라이브러리 (합격 · 합격수 · 첫합격 반복 · 최소초과 %p · 시간) | "
            "독립 다중출발 (같은 항목) |\n|---|---|---|---|---|---|---|---|")
    print(head)
    print("\n".join(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=list(CASES))
    ap.add_argument("--budget", type=int, default=90)
    ap.add_argument("--tol", type=float, default=0.03)
    ap.add_argument("--arms", default="lib,ms")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    if a.summarize:
        summarize()
    else:
        run_case(a.case, a.budget, a.tol, a.arms.split(","), a.tag)
