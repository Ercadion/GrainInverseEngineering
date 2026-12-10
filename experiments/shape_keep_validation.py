"""형상 유지 미세조절(단계 O → A, 자유 형상 끔) 검증.

이전 결과(단계 A → B, B 는 모든 모드)와 같은 조건으로 다시 돌린다.

    --part synth --case T1 --tol 0.03   합성 목표 (library_vs_multistart 의 CASES)
    --part fire  --test G03             실측 4 회: 판정 보정 계수 5 % / 예측 계수 10·15 %
    --part time                         단독 실행 소요 시간 (다른 프로세스 없이)
    --part report                       표

이전 파일을 덮어쓰지 않도록 실측 결과는 experiments/static_fire/shape_keep/ 에 쓴다.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np
import torch

torch.set_default_dtype(torch.float64)

SF = os.path.join(HERE, "static_fire")
KEEP = os.path.join(SF, "shape_keep")
RUNS = os.path.join(HERE, "library_runs")
TESTS4 = ["G03", "TMS-0531-1931", "TMS-0531-1839", "TMS-0516-1947"]


def part_synth(case, tol, sub="shape_keep"):
    import library_vs_multistart as lv
    lv.OUT = os.path.join(SF, sub, "synth")
    lv.run_case(case, 90, tol, ["lib"], tag="keep")


def _limit_mass(mass):
    """실험 스크립트가 함수 안에서 `ManufacturingLimits()` 를 새로 만들므로 기본 장약
    한계를 바꾼 하위 클래스를 모듈에 끼워 넣는다."""
    if mass is None:
        return
    from dataclasses import dataclass
    import gre.optimize.constraints as C
    base = C.ManufacturingLimits

    @dataclass
    class _ML(base):
        mass_max: float = float(mass)
    C.ManufacturingLimits = _ML


def part_fire(name, sub="shape_keep", mass=None):
    """sub: 결과 폴더 (static_fire/<sub>). mass: 장약 질량 한계 [g] (None = 기본 400)."""
    global KEEP
    KEEP = os.path.join(SF, sub)
    _limit_mass(mass)
    torch.set_num_threads(1)
    os.makedirs(KEEP, exist_ok=True)
    for f in [f"q1d_fit_{name}.json"] + glob.glob(os.path.join(SF, "joint_*.json")):
        f = os.path.basename(f)
        if f.startswith("joint_inverse") or f.startswith("joint_baselines"):
            continue
        shutil.copy(os.path.join(SF, f), os.path.join(KEEP, f))
    import static_fire_q1d as q
    import static_fire_joint as j
    q.OUT = KEEP
    j.OUT = KEEP
    q.part_inverse(name, 60, 0.05, which="judge")
    for tx in (0.10, 0.15):
        j.part_inverse(name, tx)


def part_time():
    """제품 기본값(허용 10 %, 예산 90)과 3 %에서 매칭·미세조절 소요 시간. 단독 실행."""
    import library_vs_multistart as lv
    from gre.library.refine import library_search
    from gre.optimize.constraints import ManufacturingLimits
    from gre.optimize.loss import LossWeights
    torch.set_num_threads(4)
    rows = []
    for case in ("T1", "T2", "T3", "T4"):
        motor, target, th, c = lv.build_case(case)
        for tx in (0.10, 0.03):
            t0 = time.time()
            res = library_search(motor, target, ManufacturingLimits(), LossWeights(),
                                 lv._tol(tx), c["L"], throat=th, top_k=3, iters=90,
                                 stop_on_first=True, verbose=False)
            b = res["best"]
            rows.append(dict(case=case, tol=tx, match_s=res["match_s"],
                             total_s=time.time() - t0, iters=res["iters_total"],
                             passed=bool(res["accepted"]), stage=b["stage_passed"],
                             label=b["seed_label"]))
            print(rows[-1], flush=True)
    os.makedirs(KEEP, exist_ok=True)
    json.dump(rows, open(os.path.join(KEEP, "timing.json"), "w"), indent=1, default=float)


def _amp(a, b):
    return float(np.sqrt(np.sum(np.square(a)) + np.sum(np.square(b))))


def part_report():
    L = []
    L.append("## 합성 목표 (예산 90, 씨앗 3)\n")
    L.append("| 목표 | 허용 | 이전 (O 없음, B 허용): 합격 씨앗 · 첫 합격 반복 · 통과 단계 | "
             "형상 유지 (O→A): 합격 씨앗 · 첫 합격 반복 · 통과 단계 · 최소 부족 |")
    L.append("|---|---|---|---|")
    for f in sorted(glob.glob(os.path.join(KEEP, "synth", "libvms_*_keep.json"))):
        d = json.load(open(f))
        tol = round(100 * d["tol"], 1)
        old = None
        for cand in (f"libvms_{d['case']}_b90_t{tol:g}_v2.json",
                     f"libvms_{d['case']}_b90_t{tol:g}.json"):
            pth = os.path.join(RUNS, cand)
            if os.path.exists(pth):
                old = json.load(open(pth))["library"]
                break
        def cell(arm):
            if arm is None:
                return "—"
            st = ",".join(sorted({r["stage_passed"] for r in arm["runs"] if r["stage_passed"]}))
            return (f"{arm['n_pass']}/{len(arm['runs'])} · {arm['first_pass'] or '—'} · "
                    f"{st or '—'}" + ("" if arm["pass"] else f" · {arm['best_gap_pp']:.2f} %p"))
        L.append(f"| {d['case']} | {tol:g} % | {cell(old)} | {cell(d['library'])} |")
    L.append("\n## 실측 4 회 역설계 (실제 = 원형 r₀ 7.75 mm)\n")
    L.append("| 시험 | 조건 | 이전: r₀ · 모드 크기 · 최대 오차 | 형상 유지: 1 등 계열 · r₀ · 모드 크기 · 최대 오차 · 반복 · 시간 |")
    L.append("|---|---|---|---|")
    for name in TESTS4:
        for cond, new_f, old_f in (
                ("판정 보정 5 %", f"q1d_inverse_{name}_tol5_judge.json", None),
                ("예측 계수 10 %", f"joint_inverse_{name}_tol10.json", None),
                ("예측 계수 15 %", f"joint_inverse_{name}_tol15.json", None)):
            pn, po = os.path.join(KEEP, new_f), os.path.join(SF, new_f)
            if not os.path.exists(pn):
                continue
            n, o = json.load(open(pn)), json.load(open(po))
            ge = lambda d: max(v for v in d["judged"]["err"].values() if v is not None)
            L.append(f"| {name} | {cond} | {o['r0']:.2f} · {o['mode_rms_mm']:.2f} · {ge(o):.1f} % | "
                     f"{n['match_top'][0]['label']} · {n['r0']:.2f} · {n['mode_rms_mm']:.2f} · "
                     f"{ge(n):.1f} % · {n['iters_total']} · {n['s']:.0f} s |")
    p = os.path.join(KEEP, "timing.json")
    if os.path.exists(p):
        L.append("\n## 소요 시간 (단독 실행, 4 스레드, 첫 합격에서 정지)\n")
        L.append("| 목표 | 허용 | 매칭 | 전체 | 반복 | 합격 | 통과 단계 | 계열 |")
        L.append("|---|---|---|---|---|---|---|---|")
        for r in json.load(open(p)):
            L.append(f"| {r['case']} | {100 * r['tol']:.0f} % | {r['match_s']:.1f} s | "
                     f"{r['total_s']:.1f} s | {r['iters']} | {'예' if r['passed'] else '아니오'} | "
                     f"{r['stage'] or '—'} | {r['label']} |")
    txt = "\n".join(L)
    open(os.path.join(KEEP, "report.md"), "w").write(txt)
    print(txt)


VARIANTS = [("shape_keep", "형상 유지 (동점 처리 없음, 400 g)"),
            ("tie_m400", "+ 단순 형상 우선 (400 g)"),
            ("tie_m450", "+ 단순 형상 우선 (450 g)")]


def part_compare():
    """실측 역설계 — 동점 처리·장약 한계 변형 비교. 실제 = 원형 r₀ 7.75 mm."""
    L = ["## 실측 4 회 역설계 — 단순 형상 우선 · 장약 한계\n",
         "칸: 매칭 1 등 계열 · r₀ [mm] · 모드 크기 [mm] · 최대 사양 오차\n",
         "| 시험 | 조건 | " + " | ".join(v[1] for v in VARIANTS) + " |",
         "|---|---|" + "---|" * len(VARIANTS)]
    for name in TESTS4:
        for cond, f in (("판정 보정 5 %", f"q1d_inverse_{name}_tol5_judge.json"),
                        ("예측 계수 10 %", f"joint_inverse_{name}_tol10.json"),
                        ("예측 계수 15 %", f"joint_inverse_{name}_tol15.json")):
            cells = []
            for sub, _ in VARIANTS:
                pth = os.path.join(SF, sub, f)
                if not os.path.exists(pth):
                    cells.append("—")
                    continue
                d = json.load(open(pth))
                ge = max(v for v in d["judged"]["err"].values() if v is not None)
                fam = d["match_top"][0]["label"].split(" r0")[0]
                cells.append(f"{fam} · {d['r0']:.2f} · {d['mode_rms_mm']:.2f} · {ge:.1f} %")
            L.append(f"| {name} | {cond} | " + " | ".join(cells) + " |")
    txt = "\n".join(L)
    open(os.path.join(SF, "tie_compare.md"), "w").write(txt)
    print(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["synth", "fire", "time", "report", "compare"], required=True)
    ap.add_argument("--case", default="T1")
    ap.add_argument("--tol", type=float, default=0.03)
    ap.add_argument("--test", default="G03")
    ap.add_argument("--sub", default="shape_keep")
    ap.add_argument("--mass", type=float, default=None)
    a = ap.parse_args()
    {"synth": lambda: part_synth(a.case, a.tol, a.sub),
     "fire": lambda: part_fire(a.test, a.sub, a.mass),
     "time": part_time, "report": part_report, "compare": part_compare}[a.part]()
