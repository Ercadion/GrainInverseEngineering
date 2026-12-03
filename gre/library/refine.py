"""DB 매칭 → 미세조절 — 라이브러리 씨앗 역설계.

    ① `match.match`      : DB 에서 구조가 다른 후보 top-k (준정상 채점)
    ② 단계 A (족 파라미터) : 후보가 쓰는 모드만 풀고(r₀ + 그 족의 계수) 나머지는
                           0 에 얼린다. "스타 k=6 을 기반으로 이만큼 고쳤다" 가
                           그대로 남는 해석 가능한 미세조절이다.
    ③ 단계 B (전체 모드)   : A 가 집합에 못 들어가면 모드 1..K 를 전부 열고 A 의
                           끝점에서 이어 간다. 최소 복잡도 K 탐색과 같은 철학 —
                           단순한 쪽을 먼저 시도하고, 모자랄 때만 복잡도를 올린다.

## 예산 회계 — 독립 다중출발과 공정하게 비교하기 위해

`iters` 는 **씨앗 전체의 총예산**이다. 씨앗마다 `iters // top_k` 를 받고, 그
안에서 단계 A 가 `stage_a_frac` 만큼을 상한으로 쓰며 남은 것을 단계 B 가 쓴다.
집합에 들어가면 그 자리에서 멈추고(`stop_in_set`) 남은 예산은 쓰지 않는다.
쓴 반복은 **모든 씨앗·모든 단계**를 센다 — 고른 씨앗만 세면 비교가 깨진다
(`runner.minimal_complexity_search` 의 회계 규칙과 같다).

## 안장점

원형(`a = b = 0`)은 모든 모드 경사가 정확히 0 인 안장점이다
(`runner` 모듈 docstring). k-겹 대칭 스타에 k 의 배수가 아닌 모드를 새로
열 때도 같은 이유(대칭 평균)로 1차 경사가 0 이다. 그래서 단계 B 에서 **새로
열리는 모드만** `N(0, kick)` 으로 흔든다 — 웜 스타트 K 상승과 같은 처방이다.
"""
from __future__ import annotations

import time

import numpy as np
import torch

from ..optimize.constraints import ManufacturingLimits, ThroatSpec
from ..optimize.forward import DiffMotor
from ..optimize.loss import LossWeights, Target, Tolerances
from ..optimize.runner import (DesignVars, family_table, final_report, optimize,
                               shortlist)
from .match import Candidate, Library, match, match_table

#: 단계 B 에서 새로 여는 모드의 섭동 [mm] — 웜 스타트 K 상승(0.25)과 같은 값
KICK_MM = 0.25
#: 원형 후보의 단계 B 가 여는 모드 수 — 최소 복잡도 탐색의 기본 `k_max` 와 같다
K_OPEN_CIRCLE = 4


def _mk(v, grad=True):
    return torch.tensor(np.asarray(v, dtype=float), dtype=torch.float64,
                        requires_grad=grad)


def _mask_hook(mask):
    m = torch.as_tensor(mask, dtype=torch.float64)
    return lambda g: g * m


def _design_vars(r0, a, b, at, lengths, trainable=None):
    """모드 마스크가 걸린 설계 변수. `trainable` 은 1-based 모드 번호 목록.

    마스크는 경사 훅으로 건다 — 얼린 모드의 경사가 0 이면 Adam 의 1·2차
    모멘트가 0 으로 남아 갱신량이 정확히 0 이다. `canonical_rotation` 은
    모드 **안에서만** (a_k, b_k) 를 섞으므로 0 인 모드는 0 으로 남는다.
    """
    n = max(len(a), 1)
    a = np.pad(np.asarray(a, float), (0, n - len(a)))
    b = np.pad(np.asarray(b, float), (0, n - len(b)))
    dv = DesignVars(r0=_mk(float(r0)), a=_mk(a), b=_mk(b), a_throat=_mk(float(at)),
                    lengths=list(lengths))
    if trainable is not None:
        if not trainable:
            dv.a.requires_grad_(False)
            dv.b.requires_grad_(False)
        else:
            mask = np.zeros(n)
            mask[np.asarray(trainable, int) - 1] = 1.0
            dv.a.register_hook(_mask_hook(mask))
            dv.b.register_hook(_mask_hook(mask))
    return dv


def _spent(hist, cap):
    return int(hist[-1].get("stop_iter", cap - 1)) + 1 if hist else 0


def refine_candidate(motor: DiffMotor, cand: Candidate, target: Target,
                     limits: ManufacturingLimits, weights: LossWeights,
                     tol: Tolerances, lengths, *, throat: ThroatSpec,
                     budget: int, stage_a_frac: float = 0.5, staged: bool = True,
                     k_open: int = None, seed: int = 0, verbose: bool = False) -> dict:
    """후보 하나를 단계 A → (필요하면) B 로 미세조절한다."""
    at0 = cand.a_throat
    if throat.is_fixed:
        at0 = throat.area_mm2
    act = cand.active_modes
    n_fam = cand.n_modes
    k_open = k_open or (n_fam if n_fam > 0 else K_OPEN_CIRCLE)
    stages = []
    used = 0

    # ── 단계 A — 족 파라미터만 (staged=False 면 건너뛰고 전체 모드로 바로 간다)
    if staged:
        cap_a = max(1, int(np.ceil(budget * stage_a_frac)))
        dv = _design_vars(cand.r0, cand.a, cand.b, at0, lengths, trainable=act)
        dv, hist = optimize(motor, dv, target, limits, weights, iters=cap_a,
                            verbose=False, tol=tol, throat=throat)
        u = _spent(hist, cap_a)
        used += u
        rep, _ = final_report(motor, dv, target, limits, weights, tol=tol)
        stages.append({"stage": "A", "modes": act, "iters_used": u, "cap": cap_a,
                       "in_set": rep["in_set"],
                       "worst_gap_pp": rep["admissibility"]["worst_gap_pp"],
                       "stop_reason": hist[-1].get("stop_reason") if hist else None})
        if verbose:
            print(f"      단계 A (모드 {act or '없음 — 원형'}): {u}/{cap_a} 반복, "
                  f"{'집합 안' if rep['in_set'] else '부족 %.2f %%p' % rep['admissibility']['worst_gap_pp']}")
        if rep["in_set"] or used >= budget:
            return _pack(cand, dv, rep, stages, used, "A" if rep["in_set"] else None)
        r0, a, b = (float(dv.r0.detach()), dv.a.detach().numpy().copy(),
                    dv.b.detach().numpy().copy())
        at0 = float(dv.a_throat.detach())
    else:
        r0, a, b = cand.r0, np.asarray(cand.a, float), np.asarray(cand.b, float)

    # ── 단계 B — 모드 1..k_open 전부. 새로 열리는 모드만 흔든다 (안장점)
    g = np.random.default_rng(1000 + seed)
    a2, b2 = np.zeros(k_open), np.zeros(k_open)
    a2[:min(len(a), k_open)] = a[:k_open]
    b2[:min(len(b), k_open)] = b[:k_open]
    fresh = [m for m in range(1, k_open + 1) if m not in act]
    for m in fresh:
        a2[m - 1] += g.normal(0.0, KICK_MM)
        b2[m - 1] += g.normal(0.0, KICK_MM)
    cap_b = budget - used
    dv = _design_vars(r0, a2, b2, at0, lengths, trainable=None)
    dv, hist = optimize(motor, dv, target, limits, weights, iters=cap_b,
                        verbose=False, tol=tol, throat=throat)
    u = _spent(hist, cap_b)
    used += u
    rep, _ = final_report(motor, dv, target, limits, weights, tol=tol)
    stages.append({"stage": "B", "modes": list(range(1, k_open + 1)), "iters_used": u,
                   "cap": cap_b, "in_set": rep["in_set"],
                   "worst_gap_pp": rep["admissibility"]["worst_gap_pp"],
                   "stop_reason": hist[-1].get("stop_reason") if hist else None})
    if verbose:
        print(f"      단계 B (모드 1..{k_open}): {u}/{cap_b} 반복, "
              f"{'집합 안' if rep['in_set'] else '부족 %.2f %%p' % rep['admissibility']['worst_gap_pp']}")
    return _pack(cand, dv, rep, stages, used, "B" if rep["in_set"] else None)


def _pack(cand, dv, rep, stages, used, stage_passed):
    rep = dict(rep)
    rep.update({"r0": float(dv.r0.detach()), "a": dv.a.detach().numpy().copy(),
                "b": dv.b.detach().numpy().copy(),
                "a_throat": float(dv.a_throat.detach()),
                "within_tol": rep["admissibility"]["spec_ok"],
                "feasible": rep["admissibility"]["man_ok"],
                "seed_label": cand.label, "seed_family": cand.family,
                "seed_k": cand.k, "stages": stages, "iters_used": used,
                "stage_passed": stage_passed})
    return rep


def library_search(motor: DiffMotor, target: Target,
                   limits: ManufacturingLimits = None, weights: LossWeights = None,
                   tol: Tolerances = None, lengths=(95.0,), *, throat: ThroatSpec,
                   top_k: int = 3, iters: int = 120, stage_a_frac: float = 0.5,
                   staged: bool = True, stop_on_first: bool = False,
                   lib: Library = None, families=None, diverse: bool = True,
                   verbose: bool = True) -> dict:
    """DB 매칭으로 씨앗을 고르고 미세조절한다. 반환은 `solution_family` 와
    같은 모양(`accepted`, `shortlist`, `table`, `recommended`)에 매칭 정보를 더한 것.

    `stop_on_first=True` 면 첫 합격 씨앗에서 멈춘다 (가장 빠른 답). 기본은
    모든 씨앗을 돌려 **해 족**으로 보고한다 — 같은 곡선을 내는 형상이 여럿
    이라는 사실을 숨기지 않기 위해서다.
    """
    limits = limits or ManufacturingLimits()
    weights = weights or LossWeights()
    tol = tol or Tolerances()
    t0 = time.time()
    mres = match(target, motor, list(lengths), throat, limits, tol, lib=lib,
                 top_k=top_k, diverse=diverse, families=families)
    t_match = time.time() - t0
    if verbose:
        print(f"  DB 매칭 ({t_match:.1f} s)")
        print(match_table(mres))
    cands = mres["candidates"]
    per = max(1, iters // max(1, len(cands)))
    runs, cum, first_pass_at = [], 0, None
    for j, c in enumerate(cands):
        if verbose:
            print(f"   씨앗 {j + 1}: {c.label}  (예산 {per})")
        r = refine_candidate(motor, c, target, limits, weights, tol, lengths,
                             throat=throat, budget=per, stage_a_frac=stage_a_frac,
                             staged=staged, seed=j, verbose=verbose)
        cum += r["iters_used"]
        r["iters_cum"] = cum
        r["seed"] = j
        runs.append(r)
        if r["in_set"] and first_pass_at is None:
            first_pass_at = cum
            if stop_on_first:
                break
    keep = [r for r in runs if r["in_set"]]
    keep.sort(key=lambda r: (r["complexity"], r["sliver_frac"]))
    picks = shortlist(keep, n=5)
    best = min(runs, key=lambda r: (not r["in_set"],
                                    r["admissibility"]["worst_gap_pp"],
                                    r["complexity"])) if runs else None
    return {"match": mres, "match_rows": [c.as_row() for c in cands],
            "match_text": match_table(mres), "match_s": t_match,
            "family": runs, "accepted": keep, "shortlist": picks,
            "table": family_table(keep, tol=tol), "best": best,
            "recommended": picks[0] if picks else None,
            "iters_total": cum, "iters_budget": iters,
            "first_pass_iters": first_pass_at, "elapsed_s": time.time() - t0}
