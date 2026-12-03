"""형상 DB 생성 — 족별 **무차원** burnback 표.

## 왜 무차원인가

단면 일정 세그먼트의 연소면적은 2D 양 두 개로 완전히 정해진다.

    A_b(w) = P₂D(w)·(L − 2w) + 2·A_end(w)        (끝면 연소)
    V(w)   = A_end(w)·(L − 2w)

`P₂D` 는 길이, `A_end` 는 면적 차원이다. 케이스 반경 `R` 로 모든 길이를 나누면

    p̂(ŵ) = P₂D(w)/R,   â(ŵ) = A_end(w)/R²,   ŵ = w/R

는 **형상의 무차원 계수 (r₀/R, a/R, b/R) 만의 함수**다. 그래서 DB 하나로

  * 케이스 내경이 달라도 (R 을 곱해 되돌린다)
  * 세그먼트 길이·개수·끝면 억제 여부가 달라도 (위 식을 다시 조립한다)
  * 추진제·노즐목이 달라도 (DB 는 기하만 들고 있다)

다시 계산하지 않는다. 격자 `n_grid` 와 완화 폭 `eps_cells` 가 칸 단위로
정의되어 있으므로 이산화까지 포함해 정확히 스케일 불변이다
(`tests/test_library.py::test_scale_invariance` 가 못질한다).

## 족

포트 표현은 반경 푸리에(`geometry.port`)이므로 족도 그 안에서 정의한다 —
DB 의 어떤 항목이든 **그대로 최적화기의 씨앗**이 된다.

    circle   r = r₀                                        (BATES 단면)
    star1    r = r₀ + A·cos kθ,              k = 3..8      (둥근 스타·로브)
    star2    r = r₀ + A·(cos kθ + β·cos 2kθ), k = 3..6    (β>0 뾰족한 꼭짓점,
                                                           β<0 넓은 꼭짓점)

⚠ 진짜 직선형 스타(뾰족한 V 홈)나 핀오실·다중 천공은 이 표현으로 정확히
   만들 수 없다. DB 는 **이 도구가 실제로 찾을 수 있는 공간** 위에 있어야
   매칭 결과를 씨앗으로 쓸 수 있으므로 그 족만 담는다.

## 쓰는 법

    PYTHONPATH=. python -m gre.library.build              # 기본 DB 재생성
    PYTHONPATH=. python -m gre.library.build --quick      # 시험용 작은 DB
"""
from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

#: DB 형식 버전 — 저장 필드가 바뀌면 올린다.
LIBRARY_VERSION = 1
#: 무차원 웹 격자 점 수 (항목마다 [0, ŵ_max] 를 균일하게 나눈다)
NW_HAT = 128
#: 저장할 최대 모드 수 (계수 배열 폭)
N_MODES_MAX = 12
#: 기본 DB 위치
DEFAULT_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), "data", "library", "grain_library_v1.npz")

#: 생성 단계의 느슨한 기하 거르기 [R 단위]. **제작 제약이 아니다** — 그건
#: 치수가 정해진 매칭 단계에서 실제 mm 한계로 다시 본다. 여기서는 어떤
#: 케이스에서도 쓸 수 없는 퇴화 형상만 뺀다.
WEB_MIN_HAT = 0.04          # 최소 살 두께 / R
RMIN_HAT = 0.04             # 포트 최소 반경 / R
TIP_MIN_HAT = 0.008         # 꼭짓점 곡률 반경 / R


def family_grid(quick: bool = False):
    """(family, k, r0_hat, a_hat[N_MODES_MAX], b_hat[N_MODES_MAX], label) 목록."""
    out = []
    z = lambda: np.zeros(N_MODES_MAX)
    rho_c = np.linspace(0.10, 0.80, 8 if quick else 36)
    for r in rho_c:
        out.append(("circle", 0, float(r), z(), z(), f"circle r0={r:.3f}R"))
    rho_s = np.linspace(0.15, 0.75, 4 if quick else 13)
    alphas = (np.array([0.2, 0.5]) if quick
              else np.array([0.08, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75]))
    for k in (range(3, 9) if not quick else (3, 6)):
        for r in rho_s:
            for al in alphas:
                a = z(); a[k - 1] = al * r
                out.append(("star1", k, float(r), a, z(),
                            f"star1 k={k} r0={r:.3f}R A={al:.2f}r0"))
    for k in (range(3, 7) if not quick else (4,)):
        for r in rho_s:
            for al in alphas:
                for beta in (-0.3, 0.3):
                    a = z(); a[k - 1] = al * r; a[2 * k - 1] = beta * al * r
                    out.append(("star2", k, float(r), a, z(),
                                f"star2 k={k} r0={r:.3f}R A={al:.2f}r0 b={beta:+.1f}"))
    return [e for e in out if _geom_ok(e[2], e[3], e[4])]


def _radius_derivs(r0, a, b, th):
    k = np.arange(1, a.size + 1)[:, None]
    c, s = np.cos(k * th), np.sin(k * th)
    r = r0 + (a[:, None] * c + b[:, None] * s).sum(0)
    rp = (k * (-a[:, None] * s + b[:, None] * c)).sum(0)
    rpp = (k ** 2 * (-a[:, None] * c - b[:, None] * s)).sum(0)
    return r, rp, rpp


def tip_radius(r0, a, b, n: int = 2048) -> float:
    """가장 뾰족한 볼록 꼭짓점의 곡률 반경 (입력과 같은 단위)."""
    th = np.linspace(0.0, 2 * np.pi, n, endpoint=False)
    r, rp, rpp = _radius_derivs(r0, np.asarray(a), np.asarray(b), th)
    kap = (r ** 2 + 2 * rp ** 2 - r * rpp) / (r ** 2 + rp ** 2) ** 1.5
    km = float(kap.max())
    return float("inf") if km <= 0 else 1.0 / km


def _geom_ok(r0, a, b) -> bool:
    th = np.linspace(0.0, 2 * np.pi, 2048, endpoint=False)
    r, _, _ = _radius_derivs(r0, np.asarray(a), np.asarray(b), th)
    return (r.min() >= RMIN_HAT and 1.0 - r.max() >= WEB_MIN_HAT
            and tip_radius(r0, a, b) >= TIP_MIN_HAT)


def entry_tables(r0_hat, a_hat, b_hat, n_grid: int = 121, eps_cells: float = 1.5,
                 d_ref: float = 2.0, nw: int = NW_HAT):
    """한 항목의 무차원 표 — (ŵ_max, p̂(ŵ), â(ŵ)).

    `DiffMotor.tables` 와 **같은 함수**(`DiffSegment2D.perimeter/area_end/
    web_max`, 반 스텝 끝단 포함)로 계산한다 — 매칭이 보는 A_b 와 최적화가
    보는 A_b 가 같은 정의여야 한다. 거리장은 `hard=True` (정방향 값이
    straight-through 판과 비트 단위로 같고 logsumexp 를 건너뛴다).
    """
    import torch
    from ..core.diff_burnback import DiffSegment2D
    from ..optimize.forward import samples_for_grid
    torch.set_num_threads(1)
    R = d_ref / 2.0
    ds = DiffSegment2D(d_ref, n=n_grid, eps_cells=eps_cells,
                       n_samples=samples_for_grid(n_grid, d_ref),
                       dtype=torch.float64)
    with torch.no_grad():
        t = lambda v: torch.as_tensor(np.asarray(v, float) * R, dtype=torch.float64)
        phi = ds.phi(t(r0_hat), t(a_hat), t(b_hat), hard=True)
        wr = ds.web_max(phi)
        w = torch.linspace(0.0, wr, nw, dtype=torch.float64)
        p2d = ds.perimeter(phi, w, w_max=wr).numpy() / R
        aend = ds.area_end(phi, w).numpy() / R ** 2
    return wr / R, p2d, aend


def _work(args):
    r0, a, b, n_grid, eps_cells = args
    return entry_tables(r0, a, b, n_grid=n_grid, eps_cells=eps_cells)


def build_library(path: str = DEFAULT_PATH, quick: bool = False,
                  n_grid: int = 121, eps_cells: float = 1.5, workers: int = None,
                  verbose: bool = True) -> dict:
    grid = family_grid(quick)
    if verbose:
        fams = {f: sum(1 for e in grid if e[0] == f) for f in ("circle", "star1", "star2")}
        print(f"항목 {len(grid)} 개 {fams}  (n_grid={n_grid}, eps_cells={eps_cells})")
    t0 = time.time()
    jobs = [(e[2], e[3], e[4], n_grid, eps_cells) for e in grid]
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(_work, jobs, chunksize=4))
    if verbose:
        print(f"계산 {time.time() - t0:.1f} s ({workers} 프로세스)")
    db = {
        "version": np.int64(LIBRARY_VERSION),
        "n_grid": np.int64(n_grid), "eps_cells": np.float64(eps_cells),
        "family": np.array([e[0] for e in grid]),
        "k": np.array([e[1] for e in grid], dtype=np.int64),
        "r0_hat": np.array([e[2] for e in grid]),
        "a_hat": np.stack([e[3] for e in grid]),
        "b_hat": np.stack([e[4] for e in grid]),
        "label": np.array([e[5] for e in grid]),
        "w_hat_max": np.array([r[0] for r in res]),
        "p_hat": np.stack([r[1] for r in res]).astype(np.float32),
        "a_end_hat": np.stack([r[2] for r in res]).astype(np.float32),
    }
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez_compressed(path, **db)
    if verbose:
        print(f"저장: {path} ({os.path.getsize(path) / 1e6:.2f} MB)")
    return db


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=DEFAULT_PATH)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--n-grid", type=int, default=121)
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args()
    build_library(a.out, quick=a.quick, n_grid=a.n_grid, workers=a.workers)
