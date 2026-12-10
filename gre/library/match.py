"""목표 곡선 ↔ 형상 DB 매칭.

## 흐름

    목표 F(t) [, P(t)]  +  케이스 Ø · 세그먼트 · 노즐목 (입력)
        │
        ├─ ① 역변환 (`required_ab`) — 진단용
        │     F → P (C_f 역산) → r(P) → w(t) = ∫r dt,  A_b = P·A_t/(c*·ρ·r)
        │     "이 곡선을 내려면 형상이 웹 w 에서 A_b 를 이만큼 내야 한다"
        │
        └─ ② 채점 (`score_library`) — 순위용
              DB 항목마다 무차원 표를 이 케이스의 치수로 되돌려 A_b(w) 를
              조립하고, **준정상 정방향**(평형압 → t(w) → F(t))으로 곡선을
              만들어 목표와 **사양 그대로**(모양·총역적·최대추력[·압력]) 비교한다.

## 왜 A_b 공간이 아니라 곡선 공간에서 순위를 매기는가

① 의 A_b(w) 와 후보의 A_b(w) 를 바로 비교하면 빠르지만, 그 거리는 합격
판정의 단위가 아니다 — `F ∝ A_b^{1/(1−n)}` 이라 A_b 오차가 추력에서 약
1.5 배로 커지고, 웹 축이 후보마다 달라 테일오프 위치 오차가 섞인다. 준정상
정방향은 2D 거리장이 필요 없어 후보 1 200 개 × 노즐목 7 점을 수 초에
끝내므로, 같은 비용으로 **최종 판정과 같은 척도**의 순위를 얻는다.
이것이 "서로게이트" 의 역할이다 — 다만 학습한 신경망이 아니라
`DiffMotor` 와 같은 식의 준정상판이라 학습 오차와 학습 데이터 범위 밖
외삽 문제가 없다.

⚠ **준정상 근사의 한계.** 점화 상승(챔버 충전)과 테일오프(가스 방출)가
   빠진다. 모양 오차는 작동 구간에서만 재므로 영향이 작지만 총역적은 수 %
   어긋날 수 있다. 그래서 이 점수는 **씨앗 순위**로만 쓰고 합격 판정은 늘
   ODE 정방향(`runner.admissibility`)이 한다. 충실도는
   `experiments/library_match_fidelity.py` 가 잰다.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
from ..core.nozzle import (area_ratio_to_pressure_ratio, gamma_function,
                           optimum_area_ratio)
from ..validate.input_check import operating_window
from .build import DEFAULT_PATH, tip_radius

MM2_M2, MPA_PA = 1e-6, 1e6


# ═══════════════════════════════════════════════════════════════════ DB
@dataclass
class Library:
    family: np.ndarray
    k: np.ndarray
    r0_hat: np.ndarray
    a_hat: np.ndarray
    b_hat: np.ndarray
    label: np.ndarray
    w_hat_max: np.ndarray
    p_hat: np.ndarray
    a_end_hat: np.ndarray
    n_grid: int
    eps_cells: float
    version: int
    path: str = ""

    def __len__(self):
        return int(self.r0_hat.shape[0])

    def subset(self, idx):
        idx = np.asarray(idx)
        kw = {f: getattr(self, f)[idx] for f in
              ("family", "k", "r0_hat", "a_hat", "b_hat", "label",
               "w_hat_max", "p_hat", "a_end_hat")}
        return Library(**kw, n_grid=self.n_grid, eps_cells=self.eps_cells,
                       version=self.version, path=self.path)


_CACHE: dict = {}


def load_library(path: str = DEFAULT_PATH) -> Library:
    path = os.path.abspath(path)
    if path in _CACHE:
        return _CACHE[path]
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"형상 DB 가 없습니다: {path}\n"
            f"  PYTHONPATH=. python -m gre.library.build  로 생성하십시오.")
    z = np.load(path, allow_pickle=False)
    lib = Library(family=z["family"].astype(str), k=z["k"], r0_hat=z["r0_hat"],
                  a_hat=z["a_hat"], b_hat=z["b_hat"], label=z["label"].astype(str),
                  w_hat_max=z["w_hat_max"],
                  p_hat=z["p_hat"].astype(np.float64),
                  a_end_hat=z["a_end_hat"].astype(np.float64),
                  n_grid=int(z["n_grid"]), eps_cells=float(z["eps_cells"]),
                  version=int(z["version"]), path=path)
    _CACHE[path] = lib
    return lib


# ══════════════════════════════════════════════════ 치수 복원 (조립)
def _interp_rows(table, x_frac):
    """행마다 균일 격자 [0, 1] 위의 표를 x_frac (N, M) 에서 선형 보간."""
    nw = table.shape[1]
    x = np.clip(x_frac, 0.0, 1.0) * (nw - 1)
    i = np.clip(np.floor(x).astype(np.int64), 0, nw - 2)
    u = x - i
    lo = np.take_along_axis(table, i, axis=1)
    hi = np.take_along_axis(table, i + 1, axis=1)
    return lo * (1.0 - u) + hi * u


def compose_tables(lib: Library, r_outer: float, lengths, ends_burn: bool = True,
                   n_w: int = 200):
    """무차원 표 → 이 케이스의 A_b(w), V(w) [mm², mm³]. 후보마다 자기 웹 격자.

    `DiffMotor.tables` 와 같은 조립 규칙 — 세그먼트마다 반경 소진과 축방향
    소진 중 먼저 오는 쪽에서 죽고, 웹 상한은 세그먼트 중 가장 늦은 것.
    반환 `w, ab, vol` 은 (N, n_w).
    """
    R = float(r_outer)
    wr = lib.w_hat_max * R                                      # (N,)
    caps = [np.minimum(wr, float(L) / 2.0) if ends_burn else wr for L in lengths]
    w_cap = np.max(np.stack(caps), axis=0)
    u = np.linspace(0.0, 1.0, n_w)
    w = w_cap[:, None] * u[None, :]
    frac = w / wr[:, None]
    p2d = _interp_rows(lib.p_hat, frac) * R
    aend = _interp_rows(lib.a_end_hat, frac) * R * R
    ab = np.zeros_like(w)
    vol = np.zeros_like(w)
    for L, cap in zip(lengths, caps):
        L = float(L)
        alive = (w <= cap[:, None]).astype(float)
        if ends_burn:
            l_rem = np.clip(L - 2.0 * w, 0.0, None)
            ab += alive * (p2d * l_rem + np.where(l_rem > 0, 2.0 * aend, 0.0))
            vol += alive * aend * l_rem
        else:
            ab += alive * p2d * L
            vol += alive * aend * L
    return w, ab, vol


# ═════════════════════════════════════════════════════ 내탄도 (numpy)
def _rate(motor, p_mpa):
    """r(P) [mm/s] — `TorchBurnRate.rate` 와 **같은 식**의 numpy 판.

    torch 판을 그대로 부르면 후보 1 200 개 × 웹 200 점 × 이분법 48 회에서
    전체 매칭 시간의 93 % 를 썼다 (24 s). 계수는 모터의 객체에서 그대로
    가져오므로 추진제가 갈라질 수 없다 — `test_library` 가 둘을 대조한다.
    """
    br = motor.br
    ln_a = br.ln_a.detach().cpu().numpy()
    n = br.n.detach().cpu().numpy()
    ln_pb = br.ln_pb.detach().cpu().numpy()
    d = float(br.delta)
    lp = np.log(np.clip(np.asarray(p_mpa, float), 1e-3, None))
    out = ln_a[0] + n[0] * lp
    for k in range(ln_pb.shape[0]):
        u = np.clip((lp - (ln_pb[k] - d)) / (2.0 * d), 0.0, 1.0)
        s = u * u * (3.0 - 2.0 * u)
        out = (1.0 - s) * out + s * (ln_a[k + 1] + n[k + 1] * lp)
    return np.exp(out)


def _cf(motor, p_mpa, eps_ratio):
    """`DiffMotor.simulate` 의 C_f 식 그대로 (박리 포함), numpy, 브로드캐스트.

    `eps_ratio` 는 스칼라 또는 p 와 브로드캐스트되는 배열.
    """
    g, G = motor.gamma, gamma_function(motor.gamma)
    pa = motor.p_ambient
    p = np.clip(np.asarray(p_mpa, float), 1e-9, None)
    eps = np.asarray(eps_ratio, float)
    pe_pc = np.vectorize(lambda e: area_ratio_to_pressure_ratio(float(e), g))(eps) \
        if eps.ndim else area_ratio_to_pressure_ratio(float(eps), g)
    cf_mom = G * np.sqrt(2 * g / (g - 1) * (1 - pe_pc ** ((g - 1) / g)))
    cf = cf_mom + (pe_pc - pa / p) * eps
    if motor.separation_frac > 0.0:
        x = np.minimum(float(motor.separation_frac) * pa / p, 1.0 - 1e-9)
        uu = np.maximum(1.0 - x ** ((g - 1) / g), 1e-12)
        cf_mom_sep = G * np.sqrt(2 * g / (g - 1) * uu)
        eps_eff = G / np.sqrt(np.maximum(2 * g / (g - 1) * x ** (2 / g) * uu, 1e-12))
        cf_sep = cf_mom_sep + (x - pa / p) * eps_eff
        cf = np.where(pe_pc * p < float(motor.separation_frac) * pa, cf_sep, cf)
    return cf


def _eps_opt(motor, p_mean):
    if getattr(motor, "expansion_ratio", None) is not None:
        return float(motor.expansion_ratio)                 # 하드웨어 고정 팽창비
    return (optimum_area_ratio(float(p_mean), motor.p_ambient, motor.gamma)
            if p_mean > motor.p_ambient else 1.0)


def equilibrium_pressure(motor, ab_mm2, a_throat_mm2, iters: int = 48):
    """준정상 평형압 [MPa], 원소별. `DiffMotor._equilibrium` 과 같은 식."""
    ab = np.asarray(ab_mm2, float) * MM2_M2
    at = float(a_throat_mm2) * MM2_M2
    lo = np.full(ab.shape, 1e-3)
    hi = np.full(ab.shape, 60.0)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        r = _rate(motor, mid) * 1e-3
        g = ((motor.rho_p - mid * MPA_PA / motor.rt) * ab * r
             - mid * MPA_PA * at / motor.c_star_actual)
        up = g > 0
        lo = np.where(up, mid, lo)
        hi = np.where(up, hi, mid)
    p = 0.5 * (lo + hi)
    return np.where(ab > 0, p, motor.p_ambient)


def quasi_steady_curves(motor, w, ab, a_throat_mm2):
    """후보별 준정상 곡선 — `(t, P, F, eps)`; t·P·F 는 (N, n_w).

    팽창비는 정방향과 같은 규약: 작동 구간(최대압 10 % 이상) 시간 평균압의
    최적 팽창비.
    """
    p = equilibrium_pressure(motor, ab, a_throat_mm2)
    r = _rate(motor, p)                                          # mm/s
    dt = np.diff(w, axis=1) / np.clip(0.5 * (r[:, 1:] + r[:, :-1]), 1e-9, None)
    t = np.concatenate([np.zeros((w.shape[0], 1)), np.cumsum(dt, axis=1)], axis=1)
    eps = np.empty(w.shape[0])
    for i in range(w.shape[0]):
        band = p[i] >= 0.1 * p[i].max()
        tb, pb = t[i][band], p[i][band]
        span = max(tb[-1] - tb[0], 1e-9) if tb.size > 1 else 1e-9
        pm = float(np.trapezoid(pb, tb) / span) if tb.size > 1 else float(p[i].max())
        eps[i] = _eps_opt(motor, pm)
    f = np.clip(_cf(motor, p, eps[:, None]) * motor.cf_eff * p * float(a_throat_mm2),
                0.0, None)                                       # MPa·mm² = N
    return t, p, f, eps


# ═══════════════════════════════════════════════════ ① 역변환 (진단)
def pressure_from_thrust(motor, f, a_throat_mm2, eps_ratio=None):
    """F = C_f(P)·cf_eff·P·A_t 를 P 로 푼다 [MPa] — 원소별 이분법.

    C_f 가 P 에 의존하므로(대기압 항·박리) 나눗셈 한 번으로는 안 된다.
    `eps_ratio` 를 주지 않으면 대표 압력에서 최적 팽창비를 고르고 한 번 더
    고쳐 푼다 (정방향의 규약과 같은 고정점).
    """
    f = np.asarray(f, float)
    at = float(a_throat_mm2)

    def solve(eps):
        lo = np.full(f.shape, motor.p_ambient * 1.0001)
        hi = np.full(f.shape, 80.0)
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            fm = _cf(motor, mid, eps) * motor.cf_eff * mid * at
            up = fm < f
            lo = np.where(up, mid, lo)
            hi = np.where(up, hi, mid)
        return 0.5 * (lo + hi)

    if eps_ratio is not None:
        return solve(eps_ratio), float(eps_ratio)
    win = operating_window(f)
    eps = 4.0
    for _ in range(3):
        p = solve(eps)
        pm = float(np.mean(p[win])) if win.any() else float(p.max())
        eps = _eps_opt(motor, pm)
    return solve(eps), eps


def required_ab(motor, t, f, a_throat_mm2, p=None, eps_ratio=None):
    """목표 곡선이 **요구하는** 연소면적 이력 — `dict(t, w, ab, p, window)`.

        P(t)  : 입력 압력 곡선이 있으면 그것, 없으면 추력에서 역산
        w(t)  = ∫ r(P) dt                     (점화부터 적분)
        A_b   = P·A_t / (c*_실효 · ρ_p · r)    (준정상 질량 균형)

    ⚠ 준정상이라 점화·테일오프 구간에서는 의미가 없다 — `window` 가 그
       구간을 가린다 (`operating_window`, 모양 사양과 같은 규칙).
    """
    t = np.asarray(t, float)
    f = np.asarray(f, float)
    if p is None:
        p, eps = pressure_from_thrust(motor, f, a_throat_mm2, eps_ratio)
    else:
        p, eps = np.asarray(p, float), None
    r = _rate(motor, p)
    w = np.concatenate([[0.0], np.cumsum(0.5 * (r[1:] + r[:-1]) * np.diff(t))])
    ab = (p * MPA_PA * float(a_throat_mm2) * MM2_M2 / motor.c_star_actual
          / (motor.rho_p * r * 1e-3)) / MM2_M2
    return {"t": t, "w": w, "ab": ab, "p": p, "window": operating_window(f),
            "eps": eps, "a_throat_mm2": float(a_throat_mm2)}


# ═══════════════════════════════════════════════════ ② 채점 (순위)
def _spec_errors(tq, fq, pq, t_burn, target_t, target_f, target_p, f_max, i_tot,
                 p_max, win_start):
    """후보 곡선들을 목표 시간축에서 사양 그대로 잰다 — 각 (N,)."""
    n = tq.shape[0]
    ft = np.zeros((n, target_t.size))
    pt = np.zeros((n, target_t.size))
    for i in range(n):
        ft[i] = np.interp(target_t, tq[i], fq[i], left=fq[i, 0], right=0.0)
        if target_p is not None:
            pt[i] = np.interp(target_t, tq[i], pq[i], left=pq[i, 0], right=0.0)
    # 창 — 목표의 점화 완료부터 **후보의** 웹 소진까지 (`shape_window` 와 같은 뜻)
    om = ((target_t[None, :] >= win_start)
          & (target_t[None, :] <= t_burn[:, None])).astype(float)
    den = np.clip(om.sum(1), 1.0, None)
    e_shape = np.sqrt((om * (ft - target_f[None, :]) ** 2).sum(1) / den) / f_max
    i_sim = np.array([np.trapezoid(fq[i], tq[i]) for i in range(n)])
    e_imp = np.abs(i_sim - i_tot) / i_tot
    e_fmax = np.abs(fq.max(1) - f_max) / f_max
    out = {"shape": e_shape, "impulse": e_imp, "f_max": e_fmax}
    if target_p is not None:
        out["p_shape"] = (np.sqrt((om * (pt - target_p[None, :]) ** 2).sum(1) / den)
                          / p_max)
        out["p_max"] = np.abs(pq.max(1) - p_max) / p_max
    return out


def score_library(lib: Library, motor, target, lengths, throat, limits=None,
                  tol=None, n_throat: int = 7, n_w: int = 200) -> dict:
    """DB 전 항목을 이 케이스·노즐목에서 채점한다.

    반환: 항목별 배열 dict — `worst_gap_pp`, 사양별 오차 [%], 최선 노즐목,
    제작 가부와 사유. 노즐목이 범위 입력이면 범위 안 `n_throat` 점을 훑어
    항목마다 가장 좋은 점을 고른다.
    """
    from ..optimize.constraints import ManufacturingLimits
    from ..optimize.loss import Tolerances
    limits = limits or ManufacturingLimits()
    tol = tol or Tolerances()
    R = float(motor.ds.r_outer)
    tt = target.t.detach().numpy().astype(float)
    tf = target.f.detach().numpy().astype(float)
    tp = (target.p.detach().numpy().astype(float) if target.pressure_is_spec
          else None)
    f_max, i_tot = float(target.f_max), float(target.total_impulse)
    p_max = float(target.p_max) if target.p_max is not None else None
    win = operating_window(tf)
    win_start = float(tt[np.flatnonzero(win)[0]]) if win.any() else float(tt[0])

    w, ab, vol = compose_tables(lib, R, lengths, motor.ends_burn, n_w=n_w)
    mass_g = vol[:, 0] * motor.density / 1000.0

    tols = {"shape": tol.shape, "impulse": tol.impulse, "f_max": tol.f_max,
            "p_shape": tol.p_shape, "p_max": tol.p_max}
    if throat.is_fixed:
        ats = [float(throat.area_mm2)]
    else:
        lo, hi = throat.bounds_mm2
        ats = list(np.geomspace(lo, hi, max(2, int(n_throat))))

    best = None
    for at in ats:
        tq, pq, fq, eps = quasi_steady_curves(motor, w, ab, at)
        errs = _spec_errors(tq, fq, pq, tq[:, -1], tt, tf, tp, f_max, i_tot,
                            p_max, win_start)
        gaps = np.stack([np.clip(errs[k] - tols[k], 0.0, None) for k in errs])
        worst = 100.0 * gaps.max(0)
        # 동점(전부 집합 안) 은 오차 제곱합으로 가른다
        ss = sum((errs[k] / tols[k]) ** 2 for k in errs)
        rec = {"worst_gap_pp": worst, "ss": ss, "a_throat": np.full(len(lib), at),
               "p_max_sim": pq.max(1), "t_burn": tq[:, -1], "eps": eps,
               **{f"{k}_pct": 100.0 * v for k, v in errs.items()}}
        if best is None:
            best = rec
        else:
            better = (worst < best["worst_gap_pp"] - 1e-12) | (
                (np.abs(worst - best["worst_gap_pp"]) <= 1e-12) & (ss < best["ss"]))
            for key in rec:
                best[key] = np.where(better, rec[key], best[key])

    # ── 제작 가부 — 치수가 정해졌으니 실제 mm 한계로 본다
    th = np.linspace(0.0, 2 * np.pi, 1024, endpoint=False)
    web = np.empty(len(lib))
    tip = np.empty(len(lib))
    for i in range(len(lib)):
        kk = np.arange(1, lib.a_hat.shape[1] + 1)[:, None]
        r = lib.r0_hat[i] + (lib.a_hat[i][:, None] * np.cos(kk * th)
                             + lib.b_hat[i][:, None] * np.sin(kk * th)).sum(0)
        web[i] = (1.0 - r.max()) * R
        tip[i] = tip_radius(lib.r0_hat[i] * R, lib.a_hat[i] * R, lib.b_hat[i] * R,
                            n=1024)
    why = np.full(len(lib), "", dtype=object)
    for cond, msg in ((web < limits.w_web_min, "웹 두께"),
                      (tip < limits.r_tip_min, "꼭짓점 반경"),
                      (mass_g > limits.mass_max, "장약 질량"),
                      (best["p_max_sim"] > limits.p_case_allow, "케이스압")):
        why = np.where(cond, np.where(why == "", msg, why + "·" + msg), why)
    best.update({"mass_g": mass_g, "web_mm": web, "r_tip_mm": tip,
                 "man_ok": why == "", "man_why": why, "throat_points": ats,
                 "win_start_s": win_start})
    return best


@dataclass
class Candidate:
    index: int
    family: str
    k: int
    label: str
    r0: float                   # [mm]
    a: np.ndarray               # [mm] (모드 1..K)
    b: np.ndarray
    a_throat: float             # [mm²] 채점에서 고른 노즐목
    worst_gap_pp: float
    errors_pct: dict
    mass_g: float
    p_max_sim: float
    man_ok: bool
    man_why: str

    @property
    def active_modes(self) -> list:
        """이 족이 쓰는 모드 번호 (1-based) — 족 파라미터 단계의 마스크."""
        return [int(i) + 1 for i in np.flatnonzero(np.abs(self.a) + np.abs(self.b) > 0)]

    @property
    def n_modes(self) -> int:
        m = self.active_modes
        return max(m) if m else 0

    def as_row(self) -> dict:
        return {"index": self.index, "family": self.family, "k": self.k,
                "label": self.label, "r0_mm": self.r0,
                "a_mm": [float(x) for x in self.a], "b_mm": [float(x) for x in self.b],
                "a_throat_mm2": self.a_throat,
                "d_throat_mm": float(2.0 * np.sqrt(self.a_throat / np.pi)),
                "worst_gap_pp": self.worst_gap_pp, "errors_pct": self.errors_pct,
                "mass_g": self.mass_g, "p_max_sim": self.p_max_sim,
                "man_ok": self.man_ok, "man_why": self.man_why}


def match(target, motor, lengths, throat, limits=None, tol=None,
          lib: Library = None, top_k: int = 3, diverse: bool = True,
          families=None, n_throat: int = 7, thin_check: bool = True,
          max_thin_checks: int = 40, prefer_simple: bool = True,
          tie_pp: float = 1.0) -> dict:
    """DB 에서 목표에 가장 가까운 후보 `top_k` 개.

    **다양성** (`diverse=True`): 같은 (족, 모드 k) 묶음에서는 하나만 뽑는다.
    같은 곡선을 내는 형상이 여럿이라(비식별성) 1 등 근처 격자 이웃만 뽑으면
    씨앗 k 개가 사실상 같은 출발점이 된다 — 구조가 다른 씨앗이 최적화의
    국소해 위험을 실제로 나눠 진다.

    제작 불가 후보는 제작 가능한 후보가 `top_k` 개 모자랄 때만 채운다
    (미세조절이 고칠 수도 있으므로 버리지는 않되 뒤로 보낸다).
    
    **단순 형상 우선** (`prefer_simple=True`): 제작 가능한 후보 가운데 사양 거리가
    1 등과 `tie_pp` %p 안인 후보들은 단순한 순서(원형 → 로브 수가 적은 순 →
    로브가 얕은 순)로 앞에 세운다. 원형과 얕은 스타는 시험 간 편차 안에서
    곡선으로 구분되지 않는다 — 구분되지 않으면 만들기 쉬운 쪽을 낸다.
    """
    lib = lib or load_library()
    if families is not None:
        lib = lib.subset(np.flatnonzero(np.isin(lib.family, list(families))))
    sc = score_library(lib, motor, target, lengths, throat, limits, tol,
                       n_throat=n_throat)
    order = np.lexsort((sc["ss"], sc["worst_gap_pp"], ~sc["man_ok"]))
    R = float(motor.ds.r_outer)
    limits_ = limits
    if limits_ is None:
        from ..optimize.constraints import ManufacturingLimits
        limits_ = ManufacturingLimits()

    def make(i, man_ok, why):
        nz = np.flatnonzero(np.abs(lib.a_hat[i]) + np.abs(lib.b_hat[i]) > 0)
        nm = int(nz.max() + 1) if nz.size else 0
        errs = {k[:-4]: float(sc[k][i]) for k in sc if k.endswith("_pct")}
        return Candidate(
            index=int(i), family=str(lib.family[i]), k=int(lib.k[i]),
            label=str(lib.label[i]), r0=float(lib.r0_hat[i] * R),
            a=lib.a_hat[i][:nm] * R, b=lib.b_hat[i][:nm] * R,
            a_throat=float(sc["a_throat"][i]),
            worst_gap_pp=float(sc["worst_gap_pp"][i]), errors_pct=errs,
            mass_g=float(sc["mass_g"][i]), p_max_sim=float(sc["p_max_sim"][i]),
            man_ok=man_ok, man_why=why)

    # ── 해석식이 못 보는 제작 제약(얇은 추진제·얇은 공극·포트 양수)을 **이
    #    모터의 격자에서** 형태학 벌점으로 본다 — 판정자와 같은 함수다.
    #
    #    ⚠ **거르지 않고 동점 처리에만 쓴다.** 측정 (6-로브 깊음 목표, 3 %):
    #      8-로브 A=0.35r₀  벌점 5.2e-3 → 단계 A **5 반복**에 고쳐져 집합 안
    #      5-로브 A=0.65r₀  벌점 8.3e-3 → 30 반복을 다 쓰고도 벌점이 남음
    #    같은 자릿수라 문턱으로 가를 수 없다. 걸러 버리면 쉽게 고쳐질 좋은
    #    씨앗을 잃는다. 그래서 순위 키를 (사양 거리, 얇은 특징 여부, 제곱합)
    #    으로 둔다 — 사양 거리가 같으면(느슨한 허용치에서는 대부분 0) 이미
    #    제작 가능한 후보가 앞선다. 판정 자체는 늘 ODE·제작 게이트가 한다.
    checked, per_group, n_checked = [], {}, 0
    if thin_check:
        for i in order:
            if n_checked >= max_thin_checks:
                break
            g = (lib.family[i], int(lib.k[i]))
            if per_group.get(g, 0) >= 3 or not sc["man_ok"][i]:
                continue
            per_group[g] = per_group.get(g, 0) + 1
            n_checked += 1
            pen = thin_penalty(motor, lib.r0_hat[i] * R, lib.a_hat[i] * R,
                               lib.b_hat[i] * R, limits_, lengths)
            if pen > 1e-9:
                sc["man_ok"][i], sc["man_why"][i] = False, "얇은 특징"
            checked.append(i)
        checked.sort(key=lambda i: (round(float(sc["worst_gap_pp"][i]), 2),
                                    not sc["man_ok"][i], float(sc["ss"][i])))
    seen = set(checked)
    ranked = checked + [i for i in order if i not in seen]
    if prefer_simple:
        ranked = _simple_first(ranked, sc, lib, tie_pp)

    picked, groups = [], set()
    for i in ranked:
        g = (lib.family[i], int(lib.k[i]))
        if diverse and g in groups:
            continue
        groups.add(g)
        picked.append(make(i, bool(sc["man_ok"][i]), str(sc["man_why"][i])))
        if len(picked) >= top_k:
            break
    n_ok = int(sc["man_ok"].sum())
    # ⚠ **제작 가능한 후보 중** 최선이다. 초판은 `order[0]` 을 썼는데, 제작
    #   가능한 후보가 하나도 없으면 그게 불가 후보라 거리 0 이 나오고 경고가
    #   꺼졌다 (시험: 장약 한계 60 g, 목표 장약 393 g → `far=False`).
    ok_gaps = sc["worst_gap_pp"][sc["man_ok"]]
    best_gap = float(ok_gaps.min()) if ok_gaps.size else float("inf")
    # ── 멀다면 왜 먼가 — 곡선 자체를 못 맞추는지, 맞추는 형상이 제작 한계에
    #    걸리는지. 실측: 장약 650 g 목표(한계 400 g)에서 곡선을 맞추는 후보는
    #    전부 '장약 질량' 으로 걸렸고 제작 가능한 1 등은 41 % 떨어져 있었다.
    best_any = float(np.min(sc["worst_gap_pp"])) if len(order) else float("nan")
    far = bool(best_gap > 10.0)
    far_reason = None
    if far:
        if best_any <= 10.0:
            near = (sc["worst_gap_pp"] <= 10.0) & ~sc["man_ok"]
            whys = [w for w in sc["man_why"][near] if w]
            top = max(set(whys), key=whys.count) if whys else "제작 제약"
            far_reason = (f"곡선을 10 %p 안으로 맞추는 형상은 있지만 전부 제작 한계"
                          f"({top})에 걸린다 — 입력 조건(케이스·길이·한계값)을 봐야 한다")
        else:
            far_reason = "DB 족 밖의 곡선이거나 주어진 조건에서 실현 불가일 수 있다"
    return {"candidates": picked, "scores": sc, "library": lib,
            "n_entries": len(lib), "n_man_ok": n_ok, "best_gap_pp": best_gap,
            "best_gap_any_pp": best_any,
            # 사전 경고 — 가장 가까운 DB 형상도 사양에서 멀면 미세조절이 할 일이 크다
            "far": far, "far_reason": far_reason}


def complexity_key(lib: Library, i: int) -> tuple:
    """형상의 단순한 정도 — (로브 있음, 로브 수, 상대 진폭). 작을수록 단순."""
    amp = float(np.sqrt(np.sum(lib.a_hat[i] ** 2 + lib.b_hat[i] ** 2)))
    if amp == 0.0:
        return (0, 0, 0.0)
    return (1, int(lib.k[i]), amp / max(float(lib.r0_hat[i]), 1e-9))


def _simple_first(ranked, sc, lib, tie_pp):
    """제작 가능한 후보 중 1 등과 사양 거리 `tie_pp` %p 안인 것들을 단순한 순으로
    맨 앞에 둔다. 나머지 순서는 그대로."""
    ok = [i for i in ranked if sc["man_ok"][i]]
    if not ok:
        return ranked
    best = float(sc["worst_gap_pp"][ok[0]])
    band = [i for i in ok if float(sc["worst_gap_pp"][i]) <= best + tie_pp]
    band.sort(key=lambda i: (complexity_key(lib, i), float(sc["worst_gap_pp"][i]),
                             float(sc["ss"][i])))
    inband = set(band)
    return band + [i for i in ranked if i not in inband]


def thin_penalty(motor, r0, a, b, limits, lengths) -> float:
    """후보 하나의 제작 벌점 합 — `runner.evaluate` 와 같은 `manufacturing_penalty`."""
    import torch
    from ..optimize.constraints import manufacturing_penalty
    t = lambda v: torch.as_tensor(np.atleast_1d(np.asarray(v, float)) if np.size(v)
                                  else np.zeros(1), dtype=torch.float64)
    with torch.no_grad():
        r0_t, a_t, b_t = torch.tensor(float(r0)), t(a), t(b)
        phi = motor.ds.phi(r0_t, a_t, b_t, hard=True)
        pen, _, _ = manufacturing_penalty(motor.ds, phi, r0_t, a_t, b_t, limits,
                                          motor.ds.r_outer, length=float(lengths[0]))
    return float(pen)


def match_table(res: dict) -> str:
    """후보 표 (텍스트)."""
    rows = ["  순위  형상                                   모양%   총역적%  최대F%   "
            "최악초과    목Ø     제작"]
    for j, c in enumerate(res["candidates"]):
        e = c.errors_pct
        rows.append(f"  {j + 1:>3}   {c.label:<36} {e['shape']:6.2f}  {e['impulse']:7.2f}"
                    f"  {e['f_max']:6.2f}  {c.worst_gap_pp:6.2f} %p"
                    f"  {2 * np.sqrt(c.a_throat / np.pi):6.2f}  "
                    f"{'가능' if c.man_ok else '불가(' + c.man_why + ')'}")
    rows.append(f"  DB {res['n_entries']} 항목, 제작 가능 {res['n_man_ok']} 항목"
                + (f"  ⚠ 제작 가능한 가장 가까운 형상도 사양에서 10 %p 넘게 멀다 — "
                   f"{res.get('far_reason')}" if res["far"] else ""))
    return "\n".join(rows)
