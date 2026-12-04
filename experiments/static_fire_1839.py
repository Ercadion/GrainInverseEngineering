"""TMS-1839 의 이른 압력 정점 — 모델 없이 실측에서 역산해 원인 가르기.

같은 하드웨어(BATES Ø40/코어 Ø15.5, 74 mm × 3, 노즐목 Ø10.49)인 TMS 3 시험을 나란히 본다.

1. 유효 노즐목 A_t,eff(t) = F / (C_f,th(P) · P) — 추력과 압력이 같은 노즐을 본다면 이 값은
   상수여야 한다. 노즐목 침식이면 연소 중 **단조 증가**, 압력 센서 지연·드리프트면 P 의 변화
   구간에서만 튄다.
2. 겉보기 연소속도 r(t) — BATES 기하의 A_b(w) 를 그대로 믿고, 질량 보존
   ρ A_b(w) dw/dt = P A_t,eff / c* 로 웹을 적분한다(c* 는 끝에서 웹이 다 타도록 맞춤).
   그 r 을 P 에 대해 그리면, 연소속도 법칙 r = a P^n 하나로 설명되는지(점들이 한 선 위),
   아니면 **같은 압력에서 초반만 빠른지**(침식연소 · 점화 직후 고온) 보인다.
3. 그레인 기하 가설 — 연소면적이 초반에만 큰 경우(코어가 더 큼, 끝면 억제 실패, 균열)는
   겉보기 r 의 초반 과잉이 **웹 위치**(w)에 묶인다. 침식은 **질량유속 G**에 묶인다.

    PYTHONPATH=. python experiments/static_fire_1839.py
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from static_fire_validation import D_THROAT, OUT, R_CORE, TESTS, load_curve  # noqa: E402
from gre.optimize.forward import DiffMotor                                   # noqa: E402

EPS = 8.0
AT_NOM = np.pi * (D_THROAT / 2) ** 2 * 1e-6      # m²
R_OUT = 20.0
TMS = ["TMS-0531-1931", "TMS-0531-1839", "TMS-0516-1947"]


def cf_theory(p_mpa):
    """모델과 같은 C_f(P) — 박리 포함, 효율 1. 같은 코드 경로를 쓰려고 DiffMotor 에서 뽑는다."""
    m = DiffMotor(d_outer=40.0, expansion_ratio=EPS)
    from gre.optimize.forward import area_ratio_to_pressure_ratio, gamma_function
    g, G = m.gamma, gamma_function(m.gamma)
    pe_pc = area_ratio_to_pressure_ratio(EPS, g)
    p = np.maximum(np.asarray(p_mpa, float), 1e-3)
    pa = m.p_ambient
    cf = G * np.sqrt(2 * g / (g - 1) * (1 - pe_pc ** ((g - 1) / g))) + (pe_pc - pa / p) * EPS
    if m.separation_frac > 0:
        x = np.minimum(m.separation_frac * pa / p, 1 - 1e-9)
        u = np.maximum(1 - x ** ((g - 1) / g), 1e-12)
        eps_eff = G / np.sqrt(np.maximum(2 * g / (g - 1) * x ** (2 / g) * u, 1e-12))
        cf_sep = G * np.sqrt(2 * g / (g - 1) * u) + (x - pa / p) * eps_eff
        cf = np.where(pe_pc * p < m.separation_frac * pa, cf_sep, cf)
    return cf


def bates_ab(w, lengths, r0=R_CORE, rout=R_OUT):
    """mm² — 코어 + 양 끝면, 세그먼트 합."""
    rc = r0 + w
    ab = 0.0
    for L in lengths:
        lw = max(L - 2 * w, 0.0)
        if rc >= rout or lw <= 0:
            continue
        ab += 2 * np.pi * rc * lw + 2 * np.pi * (rout ** 2 - rc ** 2)
    return ab


def analyse(name, smooth=25):
    t, p, f = load_curve(name)
    k = np.ones(smooth) / smooth
    ps = np.convolve(p, k, "same")            # 압력 양자화(0.02~0.05 MPa 계단) 완화
    fs = np.convolve(f, k, "same")
    c = TESTS[name]
    on = ps > 0.5 * ps.max()                  # 정상 구간 (최대압 50 % 이상)
    cf_t = cf_theory(ps)
    at_eff = fs / (cf_t * ps * 1e6)           # m² (노즐 효율 포함)
    at_rel = at_eff / np.median(at_eff[on])
    # 겉보기 연소속도 — A_t 는 (a) 상수, (b) 추력에서 역산한 A_t,eff(t)
    web = R_OUT - R_CORE
    out = {}
    for tag, at_t in (("at_const", np.full_like(ps, AT_NOM)),
                      ("at_eff", np.where(on, at_rel, 1.0) * AT_NOM)):
        mdot_rel = ps * 1e6 * at_t                       # ∝ 생성 유량 (c* 는 뒤에서 맞춤)
        # 웹 적분: dw/dt = mdot / (c* ρ A_b(w)) — c* 를 이분법으로 맞춰 끝에서 w = web
        rho = c["rho"] * 1000.0                          # kg/m³

        def integrate(cstar):
            w = 0.0
            ws, rs = [0.0], [0.0]
            for i in range(1, len(t)):
                dt = t[i] - t[i - 1]
                ab = bates_ab(w, c["L"]) * 1e-6
                if ab <= 0:
                    ws.append(w); rs.append(0.0); continue
                r = mdot_rel[i] / (cstar * rho * ab) * 1e3      # mm/s
                w = min(w + r * dt, web)
                ws.append(w); rs.append(r)
            return np.array(ws), np.array(rs)

        lo, hi = 300.0, 3000.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            ws, _ = integrate(mid)
            # 연소 종료(정상 구간 끝)에서 웹이 다 타야 한다
            i_end = np.where(on)[0][-1]
            if ws[i_end] > web * 0.97:
                lo = mid
            else:
                hi = mid
        ws, rs = integrate(0.5 * (lo + hi))
        sel = on & (rs > 0)
        A = np.vstack([np.ones(sel.sum()), np.log(ps[sel])]).T
        (ln_a, n), *_ = np.linalg.lstsq(A, np.log(rs[sel]), rcond=None)
        resid = np.log(rs) - (ln_a + n * np.log(ps))
        # 초반(웹 0~2 mm) vs 이후 같은 압력대에서 r 과잉
        early = sel & (ws < 2.0)
        late = sel & (ws > 4.0) & (ws < web - 2.0)
        # 질량유속 G (노즐 쪽 포트 입구, 전체 생성 유량 / 포트 면적)
        aport = np.pi * (R_CORE + ws) ** 2 * 1e-6
        g = mdot_rel / (0.5 * (lo + hi)) / aport
        out[tag] = dict(cstar=0.5 * (lo + hi), a=float(np.exp(ln_a)), n=float(n),
                        resid_early_pct=100 * float(np.mean(resid[early])),
                        resid_late_pct=100 * float(np.mean(resid[late])),
                        resid_rms_pct=100 * float(np.sqrt(np.mean(resid[sel] ** 2))),
                        G_early=float(np.mean(g[early])), G_late=float(np.mean(g[late])),
                        series=dict(t=t[::20].tolist(), p=ps[::20].tolist(), w=ws[::20].tolist(),
                                    r=rs[::20].tolist(), resid=resid[::20].tolist(),
                                    G=g[::20].tolist()))
    # 노즐목 추세: 정상 구간 앞 1/3 vs 뒤 1/3
    idx = np.where(on)[0]
    n3 = len(idx) // 3
    out["at_trend"] = dict(first=float(np.median(at_rel[idx[:n3]])),
                           mid=float(np.median(at_rel[idx[n3:2 * n3]])),
                           last=float(np.median(at_rel[idx[2 * n3:]])),
                           series=dict(t=t[idx][::20].tolist(), at_rel=at_rel[idx][::20].tolist()))
    i_pk = int(np.argmax(ps))
    out["p_peak"] = dict(t=float(t[i_pk]), p=float(ps[i_pk]), t_b=float(t[-1]),
                         frac=float(t[i_pk] / t[-1]))
    return out


def main():
    res = {n: analyse(n) for n in TMS}
    for n, r in res.items():
        a = r["at_trend"]
        print(f"{n}: P peak at {r['p_peak']['t']:.2f}s ({100 * r['p_peak']['frac']:.0f}% of burn)"
              f" | A_t,eff rel first/mid/last {a['first']:.3f}/{a['mid']:.3f}/{a['last']:.3f}")
        for tag in ("at_const", "at_eff"):
            q = r[tag]
            print(f"   [{tag}] c*={q['cstar']:.0f}  r=aP^n: a={q['a']:.2f} n={q['n']:.2f}"
                  f"  resid early(w<2mm) {q['resid_early_pct']:+.1f}%  late {q['resid_late_pct']:+.1f}%"
                  f"  rms {q['resid_rms_pct']:.1f}%  G early/late {q['G_early']:.0f}/{q['G_late']:.0f}")
    json.dump(res, open(os.path.join(OUT, "tms1839_diagnosis.json"), "w"), indent=1, default=float)


if __name__ == "__main__" and "--predict" not in sys.argv and "--fitg" not in sys.argv:
    main()


def predict_pressure(res):
    """공통 r = a P^n (세 시험 at_eff 점 합쳐 맞춤) + 시험별 A_t(t) 로 P(t) 를 준정상 예측.

    A_t 를 (a) 상수 공칭, (b) 그 시험 추력에서 역산한 A_t,eff(t) 로 바꿔 비교한다.
    c* 는 세 시험 평균 하나. 실측 압력과 절대 시간축 RMS [%]."""
    lp, lr = [], []
    for n in TMS:
        s = res[n]["at_eff"]["series"]
        p, r, w = map(np.asarray, (s["p"], s["r"], s["w"]))
        m = (r > 0) & (p > 0.5 * p.max())
        lp += list(np.log(p[m])); lr += list(np.log(r[m]))
    (ln_a, nn), *_ = np.linalg.lstsq(np.vstack([np.ones(len(lp)), lp]).T, np.array(lr), rcond=None)
    a = float(np.exp(ln_a))
    cstar = float(np.mean([res[n]["at_eff"]["cstar"] for n in TMS]))
    out = dict(a=a, n=float(nn), cstar=cstar)
    for name in TMS:
        t, pm, fm = load_curve(name)
        c = TESTS[name]
        rho = c["rho"] * 1000.0
        tr = res[name]["at_trend"]["series"]
        tt, ar = np.asarray(tr["t"]), np.asarray(tr["at_rel"])
        row = {}
        for tag in ("at_const", "at_eff"):
            w, ps = 0.0, []
            for i in range(len(t)):
                at = AT_NOM * (np.interp(t[i], tt, ar) if tag == "at_eff" else 1.0)
                ab = bates_ab(w, c["L"]) * 1e-6
                if ab <= 0 or w >= R_OUT - R_CORE:
                    ps.append(0.0); continue
                # 준정상: P = (ρ a A_b c* / A_t)^(1/(1-n)),  a [mm/s/MPa^n] → m/s/Pa^n
                k = rho * a * 1e-3 * (1e-6) ** nn * ab * cstar / at
                p = k ** (1.0 / (1.0 - nn)) / 1e6
                ps.append(p)
                if i + 1 < len(t):
                    w += a * p ** nn * (t[i + 1] - t[i])
            ps = np.array(ps)
            row[tag] = dict(rms_pct=100 * float(np.sqrt(np.mean((ps - pm) ** 2)) / pm.max()),
                            p_max_pct=100 * float(ps.max() / pm.max() - 1),
                            t_pk=float(t[np.argmax(ps)]), t_pk_meas=float(t[np.argmax(pm)]))
        out[name] = row
        print(f"{name}: common r-law, A_t const  → P RMS {row['at_const']['rms_pct']:.1f}%"
              f" peak t {row['at_const']['t_pk']:.2f}s | A_t,eff(t) → RMS {row['at_eff']['rms_pct']:.1f}%"
              f" peak t {row['at_eff']['t_pk']:.2f}s (meas {row['at_eff']['t_pk_meas']:.2f}s)")
    print(f"common law a={a:.2f} n={nn:.2f} c*={cstar:.0f}")
    return out


if __name__ == "__main__" and "--predict" in sys.argv:
    r = json.load(open(os.path.join(OUT, "tms1839_diagnosis.json")))
    pr = predict_pressure(r)
    json.dump(pr, open(os.path.join(OUT, "tms1839_predict.json"), "w"), indent=1, default=float)


def fit_throat(name, x0):
    """§D 판정 지표 보정에서 침식 α 대신 **노즐목 증가율 g** 를 변수로 (k, T_ig, g, σ_w)."""
    import time
    import torch
    from scipy.optimize import minimize
    from static_fire_q1d import AT as AT_MM2, judge_bates, run
    from static_fire_validation import build_motor, curve_err, measured_target

    target = measured_target(name)
    i_t = float(torch.trapezoid(target.f, target.t))

    def motor(x, cf):
        k, tig, g, sg = x
        return build_motor(name, k, cf, ignition_time=max(tig, 0.0), web_sigma=max(sg, 0.0),
                           throat_growth=g)

    def run_all(x):
        m = motor(x, 0.95)
        with torch.no_grad():
            t, p, f, _ = m.simulate(torch.tensor(R_CORE), torch.zeros(1), torch.zeros(1),
                                    TESTS[name]["L"], torch.tensor(AT_MM2))
        cf = 0.95 * i_t / float(torch.trapezoid(f, t))
        return judge_bates(motor(x, cf), name, target), cf

    hist = []

    def obj(x):
        k, tig, g, sg = x
        if not (0.3 < k < 1.2 and -0.05 < tig < 1.5 and -0.3 < g < 0.5 and -0.2 < sg < 4.0):
            return 1e3
        e, _ = run_all(x)
        v = max(e.values()) + 0.2 * float(np.mean(list(e.values())))
        hist.append(v)
        return v

    t0 = time.time()
    res = minimize(obj, np.asarray(x0, float), method="Nelder-Mead",
                   options=dict(xatol=2e-3, fatol=0.02, maxfev=140,
                                initial_simplex=np.asarray(x0) + np.array(
                                    [[0, 0, 0, 0], [0.05, 0, 0, 0], [0, 0.2, 0, 0],
                                     [0, 0, 0.06, 0], [0, 0, 0, 0.6]])))
    x = res.x.copy()
    x[1] = max(x[1], 0.0); x[3] = max(x[3], 0.0)
    e, cf = run_all(x)
    tm, pm, fm = load_curve(name)
    curve = curve_err(tm, pm, fm, *run(motor(x, cf), name))
    out = dict(k=float(x[0]), t_ig=float(x[1]), throat_growth=float(x[2]), sigma_w=float(x[3]),
               cf_eff=float(cf), spec=e, worst=max(e.values()), err=curve, nfev=len(hist),
               s=time.time() - t0)
    print(name, "throat fit", {q: round(v, 4) for q, v in out.items()
                               if isinstance(v, float)}, {q: round(v, 1) for q, v in e.items()},
          "absP", round(curve["abs_P"], 1), flush=True)
    return out


if __name__ == "__main__" and "--fitg" in sys.argv:
    name = sys.argv[sys.argv.index("--fitg") + 1]
    j = json.load(open(os.path.join(OUT, f"q1d_fit_{name}.json")))["judge"]
    r = fit_throat(name, (j["k"], max(j["t_ig"], 0.05), 0.05, j["sigma_w"]))
    json.dump(r, open(os.path.join(OUT, f"throat_fit_{name}.json"), "w"), indent=1, default=float)
