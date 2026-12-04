"""4 시험: 실측 vs 0-차원 보정 vs 준 1-차원(점화 전파) 보정 압력 곡선 + 역설계 포트.

    PYTHONPATH=. python experiments/static_fire_q1d_fig.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                     # noqa: E402
import numpy as np                                                  # noqa: E402
import torch                                                        # noqa: E402

from static_fire_q1d import AT, q1d_motor, run                       # noqa: E402
from static_fire_validation import (CURVES, OUT, R_CORE, TESTS,       # noqa: E402
                                    _onset_trim, build_motor, load_curve)


def port(ax, best, color, label, lw=1.4):
    th = np.linspace(0, 2 * np.pi, 721)
    a, b = np.atleast_1d(best["a"]), np.atleast_1d(best["b"])
    k = np.arange(1, len(a) + 1)[:, None]
    r = best["r0"] + (a[:, None] * np.cos(k * th)).sum(0) + (b[:, None] * np.sin(k * th)).sum(0)
    ax.plot(r * np.cos(th), r * np.sin(th), color=color, lw=lw, label=label)


def main():
    names = list(CURVES)
    fig, ax = plt.subplots(len(names), 3, figsize=(15, 3.7 * len(names)),
                           gridspec_kw=dict(width_ratios=[1.25, 1.25, 0.8]))
    for i, n in enumerate(names):
        fit = json.load(open(os.path.join(OUT, f"q1d_fit_{n}.json")))
        tm, pm, fm = load_curve(n)
        for j, (y, lab) in enumerate(((pm, "P abs [MPa]"), (fm, "F [N]"))):
            ax[i, j].plot(tm, y, "k-", lw=2.0, label="measured")
        f0 = fit["0d"]
        fj = fit.get("judge")
        f1 = fj if fj is not None else fit["q1d"]
        t0, p0, ff0 = run(build_motor(n, f0["k"], f0["cf_eff"]), n)
        t1, p1, ff1 = run(q1d_motor(n, f1["k"], f1["t_ig"], f1["alpha"], f1["cf_eff"],
                                    f1.get("sigma_w", 0.0)), n)
        w0 = max(fit["0d_spec"].values()) if "0d_spec" in fit else f0["err"]["abs_P"]
        l0 = f"0-D fit k={f0['k']:.2f} (BATES worst spec {w0:.1f}%)"
        l1 = (f"ign.+erosive+web-σ fit k={f1['k']:.2f}, T_ig={f1['t_ig']:.2f}s, "
              f"σw={f1.get('sigma_w', 0):.2f}mm (worst spec {f1.get('worst', 0):.1f}%)")
        ax[i, 0].plot(t0, p0, "--", color="#e0782f", lw=1.3, label=l0)
        ax[i, 0].plot(t1, p1, color="#2a6fdb", lw=1.5, label=l1)
        ax[i, 1].plot(t0, ff0, "--", color="#e0782f", lw=1.3, label="0-D fit")
        ax[i, 1].plot(t1, ff1, color="#2a6fdb", lw=1.5, label="ign.+erosive+web-σ fit")
        ax[i, 2].add_patch(plt.Circle((0, 0), 20.0, fill=False, color="0.6", lw=0.8))
        port(ax[i, 2], dict(r0=R_CORE, a=[0.0], b=[0.0]), "k", "actual BATES", lw=2.0)
        for path, col, lab in ((f"measured_{n}_cal_tol5.json", "#e0782f", "inverse 0-D (5%)"),
                               (f"q1d_inverse_{n}_tol5.json", "#9aa0a6", "inverse ign.+erosive (5%)"),
                               (f"q1d_inverse_{n}_tol5_judge.json", "#2a6fdb",
                                "inverse +web-σ, spec-fit (5%)")):
            pth = os.path.join(OUT, path)
            if os.path.exists(pth):
                r = json.load(open(pth))
                ok = "pass" if r["judged"]["in_set"] else f"miss {r['judged']['gap']:.1f}pp"
                port(ax[i, 2], r["best"], col, f"{lab}: {ok}")
        ax[i, 0].set(xlabel="t [s]", ylabel="P abs [MPa]", title=f"{n}: pressure")
        ax[i, 1].set(xlabel="t [s]", ylabel="F [N]", title=f"{n}: thrust")
        ax[i, 2].set(title=f"{n}: port", aspect="equal", xlim=(-21, 21), ylim=(-21, 21))
        for a in ax[i]:
            a.legend(fontsize=6.5, loc="lower center")
    fig.tight_layout()
    path = os.path.join(OUT, "static_fire_q1d_judge.png")
    fig.savefig(path, dpi=130)
    print(path)


if __name__ == "__main__":
    main()
