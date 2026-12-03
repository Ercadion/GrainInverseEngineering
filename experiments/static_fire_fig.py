"""실측 vs 보정 모델 vs 역설계 결과 곡선 그림.

    PYTHONPATH=. python experiments/static_fire_fig.py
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

from static_fire_validation import (CURVES, D_THROAT, OUT, R_CORE, TESTS,  # noqa: E402
                                    _onset_trim, bates, build_motor, load_curve)


def ports(ax, best, color, label):
    th = np.linspace(0, 2 * np.pi, 721)
    a, b = np.atleast_1d(best["a"]), np.atleast_1d(best["b"])
    k = np.arange(1, len(a) + 1)[:, None]
    r = best["r0"] + (a[:, None] * np.cos(k * th)).sum(0) + (b[:, None] * np.sin(k * th)).sum(0)
    ax.plot(r * np.cos(th), r * np.sin(th), color=color, lw=1.4, label=label)


def main():
    at = np.pi * (D_THROAT / 2) ** 2
    names = list(CURVES)
    fig, ax = plt.subplots(len(names), 3, figsize=(15, 4.2 * len(names)))
    for i, n in enumerate(names):
        tm, pm, fm = load_curve(n)
        ax[i, 0].plot(tm, pm, "k-", lw=2.2, label="measured")
        ax[i, 1].plot(tm, fm, "k-", lw=2.2, label="measured")
        circ = plt.Circle((0, 0), 20.0, fill=False, color="0.6", lw=0.8)
        ax[i, 2].add_patch(circ)
        ports(ax[i, 2], dict(r0=R_CORE, a=[0.0], b=[0.0]), "k", "actual BATES")
        for arm, col in (("cal", "#2a6fdb"), ("raw", "#e0782f")):
            path = os.path.join(OUT, f"measured_{n}_{arm}.json")
            if not os.path.exists(path):
                continue
            r = json.load(open(path))
            m = build_motor(n, r["k"], r["cf_eff"])
            best = r["best"]
            with torch.no_grad():
                t, p, f, _ = m.simulate(torch.tensor(best["r0"]), torch.tensor(best["a"]),
                                        torch.tensor(best["b"]), TESTS[n]["L"],
                                        torch.tensor(best["a_throat"]))
            t, p, f = _onset_trim(t.numpy(), p.numpy(), f.numpy())
            lab = f"inverse, k={r['k']:.2f} ({'calibrated' if arm == 'cal' else 'Nakka as-is'})"
            ax[i, 0].plot(t, p, color=col, lw=1.4, label=lab)
            ax[i, 1].plot(t, f, color=col, lw=1.4, label=lab)
            ports(ax[i, 2], best, col, lab)
            if arm == "cal":   # 같은 보정 모델의 실제 BATES
                tb, pb, fb, _ = bates(m, TESTS[n]["L"], at)
                tb, pb, fb = _onset_trim(tb, pb, fb)
                ax[i, 0].plot(tb, pb, "--", color="0.45", lw=1.2, label="calibrated model, actual BATES")
                ax[i, 1].plot(tb, fb, "--", color="0.45", lw=1.2, label="calibrated model, actual BATES")
        ax[i, 0].set(xlabel="t [s]", ylabel="P abs [MPa]", title=f"{n}: pressure")
        ax[i, 1].set(xlabel="t [s]", ylabel="F [N]", title=f"{n}: thrust")
        ax[i, 2].set(title=f"{n}: port (case D40)", aspect="equal",
                     xlim=(-21, 21), ylim=(-21, 21))
        for a in ax[i]:
            a.legend(fontsize=7)
    fig.tight_layout()
    path = os.path.join(OUT, "static_fire_inverse.png")
    fig.savefig(path, dpi=140)
    print(path)


if __name__ == "__main__":
    main()
