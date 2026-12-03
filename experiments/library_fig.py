"""형상 DB 매칭 그림 — 목표 → 필요 A_b(w) → DB 후보 → 추력 곡선.

    (a) 목표가 요구하는 A_b(w) (`required_ab`) 와 top-3 후보의 A_b(w)
    (b) 목표 추력 vs 후보의 준정상 곡선(채점) vs ODE 곡선(판정)
    (c) 후보 포트 단면

    PYTHONPATH=. python experiments/library_fig.py --case T3
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                     # noqa: E402

torch.set_default_dtype(torch.float64)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from library_vs_multistart import build_case                        # noqa: E402
from gre.library.match import (compose_tables, match,                # noqa: E402
                               quasi_steady_curves, required_ab)

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
COLORS = ["#2a6fdb", "#e0782f", "#2f9e6b"]


def main(case):
    motor, target, th, c = build_case(case)
    res = match(target, motor, c["L"], th, top_k=3)
    lib = res["library"]
    tt = target.t.numpy()
    tf = target.f.numpy()
    tp = target.p.numpy() if target.p is not None else None
    req = required_ab(motor, tt, tf, th.area_mm2, p=tp)

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    win = req["window"]
    ax[0].plot(req["w"][win], req["ab"][win] / 1e3, "k-", lw=2.4, label="target (required)")
    for j, cand in enumerate(res["candidates"]):
        sub = lib.subset([cand.index])
        w, ab, _ = compose_tables(sub, motor.ds.r_outer, c["L"], motor.ends_burn)
        ax[0].plot(w[0], ab[0] / 1e3, color=COLORS[j], lw=1.4, label=cand.label)
        tq, pq, fq, _ = quasi_steady_curves(motor, w, ab, cand.a_throat)
        ax[1].plot(tq[0], fq[0], "--", color=COLORS[j], lw=1.2)
        with torch.no_grad():
            mk = lambda v: torch.tensor(np.asarray(v, float) if len(np.atleast_1d(v)) else [0.0])
            t, p, f, _ = motor.simulate(torch.tensor(cand.r0), mk(cand.a), mk(cand.b),
                                        c["L"], torch.tensor(cand.a_throat))
        ax[1].plot(t.numpy(), f.numpy(), color=COLORS[j], lw=1.4,
                   label=f"#{j + 1} (QS worst spec err {max(cand.errors_pct.values()):.1f} %)")
        th_ = np.linspace(0, 2 * np.pi, 721)
        k = np.arange(1, len(cand.a) + 1)[:, None]
        r = cand.r0 + ((np.asarray(cand.a)[:, None] * np.cos(k * th_)).sum(0)
                       + (np.asarray(cand.b)[:, None] * np.sin(k * th_)).sum(0)
                       if len(cand.a) else 0.0)
        ax[2].plot(r * np.cos(th_) + 2.3 * motor.ds.r_outer * j, r * np.sin(th_),
                   color=COLORS[j], lw=1.4)
        circ = plt.Circle((2.3 * motor.ds.r_outer * j, 0), motor.ds.r_outer,
                          fill=False, color="0.6", lw=0.8)
        ax[2].add_patch(circ)
    ax[1].plot(tt, tf, "k-", lw=2.4, label="target", zorder=0)
    ax[0].set(xlabel="web w [mm]", ylabel="A_b [10³ mm²]",
              title="(a) required A_b(w) vs DB candidates")
    ax[1].set(xlabel="t [s]", ylabel="F [N]",
              title="(b) thrust: dashed = quasi-steady score, solid = ODE")
    ax[1].set_xlim(0.0, 1.25 * float(tt[-1]))
    ax[2].set(title="(c) candidate ports (case circle grey)", aspect="equal")
    ax[2].axis("off")
    ax[0].legend(fontsize=7)
    ax[1].legend(fontsize=7)
    # 제목은 영문 — 한글 글꼴이 없는 환경에서 글자가 깨지지 않게
    fig.suptitle(f"{case}: case D{c['d']:.0f} x {len(c['L'])} seg, "
                 f"throat D{2 * np.sqrt(th.area_mm2 / np.pi):.2f} mm — DB {res['n_entries']} entries, top-3 by "
                 f"quasi-steady spec score")
    fig.tight_layout()
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"library_match_{case}.png")
    fig.savefig(path, dpi=150)
    print(path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="T3")
    main(ap.parse_args().case)
