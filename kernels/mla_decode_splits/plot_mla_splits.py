#!/usr/bin/env python3
"""Figure for the MLA decode split sweep: speedup of the best split count over
the served default (8) per batch x context, and time vs split count for a
chat-like context. Reads results/mla_splits.csv; also writes
results/best_splits.json (best split count per batch and context).

  python3 kernels/mla_decode_splits/plot_mla_splits.py [--formats png pdf] [--context 512]
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
RAMP = ["#f4a06e", "#eb6834", "#a8400f"]  # validated ordinal ramp, light -> dark = larger batch
MARKERS = ["v", "s", "^"]
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 2,
    "lines.markersize": 5, "figure.facecolor": "white", "savefig.facecolor": "white",
})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--formats", nargs="+", default=["png", "pdf"])
    ap.add_argument("--context", type=int, default=512, help="context for the right panel (chat is ~256-512)")
    ap.add_argument("--batches", type=int, nargs=3, default=[8, 128, 512], help="three batch sizes for the right panel")
    a = ap.parse_args()
    rows = [{k: (v if k == "gpu" else float(v)) for k, v in r.items()}
            for r in csv.DictReader(open(HERE / "results" / "mla_splits.csv"))]
    gpu, served = rows[0]["gpu"], int(rows[0]["served_splits"])
    t = defaultdict(dict)  # (B, L) -> {splits: us}
    for r in rows:
        t[(int(r["batch"]), int(r["context"]))][int(r["splits"])] = r["us"]
    Bs = sorted({b for b, _ in t})
    Ls = sorted({l for _, l in t})
    speed = np.zeros((len(Bs), len(Ls)))
    best = {}
    for i, B in enumerate(Bs):
        for j, L in enumerate(Ls):
            s_best = min(t[(B, L)], key=t[(B, L)].get)
            speed[i, j] = t[(B, L)][served] / t[(B, L)][s_best]
            best.setdefault(str(B), {})[str(L)] = s_best
    (HERE / "results" / "best_splits.json").write_text(json.dumps(
        {"gpu": gpu, "served_splits": served, "best_splits[batch][context]": best}, indent=2) + "\n")

    fig, (left, right) = plt.subplots(1, 2, figsize=(9.5, 3.8), constrained_layout=True,
                                      gridspec_kw={"width_ratios": [1.1, 1]})
    im = left.imshow(speed, cmap="Oranges", vmin=1, vmax=max(1.05, speed.max()), aspect="auto", origin="lower")
    left.grid(False)
    left.set_xticks(range(len(Ls)), [f"{l}" for l in Ls])
    left.set_yticks(range(len(Bs)), [f"{b}" for b in Bs])
    left.set_xlabel("Context length per request (tokens)")
    left.set_ylabel("Decode batch size per GPU")
    left.set_title(f"Best split count vs served default ({served})")
    for i in range(len(Bs)):
        for j in range(len(Ls)):
            v = speed[i, j]
            dark = (v - 1) / max(1e-9, speed.max() - 1) > 0.55
            left.text(j, i, f"×{v:.2f}\n{best[str(Bs[i])][str(Ls[j])]} split" + ("" if best[str(Bs[i])][str(Ls[j])] == 1 else "s"), ha="center", va="center",
                      fontsize=6.5, color="white" if dark else INK)
    fig.colorbar(im, ax=left, shrink=0.85, label="Kernel speedup (×)")

    L = a.context if a.context in Ls else Ls[0]
    for k, B in enumerate(a.batches):
        if (B, L) not in t:
            continue
        s = sorted(t[(B, L)])
        right.plot(s, [t[(B, L)][x] / t[(B, L)][served] for x in s], "-", color=RAMP[k], marker=MARKERS[k],
                   label=f"batch {B}")
    right.axhline(1, color=MUTED, lw=1, ls=":")
    right.axvline(served, color=MUTED, lw=1, ls="--")
    right.annotate(f"served today ({served})", (served, right.get_ylim()[1]), textcoords="offset points",
                   xytext=(4, -10), fontsize=8, color=MUTED)
    right.set_xscale("log", base=2)
    right.set_xticks(sorted({int(r["splits"]) for r in rows}), [str(int(x)) for x in sorted({r["splits"] for r in rows})])
    right.set_xlabel("KV split count (num_kv_splits)")
    right.set_ylabel(f"Kernel time relative to {served} splits")
    right.set_title(f"Time vs split count at {L}-token context")
    right.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    fig.suptitle(f"Tuning the TRITON_MLA decode split count for DeepSeek-V2-Lite on {gpu}", fontsize=10, color=INK)
    out = HERE / "results"
    for fmt in a.formats:
        fig.savefig(out / f"mla_decode_splits.{fmt}", dpi=200)
    print("wrote", ", ".join(str(out / f"mla_decode_splits.{fmt}") for fmt in a.formats), "and best_splits.json")


if __name__ == "__main__":
    main()
