#!/usr/bin/env python3
"""Figure for the fused-MoE tuning: default vs tuned kernel time, and the speedup,
per token count, for each expert count per GPU. Reads results/fused_moe_E*.csv.

  python3 kernels/fused_moe_tuning/plot_fused_moe.py [--formats png pdf]
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

HERE = Path(__file__).resolve().parent
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
# Ordinal by experts per GPU (the poster's FFN-split orange ramp, validated ordinal).
SERIES = {16: ("#f4a06e", "v", "E=16 · colocated DP4/EP4"),
          32: ("#eb6834", "s", "E=32 · AFD 2A/2F (2 FFN GPUs)"),
          64: ("#a8400f", "^", "E=64 · AFD 3A/1F (1 FFN GPU)")}
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 2,
    "lines.markersize": 5, "figure.facecolor": "white", "savefig.facecolor": "white",
})
POW2 = FuncFormatter(lambda v, _: f"{v:g}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--formats", nargs="+", default=["png", "pdf"])
    a = ap.parse_args()
    data = {}
    for E in SERIES:
        f = HERE / "results" / f"fused_moe_E{E}.csv"
        if f.exists():
            data[E] = [{k: float(v) for k, v in r.items() if k in ("M", "default_us", "tuned_us", "speedup")}
                       for r in csv.DictReader(open(f))]
    if not data:
        raise SystemExit("no results/fused_moe_E*.csv yet; run tune_fused_moe.py first")
    gpu = next(csv.DictReader(open(HERE / "results" / f"fused_moe_E{next(iter(data))}.csv")))["gpu"]

    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.4), constrained_layout=True)
    for E, rows in data.items():
        color, marker, _ = SERIES[E]
        m = [r["M"] for r in rows]
        left.plot(m, [r["default_us"] for r in rows], "--", color=color, lw=1.5, alpha=0.8)
        left.plot(m, [r["tuned_us"] for r in rows], "-", color=color, marker=marker)
        right.plot(m, [r["speedup"] for r in rows], "-", color=color, marker=marker)
    for ax in (left, right):
        ax.set_xscale("log", base=2)
        ax.xaxis.set_major_formatter(POW2)
        ax.set_xlabel("Tokens in the MoE batch on one GPU (M)")
    left.set_yscale("log")
    left.set_ylabel("Fused-MoE kernel time (µs)")
    left.set_title("Kernel time: tuned (solid) vs vLLM default (dashed)")
    right.axhline(1, color=MUTED, lw=1, ls=":")
    right.set_ylabel("Speedup over vLLM default (×)")
    right.set_title("Speedup from tuning tile configs")
    handles = [Line2D([], [], color=c, marker=mk, label=lab) for E, (c, mk, lab) in SERIES.items() if E in data]
    handles += [Line2D([], [], color=MUTED, ls="--", lw=1.5, label="vLLM default config")]
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), fontsize=8)
    fig.suptitle(f"Tuning vLLM's Triton fused-MoE kernel for DeepSeek-V2-Lite (BF16, top-6 of 64 experts) on {gpu}",
                 fontsize=10, color=INK)
    out = HERE / "results"
    for fmt in a.formats:
        fig.savefig(out / f"fused_moe_tuning.{fmt}", dpi=200)
    print("wrote", ", ".join(str(out / f"fused_moe_tuning.{fmt}") for fmt in a.formats))


if __name__ == "__main__":
    main()
