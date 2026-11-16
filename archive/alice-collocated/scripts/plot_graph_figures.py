#!/usr/bin/env python3
"""Draw the poster figures from compare.py output.

  python plot_graph_figures.py <matched_dir> <tuned_dir> -o <figure_dir>

matched_dir holds AFD and colocated on identical flags; tuned_dir adds colocated at its own best
settings (its AFD rows are the same runs as matched). Writes one Pareto figure per workload and
goodput.png. Overloaded points stay on the plot: TTFT and end-to-end use a log axis so they fit.
"""
import argparse, csv, os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/better-afd-matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter

INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"
SERIES = {"afd": ("AFD (2A + 2F)", "#2a78d6", "o", "-"),
          "matched": ("Colocated, matched", "#eb6834", "s", "-"),
          "tuned": ("Colocated, tuned", "#1baf7a", "^", "--")}
WORKLOADS = {"chat_in256_out256": ("chat", "Chat: 256 input / 256 output tokens"),
             "decode_heavy_in128_out512": ("decode_heavy", "Decode-heavy: 128 input / 512 output tokens"),
             "prefill_heavy_in2048_out128": ("prefill_heavy", "Prefill-heavy: 2048 input / 128 output tokens")}
PANELS = [("ttft_p50", "P50 TTFT (ms)", True), ("tpot_p50", "P50 TPOT (ms/token)", False),
          ("e2e_p50", "P50 end-to-end latency (ms)", True)]
LABELED = {2, 16, 64, 128}
plt.rcParams.update({"font.size": 13, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE})


def load(directory):
    with open(Path(directory) / "points.csv") as f:
        return [{k: (v if k in ("system", "workload", "status") else float(v)) for k, v in r.items()}
                for r in csv.DictReader(f)]


def series(matched, tuned):
    return {"afd": [p for p in matched if p["system"] == "afd"],
            "matched": [p for p in matched if p["system"] == "colocated"],
            "tuned": [p for p in tuned if p["system"] == "colocated"]}


def thousands(ax, axis="x"):
    target = getattr(ax, axis + "axis")
    target.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    target.set_minor_formatter(NullFormatter())


def pareto(data, workload, stem, title, out):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    for ax, (key, label, log) in zip(axes, PANELS):
        for name, (legend, color, marker, style) in SERIES.items():
            rows = sorted((p for p in data[name] if p["workload"] == workload), key=lambda p: p["rate"])
            if not rows:
                continue
            x, y = [p["tok_s"] for p in rows], [p[key] for p in rows]
            ax.plot(x, y, style, color=color, lw=2, zorder=2)
            ax.scatter(x, y, s=64, color=color, marker=marker, edgecolor=SURFACE, linewidth=1.5, zorder=3, label=legend)
            if key == "tpot_p50":
                for p in rows:
                    if p["rate"] in LABELED:
                        ax.annotate(f"{p['rate']:g}", (p["tok_s"], p[key]), xytext=(5, 6), fontsize=10.5,
                                    textcoords="offset points", color=MUTED)
        if log:
            ax.set_yscale("log")
            thousands(ax, "y")
        ax.set_xlim(left=0)
        thousands(ax)
        ax.grid(color=GRID, lw=.8)
        ax.set_axisbelow(True)
        ax.set_xlabel("Output throughput (tokens/s)")
        ax.set_ylabel(label)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(.5, .925))
    fig.suptitle(title, fontsize=16, y=.99)
    fig.text(.5, .005, "Point labels (middle panel): offered requests/s", ha="center", fontsize=11, color=MUTED)
    fig.tight_layout(rect=(0, .03, 1, .87))
    fig.savefig(out / f"{stem}_pareto.png", dpi=220)
    plt.close(fig)


def goodput(data, out):
    names = list(SERIES)
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    width = .26
    for i, (workload, (_, title)) in enumerate(WORKLOADS.items()):
        for j, name in enumerate(names):
            rows = [p for p in data[name] if p["workload"] == workload]
            if not rows:
                continue
            best = max(rows, key=lambda p: p["goodput_interactive"])
            x = i + (j - 1) * (width + .015)
            ax.bar(x, best["goodput_interactive"], width, color=SERIES[name][1],
                   label=SERIES[name][0] if i == 0 else None)
            ax.annotate(f"{best['goodput_interactive']:,.0f}\n(r{best['rate']:g})", (x, best["goodput_interactive"]),
                        xytext=(0, 3), textcoords="offset points", ha="center", fontsize=10.5, color=INK)
    ax.set_xticks(range(3), [t.split(":")[0] for _, t in WORKLOADS.values()])
    ax.tick_params(axis="x", length=0, labelcolor=INK)
    ax.set_ylabel("Best goodput (output tokens/s)")
    thousands(ax, "y")
    ax.grid(axis="y", color=GRID, lw=.8)
    ax.set_axisbelow(True)
    ax.margins(y=.14)
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(.5, .925))
    fig.suptitle("Goodput at TTFT ≤ 500 ms and TPOT ≤ 50 ms", fontsize=16, y=.985)
    fig.tight_layout(rect=(0, 0, 1, .86))
    fig.savefig(out / "goodput.png", dpi=220)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("matched", type=Path)
    ap.add_argument("tuned", type=Path)
    ap.add_argument("-o", "--output-dir", type=Path, required=True)
    a = ap.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    data = series(load(a.matched), load(a.tuned))
    for workload, (stem, title) in WORKLOADS.items():
        pareto(data, workload, stem, title, a.output_dir)
    goodput(data, a.output_dir)


if __name__ == "__main__":
    main()
