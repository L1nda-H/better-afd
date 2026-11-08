#!/usr/bin/env python3
"""Plot colocated vs AFD vs AFD+DBO side by side, one column per workload.

  python3 scripts/plot_comparison.py <colocated_dir> <afd_dir> <afd_dbo_dir> -o <output_dir> [-n 2000]

Each figure has one column per workload, so all three systems are directly comparable:
  throughput_vs_load.png    output tok/s vs offered req/s (dotted: offered token rate)
  latency_vs_load.png       p50 (dashed) and p99 (solid) TTFT, TPOT, end-to-end vs offered load
  pareto.png                p99 TTFT and p99 TPOT vs output throughput (labels: offered req/s)
  goodput_vs_load.png       goodput under the interactive and relaxed SLOs (from compare.py)
  relative_to_colocated.png throughput and p99 TPOT of each AFD variant divided by colocated's
  summary_bars.png          peak throughput and best goodput per workload and system
  plot_points.csv           every plotted value
Hollow markers flag points with failed requests or an incomplete status.
Needs matplotlib (the analysis env): `source env.sh analysis`.
"""
import argparse
import csv
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/better-afd-matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare import SLOS, cases, mean_point  # noqa: E402  (goodput/SLO logic lives there)

SYSTEMS = ("colocated", "afd", "afd_dbo")
NAMES = {"colocated": "Colocated", "afd": "AFD", "afd_dbo": "AFD + DBO"}
# Fixed categorical order (blue, orange, aqua), validated colorblind-safe for any pair;
# markers give a second, non-color cue.
COLORS = {"colocated": "#2a78d6", "afd": "#eb6834", "afd_dbo": "#1baf7a"}
MARKERS = {"colocated": "o", "afd": "s", "afd_dbo": "^"}
WORKLOAD_ORDER = ("chat", "prefill_heavy", "decode_heavy")
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 2,
    "lines.markersize": 6, "figure.facecolor": "white", "savefig.facecolor": "white",
})


def workload_info(name):
    """'chat_in256_out256' -> ('chat', 256, 256)."""
    base, rest = name.rsplit("_in", 1)
    inp, out = rest.split("_out")
    return base, int(inp), int(out)


def load(dirs, num_requests):
    points = []
    for system, path in dirs.items():
        found = cases(path, num_requests)
        if not found:
            sys.exit(f"Error: no benchmark cases in {path}")
        for key in sorted(found):
            p = mean_point(system, key, found[key])
            p["workload_name"], p["input_len"], p["output_len"] = workload_info(key[0])
            p["ok"] = p["failed"] == 0 and p["status"] == "complete"
            points.append(p)
        print(f"{system}: {len(found)} points from {path}")
    return points


def workloads(points):
    present = {p["workload"] for p in points}
    rank = {w: i for i, w in enumerate(WORKLOAD_ORDER)}
    return sorted(present, key=lambda w: (rank.get(workload_info(w)[0], 99), w))


def series(points, system, workload, key):
    rows = sorted((p for p in points if p["system"] == system and p["workload"] == workload
                   and p.get(key) is not None), key=lambda p: p["rate"])
    return rows


def plot_line(ax, rows, x, y, system, style="-", label=True, alpha=1.0):
    if not rows:
        return
    ax.plot([r[x] for r in rows], [r[y] for r in rows], style, color=COLORS[system],
            marker=MARKERS[system], alpha=alpha, label=NAMES[system] if label else None)
    bad = [r for r in rows if not r["ok"]]
    if bad:  # Hollow ring over points with failures.
        ax.scatter([r[x] for r in bad], [r[y] for r in bad], s=70, facecolors="white",
                   edgecolors=COLORS[system], linewidths=1.5, zorder=5)


def column_title(w):
    name, inp, out = workload_info(w)
    return f"{name}  ({inp} in / {out} out)"


def grid(nrows, ncols, height=3.2):
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, height * nrows), squeeze=False)
    return fig, axes


def finish(fig, axes, title, out, stem, note=None):
    handles, labels = axes[0][0].get_legend_handles_labels()
    seen = dict(zip(labels, handles))
    h = fig.get_figheight()  # Header spacing in inches, so it is the same at any figure height.
    fig.suptitle(title, y=1 - 0.05 / h, va="top", fontsize=12, color=INK)
    fig.legend(seen.values(), seen.keys(), loc="upper center", ncol=len(seen),
               bbox_to_anchor=(0.5, 1 - 0.35 / h), fontsize=9)
    for ax in axes.flat:
        if ax.get_yscale() == "log":  # Plain numbers instead of 2x10^0 on log axes.
            ax.yaxis.set_major_formatter(LOG_FMT)
            ax.yaxis.set_minor_formatter(LOG_FMT)
    if note:
        fig.text(0.5, 0.005, note, ha="center", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.03 if note else 0, 1, 1 - 0.75 / h))
    for fmt in FORMATS:
        path = out / f"{stem}.{fmt}"
        fig.savefig(path, dpi=180, bbox_inches="tight")
        print(f"Wrote {path}")
    plt.close(fig)


LOG_FMT = FuncFormatter(lambda v, _: f"{v:g}" if f"{v:.1g}"[0] in "1235" else "")


FAIL_NOTE = "Hollow markers: points with failed requests or an incomplete run."


def fig_throughput(points, ws, out):
    fig, axes = grid(1, len(ws))
    for ax, w in zip(axes[0], ws):
        for s in SYSTEMS:
            plot_line(ax, series(points, s, w, "tok_s"), "rate", "tok_s", s)
        rates = sorted({p["rate"] for p in points if p["workload"] == w})
        out_len = workload_info(w)[2]
        ax.plot(rates, [r * out_len for r in rates], ":", color=MUTED, lw=1.2, label="Offered tokens/s")
        ax.set(title=column_title(w), xlabel="Offered load (req/s)", ylabel="Output tokens/s")
        ax.set_ylim(bottom=0)
    finish(fig, axes, "Output throughput vs offered load", out, "throughput_vs_load", FAIL_NOTE)


def fig_latency(points, ws, out):
    metrics = [("ttft", "TTFT (ms)"), ("tpot", "TPOT (ms/token)"), ("e2e", "End-to-end latency (ms)")]
    fig, axes = grid(len(metrics), len(ws))
    for row, (m, label) in zip(axes, metrics):
        for ax, w in zip(row, ws):
            for s in SYSTEMS:
                plot_line(ax, series(points, s, w, f"{m}_p99"), "rate", f"{m}_p99", s)
                plot_line(ax, series(points, s, w, f"{m}_p50"), "rate", f"{m}_p50", s,
                          style="--", label=False, alpha=0.55)
            ax.set_yscale("log")
            ax.set(xlabel="Offered load (req/s)", ylabel=label)
            if m == "ttft":
                ax.set_title(column_title(w))
            if m in ("ttft", "tpot"):
                limit = SLOS["interactive"][0 if m == "ttft" else 1]
                ax.axhline(limit, color=MUTED, lw=0.8, ls=":")
                ax.annotate("interactive SLO", (ax.get_xlim()[0], limit), xytext=(4, 3),
                            textcoords="offset points", fontsize=7, color=MUTED)
    finish(fig, axes, "Latency vs offered load (solid: p99, dashed: p50; log scale)", out,
           "latency_vs_load", FAIL_NOTE)


def fig_pareto(points, ws, out):
    metrics = [("ttft_p99", "p99 TTFT (ms)"), ("tpot_p99", "p99 TPOT (ms/token)")]
    fig, axes = grid(len(metrics), len(ws))
    for row, (m, label) in zip(axes, metrics):
        for ax, w in zip(row, ws):
            for s in SYSTEMS:
                rows = series(points, s, w, m)
                plot_line(ax, rows, "tok_s", m, s)
                for r in rows:
                    ax.annotate(f"{r['rate']:g}", (r["tok_s"], r[m]), xytext=(4, 3),
                                textcoords="offset points", fontsize=6.5, color=MUTED)
            ax.set_yscale("log")
            ax.set(xlabel="Output tokens/s", ylabel=label)
            if m == "ttft_p99":
                ax.set_title(column_title(w))
    finish(fig, axes, "Latency–throughput trade-off (down and right is better)", out, "pareto",
           "Point labels: offered req/s. " + FAIL_NOTE)


def fig_goodput(points, ws, out):
    fig, axes = grid(len(SLOS), len(ws))
    for i, (row, (name, (ttft, tpot))) in enumerate(zip(axes, SLOS.items())):
        for ax, w in zip(row, ws):
            for s in SYSTEMS:
                plot_line(ax, series(points, s, w, f"goodput_{name}"), "rate", f"goodput_{name}", s)
            ax.set(xlabel="Offered load (req/s)",
                   ylabel=f"Goodput, {name} (tok/s)")
            ax.set_ylim(bottom=0)
            if i == 0:
                ax.set_title(column_title(w))
            ax.text(0.02, 0.95, f"TTFT ≤ {ttft:g} ms, TPOT ≤ {tpot:g} ms", transform=ax.transAxes,
                    fontsize=7.5, color=MUTED, va="top")
    finish(fig, axes, "Goodput: output tokens/s from requests meeting both SLO limits", out,
           "goodput_vs_load", FAIL_NOTE)


def fig_relative(points, ws, out):
    metrics = [("tok_s", "Throughput ÷ colocated"), ("tpot_p99", "p99 TPOT ÷ colocated"),
               ("ttft_p99", "p99 TTFT ÷ colocated")]
    base = {(p["workload"], p["rate"]): p for p in points if p["system"] == "colocated"}
    fig, axes = grid(len(metrics), len(ws))
    for row, (m, label) in zip(axes, metrics):
        for ax, w in zip(row, ws):
            for s in SYSTEMS[1:]:
                rows = []
                for p in series(points, s, w, m):
                    b = base.get((w, p["rate"]))
                    if b and b.get(m):
                        rows.append(dict(p, ratio=p[m] / b[m], ok=p["ok"] and b["ok"]))
                plot_line(ax, rows, "rate", "ratio", s)
            ax.axhline(1, color=MUTED, lw=1, label="Colocated (= 1)")
            ax.set(xlabel="Offered load (req/s)", ylabel=label)
            if m != "tok_s":
                ax.set_yscale("log")
            if m == "tok_s":
                ax.set_title(column_title(w))
    finish(fig, axes, "AFD variants relative to colocated at the same offered load", out,
           "relative_to_colocated",
           "Throughput: above 1 is better. Latency: below 1 is better. "
           "Hollow: either system had failures at that point.")


def fig_summary(points, ws, out):
    metrics = [("tok_s", "Peak output tokens/s")] + [
        (f"goodput_{n}", f"Best goodput, {n} SLO (tok/s)") for n in SLOS]
    fig, axes = grid(1, len(metrics), height=3.6)
    width = 0.8 / len(SYSTEMS)
    for ax, (m, label) in zip(axes[0], metrics):
        for i, s in enumerate(SYSTEMS):
            vals = [max((p[m] for p in points if p["system"] == s and p["workload"] == w), default=0)
                    for w in ws]
            xs = [j + (i - (len(SYSTEMS) - 1) / 2) * width for j in range(len(ws))]
            bars = ax.bar(xs, vals, width * 0.92, color=COLORS[s], label=NAMES[s])
            ax.bar_label(bars, fmt="%.0f", fontsize=6.5, color=MUTED, padding=2)
        ax.set_xticks(range(len(ws)), [workload_info(w)[0] for w in ws])
        ax.set(title=label)
        ax.grid(axis="x", visible=False)
    finish(fig, axes, "Best result per workload across all offered loads", out, "summary_bars")


FORMATS = ["png"]


def main():
    global FORMATS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for s in SYSTEMS:
        ap.add_argument(s, type=Path, help=f"{s} experiment folder")
    ap.add_argument("-o", "--output-dir", type=Path, required=True)
    ap.add_argument("-n", "--num-requests", type=int, default=None,
                    help="Use only cases of this size (default: all but pilots)")
    ap.add_argument("--formats", nargs="+", choices=("png", "pdf", "svg"), default=["png"])
    a = ap.parse_args()
    FORMATS = a.formats
    a.output_dir.mkdir(parents=True, exist_ok=True)
    points = load({s: getattr(a, s) for s in SYSTEMS}, a.num_requests)
    ws = workloads(points)
    fields = list(dict.fromkeys(k for p in points for k in p))
    with open(a.output_dir / "plot_points.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(points)
    for make in (fig_throughput, fig_latency, fig_pareto, fig_goodput, fig_relative, fig_summary):
        make(points, ws, a.output_dir)


if __name__ == "__main__":
    main()
