#!/usr/bin/env python3
"""Plot colocated vs AFD vs AFD+DBO side by side, one column per workload.

  python3 scripts/plot_comparison.py <colocated_dir> <afd_dir> <afd_dbo_dir> -o <output_dir> [-n 2000]

Each figure has one column per workload, so all three systems are directly comparable:
  throughput_vs_load.png    output tok/s vs offered req/s (dotted: offered token rate)
  latency_vs_load.png       p99 TTFT, TPOT and end-to-end latency vs offered load
  pareto.png                p99 TTFT and p99 TPOT vs output throughput (labels: offered req/s)
  slo_attainment.png        % of requests meeting the interactive and relaxed SLOs vs offered load
  relative_to_colocated.png throughput and p99 latency of each AFD variant divided by colocated's
  summary_bars.png          peak throughput and the highest offered load meeting each SLO
  plot_points.csv           every plotted value, with the saturation flag

Saturation: a point is saturated when the system delivers less than SATURATION of the offered
output tokens/s while requests are still arriving (compare.py's steady_tok_s). Past that, requests
queue, so latency and SLO attainment mostly reflect how long the run was (num_requests), not the
system; those points are drawn faded. Throughput past saturation is still the system's capacity.

SLO capacity: the highest offered load at which, together with every lower load, at least
ATTAINMENT of requests met both SLO limits. Only the tested rates count, so it is a lower bound.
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
from matplotlib.lines import Line2D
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
SATURATION = 0.9   # Delivered / offered output tokens/s below this = saturated.
ATTAINMENT = 0.9   # Share of requests that must meet the SLO for the capacity bars.
FADE = 0.3
FORMATS = ["png"]

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 2,
    "lines.markersize": 6, "figure.facecolor": "white", "savefig.facecolor": "white",
})
LOG_FMT = FuncFormatter(lambda v, _: f"{v:g}" if f"{v:.1g}"[0] in "1235" else "")
SAT_NOTE = (f"Faded: saturated points (under {SATURATION:.0%} of offered tokens/s delivered); "
            "their latency mostly reflects queueing for the length of the run.")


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
            p["offered_tok_s"] = p["rate"] * p["output_len"]
            p["saturated"] = p["steady_tok_s"] < SATURATION * p["offered_tok_s"]
            for name in SLOS:
                p[f"attain_pct_{name}"] = 100 * p[f"good_frac_{name}"]
            points.append(p)
        print(f"{system}: {len(found)} points from {path}")
    return points


def workloads(points):
    present = {p["workload"] for p in points}
    rank = {w: i for i, w in enumerate(WORKLOAD_ORDER)}
    return sorted(present, key=lambda w: (rank.get(workload_info(w)[0], 99), w))


def series(points, system, workload, key):
    return sorted((p for p in points if p["system"] == system and p["workload"] == workload
                   and p.get(key) is not None), key=lambda p: p["rate"])


def plot_line(ax, rows, x, y, system, fade=True, label=True):
    """Solid up to the first saturated point, faded after it (when fade is set)."""
    if not rows:
        return
    cut = next((i for i, r in enumerate(rows) if r["saturated"]), len(rows)) if fade else len(rows)
    xs, ys = [r[x] for r in rows], [r[y] for r in rows]
    kw = dict(color=COLORS[system], marker=MARKERS[system])
    ax.plot(xs[:cut], ys[:cut], "-", label=NAMES[system] if label else None, **kw)
    if cut < len(rows):  # Join the last unsaturated point to the faded tail.
        start = max(cut - 1, 0)
        ax.plot(xs[start:], ys[start:], "-", alpha=FADE, lw=1.5,
                label=None if cut or not label else NAMES[system], **kw)
    bad = [r for r in rows if not r["ok"]]
    if bad:  # Hollow ring over points with failures.
        ax.scatter([r[x] for r in bad], [r[y] for r in bad], s=70, facecolors="white",
                   edgecolors=COLORS[system], linewidths=1.5, zorder=5)


def column_title(w):
    name, inp, out = workload_info(w)
    return f"{name}  ({inp} in / {out} out)"


def grid(nrows, ncols, height=3.2):
    return plt.subplots(nrows, ncols, figsize=(4.6 * ncols, height * nrows), squeeze=False)


def legend_handles(extra=()):
    handles = [Line2D([], [], color=COLORS[s], marker=MARKERS[s], label=NAMES[s]) for s in SYSTEMS]
    return handles + list(extra)


FADED = Line2D([], [], color=MUTED, marker="o", alpha=FADE, lw=1.5, label="Saturated")


def finish(fig, axes, title, out, stem, note=None, handles=None):
    handles = handles or legend_handles()
    h = fig.get_figheight()  # Header spacing in inches, so it is the same at any figure height.
    fig.suptitle(title, y=1 - 0.05 / h, va="top", fontsize=12, color=INK)
    fig.legend(handles=handles, loc="upper center", ncol=len(handles),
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
        fig.savefig(path, dpi=200, bbox_inches="tight")
        print(f"Wrote {path}")
    plt.close(fig)


def fig_throughput(points, ws, out):
    fig, axes = grid(1, len(ws))
    offered = Line2D([], [], color=MUTED, ls=":", lw=1.2, label="Offered tokens/s")
    for ax, w in zip(axes[0], ws):
        for s in SYSTEMS:
            plot_line(ax, series(points, s, w, "tok_s"), "rate", "tok_s", s, fade=False)
        rates = sorted({p["rate"] for p in points if p["workload"] == w})
        ax.plot(rates, [r * workload_info(w)[2] for r in rates], ":", color=MUTED, lw=1.2)
        ax.set(title=column_title(w), xlabel="Offered load (req/s)", ylabel="Output tokens/s")
        # Scale to the measured curves; the offered line may run off the top.
        ax.set_ylim(0, 1.15 * max(p["tok_s"] for p in points if p["workload"] == w))
    finish(fig, axes, "Output throughput vs offered load", out, "throughput_vs_load",
           "Where a curve leaves the dotted line, the system has saturated: it cannot keep up "
           "with the offered load.", legend_handles([offered]))


def slo_line(ax, value, text):
    ax.axhline(value, color=MUTED, lw=0.8, ls=":")
    ax.annotate(text, (1, value), xycoords=("axes fraction", "data"), xytext=(-2, 3),
                textcoords="offset points", ha="right", fontsize=7, color=MUTED)


def fig_latency(points, ws, out):
    metrics = [("ttft", "p99 TTFT (ms)"), ("tpot", "p99 TPOT (ms/token)"),
               ("e2e", "p99 end-to-end latency (ms)")]
    fig, axes = grid(len(metrics), len(ws))
    for row, (m, label) in zip(axes, metrics):
        for ax, w in zip(row, ws):
            for s in SYSTEMS:
                plot_line(ax, series(points, s, w, f"{m}_p99"), "rate", f"{m}_p99", s)
            ax.set_yscale("log")
            ax.set(xlabel="Offered load (req/s)", ylabel=label)
            if m == "ttft":
                ax.set_title(column_title(w))
            if m in ("ttft", "tpot"):
                slo_line(ax, SLOS["interactive"][0 if m == "ttft" else 1], "interactive SLO")
    finish(fig, axes, "p99 latency vs offered load (log scale)", out, "latency_vs_load",
           SAT_NOTE + " p50 values are in plot_points.csv.", legend_handles([FADED]))


def fig_pareto(points, ws, out):
    metrics = [("ttft_p99", "p99 TTFT (ms)"), ("tpot_p99", "p99 TPOT (ms/token)")]
    fig, axes = grid(len(metrics), len(ws))
    for row, (m, label) in zip(axes, metrics):
        for ax, w in zip(row, ws):
            for s in SYSTEMS:
                rows = series(points, s, w, m)
                plot_line(ax, rows, "tok_s", m, s)
                for r in rows:
                    if not r["saturated"]:  # Saturated points pile up; leave them unlabeled.
                        ax.annotate(f"{r['rate']:g}", (r["tok_s"], r[m]), xytext=(4, 3),
                                    textcoords="offset points", fontsize=6.5, color=MUTED)
            ax.set_yscale("log")
            ax.set(xlabel="Output tokens/s", ylabel=label)
            if m == "ttft_p99":
                ax.set_title(column_title(w))
    finish(fig, axes, "Latency–throughput trade-off (down and right is better)", out, "pareto",
           "Point labels: offered req/s. " + SAT_NOTE, legend_handles([FADED]))


def fig_attainment(points, ws, out):
    fig, axes = grid(len(SLOS), len(ws))
    for i, (row, (name, (ttft, tpot))) in enumerate(zip(axes, SLOS.items())):
        for ax, w in zip(row, ws):
            for s in SYSTEMS:
                plot_line(ax, series(points, s, w, f"attain_pct_{name}"), "rate",
                          f"attain_pct_{name}", s)
            slo_line(ax, 100 * ATTAINMENT, f"{ATTAINMENT:.0%} target")
            ax.set(xlabel="Offered load (req/s)",
                   ylabel=f"Meeting {name} SLO (%)\nTTFT ≤ {ttft:g} ms, TPOT ≤ {tpot:g} ms")
            ax.set_ylim(-3, 105)
            if i == 0:
                ax.set_title(column_title(w))
    finish(fig, axes, "SLO attainment: share of requests meeting both latency limits", out,
           "slo_attainment", SAT_NOTE, legend_handles([FADED]))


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
                        rows.append(dict(p, ratio=p[m] / b[m], ok=p["ok"] and b["ok"],
                                         saturated=p["saturated"] or b["saturated"]))
                plot_line(ax, rows, "rate", "ratio", s, fade=m != "tok_s")
            ax.axhline(1, color=MUTED, lw=1)
            ax.set(xlabel="Offered load (req/s)", ylabel=label)
            if m == "tok_s":
                ax.set_title(column_title(w))
            else:
                ax.set_yscale("log")
    colocated = Line2D([], [], color=MUTED, lw=1, label="Colocated (= 1)")
    handles = [h for h in legend_handles() if h.get_label() != NAMES["colocated"]]
    finish(fig, axes, "AFD variants relative to colocated at the same offered load", out,
           "relative_to_colocated",
           "Throughput: above 1 is better. Latency: below 1 is better; faded where either "
           "system is saturated.", handles + [colocated, FADED])


def slo_capacity(rows, name):
    """Highest tested rate where it and every lower rate meet the attainment target."""
    best = 0.0
    for r in sorted(rows, key=lambda r: r["rate"]):
        if r[f"good_frac_{name}"] < ATTAINMENT:
            break
        best = r["rate"]
    return best


def fig_summary(points, ws, out):
    panels = [("Peak output tokens/s", lambda rows: max(r["tok_s"] for r in rows), "%.0f")] + [
        (f"Highest load meeting {name} SLO (req/s)", lambda rows, n=name: slo_capacity(rows, n), "%g")
        for name in SLOS]
    fig, axes = grid(1, len(panels), height=3.6)
    width = 0.8 / len(SYSTEMS)
    for ax, (title, value, fmt) in zip(axes[0], panels):
        for i, s in enumerate(SYSTEMS):
            vals = [value([p for p in points if p["system"] == s and p["workload"] == w]) for w in ws]
            xs = [j + (i - (len(SYSTEMS) - 1) / 2) * width for j in range(len(ws))]
            bars = ax.bar(xs, vals, width * 0.92, color=COLORS[s], label=NAMES[s])
            ax.bar_label(bars, labels=[fmt % v if v else "none" for v in vals],
                         fontsize=7, color=MUTED, padding=2)
        ax.set_xticks(range(len(ws)), [workload_info(w)[0] for w in ws])
        ax.set(title=title)
        ax.grid(axis="x", visible=False)
    rates = sorted({p["rate"] for p in points})
    finish(fig, axes, "Capacity per workload", out, "summary_bars",
           f"SLO panels: highest tested load ({', '.join(f'{r:g}' for r in rates)} req/s) at which "
           f"it and every lower load had ≥ {ATTAINMENT:.0%} of requests meeting the SLO.")


def main():
    global FORMATS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for s in SYSTEMS:
        ap.add_argument(s, type=Path, help=f"{s} experiment folder")
    ap.add_argument("-o", "--output-dir", type=Path, required=True)
    ap.add_argument("-n", "--num-requests", type=int, default=None,
                    help="Use only cases of this size (default: all but pilots)")
    ap.add_argument("--formats", nargs="+", choices=("png", "pdf", "svg"), default=["png"],
                    help="pdf or svg give vector figures for print (default: png)")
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
    for make in (fig_throughput, fig_latency, fig_pareto, fig_attainment, fig_relative, fig_summary):
        make(points, ws, a.output_dir)


if __name__ == "__main__":
    main()
