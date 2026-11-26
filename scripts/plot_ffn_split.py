#!/usr/bin/env python3
"""Poster figures for the FFN ratio sweep: 1/3, 2/2, 3/1 Attention/FFN splits, with
colocated as a gray dashed reference. Reuses plot_comparison.py's figures and styling.

  python3 scripts/plot_ffn_split.py -o results/ffn_split_figures [--formats png pdf]

Defaults read the shared runs: runs/ffn-split (dispatch_combine connector, all three
splits) and runs/baseline (colocated DP4). Needs matplotlib: `source env.sh analysis`.
"""
import argparse
import csv
import glob
import sys
from pathlib import Path

from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_comparison as pc  # noqa: E402

RUNS = Path("/global/cfs/cdirs/m4999/team11/runs")
DEFAULTS = {
    "colocated": "baseline/colocated_dp4_*",
    "a1_f3": "ffn-split/afd_a1_f3_*",
    "a2_f2": "ffn-split/afd_a2_f2_*",
    "a3_f1": "ffn-split/afd_a3_f1_*",
}

pc.SYSTEMS = tuple(DEFAULTS)
pc.NAMES = {"colocated": "Colocated (DP4)", "a1_f3": "AFD 1A / 3F",
            "a2_f2": "AFD 2A / 2F", "a3_f1": "AFD 3A / 1F"}
# The splits are ordered by Attention share, so they take one orange ramp, light -> dark
# (validated as an ordinal ramp; the middle step is the poster's AFD orange). Colocated is
# a reference, drawn gray and dashed. Markers give a second, non-color cue.
pc.COLORS = {"colocated": pc.MUTED, "a1_f3": "#f4a06e", "a2_f2": "#eb6834", "a3_f1": "#a8400f"}
pc.MARKERS = {"colocated": "o", "a1_f3": "v", "a2_f2": "s", "a3_f1": "^"}
LINESTYLE = {"colocated": "--"}


def plot_line(ax, rows, x, y, system, fade=True, label=True):
    """plot_comparison.plot_line with a per-system line style."""
    if not rows:
        return
    ls = LINESTYLE.get(system, "-")
    cut = next((i for i, r in enumerate(rows) if r["saturated"]), len(rows)) if fade else len(rows)
    xs, ys = [r[x] for r in rows], [r[y] for r in rows]
    kw = dict(color=pc.COLORS[system], marker=pc.MARKERS[system])
    ax.plot(xs[:cut], ys[:cut], ls, label=pc.NAMES[system] if label else None, **kw)
    if cut < len(rows):
        start = max(cut - 1, 0)
        ax.plot(xs[start:], ys[start:], ls, alpha=pc.FADE, lw=1.5,
                label=None if cut or not label else pc.NAMES[system], **kw)
    bad = [r for r in rows if not r["ok"]]
    if bad:
        ax.scatter([r[x] for r in bad], [r[y] for r in bad], s=70, facecolors="white",
                   edgecolors=pc.COLORS[system], linewidths=1.5, zorder=5)


def legend_handles(extra=()):
    return [Line2D([], [], color=pc.COLORS[s], marker=pc.MARKERS[s], ls=LINESTYLE.get(s, "-"),
                   label=pc.NAMES[s]) for s in pc.SYSTEMS] + list(extra)


pc.plot_line = plot_line
pc.legend_handles = legend_handles


def resolve(pattern):
    found = sorted(glob.glob(str(RUNS / pattern)))
    if len(found) != 1:
        sys.exit(f"Expected one experiment for {pattern}, found {found}")
    return Path(found[0])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for s, pattern in DEFAULTS.items():
        ap.add_argument(f"--{s}", type=Path, help=f"experiment folder (default: runs/{pattern})")
    ap.add_argument("-o", "--output-dir", type=Path, required=True)
    ap.add_argument("--formats", nargs="+", choices=("png", "pdf", "svg"), default=["png"])
    a = ap.parse_args()
    pc.FORMATS = a.formats
    a.output_dir.mkdir(parents=True, exist_ok=True)
    dirs = {s: getattr(a, s) or resolve(p) for s, p in DEFAULTS.items()}
    points = pc.load(dirs, 2000)
    ws = pc.workloads(points)
    fields = list(dict.fromkeys(k for p in points for k in p))
    with open(a.output_dir / "plot_points.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(points)
    for make in (pc.fig_throughput, pc.fig_latency, pc.fig_pareto, pc.fig_attainment,
                 pc.fig_relative, pc.fig_summary):
        make(points, ws, a.output_dir)


if __name__ == "__main__":
    main()
