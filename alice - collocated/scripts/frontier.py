#!/usr/bin/env python3
"""Merge sweep summaries, average seeds, compute the Pareto envelope, and draw the figures.

  python "alice - collocated/scripts/frontier.py" <raw_results_root> <output_dir>

Run in the analysis env. Reads <root>/<variant>-<workload>-<mode>-s<seed>-<job>/summary.csv.
Writes points.csv (mean/std/CV per point), envelope.csv, max_throughput.csv, slo_table.csv, figures/.
"""
import glob, os, re, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

DIR_RE = re.compile(r"^(?P<variant>.+?)-(?P<workload>sharegpt|w2|w3|w4)-(?P<mode>conc|rate)-s(?P<seed>\d+)-(?P<job>\d+)$")
METRICS = ["output_throughput", "output_tok_s_per_gpu", "request_throughput", "tok_s_per_user", "steady_frac",
           "goodput_interactive", "goodput_relaxed", "mean_ttft_ms", "p50_ttft_ms", "p99_ttft_ms",
           "mean_tpot_ms", "p50_tpot_ms", "p99_tpot_ms", "p50_e2el_ms", "p99_e2el_ms"]
# Fixed colour per config (validated default categorical order); identity never depends on rank.
COLORS = {"c1_tp4": "#2a78d6", "c2_tp4ep": "#eb6834", "c3_dp4ep": "#1baf7a", "c4_tp2dp2": "#eda100",
          "c4e_tp2dp2ep": "#e87ba4", "c5_dp4": "#6250d6"}
LABELS = {"c1_tp4": "TP4", "c2_tp4ep": "TP4+EP", "c3_dp4ep": "DP4+EP", "c4_tp2dp2": "TP2xDP2",
          "c4e_tp2dp2ep": "TP2xDP2+EP", "c5_dp4": "DP4"}
WL = {"sharegpt": "W1 ShareGPT", "w2": "W2 1024/128", "w3": "W3 128/1024", "w4": "W4 2048/512"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e0"


def base(v):
    return v.split("-q")[0]


def label(v):
    k = v.split("-q")[1] if "-q" in v else None
    return LABELS.get(base(v), v) + (f" ({k})" if k else "")


def load(root):
    frames = []
    for f in glob.glob(os.path.join(root, "*", "summary.csv")):
        m = DIR_RE.match(os.path.basename(os.path.dirname(f)))
        if not m or os.path.getsize(f) == 0:
            continue
        d = pd.read_csv(f)
        if d.empty:
            continue
        d = d.drop(columns=["config", "workload", "mode", "seed"], errors="ignore")
        for k, v in m.groupdict().items():
            d[k] = v
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def aggregate(df):
    g = df.groupby(["variant", "workload", "mode", "level"])
    out = g[METRICS].mean()
    out["seeds"] = g["seed"].nunique()
    out["num_prompts"] = g["num_prompts"].max()
    out["failed"] = g["failed"].sum()
    out["hit_rate_max"] = g["prefix_hit_rate_max"].max()
    out["throughput_std"] = g["output_throughput"].std()
    out["throughput_cv_pct"] = 100 * out["throughput_std"] / out["output_throughput"]
    out["tpot_cv_pct"] = 100 * g["mean_tpot_ms"].std() / out["mean_tpot_ms"]
    return out.reset_index()


def envelope(pts):
    """Non-dominated points: nothing else is at least as good on both axes."""
    p = pts.sort_values("tok_s_per_user", ascending=False)
    keep, best = [], -1.0
    for i, r in p.iterrows():
        if r["output_tok_s_per_gpu"] > best:
            keep.append(i)
            best = r["output_tok_s_per_gpu"]
    return pts.loc[keep].sort_values("tok_s_per_user")


def style(ax, xl, yl):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0, labelsize=9)
    ax.set_xlabel(xl, color=MUTED, fontsize=10)
    ax.set_ylabel(yl, color=MUTED, fontsize=10)


def line(ax, d, x, y, v, **kw):
    d = d.sort_values(x)
    ax.plot(d[x], d[y], color=COLORS.get(base(v), MUTED), lw=2, marker="o", ms=4.5,
            mec="white", mew=0.8, label=label(v), **kw)


def fig_frontier(a, wl, path):
    c = a[(a.workload == wl) & (a["mode"] == "conc")]
    if c.empty:
        return
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    for v in sorted(c.variant.unique()):
        line(ax, c[c.variant == v], "tok_s_per_user", "output_tok_s_per_gpu", v, alpha=0.9)
    e = envelope(c)
    ax.plot(e.tok_s_per_user, e.output_tok_s_per_gpu, color=INK, lw=1.2, ls=(0, (4, 3)), label="Envelope", zorder=1)
    style(ax, "Per-user decode speed (tok/s/user = 1000 / mean TPOT)", "Output throughput (tok/s/GPU)")
    ax.set_title(f"Colocated frontier, {WL[wl]}: throughput vs per-user speed", loc="left", color=INK, fontsize=12)
    ax.legend(frameon=False, fontsize=9, labelcolor=MUTED)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def fig_latency(a, wl, path):
    r = a[(a.workload == wl) & (a["mode"] == "rate")]
    if r.empty:
        return
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, m, t in ((axs[0], "p99_ttft_ms", "p99 TTFT (ms, log scale)"), (axs[1], "p99_tpot_ms", "p99 TPOT (ms, log scale)")):
        for v in sorted(r.variant.unique()):
            line(ax, r[r.variant == v], "request_throughput", m, v)
        ax.set_yscale("log")
        style(ax, "Achieved request rate (req/s)", t)
    axs[0].legend(frameon=False, fontsize=9, labelcolor=MUTED)
    fig.suptitle(f"Tail latency vs load, {WL[wl]} (Poisson arrivals)", x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def fig_goodput(a, wl, path):
    r = a[(a.workload == wl) & (a["mode"] == "rate")]
    if r.empty:
        return
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, m, t in ((axs[0], "goodput_interactive", "Interactive SLO (TTFT <= 500 ms, TPOT <= 50 ms)"),
                     (axs[1], "goodput_relaxed", "Relaxed SLO (TTFT <= 2 s, TPOT <= 100 ms)")):
        for v in sorted(r.variant.unique()):
            line(ax, r[r.variant == v], "level", m, v)
        style(ax, "Offered rate (req/s)", "Goodput (req/s)")
        ax.set_title(t, loc="left", color=MUTED, fontsize=10)
    axs[0].legend(frameon=False, fontsize=9, labelcolor=MUTED)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def fig_workloads(a, path):
    c = a[a["mode"] == "conc"]
    wls = [w for w in WL if w in set(c.workload)]
    if len(wls) < 2:
        return
    fig, axs = plt.subplots(2, 2, figsize=(11, 7.4))
    axs = axs.ravel()
    for ax, w in zip(axs, wls):
        d = c[c.workload == w]
        for v in sorted(d.variant.unique()):
            line(ax, d[d.variant == v], "tok_s_per_user", "output_tok_s_per_gpu", v)
        style(ax, "tok/s/user", "tok/s/GPU")
        ax.set_title(WL[w], loc="left", color=INK, fontsize=11)
    axs[0].legend(frameon=False, fontsize=9, labelcolor=MUTED)
    for ax in axs[len(wls):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main(root, out):
    os.makedirs(os.path.join(out, "figures"), exist_ok=True)
    raw = load(root)
    a = aggregate(raw)
    a.round(3).to_csv(os.path.join(out, "points.csv"), index=False)

    conc = a[a["mode"] == "conc"]
    rows = [envelope(conc[conc.workload == w]) for w in conc.workload.unique()]
    pd.concat(rows).round(3).to_csv(os.path.join(out, "envelope.csv"), index=False)
    idx = conc.groupby(["workload", "variant"])["output_tok_s_per_gpu"].idxmax()
    cols = ["workload", "variant", "level", "seeds", "output_throughput", "output_tok_s_per_gpu", "throughput_cv_pct",
            "tok_s_per_user", "steady_frac", "p50_ttft_ms", "p99_ttft_ms", "p50_tpot_ms", "p99_tpot_ms"]
    conc.loc[idx, cols].sort_values(["workload", "output_tok_s_per_gpu"], ascending=[True, False]).round(2) \
        .to_csv(os.path.join(out, "max_throughput.csv"), index=False)

    rate = a[a["mode"] == "rate"]
    slo = []
    for (w, v), d in rate.groupby(["workload", "variant"]):
        slo.append({"workload": w, "variant": v, "max_goodput_interactive": d.goodput_interactive.max(),
                    "max_goodput_relaxed": d.goodput_relaxed.max(),
                    "max_sustained_rate": d[d.request_throughput >= 0.9 * d.level.astype(float)].level.max()})
    if slo:
        pd.DataFrame(slo).round(2).to_csv(os.path.join(out, "slo_table.csv"), index=False)

    fd = os.path.join(out, "figures")
    for w in a.workload.unique():
        fig_frontier(a, w, os.path.join(fd, f"frontier_{w}.png"))
        fig_latency(a, w, os.path.join(fd, f"latency_{w}.png"))
        fig_goodput(a, w, os.path.join(fd, f"goodput_{w}.png"))
    fig_workloads(a, os.path.join(fd, "workload_panel.png"))
    print(f"{len(raw)} measured points, {len(a)} aggregated -> {out}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
