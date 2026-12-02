#!/usr/bin/env python3
"""Build the component ablation matrix from one run directory.

Reads every system's summary.json under RUN_DIR (written by
scripts/run_component_ablation.sh) and writes RUN_DIR/ablation_matrix.csv and
RUN_DIR/ablation_matrix.md. Each row compares a treatment against its control
at each point, averaging the repeats. Missing or failed cases are reported,
never silently averaged. A section's rows appear when both of their systems
were run in RUN_DIR; rows with only one system run are listed as not compared.

    python3 scripts/ablation_matrix.py results/component_ablation/<jobid>
"""
import csv
import json
import re
import statistics
import sys
from pathlib import Path

# Chain: (component added, control, treatment), in table order.
CHAIN = [
    ("dispatch_combine", "stock_afd", "dispatch"),
    ("mla_splits", "dispatch", "mla"),
    ("dc_mailbox", "mla", "mailbox"),
    ("dc_fused_kernels", "mailbox", "fused"),
    ("tuned_moe_tiles", "fused", "tuned_moe"),
    ("dc_pingpong", "tuned_moe", "pingpong"),
    ("expert_batching (wait0)", "mla", "eb_wait0"),
]
# Leave-one-out: the full pingpong config with and without one component, so
# each row is that component's contribution on top of all the others.
LEAVE_ONE_OUT = [
    ("mla_splits", "pingpong_no_mla", "pingpong"),
    ("dc_fused_kernels", "pingpong_no_fused", "pingpong"),
    ("tuned_moe_tiles", "pingpong_untuned", "pingpong"),
    ("dc_pingpong", "tuned_moe", "pingpong"),
]
# Head-to-head: expert batching vs the dc chain, each at its best stack and
# measured from the shared mla base, then directly against each other.
HEAD_TO_HEAD = [
    ("expert_batching (wait0)", "mla", "eb_wait0"),
    ("expert_batching (wait0) + tuned tiles", "mla", "eb_wait0_tuned"),
    ("dc_mailbox + dc_fused_kernels", "mla", "fused"),
    ("dc_mailbox + dc_fused_kernels + tuned tiles", "mla", "tuned_moe"),
    ("dc chain + dc_pingpong", "mla", "pingpong"),
    ("tuned tiles on expert batching", "eb_wait0", "eb_wait0_tuned"),
    ("pingpong instead of expert batching", "eb_wait0_tuned", "pingpong"),
]
# Multinode (multinode_ablation.yaml): each system on one node vs Attention and
# FFN on separate nodes, then DBO and mla_splits measured on each node count.
MULTINODE = [
    ("two nodes (stock AFD)", "stock_afd", "stock_afd_2node"),
    ("two nodes (DBO)", "afd_dbo", "afd_dbo_2node"),
    ("two nodes (mla_splits)", "mla_only", "mla_only_2node"),
    ("DBO, one node", "stock_afd", "afd_dbo"),
    ("DBO, two nodes", "stock_afd_2node", "afd_dbo_2node"),
    ("mla_splits, one node", "stock_afd", "mla_only"),
    ("mla_splits, two nodes", "stock_afd_2node", "mla_only_2node"),
    ("two nodes (DBO + dbo_recv_stream)", "afd_dbo_recvstream", "afd_dbo_recvstream_2node"),
    ("dbo_recv_stream on DBO, one node", "afd_dbo", "afd_dbo_recvstream"),
    ("DBO + dbo_recv_stream, one node", "stock_afd", "afd_dbo_recvstream"),
    ("DBO + dbo_recv_stream, two nodes", "stock_afd_2node", "afd_dbo_recvstream_2node"),
]
SECTIONS = [("Chain: each component added to the system before it", "chain", CHAIN),
            ("Leave-one-out: full pingpong config with vs without each component",
             "leave_one_out", LEAVE_ONE_OUT),
            ("Head-to-head: expert batching vs dc_pingpong, from the mla base",
             "head_to_head", HEAD_TO_HEAD),
            ("Multinode: one node vs Attention and FFN on separate nodes",
             "multinode", MULTINODE)]
CASE = re.compile(r"(?P<workload>.+)_in\d+_out\d+_r(?P<rate>[\d.]+)_n(?P<n>\d+)_repeat(?P<repeat>\d+)__")


def load(run_dir):
    """{(system, workload, rate): {repeat: summary}} plus per-system node."""
    runs, nodes = {}, {}
    for suite in sorted(Path(run_dir).glob("*/")):
        config = suite / "server" / "config.yaml"
        if not config.is_file():
            continue
        match = re.search(r"system_name:\s*(\S+)", config.read_text())
        if not match:
            continue
        system = match.group(1)
        meta = suite / "metadata.json"
        if meta.is_file():
            nodes[system] = json.loads(meta.read_text()).get("hostname", "")
        for path in suite.glob("*/summary.json"):
            case = CASE.match(path.parent.name)
            if not case:
                continue
            key = (system, case["workload"], float(case["rate"]))
            runs.setdefault(key, {})[int(case["repeat"])] = json.loads(path.read_text())
    return runs, nodes


def good(summary):
    return summary.get("status") == "complete" and summary.get("failed_requests") == 0


def mean(summaries, key, q=None):
    return statistics.mean(s[key] if q is None else s[key][q] for s in summaries)


def main():
    run_dir = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    runs, nodes = load(run_dir)
    if not runs:
        sys.exit(f"No runs found under {run_dir}")
    ran = {system for system, _, _ in runs}
    points = sorted({(w, r) for _, w, r in runs})
    expected = max(len(v) for v in runs.values())  # repeats per case
    rows, problems, not_compared = [], [], []
    for system, workload, rate in sorted(runs):
        for repeat, s in sorted(runs[system, workload, rate].items()):
            if not good(s):
                problems.append(f"{system} {workload}@{rate:g} repeat{repeat}: "
                                f"{s.get('status')} {s.get('completed_requests')}/{s.get('num_requests')}")
    lines = []
    for title, section, pairs in SECTIONS:
        pairs = [p for p in pairs if p[1] in ran or p[2] in ran]
        if not any(p[1] in ran and p[2] in ran for p in pairs):
            not_compared += [f"{section} `{c}`: {', '.join(x for x in (a, b) if x not in ran)} "
                             "not run in this directory" for c, a, b in pairs]
            continue
        labels = [f"{w}, {r:g} req/s" for w, r in points]
        lines += [f"## {title}", "",
                  "| Component added | Control → treatment | " + " | ".join(labels) + " |",
                  "| --- | --- |" + " ---: |" * len(points)]
        for component, control, treatment in pairs:
            missing = [x for x in (control, treatment) if x not in ran]
            if missing:
                not_compared.append(f"{section} `{component}`: {', '.join(missing)} not run in this directory")
                continue
            cells = []
            for workload, rate in points:
                a = runs.get((control, workload, rate), {})
                b = runs.get((treatment, workload, rate), {})
                ga = [a[k] for k in sorted(a) if good(a[k])]
                gb = [b[k] for k in sorted(b) if good(b[k])]
                if len(ga) != expected or len(gb) != expected:
                    problems.append(f"{section} {component} {workload}@{rate:g}: skipped (good repeats: "
                                    f"control {len(ga)}/{expected}, treatment {len(gb)}/{expected})")
                    cells.append("—")
                    continue
                ca, cb = mean(ga, "output_tokens_per_s"), mean(gb, "output_tokens_per_s")
                row = dict(
                    section=section, component=component, control=control, treatment=treatment,
                    workload=workload, offered_requests_per_s=f"{rate:g}",
                    requests_per_repeat=ga[0]["num_requests"], repeats=expected,
                    control_tok_s=" ".join(f"{s['output_tokens_per_s']:.1f}" for s in ga),
                    treatment_tok_s=" ".join(f"{s['output_tokens_per_s']:.1f}" for s in gb),
                    control_mean_output_tok_s=round(ca, 1), treatment_mean_output_tok_s=round(cb, 1),
                    output_throughput_change_pct=round(100 * (cb / ca - 1), 2),
                    control_mean_p95_ttft_ms=round(mean(ga, "ttft_ms", "p95"), 1),
                    treatment_mean_p95_ttft_ms=round(mean(gb, "ttft_ms", "p95"), 1),
                    control_mean_p95_tpot_ms=round(mean(ga, "tpot_ms", "p95"), 2),
                    treatment_mean_p95_tpot_ms=round(mean(gb, "tpot_ms", "p95"), 2),
                    control_node=nodes.get(control, ""), treatment_node=nodes.get(treatment, ""))
                rows.append(row)
                cells.append(f"{ca:,.0f} → {cb:,.0f} ({row['output_throughput_change_pct']:+.1f}%)")
            lines.append(f"| `{component}` | `{control}` → `{treatment}` | " + " | ".join(cells) + " |")
        lines.append("")
    if rows:
        with open(run_dir / "ablation_matrix.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    hosts = sorted(set(nodes.values()))
    lines += [f"Mean output tokens/s over the repeats. Nodes: {', '.join(hosts) or 'unknown'}."]
    if not_compared:
        lines += ["", "Not compared:"] + [f"- {p}" for p in not_compared]
    if problems:
        lines += ["", "Problems:"] + [f"- {p}" for p in problems]
    (run_dir / "ablation_matrix.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
