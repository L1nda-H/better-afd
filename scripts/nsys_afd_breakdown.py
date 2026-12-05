#!/usr/bin/env python3
"""Per-benchmark-window GPU time breakdown of an AFD Nsight capture.

For each client case served while the capture ran, sums the GPU time of every
attention and FFN rank inside that case's measurement window and splits it into:
  peer wait  spin kernels that wait on the other role (attention wait_kernel,
             FFN gather_kernel); idle time, not compute
  moe        FFN expert kernels (fused_moe_kernel and its helpers)
  eager      every other kernel launched outside CUDA graphs
  graphs     CUDA graph launches (decode); one interval per launch, because
             the capture uses --cuda-graph-trace=graph
Times are summed kernel seconds per rank, averaged over the ranks of a role,
as % of the window (streams can overlap, so a column can exceed 100%).

A rank whose trace stops more than 1 s before a window ends is flagged
TRUNCATED: nsys lost its tail (see --profiler-config in benchmarks/serve.py).
Cases that ran outside the capture (other repeats) are skipped.

  python3 scripts/nsys_afd_breakdown.py PROFILES/a2_f2_eb_wait0.sqlite [more.sqlite ...]

The case windows come from <report>.metadata.json's benchmark_results_dir
(override with --results-dir): [completed_utc - measurement_duration_s,
completed_utc] of every case directory, mapped onto the capture's clock.
"""
import argparse
from collections import defaultdict
from datetime import datetime
import json
from pathlib import Path
import sqlite3
import sys

PEER_WAIT = {"wait_kernel", "gather_kernel"}
MOE = {"fused_moe_kernel", "act_and_mul_kernel", "moe_sum_vec_kernel",
       "moe_align_block_size_kernel"}
ATTENTION_MARKERS = {"flash_fwd_kernel"}
FFN_MARKERS = {"fused_moe_kernel"}
CATEGORIES = ("peer wait", "moe", "eager", "graphs")
TRUNCATION_SLACK_NS = 1_000_000_000


def category(name):
    if name in PEER_WAIT:
        return "peer wait"
    if name in MOE:
        return "moe"
    return "eager"


def case_windows(results_dir, session_start_ns):
    windows = []
    for case in sorted(results_dir.iterdir()):
        summary, metadata = case / "summary.json", case / "metadata.json"
        if not (summary.is_file() and metadata.is_file()):
            continue
        meta = json.loads(metadata.read_text())
        if meta.get("status") != "complete" or not meta.get("completed_utc"):
            continue
        end_ns = int(datetime.fromisoformat(meta["completed_utc"]).timestamp() * 1e9)
        duration = json.loads(summary.read_text())["measurement_duration_s"]
        end = end_ns - session_start_ns
        windows.append((case.name.split("__")[0], end - int(duration * 1e9), end))
    return windows


def load(db):
    """(pid -> role, pid -> [(start, end, category)], pid -> last event end)."""
    names = dict(db.execute("select id, value from StringIds"))
    intervals, kernels = defaultdict(list), defaultdict(set)
    for gpid, start, end, short in db.execute(
            "select globalPid, start, end, shortName from CUPTI_ACTIVITY_KIND_KERNEL"):
        pid = (gpid >> 24) & 0xFFFFFF
        name = names.get(short, "")
        kernels[pid].add(name)
        intervals[pid].append((start, end, category(name)))
    try:
        rows = db.execute("select globalPid, start, end from CUPTI_ACTIVITY_KIND_GRAPH_TRACE")
        for gpid, start, end in rows:
            intervals[(gpid >> 24) & 0xFFFFFF].append((start, end, "graphs"))
    except sqlite3.OperationalError:
        pass  # no CUDA graphs in this capture
    roles = {}
    for pid, seen in kernels.items():
        if seen & ATTENTION_MARKERS:
            roles[pid] = "attention"
        elif seen & FFN_MARKERS:
            roles[pid] = "ffn"
    last = {pid: max(end for _, end, _ in intervals[pid]) for pid in roles}
    return roles, intervals, last


def report(path, results_override):
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    session_start = db.execute("select utcEpochNs from TARGET_INFO_SESSION_START_TIME").fetchone()[0]
    if results_override:
        results_dir = results_override
    else:
        metadata = Path(str(path).rsplit(".", 1)[0] + ".metadata.json")
        if not metadata.is_file():
            sys.exit(f"{metadata} missing; pass --results-dir")
        results_dir = Path(json.loads(metadata.read_text())["benchmark_results_dir"])
    roles, intervals, last = load(db)
    first = min(start for pid in roles for start, _, _ in intervals[pid])
    windows = [w for w in case_windows(results_dir, session_start)
               if w[1] >= first and w[2] <= max(last.values()) + TRUNCATION_SLACK_NS]
    print(f"== {Path(path).name}  ({results_dir.name})")
    if not windows:
        print("   no completed case falls inside this capture")
        return
    print(f"   {'case':42} {'role':9} {'ranks':>5} {'window':>7}  "
          + "  ".join(f"{c:>9}" for c in CATEGORIES))
    for case, w0, w1 in windows:
        for role in ("attention", "ffn"):
            pids = [p for p, r in roles.items() if r == role]
            if not pids:
                continue
            sums = defaultdict(float)
            for pid in pids:
                for start, end, cat in intervals[pid]:
                    overlap = min(end, w1) - max(start, w0)
                    if overlap > 0:
                        sums[cat] += overlap / 1e9
            span = (w1 - w0) / 1e9
            cells = "  ".join(f"{100 * sums[c] / len(pids) / span:8.1f}%" for c in CATEGORIES)
            cut = [p for p in pids if last[p] < w1 - TRUNCATION_SLACK_NS]
            flag = f"  TRUNCATED ({len(cut)}/{len(pids)} ranks end early)" if cut else ""
            print(f"   {case:42} {role:9} {len(pids):5d} {span:6.1f}s  {cells}{flag}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("sqlite", nargs="+", type=Path, help="nsys sqlite export(s)")
    parser.add_argument("--results-dir", type=Path,
                        help="Experiment directory holding the client case folders")
    args = parser.parse_args()
    for path in args.sqlite:
        report(path, args.results_dir)


if __name__ == "__main__":
    main()
