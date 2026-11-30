#!/usr/bin/env python3
"""Mean (and spread) of every system at every point under a runs folder.

    python3 scripts/summarize_runs.py /global/cfs/cdirs/m4999/team11/runs/dc-wait-hybrid \
        [--ref a2_f2_pingpong] [--skip chat:64] [--since 2026-11-29]

Reads each case's config.yaml (system_name, workload, rate, repeat) and
summary.json. Prints tok/s, TTFT p50, TPOT p50 per system and point, plus %
change vs --ref. Pilot cases (n < num_requests) are ignored.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics

import yaml


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--ref")
    p.add_argument("--skip", action="append", default=[], help="workload:rate to leave out")
    p.add_argument("--since", help="only cases whose metadata created_utc >= this ISO prefix")
    a = p.parse_args()
    data = defaultdict(list)  # (point, system) -> [summary]
    for summary in sorted(a.root.glob("*/*/summary.json")):
        case = summary.parent
        cfg = yaml.safe_load((case / "config.yaml").read_text())
        meta = json.loads((case / "metadata.json").read_text())
        if a.since and meta.get("created_utc", "") < a.since:
            continue
        s = json.loads(summary.read_text())
        if s.get("num_requests", 0) < cfg["num_requests"] or meta.get("pilot"):
            continue
        rate = cfg["selected_request_rate"]
        wl = cfg['selected_workload']
        point = f"{wl['name'] if isinstance(wl, dict) else wl}:{rate:g}"
        if point in a.skip:
            continue
        data[(point, cfg["system_name"])].append(s)

    def mean(xs):
        return statistics.mean(xs) if xs else float("nan")

    metrics = [("tok/s", lambda s: s["output_tokens_per_s"]),
               ("TTFT p50", lambda s: s["ttft_ms"]["p50"]),
               ("TPOT p50", lambda s: s["tpot_ms"]["p50"])]
    points = sorted({k[0] for k in data}, key=lambda x: (x.split(":")[0], float(x.split(":")[1])))
    systems = sorted({k[1] for k in data})
    for point in points:
        print(f"\n## {point}")
        print(f"{'system':<18} {'n':>2} {'fail':>4} " + " ".join(f"{m:>18}" for m, _ in metrics))
        ref = data.get((point, a.ref), [])
        for system in systems:
            runs = data.get((point, system), [])
            if not runs:
                continue
            fail = sum(r.get("failed_requests", 0) for r in runs)
            cells = []
            for name, get in metrics:
                vals = [get(r) for r in runs]
                m = mean(vals)
                spread = (max(vals) - min(vals)) / m * 100 if len(vals) > 1 and m else 0
                cell = f"{m:,.0f}±{spread:.0f}%"
                if ref and system != a.ref:
                    cell += f" {(m / mean([get(r) for r in ref]) - 1) * 100:+.1f}%"
                cells.append(f"{cell:>18}")
            print(f"{system:<18} {len(runs):>2} {fail:>4} " + " ".join(cells))


if __name__ == "__main__":
    main()
