#!/usr/bin/env python3
"""Print a CSV summary of `vllm bench serve` result JSONs in a directory."""
import csv, glob, json, os, sys

COLS = ["request_rate", "num_prompts", "completed", "failed", "duration",
        "request_throughput", "output_throughput", "total_token_throughput", "max_concurrent_requests",
        "mean_ttft_ms", "p50_ttft_ms", "p99_ttft_ms",
        "mean_tpot_ms", "p50_tpot_ms", "p99_tpot_ms",
        "mean_itl_ms", "p99_itl_ms", "mean_e2el_ms", "p99_e2el_ms"]

def main(d):
    rows = []
    for f in glob.glob(os.path.join(d, "*.json")):
        r = json.load(open(f))
        if "request_throughput" not in r:
            continue
        for m in ("ttft", "tpot", "e2el"):  # tolerate either median_* or p50_* naming
            r.setdefault(f"p50_{m}_ms", r.get(f"median_{m}_ms"))
        rows.append({c: r.get(c) for c in COLS})
    rows.sort(key=lambda r: float(r["request_rate"]))
    w = csv.DictWriter(sys.stdout, COLS)
    w.writeheader()
    for r in rows:
        w.writerow({k: (f"{v:.3f}" if isinstance(v, float) else v) for k, v in r.items()})

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
