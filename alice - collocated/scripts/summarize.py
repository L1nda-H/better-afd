#!/usr/bin/env python3
"""Write a per-point CSV for one sweep directory of `vllm bench serve --save-detailed` JSONs.

Adds what the raw JSON lacks: per-GPU throughput, per-user decode speed, goodput under both SLOs
(computed per request, so one run gives both), and steady_frac, the fraction of the run with
in-flight requests at >= 90% of the concurrency limit (closed-loop points only). steady_frac is
the direct test of whether a point had enough requests. Also reports the prefix-cache hit rate
seen in server.log, which must stay 0 for W1-W4.
"""
import csv, glob, json, os, re, sys

GPUS = 4
SLOS = {"interactive": (500.0, 50.0), "relaxed": (2000.0, 100.0)}  # TTFT ms, TPOT ms
COLS = ["config", "workload", "mode", "level", "seed", "max_num_seqs", "max_batched_tokens",
        "num_prompts", "completed", "failed", "duration", "request_throughput", "output_throughput",
        "output_tok_s_per_gpu", "total_token_throughput", "tok_s_per_user", "max_concurrent_requests",
        "steady_frac", "goodput_interactive", "goodput_relaxed", "prefix_hit_rate_max"]
for m in ("ttft", "tpot", "itl", "e2el"):
    COLS += [f"mean_{m}_ms", f"p50_{m}_ms", f"p90_{m}_ms", f"p95_{m}_ms", f"p99_{m}_ms"]


def steady_frac(r, limit):
    starts, lats = r.get("start_times") or [], r.get("latencies") or []
    if not limit or len(starts) != len(lats) or not starts:
        return None
    ev = sorted([(s, 1) for s in starts] + [(s + l, -1) for s, l in zip(starts, lats)])
    t0, t1, cur, last, good = ev[0][0], ev[-1][0], 0, ev[0][0], 0.0
    for t, d in ev:
        if cur >= 0.9 * limit:
            good += t - last
        cur, last = cur + d, t
    return good / (t1 - t0) if t1 > t0 else None


def goodput(r, ttft_ms, tpot_ms):
    n = 0
    for ttft, lat, out in zip(r.get("ttfts") or [], r.get("latencies") or [], r.get("output_lens") or []):
        if out and out > 1 and ttft * 1e3 <= ttft_ms and (lat - ttft) / (out - 1) * 1e3 <= tpot_ms:
            n += 1
    return n / r["duration"]


def hit_rate(d):
    p = os.path.join(d, "server.log")
    if not os.path.exists(p):
        return None
    vals = re.findall(r"Prefix cache hit rate: ([\d.]+)%", open(p, errors="replace").read())
    return max(map(float, vals)) if vals else 0.0


def main(d):
    rows, hit = [], hit_rate(d)
    for f in glob.glob(os.path.join(d, "*.json")):
        r = json.load(open(f))
        if "request_throughput" not in r:
            continue
        row = {c: r.get(c) for c in COLS}
        row["output_tok_s_per_gpu"] = r["output_throughput"] / GPUS
        row["tok_s_per_user"] = 1000.0 / r["mean_tpot_ms"] if r.get("mean_tpot_ms") else None
        row["steady_frac"] = steady_frac(r, r.get("max_concurrency"))
        for name, (a, b) in SLOS.items():
            row[f"goodput_{name}"] = goodput(r, a, b)
        row["prefix_hit_rate_max"] = hit
        rows.append(row)
    rows.sort(key=lambda r: float(r["level"] or 0))
    w = csv.DictWriter(sys.stdout, COLS)
    w.writeheader()
    for r in rows:
        w.writerow({k: (f"{v:.3f}" if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
