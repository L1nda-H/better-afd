#!/usr/bin/env python3
"""Compare two experiments case by case (default labels: AFD vs colocated).

  python scripts/compare.py <experiment_a> <experiment_b> -o <output_dir> [--labels afd colocated]

Adds what analyze.py does not report: goodput under the team SLOs (per-request, counting only
requests that meet both TTFT and TPOT), a check that both systems got identical requests, and an
output-text comparison by request_id. Repeats of one case are averaged; min/max are kept for noise.
steady_tok_s counts output tokens only while requests are still arriving, skipping the first 10% of
that span, so the ramp and the post-arrival drain do not dilute it. Past saturation it estimates
capacity; below saturation it equals offered load. Omit -n when request count varies with rate.
Writes points.csv, goodput_max.csv, correctness.csv.
"""
import argparse, csv, json, re, statistics as st
from collections import defaultdict
from pathlib import Path

SLOS = {"interactive": (500.0, 50.0), "relaxed": (2000.0, 100.0)}  # TTFT ms, TPOT ms
MIN_REQUESTS = 50  # Without -n, skip pilot cases.
SATURATION = 0.9   # Delivered / offered output tokens/s below this = saturated.
ATTAINMENT = 0.9   # Share of requests that must meet an SLO for SLO capacity.
NAME = re.compile(r"^(?P<w>[a-z_]+_in\d+_out\d+)_r(?P<r>[\d.]+)_n(?P<n>\d+)_repeat(?P<k>\d+)__")


def rows(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def cases(exp, num_requests):
    out = defaultdict(dict)
    for d in sorted(Path(exp).iterdir()):
        m = NAME.match(d.name)
        if not m or not (d / "summary.json").exists():
            continue
        if int(m["n"]) != num_requests if num_requests else int(m["n"]) < MIN_REQUESTS:
            continue
        s = json.loads((d / "summary.json").read_text())
        if not s.get("completed_requests") and not s.get("failed_requests"):
            continue  # Aborted before any request finished: nothing to measure.
        out[(m["w"], float(m["r"]), int(m["n"]))][int(m["k"])] = d
    return out


def steady_tok_s(res):
    ok = [r for r in res if r["success"]]
    last = max(r["sent_offset_s"] for r in res)
    start = 0.1 * last
    tokens = 0.0
    for r in ok:
        offsets = r["chunk_arrival_offsets_s"]
        hits = sum(start <= r["sent_offset_s"] + t <= last for t in offsets)
        tokens += hits * r["usage"]["completion_tokens"] / max(1, len(offsets))
    return tokens / (last - start)


def measure(d):
    s = json.loads((d / "summary.json").read_text())
    res = rows(d / "request_results.jsonl")
    p = dict(status=s["status"], failed=s["failed_requests"], tok_s=s["output_tokens_per_s"],
             steady_tok_s=steady_tok_s(res), dur_s=s["measurement_duration_s"], lag_p99=s["client_dispatch_lag_ms"]["p99"])
    for k in ("ttft_ms", "tpot_ms", "e2e_latency_ms"):
        p[k.split("_")[0] + "_p50"], p[k.split("_")[0] + "_p99"] = s[k]["p50"], s[k]["p99"]
    for name, (ttft, tpot) in SLOS.items():
        good = [r for r in res if r["success"] and r["ttft_ms"] <= ttft and (r["tpot_ms"] or 0) <= tpot]
        p[f"good_frac_{name}"] = len(good) / len(res)
        p[f"goodput_{name}"] = sum(r["usage"]["completion_tokens"] for r in good) / s["measurement_duration_s"]
    return p


def mean_point(system, key, reps):
    ms = [measure(d) for d in reps.values()]
    out = dict(system=system, workload=key[0], rate=key[1], n=key[2], repeats=len(ms),
               failed=sum(m["failed"] for m in ms), status=",".join(sorted({m["status"] for m in ms})))
    for f in ms[0]:
        if f not in ("status", "failed"):
            out[f] = st.mean(m[f] for m in ms)
    out["tok_s_min"], out["tok_s_max"] = min(m["tok_s"] for m in ms), max(m["tok_s"] for m in ms)
    return out


def workload_info(name):
    """'chat_in256_out256' -> ('chat', 256, 256)."""
    base, rest = name.rsplit("_in", 1)
    inp, out = rest.split("_out")
    return base, int(inp), int(out)


def saturated(p):
    """Delivers under SATURATION of the offered output tokens/s while requests still arrive."""
    return p["steady_tok_s"] < SATURATION * p["rate"] * workload_info(p["workload"])[2]


def slo_capacity(rows, name):
    """Highest tested rate where it and every lower rate meet the attainment target."""
    best = 0.0
    for r in sorted(rows, key=lambda r: r["rate"]):
        if r[f"good_frac_{name}"] < ATTAINMENT:
            break
        best = r["rate"]
    return best


def common_prefix(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def compare_text(key, a, b):
    ra = {r["request_id"]: r for r in rows(a / "requests.jsonl")}
    rb = {r["request_id"]: r for r in rows(b / "requests.jsonl")}
    same_input = ra == rb
    oa = {r["request_id"]: r for r in rows(a / "request_results.jsonl") if r["success"]}
    ob = {r["request_id"]: r for r in rows(b / "request_results.jsonl") if r["success"]}
    ids = sorted(set(oa) & set(ob))
    exact = sum(oa[i]["output_text"] == ob[i]["output_text"] for i in ids)
    prefix = [common_prefix(oa[i]["output_text"], ob[i]["output_text"]) / max(1, len(oa[i]["output_text"])) for i in ids]
    return dict(workload=key[0], rate=key[1], n=key[2], identical_requests=same_input, compared=len(ids),
                exact_match=exact, exact_frac=exact / max(1, len(ids)), mean_common_prefix=st.mean(prefix) if prefix else 0)


def write(path, data):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("afd", type=Path, help="First experiment directory")
    ap.add_argument("colocated", type=Path, help="Second experiment directory (the reference)")
    ap.add_argument("--labels", nargs=2, default=["afd", "colocated"], metavar=("A", "B"),
                    help="Names for the two experiments in tables (default: afd colocated)")
    ap.add_argument("-o", "--output-dir", type=Path, required=True)
    ap.add_argument("-n", "--num-requests", type=int, help="Use only cases of this size (default: all but pilots)")
    a = ap.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    ca, cc = cases(a.afd, a.num_requests), cases(a.colocated, a.num_requests)
    la, lb = a.labels
    points = [mean_point(n, k, c[k]) for n, c in ((la, ca), (lb, cc)) for k in sorted(c)]
    write(a.output_dir / "points.csv", points)
    best = []
    for w in sorted({p["workload"] for p in points}):
        for s in (la, lb):
            ps = [p for p in points if p["workload"] == w and p["system"] == s]
            if ps:
                row = dict(workload=w, system=s, max_tok_s=max(p["tok_s"] for p in ps),
                           max_steady_tok_s=max(p["steady_tok_s"] for p in ps))
                for name in SLOS:
                    top = max(ps, key=lambda p: p[f"goodput_{name}"])
                    row[f"max_goodput_{name}"], row[f"at_rate_{name}"] = top[f"goodput_{name}"], top["rate"]
                best.append(row)
    write(a.output_dir / "goodput_max.csv", best)
    text = [compare_text(k, ca[k][min(ca[k])], cc[k][min(cc[k])]) for k in sorted(set(ca) & set(cc))]
    if text:
        write(a.output_dir / "correctness.csv", text)
    print(f"{'workload':30}{'rate':>5} | {la[:6] + ' tok/s':>10}{'TTFT50':>9}{'TPOT50':>8}{'TPOT99':>8}{'goodI':>8}{'goodR':>8}"
          f" | {lb[:6] + ' tok/s':>10}{'TTFT50':>9}{'TPOT50':>8}{'TPOT99':>8}{'goodI':>8}{'goodR':>8} | {la}/{lb}")
    by = {(p["system"], p["workload"], p["rate"]): p for p in points}
    for w, r in sorted({(p["workload"], p["rate"]) for p in points}):
        x, y = by.get((la, w, r)), by.get((lb, w, r))
        def f(p):
            return (f"{p['tok_s']:>10.0f}{p['ttft_p50']:>9.0f}{p['tpot_p50']:>8.1f}{p['tpot_p99']:>8.1f}"
                    f"{p['goodput_interactive']:>8.0f}{p['goodput_relaxed']:>8.0f}") if p else " " * 51
        print(f"{w:30}{r:>5.0f} | {f(x)} | {f(y)} | " + (f"{x['tok_s'] / y['tok_s']:.3f}" if x and y else ""))
    print()
    for b in best:
        print({k: (round(v, 1) if isinstance(v, float) else v) for k, v in b.items()})
    print()
    for t in text:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in t.items()})


if __name__ == "__main__":
    main()
