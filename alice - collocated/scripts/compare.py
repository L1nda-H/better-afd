#!/usr/bin/env python3
"""Compare one AFD experiment with one colocated experiment, case by case.

  python "alice - collocated/scripts/compare.py" <afd_experiment_dir> <colocated_experiment_dir> -o <output_dir>

Adds what analyze.py does not report: goodput under the team SLOs (per-request, counting only
requests that meet both TTFT and TPOT), a check that both systems got identical requests, and an
output-text comparison by request_id. Repeats of one case are averaged; min/max are kept for noise.
Writes points.csv, goodput_max.csv, correctness.csv.
"""
import argparse, csv, json, re, statistics as st
from collections import defaultdict
from pathlib import Path

SLOS = {"interactive": (500.0, 50.0), "relaxed": (2000.0, 100.0)}  # TTFT ms, TPOT ms
NAME = re.compile(r"^(?P<w>[a-z_]+_in\d+_out\d+)_r(?P<r>[\d.]+)_n(?P<n>\d+)_repeat(?P<k>\d+)__")


def rows(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def cases(exp, num_requests):
    out = defaultdict(dict)
    for d in sorted(Path(exp).iterdir()):
        m = NAME.match(d.name)
        if not m or int(m["n"]) != num_requests or not (d / "summary.json").exists():
            continue
        out[(m["w"], float(m["r"]), int(m["n"]))][int(m["k"])] = d
    return out


def measure(d):
    s = json.loads((d / "summary.json").read_text())
    res = rows(d / "request_results.jsonl")
    p = dict(status=s["status"], failed=s["failed_requests"], tok_s=s["output_tokens_per_s"],
             dur_s=s["measurement_duration_s"], lag_p99=s["client_dispatch_lag_ms"]["p99"])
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
    ap.add_argument("afd", type=Path)
    ap.add_argument("colocated", type=Path)
    ap.add_argument("-o", "--output-dir", type=Path, required=True)
    ap.add_argument("-n", "--num-requests", type=int, required=True, help="Use only cases of this size")
    a = ap.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    ca, cc = cases(a.afd, a.num_requests), cases(a.colocated, a.num_requests)
    points = [mean_point(n, k, c[k]) for n, c in (("afd", ca), ("colocated", cc)) for k in sorted(c)]
    write(a.output_dir / "points.csv", points)
    best = []
    for w in sorted({p["workload"] for p in points}):
        for s in ("afd", "colocated"):
            ps = [p for p in points if p["workload"] == w and p["system"] == s]
            if ps:
                row = dict(workload=w, system=s, max_tok_s=max(p["tok_s"] for p in ps))
                for name in SLOS:
                    top = max(ps, key=lambda p: p[f"goodput_{name}"])
                    row[f"max_goodput_{name}"], row[f"at_rate_{name}"] = top[f"goodput_{name}"], top["rate"]
                best.append(row)
    write(a.output_dir / "goodput_max.csv", best)
    text = [compare_text(k, ca[k][min(ca[k])], cc[k][min(cc[k])]) for k in sorted(set(ca) & set(cc))]
    if text:
        write(a.output_dir / "correctness.csv", text)
    print(f"{'workload':30}{'rate':>5} | {'AFD tok/s':>10}{'TTFT50':>9}{'TPOT50':>8}{'TPOT99':>8}{'goodI':>8}{'goodR':>8}"
          f" | {'COL tok/s':>10}{'TTFT50':>9}{'TPOT50':>8}{'TPOT99':>8}{'goodI':>8}{'goodR':>8} | AFD/COL")
    by = {(p["system"], p["workload"], p["rate"]): p for p in points}
    for w, r in sorted({(p["workload"], p["rate"]) for p in points}):
        x, y = by.get(("afd", w, r)), by.get(("colocated", w, r))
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
