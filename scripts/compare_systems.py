#!/usr/bin/env python3
"""Compare any number of systems against one reference, point by point.

  python3 scripts/compare_systems.py afd=baseline/afd_a2_f2_dp2_... \\
      dispatch_combine=ffn-split/afd_a2_f2_adp2_fdp2_... colocated=baseline/colocated_... \\
      --reference afd -o comparisons/dispatch_combine

Each system is LABEL=SOURCE. SOURCE is an experiment folder: a path, or a path relative to
--runs-root (the team's shared runs folder), or CONFIG.yaml:SYSTEM, which resolves to the
folder that config's client writes to. The first system is the reference unless --reference
names another.

Uses compare.py's definitions unchanged (goodput under the team SLOs, steady_tok_s, the
identical-request check), so numbers match the baseline comparison. Writes to -o:
  points.csv       every point of every system, with ratios to the reference at the same rate
  summary.csv      per workload and system: peak and steady throughput, max goodput and SLO
                   capacity per SLO, each also as a ratio to the reference; untested_below is set
                   when the system skipped rates other systems ran below its lowest one, so its
                   SLO capacity is only measured from that rate up
  coverage.csv     workload x rate x system: complete, failed requests, incomplete, missing (in
                   that system's sweep but not run) or not in sweep
  correctness.csv  per shared point: identical requests and output agreement with the reference;
                   with --noise, also the run-to-run floor and the mismatch beyond it
  noise.csv        (--noise) agreement between two runs of the same system, per shared point
  probe.csv        (--probe) per-token logprob agreement from scripts/logprob_probe.py
  sources.json     each label's folder and the settings that identify it (from server/config.yaml)
Needs only the serving env (PyYAML); no GPUs.

Greedy outputs on random-token prompts are full of near-ties, so even one system run twice
agrees on only ~80% of requests. --noise A B (two folders of the same system and code) measures
that floor; read exact_frac against noise_floor, not against 1. --probe DIR adds the direct
check: logprob differences from runs/logprob-probe/<label>.json against --probe-reference.
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare import (MIN_REQUESTS, SLOS, cases, compare_text, mean_point, saturated,  # noqa: E402
                     slo_capacity)
from logprob_probe import compare_pair  # noqa: E402

RUNS_ROOT = Path("/global/cfs/cdirs/m4999/team11/runs")
CASE = re.compile(r"^(?P<w>[a-z_]+_in\d+_out\d+)_r(?P<r>[\d.]+)_n(?P<n>\d+)_repeat(?P<k>\d+)__")
RATIO_FIELDS = ("tok_s", "steady_tok_s", "ttft_p50", "ttft_p99", "tpot_p50", "tpot_p99",
                "e2e_p99", *(f"goodput_{name}" for name in SLOS))
# System settings worth recording per label; the rest is in the folder's own config.
IDENTITY = ("type", "attention_gpus", "ffn_gpus", "data_parallel_size", "tensor_parallel_size",
            "role_data_parallel_size", "attention_data_parallel_size", "ffn_data_parallel_size",
            "connector", "connector_options", "optimizations", "optimization_digest", "placement")
OPTIONS = ("enable_dbo", "enforce_eager", "compilation_config", "max_num_seqs",
           "max_num_batched_tokens", "enable_prefix_caching", "speculative_config")


def resolve(source, runs_root):
    """LABEL=SOURCE -> experiment folder."""
    if ".yaml:" in source:
        config_path, system = source.rsplit(":", 1)
        bench = Path(__file__).resolve().parent.parent / "benchmarks"
        sys.path.insert(0, str(bench))
        from configuration import experiment_name, load_config  # noqa: E402  (needs env.sh serve)
        config = load_config(Path(config_path), system)
        return Path(config["client"]["output_dir"]) / experiment_name(config)
    path = Path(source).expanduser()
    if not path.is_dir() and not path.is_absolute():
        path = runs_root / source
    if not path.is_dir():
        sys.exit(f"Error: experiment folder not found: {source}")
    return path


def parse_systems(items, runs_root):
    systems = {}
    for item in items:
        label, sep, source = item.partition("=")
        if not sep or not label or not source:
            sys.exit(f"Error: expected LABEL=SOURCE, got {item!r}")
        if label in systems:
            sys.exit(f"Error: duplicate label {label!r}")
        systems[label] = resolve(source, runs_root)
    return systems


def identity(folder):
    """Settings that tell systems apart, read from the folder's server or first case config."""
    configs = [folder / "server" / "config.yaml"] + sorted(folder.glob("*/config.yaml"))
    path = next((p for p in configs if p.exists()), None)
    if path is None:
        return {"folder": str(folder)}
    config = yaml.safe_load(path.read_text())
    system, options = config.get("system", {}), config.get("server", {}).get("options", {})
    return {"folder": str(folder), "system_name": config.get("system_name"),
            "system": {k: system[k] for k in IDENTITY if k in system},
            "options": {k: options[k] for k in OPTIONS if k in options},
            "request_rates": config.get("request_rates"), "num_requests": config.get("num_requests")}


def coverage(systems, num_requests):
    """Status of every (workload, rate) any system has a full-size case for."""
    status = {}
    for label, folder in systems.items():
        for case in folder.iterdir():
            m = CASE.match(case.name)
            if not m:
                continue
            n = int(m["n"])
            if (n != num_requests) if num_requests else n < MIN_REQUESTS:
                continue
            try:
                summary = json.loads((case / "summary.json").read_text())
                state = summary["status"]
                if state == "complete" and summary["failed_requests"]:
                    state = f"complete, {summary['failed_requests']} failed"
            except (OSError, ValueError, KeyError):
                state = "incomplete"
            key = (m["w"], float(m["r"]), label)
            # Repeats: report the worst state, so one bad repeat is visible.
            if status.get(key, "complete") == "complete":
                status[key] = state
    planned = {label: identity(folder).get("request_rates") for label, folder in systems.items()}

    def state(w, r, label):
        if (w, r, label) in status:
            return status[(w, r, label)]
        rates = planned[label]
        return "not in sweep" if rates and r not in map(float, rates) else "missing"
    points = sorted({(w, r) for w, r, _ in status})
    return [dict(workload=w, rate=r, **{label: state(w, r, label) for label in systems})
            for w, r in points]


def ratio(a, b):
    return a / b if a is not None and b else None


def write(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summarize(points, systems, reference):
    rows = []
    for w in sorted({p["workload"] for p in points}):
        lowest = min(p["rate"] for p in points if p["workload"] == w)
        per = {}
        for label in systems:
            ps = [p for p in points if p["workload"] == w and p["system"] == label]
            if not ps:
                continue
            row = dict(workload=w, system=label, points=len(ps),
                       rates=" ".join(f"{p['rate']:g}" for p in sorted(ps, key=lambda p: p["rate"])),
                       max_tok_s=max(p["tok_s"] for p in ps),
                       max_steady_tok_s=max(p["steady_tok_s"] for p in ps))
            first = min(p["rate"] for p in ps)
            # SLO capacity walks up from the system's own lowest rate; rates below it that other
            # systems ran are unknown, so the capacity is not comparable without this flag.
            row["untested_below"] = first if first > lowest else None
            for name in SLOS:
                top = max(ps, key=lambda p: p[f"goodput_{name}"])
                row[f"max_goodput_{name}"], row[f"max_goodput_{name}_rate"] = top[f"goodput_{name}"], top["rate"]
                row[f"slo_capacity_{name}"] = slo_capacity(ps, name)
            per[label] = row
        ref = per.get(reference)
        for label, row in per.items():
            for field in ("max_tok_s", "max_steady_tok_s", *(f"max_goodput_{n}" for n in SLOS),
                          *(f"slo_capacity_{n}" for n in SLOS)):
                row[f"{field}_vs_ref"] = ratio(row[field], ref and ref[field])
            rows.append(row)
    return rows


def show(rows, reference, coverage_rows, systems):
    def num(v, fmt):
        return "-" if v is None else format(v, fmt)
    print(f"Reference: {reference}   (x = ratio to reference; SLO cap = highest rate meeting the SLO "
          "for 90% of requests at it and every lower tested rate;\n"
          "  * = this system did not run the lowest rates, so its cap counts only from its first rate)\n")
    head = f"{'workload':16}{'system':22}{'pts':>4}{'steady tok/s':>13}{'x':>6}"
    for name in SLOS:
        head += f"{'good ' + name[:5]:>13}{'x':>6}{'SLO cap':>8}"
    print(head)
    last = None
    for r in rows:
        w = r["workload"].split("_in")[0]
        line = f"{(w if w != last else ''):16}{r['system'][:21]:22}{r['points']:>4}"
        line += f"{r['max_steady_tok_s']:>13.0f}{num(r['max_steady_tok_s_vs_ref'], '.2f'):>6}"
        for name in SLOS:
            cap = f"{r[f'slo_capacity_{name}']:g}" + ("*" if r["untested_below"] else "")
            line += (f"{r[f'max_goodput_{name}']:>13.0f}{num(r[f'max_goodput_{name}_vs_ref'], '.2f'):>6}"
                     f"{cap:>8}")
        print(line)
        last = w
    flagged = [r for r in rows if r["untested_below"]]
    if flagged:
        print("\n* SLO cap measured only from the first rate the system ran:")
        for r in flagged:
            print(f"  {r['workload'].split('_in')[0]:14} {r['system']:22} first rate {r['untested_below']:g} "
                  f"(rates: {r['rates']})")
    gaps = [(c["workload"].split("_in")[0], c["rate"], label, c[label])
            for c in coverage_rows for label in systems if c[label] not in ("complete", "not in sweep")]
    states = [c[l] for c in coverage_rows for l in systems if c[l] != "not in sweep"]
    print(f"\nCoverage: {states.count('complete')} complete of {len(states)} planned system-points")
    for w, r, label, state in gaps:
        print(f"  {w:14} r{r:<5g} {label:22} {state}")


def noise_rows(pairs, runs_root, n):
    """Exact-match between two runs of one system, at every point both have."""
    rows = []
    for a_src, b_src in pairs:
        a, b = resolve(a_src, runs_root), resolve(b_src, runs_root)
        ia, ib = identity(a), identity(b)
        if (ia.get("system"), ia.get("options")) != (ib.get("system"), ib.get("options")):
            print(f"Warning: --noise {a_src} {b_src}: settings differ; not a same-system pair", file=sys.stderr)
        ca, cb = cases(a, n), cases(b, n)
        for key in sorted(set(ca) & set(cb)):
            row = compare_text(key, ca[key][min(ca[key])], cb[key][min(cb[key])])
            rows.append(dict(pair=f"{a.name} | {b.name}", folder_a=str(a), folder_b=str(b), **row))
        if not set(ca) & set(cb):
            print(f"Warning: --noise {a_src} {b_src}: no shared full-size points", file=sys.stderr)
    return rows


def noise_floor(rows, workload, rate):
    """(floor, where from): this point, else this workload, else all pairs."""
    for scope, match in (("point", lambda r: (r["workload"], r["rate"]) == (workload, rate)),
                         ("workload", lambda r: r["workload"] == workload), ("all", lambda r: True)):
        fracs = [r["exact_frac"] for r in rows if match(r)]
        if fracs:
            return sum(fracs) / len(fracs), scope
    return None, None


def probe_rows(probe_dir, labels, reference):
    """logprob_probe.compare_pair for every label with a probe file."""
    def load(label):
        path = probe_dir / f"{label}.json"
        return json.loads(path.read_text()) if path.exists() else None
    ref = load(reference)
    if ref is None:
        print(f"Warning: --probe: no {probe_dir / (reference + '.json')}", file=sys.stderr)
        return []
    rows = []
    for label in labels:
        run = load(label)
        if label == reference or run is None:
            continue
        rows.append(dict(system=label, probe_reference=reference, errors=len(run["errors"]),
                         **compare_pair(ref, run)))
    return rows


def show_correctness(correctness, noise, probe, systems, reference):
    if not correctness:
        return
    print(f"\nOutput agreement with {reference} (exact-match fraction of requests, mean over shared points)")
    if noise:
        fracs = [r["exact_frac"] for r in noise]
        print(f"  run-to-run floor (same system twice, {len(noise)} points): "
              f"{sum(fracs) / len(fracs):.3f}  (range {min(fracs):.3f}-{max(fracs):.3f})")
    for label in systems:
        rs = [r for r in correctness if r["system"] == label]
        if not rs:
            continue
        line = f"  {label:22} {sum(r['exact_frac'] for r in rs) / len(rs):.3f} over {len(rs):2} points"
        if noise:
            borrowed = sum(r["noise_floor_from"] != "point" for r in rs)
            line += f"   beyond floor {sum(r['excess_mismatch'] for r in rs) / len(rs):+.3f}"
            line += f"  ({borrowed} points use a floor measured elsewhere)" if borrowed else ""
        print(line)
    if probe:
        print(f"\nLogprob probe vs {probe[0]['probe_reference']} (|dlogprob| on teacher-forced tokens; "
              "flip gap = largest reference top1-top2 margin where the argmax changes)")
        for r in probe:
            print(f"  {r['system']:22} mean {r['lp_mean']:.4f}  p99 {r['lp_p99']:.4f}  max {r['lp_max']:.4f}  "
                  f"top1 {r['top1_agree']:.4f}  flip gap {r['flip_gap_max']:.3f}  greedy same {r['gen_same']}"
                  + (f"  ({r['errors']} probe errors)" if r["errors"] else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("systems", nargs="+", metavar="LABEL=SOURCE")
    ap.add_argument("-o", "--output-dir", type=Path, required=True)
    ap.add_argument("--reference", help="Label to compare against (default: the first system)")
    ap.add_argument("-n", "--num-requests", type=int, default=2000,
                    help="Use only cases of this size (default 2000; 0 = all but pilots)")
    ap.add_argument("--runs-root", type=Path, default=RUNS_ROOT,
                    help=f"Base for relative SOURCE folders (default {RUNS_ROOT})")
    ap.add_argument("--noise", nargs=2, action="append", default=[], metavar=("SOURCE_A", "SOURCE_B"),
                    help="Two runs of the same system and code: the exact-match noise floor (repeatable)")
    ap.add_argument("--probe", type=Path, metavar="DIR",
                    help="Folder of scripts/logprob_probe.py results named <label>.json")
    ap.add_argument("--probe-reference", default="colocated",
                    help="Probe file every system is compared with (default colocated, the plain model)")
    a = ap.parse_args()
    systems = parse_systems(a.systems, a.runs_root)
    reference = a.reference or next(iter(systems))
    if reference not in systems:
        sys.exit(f"Error: --reference {reference!r} is not one of {list(systems)}")
    n = a.num_requests or None

    found = {label: cases(folder, n) for label, folder in systems.items()}
    points = []
    for label, cs in found.items():
        if not cs:
            print(f"Warning: {label}: no complete full-size cases in {systems[label]}", file=sys.stderr)
        for key in sorted(cs):
            p = mean_point(label, key, cs[key])
            p["saturated"] = saturated(p)
            points.append(p)
    ref = {(p["workload"], p["rate"]): p for p in points if p["system"] == reference}
    for p in points:
        r = ref.get((p["workload"], p["rate"]))
        for field in RATIO_FIELDS:
            p[f"{field}_vs_ref"] = ratio(p[field], r and r[field])

    correctness = []
    for label, cs in found.items():
        if label == reference:
            continue
        for key in sorted(set(cs) & set(found[reference])):
            row = compare_text(key, cs[key][min(cs[key])], found[reference][key][min(found[reference][key])])
            correctness.append(dict(system=label, reference=reference, **row))
    noise = noise_rows(a.noise, a.runs_root, n)
    if noise:
        for row in correctness:
            floor, scope = noise_floor(noise, row["workload"], row["rate"])
            row.update(noise_floor=floor, noise_floor_from=scope, excess_mismatch=floor - row["exact_frac"])
    probe = probe_rows(a.probe, systems, a.probe_reference) if a.probe else []

    rows = summarize(points, systems, reference)
    coverage_rows = coverage(systems, n)
    a.output_dir.mkdir(parents=True, exist_ok=True)
    write(a.output_dir / "points.csv", points)
    write(a.output_dir / "summary.csv", rows)
    write(a.output_dir / "coverage.csv", coverage_rows)
    write(a.output_dir / "correctness.csv", correctness)
    write(a.output_dir / "noise.csv", noise)
    write(a.output_dir / "probe.csv", probe)
    (a.output_dir / "sources.json").write_text(json.dumps(
        {"reference": reference, "num_requests": n,
         "systems": {label: identity(folder) for label, folder in systems.items()}}, indent=2) + "\n")

    show(rows, reference, coverage_rows, systems)
    show_correctness(correctness, noise, probe, systems, reference)
    mismatched = [c for c in correctness if not c["identical_requests"]]
    if mismatched:
        print(f"\nWARNING: {len(mismatched)} points did not get identical requests to {reference}:")
        for c in mismatched:
            print(f"  {c['system']} {c['workload']} r{c['rate']:g}")
    extra = "".join(f", {name}" for name, rows in (("noise.csv", noise), ("probe.csv", probe)) if rows)
    print(f"\nWrote {a.output_dir}/points.csv, summary.csv, coverage.csv, correctness.csv{extra}, sources.json")


if __name__ == "__main__":
    main()
