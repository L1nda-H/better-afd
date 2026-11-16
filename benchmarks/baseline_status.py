#!/usr/bin/env python3
"""Locate baseline results and report which full-size points are complete.

    python3 benchmarks/baseline_status.py dir <system>        # print the experiment folder
    python3 benchmarks/baseline_status.py check <system>...   # per-system status; exit 1 if any incomplete
    python3 benchmarks/baseline_status.py cases <system>      # print completed case folders, one per line
    python3 benchmarks/baseline_status.py collect <system>... --dest baseline_results/runs
                                                              # copy the small per-point records for git

Uses the same naming as the client, so it finds results whichever teammate
ran them. Pilot points never count.
"""
import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

from configuration import ROOT, experiment_name, load_config
from run_benchmark import case_complete, case_name

CONFIG = ROOT / "benchmarks/configs/baseline.yaml"
# Small per-point files worth keeping in git; the per-request .jsonl files
# (tens of MB per point) stay in the shared folder.
CASE_FILES = ("summary.json", "config.yaml", "metadata.json", "workload_card.yaml")
SERVER_FILES = ("commands.json", "config.yaml")


def experiment_dir(config):
    return Path(config["client"]["output_dir"]) / experiment_name(config)


def expected_cases(config):
    for workload in config["workloads"]:
        for rate in config["request_rates"]:
            for repeat in range(1, config["repeats"] + 1):
                yield f"{workload['name']} r{rate:g} repeat{repeat}", case_name(config, workload, rate, repeat)


def collect(folder, done, dest):
    if dest.exists():
        shutil.rmtree(dest)
    (dest / "server").mkdir(parents=True)
    for name in SERVER_FILES:
        if (folder / "server" / name).exists():
            shutil.copy2(folder / "server" / name, dest / "server" / name)
    rows = []
    for label, name in done:
        (dest / name).mkdir()
        for file in CASE_FILES:
            if (folder / name / file).exists():
                shutil.copy2(folder / name / file, dest / name / file)
        s = json.loads((folder / name / "summary.json").read_text())
        workload, rate, _ = label.split()
        row = {"workload": workload, "request_rate": rate[1:], "case": name,
               "completed": s["completed_requests"], "failed": s["failed_requests"],
               "output_tok_s": round(s["output_tokens_per_s"], 1),
               "requests_s": round(s["completed_requests_per_s"], 2)}
        for metric in ("ttft_ms", "tpot_ms", "e2e_latency_ms"):
            for stat in ("p50", "p99"):
                value = (s.get(metric) or {}).get(stat)
                row[f"{metric[:-3]}_{stat}_ms"] = None if value is None else round(value, 1)
        rows.append(row)
    if rows:
        with (dest / "points.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("dir", "check", "cases", "collect"))
    parser.add_argument("systems", nargs="+")
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--dest", type=Path, help="collect: destination root (one subfolder per system)")
    args = parser.parse_args()
    all_complete = True
    for system in args.systems:
        config = load_config(args.config, system)
        folder = experiment_dir(config)
        if args.action == "dir":
            print(folder)
            continue
        cases = list(expected_cases(config))
        done = [(label, name) for label, name in cases if case_complete(folder / name)]
        if args.action == "cases":
            for _, name in done:
                print(folder / name)
            continue
        if args.action == "collect":
            if not args.dest:
                parser.error("collect needs --dest")
            collect(folder, done, args.dest / system)
            print(f"{system:10} copied {len(done)}/{len(cases)} points to {args.dest / system}")
            all_complete = all_complete and len(done) == len(cases)
            continue
        missing = [label for label, name in cases if not case_complete(folder / name)]
        all_complete = all_complete and not missing
        print(f"{system:10} {len(done):>2}/{len(cases)} points complete  {folder}")
        if missing:
            print("           missing: " + ", ".join(missing))
    return 0 if all_complete else 1


if __name__ == "__main__":
    sys.exit(main())
