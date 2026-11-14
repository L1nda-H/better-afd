#!/usr/bin/env python3
"""Analyze Nsight captures in a directory using the configured CCL-Bench checkout."""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys


METRICS = {
    "communication_fraction": "% of summed kernel time",
    "compute_comm_overlap": "% of communication time overlapped with compute",
    "total_communication_time": "summed GPU seconds",
}


def ccl_root():
    if os.environ.get("CCL_BENCH_ROOT"):
        return Path(os.environ["CCL_BENCH_ROOT"]).expanduser()
    if os.environ.get("AFD_WORK"):
        return Path(os.environ["AFD_WORK"]) / "deps/ccl-bench"
    if os.environ.get("PSCRATCH"):
        return Path(os.environ["PSCRATCH"]) / "better-afd-work/deps/ccl-bench"
    raise ValueError("Set CCL_BENCH_ROOT or source activate_ccl.sh first")


def analyze(prefix, entrypoint):
    report = Path(str(prefix) + ".nsys-rep")
    sqlite = Path(str(prefix) + ".sqlite")
    destination = prefix.parent / "ccl-analysis" / prefix.name
    destination.mkdir(parents=True, exist_ok=True)
    nsys = shutil.which("nsys")
    if not sqlite.is_file():
        if not nsys:
            raise ValueError(f"{sqlite} is missing; load Nsight Systems to export {report}")
        subprocess.run([nsys, "export", "--type=sqlite", f"--output={sqlite}", str(report)],
                       check=True)
        if not sqlite.is_file():
            raise ValueError(f"Nsight did not produce {sqlite}")

    # CCL-Bench discovers the first YAML and SQLite file in its input directory.
    # Keep a dedicated, unambiguous view instead of modifying benchmark artifacts.
    card = destination / "workload_card.yaml"
    link = destination / "nsys_0.sqlite"
    extra = [p.name for p in destination.iterdir()
             if (p.suffix in (".yaml", ".yml") and p != card)
             or (p.suffix == ".sqlite" and p != link)]
    if extra:
        raise ValueError(f"Unexpected analysis inputs in {destination}: {extra}")
    if link.is_symlink():
        link.unlink()
    elif link.exists():
        raise ValueError(f"Refusing to replace non-symlink input: {link}")
    link.symlink_to(sqlite.resolve())
    card.write_text(
        "version: 1\n"
        "description: Nsight capture analysis\n"
        "metric_source:\n"
        "  traces: [nsys]\n"
    )

    result = {"source_sqlite": str(sqlite.resolve()), "capture_scope": "entire report",
              "ccl_bench_root": str(entrypoint.parents[1]), "metrics": {}, "errors": {}}
    print(f"\nCapture: {prefix.name}", flush=True)
    for metric, unit in METRICS.items():
        process = subprocess.run(
            [sys.executable, str(entrypoint), "--trace", str(destination), "--metric", metric],
            capture_output=True, text=True)
        (destination / f"{metric}.log").write_text(process.stdout + process.stderr)
        try:
            if process.returncode:
                raise ValueError(f"CCL-Bench exited with status {process.returncode}")
            value = float(process.stdout.strip().splitlines()[-1])
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"CCL-Bench returned unavailable value {value}")
            result["metrics"][metric] = {"value": value, "unit": unit}
            print(f"  {metric}: {value:.4f} ({unit})", flush=True)
        except (ValueError, IndexError) as error:
            result["errors"][metric] = str(error)
            print(f"  {metric}: FAILED; see {destination / (metric + '.log')}", file=sys.stderr)

    if nsys and report.is_file():
        stats = subprocess.run([nsys, "stats", "--report", "cuda_gpu_kern_sum", str(report)],
                               capture_output=True, text=True)
        stats_path = destination / "kernel_summary.txt"
        stats_path.write_text(stats.stdout + stats.stderr)
        if stats.returncode:
            result["errors"]["kernel_summary"] = f"nsys stats failed; see {stats_path}"
            print(result["errors"]["kernel_summary"], file=sys.stderr)
        else:
            print(f"  Kernel breakdown: {stats_path}", flush=True)
    else:
        print("  Kernel breakdown skipped (requires nsys and the .nsys-rep file).", flush=True)

    result["status"] = "failed" if result["errors"] else "complete"
    (destination / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"  Results: {destination / 'metrics.json'}", flush=True)
    return not result["errors"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path, help="Directory containing .sqlite or .nsys-rep captures")
    args = parser.parse_args()
    directory = args.output_dir.expanduser().resolve()
    if not directory.is_dir():
        parser.error(f"Not a directory: {directory}")
    try:
        entrypoint = ccl_root().resolve() / "tools/main.py"
        if not entrypoint.is_file():
            raise ValueError(f"CCL-Bench entry point not found: {entrypoint}")
        prefixes = sorted({p.with_suffix("") for p in directory.iterdir()
                           if p.is_file() and p.suffix in (".sqlite", ".nsys-rep")})
        if not prefixes:
            raise ValueError(f"No .sqlite or .nsys-rep captures found directly in {directory}")
        print(f"Analyzing {len(prefixes)} capture(s) with {entrypoint.parents[1]}", flush=True)
        print("Metrics cover the entire capture, including startup/warm-up if recorded.", flush=True)
        all_ok = True
        for prefix in prefixes:
            try:
                all_ok = analyze(prefix, entrypoint) and all_ok
            except (OSError, ValueError, subprocess.CalledProcessError) as error:
                print(f"{prefix.name}: {error}", file=sys.stderr)
                all_ok = False
        return 0 if all_ok else 1
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
