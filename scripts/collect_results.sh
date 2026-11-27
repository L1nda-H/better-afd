#!/usr/bin/env bash
# After your baseline jobs finish: check that every point is complete, then
# copy the small per-point records (summaries, configs, exact launch commands;
# under 1 MB per system) into baseline_results/runs/<system>/ to inspect
# locally. The full per-request data stays in the shared folder.
#
#   bash scripts/collect_results.sh afd afd_dbo
#   bash scripts/collect_results.sh colocated
#   bash scripts/collect_results.sh afd --partial   # copy what exists even if points are missing
#
# Run on a login node from the repo root; no GPUs needed.
set -euo pipefail
cd "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
# BASELINE_CONFIG overrides the spec, for testing the scripts on a small config.
CONFIG=${BASELINE_CONFIG:-benchmarks/configs/baseline.yaml}
partial=false
systems=()
for arg in "$@"; do
  case "$arg" in
    --partial) partial=true ;;
    colocated|afd|afd_dbo) systems+=("$arg") ;;
    *) echo "Unknown argument: $arg (systems: colocated afd afd_dbo)" >&2; exit 2 ;;
  esac
done
[[ ${#systems[@]} -gt 0 ]] || { echo "Name the systems you ran, e.g.: bash scripts/collect_results.sh afd afd_dbo" >&2; exit 2; }

set +u; source env.sh serve >/dev/null; set -u
if ! python3 benchmarks/baseline_status.py --config "$CONFIG" check "${systems[@]}"; then
  if ! $partial; then
    echo >&2
    echo "Some points are missing. Resubmit your run_baseline.sh job to finish them," >&2
    echo "or pass --partial to copy what exists." >&2
    exit 1
  fi
fi
python3 benchmarks/baseline_status.py --config "$CONFIG" collect "${systems[@]}" --dest baseline_results/runs || true
echo
echo "Records written to baseline_results/runs/ for local inspection; the shared runs folder is the record."
