#!/usr/bin/env bash
# Compare the three baseline systems once all of them have finished, whoever
# ran them. Reads the full results from the shared folder (client.output_dir
# in baseline.yaml) and writes plots and tables to baseline_results/comparison/.
#
#   bash scripts/compare_baseline.sh            # needs all 24 points for every system
#   bash scripts/compare_baseline.sh --partial  # compare whatever points exist
#
# Run on a login node from the repo root; no GPUs needed.
set -euo pipefail
cd "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
# BASELINE_CONFIG overrides the spec, for testing the scripts on a small config.
CONFIG=${BASELINE_CONFIG:-benchmarks/configs/baseline.yaml}
OUT=baseline_results/comparison
partial=false
for arg in "$@"; do
  case "$arg" in
    --partial) partial=true ;;
    *) echo "Unknown argument: $arg" >&2; exit 2 ;;
  esac
done

set +u; source env.sh serve >/dev/null; set -u
echo "Status of the shared results:"
if ! python3 benchmarks/baseline_status.py --config "$CONFIG" check colocated afd afd_dbo; then
  $partial || { echo >&2; echo "Not every system is complete; pass --partial to compare anyway." >&2; exit 1; }
fi
colocated=$(python3 benchmarks/baseline_status.py --config "$CONFIG" dir colocated)
afd=$(python3 benchmarks/baseline_status.py --config "$CONFIG" dir afd)
afd_dbo=$(python3 benchmarks/baseline_status.py --config "$CONFIG" dir afd_dbo)
num_requests=$(python3 -c "import yaml; print(yaml.safe_load(open('$CONFIG'))['num_requests'])")

set +u; source env.sh analysis >/dev/null; set -u
rm -rf "$OUT"
mkdir -p "$OUT"
echo
python3 analyze.py "$colocated" "$afd" "$afd_dbo" --labels colocated afd afd_dbo -o "$OUT/plots"
python3 scripts/plot_comparison.py "$colocated" "$afd" "$afd_dbo" -n "$num_requests" -o "$OUT/figures" --formats png pdf
compare() {  # compare <label-a> <dir-a> <label-b> <dir-b>
  local dir="$OUT/$1_vs_$3"
  mkdir -p "$dir"
  echo; echo "===== $1 vs $3"
  python3 scripts/compare.py "$2" "$4" --labels "$1" "$3" -n "$num_requests" -o "$dir" | tee "$dir/summary.txt"
}
compare afd "$afd" colocated "$colocated"
compare afd_dbo "$afd_dbo" colocated "$colocated"
compare afd_dbo "$afd_dbo" afd "$afd"
cat <<EOF

Comparison written to $OUT. To publish it:
  git add $OUT
  git commit -m "Add baseline comparison"
  git push origin alice
EOF
