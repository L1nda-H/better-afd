#!/usr/bin/env bash
#SBATCH -N 1
#SBATCH -C gpu&hbm80g
#SBATCH --gpus-per-node 4
#SBATCH -q debug
#SBATCH -t 00:30:00
#SBATCH -A m4999
#SBATCH -J afd-probe
#SBATCH -o results/run_logprob_probe-%j.out
# Numerical-agreement probe (scripts/logprob_probe.py): start each system,
# score fixed passages and greedy prompts one request at a time, stop it.
# Reference is colocated (the plain model); compare afd and dc against it.
#
#   sbatch scripts/run_logprob_probe.sh                       # colocated afd dc dc_fused
#   sbatch scripts/run_logprob_probe.sh baseline.yaml:afd     # some systems
#
# Server logs go to runs/logprob-probe/, never into the benchmark folders.
# Systems that already have a probe file are skipped, so resubmitting resumes.
set -euo pipefail
REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$REPO_ROOT"

OUT=/global/cfs/cdirs/m4999/team11/runs/logprob-probe
ALL=(baseline.yaml:colocated baseline.yaml:afd ablation.yaml:dc ablation.yaml:dc_fused)
specs=("$@")
[[ ${#specs[@]} -gt 0 ]] || specs=("${ALL[@]}")
[[ -n "${SLURM_JOB_ID:-}" ]] || { echo "Run inside a GPU allocation (sbatch or salloc)" >&2; exit 1; }

umask 002
set +u; source env.sh serve; set -u
set +u; module load cudatoolkit/12.9; set -u
TMP=/tmp/$USER-probe-$SLURM_JOB_ID
mkdir -p "$TMP" "$OUT"

stop_vllm() {
  for _ in $(seq 60); do
    pgrep -u "$USER" -f 'vllm serve|VLLM::' >/dev/null || return 0
    sleep 2
  done
  pkill -KILL -u "$USER" -f 'vllm serve|VLLM::' || true
  sleep 5
}

failed=()
for spec in "${specs[@]}"; do
  cfg=${spec%%:*}; system=${spec#*:}
  dest="$OUT/$system.json"
  if [[ -s "$dest" ]]; then echo "===== $system: already probed ($dest)"; continue; fi
  # Same config, only client.output_dir redirected, so server logs stay out
  # of the shared benchmark folders.
  probe_cfg="$TMP/${cfg%.yaml}-probe.yaml"
  python3 - "benchmarks/configs/$cfg" "$probe_cfg" "$OUT" <<'EOF'
import sys, yaml
src, dst, out = sys.argv[1:]
c = yaml.safe_load(open(src))
c["client"]["output_dir"] = out
yaml.safe_dump(c, open(dst, "w"), sort_keys=False)
EOF
  echo "===== $system ($cfg): starting server ($(date))"
  python3 benchmarks/serve.py --config "$probe_cfg" --system "$system" &
  server_pid=$!
  if python3 scripts/logprob_probe.py run --label "$system" --out "$dest.tmp" --server-pid "$server_pid"; then
    mv "$dest.tmp" "$dest"
  else
    failed+=("$system")
    [[ -f "$dest.tmp" ]] && mv "$dest.tmp" "$OUT/$system.partial.json"
  fi
  kill -TERM "$server_pid" 2>/dev/null || true
  wait "$server_pid" 2>/dev/null || true
  stop_vllm
  echo "===== $system: done ($(date))"
done

ls "$OUT"/*.json 2>/dev/null | grep -v partial | grep -q colocated.json && \
  python3 scripts/logprob_probe.py compare "$OUT/colocated.json" \
    $(for s in afd dc dc_fused; do [[ -s "$OUT/$s.json" ]] && echo "$OUT/$s.json"; done) || true
[[ ${#failed[@]} -eq 0 ]] || { echo "FAILED: ${failed[*]}" >&2; exit 1; }
