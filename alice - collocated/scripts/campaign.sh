#!/bin/bash
# Run a campaign stage on the compute node, one server at a time.
#   bash "alice - collocated/scripts/campaign.sh" screen
# Stages are lines of "config|knob env|sweeps"; see SCRIPTS.md for what each stage is for.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STAGE="${1:?usage: campaign.sh <stage>}"
ROOT="$PSCRATCH/better-afd-work/results/colocation"
case "$STAGE" in
  screen)
    # One seed per layout to find which ones reach the envelope. Reduced floor: this only ranks layouts.
    export RESULTS_ROOT="$ROOT/screen" LEVELS="1 4 16 64 128 256 512" PROMPT_FLOOR=200
    PLAN="c3_dp4ep||sharegpt:conc:42
c1_tp4||sharegpt:conc:42
c2_tp4ep||sharegpt:conc:42
c4_tp2dp2||sharegpt:conc:42
c5_dp4||sharegpt:conc:42" ;;
  tune)
    # Scheduler knobs at the top of the load range. max_num_seqs defaults to 256 PER ENGINE, so TP layouts
    # (one engine) are capped at 256 running requests while DP4 gets 1024: compare them at matched limits.
    export RESULTS_ROOT="$ROOT/tune" LEVELS="512 1024 2048" NUM_PROMPTS=5000
    PLAN="c1_tp4|MAX_NUM_SEQS=512|sharegpt:conc:42
c1_tp4|MAX_NUM_SEQS=1024|sharegpt:conc:42
c1_tp4|MAX_NUM_SEQS=1024 MAX_BATCHED_TOKENS=16384|sharegpt:conc:42
c1_tp4|MAX_NUM_SEQS=1024 API_SERVERS=4|sharegpt:conc:42
c3_dp4ep||sharegpt:conc:42
c3_dp4ep|MAX_NUM_SEQS=512|sharegpt:conc:42
c3_dp4ep|MAX_NUM_SEQS=512 MAX_BATCHED_TOKENS=16384|sharegpt:conc:42" ;;
  tune2)
    # Push past the edge of the first grid: DP4+EP had not peaked, and TP4's best setting was at the grid limit.
    export RESULTS_ROOT="$ROOT/tune" LEVELS="2048 4096" NUM_PROMPTS=10000
    PLAN="c3_dp4ep|MAX_NUM_SEQS=1024 MAX_BATCHED_TOKENS=16384|sharegpt:conc:42
c5_dp4|MAX_NUM_SEQS=512 MAX_BATCHED_TOKENS=16384|sharegpt:conc:42
c1_tp4|MAX_NUM_SEQS=2048 MAX_BATCHED_TOKENS=16384|sharegpt:conc:42
c1_tp4|MAX_NUM_SEQS=2048 MAX_BATCHED_TOKENS=32768|sharegpt:conc:42" ;;
  final-a|final-b|final-c|mid)
    # Final numbers at the tuned settings from the tune stages. Split to fit 4-hour interactive allocations.
    # mid reorders the work for the midpoint review, most useful first. It stops at concurrency 2048:
    # estimated steady-state throughput does not rise past that, and TPOT doubles.
    export RESULTS_ROOT="$ROOT/final"
    TP="MAX_NUM_SEQS=1024 MAX_BATCHED_TOKENS=${TP_BATCHED:-16384}"
    DP="MAX_NUM_SEQS=1024 MAX_BATCHED_TOKENS=16384"
    C_TP="LEVELS=1,2,4,8,16,32,64,128,256,512,1024,2048"
    C_DP="LEVELS=1,2,4,8,16,32,64,128,256,512,1024,2048,4096"
    R="LEVELS=1,2,4,8,16,32,48,64,96,128"
    W="LEVELS=1,4,16,64,256,1024 PROMPT_FLOOR=100"
    M="LEVELS=1,2,4,8,16,32,64,128,256,512,1024,2048"
    case "$STAGE" in
      mid) PLAN="c3_dp4ep|$DP $M|sharegpt:conc:42
c5_dp4|$DP $M|sharegpt:conc:42
c3_dp4ep|$DP $R|sharegpt:rate:42
c1_tp4|$TP $R|sharegpt:rate:42
c3_dp4ep|$DP $M|sharegpt:conc:43 sharegpt:conc:44" ;;
      final-a) PLAN="c1_tp4|$TP $C_TP|sharegpt:conc:42" ;;
      final-b) PLAN="c3_dp4ep|$DP $C_DP|sharegpt:conc:42 sharegpt:conc:43 sharegpt:conc:44
c1_tp4|$TP $C_TP|sharegpt:conc:43 sharegpt:conc:44
c5_dp4|$DP $C_DP|sharegpt:conc:42" ;;
      final-c) PLAN="c1_tp4|$TP $R|sharegpt:rate:42
c3_dp4ep|$DP $R|sharegpt:rate:42
c1_tp4|$TP $W|w2:conc:42 w3:conc:42 w4:conc:42
c3_dp4ep|$DP $W|w2:conc:42 w3:conc:42 w4:conc:42" ;;
    esac ;;
  *) echo "unknown stage $STAGE"; exit 2 ;;
esac
while IFS='|' read -r CFG KNOBS SWEEPS_; do
  [ -n "$CFG" ] || continue
  env CONFIG="$CFG" SWEEPS="$SWEEPS_" $KNOBS bash "$HERE/run_config.sh"
  rc=$?
  echo "$(date -Is) RESULT $CFG $KNOBS rc=$rc"
done <<< "$PLAN"
echo "$(date -Is) CAMPAIGN-END $STAGE"
