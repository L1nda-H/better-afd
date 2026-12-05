#!/usr/bin/env bash
# Run scripts/nccl_dbo_order_repro.py over layouts x modes x message sizes,
# inside a 2-node GPU allocation. Same Slingshot NCCL env as multinode_ablation.yaml.
#   salloc -N 2 -C 'gpu&hbm80g' --gpus-per-node 4 -q interactive -t 00:30:00 -A m4999 \
#     bash scripts/run_nccl_dbo_order_repro.sh
set -uo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
set +u; source env.sh serve; set -u
module load cudatoolkit/12.9
export LD_LIBRARY_PATH=/global/common/software/nersc9/nccl/2.24.3/plugin/lib:${LD_LIBRARY_PATH:-}
export NCCL_NET="AWS Libfabric" NCCL_SOCKET_IFNAME=hsn NCCL_CROSS_NIC=2 NCCL_NET_GDR_LEVEL=PHB
export FI_CXI_DISABLE_HOST_REGISTER=1 FI_CXI_RDZV_THRESHOLD=0 NCCL_GRAPH_REGISTER=0
read -r node0 node1 <<< "$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -2 | tr '\n' ' ')"
export REPRO_MASTER=$node0
port=29611
# One case per line: layout | label | extra env | repro args | MiB sizes
cases=${REPRO_CASES:-"2node|stock|-|--attn stock --mode stock|4 8
2node|twostream|-|--attn twostream --mode stock|1 4 8 12 16
1node|twostream|-|--attn twostream --mode stock|4 8 16
2node|buffsize16M|NCCL_BUFFSIZE=16777216|--attn stock --mode stock|8 12 20"}
echo "nodes: $node0 $node1"
while IFS='|' read -r layout label extra args sizes; do
  [[ -n $layout ]] || continue
  [[ $extra == - ]] && extra=
  for mib in $sizes; do
    port=$((port + 1))
    if [[ $layout == 1node ]]; then
      launch=(srun --overlap -N1 -n2 -w "$node0" --gpus-per-node=2)
    else
      launch=(srun --overlap -N2 -n2 --ntasks-per-node=1 --gpus-per-node=1)
    fi
    # shellcheck disable=SC2086
    out=$(REPRO_PORT=$port timeout 120 "${launch[@]}" env $extra \
          python3 scripts/nccl_dbo_order_repro.py $args --mib "$mib" < /dev/null 2>&1 \
          | grep -E "^(OK|HANG)" | sort | sed -E 's/ (attn|mode|mib)=[^ ]+//g' | tr '\n' ' ')
    [[ -n $out ]] || out="NO-RESULT (timeout/crash)"
    printf '%-6s %-12s %5s MiB  %s\n' "$layout" "$label" "$mib" "$out"
  done
done <<< "$cases"
