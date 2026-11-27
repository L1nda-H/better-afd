# Preliminary ablation matrix (superseded)

These tables and figures were built on 2026-11-27 from runs that already existed. They are not
the final ablation results. `scripts/run_ablation.sh` reruns every step on the full baseline
grid with one code version, and those results replace this folder.

Read them with these caveats:

- **The `dc_splits` row is mislabeled.** It is kernel-tuning's `afd_both`
  (`runs/kernel-tuning/...__879febaf79357dba`): dispatch_combine + mla_splits **+ tuned
  fused-MoE tiles**, so it is really the `dc_both` step. It has 1 point per workload, at a
  saturated rate, which is why its SLO capacity shows 0.
- **`dc_fused` has only 2 points** (chat 32 and 64 req/s). Its SLO capacity of 64 counts only
  from 32 req/s up; lower rates were never run. Tables regenerated with the current
  `compare_systems.py` mark such capacities with `*`.
- **Runs use different code versions.** `dc`, `dc_1a3f` and `dc_3a1f` come from the ffn-split
  sweep, and `dc_fused` from Dalton's dc-overlays rerun. Each used an older optimization digest
  than the code on main.
- **Exact output match (`tables/correctness.csv`) should be read against a run-to-run noise
  floor**, not against 100%. Two runs of the same system match on only about 78% of requests
  (chat, 32 req/s). `compare_systems.py --noise` reports this; `scripts/logprob_probe.py` is
  the direct numerical check.

Folder sources for every label are in `tables/sources.json`.
