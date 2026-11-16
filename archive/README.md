# Archive

Work from before the matched baseline was standardized (Nov 7, 2026). Nothing
here is used by the current harness; it is kept for reference. Paths inside
these files may point to old locations.

| Path | Contents |
|---|---|
| `alice-collocated/` | Colocated tuning and earlier AFD vs colocated comparisons (Alice), with CSVs, figures and their configs |
| `ec769-afd-baseline/` | First AFD baseline results and reproduction notes (Edwin) |
| `afd_2a2f_smoke/` | 2 Attention + 2 FFN smoke test with 20 ShareGPT requests (Abby) |
| `afd_2a2f_baseline.sh` | AFD plugin's example 2A2F launch script (Abby) |
| `configs/baseline-2026-11-06.yaml` | Previous `baseline.yaml` (single system, switched by editing `system.type`) |
| `configs/{colocated,afd,afd_dbo}.yaml` | Interim one-file-per-system configs, replaced by `systems:` in `baseline.yaml` |
| `EXPERIMENT.md` | Previous two-terminal run guide |
| `results-through-2026-11-07/` | Raw run data from earlier sweeps (3.3 GB). Kept on disk only (git-ignored) |
