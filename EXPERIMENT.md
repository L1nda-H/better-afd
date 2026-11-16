# Run a YAML benchmark

Assumes the environment and model are installed (see [SETUP.md](SETUP.md)).
Use the same YAML in both terminals; replace `<config>`, `<account>`, and
`<allocated-node>` below.

1. **Terminal 1 — allocate GPUs** from a Perlmutter login node. Match both GPU
   counts below to the YAML's `total_gpus` (four in this example):

   ```bash
   salloc -N 1 -C 'gpu&hbm40g' --gpus-per-node 4 -q interactive -t 01:00:00 -A m4999
   hostname
   ```

2. **Terminal 1 — start the server** on the allocated node:

   ```bash
   cd /global/u1/l/llh87/CS5470/better-afd
   source env.sh serve
   module load cudatoolkit/12.9
   bash scripts/server.sh benchmarks/configs/<config>.yaml
   ```

   Leave this running.

3. **Terminal 2 — connect to the same node**, using the hostname printed above,
   then run the client:

   ```bash
   ssh <allocated-node>
   cd /global/u1/l/llh87/CS5470/better-afd
   source env.sh serve
   module load cudatoolkit/12.9

   bash scripts/client.sh benchmarks/configs/<config>.yaml
   ```

   The client waits for model readiness. Results go to YAML's `client.output_dir`
   (default: `results/`).

4. **Finish:** stop the server with Ctrl-C in Terminal 1, then release the compute
   allocation from that terminal:

   ```bash
   scancel "$SLURM_JOB_ID"
   ```

   Alternatively, from a login terminal, find the allocation and cancel it:

   ```bash
   squeue -u "$USER"
   scancel <job-id>
   ```

   Exit Terminal 2's SSH session when done.

Restart the server after changing serving settings in the YAML. Run one benchmark
client at a time. See [benchmarks/README.md](benchmarks/README.md) for details.

## Optional Nsight profiling for CCL-Bench

Load the site's Nsight Systems module in the serving terminal, then enable
profiling without changing the YAML or client command:

```bash
AFD_PROFILE=1 bash scripts/server.sh benchmarks/configs/<config>.yaml
```

Run `scripts/client.sh` normally in the second terminal. After the client finishes,
stop the server with Ctrl-C and wait for the report and automatic SQLite export
to finish before releasing the allocation. Reports go under `$AFD_WORK/profiles/`
(or `results/profiles/` if `AFD_WORK` is unset), with unique timestamped names.
Set `AFD_PROFILE_OUTPUT=/path/to/report-prefix` to choose a different prefix.

The capture covers startup, warm-up, and the benchmark across both roles and
their child workers. It does not isolate the measured interval or run CCL-Bench
metrics; those require a prepared workload card alongside the SQLite export.
Profiling is off by default, and `--dry-run` never starts Nsight.

Analyze a profiling output directory after the serving process has stopped:

```bash
source activate_ccl.sh
python scripts/analyze_profile.py "$AFD_WORK/profiles"
```

The script analyzes every `.sqlite` or `.nsys-rep` capture directly in that
directory, pairing files with the same prefix. It creates the minimal CCL-Bench
metadata and SQLite link under the client's `results/<experiment>/ccl-analysis/<capture>/`, runs communication
fraction, compute/communication overlap, and total communication time, and saves
the results to `metrics.json` with individual metric logs. If Nsight Systems is
available, it also saves `kernel_summary.txt`; a missing SQLite export is generated
from the report when possible. Original capture files are retained.

New profiled server runs write a small `<capture>.metadata.json` next to the raw
trace, recording the client experiment directory from the resolved YAML. Analysis
uses that mapping automatically, even when a profiling directory contains captures
from different experiments. Raw traces remain on scratch; analysis outputs live
with the client results. Captures cover a whole server session, so they are grouped
at the experiment level rather than assigned to one workload/rate case.

For an older capture without this metadata, select its results directory explicitly:

```bash
python scripts/analyze_profile.py /path/to/capture.sqlite \
  --results-dir results/<experiment>
```

You can also point `--results-dir` at a specific existing client case directory.
When analyzing multiple captures with this override, all go to that same directory;
use a single capture file if they belong to different experiments.

Use the analysis environment installed by `SETUP.md`. `CCL_BENCH_ROOT` selects the
checkout; otherwise the script derives it from `AFD_WORK` or `PSCRATCH`. These
metrics cover the entire capture and do not replace the client's latency and
throughput results. Missing or failed metrics cause a nonzero exit status.
