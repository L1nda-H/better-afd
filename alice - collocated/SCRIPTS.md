# Colocation scripts

All scripts are in `alice - collocated/scripts/`. Launch them on the compute node through `srun`, as shown in
[SETUP.md](SETUP.md), except `frontier.py`, which runs anywhere.

| Script | Purpose |
| --- | --- |
| `campaign.sh <stage>` | Runs a whole stage: a list of configs, one server at a time |
| `run_config.sh` | Starts one server, waits for `/health`, runs its sweeps, stops it |
| `serve.sh` | Launches `vllm serve` for one layout |
| `sweep.sh` | Runs one load sweep against a running server |
| `summarize.py` | Turns one sweep directory into `summary.csv` |
| `frontier.py` | Merges sweeps, averages seeds, computes the envelope, draws figures |

## Layouts (`CONFIG`)

| Value | Layout |
| --- | --- |
| `c1_tp4` | TP4 |
| `c2_tp4ep` | TP4 + expert parallel |
| `c3_dp4ep` | DP4 + expert parallel |
| `c4_tp2dp2` | TP2 x DP2 |
| `c4e_tp2dp2ep` | TP2 x DP2 + expert parallel |
| `c5_dp4` | DP4 without expert parallel |

## Workloads (`WORKLOAD`)

| Value | Input / output tokens |
| --- | --- |
| `sharegpt` | Dataset lengths |
| `w2` | 1024 / 128 (prefill-heavy) |
| `w3` | 128 / 1024 (decode-heavy) |
| `w4` | 2048 / 512 (long context) |

## Running one config

```bash
CONFIG=c3_dp4ep SWEEPS="sharegpt:conc:42 sharegpt:rate:42" \
  bash "alice - collocated/scripts/run_config.sh"
```

`SWEEPS` is a space-separated list of `workload:mode:seed`.

| Variable | Default | Meaning |
| --- | --- | --- |
| `LEVELS` | conc `1 2 4 ... 512`; rate `1 2 4 8 12 16 24 32 48 64` | Load points |
| `PROMPT_FLOOR` | 500 | Minimum prompts per point |
| `NUM_PROMPTS` | unset | Fixed prompt count, overriding the scaling |
| `WARMUPS` | 32 | Discarded requests before each point |
| `MAX_NUM_SEQS`, `MAX_BATCHED_TOKENS` | vLLM default | Scheduler knobs |
| `PREFIX_CACHING` | 0 | Set to 1 only for a deliberate caching experiment |
| `RESULTS_ROOT` | `$AFD_WORK/results/colocation` | Where raw results go |

## How a sweep is measured

- **Modes:** `conc` is closed loop (`--request-rate inf --max-concurrency N`) and gives the frontier.
  `rate` is Poisson arrivals and gives latency and goodput.
- **Prompts per point:** `max(PROMPT_FLOOR, 10 x concurrency)` or `max(PROMPT_FLOOR, 120 s x rate)`.
- **Rate sweeps stop** after the first point below 90% of the offered rate.
- **Prefix caching is off** so that replaying a seed cannot skip prefill. `summary.csv` records the
  hit rate from the server log.
- **`--ignore-eos`** makes output length identical across systems, as in the AFD runs.

## Safety checks

`run_config.sh` refuses to start (exit 5) if another run holds the node lock, a server already answers
on the port, or a GPU has more than 1000 MiB in use. Two runs on one node share GPUs and the port, and
one run's cleanup kills the other's server.

Exit codes: 0 success, 3 server failed to start, 4 server died during a sweep, 5 refused to start.

## Output

```text
$AFD_WORK/results/colocation/<stage>/
    <config>[-q<seqs>b<tokens>]-<workload>-<mode>-s<seed>-<jobid>/
        <workload>-c<N>.json | <workload>-r<N>.json     per point, with per-request detail
        <workload>-c<N>.log, sweep.log, server.log, models.json, summary.csv
    _servers/                                           server logs
```

Summaries and figures:

```bash
source env.sh analysis
python "alice - collocated/scripts/frontier.py" "$AFD_WORK/results/colocation/<stage>" "alice - collocated/results/<stage>"
```

Key `summary.csv` columns: `steady_frac` is the share of the run spent at 90% or more of the
concurrency limit, which shows whether a point had enough requests. `goodput_interactive` uses
TTFT <= 500 ms and TPOT <= 50 ms, and `goodput_relaxed` uses TTFT <= 2 s and TPOT <= 100 ms.
