#!/usr/bin/env python3
"""Shared, open-loop serving benchmark; see benchmarks/README.md."""
import argparse
import asyncio
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import time
from datetime import datetime, timezone

import aiohttp
import yaml

from configuration import (DEFAULT_CONFIG, base_url, experiment_name, fingerprint,
                           load_config, read_server_state, server_fingerprint)

ROOT = Path(__file__).resolve().parents[1]


def case_name(config, workload, rate, repeat, pilot=False):
    # The default tokenizer is this user's local checkpoint copy; name it by
    # the model instead so every teammate gets the same case folder.
    tokenizer = config["client"]["tokenizer"]
    if tokenizer == config["server"]["model_path"]:
        tokenizer = config["model"]
    settings = {"schema_version": 1, "workload": workload, "request_rate": float(rate),
            "repeat": repeat, "num_requests": config["num_requests"],
            "warmup_requests": config["warmup_requests"], "seed": config["seed"],
            "tokenizer": tokenizer,
            "tokenizer_revision": config["client"]["tokenizer_revision"],
            "request_timeout_s": config["client"]["request_timeout_s"], "pilot": pilot}
    name = (f"{workload['name']}_in{workload['input_len']}_out{workload['output_len']}"
            f"_r{rate:g}_n{config['num_requests']}_repeat{repeat}")
    return name + "__" + fingerprint(settings)


def case_complete(run):
    """The directory name identifies the settings; the summary marks completion."""
    try:
        summary = json.loads((run / "summary.json").read_text())
        return isinstance(summary, dict) and summary.get("status") == "complete"
    except (OSError, ValueError, TypeError):
        return False


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def write_jsonl(path, values):
    with path.open("w") as handle:
        for value in values:
            handle.write(json.dumps(value, allow_nan=False) + "\n")


def capture(command):
    try:
        result = subprocess.run(command, cwd=ROOT, capture_output=True,
                                text=True, timeout=15, check=False)
        return {"returncode": result.returncode, "stdout": result.stdout.strip(),
                "stderr": result.stderr.strip()}
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"error": str(error)}


def stable_seed(seed, name):
    return int.from_bytes(hashlib.sha256(f"{seed}:{name}".encode()).digest()[:8], "big")


DATASETS = ("synthetic_random_token_ids", "sharegpt")
_TOKENIZER = None  # set by main_async; needed for text datasets
_PROMPT_CACHE = {}  # sharegpt prompts, built before any HTTP traffic (see main_async)


def dataset_of(workload):
    return workload.get("dataset", "synthetic_random_token_ids")


def sharegpt_prompts(config, workload, count, warmup):
    """Real first-turn ShareGPT prompts, tokenized and cut to exactly input_len
    tokens (shorter prompts are skipped), in a seeded order independent of
    system, rate and repeat. Speculative decoding needs real text: n-gram drafts
    on random token IDs measure nothing."""
    key = (workload["name"], workload["input_len"], count, warmup, config["seed"])
    if key in _PROMPT_CACHE:
        return _PROMPT_CACHE[key]
    path = os.environ.get("SHAREGPT_PATH")
    if not path:
        raise ValueError("dataset: sharegpt needs SHAREGPT_PATH (source env.sh serve)")
    convs = json.loads(Path(path).read_text())
    rng = random.Random(stable_seed(config["seed"], workload["name"] + ":sharegpt" + str(warmup)))
    rng.shuffle(convs)
    n, out = workload["input_len"], []
    for conv in convs:
        turns = conv.get("conversations") or []
        if not turns or turns[0].get("from") != "human":
            continue
        ids = _TOKENIZER(turns[0]["value"], add_special_tokens=False)["input_ids"]
        if len(ids) >= n:
            out.append(ids[:n])
            if len(out) == count:
                _PROMPT_CACHE[key] = out
                return out
    raise ValueError(f"ShareGPT has only {len(out)} prompts with >= {n} tokens; need {count}")


def make_requests(config, workload, count, token_ids, served_model, warmup=False):
    if count == 0:
        return []
    # Independent of system, rate and repeat so comparisons reuse exact inputs.
    rng = random.Random(stable_seed(config["seed"], workload["name"] + str(warmup)))
    if dataset_of(workload) == "sharegpt":
        prompts = sharegpt_prompts(config, workload, count, warmup)
    else:
        prompts = [rng.choices(token_ids, k=workload["input_len"]) for _ in range(count)]
    return [{"request_id": f"{'warmup' if warmup else 'request'}-{index:06d}",
             "payload": {"model": served_model,
                         "prompt": prompts[index],
                         "max_tokens": workload["output_len"], "temperature": 0,
                         "top_p": 1, "n": 1, "seed": config["seed"],
                         "ignore_eos": True, "stream": True,
                         "stream_options": {"include_usage": True}}}
            for index in range(count)]


async def sse_events(content):
    """Parse SSE even when network chunks split lines or UTF-8 characters."""
    data = []
    async for raw_line in content:
        line = raw_line.decode("utf-8").rstrip("\r\n")
        if not line:
            if data:
                yield "\n".join(data)
                data = []
        elif line.startswith("data:"):
            data.append(line[5:].lstrip(" "))
    if data:
        yield "\n".join(data)


async def request_one(session, endpoint, request, origin, scheduled_s, timeout):
    await asyncio.sleep(max(0, origin + scheduled_s - time.perf_counter()))
    sent = time.perf_counter()
    row = {"request_id": request["request_id"], "scheduled_offset_s": scheduled_s,
           "sent_offset_s": sent - origin, "client_dispatch_lag_ms":
           max(0, sent - origin - scheduled_s) * 1000,
           "success": False, "error": None, "chunk_arrival_offsets_s": [],
           "output_text": "", "usage": None, "finish_reason": None,
           "ttft_ms": None, "tpot_ms": None, "inter_chunk_latency_ms": []}
    try:
        async with session.post(endpoint, json=request["payload"],
                                timeout=aiohttp.ClientTimeout(total=timeout)) as response:
            row["http_status"] = response.status
            if response.status != 200:
                raise RuntimeError(f"HTTP {response.status}: {(await response.text())[:2000]}")
            done = False
            async for event in sse_events(response.content):
                if event == "[DONE]":
                    done = True
                    break
                chunk = json.loads(event)
                if chunk.get("error"):
                    raise RuntimeError(str(chunk["error"]))
                if chunk.get("usage"):
                    row["usage"] = chunk["usage"]
                for choice in chunk.get("choices", []):
                    if choice.get("finish_reason") is not None:
                        row["finish_reason"] = choice["finish_reason"]
                    text = choice.get("text", "")
                    if text:
                        row["chunk_arrival_offsets_s"].append(time.perf_counter() - sent)
                        row["output_text"] += text
            if not done or row["finish_reason"] is None:
                raise RuntimeError("Incomplete completion stream")
            usage = row["usage"] or {}
            if type(usage.get("completion_tokens")) is not int or usage["completion_tokens"] < 1:
                raise RuntimeError("Missing/invalid server completion token usage")
            if usage.get("prompt_tokens") != len(request["payload"]["prompt"]):
                raise RuntimeError("Server prompt token count differs from requested length")
            if usage["completion_tokens"] != request["payload"]["max_tokens"]:
                raise RuntimeError("Server output token count differs from requested length")
            row["success"] = True
    except (aiohttp.ClientError, asyncio.TimeoutError, ValueError, RuntimeError, KeyError, TypeError) as error:
        row["error"] = f"{type(error).__name__}: {error}"
    row["completed_offset_s"] = time.perf_counter() - origin
    row["e2e_latency_ms"] = (row["completed_offset_s"] - row["sent_offset_s"]) * 1000
    arrivals = row["chunk_arrival_offsets_s"]
    if arrivals:
        row["ttft_ms"] = arrivals[0] * 1000
        row["inter_chunk_latency_ms"] = [(b - a) * 1000 for a, b in zip(arrivals, arrivals[1:])]
        tokens = (row["usage"] or {}).get("completion_tokens", 0)
        if tokens > 1:
            row["tpot_ms"] = (arrivals[-1] - arrivals[0]) * 1000 / (tokens - 1)
    return row


def distribution(values):
    values = sorted(value for value in values if value is not None)
    if not values:
        return {"count": 0, "mean": None, "p50": None, "p95": None, "p99": None}
    def percentile(q):
        position = (len(values) - 1) * q
        low, high = math.floor(position), math.ceil(position)
        return values[low] + (values[high] - values[low]) * (position - low)
    return {"count": len(values), "mean": sum(values) / len(values),
            **{f"p{int(q * 100)}": percentile(q) for q in (.5, .95, .99)}}


def summarize(rows, elapsed):
    successful = [row for row in rows if row["success"]]
    tokens = sum(row["usage"]["completion_tokens"] for row in successful)
    return {"schema_version": 1, "measurement_duration_s": elapsed,
            "measurement_window": "first scheduled arrival through last completion/failure",
            "num_requests": len(rows), "completed_requests": len(successful),
            "failed_requests": len(rows) - len(successful), "output_tokens": tokens,
            "completed_requests_per_s": len(successful) / elapsed if elapsed else 0,
            "output_tokens_per_s": tokens / elapsed if elapsed else 0,
            "ttft_ms": distribution([row["ttft_ms"] for row in successful]),
            "tpot_ms": distribution([row["tpot_ms"] for row in successful]),
            "e2e_latency_ms": distribution([row["e2e_latency_ms"] for row in successful]),
            "client_dispatch_lag_ms": distribution([row["client_dispatch_lag_ms"] for row in rows]),
            "inter_chunk_latency_ms": distribution([gap for row in successful
                                                    for gap in row["inter_chunk_latency_ms"]]),
            "itl_ms": None,
            "itl_note": "SSE chunks can contain multiple tokens; chunk gaps are not token ITL",
            "status": "complete" if len(successful) == len(rows) else "failed"}


async def wait_server_state(config, server_pid, timeout):
    """Wait for the server launched by this batch run to publish its manifest."""
    if server_pid <= 0:
        raise ValueError("Server PID must be positive")
    deadline = time.monotonic() + timeout
    last_error = "manifest not ready"
    while True:
        try:
            os.kill(server_pid, 0)
        except ProcessLookupError as error:
            raise RuntimeError(f"Server PID {server_pid} exited before publishing its manifest") from error
        try:
            state = read_server_state(config)
            if state and state["pid"] == server_pid:
                return state
            last_error = f"Manifest does not belong to server PID {server_pid}"
        except (ValueError, FileNotFoundError) as error:
            last_error = str(error)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError(f"Server manifest timeout: {last_error}")
        await asyncio.sleep(min(.5, remaining))


async def wait_ready(session, base_url, model, timeout):
    deadline = time.monotonic() + timeout
    last_error = "not ready"
    while time.monotonic() < deadline:
        try:
            async with session.get(base_url + "/models", timeout=aiohttp.ClientTimeout(total=5)) as response:
                body = await response.json()
                if response.status == 200 and model in [item["id"] for item in body.get("data", [])]:
                    return
                last_error = f"Model {model!r} not in /models response (HTTP {response.status})"
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError, KeyError, TypeError) as error:
            last_error = str(error)
        await asyncio.sleep(1)
    raise RuntimeError(f"Readiness timeout: {last_error}")


async def run_case(session, args, config, workload, rate, repeat, token_ids, suite, metadata):
    run = suite / case_name(config, workload, rate, repeat, args.pilot)
    run.mkdir(exist_ok=True)
    (run / "request_results.jsonl").write_text("")
    resolved = dict(config, selected_workload=workload, selected_request_rate=rate,
                    selected_repeat=repeat, base_url=args.base_url,
                    served_model=args.served_model, arrival_distribution="poisson",
                    request_timeout_s=args.request_timeout,
                    tokenizer=args.tokenizer or config["model"],
                    tokenizer_revision=args.tokenizer_revision,
                    sampling={"temperature": 0, "top_p": 1, "ignore_eos": True},
                    dataset=dataset_of(workload))
    (run / "config.yaml").write_text(yaml.safe_dump(resolved, sort_keys=False))
    write_json(run / "metadata.json", dict(metadata, run_id=run.name, status="running"))
    card = {"version": 1, "description": f"Serving benchmark; {dataset_of(workload)} prompts",
            "hf_url": f"https://huggingface.co/{config['model']}", "trace_url": None,
            "workload": {"model": {"phase": "serving", "precision": config["precision"]},
                         "data": {"input_len": workload["input_len"],
                                  "output_len": workload["output_len"],
                                  "dataset": dataset_of(workload)}},
            "hardware": {"xpu_spec": {"type": "GPU", "total_count": config["total_gpus"]}},
            "Model-executor": {"framework": {"name": "vllm"}},
            "benchmark": {"system": config["system"], "request_rate": rate,
                          "num_requests": config["num_requests"], "repeat": repeat},
            "metric_source": {"traces": [], "metrics_specific_trace": ["summary.json", "request_results.jsonl"]}}
    (run / "workload_card.yaml").write_text(yaml.safe_dump(card, sort_keys=False))
    requests = make_requests(config, workload, config["num_requests"], token_ids, args.served_model)
    rng = random.Random(stable_seed(config["seed"], workload["name"] + ":arrivals"))
    offset = 0.0
    for index, request in enumerate(requests):
        if index:
            offset += rng.expovariate(rate)
        request["scheduled_offset_s"] = offset
    write_jsonl(run / "requests.jsonl", requests)
    warmup = make_requests(config, workload, config["warmup_requests"], token_ids,
                           args.served_model, warmup=True)
    rows = []
    started = None
    error = None
    try:
        for request in warmup:
            result = await request_one(session, args.base_url + "/completions", request,
                                       time.perf_counter(), 0, args.request_timeout)
            if not result["success"]:
                raise RuntimeError(f"Warm-up failed: {result['error']}")
        started = time.perf_counter()
        async def measure(request, handle):
            row = await request_one(session, args.base_url + "/completions", request,
                                    started, request["scheduled_offset_s"], args.request_timeout)
            rows.append(row)
            handle.write(json.dumps(row, allow_nan=False) + "\n")
            handle.flush()
        with (run / "request_results.jsonl").open("w") as handle:
            async with asyncio.TaskGroup() as tasks:
                for request in requests:
                    tasks.create_task(measure(request, handle))
    except BaseException as exc:
        error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        elapsed = time.perf_counter() - started if started is not None else 0
        summary = summarize(rows, elapsed)
        summary["expected_requests"] = config["num_requests"]
        if error:
            summary.update(status="aborted", error=error)
        write_json(run / "summary.json", summary)
        write_json(run / "metadata.json", dict(metadata, run_id=run.name,
                   status=summary["status"], completed_utc=datetime.now(timezone.utc).isoformat()))
    print(f"{run}: {summary['completed_requests']}/{len(requests)} completed, "
          f"{summary['output_tokens_per_s']:.2f} output tokens/s", flush=True)
    return summary["failed_requests"] == 0


async def main_async(args):
    config = load_config(args.config, args.system)
    args.base_url = ("<attention-host-from-manifest>/v1" if "placement" in config["system"]
                     else base_url(config))
    args.served_model = config["model"]
    args.output_dir = Path(config["client"]["output_dir"])
    args.tokenizer = config["client"]["tokenizer"]
    args.tokenizer_revision = config["client"]["tokenizer_revision"]
    args.request_timeout = config["client"]["request_timeout_s"]
    args.ready_timeout = config["client"]["ready_timeout_s"]
    if args.workload:
        config["workloads"] = [w for w in config["workloads"] if w["name"] in args.workload]
        if {w["name"] for w in config["workloads"]} != set(args.workload):
            raise ValueError("Unknown --workload")
    if args.request_rate:
        selected_rates = set(args.request_rate)
        config["request_rates"] = [rate for rate in config["request_rates"]
                                   if float(rate) in selected_rates]
        if {float(rate) for rate in config["request_rates"]} != selected_rates:
            raise ValueError("Unknown --request-rate")
    if args.repeats is not None:
        if args.repeats < 1:
            raise ValueError("--repeats must be >= 1")
        config["repeats"] = args.repeats  # case folders are per repeat; the experiment is unchanged
    if args.pilot:
        config.update(num_requests=min(5, config["num_requests"]),
                      warmup_requests=min(2, config["warmup_requests"]), repeats=1,
                      request_rates=[config["request_rates"][0]])
        config["workloads"] = config["workloads"][:1]
    if args.dry_run:
        print(yaml.safe_dump(config, sort_keys=False))
        print("Target:", args.base_url + "/completions")
        print("Cases:", len(config["workloads"]) * len(config["request_rates"]) * config["repeats"])
        print("Experiment:", args.output_dir / experiment_name(config))
        return 0
    suite = args.output_dir.resolve() / experiment_name(config)
    suite.mkdir(parents=True, exist_ok=True)
    pending = []
    for workload in config["workloads"]:
        for rate in config["request_rates"]:
            for repeat in range(1, config["repeats"] + 1):
                run = suite / case_name(config, workload, rate, repeat, args.pilot)
                if case_complete(run):
                    print(f"Skipping completed case: {run}", flush=True)
                else:
                    pending.append((workload, rate, repeat))
    if not pending:
        print(f"All selected cases are complete: {suite}", flush=True)
        return 0
    if args.server_pid is not None:
        print(f"Waiting for server PID {args.server_pid} to publish its manifest", flush=True)
        server_state = await wait_server_state(config, args.server_pid, args.ready_timeout)
    else:
        server_state = read_server_state(config)
    args.base_url = base_url(config, server_state)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer or config["model"],
                                              revision=args.tokenizer_revision,
                                              trust_remote_code=False)
    global _TOKENIZER
    _TOKENIZER = tokenizer
    token_ids = sorted(set(tokenizer.get_vocab().values()) - set(tokenizer.all_special_ids))
    if not token_ids:
        raise ValueError("Tokenizer has no non-special tokens")
    # Tokenizing ShareGPT takes ~20 s. Do it now: a gap that long between the
    # readiness check and the first request lets the server's keep-alive close
    # the pooled connection (job 62074502: ServerDisconnectedError at warmup).
    for workload in {w["name"]: w for w, _, _ in pending}.values():
        if dataset_of(workload) != "synthetic_random_token_ids":
            make_requests(config, workload, config["num_requests"], token_ids, args.served_model)
            make_requests(config, workload, config["warmup_requests"], token_ids, args.served_model,
                          warmup=True)
    packages = {}
    for name in ("aiohttp", "PyYAML", "transformers", "vllm", "torch"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    metadata = {"schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
                "hostname": platform.node(), "python": sys.version, "packages": packages,
                "git_commit": capture(["git", "rev-parse", "HEAD"]),
                "git_status": capture(["git", "status", "--porcelain"]),
                "hardware": capture(["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version",
                                      "--format=csv"]),
                "server_management": "scripts/server.sh" if server_state else "external",
                "server_fingerprint": server_fingerprint(config), "server": server_state,
                "tokenizer_commit": tokenizer.init_kwargs.get("_commit_hash"),
                "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
                "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "argv": sys.argv, "pilot": args.pilot,
                "server_artifacts": str(suite / "server") if server_state else None}
    write_json(suite / "metadata.json", metadata)
    all_ok = True
    # No connector limit: requests arrive independently of server completion.
    for workload, rate, repeat in pending:
        current_server = read_server_state(config)
        if server_state and ((current_server.get("hostname"), current_server["pid"])
                             != (server_state.get("hostname"), server_state["pid"])):
            raise RuntimeError("Server restarted during the benchmark; start a fresh client run")
        # Close the connection pool before preparing the next case. Drop idle
        # connections before the server does: vLLM closes them after
        # VLLM_HTTP_TIMEOUT_KEEP_ALIVE (5 s), and aiohttp's default 15 s lets a
        # request go out on a connection the server is closing, which fails with
        # ServerDisconnectedError <1 ms after send (mostly at low request rates).
        connector = aiohttp.TCPConnector(limit=0, keepalive_timeout=2.0)
        async with aiohttp.ClientSession(connector=connector) as session:
            await wait_ready(session, args.base_url, args.served_model, args.ready_timeout)
            ok = await run_case(session, args, config, workload, rate, repeat,
                                token_ids, suite, metadata)
        all_ok = all_ok and ok
    return 0 if all_ok else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--system", help="Entry of the config's systems: section to benchmark")
    parser.add_argument("--server-pid", type=int,
                        help="Wait for this local server's manifest before benchmarking")
    parser.add_argument("--workload", action="append", help="Select workload; may be repeated")
    parser.add_argument("--request-rate", action="append", type=float,
                        help="Select offered request rate; may be repeated")
    parser.add_argument("--repeats", type=int,
                        help="Override the config's repeats (runs repeat1..N; done ones are skipped)")
    parser.add_argument("--pilot", action="store_true", help="First selected workload/rate, 5 requests, 1 repeat")
    parser.add_argument("--dry-run", action="store_true", help="Validate config and print case count; no network/model load")
    args = parser.parse_args()
    try:
        return asyncio.run(main_async(args))
    except KeyboardInterrupt:
        return 130
    except Exception as error:
        print(f"Benchmark failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
