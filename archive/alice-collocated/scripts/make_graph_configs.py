#!/usr/bin/env python3
"""Write the CUDA-graph comparison configs from benchmarks/configs/baseline.yaml.

  python make_graph_configs.py <output_dir> <results_dir>

No config uses enforce_eager. FULL_DECODE_ONLY is the only graph mode the AFD plugin accepts on
GPU, so the matched pair uses it on both systems. Both also get 4 API servers and async scheduling:
one API server capped colocated chat at about 14k tok/s (19-21k without it) and hid the real gap,
while AFD did not change. Every (config, rate)
gets its own YAML because the request count scales with rate: the server fingerprint ignores
num_requests, so one server serves all of them.
"""
import copy, sys
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[2]
SECONDS = 60          # Offered arrivals per point, so top rates are not short bursts.
FLOOR = 500           # Minimum requests per point.
RATES = [128, 96, 64, 48, 32, 16, 8, 4, 2]   # Hardest first, so a bad config fails early.
REPEATED = {16: 3, 48: 3, 96: 3}
API_SERVERS = 4
GRAPHS = {"compilation_config": {"cudagraph_mode": "FULL_DECODE_ONLY"}}


def base(results):
    c = yaml.safe_load((ROOT / "benchmarks/configs/baseline.yaml").read_text())
    c["server"]["options"].pop("enforce_eager", None)
    c["server"]["options"].update(api_server_count=API_SERVERS, async_scheduling=True)
    c["client"].update(output_dir=str(results), request_timeout_s=600)
    return c


def afd(results, tokens=4096):
    c = base(results)
    c["server"]["options"].update(GRAPHS, max_cudagraph_capture_size=512)
    for role in ("attention_options", "ffn_options"):
        c["server"][role].update(max_num_seqs=512, max_num_batched_tokens=tokens)
    return c


def colocated_matched(results):
    # 4 engines x 256 seqs x 2048 tokens = AFD's 2 engines x 512 seqs x 4096 tokens.
    c = base(results)
    c["system"]["type"] = "colocated"
    c["server"]["options"].update(GRAPHS, max_cudagraph_capture_size=256, max_num_seqs=256,
                                  max_num_batched_tokens=2048)
    return c


def colocated_tuned(results, tokens=16384):
    # Colocated's own best settings: vLLM default graphs, API servers and async scheduling.
    c = base(results)
    c["system"]["type"] = "colocated"
    o = c["server"]["options"]
    o.update(max_num_seqs=512, max_num_batched_tokens=tokens)
    o.pop("api_server_count"); o.pop("async_scheduling")
    return c


def main():
    out, results = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    configs = {"afd": (afd(results), RATES), "colocated_matched": (colocated_matched(results), RATES),
               "colocated_tuned": (colocated_tuned(results), RATES),
               "afd_b8192": (afd(results, 8192), [64, 32]),
               "colocated_b4096": (colocated_tuned(results, 4096), [64, 32])}
    for name, (config, rates) in configs.items():
        for rate in rates:
            c = copy.deepcopy(config)
            c.update(num_requests=max(FLOOR, SECONDS * rate), request_rates=[rate],
                     repeats=REPEATED.get(rate, 1) if rates is RATES else 1)
            (out / f"{name}__r{rate:03d}.yaml").write_text(yaml.safe_dump(c, sort_keys=False))


if __name__ == "__main__":
    main()
