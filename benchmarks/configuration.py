"""One configuration loader shared by the server and benchmark client."""
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import socket
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DEFAULT_CONFIG = ROOT / "benchmarks/configs/baseline.yaml"


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()[:16]


def experiment_name(config):
    """Shared output group for server artifacts and client measurements."""
    system = {key: value for key, value in config["system"].items()
              if key not in ("connector_host", "connector_port", "plugin_source")}
    # model_path is where this user's checkpoint copy lives (their $PSCRATCH),
    # not a benchmark setting; leaving it out gives every teammate the same
    # folder name for the same system, so shared results line up.
    server = {key: value for key, value in config["server"].items()
              if key not in ("host", "port", "ffn_port", "model_path")}
    settings = {"schema_version": 1, "model": config["model"], "precision": config["precision"],
                "seed": config["seed"], "total_gpus": config["total_gpus"],
                "system": system, "server": server}
    afd = system["type"] == "afd"
    if afd:
        name = f"afd_a{system['attention_gpus']}_f{system['ffn_gpus']}"
        dp = system.get("role_data_parallel_size", 1)
        if any(f"{role}_data_parallel_size" in system for role in ("attention", "ffn")):
            name += f"_adp{system.get('attention_data_parallel_size', dp)}_fdp{system.get('ffn_data_parallel_size', dp)}"
        elif dp > 1:
            name += f"_dp{dp}"
    else:
        # Name by full layout so DP4/TP1 and DP1/TP4 runs never share a folder.
        name = f"colocated_dp{system.get('data_parallel_size', 1)}_tp{system['tensor_parallel_size']}"
    options = dict(config["server"]["options"], **(config["server"]["attention_options"] if afd else {}))
    for key, label in (("enable_dbo", "dbo"), ("enable_prefix_caching", "prefix"),
                       ("max_num_seqs", "seqs"), ("max_num_batched_tokens", "batch")):
        if key in options:
            value = options[key]
            value = ("on" if value else "off") if isinstance(value, bool) else str(value)
            name += "_" + label + "-" + re.sub(r"[^A-Za-z0-9.-]", "-", value)[:20]
    return name + "__" + fingerprint(settings)


def local_path(value):
    value = os.path.expandvars(os.path.expanduser(str(value)))
    if "$" in value:
        raise ValueError(f"Unresolved environment variable in {value!r}; source env.sh serve first")
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def validate_placement(config):
    """Validate logical placement, independently of a live Slurm allocation."""
    system = config["system"]
    placement = system.get("placement")
    if "placement" not in system:
        return
    if system["type"] != "afd":
        raise ValueError("system.placement currently supports AFD only")
    if not isinstance(placement, list) or not placement:
        raise ValueError("system.placement must be a nonempty list")
    nodes = set()
    keys = {"node", "allocated_gpus", "attention_gpus", "ffn_gpus"}
    for entry in placement:
        if not isinstance(entry, dict) or set(entry) != keys:
            raise ValueError(f"Each placement entry requires exactly {sorted(keys)}")
        if any(type(entry[key]) is not int or entry[key] < 0 for key in keys):
            raise ValueError("Placement node indices and GPU counts must be nonnegative integers")
        if entry["node"] in nodes:
            raise ValueError("Placement node indices must be unique")
        nodes.add(entry["node"])
        used = entry["attention_gpus"] + entry["ffn_gpus"]
        if not 0 < used <= entry["allocated_gpus"]:
            raise ValueError("Each placement must use at least one GPU and fit allocated_gpus")
    for role in ("attention", "ffn"):
        counts = [entry[f"{role}_gpus"] for entry in placement]
        if sum(counts) != system[f"{role}_gpus"]:
            raise ValueError(f"Placement {role}_gpus sum must match system.{role}_gpus")
        if sum(count > 0 for count in counts) != 1:
            raise ValueError(f"The {role} role must fit on one node; distributed role workers are not supported")
    if system["connector"] != "P2pNcclAFDConnector":
        raise ValueError("Explicit placement currently supports P2pNcclAFDConnector only")
    if system["attention_gpus"] < system["ffn_gpus"]:
        raise ValueError("P2pNcclAFDConnector requires attention_gpus >= ffn_gpus")
    if system["connector_host"] != "auto":
        raise ValueError("Explicit placement requires connector_host: auto (FFN rank 0 owns rendezvous)")


def select_system(config, name):
    """Resolve one entry of a top-level `systems:` mapping into a flat config.

    Each entry holds a `system` section and optional `server` overrides; mapping
    values (options, attention_options, ffn_options, env) merge into the shared
    server section, other values replace it.
    """
    systems = config.pop("systems", None)
    if systems is None:
        if name is not None:
            raise ValueError("--system given but the config has no systems: section")
        return config
    if not isinstance(systems, dict) or not systems:
        raise ValueError("systems must be a nonempty mapping")
    if name is None:
        raise ValueError(f"Choose a system with --system: {', '.join(systems)}")
    if name not in systems:
        raise ValueError(f"Unknown system {name!r}; choose from {', '.join(systems)}")
    if "system" in config:
        raise ValueError("Put system settings under systems.<name>.system, not at the top level")
    choice = copy.deepcopy(systems[name])
    if not isinstance(choice, dict) or set(choice) - {"system", "server"} or "system" not in choice:
        raise ValueError(f"systems.{name} must contain system and optional server")
    config["system"] = choice["system"]
    server = config.setdefault("server", {})
    for key, value in (choice.get("server") or {}).items():
        if isinstance(value, dict) and isinstance(server.get(key), dict):
            server[key] = dict(server[key], **value)
        else:
            server[key] = value
    config["system_name"] = name
    return config


def load_config(path, system=None):
    config = yaml.safe_load(Path(path).read_text())
    if not isinstance(config, dict):
        raise ValueError("Config must be a YAML mapping")
    config = select_system(copy.deepcopy(config), system)
    for field in ("model", "precision", "system", "workloads", "request_rates", "seed"):
        if field not in config:
            raise ValueError(f"Missing config field: {field}")
    for field in ("num_requests", "repeats", "total_gpus"):
        if type(config.get(field)) is not int or config[field] < 1:
            raise ValueError(f"{field} must be a positive integer")
    if type(config.get("warmup_requests")) is not int or config["warmup_requests"] < 0:
        raise ValueError("warmup_requests must be a nonnegative integer")
    if type(config["seed"]) is not int or not 0 <= config["seed"] < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    if config.get("streaming") is not True:
        raise ValueError("streaming must be true")
    if not isinstance(config["model"], str) or not config["model"]:
        raise ValueError("model must be a nonempty string")
    if config["precision"] not in ("bf16", "fp16", "fp32"):
        raise ValueError("precision must be bf16, fp16 or fp32")
    system = config["system"]
    if not isinstance(system, dict) or system.get("type") not in ("afd", "colocated"):
        raise ValueError("system.type must be afd or colocated")
    if "launch_script" in system:
        raise ValueError("Remove legacy system.launch_script; scripts/server.sh now reads this YAML")
    from optimizations.registry import configure
    configure(config)
    if system["type"] == "afd":
        counts = [system.get("attention_gpus"), system.get("ffn_gpus")]
        if any(type(count) is not int or count < 1 for count in counts) or sum(counts) != config["total_gpus"]:
            raise ValueError("Positive attention_gpus + ffn_gpus must equal total_gpus")
        system.setdefault("connector", "P2pNcclAFDConnector")
        system.setdefault("connector_host", "auto" if "placement" in system else "127.0.0.1")
        system.setdefault("connector_port", 6269)
        system.setdefault("connector_options", {})
        reserved = {"role", "connector", "host", "port", "num_attention_ranks", "num_ffn_ranks"}
        if not isinstance(system["connector_options"], dict) or reserved.intersection(system["connector_options"]):
            raise ValueError("connector_options must be a mapping and cannot override generated AFD fields")
        for role in ("attention", "ffn"):
            role_dp = system.get(f"{role}_data_parallel_size", system.get("role_data_parallel_size", 1))
            if type(role_dp) is not int or role_dp < 1 or system[f"{role}_gpus"] % role_dp:
                raise ValueError(f"{role} data_parallel_size must evenly divide {role}_gpus")
    else:
        dp = system.get("data_parallel_size", 1)
        if type(dp) is not int or dp < 1 or config["total_gpus"] % dp:
            raise ValueError("data_parallel_size must evenly divide total_gpus")
        system.setdefault("tensor_parallel_size", config["total_gpus"] // dp)
        if system["tensor_parallel_size"] * dp != config["total_gpus"]:
            raise ValueError("Colocated tensor_parallel_size * data_parallel_size must equal total_gpus")
    validate_placement(config)
    if "placement" not in system and system.get("connector_host") == "auto":
        raise ValueError("connector_host: auto requires system.placement")
    if not isinstance(config["request_rates"], list) or not config["request_rates"] or any(
        type(rate) not in (int, float) or not math.isfinite(rate) or rate <= 0
        for rate in config["request_rates"]
    ) or len(set(config["request_rates"])) != len(config["request_rates"]):
        raise ValueError("request_rates must be unique positive finite numbers")
    if not isinstance(config["workloads"], list) or not config["workloads"]:
        raise ValueError("At least one workload is required")
    names = set()
    for workload in config["workloads"]:
        name = workload.get("name", "")
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", name) or name in names:
            raise ValueError("Workload names must be unique filesystem-safe identifiers")
        names.add(name)
        for field in ("input_len", "output_len"):
            if type(workload.get(field)) is not int or workload[field] <= 0:
                raise ValueError(f"{name}.{field} must be a positive integer")
        if workload.get("dataset", "synthetic_random_token_ids") not in ("synthetic_random_token_ids", "sharegpt"):
            raise ValueError(f"{name}.dataset must be synthetic_random_token_ids or sharegpt")
    server = config.setdefault("server", {})
    client = config.setdefault("client", {})
    if not isinstance(server, dict) or not isinstance(client, dict):
        raise ValueError("server and client must be mappings")
    server_keys = {"model_path", "host", "port", "ffn_port", "env", "options", "attention_options", "ffn_options"}
    client_keys = {"output_dir", "tokenizer", "tokenizer_revision", "require_server_manifest", "ready_timeout_s", "request_timeout_s"}
    for name, section, keys in (("server", server, server_keys), ("client", client, client_keys)):
        if set(section) - keys:
            raise ValueError(f"Unknown {name} fields: {sorted(set(section) - keys)}")
    server.setdefault("model_path", config["model"])
    model_path = os.path.expandvars(os.path.expanduser(server["model_path"]))
    if "$" in model_path:
        raise ValueError("Unresolved server.model_path; source env.sh serve first")
    if model_path.startswith(("/", ".")):
        model_path = str(local_path(model_path).resolve())
    server["model_path"] = model_path
    server.setdefault("host", "0.0.0.0" if "placement" in system else "127.0.0.1")
    if "placement" in system and server["host"] != "0.0.0.0":
        raise ValueError("Explicit placement requires server.host: 0.0.0.0")
    server.setdefault("port", 8000)
    server.setdefault("ffn_port", 8001)
    server.setdefault("env", {})
    if not isinstance(server["env"], dict) or any(not isinstance(k, str) or not isinstance(v, (str, int, float, bool)) for k, v in server["env"].items()):
        raise ValueError("server.env must map names to scalar values")
    reserved_options = {"model", "host", "port", "dtype", "seed", "served_model_name",
                        "tensor_parallel_size", "data_parallel_size", "additional_config"}
    for key in ("options", "attention_options", "ffn_options"):
        options = server.setdefault(key, {})
        if not isinstance(options, dict) or any(not isinstance(k, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", k) for k in options):
            raise ValueError(f"server.{key} must map underscore-separated option names to values")
        if reserved_options.intersection(options):
            raise ValueError(f"server.{key} overrides a dedicated configuration field")
        if any(not isinstance(value, (str, int, float, bool, list, dict)) for value in options.values()):
            raise ValueError(f"Invalid value in server.{key}")
    ports = [server["port"]]
    if system["type"] == "afd":
        ports += [server["ffn_port"], system["connector_port"]]
    if any(type(port) is not int or not 1 <= port <= 65535 for port in ports) or len(set(ports)) != len(ports):
        raise ValueError("Server and connector ports must be distinct integers in [1, 65535]")
    for workload in config["workloads"]:
        roles = ("attention_options", "ffn_options") if system["type"] == "afd" else ("options",)
        for role in roles:
            options = dict(server["options"], **server[role])
            if "max_model_len" in options and workload["input_len"] + workload["output_len"] > options["max_model_len"]:
                raise ValueError(f"{workload['name']} exceeds server max_model_len")
    client.setdefault("output_dir", "results")
    client["output_dir"] = str(local_path(client["output_dir"]).resolve())
    client.setdefault("tokenizer", model_path)
    client["tokenizer"] = os.path.expandvars(os.path.expanduser(client["tokenizer"]))
    if "$" in client["tokenizer"]:
        raise ValueError("Unresolved client.tokenizer")
    client.setdefault("tokenizer_revision", None)
    client.setdefault("require_server_manifest", True)
    if type(client["require_server_manifest"]) is not bool:
        raise ValueError("client.require_server_manifest must be boolean")
    if "placement" in system and not client["require_server_manifest"]:
        raise ValueError("Explicit placement requires client.require_server_manifest for endpoint discovery")
    for key, default in (("ready_timeout_s", 600), ("request_timeout_s", 300)):
        client.setdefault(key, default)
        if type(client[key]) not in (int, float) or not math.isfinite(client[key]) or client[key] <= 0:
            raise ValueError(f"client.{key} must be positive and finite")
    from optimizations.prepare import describe
    optimization = describe(config)
    if optimization is not None:
        system["optimization_digest"] = optimization["digest"]
    return config


def base_url(config, state=None):
    if "placement" in config["system"]:
        if state is None:
            raise ValueError("Placed server endpoint requires the runtime manifest")
        return state["base_url"]
    host = config["server"]["host"]
    if host == "0.0.0.0":
        host = "127.0.0.1"
    return f"http://{host}:{config['server']['port']}/v1"


def server_fingerprint(config):
    fields = {key: config[key] for key in ("model", "precision", "seed", "total_gpus", "system", "server")}
    fields["system"] = {k: v for k, v in fields["system"].items() if k != "plugin_source"}
    return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()


def server_state_path(config):
    return Path(config["client"]["output_dir"]) / experiment_name(config) / "server" / "manifest.json"


def read_server_state(config):
    path = server_state_path(config)
    if not path.exists():
        if config["client"]["require_server_manifest"]:
            raise ValueError("No server manifest; start scripts/server.sh with the same YAML first")
        return None
    state = json.loads(path.read_text())
    if state["fingerprint"] != server_fingerprint(config):
        raise ValueError("Server settings differ from YAML; restart server.sh with this configuration")
    allowed = ("starting", "running") if "placement" in config["system"] else ("running",)
    if state["status"] not in allowed:
        raise ValueError("Server manifest is stopped; restart server.sh")
    if state.get("hostname", socket.gethostname()) == socket.gethostname():
        try:
            os.kill(state["pid"], 0)
        except ProcessLookupError as error:
            raise ValueError("Stale server manifest; restart server.sh") from error
    return state
