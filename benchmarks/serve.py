#!/usr/bin/env python3
"""Start configured vLLM roles in an existing single-node GPU allocation."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import shlex
import signal
import socket
import subprocess
import sys
import time

import yaml

from configuration import DEFAULT_CONFIG, ROOT, load_config, server_fingerprint, server_state_path


def option_args(options):
    args = []
    for name, value in options.items():
        flag = "--" + name.replace("_", "-")
        if isinstance(value, bool):
            args.append(flag if value else "--no-" + name.replace("_", "-"))
        elif isinstance(value, list):
            args.extend([flag, *map(str, value)])
        else:
            args.extend([flag, json.dumps(value) if isinstance(value, dict) else str(value)])
    return args


def build_commands(config, devices):
    system, server = config["system"], config["server"]
    if len(devices) < config["total_gpus"] or len(set(devices)) != len(devices):
        raise ValueError("Not enough distinct visible GPUs for total_gpus")
    common = ["vllm", "serve", server["model_path"], "--served-model-name", config["model"],
              "--dtype", {"bf16": "bfloat16", "fp16": "float16", "fp32": "float32"}[config["precision"]],
              "--seed", str(config["seed"]), "--host", server["host"]]
    dp = system.get("data_parallel_size", 1)
    roles = [("colocated", devices[:config["total_gpus"]], server["port"])]
    if system["type"] == "afd":
        split = system["attention_gpus"]
        dp = system.get("role_data_parallel_size", 1)
        roles = [("attention", devices[:split], server["port"]),
                 ("ffn", devices[split:config["total_gpus"]], server["ffn_port"])]
    commands = []
    for role, role_devices, port in roles:
        args = common + ["--data-parallel-size", str(dp),
                         "--tensor-parallel-size", str(len(role_devices) // dp), "--port", str(port)]
        options = dict(server["options"])
        if role != "colocated":
            options.update(server[f"{role}_options"])
            options.setdefault("enable_expert_parallel", True)
            afd = dict(system["connector_options"], role=role, connector=system["connector"],
                       host=system["connector_host"], port=system["connector_port"],
                       num_attention_ranks=system["attention_gpus"], num_ffn_ranks=system["ffn_gpus"])
            args += ["--additional-config", json.dumps({"afd": afd})]
        args += option_args(options)
        commands.append({"role": role, "devices": role_devices, "argv": args})
    return commands


def wait_for_port(host, port, timeout=120):
    """Fail only if something is still listening on the port after `timeout` s.

    SO_REUSEADDR matches how vLLM binds, so sockets left in TIME_WAIT by a
    server that just stopped don't count as busy; a live listener still does.
    """
    deadline = time.monotonic() + timeout
    while True:
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                probe.bind((host, port))
                return
            except OSError as error:
                if time.monotonic() >= deadline:
                    raise RuntimeError(f"Port {host}:{port} is still in use after {timeout} s "
                                       "(another server running?)") from error
        time.sleep(2)


def stop_processes(processes):
    for process in processes:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + 15
    for process in processes:
        try:
            process.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()


def serve(config, config_path, system_name=None):
    if not os.environ.get("SLURM_JOB_ID"):
        raise ValueError("Allocate GPUs with salloc first; server.sh does not submit Slurm jobs")
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
        if devices == ["NoDevFiles"]:
            raise ValueError("Slurm step has no visible GPUs; request GPUs for the step")
    else:
        result = subprocess.run(["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"],
                                check=True, capture_output=True, text=True)
        devices = result.stdout.splitlines()
    commands = build_commands(config, devices)
    server, system = config["server"], config["system"]
    state_path = server_state_path(config)
    state_path.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        ports = [(server["host"], server["port"])]
        if system["type"] == "afd":
            ports += [(server["host"], server["ffn_port"]),
                      (system["connector_host"], system["connector_port"])]
        for host, port in ports:
            wait_for_port(host, port)
        log_dir = state_path.parent
        (log_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        (log_dir / "commands.json").write_text(json.dumps(commands, indent=2) + "\n")
        state = {"pid": os.getpid(), "status": "running", "config_path": str(config_path.resolve()),
                 "fingerprint": server_fingerprint(config), "log_dir": str(log_dir),
                 "slurm_job_id": os.environ["SLURM_JOB_ID"], "commands": commands}
        def save_state():
            temp = state_path.with_suffix(".tmp")
            temp.write_text(json.dumps(state, indent=2) + "\n")
            temp.replace(state_path)
        env = dict(os.environ, **{key: os.path.expandvars(str(value)) for key, value in server["env"].items()})
        if system["type"] == "afd":
            env.setdefault("VLLM_USE_V2_MODEL_RUNNER", "1")
        env.setdefault("FLASHINFER_WORKSPACE_BASE", f"/tmp/{os.environ.get('USER', 'afd')}-flashinfer-{os.environ['SLURM_JOB_ID']}")
        Path(env["FLASHINFER_WORKSPACE_BASE"]).mkdir(parents=True, exist_ok=True)
        processes = []
        # Terminating either shell or Slurm step must also stop both role groups.
        previous = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
        def interrupted(signum, frame):
            raise KeyboardInterrupt
        for sig in previous:
            signal.signal(sig, interrupted)
        try:
            for command in commands:
                log = stack.enter_context((log_dir / f"{command['role']}.log").open("w"))
                role_env = dict(env, CUDA_VISIBLE_DEVICES=",".join(command["devices"]))
                processes.append(subprocess.Popen(command["argv"], env=role_env, cwd=ROOT,
                                                  stdout=log, stderr=subprocess.STDOUT, start_new_session=True))
                print(f"{command['role']}: CUDA_VISIBLE_DEVICES={role_env['CUDA_VISIBLE_DEVICES']} "
                      f"{shlex.join(command['argv'])}", flush=True)
            state["processes"] = [{"role": command["role"], "pid": process.pid}
                                  for command, process in zip(commands, processes)]
            save_state()
            selector = f" --system {shlex.quote(system_name)}" if system_name else ""
            print(f"Server logs: {log_dir}\nClient: bash scripts/client.sh {shlex.quote(str(config_path))}{selector}", flush=True)
            while all(process.poll() is None for process in processes):
                time.sleep(.5)
            raise RuntimeError(f"A serving role exited; see {log_dir}")
        finally:
            for sig in previous:
                signal.signal(sig, signal.SIG_IGN)
            stop_processes(processes)
            state["status"] = "stopped"
            save_state()
            for sig, handler in previous.items():
                signal.signal(sig, handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--system", help="Entry of the config's systems: section to launch")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without allocating GPUs or starting servers")
    args = parser.parse_args()
    try:
        config = load_config(args.config, args.system)
        if args.dry_run:
            for command in build_commands(config, [str(i) for i in range(config["total_gpus"])]):
                print(f"{command['role']}: CUDA_VISIBLE_DEVICES={','.join(command['devices'])} {shlex.join(command['argv'])}")
            return 0
        serve(config, args.config, args.system)
    except KeyboardInterrupt:
        return 130
    except Exception as error:
        print(f"Server failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
