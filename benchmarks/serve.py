#!/usr/bin/env python3
"""Start configured vLLM roles in an existing Slurm GPU allocation."""
import argparse
from contextlib import ExitStack, contextmanager
import copy
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time

import yaml

from configuration import DEFAULT_CONFIG, ROOT, load_config, server_fingerprint, server_state_path
from optimizations.prepare import prepare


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


def build_commands(config, devices, placement=None):
    system, server = config["system"], config["server"]
    required = config["total_gpus"] if placement is None else placement["allocated_gpus"]
    if len(devices) < required or len(set(devices)) != len(devices):
        raise ValueError(f"Not enough distinct visible GPUs: need {required}, found {len(devices)}")
    common = ["vllm", "serve", server["model_path"], "--served-model-name", config["model"],
              "--dtype", {"bf16": "bfloat16", "fp16": "float16", "fp32": "float32"}[config["precision"]],
              "--seed", str(config["seed"]), "--host", server["host"]]
    dp = system.get("data_parallel_size", 1)
    roles = [("colocated", devices[:config["total_gpus"]], server["port"])]
    if system["type"] == "afd":
        counts = system if placement is None else placement
        split = counts["attention_gpus"]
        dp = system.get("role_data_parallel_size", 1)
        roles = [("attention", devices[:split], server["port"]),
                 ("ffn", devices[split:split + counts["ffn_gpus"]], server["ffn_port"])]
        roles = [entry for entry in roles if entry[1]]
    commands = []
    for role, role_devices, port in roles:
        if role != "colocated":
            dp = system.get(f"{role}_data_parallel_size", system.get("role_data_parallel_size", 1))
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


def stop_processes(processes, signum=signal.SIGTERM, timeout=15, leader_only=False):
    """Signal each process group, then SIGKILL groups still alive after `timeout`.

    leader_only signals just the group leader (vllm serve) so it can shut its
    children down in order; the SIGKILL fallback still covers the whole group.
    """
    for process in processes:
        try:
            if leader_only:
                process.send_signal(signum)
            else:
                os.killpg(process.pid, signum)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + timeout
    for process in processes:
        try:
            process.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()


def write_json(path, value):
    """Publish complete manifests, including across the shared filesystem."""
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def profile_command(command, log_dir, placement=None):
    """Wrap one role process with Nsight Systems and write trace metadata."""
    if os.environ.get("AFD_PROFILE", "0") != "1" or placement is None:
        return command
    if not shutil.which("nsys"):
        raise ValueError("AFD_PROFILE=1 requires nsys on every worker node")
    base = os.environ.get("AFD_PROFILE_REPORT_PREFIX")
    if not base:
        raise ValueError("AFD_PROFILE=1 requires AFD_PROFILE_REPORT_PREFIX")
    duration = int(os.environ.get("AFD_PROFILE_DURATION", "180"))
    if duration <= 0:
        raise ValueError("AFD_PROFILE_DURATION must be a positive number of seconds")
    suffix = f"node{placement['node']}-{command['role']}" if placement else command["role"]
    prefix = Path(f"{base}-{suffix}").resolve()
    prefix.parent.mkdir(parents=True, exist_ok=True)
    write_json(Path(str(prefix) + ".metadata.json"), {
        "benchmark_results_dir": str(log_dir.parent.resolve()),
        "capture_scope": f"first {duration} seconds of the role process",
        "duration_s": duration,
        "role": command["role"],
        "node": placement["node"] if placement else None,
        "hostname": socket.gethostname(),
    })
    profiled = dict(command)
    profiled["profile_report_prefix"] = str(prefix)
    profiled["argv"] = [
        "nsys", "profile", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none",
        "--trace-fork-before-exec=true", f"--duration={duration}", "--kill=2",
        f"--output={prefix}", *command["argv"],
    ]
    return profiled


@contextmanager
def handle_signals():
    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
    def interrupted(signum, frame):
        raise KeyboardInterrupt
    for sig in previous:
        signal.signal(sig, interrupted)
    try:
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


@contextmanager
def managed_processes(signum=signal.SIGTERM, timeout=15, leader_only=False):
    processes = []
    with handle_signals():
        try:
            yield processes
        finally:
            for sig in (signal.SIGTERM, signal.SIGINT):
                signal.signal(sig, signal.SIG_IGN)
            stop_processes(processes, signum, timeout, leader_only)


def monitor(processes, log_dir):
    while all(process.poll() is None for process in processes):
        time.sleep(.5)
    raise RuntimeError(f"A serving process exited; see {log_dir}")


def wait_for_profile_reports(processes, log_dir):
    """Wait for every fixed-duration profiler to finalize its report."""
    returncodes = [process.wait() for process in processes]
    if any(returncode != 0 for returncode in returncodes):
        raise RuntimeError(f"A profiling process failed with {returncodes}; see {log_dir}")


def visible_devices():
    value = os.environ.get("CUDA_VISIBLE_DEVICES")
    if value is not None:
        if not value or value == "NoDevFiles":
            raise ValueError("Slurm step has no visible GPUs; request GPUs for the step")
        return value.split(",")
    result = subprocess.run(["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"],
                            check=True, capture_output=True, text=True)
    return result.stdout.splitlines()


def resolve_placement(config, hosts):
    """Resolve allocation-relative nodes without changing experiment identity."""
    runtime = copy.deepcopy(config)
    placement = runtime["system"]["placement"]
    for entry in placement:
        if entry["node"] >= len(hosts):
            raise ValueError(f"Placement node {entry['node']} is outside the {len(hosts)}-node allocation")
        entry["hostname"] = hosts[entry["node"]]
    attention = next(entry for entry in placement if entry["attention_gpus"])
    ffn = next(entry for entry in placement if entry["ffn_gpus"])
    # P2pNcclAFDConnector orders its world [F0, F1, ..., A0, A1, ...].
    runtime["system"]["connector_host"] = ffn["hostname"]
    endpoint = f"http://{attention['hostname']}:{runtime['server']['port']}/v1"
    return runtime, endpoint


def srun_command(entry, config_path, connector_host, system_name=None):
    command = ["srun", "--nodes=1", "--ntasks=1", f"--nodelist={entry['hostname']}",
            f"--gpus-per-node={entry['allocated_gpus']}", "--gpu-bind=none", "--export=ALL",
            "--kill-on-bad-exit=1", "--quit-on-interrupt", sys.executable, str(Path(__file__).resolve()),
            "--config", str(config_path.resolve()), "--node-worker", str(entry["node"]),
            "--connector-host", connector_host]
    if system_name is not None:
        command += ["--system", system_name]
    return command


def worker_environment(config):
    env = dict(os.environ, **{key: os.path.expandvars(str(value))
                             for key, value in config["server"]["env"].items()})
    if config["system"]["type"] == "afd":
        env.setdefault("VLLM_USE_V2_MODEL_RUNNER", "1")
    env.setdefault("FLASHINFER_WORKSPACE_BASE",
                   f"/tmp/{os.environ.get('USER', 'afd')}-flashinfer-{os.environ['SLURM_JOB_ID']}")
    Path(env["FLASHINFER_WORKSPACE_BASE"]).mkdir(parents=True, exist_ok=True)
    return env


def run_roles(config, log_dir, on_start=None, placement=None, optimization=None):
    """Shared local/remote pipeline: map GPUs, probe, launch, monitor, clean up."""
    commands = build_commands(config, visible_devices(), placement)
    server, system = config["server"], config["system"]
    ports = [(server["host"], server["port"] if command["role"] != "ffn" else server["ffn_port"])
             for command in commands]
    if any(command["role"] == "ffn" for command in commands):
        ports.append((system["connector_host"], system["connector_port"]))
    for host, port in ports:
        wait_for_port(host, port)
    env = worker_environment(config)
    if optimization is not None:
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [optimization["runtime"], env.get("PYTHONPATH")]))
    profiling = os.environ.get("AFD_PROFILE", "0") == "1"
    worker_profile = profiling and placement is not None
    launcher_profile = profiling and placement is None  # one nsys around serve.py
    stop_signal = signal.SIGINT if worker_profile else signal.SIGTERM
    stop_timeout = 120 if profiling else 15
    if launcher_profile:
        # Under nsys, a worker that is killed loses the CUDA trace buffers that
        # are not full yet (FFN ranks lost tens of seconds). By default vLLM
        # force-kills its engine and worker processes at once on shutdown, and
        # SIGTERM to the whole group hits every worker directly. Give each level
        # a grace period and signal only vllm serve, so workers exit normally
        # and nsys collects their buffers.
        env["VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS"] = "30"
        for command in commands:
            command["argv"] = command["argv"] + ["--shutdown-timeout", "30"]
    with ExitStack() as stack, managed_processes(stop_signal, stop_timeout,
                                                 leader_only=launcher_profile) as processes:
        commands = [profile_command(command, log_dir, placement) for command in commands]
        for command in commands:
            if placement is not None:
                command.update(node=placement["node"], hostname=placement["hostname"])
            log = stack.enter_context((log_dir / f"{command['role']}.log").open("w"))
            role_env = dict(env, CUDA_VISIBLE_DEVICES=",".join(command["devices"]))
            process = subprocess.Popen(command["argv"], env=role_env, cwd=ROOT,
                                       stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            processes.append(process)
            print(f"{socket.gethostname()} {command['role']}: "
                  f"CUDA_VISIBLE_DEVICES={role_env['CUDA_VISIBLE_DEVICES']} "
                  f"{shlex.join(command['argv'])}", flush=True)
        if on_start is not None:
            on_start(commands, [{"role": command["role"], "pid": process.pid}
                                for command, process in zip(commands, processes)])
        if worker_profile:
            wait_for_profile_reports(processes, log_dir)
        else:
            monitor(processes, log_dir)


@contextmanager
def server_manifest(config, config_path, **metadata):
    """One manifest lifecycle for local roles and Slurm launchers."""
    state_path = server_state_path(config)
    log_dir = state_path.parent
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    profile_prefix = os.environ.get("AFD_PROFILE_REPORT_PREFIX")
    if os.environ.get("AFD_PROFILE") == "1" and profile_prefix:
        write_json(Path(profile_prefix + ".metadata.json"), {
            "benchmark_results_dir": str(log_dir.parent.resolve()),
            "config_path": str(config_path.resolve()),
            "capture_scope": "entire server session",
        })
    state = {"pid": os.getpid(), "hostname": socket.gethostname(), "status": "starting",
             "config_path": str(config_path.resolve()), "fingerprint": server_fingerprint(config),
             "log_dir": str(log_dir), "slurm_job_id": os.environ["SLURM_JOB_ID"], **metadata}
    def started(commands, processes):
        state.update(status="running", commands=commands, processes=processes)
        write_json(log_dir / "commands.json", commands)
        write_json(state_path, state)
        selector = f" --system {shlex.quote(config['system_name'])}" if config.get("system_name") else ""
        print(f"Server logs: {log_dir}\nClient: bash scripts/client.sh {shlex.quote(str(config_path))}{selector}", flush=True)
    try:
        write_json(state_path, state)
        yield log_dir, started
    except Exception as error:
        state["error"] = str(error)
        raise
    finally:
        state["status"] = "failed" if "error" in state else "stopped"
        write_json(state_path, state)


def node_worker(config, node, connector_host):
    entry = next(entry for entry in config["system"]["placement"] if entry["node"] == node)
    log_dir = server_state_path(config).parent
    config["system"]["connector_host"] = connector_host
    # Each worker materializes its own runtime copy (prepare() uses a fresh
    # directory per call, so concurrent workers do not collide). Without this,
    # placed launches silently ran without system.optimizations.
    optimization = prepare(config)
    if optimization is not None:
        if optimization["digest"] != config["system"]["optimization_digest"]:
            raise ValueError("Optimization changed after config resolution; retry launch")
        print(f"Prepared optimizations: {optimization['runtime']}", flush=True)
        write_json(log_dir / f"optimization-node{node}.json", optimization)
    run_roles(config, log_dir, placement=dict(entry, hostname=socket.gethostname()),
              optimization=optimization)


def serve_placed(config, config_path):
    result = subprocess.run(["scontrol", "show", "hostnames", os.environ["SLURM_JOB_NODELIST"]],
                            check=True, capture_output=True, text=True)
    runtime, endpoint = resolve_placement(config, result.stdout.splitlines())
    connector_host = runtime["system"]["connector_host"]
    launches = [{"node": entry["node"], "hostname": entry["hostname"],
                 "argv": srun_command(entry, config_path, connector_host, config.get("system_name"))}
                for entry in runtime["system"]["placement"]]
    with server_manifest(config, config_path, base_url=endpoint, connector_host=connector_host) as (log_dir, started):
        env = dict(os.environ)
        env.pop("CUDA_VISIBLE_DEVICES", None)
        stop_timeout = 120 if os.environ.get("AFD_PROFILE", "0") == "1" else 30
        with ExitStack() as stack, managed_processes(signal.SIGINT, timeout=stop_timeout) as processes:
            for launch in launches:
                log = stack.enter_context((log_dir / f"node-{launch['node']}.log").open("w"))
                processes.append(subprocess.Popen(launch["argv"], env=env, cwd=ROOT,
                                                  stdout=log, stderr=subprocess.STDOUT, start_new_session=True))
            started(launches, [{"node": launch["node"], "pid": process.pid}
                               for launch, process in zip(launches, processes)])
            print(f"Target: {endpoint}", flush=True)
            if os.environ.get("AFD_PROFILE", "0") == "1":
                wait_for_profile_reports(processes, log_dir)
            else:
                monitor(processes, log_dir)


def serve(config, config_path):
    if not os.environ.get("SLURM_JOB_ID"):
        raise ValueError("Allocate GPUs with salloc first; server.sh does not submit Slurm jobs")
    if "placement" in config["system"]:
        serve_placed(config, config_path)
    else:
        optimization = prepare(config)
        if optimization is not None:
            if optimization["digest"] != config["system"]["optimization_digest"]:
                raise ValueError("Optimization changed after config resolution; retry launch")
            print(f"Prepared optimizations: {optimization['runtime']}", flush=True)
        with server_manifest(config, config_path, optimization=optimization) as (log_dir, started):
            if optimization is not None:
                write_json(log_dir / "optimization.json", optimization)
            run_roles(config, log_dir, started, optimization=optimization)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--system", help="Entry of the config's systems: section to launch")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without allocating GPUs or starting servers")
    parser.add_argument("--profile-mode", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--node-worker", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--connector-host", help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        config = load_config(args.config, args.system)
        if args.profile_mode:
            print("workers" if "placement" in config["system"] else "launcher")
            return 0
        if args.dry_run:
            if config["system"].get("optimizations"):
                print(f"Optimizations: {config['system']['optimizations']} "
                      f"({config['system']['optimization_digest'][:16]}); runtime copy prepared at launch")
            placements = [None]
            if "placement" in config["system"]:
                nodes = max(entry["node"] for entry in config["system"]["placement"]) + 1
                config, endpoint = resolve_placement(config, [f"<node-{i}>" for i in range(nodes)])
                placements = config["system"]["placement"]
                print(f"Target: {endpoint}")
            for placement in placements:
                count = config["total_gpus"] if placement is None else placement["allocated_gpus"]
                prefix = "" if placement is None else f"node {placement['node']}: "
                for command in build_commands(config, [str(i) for i in range(count)], placement):
                    print(f"{prefix}{command['role']}: CUDA_VISIBLE_DEVICES={','.join(command['devices'])} {shlex.join(command['argv'])}")
            return 0
        if args.node_worker is not None:
            if args.connector_host is None or "placement" not in config["system"]:
                raise ValueError("--node-worker requires placement and --connector-host")
            node_worker(config, args.node_worker, args.connector_host)
        else:
            serve(config, args.config)
    except KeyboardInterrupt:
        return 130
    except Exception as error:
        print(f"Server failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
