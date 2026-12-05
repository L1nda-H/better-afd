"""CPU-only selection of project-owned optimizations."""
import importlib


def selected(config):
    names = config["system"].get("optimizations", [])
    if not isinstance(names, list) or any(not isinstance(n, str) for n in names):
        raise ValueError("system.optimizations must be a list of optimization names")
    if len(names) != len(set(names)):
        raise ValueError("system.optimizations contains duplicates")
    unknown = set(names) - {"dispatch_combine", "mla_splits", "dc_mailbox", "dc_fused_kernels",
                          "dc_pingpong", "expert_batching", "dbo_recv_stream",
                          "dc_wait_hybrid", "dc_int8_experts", "int8_experts", "dc_ffn_fused"}
    if unknown:
        raise ValueError(f"Unknown optimizations: {sorted(unknown)}")
    return names


def configure(config):
    for name in selected(config):
        importlib.import_module(f"optimizations.{name}.integration").configure(config)
    if not selected(config) and config["system"].get("connector") == "GpuM2NAFDConnector":
        raise ValueError("GpuM2NAFDConnector requires optimizations: [dispatch_combine]")
