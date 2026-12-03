"""Install dc_int8_experts from the runtime plugin copy (same hook as offload_probe).

The FFN quantizes its routed-expert weights once, after they load, and runs
every expert pass with int8 weights and per-token int8 activations. Attention
is unchanged (bf16). Serve with VLLM_TUNED_CONFIG_FOLDER pointing at
kernels/fused_moe_tuning/configs_int8_w8a8 so the int8 tiles are used.
"""
from pathlib import Path

ANCHOR = "def register_afd() -> None:\n"


def configure(config):
    system = config["system"]
    names = system.get("optimizations", [])
    if system.get("type") != "afd":
        raise ValueError("dc_int8_experts requires an afd system")
    if "dispatch_combine" not in names:
        raise ValueError("dc_int8_experts requires dispatch_combine")


def apply(root):
    target = Path(root) / "afd_plugin/__init__.py"
    source = target.read_text()
    if source.count(ANCHOR) < 1:
        raise ValueError("Pinned plugin contract changed: afd_plugin/__init__.py register_afd")
    target.write_text(source + (
        "\n\n# --- optimizations/dc_int8_experts: int8 routed experts on the FFN ---\n"
        "_register_afd_int8_base = register_afd\n\n\n"
        "def register_afd() -> None:\n"
        "    _register_afd_int8_base()\n"
        "    try:\n"
        "        import vllm  # noqa: F401\n"
        "    except ImportError:\n"
        "        return\n"
        "    from optimizations.dc_int8_experts.patch import install\n\n"
        "    install()\n"))
