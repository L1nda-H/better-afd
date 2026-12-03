"""Install int8_experts from the runtime plugin copy (same hook as offload_probe).

Use with server option quantization: experts_int8. vLLM's online experts_int8
builds a W8A16 config (weight-only int8, tiles looked up as dtype=int8_w8a16,
which we never tuned). This switches it to W8A8 with per-token int8
activations, the same kernel dc_int8_experts runs on the AFD FFN, so both read
the tiles in kernels/fused_moe_tuning/configs_int8_w8a8. It also swaps the
Triton activation-quant kernel for vLLM's C++ op (less host time per call).
"""
from pathlib import Path

ANCHOR = "def register_afd() -> None:\n"


def configure(config):
    system = config["system"]
    if system.get("type") != "colocated":
        raise ValueError("int8_experts is for colocated systems; AFD uses dc_int8_experts")
    if config.get("server", {}).get("options", {}).get("quantization") != "experts_int8":
        raise ValueError("int8_experts requires server.options.quantization: experts_int8")


def apply(root):
    target = Path(root) / "afd_plugin/__init__.py"
    source = target.read_text()
    if source.count(ANCHOR) < 1:
        raise ValueError("Pinned plugin contract changed: afd_plugin/__init__.py register_afd")
    target.write_text(source + (
        "\n\n# --- optimizations/int8_experts: W8A8 experts_int8 for colocated ---\n"
        "_register_afd_int8c_base = register_afd\n\n\n"
        "def register_afd() -> None:\n"
        "    _register_afd_int8c_base()\n"
        "    try:\n"
        "        import vllm  # noqa: F401\n"
        "    except ImportError:\n"
        "        return\n"
        "    from optimizations.int8_experts.patch import install\n\n"
        "    install()\n"))
