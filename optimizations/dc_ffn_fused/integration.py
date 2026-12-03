"""Install dc_ffn_fused from the runtime plugin copy (same hook as dc_int8_experts).

On the ping-pong FFN, fuse the glue around the two expert GEMMs: activation
(+ int8 quant with dc_int8_experts) in one kernel over local rows only, and the
top-k sum folded into the return to the Attention rank (no cache3 zeroing, no
moe_sum, no separate return copy). bf16 or int8, following the weights.
See patch.py and fused_ffn.cu.
"""
from pathlib import Path

ANCHOR = "def register_afd() -> None:\n"


def configure(config):
    system = config["system"]
    names = system.get("optimizations", [])
    if system.get("type") != "afd":
        raise ValueError("dc_ffn_fused requires an afd system")
    if "dc_pingpong" not in names:
        raise ValueError("dc_ffn_fused requires dc_pingpong (it replaces ping-pong's FFN loop)")


def apply(root):
    target = Path(root) / "afd_plugin/__init__.py"
    source = target.read_text()
    if source.count(ANCHOR) < 1:
        raise ValueError("Pinned plugin contract changed: afd_plugin/__init__.py register_afd")
    target.write_text(source + (
        "\n\n# --- optimizations/dc_ffn_fused: fused glue around the int8 expert GEMMs ---\n"
        "_register_afd_ffn_fused_base = register_afd\n\n\n"
        "def register_afd() -> None:\n"
        "    _register_afd_ffn_fused_base()\n"
        "    try:\n"
        "        import vllm  # noqa: F401\n"
        "    except ImportError:\n"
        "        return\n"
        "    from optimizations.dc_ffn_fused.patch import install\n\n"
        "    install()\n"))
