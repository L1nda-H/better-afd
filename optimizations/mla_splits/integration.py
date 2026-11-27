"""Install the batch-aware MLA split count from the runtime plugin copy."""
from pathlib import Path

ANCHOR = "def register_afd() -> None:\n"


def configure(config):
    """Works for colocated and AFD: every vLLM process loads the AFD plugin's
    vllm.general_plugins hook, which the runtime copy extends. Nothing to resolve."""
    if config["system"].get("type") not in ("afd", "colocated"):
        raise ValueError("mla_splits supports afd and colocated systems")


def apply(root):
    target = Path(root) / "afd_plugin/__init__.py"
    source = target.read_text()
    if source.count(ANCHOR) != 1:
        raise ValueError("Pinned plugin contract changed: afd_plugin/__init__.py register_afd")
    # Wrap the entry point: vLLM resolves afd_plugin:register_afd by name at
    # plugin load, so rebinding the module attribute makes it call ours.
    target.write_text(source + (
        "\n\n# --- optimizations/mla_splits: batch-aware TRITON_MLA num_kv_splits ---\n"
        "_register_afd_base = register_afd\n\n\n"
        "def register_afd() -> None:\n"
        "    _register_afd_base()\n"
        "    try:\n"
        "        import vllm  # noqa: F401\n"
        "    except ImportError:\n"
        "        return\n"
        "    from optimizations.mla_splits.patch import install\n\n"
        "    install()\n"))
