"""Re-register the connector name with a hybrid-wave variant (after dc_mailbox,
and after dc_fused_kernels when that is enabled)."""
from pathlib import Path

from optimizations.dispatch_combine import CONNECTOR

NAME = "dc_wait_hybrid"
BASES = (  # (module, class) registered last by the preceding overlay -> hybrid class
    ("optimizations.dc_fused_kernels.connector", "FusedConnector", "HybridFusedConnector"),
    ("optimizations.dc_mailbox.connector", "MailboxConnector", "HybridMailboxConnector"),
)
# dc_mailbox internals hybrid.cu / transport.py mirror or call.
REQUIRED = {
    "optimizations/dc_mailbox/transport.py": (
        "class MailboxTransport(IpcTransport):", "LINE = 128", "MAXP = 8",
        "self.identity = {}", "self.ranges = Ranges()", "def count(self, slot, peer):\n"
        "        return self.header(slot, peer) + 8",
        *(f"    def {m}(self" for m in ("plan", "_plan_ffn", "receive_attention", "send_ffn",
                                        "slot"))),
    "optimizations/dc_mailbox/mailbox.cu": (
        "constexpr U LINE = 128;", "constexpr int MAXP = 8;",
        "struct Ranges { U offset[MAXP]; U bound[MAXP]; };",
        "Atomic(line(rxh, i)[1]).store(0, cuda::memory_order_relaxed);",
        "until(line(acks, i), tx[i], timeout);"),
}


def registration(module, cls):
    return (f'AFDConnectorFactory.register_connector(\n'
            f'    "{CONNECTOR}", "{module}",\n'
            f'    "{cls}", replace=True,\n)\n')


def apply(root):
    root = Path(root)
    for relative, anchors in REQUIRED.items():
        source = (root / relative).read_text()
        missing = [a for a in anchors if a not in source]
        if missing:
            raise ValueError(f"{NAME}: dc_mailbox contract changed: {relative}: {missing}")
    factory = root / "afd_plugin/connectors/factory.py"
    text = factory.read_text()
    if f'"optimizations.{NAME}.connector"' in text:
        raise ValueError(f"{NAME} applied twice")
    for module, base_cls, cls in BASES:
        if text.endswith(registration(module, base_cls)):
            break
    else:
        raise ValueError(f"{NAME} must directly follow dc_mailbox or dc_fused_kernels")
    factory.write_text(text + (
        f'\n# --- optimizations/{NAME}: same connector name, first-arrival FFN waves ---\n'
        + registration(f"optimizations.{NAME}.connector", cls)))


def configure(config):
    system = config["system"]
    names = system.get("optimizations", [])
    if system.get("type") != "afd":
        raise ValueError(f"{NAME} requires an afd system")
    for base in ("dispatch_combine", "dc_mailbox"):
        if base not in names or names.index(base) > names.index(NAME):
            raise ValueError(f"{NAME} requires {base} earlier in system.optimizations")
    if "dc_fused_kernels" in names and names.index("dc_fused_kernels") > names.index(NAME):
        raise ValueError(f"{NAME} must come after dc_fused_kernels")
    if "dc_pingpong" in names:
        raise ValueError(f"{NAME} and dc_pingpong both replace the FFN schedule; pick one")
    if system.get("attention_gpus", 1) < 2:
        raise ValueError(f"{NAME} needs at least 2 Attention ranks")
