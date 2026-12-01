"""Re-register the connector name with a ping-pong variant (after dc_mailbox,
and after dc_fused_kernels when that is enabled)."""
from pathlib import Path

from optimizations.dispatch_combine import CONNECTOR

NAME = "dc_pingpong"
BASES = {  # overlay -> (module, class) it registered last
    "dc_fused_kernels": ("optimizations.dc_fused_kernels.connector", "FusedConnector",
                         "PingPongFusedConnector"),
    "dc_mailbox": ("optimizations.dc_mailbox.connector", "MailboxConnector",
                   "PingPongMailboxConnector"),
}
REQUIRED = ("class MailboxTransport(IpcTransport):", "LINE = 128",
            *(f"    def {m}(self" for m in ("plan", "receive_attention", "send_ffn", "slot",
                                            "call", "begin", "publish", "wait", "ack")),
            "self.identity = {}", "ReturnRoute = namedtuple(")


def registration(module, cls):
    return (f'AFDConnectorFactory.register_connector(\n'
            f'    "{CONNECTOR}", "{module}",\n'
            f'    "{cls}", replace=True,\n)\n')


def apply(root):
    root = Path(root)
    source = (root / "optimizations/dc_mailbox/transport.py").read_text()
    missing = [a for a in REQUIRED if a not in source]
    if missing:
        raise ValueError(f"{NAME}: dc_mailbox contract changed: {missing}")
    factory = root / "afd_plugin/connectors/factory.py"
    text = factory.read_text()
    if f'"optimizations.{NAME}.connector"' in text:
        raise ValueError(f"{NAME} applied twice")
    for module, base_cls, cls in BASES.values():
        if text.endswith(registration(module, base_cls)):
            break
    else:
        raise ValueError(f"{NAME} must directly follow dc_mailbox or dc_fused_kernels")
    factory.write_text(text + (
        f'\n# --- optimizations/{NAME}: same connector name, ping-pong FFN schedule ---\n'
        + registration(f"optimizations.{NAME}.connector", cls)))


def configure(config):
    system = config["system"]
    names = system.get("optimizations", [])
    if system.get("type") != "afd":
        raise ValueError(f"{NAME} requires an afd system")
    for base in ("dispatch_combine", "dc_mailbox"):
        if base not in names or names.index(base) > names.index(NAME):
            raise ValueError(f"{NAME} requires {base} earlier in system.optimizations")
    if ("dc_fused_kernels" in names
            and names.index("dc_fused_kernels") > names.index(NAME)):
        raise ValueError(f"{NAME} must come after dc_fused_kernels")
    if system.get("attention_gpus", 1) < 2:
        raise ValueError(f"{NAME} needs at least 2 Attention ranks to ping-pong between")
