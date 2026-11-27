"""Re-register the connector name with the dc_fused_kernels class (after dc_mailbox)."""
from pathlib import Path

from optimizations.dispatch_combine import CONNECTOR

NAME = "dc_fused_kernels"
CLASS = "FusedConnector"
BASE = "dc_mailbox"
# Text dc_mailbox.integration.apply appends to factory.py.
BASE_REGISTRATION = (f'AFDConnectorFactory.register_connector(\n'
                     f'    "{CONNECTOR}", "optimizations.{BASE}.connector",\n'
                     f'    "MailboxConnector", replace=True,\n)\n')
# Snapshotted dc_mailbox internals this overlay subclasses.
REQUIRED = {
    "optimizations/dc_mailbox/connector.py": (
        "class MailboxConnector(", "        self.ipc = MailboxTransport(self)\n"),
    "optimizations/dc_mailbox/transport.py": (
        "class MailboxTransport(IpcTransport):", "DispatchDest = namedtuple(",
        '"hidden ids weights rows count bound"', "def attention_layout(c, index):",
        "first = c.source_capacities[self.me]",
        *(f"    def {m}(self" for m in (
            "initialize", "plan", "destinations", "slot", "begin", "publish", "wait",
            "ack", "send_attention", "receive_ffn"))),
    "optimizations/dc_mailbox/mailbox.cu": (
        "constexpr int MAXP = 8;",
        # Return row r of a source's range lands at row r of that FFN's region.
        "copy_peer_row(d.hidden + row*h, partials + row*h, h);"),
}


def apply(root):
    root = Path(root)
    for relative, anchors in REQUIRED.items():
        source = (root / relative).read_text()
        missing = [a for a in anchors if a not in source]
        if missing:
            raise ValueError(f"{NAME}: {BASE} contract changed: {relative}: {missing}")
    factory = root / "afd_plugin/connectors/factory.py"
    source = factory.read_text()
    if source.count(BASE_REGISTRATION) != 1:
        raise ValueError(f"{NAME} must be applied after {BASE} (registration missing)")
    if f'"optimizations.{NAME}.connector"' in source:
        raise ValueError(f"{NAME} applied twice")
    if not source.endswith(BASE_REGISTRATION):
        raise ValueError(f"{NAME} must directly follow {BASE}'s connector registration")
    factory.write_text(source + (
        f'\n# --- optimizations/{NAME}: same connector name, fused pack/combine ---\n'
        f'AFDConnectorFactory.register_connector(\n'
        f'    "{CONNECTOR}", "optimizations.{NAME}.connector",\n'
        f'    "{CLASS}", replace=True,\n)\n'))


def configure(config):
    """CPU-only checks; dispatch_combine and dc_mailbox configure ran first."""
    names = config["system"].get("optimizations", [])
    for base in ("dispatch_combine", BASE):
        if base not in names or names.index(base) > names.index(NAME):
            raise ValueError(f"{NAME} requires {base} earlier in system.optimizations")
    if config["system"].get("connector") != CONNECTOR:
        raise ValueError(f"{NAME} requires the {CONNECTOR} connector selected by dispatch_combine")
