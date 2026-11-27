"""Re-register dispatch_combine's connector name with the dc_mailbox class."""
from pathlib import Path

from optimizations.dispatch_combine import CONNECTOR

NAME = "dc_mailbox"
CLASS = "MailboxConnector"
MAX_PER_ROLE = 8  # mailbox.cu MAXP (single node)
# Text dispatch_combine.integration.apply appends to factory.py.
BASE_REGISTRATION = (f'AFDConnectorFactory.register_connector(\n'
                     f'    "{CONNECTOR}", "optimizations.dispatch_combine.connector",\n'
                     f'    "{CONNECTOR}",\n)\n')
# Snapshotted dispatch_combine internals this overlay subclasses.
REQUIRED = {
    "optimizations/dispatch_combine/connector.py": (
        "class GpuM2NAFDConnector(", "        self.ipc = IpcTransport(self)\n",
        "        self.ipc.initialize()\n", "c.ipc.plan(payload)"),
    "optimizations/dispatch_combine/ipc.py": (
        "class IpcTransport:", "class IpcRows(", "def check_topology(",
        *(f"    def {m}(self" for m in (
            "initialize", "plan", "begin", "publish", "wait", "ack", "send_attention",
            "receive_attention", "execute", "send_ffn", "receive_ffn", "close",
            "_collect_errors"))),
}


def apply(root):
    root = Path(root)
    for relative, anchors in REQUIRED.items():
        source = (root / relative).read_text()
        missing = [a for a in anchors if a not in source]
        if missing:
            raise ValueError(f"{NAME}: dispatch_combine contract changed: {relative}: {missing}")
    factory = root / "afd_plugin/connectors/factory.py"
    source = factory.read_text()
    if source.count(BASE_REGISTRATION) != 1:
        raise ValueError(f"{NAME} must be applied after dispatch_combine (registration missing)")
    if f'"optimizations.{NAME}.connector"' in source:
        raise ValueError(f"{NAME} applied twice")
    factory.write_text(source + (
        f'\n# --- optimizations/{NAME}: same connector name, mailbox transport ---\n'
        f'AFDConnectorFactory.register_connector(\n'
        f'    "{CONNECTOR}", "optimizations.{NAME}.connector",\n'
        f'    "{CLASS}", replace=True,\n)\n'))


def configure(config):
    """CPU-only checks; dispatch_combine.configure has already run (YAML order)."""
    system = config["system"]
    names = system.get("optimizations", [])
    if "dispatch_combine" not in names or names.index("dispatch_combine") > names.index(NAME):
        raise ValueError(f"{NAME} requires dispatch_combine earlier in system.optimizations")
    if system.get("connector") != CONNECTOR:
        raise ValueError(f"{NAME} requires the {CONNECTOR} connector selected by dispatch_combine")
    for role in ("attention", "ffn"):
        if system[f"{role}_gpus"] > MAX_PER_ROLE:
            raise ValueError(f"{NAME} supports at most {MAX_PER_ROLE} {role} ranks")
