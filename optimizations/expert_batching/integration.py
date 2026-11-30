"""Re-register dispatch_combine's connector name with the expert-batching class."""
from pathlib import Path

from optimizations.dispatch_combine import CONNECTOR
from optimizations.expert_batching.options import BatchingOptions

NAME = "expert_batching"
CLASS = "ExpertBatchingConnector"
MAX_ATTENTION = 64  # batching.cu MAX_SOURCES
# Overlays that replace the same connector registration; they cannot stack
# with this one until the wave logic is ported onto their transport.
EXCLUSIVE = ("dc_mailbox", "dc_fused_kernels")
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
        "class IpcTransport:", "class IpcRows(",
        *(f"    def {m}(self" for m in (
            "initialize", "plan", "call", "receive_attention", "execute", "send_ffn", "close"))),
    # batching.cu duplicates this layout; keep the two in lockstep.
    "optimizations/dispatch_combine/ipc.cu": (
        "        hidden = 32;\n", "        ids = hidden + c*d*sizeof(B);\n",
        "        weights = ids + c*t*sizeof(int);\n", "        rows = weights + c*t*sizeof(float);\n",
        "        stride = (rows + c*sizeof(int) + 255)/256*256;\n"),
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
        f'\n# --- optimizations/{NAME}: same connector name, FFN expert waves ---\n'
        f'AFDConnectorFactory.register_connector(\n'
        f'    "{CONNECTOR}", "optimizations.{NAME}.connector",\n'
        f'    "{CLASS}", replace=True,\n)\n'))


def configure(config):
    """CPU-only checks; dispatch_combine.configure has already run (YAML order)."""
    system = config["system"]
    names = system.get("optimizations", [])
    if "dispatch_combine" not in names or names.index("dispatch_combine") > names.index(NAME):
        raise ValueError(f"{NAME} requires dispatch_combine earlier in system.optimizations")
    clash = [n for n in EXCLUSIVE if n in names]
    if clash:
        raise ValueError(f"{NAME} replaces the same transport as {clash}; select one or the other")
    if system.get("connector") != CONNECTOR:
        raise ValueError(f"{NAME} requires the {CONNECTOR} connector selected by dispatch_combine")
    if system["attention_gpus"] > MAX_ATTENTION:
        raise ValueError(f"{NAME} supports at most {MAX_ATTENTION} Attention ranks")
    options = system.get("connector_options", {})
    extra = options.get("connector_extra_config", {})
    if not isinstance(extra, dict):
        raise ValueError(f"{NAME}: connector_options.connector_extra_config must be a mapping")
    BatchingOptions.from_mapping(extra)  # fail at YAML load, not in a worker
