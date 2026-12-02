"""Wrap P2pNcclAFDConnector's Attention-side send/recv in the runtime plugin copy."""
from pathlib import Path

TARGET = "afd_plugin/connectors/gpu/p2p.py"
REQUIRED = (
    "class P2pNcclAFDConnector(AFDConnectorBase):",
    "    def send_attn_output(\n",
    "    def recv_ffn_output(\n",
    "def _recv_buffer(\n",
    "_AFD_COMMUNICATORS: dict[int, PyNcclCommunicator] = {}",
    '__all__ = ["P2pNcclAFDConnector", "P2pNcclAFDControlPlane"]\n',
)


def configure(config):
    system = config["system"]
    if system.get("type") != "afd" or system.get("connector") != "P2pNcclAFDConnector":
        raise ValueError("dbo_recv_stream requires an afd system with P2pNcclAFDConnector")


def apply(root):
    target = Path(root) / TARGET
    source = target.read_text()
    missing = [anchor for anchor in REQUIRED if anchor not in source]
    if missing:
        raise ValueError(f"Pinned plugin contract changed: {TARGET} lacks {missing}")
    if "optimizations.dbo_recv_stream" in source:
        raise ValueError("dbo_recv_stream applied twice")
    target.write_text(source + (
        "\n\n# --- optimizations/dbo_recv_stream: Attention recvs on a side stream ---\n"
        "import sys as _sys\n\n"
        "from optimizations.dbo_recv_stream.patch import install as _install_dbo_recv_stream\n\n"
        "_install_dbo_recv_stream(_sys.modules[__name__])\n"))
