# SPDX-License-Identifier: Apache-2.0
"""dispatch_combine's connector with the dc_mailbox transport swapped in."""
from optimizations.dispatch_combine.connector import GpuM2NAFDConnector
from optimizations.dc_mailbox.transport import MailboxTransport


class MailboxConnector(GpuM2NAFDConnector):
    """Same handshake, routing, graph and lifecycle; only the transport differs."""

    def __init__(self, rank, local_rank, vllm_config, afd_config, role_rank):
        super().__init__(rank, local_rank, vllm_config, afd_config, role_rank)
        if self._initialized:
            raise RuntimeError("dc_mailbox must replace the transport before initialization")
        # The base constructor only builds an inert IpcTransport (no GPU state).
        self.ipc = MailboxTransport(self)
