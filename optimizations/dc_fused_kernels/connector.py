# SPDX-License-Identifier: Apache-2.0
"""dc_mailbox's connector with the fused-kernel transport swapped in."""
from optimizations.dc_mailbox.connector import MailboxConnector
from optimizations.dc_fused_kernels.transport import FusedTransport


class FusedConnector(MailboxConnector):
    """Same handshake, routing, graph and lifecycle; only pack/combine differ."""

    def __init__(self, rank, local_rank, vllm_config, afd_config, role_rank):
        super().__init__(rank, local_rank, vllm_config, afd_config, role_rank)
        if self._initialized:
            raise RuntimeError("dc_fused_kernels must replace the transport before initialization")
        # MailboxConnector only builds an inert MailboxTransport (no GPU state).
        self.ipc = FusedTransport(self)
