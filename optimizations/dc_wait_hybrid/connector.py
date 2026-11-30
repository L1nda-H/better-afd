# SPDX-License-Identifier: Apache-2.0
"""dc_mailbox / dc_fused_kernels connectors with the hybrid FFN wave schedule."""
from optimizations.dc_fused_kernels.connector import FusedConnector
from optimizations.dc_fused_kernels.transport import FusedTransport
from optimizations.dc_mailbox.connector import MailboxConnector
from optimizations.dc_mailbox.transport import MailboxTransport
from optimizations.dc_wait_hybrid.transport import HybridMixin


class HybridMailboxTransport(HybridMixin, MailboxTransport):
    pass


class HybridFusedTransport(HybridMixin, FusedTransport):
    pass


class HybridMailboxConnector(MailboxConnector):
    def __init__(self, rank, local_rank, vllm_config, afd_config, role_rank):
        super().__init__(rank, local_rank, vllm_config, afd_config, role_rank)
        if self._initialized:
            raise RuntimeError("dc_wait_hybrid must replace the transport before initialization")
        self.ipc = HybridMailboxTransport(self)


class HybridFusedConnector(FusedConnector):
    def __init__(self, rank, local_rank, vllm_config, afd_config, role_rank):
        super().__init__(rank, local_rank, vllm_config, afd_config, role_rank)
        if self._initialized:
            raise RuntimeError("dc_wait_hybrid must replace the transport before initialization")
        self.ipc = HybridFusedTransport(self)
