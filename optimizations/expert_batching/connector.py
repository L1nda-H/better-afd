# SPDX-License-Identifier: Apache-2.0
"""dispatch_combine's connector with the expert-batching transport swapped in."""
from optimizations.dispatch_combine.connector import GpuM2NAFDConnector
from optimizations.expert_batching.options import BatchingOptions
from optimizations.expert_batching.transport import BatchingTransport, logger


class ExpertBatchingConnector(GpuM2NAFDConnector):
    """Same handshake, routing, graphs and lifecycle; FFN runs experts in waves."""

    @classmethod
    def parse_extra_config(cls, raw):
        return BatchingOptions.from_mapping(raw)

    def __init__(self, rank, local_rank, vllm_config, afd_config, role_rank):
        super().__init__(rank, local_rank, vllm_config, afd_config, role_rank)
        if self._initialized:
            raise RuntimeError("expert_batching must replace the transport before initialization")
        # The base constructor only builds an inert IpcTransport (no GPU state).
        self.ipc = BatchingTransport(self, self.extra_info)
        # self.logger is dispatch_combine's optimizations.* logger, which vLLM
        # never wires to a handler; use the vllm.expert_batching one.
        logger.info("expert_batching options: %s", self.extra_info)
