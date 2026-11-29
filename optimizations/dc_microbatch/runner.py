# SPDX-License-Identifier: Apache-2.0
"""Process both IPC chunks before advancing to the next MoE layer."""

import torch

from optimizations.dispatch_combine.runner import GpuM2NFFNModelRunner


class MicrobatchFFNRunner(GpuM2NFFNModelRunner):
    def _ffn_forward(self, *, dp_metadata_list, is_graph_capturing=False,
                     is_warmup=False, is_graph_replaying=False, update_connector_state=True):
        if update_connector_state:
            self._update_connector_state(
                dp_metadata_list, is_graph_capturing=is_graph_capturing,
                is_warmup=is_warmup, is_graph_replaying=is_graph_replaying)
        transport = self.routed_connector.ipc
        if not transport.split_active:
            return super()._ffn_forward(
                dp_metadata_list=dp_metadata_list, is_graph_capturing=is_graph_capturing,
                is_warmup=is_warmup, is_graph_replaying=is_graph_replaying,
                update_connector_state=False)

        compute = torch.cuda.current_stream(self.device)
        transport.transfer_stream.wait_stream(compute)
        output = None
        for layer_idx in self.moe_layer_indices:
            output = transport.run_layer(self.local_experts[layer_idx].weights, compute)
        # The next step may take the single-chunk path on the compute stream.
        compute.wait_stream(transport.transfer_stream)
        return output
