# SPDX-License-Identifier: Apache-2.0
"""Update decode transport state before FFN graph replay skips Python forward."""
from afd_plugin.v1.worker.ffn_routed_experts_model_runner import GPUFFNRoutedExpertsModelRunner


class NcclM2NFFNModelRunner(GPUFFNRoutedExpertsModelRunner):
    # The pinned parent returns directly on replay without updating connector
    # state. Select fixed decode buffers here, outside the replayed graph.
    def execute_model(
        self, scheduler_output=None, intermediate_tensors=None, *,
        dp_metadata_list=None, is_graph_capturing=False, is_warmup=False,
        is_graph_replaying=False,
    ):
        if is_graph_replaying:
            self._update_connector_state(
                dp_metadata_list, is_graph_capturing=is_graph_capturing,
                is_warmup=is_warmup, is_graph_replaying=True)
        return super().execute_model(
            scheduler_output, intermediate_tensors, dp_metadata_list=dp_metadata_list,
            is_graph_capturing=is_graph_capturing, is_warmup=is_warmup,
            is_graph_replaying=is_graph_replaying)
