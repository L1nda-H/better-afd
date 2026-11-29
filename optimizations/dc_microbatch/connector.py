# SPDX-License-Identifier: Apache-2.0
"""Pipeline two CUDA IPC chunks through the routed FFN within one MoE layer."""

import torch
from vllm.logger import init_logger

from optimizations.dispatch_combine.connector import GpuM2NAFDConnector
from optimizations.dispatch_combine.ipc import IpcTransport

MIN_CHUNK_TOKENS = 128
logger = init_logger("vllm." + __name__)


class MicrobatchTransport(IpcTransport):
    def __init__(self, connector):
        super().__init__(connector)
        self.second = IpcTransport(connector)
        self.split_active = False
        self.reported_split = False

    def initialize(self):
        super().initialize()
        self.second.initialize()
        error = None
        if self.c.is_ffn:
            try:
                self.transfer_stream = torch.cuda.Stream(device=self.c.device)
                self.received = (torch.cuda.Event(), torch.cuda.Event())
                self.computed = (torch.cuda.Event(), torch.cuda.Event())
            except Exception as exc:
                error = str(exc)
        self._collect_errors(error)

    def plan(self, payload):
        super().plan(payload)
        # The same DP bounds reach all ranks. An idle or small producer keeps
        # the entire step single-chunk so all peers advance the same epochs.
        self.split_active = min(self.bounds) >= 2 * MIN_CHUNK_TOKENS
        if self.split_active:
            self.second.plan(payload)
            self.bounds = tuple((count + 1) // 2 for count in self.bounds)
            self.second.bounds = tuple(total - first for total, first in zip(
                self.second.bounds, self.bounds, strict=True))
            if not self.reported_split and not (payload.is_profile or payload.is_warmup):
                logger.info("dc_microbatch: using two IPC chunks per MoE layer (%s, %s)",
                            self.bounds, self.second.bounds)
                self.reported_split = True

    def send_attention(self, hidden, ids, weights, context):
        if not self.split_active:
            super().send_attention(hidden, ids, weights, context)
            return
        split = self.bounds[self.c.role_rank]
        # Baseline IPC only uses the layer and vLLM stage from this context.
        # The CUDA pack reindexes rows relative to each contiguous slice.
        super().send_attention(hidden[:split], ids[:split], weights[:split], context)
        self.second.send_attention(hidden[split:], ids[split:], weights[split:], context)

    def receive_ffn(self, ref):
        if not self.split_active:
            return super().receive_ffn(ref)
        split = self.bounds[self.c.role_rank]
        super().receive_ffn(ref[:split])
        self.second.receive_ffn(ref[split:])
        return ref

    def run_layer(self, weights, compute):
        lanes = (self, self.second)
        stream = self.transfer_stream
        # Both receives are queued first. Chunk 1's wait/receive can proceed
        # on the transfer stream as soon as chunk 0's experts are submitted.
        with torch.cuda.stream(stream):
            payloads = []
            for lane, ready in zip(lanes, self.received, strict=True):
                payloads.append(lane.receive_attention())
                ready.record(stream)

        for lane, payload, ready, done in zip(
                lanes, payloads, self.received, self.computed, strict=True):
            compute.wait_event(ready)
            output = lane.execute(payload, weights)
            done.record(compute)
            with torch.cuda.stream(stream):
                stream.wait_event(done)
                # The return reads this output after the compute stream can
                # move on. Keep its caching-allocator storage alive there.
                output.record_stream(stream)
                lane.send_ffn(output, payload.context)
        return output

    def close(self):
        self.second.close()
        super().close()


class MicrobatchConnector(GpuM2NAFDConnector):
    def __init__(self, rank, local_rank, vllm_config, afd_config, role_rank):
        super().__init__(rank, local_rank, vllm_config, afd_config, role_rank)
        self.ipc = MicrobatchTransport(self)
