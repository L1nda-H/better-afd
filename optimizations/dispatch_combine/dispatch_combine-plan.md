# A100-compatible routed dispatch/combine for AFD

## Purpose

Implement an A100-compatible connector that routes tokens directly from Attention GPUs to the FFN GPUs owning their selected experts, then returns locally combined contributions. Reuse the plugin's routed-expert contracts and upstream DeepSeek integration.

## Contract audit findings

Inspected installation:

- vLLM: `0.30.0+cu129`.
- AFD plugin: `39017a137d7809bd0ab7cda4a86697e2a6b7a522`.
- Plugin root: `/pscratch/sd/l/llh87/better-afd-work/deps/afd-plugin`.
- vLLM root: `/pscratch/sd/l/llh87/better-afd-work/envs/serve/lib/python3.12/site-packages/vllm`.

All plugin paths below are relative to the plugin root.

### Reusable contracts

| Contract | Finding and implementation consequence |
| --- | --- |
| `AFDRoutedExpertsConnector` in `connectors/base.py` | Supplies receive, local-expert execution, return, and stream-join boundaries. Implement a new subclass; retain the P2P connector. |
| `v1/worker/ffn_worker.py` | Selects `GPUFFNRoutedExpertsModelRunner` by connector subclass. No connector-specific worker selection is needed. |
| `FFNLocalExperts` / `LocalExpertWeights` | Expose global expert IDs in local slot order and loaded weights. Exchange and validate ownership rather than deriving GPU rank from expert ID alone. |
| `AFDTransferContext.states` | Accepts connector-owned state for round identity, counts, permutations, source ownership, expert assignments, weights, and buffer/work handles. Common metadata supports zero-row transfers; no schema extension is currently required. |
| Routed FFN runner | Executes ordered MoE layers and stages without native MoE forward. Reuse it, with the connector owning expansion, local execution, reduction, and reverse transfer. |
| Weighting | Existing routed execution produces weighted expert rows; combine sums them. Apply routing weights once during expert execution, then reduce locally and on Attention. |
| Attention metadata | Carries padded execution lengths and real-token extents. Exclude padding from assignments while retaining participation in round operations. |

### Required DeepSeek integration

The installed checkout's routed M2N validator permits only Qwen3 MoE. Its DeepSeek Attention-side gate path sends router logits, whereas routed connectors require top-k IDs and weights. The generic `RemoteFFNProxy` top-k helper does not make the installed DeepSeek model compatible by itself.

DeepSeek-V2-Lite also requires its first dense layer and two shared experts. The routed runner executes only MoE experts. The installed DeepEP model branch omits shared-expert weights on FFN without providing their computation on Attention. Relaxing validation alone would leave model computation incomplete.

Reuse the model work from merged upstream [PR #518](https://github.com/vllm-project/afd-plugin/pull/518):

- Build the native router on Attention and transmit selected top-k IDs and weights.
- Fold `routed_scaling_factor` into routing weights exactly once.
- Load and execute dense/shared experts on Attention; add shared output to the routed result.
- Compute shared output before combine overwrites its input buffer; overlap it with communication where supported.
- Discover expert count through the model abstraction rather than the installed connector's Qwen-specific `text_config.num_experts` access.

PR #518 targets vLLM 0.32. Adapt its model changes to the pinned 0.30 contracts. Enable the same model behavior for the new connector, replacing relevant DeepEP-name checks with a shared routing capability or connector classification.

### A100 execution and existing implementations

`DeepEPM2NAFDConnector` is the architectural reference, but its afdEP/DeepEP V2 transport requires SM90+. Its default DeepGEMM expert path also needs replacement on A100. Selecting BF16 payloads does not remove these dependencies.

The existing `connectors/gpu/deepep_m2n/experts.py` reference backend calls vLLM Triton `fused_experts` with local expert IDs and top-k size one. Use this as the initial BF16 execution path without distributed redispatch. Its CPU count reads and Python row-index construction make it a correctness starting point, not a demonstrated fast path. Preserve the runner's Triton weight-layout selection and checks before loading weights.

No A100 routed M2N connector was found in the inspected installation or upstream factory. Registered alternatives are GPU P2P, GPU DeepEP M2N, and two Ascend CAM connectors. Native vLLM all-gather/reduce-scatter is A100-compatible but operates inside a role's EP group; it does not implement the cross-role connector. FastAFD remains a reference, not a drop-in A100 backend.

References: [upstream factory](https://github.com/vllm-project/afd-plugin/blob/main/afd_plugin/connectors/factory.py), [M2N roadmap](https://github.com/vllm-project/afd-plugin/issues/513), [DeepEP requirements](https://github.com/deepseek-ai/DeepEP#requirements), [FastAFD](https://github.com/hao-ai-lab/FastAFD).

## Data flow and protocol

```text
Attention: native router selects top-k experts
  -> pack one activation per token per destination FFN, plus assignments
  -> grouped NCCL dispatch
FFN: expand received tokens into local expert rows
  -> Triton expert execution -> apply routing weights once
  -> reduce contributions per source token on this FFN
  -> grouped NCCL return
Attention: restore token order and sum FFN partials
  -> add shared-expert output -> continue model execution
```

The wire layout and expert execution layout are different. Deduplicate activations per destination before transmission; expand into expert rows on FFN. Return one weighted partial per token per destination FFN, rather than one full output row per assignment.

1. Initialize a fixed participant roster and validate model/layer schedules, BF16 weight layouts, expert ownership, capacities, and parallel settings. Initially support TP1 with static EP; reject unsupported layouts explicitly.
2. Identify each round by step sequence, layer, and stage. All participants follow the same order, including idle Attention ranks and empty FFN destinations.
3. Compute routing on Attention. Mask padding assignments and pack destination token rows with source-token identity, local expert assignments, and routing weights.
4. Exchange counts deterministically, including zeros. Post payload sends/receives in NCCL groups using the P2P connector's communication patterns. Avoid blocking peer exchanges in conflicting orders.
5. Receive deduplicated rows, expand/group them by local expert, and execute only local experts. Weight each contribution once and reduce into source-token partials.
6. Reverse the transfer using saved counts and permutations. Attention sums destination partials into original token order and adds shared output exactly once.
7. Keep buffers alive until asynchronous operations complete. Join connector streams before reuse, shutdown, or graph-capture completion.

The existing ordered runner supplies layer/stage execution order, but generic metadata has no step sequence number. Keep sequence tracking and matching state inside the connector. Direct M2N removes dedicated A/F peer subgroups; coordinated-round dependencies remain.

## Code modification points

| Location | Work |
| --- | --- |
| New connector under `afd_plugin/connectors/gpu/` | Implement routed interface, ownership handshake, sequence tracking, count exchange, destination deduplication, NCCL transfer, expansion/reduction, reverse mapping, and cleanup. |
| `model_executor/models/deepseek_v2.py` | Adapt PR #518's routing, dense/shared expert ownership, scaling, and output combination for the new connector. |
| New local executor or reusable expert helper | Start with the BF16 Triton reference contract; keep DeepEP transport and DeepGEMM imports out of the A100 path. Remove host-side bookkeeping from the performance path after correctness. |
| `connectors/factory.py`, `config.py`, `validation.py` | Register and allow the connector, enable compatible model routing, and validate precision, parallelism, graph, and DBO modes. |
| `v1/worker/ffn_routed_experts_model_runner.py` | Retain generic selection, weight extraction, and ordered execution. Change only concrete integration incompatibilities. |
| Attention metadata/runner integration | Consume real-token extents and round announcements through existing sidecars; extend only where required for empty/padded participation. |
| Experimental configuration under project `benchmarks/configs/` | Select the new connector with eager execution and DBO initially disabled. Preserve existing configurations. |

`benchmarks/serve.py` already forwards `system.connector_options` into `additional_config.afd`; use that envelope for common routing flags and nested connector configuration.

## Implementation stages

### 1. Integrate the audited model contracts

Adapt upstream DeepSeek routed-MoE support and add connector classification/configuration. Verify native top-k semantics, dense/shared weight ownership, expert-count discovery, routing scaling, and padding handling. Retain static ownership and the routed runner's layout-preserving Triton backend.

### 2. Implement minimal A100 transport

Implement grouped NCCL count and payload exchanges with fixed rounds, destination deduplication, and connector-owned transfer state. Support uneven and empty payloads, enforce buffer lifetime, and implement shutdown/error propagation. Keep eager execution and DBO disabled.

### 3. Connect local execution and combination

Expand received tokens into local assignments, execute BF16 Triton experts without redispatch, weight each contribution once, and reduce before return. Restore source order on Attention and add shared output. Validate expert and layer results before full generation.

### 4. Measure and optimize the critical path

Compare eager P2P and eager M2N under matched conditions to isolate the connector change. Measure packing/count exchange, dispatch, expert execution, local reduction, return/combine, synchronization, and total step latency. Remove costly CPU bookkeeping, reuse buffers, and add communication/compute overlap where measurements justify it.

### 5. Restore production execution modes

Add CUDA graph capture/replay and DBO with explicit ordering and buffer invariants. Require comparison against the existing graph-enabled baseline before claiming an end-to-end improvement. Adaptive aggregation or bounded waiting is separate follow-up work after correctness and performance validation.

## Performance expectations

The current native FFN EP default is all-gather/reduce-scatter. It already pools tokens across producers, so direct M2N does not inherently increase useful rows per expert at unchanged round boundaries. Expected gains come from removing intermediate transfers, avoiding FFN-wide redistribution, and reducing communication phases and waiting.

Do not assume reduced bytes from fewer logical hops. For Lite's top-k six, transmitting a full activation and output per assignment can outweigh removed transfers. Destination deduplication and local output reduction are part of the initial design. Record actual destination fan-out and bytes rather than inferring traffic from assignment count.

Packing, count synchronization, small expert batches, and moving shared/dense computation onto Attention can offset gains. End-to-end improvement remains an experimental result. The existing Nsight export includes peer waiting and control traffic in NCCL kernel durations; aggregate kernel time is not removable communication time. Match profile hardware and workload provenance to benchmark results before using it quantitatively.

## Validation

- Test deduplication, expansion, local reduction, and restoration with multiple selected experts on one destination, repeated source tokens, uneven routing, empty experts, zero-count peers, and padding.
- Compare expert and full-layer outputs against native MoE using BF16 tolerances; verify routing weights, routed scaling, dense layers, and shared experts exactly once.
- Exercise multiple rounds, layers, and stages, uneven producer token counts, idle participants, buffer reuse, and shutdown/error propagation on GPUs.
- Validate full-model behavior and serving metrics. Changed reduction order may change generated tokens; supplement token comparisons with numerical and model-quality checks.
- Record expert row counts, destination fan-out, transferred bytes, component timings, TTFT, TPOT, throughput, and latency-constrained goodput. Repeat measurements sufficiently to distinguish gains from noise.

CPU tests validate bookkeeping contracts; GPU integration establishes NCCL ordering, device execution, and performance. No new connector implementation or GPU validation has been performed as part of this audit.

## Deferred aggregation policy

Initially execute when the coordinated round's required inputs arrive. Additional waiting cannot create compatible work when all producers are blocked on that round's result. Any later batching policy must preserve layer/weight compatibility, producer dependencies, and round ordering, and improve end-to-end goodput rather than GEMM efficiency alone.
