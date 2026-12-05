# Local optimizations

Select implementations with `system.optimizations` in benchmark YAML. The
configuration loader validates the selection before server startup; `serve.py`
then prepares a patched runtime copy before launching any vLLM role. Direct
`serve.py` launches and `scripts/server.sh` use the same preparation step.

```yaml
system:
  optimizations: [dispatch_combine]
  plugin_source: ${AFD_WORK}/deps/afd-plugin
```

The source checkout must be clean and at the implementation's pinned commit.
It is only read: preparation exports its committed `afd_plugin` package into
`.optimization-runtime/`, snapshots local optimization code, and applies checked
transformations there. Role processes receive that directory first on
`PYTHONPATH`, including spawned workers. No installation, checkout/reset, or
patch/revert cycle touches the editable source repository. Ordinary launches
without optimizations use the installed plugin as before.

Each launch gets a separate runtime directory. `optimization.json` records the
base commit, selected implementations, source hashes, and import path. The
implementation digest also contributes to experiment identity and the server
fingerprint, so changing code does not silently reuse old benchmark results.
Runtime copies remain available for inspection after shutdown.

With the serving environment active, preparation can also be inspected separately:

```bash
python -m optimizations.prepare --config benchmarks/configs/dispatch_combine.yaml --system afd --check
python -m optimizations.prepare --config benchmarks/configs/dispatch_combine.yaml --system afd
python benchmarks/serve.py --config benchmarks/configs/dispatch_combine.yaml --system afd --dry-run
bash scripts/server.sh benchmarks/configs/dispatch_combine.yaml --system afd
bash scripts/client.sh benchmarks/configs/dispatch_combine.yaml --system afd
```

The separate preparation command is optional: `serve.py` always prepares its own
fresh copy. `--check` and `--dry-run` do not write runtime copies or start servers.
Set `AFD_WORK` and `MODEL_PATH` with `source env.sh serve`; alternatively specify
`system.plugin_source` or `AFD_PLUGIN_SOURCE` for the checkout path.

To add an optimization, add its name to `registry.py`, declare `BASE_COMMIT` in
its package, and implement `integration.configure(config)` and
`integration.apply(runtime_root)`. Transformations must check their source
anchors and fail if the pinned contract changes. Multiple selected transforms
are applied in YAML order to the same fresh copy.

Overlays can stack: `dc_mailbox` (after `dispatch_combine`) re-registers the
same connector name with a double-buffered, unpack-free transport; see
[dc_mailbox/README.md](dc_mailbox/README.md).
`dc_fused_kernels` (after `dc_mailbox`) replaces the Attention-side pack and
combine with fused kernels; see [dc_fused_kernels/README.md](dc_fused_kernels/README.md).

`dc_pingpong` (after `dc_mailbox`, and after `dc_fused_kernels` when used)
has the FFN serve the Attention ranks one at a time so their attention and
expert phases overlap; see [dc_pingpong/README.md](dc_pingpong/README.md).

`dbo_recv_stream` (P2pNcclAFDConnector, standalone) moves Attention-side
receives to a side stream so DBO does not deadlock across nodes; see
[dbo_recv_stream/README.md](dbo_recv_stream/README.md).

`expert_batching` (after `dispatch_combine`) replaces the FFN-side transport
with configurable expert waves (wait time, token/queue triggers); it is an
alternative to `dc_mailbox`/`dc_fused_kernels`, not stackable with them. See
[expert_batching/README.md](expert_batching/README.md).
