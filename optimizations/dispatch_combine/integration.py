"""Checked source transformations applied only to generated runtime copies."""
from pathlib import Path

from optimizations.dispatch_combine import CONNECTOR


def replace_once(root, path, before, after):
    target = Path(root) / path
    source = target.read_text()
    if source.count(before) != 1:
        raise ValueError(f"Pinned plugin contract changed: {path}: {before[:80]!r}")
    target.write_text(source.replace(before, after, 1))


def apply(root):
    """Extend the pinned plugin without changing the original source tree."""
    replace_once(root, "afd_plugin/config.py",
                 '    "P2pNcclAFDConnector",\n',
                 f'    "P2pNcclAFDConnector",\n    "{CONNECTOR}",\n')
    factory = Path(root) / "afd_plugin/connectors/factory.py"
    with factory.open("a") as stream:
        stream.write(f'\nAFDConnectorFactory.register_connector(\n'
                     f'    "{CONNECTOR}", "optimizations.dispatch_combine.connector",\n'
                     f'    "{CONNECTOR}",\n)\n')
    replace_once(root, "afd_plugin/validation.py",
                 '    "P2pNcclAFDConnector",\n',
                 f'    "P2pNcclAFDConnector",\n    "{CONNECTOR}",\n')
    replace_once(root, "afd_plugin/validation.py",
                 '    parallel = vllm_config.parallel_config\n    # DeepEP M2N:',
                 '    parallel = vllm_config.parallel_config\n'
                 f'    if afd_config.connector == "{CONNECTOR}":\n'
                 '        from optimizations.dispatch_combine.integration import validate_runtime\n'
                 '        validate_runtime(vllm_config, afd_config)\n'
                 '    # DeepEP M2N:')
    replace_once(root, "afd_plugin/v1/worker/ffn_worker.py",
                 '            runner_cls = GPUFFNRoutedExpertsModelRunner\n',
                 '            runner_cls = GPUFFNRoutedExpertsModelRunner\n'
                 f'            if afd_config.connector == "{CONNECTOR}":\n'
                 '                from optimizations.dispatch_combine.runner import NcclM2NFFNModelRunner\n'
                 '                runner_cls = NcclM2NFFNModelRunner\n')
    replace_once(root, "afd_plugin/v1/worker/attention_metadata.py",
                 '        self.connector.control_plane.update_state_from_dp_metadata(payload)\n',
                 f'        if self.connector.afd_config.connector == "{CONNECTOR}":\n'
                 '            pending = self._afd_pending_metadata\n'
                 '            if pending is None or not pending.tokens_unpadded_lens:\n'
                 '                raise RuntimeError("M2N requires a real-token extent before dispatch")\n'
                 '            self.connector.set_real_tokens(pending.tokens_unpadded_lens[0])\n'
                 '        self.connector.control_plane.update_state_from_dp_metadata(payload)\n')
    model = "afd_plugin/model_executor/models/deepseek_v2.py"
    replace_once(root, model, 'from afd_plugin.config import (\n',
                 'from optimizations.dispatch_combine.model import RoutedDeepseekMoE\n\n'
                 'from afd_plugin.config import (\n')
    replace_once(root, model,
                 '_FFN_WITHOUT_SHARED_EXPERTS_CONNECTORS = (\n',
                 f'_FFN_WITHOUT_SHARED_EXPERTS_CONNECTORS = (\n    "{CONNECTOR}",\n')
    replace_once(root, model,
                 '                self.mlp = AFDDeepseekV2RemoteExpertsMoE(\n',
                 '                # ### PATCH START: project routed MoE owns gate/shared MLP.\n'
                 '                moe_cls = (RoutedDeepseekMoE\n'
                 f'                           if afd_config.connector == "{CONNECTOR}"\n'
                 '                           else AFDDeepseekV2RemoteExpertsMoE)\n'
                 '                # ### PATCH END: project routed MoE selection.\n'
                 '                self.mlp = moe_cls(\n')
    replace_once(root, model,
                 '                attention_shared_experts=self.afd_config.connector\n'
                 '                == AFD_ASYNC_CONNECTOR,\n',
                 '                attention_shared_experts=self.afd_config.connector\n'
                 f'                in (AFD_ASYNC_CONNECTOR, "{CONNECTOR}"),\n')
    # Skip shared FFN checkpoint weights as well as shared module construction.
    replace_once(root, model,
                 '                ffn_skips_shared_experts=self.afd_config.connector\n'
                 '                in DEEPEP_M2N_CONNECTORS,\n',
                 '                ffn_skips_shared_experts=self.afd_config.connector\n'
                 f'                in (*DEEPEP_M2N_CONNECTORS, "{CONNECTOR}"),\n')


def validate_runtime(config, afd):
    """Worker-side guards also cover direct vLLM launches of the runtime copy."""
    parallel = config.parallel_config
    architectures = config.model_config.hf_config.architectures
    if not all(a.removeprefix("AFD") == "DeepseekV2ForCausalLM" for a in architectures):
        raise ValueError("dispatch_combine currently supports DeepseekV2ForCausalLM only")
    if parallel.enable_dbo or parallel.use_ubatching:
        raise ValueError("dispatch_combine requires DBO/ubatching disabled")
    if not config.model_config.enforce_eager and config.compilation_config.cudagraph_mode.name != "FULL_DECODE_ONLY":
        raise ValueError("dispatch_combine requires FULL_DECODE_ONLY when enforce_eager=false")
    if config.compilation_config.mode != 0:
        raise ValueError("dispatch_combine requires compilation_config.mode: 0")
    if parallel.tensor_parallel_size != 1 or not afd.compute_gate_on_attention:
        raise ValueError("dispatch_combine requires TP1 and Attention-side routing")
    if str(config.model_config.dtype) != "torch.bfloat16" or config.quant_config is not None:
        raise ValueError("dispatch_combine requires unquantized BF16")


def configure(config):
    """Resolve the YAML selector without importing torch or vLLM."""
    system, server = config["system"], config.setdefault("server", {})
    if system["type"] != "afd" or config["precision"] != "bf16":
        raise ValueError("dispatch_combine requires AFD and precision: bf16")
    if "placement" in system:
        raise ValueError("dispatch_combine initially supports single-node launches only")
    if system.get("connector") not in (None, CONNECTOR):
        raise ValueError("dispatch_combine selects its own connector; remove system.connector")
    system["connector"] = CONNECTOR
    options = system.setdefault("connector_options", {})
    if options.get("compute_gate_on_attention", True) is not True:
        raise ValueError("dispatch_combine requires compute_gate_on_attention: true")
    options["compute_gate_on_attention"] = True
    # CUDA graph capture does not require torch.compile. Keep host-side
    # connector planning outside Dynamo; support compilation separately.
    server.setdefault("options", {}).setdefault("compilation_config", {}).setdefault("mode", 0)
    eager_modes = []
    for role in ("attention", "ffn"):
        dp = system.get(f"{role}_data_parallel_size", system.get("role_data_parallel_size", 1))
        if dp != system[f"{role}_gpus"]:
            raise ValueError(f"dispatch_combine requires {role}_data_parallel_size == {role}_gpus (TP1)")
        overrides = server.get(f"{role}_options", {})
        if "compilation_config" in overrides:
            overrides["compilation_config"].setdefault("mode", 0)
        effective = dict(server.get("options", {}), **overrides)
        eager = effective.get("enforce_eager", False)
        if type(eager) is not bool:
            raise ValueError("enforce_eager must be boolean")
        eager_modes.append(eager)
        if effective.get("enable_dbo", False):
            raise ValueError("dispatch_combine requires enable_dbo: false")
        if not eager and effective["compilation_config"].get("cudagraph_mode") != "FULL_DECODE_ONLY":
            raise ValueError("dispatch_combine requires FULL_DECODE_ONLY when enforce_eager=false")
        if effective.get("use_ubatching", False) or effective.get("quantization"):
            raise ValueError("dispatch_combine does not support ubatching or quantization")
        if effective.get("compilation_config", {}).get("mode", 0) != 0:
            raise ValueError("dispatch_combine requires compilation_config.mode: 0")
        if effective.get("moe_backend", "auto") not in ("auto", "triton"):
            raise ValueError("dispatch_combine requires moe_backend: triton or auto")
    if len(set(eager_modes)) != 1:
        raise ValueError("Attention and FFN must use the same enforce_eager setting")
