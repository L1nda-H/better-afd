"""Register the per-layer transport and select its FFN runner."""

from optimizations.dispatch_combine import CONNECTOR
from optimizations.dispatch_combine.integration import replace_once
from optimizations.dispatch_combine.integration import validate_runtime as validate_dispatch

NAME = "dc_microbatch"


def configure(config):
    if config["system"]["optimizations"] != ["dispatch_combine", NAME]:
        raise ValueError(f"{NAME} requires optimizations: [dispatch_combine, {NAME}]")
    server = config["server"]
    for role in ("attention", "ffn"):
        options = server.get("options", {}) | server.get(f"{role}_options", {})
        if options.get("enforce_eager") is not True:
            raise ValueError(f"{NAME} requires enforce_eager: true for {role}")


def validate_runtime(config, afd):
    validate_dispatch(config, afd)
    if not config.model_config.enforce_eager:
        raise ValueError(f"{NAME} requires eager execution")


def apply(root):
    registration = (
        'AFDConnectorFactory.register_connector(\n'
        f'    "{CONNECTOR}", "optimizations.dispatch_combine.connector",\n'
        f'    "{CONNECTOR}",\n)\n'
    )
    replacement = (
        'AFDConnectorFactory.register_connector(\n'
        f'    "{CONNECTOR}", "optimizations.{NAME}.connector",\n'
        '    "MicrobatchConnector",\n)\n'
    )
    replace_once(root, "afd_plugin/connectors/factory.py", registration, replacement)
    replace_once(root, "afd_plugin/v1/worker/ffn_worker.py",
                 "from optimizations.dispatch_combine.runner import GpuM2NFFNModelRunner",
                 f"from optimizations.{NAME}.runner import MicrobatchFFNRunner as GpuM2NFFNModelRunner")
    replace_once(root, "afd_plugin/validation.py",
                 "from optimizations.dispatch_combine.integration import validate_runtime",
                 f"from optimizations.{NAME}.integration import validate_runtime")
