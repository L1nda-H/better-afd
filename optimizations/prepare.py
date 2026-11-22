"""Create a content-addressed runtime copy; never patch the editable checkout."""
import argparse
import hashlib
import importlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile

from optimizations.registry import selected

ROOT = Path(__file__).resolve().parents[1]


def git(source, *args):
    return subprocess.check_output(["git", "-C", str(source), *args])


def source_path(config):
    value = config["system"].get("plugin_source") or os.environ.get("AFD_PLUGIN_SOURCE")
    if value is None:
        work = os.environ.get("AFD_WORK")
        if not work:
            raise ValueError("Set AFD_WORK or system.plugin_source to the clean afd-plugin checkout")
        value = str(Path(work) / "deps/afd-plugin")
    value = os.path.expandvars(os.path.expanduser(value))
    if "$" in value:
        raise ValueError("Unresolved system.plugin_source environment variable")
    path = Path(value)
    return (path if path.is_absolute() else ROOT / path).resolve()


def describe(config):
    names = selected(config)
    if not names:
        return None
    source = source_path(config)
    commit = git(source, "rev-parse", "HEAD").decode().strip()
    if git(source, "status", "--porcelain"):
        raise ValueError(f"Plugin checkout must be clean: {source}; no files were changed")
    for name in names:
        module = importlib.import_module(f"optimizations.{name}")
        if module.BASE_COMMIT != commit:
            raise ValueError(f"{name} requires plugin {module.BASE_COMMIT}, found {commit}")
    files = sorted(p for p in (ROOT / "optimizations").rglob("*")
                   if p.is_file() and p.suffix in {".py", ".cu"})
    hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    identity = dict(base_commit=commit, optimizations=names, source_hashes=hashes)
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return dict(identity, digest=digest, source=str(source))


def prepare(config, cache_root=None):
    """Materialize a fresh snapshot and return its import path and provenance."""
    metadata = describe(config)
    if metadata is None:
        return None
    cache = Path(cache_root) if cache_root else ROOT / ".optimization-runtime"
    cache.mkdir(parents=True, exist_ok=True)
    # A separate directory per launch prevents patch stacking and concurrent
    # mutation. Running roles import snapshotted optimization code as well.
    runtime = Path(tempfile.mkdtemp(prefix=metadata["digest"][:16] + "-", dir=cache))
    archive = git(metadata["source"], "archive", metadata["base_commit"], "afd_plugin")
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(runtime, filter="data")
    for relative in metadata["source_hashes"]:
        target = runtime / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, target)
    for name in metadata["optimizations"]:
        importlib.import_module(f"optimizations.{name}.integration").apply(runtime)
    # Verify that the copied code matches the recorded identity.
    for relative, digest in metadata["source_hashes"].items():
        if hashlib.sha256((runtime / relative).read_bytes()).hexdigest() != digest:
            raise ValueError("Optimization source changed during preparation; retry")
    metadata["runtime"] = str(runtime.resolve())
    (runtime / "optimization.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


def main():
    from benchmarks.configuration import DEFAULT_CONFIG, load_config
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--system")
    parser.add_argument("--check", action="store_true", help="Validate without creating a runtime copy")
    args = parser.parse_args()
    config = load_config(args.config, args.system)
    print(json.dumps(describe(config) if args.check else prepare(config), indent=2))


if __name__ == "__main__":
    main()
