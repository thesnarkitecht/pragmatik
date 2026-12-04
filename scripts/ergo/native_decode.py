"""Load the Rust extension staged next to every worker, or the local Cargo release build."""
from functools import lru_cache
import importlib
from importlib.machinery import ExtensionFileLoader
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path


@lru_cache(maxsize=1)
def backend():
    try:
        return importlib.import_module("ergo_native")
    except ModuleNotFoundError as exc:
        if exc.name != "ergo_native":
            raise
    local = Path(__file__).resolve().parents[2] / "local-data/build/ergo-rust/release/libergo_native.dylib"
    if not local.is_file():
        raise RuntimeError("Build the Rust worker with scripts/ergo/build-native.sh")
    loader = ExtensionFileLoader("ergo_native", str(local))
    module = module_from_spec(spec_from_file_location("ergo_native", local, loader=loader))
    loader.exec_module(module)
    return module
