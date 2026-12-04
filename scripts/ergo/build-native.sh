#!/bin/sh
# Build on the controller and load-test the exact extension before touching any worker.
set -eu
project=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
export PATH="/opt/homebrew/bin:$HOME/.cargo/bin:$PATH"
export CARGO_TARGET_DIR="$project/local-data/build/ergo-rust"
export PYO3_PYTHON="${PYO3_PYTHON:-$HOME/hexa-venv/bin/python}"
set -- -Clink-arg=-undefined -Clink-arg=dynamic_lookup
# The macOS 27.2 Xcode linker can emit a misaligned LINKEDIT string pool for 27.0.
# LLVM's Mach-O linker paired with the installed macOS 26 SDK targets all six Studios.
sdk=${ERGO_NATIVE_SDKROOT:-/Library/Developer/CommandLineTools/SDKs/MacOSX26.sdk}
linker=${ERGO_NATIVE_LD:-}
if [ -z "$linker" ] && [ -x "$HOME/.cargo/bin/rustc" ]; then
    linker=$("$HOME/.cargo/bin/rustc" --print target-libdir)/../bin/gcc-ld/ld64.lld
fi
if [ -x "$linker" ] && [ -d "$sdk" ]; then
    export SDKROOT="$sdk"
    set -- "$@" "-Clink-arg=-fuse-ld=$linker" -Clink-arg=-isysroot "-Clink-arg=$sdk"
fi
cargo rustc --manifest-path "$project/native/ergo_decode/Cargo.toml" --locked --release --features python --lib -- "$@"
"$PYO3_PYTHON" - "$project" <<'PY'
from importlib.machinery import ExtensionFileLoader
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
path = str(Path(sys.argv[1])/"local-data/build/ergo-rust/release/libergo_native.dylib")
loader = ExtensionFileLoader("ergo_native", path)
module = module_from_spec(spec_from_file_location("ergo_native", path, loader=loader))
loader.exec_module(module)
assert module.verify_block([1], [1,2]) == (1, [1,2])
assert callable(module.decode_stream)
PY
