#!/bin/sh
# Build into an isolated directory. Select this library only in the Ergo worker.
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
dest=${1:-"$HOME/ergo-bench/jaccl-ipv6"}
mkdir -p "$dest"
dest=$(CDPATH= cd -- "$dest" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
curl -fsSL --retry 2 https://codeload.github.com/ml-explore/mlx/tar.gz/refs/tags/v0.32.4 -o "$tmp/mlx.tgz"
curl -fsSL --retry 2 https://raw.githubusercontent.com/nlohmann/json/v3.11.3/single_include/nlohmann/json.hpp -o "$tmp/json.hpp"
(cd "$tmp" && shasum -a 256 -c <<'SUMS'
0276db8d7bf1af8db6d4ae25c7c550abea4d5b3b6a16207610a5d4a0c19fe1a0  mlx.tgz
9bea4c8066ef4a1c206b2be5a36302f8926f7fdc6087af5d20b417d0cf103ea6  json.hpp
SUMS
)
tar -xzf "$tmp/mlx.tgz" -C "$tmp"
cd "$tmp/mlx-0.32.4/mlx/distributed/jaccl/lib"
patch -p1 < "$here/link-local.patch"
patch -p1 < "$here/verified-latency.patch"
patch -p1 < "$here/coalesced-stripes.patch"
for source in tcp rdma mesh ring jaccl; do
    xcrun clang++ -O3 -std=c++20 -fPIC -I. -I"$tmp" -c "jaccl/$source.cpp" -o "$tmp/$source.o"
done
xcrun clang++ -dynamiclib -Wl,-install_name,@rpath/libjaccl.dylib "$tmp"/*.o -o "$tmp/libjaccl.dylib"
codesign --force --sign - "$tmp/libjaccl.dylib"
mkdir -p "$dest"
install -m 755 "$tmp/libjaccl.dylib" "$dest/libjaccl.dylib.new"
mv "$dest/libjaccl.dylib.new" "$dest/libjaccl.dylib"

# Optional standalone diagnostic. The transport is compiled into this executable.
if [ -n "${ERGO_RDMA_DIAGNOSTICS:-}" ]; then
    probe="$here/../../../native/rdma_latency/main.cpp"
    xcrun clang++ -O3 -std=c++20 -I. "$probe" "$tmp"/*.o -o "$dest/rdma-latency-standalone"
    xcrun clang++ -O3 -std=c++20 -fobjc-arc -DERGO_METAL_HANDOFF=1 -I. "$probe" \
        "$(dirname "$probe")/metal_handoff.mm" "$(dirname "$probe")/registered_mesh.cpp" -framework Foundation -framework Metal \
        -L"$dest" -ljaccl -Wl,-rpath,@executable_path -o "$dest/rdma-metal-handoff"
    xcrun clang++ -O3 -std=c++20 -I. "$probe" -L"$dest" -ljaccl -Wl,-rpath,@executable_path -o "$dest/rdma-latency"
fi
