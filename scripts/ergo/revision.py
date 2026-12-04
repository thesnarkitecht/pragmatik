"""Reproducible source identity for every Ergo serving worker."""
from pathlib import Path
import hashlib
import json
import os
import socket
import tempfile

MODULES=("serving_policy.py","sampling.py","chat_protocol.py","rdma-ipv6-worker","serve_ergo.py","tp_bench.py","parallel.py","fused.py","kernels.py","dspark.py","target.py","revision.py","ane_runtime.py","batched.py","native_decode.py")
DEPENDENCIES=("hexa/__init__.py","hexa/comm.py","hexa/ernie/__init__.py","hexa/ernie/kernels.py","hexa/ernie/st.py","hexa/ernie/ane_packing.py","hexa/ernie/ane_pack.c","native/ergo_decode/Cargo.toml","native/ergo_decode/Cargo.lock","native/ergo_decode/src/lib.rs","native/ergo_decode/src/stream.rs","scripts/ergo/build-native.sh","scripts/ergo/jaccl/link-local.patch","scripts/ergo/jaccl/verified-latency.patch","scripts/ergo/jaccl/coalesced-stripes.patch","scripts/ergo/jaccl/build.sh")


def source_id(root, dependency_root):
    digest=hashlib.sha256()
    for name in (*MODULES,*DEPENDENCIES):
        path=(dependency_root if name in DEPENDENCIES else root)/name
        digest.update(name.encode()+b"\0"+hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def atomic_json(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile("w",dir=path.parent,delete=False) as tmp:
        json.dump(value,tmp);tmp.flush()
    os.replace(tmp.name,path)


def verify_peer_order(group):
    """Require the physical source of each slot to equal its declared rank."""
    import mlx.core as mx
    size, rank = group.size(), group.rank()
    observations = []
    valid = True
    for offset in (100, 110, 120):
        tags = mx.array([offset + rank], dtype=mx.int32)
        observed = mx.distributed.all_gather(tags, group=group).tolist()
        observations.append(observed)
        valid &= observed == list(range(offset, offset + size))
    # Integer addition still diagnoses swapped slots because order is immaterial.
    bad = mx.distributed.all_sum(mx.array([int(not valid)], dtype=mx.int32), group=group).item()
    if bad:
        raise RuntimeError(f"RDMA peer IDs disagree with the hostfile on {bad} ranks. "
                           f"Rank {rank} observed {observations}; run the native peer verification tool.")


def attest(model):
    guard=int(os.environ["ERGO_SLEEP_GUARD_PID"])
    os.kill(guard,0)
    root=Path(__file__).resolve().parent
    revision=source_id(root,root)
    library=root/"libjaccl.dylib"
    transport=hashlib.sha256(library.read_bytes()).hexdigest()
    from native_decode import backend
    native = hashlib.sha256(Path(backend().__file__).read_bytes()).hexdigest()
    if native != (root/"native-sha256").read_text().strip():
        raise RuntimeError("Loaded Rust extension disagrees with its deployment manifest")
    import mlx.core as mx
    receipt=mx.array(list(bytes.fromhex(revision+transport+native)),dtype=mx.int32)
    identities=model.comm.gather(receipt).tolist()
    if len({tuple(row) for row in identities})!=1:
        raise RuntimeError("The physical ranks loaded different kernel or transport revisions")
    atomic_json(Path.home()/"ergo-bench/active-worker.json",{
        "revision":revision,"transport":transport,"native_decode_sha256":native,"pid":os.getpid(),"sleep_guard_pid":guard,"rank":model.rank,"host":socket.gethostname()})
    return revision,transport,native
