"""Pack local target features directly into the persistent ANE input port."""
import ctypes
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import subprocess
import socket
import sys
import tempfile

import numpy as np


@lru_cache(maxsize=1)
def native_library():
    source = Path(__file__).with_name("ane_pack.c")
    try:
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        root = Path.home()/".cache/studio-inference/ane-packing"
        root.mkdir(parents=True,exist_ok=True)
        library = root / f"{digest}.dylib"
        if not library.is_file():
            with tempfile.TemporaryDirectory(dir=root) as temp:
                built = Path(temp)/"pack.dylib"
                subprocess.run(["/usr/bin/xcrun","clang","-O3","-dynamiclib",str(source),"-o",str(built)],
                               capture_output=True, check=True, timeout=45)
                os.replace(built,library)
        lib = ctypes.CDLL(str(library))
        for fn in (lib.pack_ane_half,lib.pack_ane_float):
            fn.argtypes = [ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_int]
            fn.restype = ctypes.c_float
        lib.unpack_ane_half.argtypes = [ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_int]
        lib.unpack_ane_half.restype = ctypes.c_int
        return lib
    except (OSError,subprocess.SubprocessError):
        return None


@lru_cache(maxsize=4)
def record_path(method, dtype):
    print(f"ANE input on {socket.gethostname()} uses {method} packing for {dtype}",file=sys.stderr,flush=True)


def unpack_output(port, rows=None):
    if port.ndim != 2 or port.dtype != np.float16:
        raise ValueError("Expected a channel-major FP16 ANE output port")
    width, tile = port.shape
    if rows is None:
        rows = tile
    elif not 1 <= rows <= tile:
        raise ValueError("Invalid active ANE output row count")
    lib = native_library()
    if lib and port.flags.c_contiguous and rows > 0 and width > 0:
        values = np.empty((rows, width), dtype=np.float16)
        finite = lib.unpack_ane_half(port.ctypes.data, values.ctypes.data, rows, width, tile)
    else:
        values = np.array(port[:, :rows].T, order="C", copy=True)
        finite = np.isfinite(values).all()
    if not finite:
        raise ValueError("ANE returned nonfinite DSpark context")
    return values


def pack_input(values, port):
    rows, width = values.shape
    if port.ndim!=2 or port.shape[0]!=width or port.shape[1]<rows or rows<1 or width<1:
        raise ValueError("Invalid ANE input dimensions")
    if port.dtype!=np.float16 or not port.flags.writeable or values.dtype not in (np.float16,np.float32):
        raise ValueError("Unexpected ANE input representation")
    lib = native_library()
    if lib is not None and values.flags.c_contiguous and port.flags.c_contiguous and width%8==0:
        fn = lib.pack_ane_half if values.dtype==np.float16 else lib.pack_ane_float
        scale = fn(values.ctypes.data,port.ctypes.data,rows,width,port.shape[1])
        if scale==0:
            raise ValueError("Nonfinite or unrepresentable draft input")
        record_path("native",values.dtype.name)
        return scale
    record_path("NumPy",values.dtype.name)
    peak=float(np.max(np.abs(values)))
    if not np.isfinite(peak):
        raise ValueError("Nonfinite draft input")
    scale = float(2**max(0,int(np.ceil(np.log2(max(peak,1.0))))))
    if scale>float(np.finfo(np.float32).max):
        raise ValueError("Draft input scale exceeds FP32")
    port[:,:rows]=np.multiply(values,np.float32(1/scale),dtype=np.float32).T
    port[:,rows:]=0
    return scale
