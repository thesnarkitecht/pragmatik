"""Minimal safetensors reader that returns raw numpy views (FP8 / E8M0 / packed FP4 stay as bytes)."""
import json, os, struct
import numpy as np

_DT = {"BF16": np.uint16, "F16": np.float16, "F32": np.float32, "F8_E4M3": np.uint8,
       "F8_E8M0": np.uint8, "I8": np.uint8, "U8": np.uint8, "I32": np.int32, "I64": np.int64}


class Checkpoint:
    def __init__(self, path):
        self.path = path
        idx = json.load(open(os.path.join(path, "model.safetensors.index.json")))["weight_map"]
        self.where = idx
        self._hdr = {}
        self._mm = {}

    def _header(self, f):
        if f not in self._hdr:
            with open(os.path.join(self.path, f), "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                self._hdr[f] = (8 + n, json.loads(fh.read(n)))
        return self._hdr[f]

    def __contains__(self, name):
        return name in self.where

    def info(self, name):
        f = self.where[name]
        _, h = self._header(f)
        return h[name]["dtype"], h[name]["shape"]

    def get(self, name):
        """Raw numpy view (memory-mapped)."""
        f = self.where[name]
        base, h = self._header(f)
        e = h[name]
        if f not in self._mm:
            self._mm[f] = np.memmap(os.path.join(self.path, f), dtype=np.uint8, mode="r")
        a, b = e["data_offsets"]
        return self._mm[f][base + a: base + b].view(_DT[e["dtype"]]).reshape(e["shape"])

    def read_shard(self, filename):
        """Read one shard sequentially before gathering scattered expert matrices from it."""
        self._header(filename)
        self._mm[filename] = np.fromfile(os.path.join(self.path, filename), dtype=np.uint8)

    def release_mappings(self):
        """Release per-file mmap references after a streamed layer has been evaluated."""
        self._mm.clear()

    def names(self, prefix=""):
        return [k for k in self.where if k.startswith(prefix)]
