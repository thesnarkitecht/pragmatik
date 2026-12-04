"""Opt-in ANE execution of the trained, replicated ERNIE DSpark feature projection."""
from pathlib import Path
import sys

import mlx.core as mx
import numpy as np
from .ane_packing import pack_input, unpack_output


class DraftProjection:
    def __init__(self, linear):
        sys.path.insert(0, str(Path.home()/"ergo-bench/vendor"))
        import aneforge
        self.backend = aneforge
        self.linear = linear
        self.networks = {}
        self.checked = set()
        weight = mx.dequantize(linear.w, scales=linear.s, group_size=32, bits=8,
                               mode="mxfp8", dtype=mx.float16)
        self.weight = np.asarray(weight).reshape(linear.out,linear.inp,1,1)

    def __call__(self, caps):
        rows, width = caps.shape
        tile = 8 if rows <= 8 else 64
        if rows > tile:
            return self.linear(caps)
        if tile not in self.networks:
            af = self.backend
            net = af.compile(af.conv(af.input((1,width,1,tile)), self.weight),opt=None)
            self.networks[tile] = (net,net.input_view(),net.output_view())
        net, inp, out = self.networks[tile]
        values = np.asarray(caps.astype(mx.float32))
        scale = pack_input(values,inp.reshape(width,tile))
        net.execute()
        values = unpack_output(out.reshape(self.linear.out,tile), rows)
        projected = mx.array(values).astype(mx.float32) * scale
        if tile not in self.checked:
            ref = self.linear(caps).astype(mx.float32)
            err = mx.sqrt(mx.sum((projected-ref)**2) / mx.maximum(mx.sum(ref**2),1e-12)).item()
            if not 0 <= err < .07:
                raise ValueError(f"ERNIE draft feature calibration failed ({err:.4g})")
            self.checked.add(tile)
        return projected
