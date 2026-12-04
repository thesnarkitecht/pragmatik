"""Optional compressed DSpark context projection on the ANE alongside the target GPU head."""
from pathlib import Path
import sys

import mlx.core as mx
import numpy as np
from hexa.ernie.ane_packing import pack_input, unpack_output

from serving_policy import ANE_PROJECTION_ROWS


class ANEContext:
    def __init__(self, weight):
        sys.path.insert(0,str(Path.home()/"ergo-bench/vendor"))
        import aneforge as af
        w=np.asarray(weight.astype(mx.float16)).reshape(10240,8192,1,1)
        self.weight = weight
        self.calibrated = set()
        self.programs={}
        for rows in ANE_PROJECTION_ROWS:
            net=af.compile(af.conv(af.input((1,8192,1,rows)),w),opt=None,compress="int8")
            self.programs[rows]=(net,net.input_view(),net.output_view())

    def warm(self):
        for rows, (net, inp, out) in self.programs.items():
            inp.fill(0)
            net.execute()
            if unpack_output(out.reshape(10240, rows)).any():
                raise ValueError("ANE zero-input projection failed its warmup check")

    def project(self, features, independent):
        rows=features.shape[0]
        net,inp,out=self.programs[rows]
        values = np.asarray(features.astype(mx.float16))
        scale = pack_input(values,inp.reshape(8192,rows))
        mx.async_eval(*independent)
        net.execute()
        # The ANE will overwrite its persistent output on the next call.
        values = unpack_output(out.reshape(10240,rows))
        projected = (mx.array(values).astype(mx.float32) * scale).astype(mx.bfloat16)
        if rows not in self.calibrated:
            reference = (features @ self.weight.T).astype(mx.float32)
            delta = projected.astype(mx.float32) - reference
            error = mx.sqrt(mx.sum(delta * delta) / mx.maximum(mx.sum(reference * reference), 1e-12)).item()
            if not 0 <= error < 0.06:
                raise ValueError(f"ANE draft context relative RMS error {error:.4g} at {rows} rows")
            self.calibrated.add(rows)
        return projected
