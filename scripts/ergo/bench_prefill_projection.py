"""Compare custom BF16 projection dispatches at the shapes used by a six-way Ergo rank."""
import argparse
import json
import statistics
import time

import mlx.core as mx
from fused import project_two_tiles
from hexa.ernie.kernels import Gemv8
from parallel import ParallelModel


def measure(width, out_width, rows, trials):
    mma = Gemv8(nsg=8)
    model = object.__new__(ParallelModel)
    model.fused, model.mma = True, mma
    x = mx.random.normal((rows,width), dtype=mx.bfloat16)
    w = mx.random.normal((out_width,width), dtype=mx.bfloat16)
    mx.eval(x, w)

    def separate():
        parts = []
        for start in range(0,rows,16):
            tile=x[start:start+16]
            parts.append(project_two_tiles(tile,w) if len(tile)>8 else mma.bf16(tile.astype(mx.float32),w))
        return mx.concatenate(parts)

    combined = lambda: model.project(x,w)
    expected, actual = separate(), combined()
    if not mx.array_equal(expected,actual).item():
        raise ValueError(f"Projection output changed at {rows} x {width} x {out_width}")
    wide = lambda: project_two_tiles(x,w,4)
    if rows%16==0 and not mx.array_equal(expected,wide()).item():
        raise ValueError("Four-tile accumulation changed the aligned projection")
    timings = {"separate": [], "grid": [], "wide": []}
    impls = list(zip(timings,(separate,combined,wide)))
    for trial in range(trials+2):
        for name,fn in impls[::1 if trial%2==0 else -1]:
            t=time.perf_counter()
            mx.eval(fn())
            if trial>=2: timings[name].append(1000*(time.perf_counter()-t))
    return dict(rows=rows, width=width, out_width=out_width, exact=True,
                median_ms={name:round(statistics.median(values),4) for name,values in timings.items()})


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trials",type=int,default=9)
    args=p.parse_args()
    mx.random.seed(104)
    for shape in [(8192,1536),(8192,2560),(1376,8192)]:
        for rows in [16,17,63,64,256]:
            print(json.dumps(measure(*shape,rows,args.trials)),flush=True)
