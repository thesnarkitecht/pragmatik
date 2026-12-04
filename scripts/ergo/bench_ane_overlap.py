"""Run two independent, trained Ergo projections on the GPU and ANE concurrently."""
import argparse
import json
from pathlib import Path
import random
import statistics
import time
import aneforge as af
import mlx.core as mx
import numpy as np
from hexa.ernie.st import Checkpoint
from hexa.ernie.kernels import Gemv,Gemv8


def measure(kv,head,rows,trials,compress):
    weights=np.asarray(kv.astype(mx.float16)).reshape(10240,8192,1,1)
    net=af.compile(af.conv(af.input((1,8192,1,rows)),weights),opt=None,compress=compress)
    try:
        inp=net.input_view();out=net.output_view()
        xs=[mx.random.normal((rows,8192),dtype=mx.bfloat16) for _ in range(8)];mx.eval(xs)
        gemv=Gemv();mma=Gemv8()
        def vocabulary(x):
            x=x.astype(mx.float32)
            if rows==1:return gemv.bf16(x,head)
            return mx.concatenate([mma.bf16(x[i:i+8],head) for i in range(0,rows,8)])
        def write(x):np.copyto(inp,np.asarray(x.astype(mx.float16)).T.reshape(inp.shape))
        def read():return mx.array(np.array(out.reshape(10240,rows).T,copy=True,order="C")).astype(mx.bfloat16)
        write(xs[0]);net.execute()
        r=(xs[0]@kv.T).astype(mx.float32);o=read().astype(mx.float32)
        error=mx.sqrt(mx.sum((r-o)**2)/mx.sum(r*r)).item()
        if not 0<=error<.06: raise RuntimeError(f"Trained projection error {error}")
        samples={k:[] for k in ("both_gpu","ane_then_gpu","overlap","ane_resident")}
        rng=random.Random(48)
        for i in range(trials+4):
            h,c=xs[i%4],xs[4+i%4];order=list(samples);rng.shuffle(order)
            for key in order:
                if key=="ane_resident":write(c)
                start=time.perf_counter_ns()
                if key=="both_gpu":
                    mx.eval(vocabulary(h),c@kv.T)
                elif key=="ane_resident":
                    net.execute()
                else:
                    write(c)
                    if key=="overlap":
                        y=vocabulary(h);mx.async_eval(y)
                    net.execute()
                    z=read()
                    if key=="ane_then_gpu":y=vocabulary(h)
                    mx.eval(y,z)
                if i>=4:samples[key].append((time.perf_counter_ns()-start)/1e6)
        return {"rows":rows,"compression":compress or "fp16","trials":trials,
                "relative_rms":error,"head_rows":head.shape[0],
                "median_ms":{n:round(statistics.median(v),4) for n,v in samples.items()}}
    finally:net.release()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("weights",type=Path);p.add_argument("--rows",type=int,nargs="+",default=[1,8,32,128])
    p.add_argument("--compress",choices=["int8"]);p.add_argument("--trials",type=int,default=15);a=p.parse_args()
    if a.trials<1 or min(a.rows)<1:p.error("Positive trial and row counts required")
    root=Path.home()/"models/Ergo";source=Checkpoint(str(root))
    head=mx.load(str(root/source.where["output.weight"]))["output.weight"][:43712]
    w=mx.load(str(a.weights));kv=mx.concatenate([w[f"layers.{i}.self_attn.{v}_proj.weight"] for i in range(5) for v in ("k","v")])
    mx.eval(head,kv)
    for rows in a.rows:print(json.dumps(measure(kv,head,rows,a.trials,a.compress)),flush=True)
