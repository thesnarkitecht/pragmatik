"""Compare direct ANE submission with persistent buffers against the Metal KV projection."""
import argparse
import json
from pathlib import Path
import random
import statistics
import time

import aneforge as af
import mlx.core as mx
import numpy as np


def bench(weights, rows, trials):
    names=[f"layers.{i}.self_attn.{kv}_proj.weight" for i in range(5) for kv in ("k","v")]
    w=mx.concatenate([weights[n] for n in names]); mx.eval(w)
    weight=np.asarray(w.astype(mx.float16)).reshape(10240,8192,1,1)
    net=af.compile(af.conv(af.input((1,8192,1,rows)),weight),opt=None)
    try:
        inp=net.input_view(); out=net.output_view()
        xs=[mx.random.normal((rows,8192),dtype=mx.bfloat16) for _ in range(4)];mx.eval(xs)
        def write(x):
            np.copyto(inp,np.asarray(x.astype(mx.float16)).T.reshape(inp.shape))
        def read():
            return mx.array(np.array(out.reshape(10240,rows).T,copy=True,order="C")).astype(mx.bfloat16)
        write(xs[0]);net.execute()
        ref=(xs[0]@w.T).astype(mx.float32); actual=read().astype(mx.float32)
        err=mx.sqrt(mx.sum((ref-actual)**2)/mx.sum(ref**2)).item()
        if not 0<=err<.02:raise RuntimeError(f"Direct ANE projection failed precision check: {err}")
        samples={name:[] for name in ("metal","ane_resident","ane_handoff")}
        rng=random.Random(78)
        for i in range(trials+4):
            x=xs[i%len(xs)]; names=list(samples);rng.shuffle(names)
            for name in names:
                if name=="ane_resident":write(x)
                t=time.perf_counter_ns()
                if name=="metal":mx.eval(x@w.T)
                elif name=="ane_resident":net.execute()
                else:write(x);net.execute();mx.eval(read())
                if i>=4:samples[name].append((time.perf_counter_ns()-t)/1e6)
        return {"rows":rows,"relative_rms":err,"trials":trials,"device":mx.device_info()["device_name"],
                "median_ms":{k:round(statistics.median(v),4) for k,v in samples.items()}}
    finally:net.release()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("weights",type=Path)
    p.add_argument("--rows",type=int,nargs="+",default=[1,8,32,64,128]);p.add_argument("--trials",type=int,default=17)
    a=p.parse_args();mx.random.seed(229)
    for rows in a.rows:print(json.dumps(bench(mx.load(str(a.weights)),rows,a.trials)),flush=True)
