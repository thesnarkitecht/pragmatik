"""Sample the original target distribution after joining the shards of its vocabulary."""
import secrets
import struct

import numpy as np


def options(data):
    temperature = data.get("temperature", 0)
    top_p = data.get("top_p", 1)
    seed = data.get("seed")
    if type(temperature) not in (int,float) or not 0<=temperature<=2 or (temperature and temperature<1e-30):
        raise ValueError("temperature must lie between 0 and 2")
    if type(top_p) not in (int,float) or not 1e-30<=top_p<=1:
        raise ValueError("top_p must lie in (0, 1]")
    if seed is not None and (type(seed) is not int or not 0<=seed<2**31):
        raise ValueError("seed must be a nonnegative 31-bit integer")
    if temperature and seed is None:
        seed = secrets.randbits(31)
    return float(temperature),float(top_p),seed or 0


def wire_float(value):
    return struct.unpack(">i",struct.pack(">f",value))[0]


def from_wire(value):
    return struct.unpack(">f",struct.pack(">i",value))[0]


def sample(scores, temperature, top_p, rng):
    logits = np.asarray(scores,dtype=np.float64)
    if logits.ndim!=1 or not np.all(np.isfinite(logits)):
        raise ValueError("Expected a finite vocabulary score vector")
    weights = np.exp((logits-logits.max())/temperature)
    order = None
    if top_p < 1:
        order = np.argsort(-logits,kind="stable")
        weights = weights[order]
        cutoff = np.searchsorted(np.cumsum(weights),weights.sum()*top_p,side="left")+1
        weights = weights[:cutoff]
    totals = np.cumsum(weights)
    index = min(int(np.searchsorted(totals,rng.random()*totals[-1],side="right")),len(weights)-1)
    return int(order[index]) if order is not None else index
