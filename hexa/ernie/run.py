"""Distributed driver for ERNIE 5.5 Flash (launch one process per Mac with mlx.launch).

  python -m hexa.ernie.run check --ref ref.json       # tokens / logprobs vs the llama.cpp reference
  python -m hexa.ernie.run bench --ctx 0,8192,32768    # decode and prefill speed
"""
import argparse, glob, json, math, os, sys, time
from pathlib import Path
import numpy as np
import mlx.core as mx

from .layout import filenames, layout, resolve_shards
from .model import slice_tp4
from .st import Checkpoint
from .model import Config, Ernie, Comm, Cache, load_rank, load_shard, load_merged, rms

HF = os.path.expanduser(os.environ.get("ERNIE_CHECKPOINT", "~/models/ERNIE-5.5-Flash-Preview"))
SHARD_ROOT = os.path.expanduser(os.environ.get("ERNIE_SHARD_ROOT", "~/models"))


def source_checkpoint(comm):
    if not (Path(HF) / "model.safetensors.index.json").is_file():
        dest = Path(SHARD_ROOT) / f"ernie55-tp{comm.size}" / f"rank{comm.rank}"
        raise FileNotFoundError(f"Rank {comm.rank} needs prepared weights at {dest} or the source checkpoint at {HF}")
    return Checkpoint(HF)


def say(comm, *a):
    if comm.rank == 0:
        print(*a, flush=True)


def build(chunk_log=True):
    expected = os.environ.get("ERNIE_EXPECT_RANKS")
    g = mx.distributed.init(backend="jaccl", strict=expected is not None)
    comm = Comm(g)
    if expected is not None and comm.size != int(expected):
        raise RuntimeError(f"Expected {expected} distributed ranks, initialized {comm.size}")
    cfgdir = HF if os.path.exists(os.path.join(HF, "config.json")) else os.path.dirname(__file__)
    cfg = Config(cfgdir)
    t = time.time()
    names = filenames(cfg.n_layer)[:-1]
    dirs, donors = resolve_shards(SHARD_ROOT, cfg, comm.rank, comm.size, names)
    if dirs:
        merge = slice_tp4(donors, layout(cfg, comm.rank, comm.size)) if donors else None
        P = load_merged(dirs, cfg, log=None, merge=merge)
    else:
        P = load_rank(source_checkpoint(comm), cfg, comm.rank, comm.size, log=None)
    mx.eval(mx.distributed.all_sum(mx.ones(1), group=g))
    say(comm, f"loaded in {time.time() - t:.0f}s; active memory {mx.get_active_memory() / 1e9:.1f} GB on rank 0")
    return cfg, comm, Ernie(cfg, P, comm)


def prefill(m, cache, toks, chunk, full_logits=False):
    out = None
    for i in range(0, len(toks), chunk):
        out = m.forward(toks[i:i + chunk], cache, full_logits=full_logits and i + chunk >= len(toks))
        mx.eval(out[0])
    return out


def logsoftmax(x):
    x = x - x.max()
    return x - np.log(np.exp(x).sum())


def check(args):
    cfg, comm, m = build()
    ref = json.load(open(args.ref))
    total = agree = 0
    for name, r in ref.items():
        toks = r["tokens"]
        cache = Cache(cfg)
        t = time.time()
        nxt, lg = prefill(m, cache, r["prompt_tokens"], args.chunk, full_logits=True)
        mx.eval(lg)
        say(comm, f"[{name}] prompt {len(r['prompt_tokens'])} tokens, prefill {time.time() - t:.1f}s")
        match = 0
        first_miss = None
        dl = []
        for j, want in enumerate(toks):
            lg = np.array(lg.astype(mx.float32))
            got = int(lg.argmax())
            lp = logsoftmax(lg.astype(np.float64))
            p = r["probs"][j] if r.get("probs") else None
            if p and "top_logprobs" in p:
                for e in p["top_logprobs"]:
                    if e["logprob"] > math.log(0.01):          # tokens with p > 1% (the tail is noise)
                        dl.append(abs(lp[e["id"]] - e["logprob"]))
            if got == want:
                match += 1
            elif first_miss is None:
                top2 = np.sort(lp)[-2:]
                first_miss = (j, got, want, float(lp[want]), float(top2[1] - top2[0]))
            nxt, lg = m.forward([want], cache, full_logits=True)     # teacher-forced on the reference
        total += len(toks)
        agree += match
        say(comm, f"[{name}] teacher-forced argmax match {match}/{len(toks)}; first miss (step, ours, ref, "
                  f"ref logprob, our top1-top2 gap) {first_miss}; |dlogprob| over ref tokens with p>1%: mean {np.mean(dl) if dl else float('nan'):.3f} "
                  f"max {np.max(dl) if dl else float('nan'):.3f}")
        # free-running greedy for the same length
        cache = Cache(cfg)
        nxt, _ = prefill(m, cache, r["prompt_tokens"], args.chunk)
        gen = []
        for _ in range(len(toks)):
            gen.append(int(nxt.item()))
            nxt = m.decode(nxt, cache)                              # the fused decode path
        same = next((i for i, (a, b) in enumerate(zip(gen, toks)) if a != b), len(toks))
        say(comm, f"[{name}] free-running greedy: identical to llama.cpp for the first {same}/{len(toks)} tokens")
    say(comm, f"TOTAL teacher-forced argmax agreement {agree}/{total}")


def decode_speed(m, cfg, comm, ctx, n, chunk):
    cache = Cache(cfg)
    rng = np.random.default_rng(0)
    prompt = rng.integers(1000, 100000, size=max(ctx, 1)).tolist()
    t = time.time()
    nxt, _ = prefill(m, cache, prompt, chunk)
    pf = time.time() - t
    # warm-up, then pipelined greedy decode: the next graph is built while the GPU runs this one
    for _ in range(3):
        nxt = m.decode(nxt, cache)
    mx.eval(nxt)
    t = time.time()
    tok = nxt
    for _ in range(n):
        tok = m.decode(tok, cache)
        mx.async_eval(tok)
    mx.eval(tok)
    dt = time.time() - t
    return pf, len(prompt), n / dt


def bench(args):
    cfg, comm, m = build()
    for ctx in [int(x) for x in args.ctx.split(",")]:
        pf, npr, tps = decode_speed(m, cfg, comm, ctx, args.n, args.chunk)
        say(comm, f"ctx {npr:6d}: prefill {npr / pf:8.1f} tok/s ({pf:.1f}s)   decode {tps:6.2f} tok/s")


def debug(args):
    """Print our top-10 vs llama.cpp's top-10 logprobs for the first steps of one prompt."""
    cfg, comm, m = build()
    if args.f32_head:
        m.P["lm_head"].w = m.P["lm_head"].w.astype(mx.float32)
    r = json.load(open(args.ref))[args.prompt]
    cache = Cache(cfg)
    nxt, lg = prefill(m, cache, r["prompt_tokens"], args.chunk, full_logits=True)
    for j in range(args.steps):
        lp = logsoftmax(np.array(lg.astype(mx.float32)).astype(np.float64))
        ref = r["probs"][j]["top_logprobs"][:10]
        ours = np.argsort(-lp)[:10]
        say(comm, f"step {j}: ref " + " ".join(f"{e['id']}:{e['logprob']:.2f}" for e in ref))
        say(comm, f"step {j}: our " + " ".join(f"{i}:{lp[i]:.2f}" for i in ours))
        say(comm, f"step {j}: our@ref " + " ".join(f"{lp[e['id']]:.2f}" for e in ref))
        nxt, lg = m.forward([r["tokens"][j]], cache, full_logits=True)


def prof(args):
    """Split a decode step into Python graph-build time and GPU time, and time single ops."""
    cfg, comm, m = build()
    cache = Cache(cfg)
    nxt, _ = prefill(m, cache, list(range(1000, 1000 + args.ctx_n)), args.chunk)
    # decode path vs forward path from the same state: same greedy tokens?
    import copy
    c2 = Cache(cfg); c2.pos = cache.pos; c2.layers = [dict(l) for l in cache.layers]
    a, b = nxt, nxt
    agree = 0
    for _ in range(8):
        a, _ = m.forward(a, cache); b = m.decode(b, c2); mx.eval(a, b)
        agree += int(a.item() == b.item())
    say(comm, f"decode() vs forward(): {agree}/8 identical greedy tokens")
    for name, f in (("forward", lambda t, cc: m.forward(t, cc)[0]), ("decode", m.decode)):
        cc = c2 if name == "decode" else cache
        t0 = nxt
        for _ in range(3):
            t0 = f(t0, cc); mx.eval(t0)
        tb = te = 0
        for _ in range(10):
            t = time.perf_counter(); t0 = f(t0, cc); t1 = time.perf_counter()
            mx.eval(t0); t2 = time.perf_counter(); tb += t1 - t; te += t2 - t1
        say(comm, f"{name}: build {tb / 10 * 1e3:.1f} ms  eval {te / 10 * 1e3:.1f} ms per token")
    # chained per-component GPU time on the decode path (state copied so the cache is untouched)
    def chain(name, f, n=30):
        x0 = mx.random.normal((1, cfg.hidden)) * 0.1; mx.eval(x0)
        for _ in range(2):
            t = time.perf_counter(); y = x0
            for _ in range(n): y = y + f(y) * 1e-3
            mx.eval(y); dt = time.perf_counter() - t
        say(comm, f"  {name:30s} {dt / n * 1e6:8.1f} us (chained)")
    p = c2.pos
    LA = next(l for l in m.P["layers"] if not cfg.is_mla(l["i"]) and l["i"] >= 1)
    LB = next(l for l in m.P["layers"] if cfg.is_mla(l["i"]))
    ah, am = p * m.f_hca, p * m.f_mla
    csh = (mx.cos(ah)[None], mx.sin(ah)[None]); csm = (mx.cos(am)[None], mx.sin(am)[None])
    sta = dict(c2.layers[LA["i"]]); stb = dict(c2.layers[LB["i"]])
    chain("hca_decode (p fixed)", lambda x: m.hca_decode(x, LA, sta, p + 1, csh))
    chain("mla_decode (p fixed)", lambda x: m.mla_decode(x, LB, stb, p + 1, csm))
    chain("moe", lambda x: m.moe(x, LA))
    h0 = mx.zeros((4, cfg.hidden)); pc = m.pc0
    chain("mHC boundary (fused)", lambda x: m.hcf(x[0], h0, pc, LA["hc_ffn_fn"], LA["hc_ffn_scale"], LA["hc_ffn_base"], LA["ffn_norm"])[1][None])
    chain("all_sum 4096", lambda x: m.comm.sum(x))
    chain("d_w1 qmv (1536x4096 mxfp8)", lambda x: LA["d_w1"](x)[:, :cfg.hidden // 4].reshape(1, -1).sum(keepdims=True))
    chain("lm_head", lambda x: m.P["lm_head"](x)[:, :1])
    return
    tb = te = 0
    for _ in range(10):
        t = time.perf_counter(); nxt, _ = m.forward(nxt, cache); t1 = time.perf_counter()
        mx.eval(nxt); t2 = time.perf_counter(); tb += t1 - t; te += t2 - t1
    say(comm, f"build {tb / 10 * 1e3:.1f} ms  eval {te / 10 * 1e3:.1f} ms per token")
    L = [l for l in m.P["layers"] if l["i"] >= 1][0]
    x = mx.random.normal((1, cfg.hidden)); mx.eval(x)
    def tm(name, f, n=50):
        for _ in range(3): mx.eval(f())
        t = time.perf_counter()
        for _ in range(n): mx.eval(f())
        say(comm, f"  {name:28s} {(time.perf_counter() - t) / n * 1e6:8.1f} us")
    tm("moe (incl all-reduce)", lambda: m.moe(x, L))
    tm("router", lambda: L["router"](x))
    tm("fc1", lambda: L["fc1"](x))
    lat = L["fc1"](x)[:, None, None, :]
    sel = mx.array([[1, 50, 100, 150, 200, 250, 300, 350, 400, 450]])
    tm("gather_qmm e_gate x10", lambda: mx.gather_qmm(lat, L["e_gate"].w, L["e_gate"].s, rhs_indices=sel, transpose=True, group_size=32, bits=4, mode="mxfp4"))
    tm("shared gate", lambda: L["sh_gate"](x))
    tm("all_sum 6144 f32", lambda: comm.sum(mx.zeros((1, 6144))))
    tm("lm_head", lambda: m.P["lm_head"](x))
    def chain(name, f, n=20):
        # n dependent calls in one graph: per-call GPU time without the host round trip
        h = mx.random.normal((1, cfg.hc, cfg.hidden)); mx.eval(h)
        for k in range(2):
            t = time.perf_counter(); y = h
            for _ in range(n): y = f(y)
            mx.eval(y); dt = time.perf_counter() - t
        say(comm, f"  {name:28s} {dt / n * 1e6:8.1f} us (chained)")
    chain("hc_pre+post", lambda h: m.hc_post(m.hc_pre(h, L["hc_ffn_fn"], L["hc_ffn_scale"], L["hc_ffn_base"])[0], h,
                                             *m.hc_pre(h, L["hc_ffn_fn"], L["hc_ffn_scale"], L["hc_ffn_base"])[1:]))
    chain("moe", lambda h: h + m.moe(h[:, 0], L)[:, None] * 1e-3)
    A = [l for l in m.P["layers"] if not cfg.is_mla(l["i"])][1]
    B = [l for l in m.P["layers"] if cfg.is_mla(l["i"])][0]
    for nm, LL, fn in (("hca attention", A, m.hca), ("mla attention", B, m.mla)):
        st = {}
        m._p0 = 0
        def f(h, LL=LL, fn=fn, st=st):
            m._p0 = 5
            return h + fn(h[:, 0], LL, st, mx.array([5]))[:, None] * 1e-3
        try:
            chain(nm, f, n=10)
        except Exception as e:
            say(comm, nm, "failed", e)
    say(comm, "done")


def load_dr(cfg, comm, m, bidir=True):
    from .spec import Draft
    from .model import load_draft_file, load_draft
    dirs, donors = resolve_shards(SHARD_ROOT, cfg, comm.rank, comm.size, ["draft.safetensors"])
    if dirs:
        paths = [d / "draft.safetensors" for d in dirs]
        merge = slice_tp4(donors, layout(cfg, comm.rank, comm.size)) if donors else None
        D = load_draft_file(paths[0], merge_paths=paths, merge=merge)
    else:
        D = load_draft(source_checkpoint(comm), cfg, comm.rank, comm.size, log=None)
    return Draft(m, D, bidirectional=bidir)


def spec(args):
    from .spec import generate, generate_plain
    cfg, comm, m = build()
    dr = load_dr(cfg, comm, m, bidir=not args.causal_draft)
    ref = json.load(open(args.ref))
    for name in args.prompts.split(","):
        r = ref[name]
        n = args.n
        c1 = Cache(cfg)
        t = time.time(); plain = generate_plain(m, c1, r["prompt_tokens"], n); tp = time.time() - t
        c2 = Cache(cfg)
        st = {}
        t = time.time(); sp = generate(m, dr, c2, r["prompt_tokens"], n, stats=st); ts = time.time() - t
        same = next((i for i, (a, b) in enumerate(zip(sp, plain)) if a != b), len(plain))
        llama = r["tokens"]
        same_ll = next((i for i, (a, b) in enumerate(zip(sp, llama)) if a != b), min(len(sp), len(llama)))
        say(comm, f"[{name}] spec == plain for {same}/{n} tokens; == llama.cpp for first {same_ll}; "
                  f"{st['tokens_per_cycle']:.2f} tokens/verify pass ({st['accepted']} drafts accepted in {st['cycles']} cycles); "
                  f"wall incl. prefill: plain {tp:.1f}s spec {ts:.1f}s")
    # decode speed, prefill excluded
    for ctx in [int(x) for x in args.ctx.split(",")]:
        rng = np.random.default_rng(0)
        r = ref["code"]
        lc = os.path.expanduser("~/ernie-mlx/longctx.json")
        if ctx > 64 and os.path.exists(lc) and str(ctx) in (L_ := json.load(open(lc))):
            prompt = L_[str(ctx)]                  # real code + docs, then the 'long' chat question
        else:
            filler = (r["prompt_tokens"] * (ctx // len(r["prompt_tokens"]) + 1))[:max(ctx - len(r["prompt_tokens"]), 0)]
            prompt = (filler + r["prompt_tokens"]) if ctx > 64 else r["prompt_tokens"]
        from .spec import prefill_spec, GAMMA
        from .model import step, commit
        import hexa.ernie.spec as S
        cache = Cache(cfg)
        tp0 = time.time()
        anchor = prefill_spec(m, dr, cache, prompt)
        tpf = time.time() - tp0
        say(comm, f"prefill {len(prompt)} tokens: {tpf:.1f}s = {len(prompt) / tpf:.0f} tok/s")
        for _ in range(2):                                          # warm-up cycles (lazy prefill work, compiles)
            p = cache.pos; dr._ctx = cache.draft
            d = dr.propose(anchor, p)
            mx.async_eval(d)                                # GPU runs the draft while the CPU builds the verify graph
            out, caps = step(m, mx.concatenate([anchor.reshape(1).astype(mx.int32), d]), cache, capture=True)
            mx.eval(out, d)
            commit(m, cache, 1); dr.append_ctx(cache, caps[:1], p); anchor = out[:1]
        gen = 0; cyc = 0
        tl = []
        t = time.time()
        while gen < args.n:
            tc0 = time.perf_counter()
            p = cache.pos
            dr._ctx = cache.draft
            d = dr.propose(anchor, p)
            mx.async_eval(d)                                # GPU runs the draft while the CPU builds the verify graph
            out, caps = step(m, mx.concatenate([anchor.reshape(1).astype(mx.int32), d]), cache, capture=True)
            tc1 = time.perf_counter()
            mx.eval(out, d)
            tc2 = time.perf_counter()
            tl.append((tc1 - tc0, tc2 - tc1))
            o, dd = np.array(out), np.array(d)
            k = 0
            while k < GAMMA and dd[k] == o[k]:
                k += 1
            commit(m, cache, k + 1); dr.append_ctx(cache, caps[:k + 1], p)
            anchor = out[k:k + 1]; gen += k + 1; cyc += 1
        dt = time.time() - t
        tl = np.array(tl) * 1e3
        say(comm, f"  cycles: build ms {np.round(tl[:, 0], 1).tolist()}")
        say(comm, f"  cycles: eval  ms {np.round(tl[:, 1], 1).tolist()}")
        # split one cycle into draft and verify
        td = tv = 0.0
        for _ in range(5):
            p = cache.pos; dr._ctx = cache.draft
            t0 = time.perf_counter(); d = dr.propose(anchor, p); mx.eval(d); t1 = time.perf_counter()
            out, caps = step(m, mx.concatenate([anchor.reshape(1).astype(mx.int32), d]), cache, capture=True); mx.eval(out, caps)
            t2 = time.perf_counter()
            commit(m, cache, 1); dr.append_ctx(cache, caps[:1], p); anchor = out[:1]
            td += t1 - t0; tv += t2 - t1
        t0 = time.perf_counter()
        for _ in range(5):
            out, _ = step(m, anchor, cache); mx.eval(out); commit(m, cache, 1); anchor = out
        t1s = (time.perf_counter() - t0) / 5
        say(comm, f"  per cycle: draft {td / 5 * 1e3:.1f} ms, verify(8 rows) {tv / 5 * 1e3:.1f} ms; 1-row step {t1s * 1e3:.1f} ms")
        say(comm, f"spec decode ctx {len(prompt):6d}: {gen / dt:6.2f} tok/s ({gen / cyc:.2f} tokens/pass, {dt / cyc * 1e3:.1f} ms/pass)")


def prof8(args):
    """Chained per-component times for 1 vs 8 rows on the step() path."""
    from .model import hca_step, mla_step, _rope_cs, _ensure_step_state
    cfg, comm, m = build()
    cache = Cache(cfg)
    prefill(m, cache, list(range(1000, 1300)), 256)
    LA = next(l for l in m.P["layers"] if not cfg.is_mla(l["i"]) and l["i"] >= 1)
    LB = next(l for l in m.P["layers"] if cfg.is_mla(l["i"]))
    m._masks = {}
    xs = mx.ones((1, 4096)); mx.eval(xs)
    for name, f in (("all_sum alone", lambda y: m.comm.sum(y) * 0.25), ("all_sum + 2 ops", lambda y: y + m.comm.sum(y) * 1e-3)):
        for _ in range(2):
            t = time.perf_counter(); y = xs
            for _ in range(100): y = f(y)
            mx.eval(y); dt = time.perf_counter() - t
        say(comm, f"  {name:22s} {dt / 100 * 1e6:8.1f} us")
    for T in (1, 8):
        pos = mx.array(np.arange(cache.pos, cache.pos + T, dtype=np.int32))
        csh, csm = _rope_cs(pos, m.f_hca), _rope_cs(pos, m.f_mla)
        sta, stb = dict(cache.layers[LA["i"]]), dict(cache.layers[LB["i"]])
        _ensure_step_state(m, sta, LA, cache.pos); _ensure_step_state(m, stb, LB, cache.pos)
        def chain(name, f, n=20):
            x0 = mx.random.normal((T, cfg.hidden)) * 0.1; mx.eval(x0)
            for _ in range(2):
                t = time.perf_counter(); y = x0
                for _ in range(n): y = y + f(y) * 1e-3
                mx.eval(y); dt = time.perf_counter() - t
            say(comm, f"  T={T} {name:22s} {dt / n * 1e6:8.1f} us")
        chain("hca_step", lambda x: hca_step(m, x, LA, dict(sta), cache.pos, csh))
        chain("mla_step", lambda x: mla_step(m, x, LB, dict(stb), cache.pos, csm))
        from .model import moe_c as _mc
        chain("moe (compiled)", lambda x: _mc(m, LA)(x))
        chain("all_sum x", lambda x: m.comm.sum(x))
        moe_c = mx.compile(lambda x: m.moe(x, LA))
        h0 = mx.zeros((T, 4, cfg.hidden)); pc = mx.broadcast_to(m.pc0, (T, 20))
        chain("mHC boundary", lambda x: m.hcf(x, h0, pc, LA["hc_ffn_fn"], LA["hc_ffn_scale"], LA["hc_ffn_base"], LA["ffn_norm"])[1])
        chain("lm_head", lambda x: m.P["lm_head"](x)[:, :cfg.hidden])


def profpf(args):
    """Prefill (forward) per-component time for one 512-row chunk at a given context."""
    cfg, comm, m = build()
    cache = Cache(cfg)
    toks = json.load(open(os.path.expanduser("~/ernie-mlx/longctx.json")))[str(args.ctx_n)] if args.ctx_n > 1000 else list(range(1000, 1000 + args.ctx_n))
    t = time.time()
    TT = args.chunk
    prefill(m, cache, toks[:-TT], TT)
    say(comm, f"prefill {len(toks) - TT}: {time.time() - t:.1f}s")
    x = mx.random.normal((TT, cfg.hidden)) * 0.1; mx.eval(x)
    LA = next(l for l in m.P["layers"] if not cfg.is_mla(l["i"]) and l["i"] >= 1)
    LB = next(l for l in m.P["layers"] if cfg.is_mla(l["i"]))
    pos = mx.array(np.arange(cache.pos, cache.pos + TT))
    m._p0 = cache.pos
    def tm(name, f, n=3):
        mx.eval(f())
        t = time.perf_counter()
        for _ in range(n): mx.eval(f())
        say(comm, f"  {name:20s} {(time.perf_counter() - t) / n * 1e3:8.1f} ms")
    h = mx.broadcast_to(x[:, None], (TT, 4, cfg.hidden))
    tm("hc_post", lambda: m.hc_post(x, h, mx.ones((TT, 4)), mx.ones((TT, 4, 4))))
    tm("router", lambda: LA["router"](x))
    tm("fc1", lambda: LA["fc1"](x))
    tm("dense rms", lambda: rms(x, LA["ffn_norm"], cfg.eps))
    tm("hc_pre", lambda: m.hc_pre(h, LA["hc_attn_fn"], LA["hc_attn_scale"], LA["hc_attn_base"])[0])
    tm("hca", lambda: m.hca(x, LA, dict(cache.layers[LA["i"]]), pos))
    tm("mla", lambda: m.mla(x, LB, {k: v for k, v in cache.layers[LB["i"]].items()}, pos))
    tm("moe", lambda: m.moe(x, LA))
    tm("all_sum Tx4096", lambda: m.comm.sum(x))
    tm("all_sum Tx6144", lambda: m.comm.sum(mx.concatenate([x, x[:, :2048]], -1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--ref", default=os.path.expanduser("~/ernie-mlx/refout/ref.json"))
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--ctx", default="16")
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--prompt", default="raw")
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--f32-head", action="store_true")
    ap.add_argument("--ctx-n", type=int, default=64)
    ap.add_argument("--prompts", default="code,sky")
    ap.add_argument("--causal-draft", action="store_true")
    a = ap.parse_args()
    {"check": check, "bench": bench, "debug": debug, "prof": prof, "spec": spec, "prof8": prof8, "profpf": profpf}[a.cmd](a)


if __name__ == "__main__":
    main()
