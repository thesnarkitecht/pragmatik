"""DSpark speculative decoding for ERNIE 5.5 Flash (greedy; output identical to plain greedy decoding).

Each cycle:
  1. draft: the block [anchor, mask x 6] at positions p..p+6 runs through the 3 draft stages, which
     attend to their own block rows and to a window of the last 128 context rows (built from the
     trunk's layer 40-42 outputs); mHC head + the trunk's lm_head + MultiMax give base logits, and the
     Markov head walks them greedily: d_j = argmax(base_j + W2 W1[d_{j-1}]), d_0 = anchor.
  2. verify: the trunk runs [anchor, d_1..d_7] in one pass (8 rows), returning its own argmax per row.
  3. accept the longest prefix where d_{j+1} == target_j, plus the target's next token (the bonus).
     Only the accepted rows are committed to the trunk cache and the draft context.
"""
import math
import time

import mlx.core as mx
import numpy as np

from .draft_head import local_candidate, winning_token
from .prompt_lookup import PromptLookup
from .model import F32, NEG, Lin, rms, step, commit, _rope_cs, moe_c

MASK_ID = 1024        # dspark_noise_token_id: the mask token of the draft block
GAMMA = 7             # dspark_block_size


class Draft:
    def __init__(self, m, D, bidirectional=True):
        self.m, self.D = m, D
        self.ane_enabled = False
        self.ane_failed = False
        self.ane_blocks = 0
        self.ane_projection = None
        self.bidir = bidirectional
        self.W = 128
        for L in D["stages"]:
            prep_layer(m, L)

    # --- context rows from the trunk's captured hidden states
    def append_ctx(self, cache, caps, p0):
        m, D, c = self.m, self.D, self.m.cfg
        n = caps.shape[0]
        x = None
        if self.ane_enabled and not self.ane_failed and n <= 64:
            try:
                if self.ane_projection is None:
                    from .ane_draft import DraftProjection
                    self.ane_projection = DraftProjection(D["feat_proj"])
                x = self.ane_projection(caps)
                self.ane_blocks += 1
            except (ImportError, OSError, RuntimeError, ValueError) as error:
                print(f"ERNIE ANE draft fallback on rank {m.comm.rank}: {error}", flush=True)
                self.ane_failed = True
        if x is None:
            x = D["feat_proj"](caps)
        x = rms(x, D["feat_norm"], c.eps)
        pos = mx.array(np.arange(p0, p0 + n, dtype=np.int32))
        cs = _rope_cs(pos, m.f_hca)
        ctx = cache.draft if hasattr(cache, "draft") else [None] * len(D["stages"])
        for s, L in enumerate(D["stages"]):
            kv = m._rope_tail(m._rms(L["wkv"](x), L["kv_norm"], mx.array(c.eps, F32)), *cs)
            ctx[s] = kv if ctx[s] is None else mx.concatenate([ctx[s], kv])[-self.W:]
        cache.draft = ctx

    def attention(self, x, L, ctx, cs):
        from .model import _hca_fns
        m, c = self.m, self.m.cfg
        T = x.shape[0]
        f = _hca_fns(m, L)
        qr, kv, q, gate = f[0](x, cs[0], cs[1])
        keys = mx.concatenate([ctx, kv]) if ctx is not None else kv
        mask = None
        if not self.bidir:
            nc = keys.shape[0] - T
            mk = np.zeros((T, keys.shape[0]), np.float32)
            mk[:, nc:] = np.where(np.arange(T)[None, :] <= np.arange(T)[:, None], 0.0, NEG)
            mask = mx.array(mk)[None, None]
        o = mx.fast.scaled_dot_product_attention(q.transpose(1, 0, 2)[None], keys[None, None], keys[None, None],
                                                 scale=1.0 / math.sqrt(c.head_dim), sinks=L["sinks"], mask=mask)
        o, lat = f[1](o, cs[0], cs[1])
        return m.comm.sum(f[2](o, m.comm.sum(lat), gate))

    def propose_block(self, cache, anchor, generated, lookup):
        copied = lookup.propose(generated)
        if copied is None:
            self._ctx = cache.draft
            drafts = self.propose(anchor, cache.pos)
            mx.async_eval(drafts)  # overlap the draft with verifier graph construction
            return drafts
        return mx.array(copied, dtype=mx.int32)

    def propose(self, anchor, p):
        """anchor: mx int32 [1] (may be lazy). Returns the 7 drafted tokens as an mx int32 array [7]."""
        m, D, c, P, hk = self.m, self.D, self.m.cfg, self.m.P, self.m.hcf
        ids = mx.concatenate([anchor.reshape(1).astype(mx.int32), mx.full((GAMMA - 1,), MASK_ID, mx.int32)])
        pos = mx.array(np.arange(p, p + GAMMA, dtype=np.int32))
        cs = _rope_cs(pos, m.f_hca)
        x = P["embed"][ids].astype(F32)
        h = mx.zeros((GAMMA, c.hc, c.hidden), F32)
        pc = mx.broadcast_to(m.pc0, (GAMMA, 20))
        for s, L in enumerate(D["stages"]):
            h, xn, pc = hk(x, h, pc, L["hc_attn_fn"], L["hc_attn_scale"], L["hc_attn_base"], L["attn_norm"])
            x = self.attention(xn, L, None if not hasattr(self, "_ctx") else self._ctx[s], cs)
            h, xn, pc = hk(x, h, pc, L["hc_ffn_fn"], L["hc_ffn_scale"], L["hc_ffn_base"], L["ffn_norm"])
            x = moe_c(m, L)(xn)
        _, y, _ = hk(x, h, pc, D["hc_head_fn"], D["hc_head_scale"], D["hc_head_base"], D["norm"], head=True)
        lg = P["lm_head"](y)                                          # [7, V/N]
        r, t = P["mm_ranges"], P["mm_ts"]
        base = (lg + t[0] * mx.maximum(r[0] - lg, 0) + t[1] * mx.maximum(lg - r[1], 0)
                + t[2] * mx.maximum(r[2] - lg, 0) ** 2 + t[3] * mx.maximum(lg - r[3], 0) ** 2)
        prev = anchor.reshape(1).astype(mx.int32)
        out = []
        for j in range(GAMMA):
            e = D["mk_w1T"][prev]                                     # [1, 256]
            cand = local_candidate(base[j], (e @ D["mk_w2"].T)[0], m.vocab_off)
            prev = winning_token(m.comm.gather(cand))
            out.append(prev)
        return mx.concatenate(out)


def prep_layer(m, L):
    def cat(*lins):
        return Lin(mx.concatenate([l.w for l in lins]), mx.concatenate([l.s for l in lins]), lins[0].mode, lins[0].bits)
    if "d_w1" not in L:
        L["d_w1"] = cat(L["wq_a"], L["wkv"])
        L["d_w2"] = cat(L["wq_b"], L["wgate"])
        wa = L["wo_a"]
        L["d_wo_a"] = (wa.w.reshape(m.G, m.cfg.o_lora, -1), wa.s.reshape(m.G, m.cfg.o_lora, -1))
        L["d_latent_shared"] = cat(L["fc1"], L["sh_gate"], L["sh_up"])
        if "e_gate" in L:
            g, u = L.pop("e_gate"), L.pop("e_up")
            L["e_gu"] = Lin(mx.concatenate([g.w, u.w], 1), mx.concatenate([g.s, u.s], 1), "mxfp4", 4)
        mx.eval([a for k, v in L.items() if k.startswith(("d_", "e_gu")) for a in (v.arrays() if isinstance(v, Lin) else v)])


def prefill_spec(m, dr, cache, prompt, chunk=512):
    """Prefill; the last <=128 prompt rows go through step() with capture to seed the draft context.
    Returns the first generated token (mx int32 [1])."""
    tail = min(len(prompt), dr.W)
    head = prompt[:len(prompt) - tail]
    if head and cache.pos:
        # A restored serving snapshot uses the verifier's sliding buffer. Bulk
        # prefill needs precisely the committed raw window in chronological order.
        for state in cache.layers:
            if "rawbuf" in state:
                end = cache.pos - state.pop("rawbase", 0)
                begin = max(0, end - (m.cfg.window - 1))
                state["raw"] = state.pop("rawbuf")[begin:end]
    for i in range(0, len(head), chunk):
        mx.eval(m.forward(head[i:i + chunk], cache)[0])
    nxt = None
    for i in range(0, tail, 64):
        part = prompt[len(head) + i:len(head) + min(i + 64, tail)]
        p0 = cache.pos
        out, caps = step(m, part, cache, capture=True)
        commit(m, cache, len(part))
        dr.append_ctx(cache, caps, p0)
        nxt = out[-1:]
    mx.eval(nxt)
    return nxt


def generate(m, dr, cache, prompt, n_new, stats=None):
    """Greedy speculative generation. Returns the generated token ids (python list)."""
    anchor = prefill_spec(m, dr, cache, prompt)
    gen = [int(anchor.item())]
    lookup = PromptLookup(prompt, GAMMA)
    cycles = accepted = 0
    while len(gen) < n_new:
        p = cache.pos
        drafts = dr.propose_block(cache, anchor, gen, lookup)
        ver_in = mx.concatenate([anchor.reshape(1).astype(mx.int32), drafts])
        out, caps = step(m, ver_in, cache, capture=True)              # target argmax per row [8]
        mx.eval(out, drafts)
        o, d = np.array(out), np.array(drafts)
        if stats is not None and cycles < 4 and m.comm.rank == 0:
            print(f"cycle {cycles}: anchor {gen[-1]} drafts {d.tolist()} target {o.tolist()}", flush=True)
        n_acc = 0
        while n_acc < GAMMA and d[n_acc] == o[n_acc]:
            n_acc += 1
        commit(m, cache, n_acc + 1)
        dr.append_ctx(cache, caps[:n_acc + 1], p)
        gen.extend(int(t) for t in d[:n_acc])
        gen.append(int(o[n_acc]))
        anchor = out[n_acc:n_acc + 1]
        cycles += 1
        accepted += n_acc
    if stats is not None:
        stats.update(cycles=cycles, accepted=accepted, tokens_per_cycle=(len(gen) - 1) / max(cycles, 1))
    return gen[:n_new]


def generate_plain(m, cache, prompt, n_new):
    """Greedy reference with the same step()/commit() path, one token per pass."""
    from .model import step as _step
    for i in range(0, len(prompt), 512):
        part = prompt[i:i + 512]
        if i + 512 >= len(prompt):
            break
        mx.eval(m.forward(part, cache)[0])
    rest = prompt[i:]
    for j in range(0, len(rest), 64):
        out, _ = _step(m, rest[j:j + 64], cache)
        commit(m, cache, len(rest[j:j + 64]))
    tok = out[-1:]
    gen = []
    for _ in range(n_new):
        gen.append(tok)
        tok, _ = _step(m, tok, cache)
        commit(m, cache, 1)
    mx.eval(gen)
    return [int(t.item()) for t in gen]
