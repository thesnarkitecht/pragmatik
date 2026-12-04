"""ERNIE 5.5 Flash (Ernie5_5_MoeForCausalLM) in MLX, tensor parallel over `size` ranks.

Ported from SGLang (models_ernie55.py, DeepSeek-V4 MQALayer) and the llama.cpp port
(src/models/ernie5-5.cpp, deepseek4.cpp), which is the numerical reference here.

Layer: mHC pre (4 streams) -> RMSNorm -> attention -> mHC post -> mHC pre -> RMSNorm -> FFN -> mHC post.
  HCA layers (compress ratio 128): MQA, head 512 (K = V), window of 128 raw tokens plus one
    compressed entry per finished 128-token block; YaRN RoPE (theta 160000) on the last 64 dims,
    sinks, inverse RoPE on the output, VHA head mix, grouped low-rank output (wo_a) with a sigmoid
    gate, wo_b.
  MLA layers (ratio -2): absorbed MLA (576-wide latent K, 512 V), plain RoPE theta 8e6, sinks,
    a DSA indexer past top_k + window keys, VHA head mix, sigmoid gate, o_proj.
  FFN: layer 0 dense SiTU MLP; then latent MoE (fc1 -> 10 of 512 MXFP4 experts in a 2048 space ->
    RMSNorm -> fc2) plus a shared SiTU expert. Two sigmoid routers summed.
Logits: mHC head -> RMSNorm -> lm_head -> MultiMax.

Sharding (rank r of N): whole HCA output groups with their attention heads, expert and shared-expert
intermediate columns, dense FFN columns, vocabulary rows. Everything else is replicated.
All-reduces per layer: VHA latent, attention output, FFN output (routed latent + shared fused).
"""
import json
import math
import os

import mlx.core as mx
import numpy as np

from .layout import layout
from .routing import combine_experts, expert_routes
from hexa.plan import split_units

F32 = mx.float32
BF16 = mx.bfloat16


# ----------------------------------------------------------------------------- config

class Config:
    def __init__(self, path):
        c = json.load(open(os.path.join(path, "config.json")))
        self.raw = c
        self.n_layer = c["num_hidden_layers"]
        self.hidden = c["hidden_size"]
        self.vocab = c["vocab_size"]
        self.eps = c["rms_norm_eps"]
        self.hc = c["hc_mult"]
        self.hc_eps = c["hc_eps"]
        self.sinkhorn = c["hc_sinkhorn_iters"]
        self.ratios = c["compress_ratios"]
        self.n_head = c["num_attention_heads"]
        self.head_dim = c["head_dim"]                 # HCA head (K = V)
        self.rope_dim = c["qk_rope_head_dim"]
        self.q_lora = c["q_lora_rank"]
        self.o_groups = c["o_groups"]
        self.o_lora = c["o_lora_rank"]
        self.window = c["sliding_window"]
        self.comp_theta = c["compress_rope_theta"]
        self.theta = c["rope_theta"]
        rs = c["rope_scaling"]
        self.yarn_factor = rs["factor"]
        self.yarn_orig = rs["original_max_position_embeddings"]
        self.yarn_beta_fast = rs["beta_fast"]
        self.yarn_beta_slow = rs["beta_slow"]
        self.mla_nope = c["hybrid_mla_qk_nope_head_dim"]
        self.mla_v = c["hybrid_mla_v_head_dim"]
        self.kv_lora = c["hybrid_mla_kv_lora_rank"]
        self.idx_heads = c["index_n_heads"]
        self.idx_dim = c["index_head_dim"]
        self.idx_topk = c["index_topk"]
        self.n_expert = c["n_routed_experts"]
        self.top_k = c["num_experts_per_tok"]
        self.moe_ff = c["moe_intermediate_size"]
        self.latent = c["moe_latent_size"]
        self.dense_ff = c["intermediate_size"]
        self.n_dense = c["first_k_dense_replace"]
        self.situ_beta = c["activation_situ_beta"]
        self.situ_lb = c["activation_situ_linear_beta"]

    def is_mla(self, i):
        return self.ratios[i] <= 0


# ----------------------------------------------------------------------------- weights

_G8 = None


def _g8():
    global _G8
    if _G8 is None:
        from .kernels import Gemv8
        _G8 = Gemv8()
    return _G8


class Lin:
    """y = x @ W.T for an mxfp8 / mxfp4 / bf16 / f32 weight. 2..8 rows of x go through the simdgroup-MMA
    kernels (MLX's tiled path costs ~3x a single row there); 1 row and >8 rows use MLX."""
    __slots__ = ("w", "s", "mode", "bits", "out", "inp")

    def __init__(self, w, s=None, mode=None, bits=None):
        self.w, self.s, self.mode, self.bits = w, s, mode, bits
        self.out = w.shape[-2]
        self.inp = w.shape[-1] * (32 // bits) if mode else w.shape[-1]

    def __call__(self, x):
        M = x.shape[0] if x.ndim == 2 else 0
        if 2 <= M <= 8 and self.w.shape[0] % 8 == 0 and x.dtype == F32:
            if self.mode == "mxfp8" and self.w.ndim == 2:
                return _g8().mxfp8(x, self.w, self.s)
            if self.mode is None and self.w.dtype == BF16 and self.w.ndim == 2:
                return _g8().bf16(x, self.w)
        if self.mode is None:
            if self.w.dtype == BF16:
                return (x.astype(BF16) @ self.w.T).astype(F32)
            return x @ self.w.T
        return mx.quantized_matmul(x, self.w, self.s, transpose=True, group_size=32,
                                   bits=self.bits, mode=self.mode)

    def arrays(self):
        return [a for a in (self.w, self.s) if a is not None]


def _bf16(a):
    return mx.array(np.ascontiguousarray(a)).view(BF16)


def _arr(a):
    return mx.array(np.ascontiguousarray(a))


def fp8_lin(ck, name, rows=None, cols=None):
    """Checkpoint FP8 (e4m3, 128x128 power-of-two block scales) -> lossless mxfp8."""
    w = ck.get(name + ".weight") if name + ".weight" in ck else ck.get(name)
    sname = name + ".weight_scale_inv" if name + ".weight_scale_inv" in ck else name + "_scale_inv"
    s = np.asarray(ck.get(sname))
    r0, r1 = rows or (0, w.shape[0])
    c0, c1 = cols or (0, w.shape[1])
    if not (0 <= r0 < r1 <= w.shape[0] and 0 <= c0 < c1 <= w.shape[1] and c0 % 32 == c1 % 32 == 0):
        raise ValueError(f"{name}: invalid FP8 slice rows={rows}, cols={cols}, shape={w.shape}")
    w = np.ascontiguousarray(w[r0:r1, c0:c1])
    e = np.log2(s).astype(np.int32) + 127
    e = np.repeat(np.repeat(e, 128, 0), 4, 1)[r0:r1, c0 // 32:c1 // 32].astype(np.uint8)
    return Lin(_arr(w.view(np.uint32)), _arr(e), "mxfp8", 8)


def bf16_lin(ck, name, rows=None):
    w = ck.get(name)
    if rows:
        w = w[rows[0]:rows[1]]
    return Lin(_bf16(w))


def f32(ck, name):
    a = np.asarray(ck.get(name))
    if a.dtype == np.uint16:
        a = (a.astype(np.uint32) << 16).view(np.float32)
    return mx.array(a.astype(np.float32))


def load_draft(ck, cfg, rank, size, log=print):
    """The DSpark draft bundled under model.mtp.*: 3 HCA-style stages without a compressor (all MoE),
    the target-hidden projection, its own mHC head and norm, and the Markov head (w2 split by vocab)."""
    D = {}
    m = "model.mtp."
    D["feat_proj"] = fp8_lin(ck, m + "feature_projection")
    D["feat_norm"] = f32(ck, m + "feature_norm.weight")
    D["norm"] = f32(ck, m + "norm.weight")
    D["hc_head_fn"] = f32(ck, m + "mhc_contract.hc_head_fn")
    D["hc_head_base"] = f32(ck, m + "mhc_contract.hc_head_base")
    D["hc_head_scale"] = f32(ck, m + "mhc_contract.hc_head_scale")
    v0, v1 = layout(cfg, rank, size).vocab
    D["mk_w1T"] = _bf16(np.ascontiguousarray(np.asarray(ck.get(m + "markov_head.markov_w1.weight")).T))  # [V, 256]
    D["mk_w2"] = _bf16(ck.get(m + "markov_head.markov_w2.weight")[v0:v1])          # [V/N, 256]
    stages = []
    for sidx in range(len(cfg.raw["dspark_target_layer_ids"])):
        stages.append(load_rank(ck, cfg, rank, size, layers=[sidx], log=None, prefix=f"{m}{sidx}.", draft=True)["layers"][0])
    D["stages"] = stages
    mx.eval([v for v in D.values() if isinstance(v, mx.array)] + [D["feat_proj"].w, D["feat_proj"].s])
    if log:
        log(f"rank {rank}: draft loaded")
    return D


def load_rank(ck, cfg, rank, size, layers=None, log=print, prefix=None, draft=False, include_globals=True):
    """All weights rank `rank` of `size` needs, as MLX arrays (sliced from the HF checkpoint)."""
    part = layout(cfg, rank, size)
    h0, h1 = part.heads
    g0, g1 = part.groups
    H = h1 - h0
    hd, ol = cfg.head_dim, cfg.o_lora
    f0, f1 = part.expert
    P = {}
    if not draft and include_globals:
        P["embed"] = _bf16(ck.get("model.embed_tokens.weight"))
        P["lm_head"] = bf16_lin(ck, "lm_head.weight", part.vocab)
        P["norm"] = f32(ck, "model.norm.weight")
        P["hc_head_fn"] = f32(ck, "model.mhc_contract.hc_head_fn")          # [hc*hidden, hc]
        P["hc_head_base"] = f32(ck, "model.mhc_contract.hc_head_base")
        P["hc_head_scale"] = f32(ck, "model.mhc_contract.hc_head_scale")
        P["mm_ranges"] = f32(ck, "model.lm_head.multimax_ranges")
        P["mm_ts"] = f32(ck, "model.lm_head.multimax_ts")
    P["layers"] = []
    for i in (layers if layers is not None else range(cfg.n_layer)):
        p = prefix or f"model.layers.{i}."
        L = {"i": i}
        for kind, path in (("attn", "self_attention_hyper_connection"), ("ffn", "mlp_hyper_connection")):
            L[f"hc_{kind}_fn"] = f32(ck, p + path + ".mapping_proj.weight")   # [hc*hidden, 24]
            L[f"hc_{kind}_base"] = f32(ck, p + path + ".bias")
            L[f"hc_{kind}_scale"] = mx.concatenate([f32(ck, p + path + "." + a).reshape(1)
                                                    for a in ("alpha_pre", "alpha_post", "alpha_res")])
        L["attn_norm"] = f32(ck, p + "input_layernorm.weight")
        L["ffn_norm"] = f32(ck, p + "post_attention_layernorm.weight")
        a = p + "self_attn."
        hs = slice(h0, h1)
        L["vha_U"] = f32(ck, a + "vha_postmix_U")[hs]
        L["vha_V"] = f32(ck, a + "vha_postmix_V")[hs]
        if draft or not cfg.is_mla(i):
            L["wq_a"] = fp8_lin(ck, a + "linear_q_down_proj")
            L["q_norm"] = f32(ck, a + "q_layernorm.weight")
            L["wq_b"] = fp8_lin(ck, a + "linear_q_up_proj", (h0 * hd, h1 * hd))
            L["wgate"] = fp8_lin(ck, a + "gate_proj", (g0 * ol, g1 * ol))
            L["wkv"] = fp8_lin(ck, a + "linear_kv_proj")
            L["kv_norm"] = f32(ck, a + "kv_layernorm.weight")
            L["wo_a"] = fp8_lin(ck, a + "linear_o_group_proj", (g0 * ol, g1 * ol))
            L["wo_b"] = fp8_lin(ck, a + "o_proj", cols=(g0 * ol, g1 * ol))
            L["sinks"] = f32(ck, a + "core_attention.attn_sink")[hs]
            c = a + "core_attention.compressor."
            if draft:
                pass
            else:
              L["c_wkv"] = bf16_lin(ck, c + "linear_wkv.weight")
              L["c_wgate"] = bf16_lin(ck, c + "linear_wgate.weight")
              L["c_ape"] = f32(ck, c + "ape")                                 # [128, 512]
              L["c_norm"] = f32(ck, c + "norm.weight")
        else:
            qk = cfg.mla_nope + cfg.rope_dim
            L["wq_a"] = fp8_lin(ck, a + "q_a_proj")
            L["q_norm"] = f32(ck, a + "q_a_layernorm.weight")
            L["wq_b"] = fp8_lin(ck, a + "q_b_proj", (h0 * qk, h1 * qk))
            L["wgate"] = fp8_lin(ck, a + "gate_proj", (h0 * cfg.mla_v, h1 * cfg.mla_v))
            L["wkv_a"] = fp8_lin(ck, a + "kv_a_proj_with_mqa")
            L["kv_norm"] = f32(ck, a + "kv_a_layernorm.weight")
            # kv_b [n_head * (nope + v), kv_lora] -> absorbed per-head k_b [H, nope, lora], v_b [H, v, lora]
            kvb = fp8_lin(ck, a + "kv_b_proj", (h0 * (cfg.mla_nope + cfg.mla_v),
                                               h1 * (cfg.mla_nope + cfg.mla_v)))
            kvb = mx.dequantize(kvb.w, kvb.s, group_size=32, bits=8, mode="mxfp8").astype(F32)
            kvb = kvb.reshape(H, cfg.mla_nope + cfg.mla_v, cfg.kv_lora)
            L["k_b"] = kvb[:, :cfg.mla_nope]                                 # [H, nope, lora]
            L["v_b"] = kvb[:, cfg.mla_nope:]                                 # [H, v, lora]
            L["wo"] = fp8_lin(ck, a + "o_proj", cols=(h0 * cfg.mla_v, h1 * cfg.mla_v))
            L["sinks"] = f32(ck, a + "core_attention.softmax_offset")[hs]
            x = a + "core_attention.indexer."
            L["i_wq_b"] = fp8_lin(ck, x + "wq_b")
            L["i_wk"] = bf16_lin(ck, x + "wk.weight")
            L["i_k_norm"] = f32(ck, x + "k_norm.weight")
            L["i_k_norm_b"] = f32(ck, x + "k_norm.bias")
            L["i_proj"] = bf16_lin(ck, x + "weights_proj.weight")
        if i < cfg.n_dense and not draft:
            m = p + "mlp."
            L["gate"] = fp8_lin(ck, m + "gate_proj", part.dense)
            L["up"] = fp8_lin(ck, m + "up_proj", part.dense)
            L["down"] = fp8_lin(ck, m + "down_proj", cols=part.dense)
        else:
            m = p + "block_sparse_moe."
            L["router"] = Lin(mx.concatenate([_bf16(ck.get(m + "gate.weight")),
                                              _bf16(ck.get(m + "gate.weight_1"))]))   # [2E, hidden]
            L["e_bias"] = f32(ck, m + "e_score_correction_bias")
            L["e_scale"] = f32(ck, m + "gate.routed_scaling_factor_param")
            L["fc1"] = fp8_lin(ck, m + "fc1_latent_proj")
            L["fc2"] = fp8_lin(ck, m + "fc2_latent_proj")
            L["latent_norm"] = f32(ck, m + "latent_norm.weight")
            L["sh_gate"] = fp8_lin(ck, m + "shared_experts.w1", part.expert)
            L["sh_up"] = fp8_lin(ck, m + "shared_experts.w3", part.expert)
            L["sh_down"] = fp8_lin(ck, m + "shared_experts.w2", cols=part.expert)
            E = cfg.n_expert
            for w, key, rows in (("w1", "e_gate", True), ("w3", "e_up", True), ("w2", "e_down", False)):
                W = []
                S = []
                for e in range(E):
                    n = f"{m}experts.{e}.{w}.weight"
                    wq, sc = ck.get(n), ck.get(n + "_scale_inv")
                    if rows:     # [ff, latent/2] -> rows of this rank
                        W.append(wq[f0:f1]); S.append(sc[f0:f1])
                    else:        # [latent, ff/2] -> columns of this rank
                        W.append(wq[:, f0 // 2:f1 // 2])
                        S.append(sc[:, f0 // 32:f1 // 32])
                W = np.ascontiguousarray(np.stack(W))
                L[key] = Lin(_arr(W.view(np.uint32)), _arr(np.stack(S)), "mxfp4", 4)
        P["layers"].append(L)
        mx.eval([v for v in L.values() if isinstance(v, mx.array)] +
                [a for v in L.values() if isinstance(v, Lin) for a in v.arrays()])
        if log:
            log(f"rank {rank}: layer {i} loaded")
    return P


# ----------------------------------------------------------------------------- math helpers

def rms(x, w=None, eps=1e-6):
    y = x * mx.rsqrt(mx.mean(x * x, axis=-1, keepdims=True) + eps)
    return y * w if w is not None else y


def situ(g, u, beta, lb):
    a = beta * mx.tanh(g / beta) * mx.sigmoid(g)
    return a * (lb * mx.tanh(u / lb))


def _yarn_corr_dim(n_dims, n_ctx, n_rot, base):
    return n_dims * math.log(n_ctx / (n_rot * 2 * math.pi)) / (2 * math.log(base))


def rope_freqs(n_dims, base, yarn=None):
    """Per-pair angular frequency (ggml rope_yarn with mscale folded to 1, as dsv4_rope_attn_factor does)."""
    i = np.arange(n_dims // 2, dtype=np.float64)
    extrap = base ** (-2 * i / n_dims)
    if yarn is None:
        return extrap.astype(np.float32)
    fs, n_ctx, bf, bs = yarn
    low = max(0, math.floor(_yarn_corr_dim(n_dims, n_ctx, bf, base)))
    high = min(n_dims - 1, math.ceil(_yarn_corr_dim(n_dims, n_ctx, bs, base)))
    y = (i - low) / max(0.001, high - low)
    ramp = 1 - np.clip(y, 0, 1)          # ext_factor = 1
    interp = fs * extrap
    return (interp * (1 - ramp) + extrap * ramp).astype(np.float32)


def rope(x, pos, freqs, neox=False, inverse=False):
    """Rotate the last dim of x (len 2*len(freqs)) at positions pos [T] (x: [..., T, D])."""
    ang = pos.astype(F32)[:, None] * freqs[None, :]          # [T, D/2]
    c, s = mx.cos(ang), mx.sin(ang)
    if inverse:
        s = -s
    if neox:
        h = x.shape[-1] // 2
        a, b = x[..., :h], x[..., h:]
        return mx.concatenate([a * c - b * s, a * s + b * c], axis=-1)
    xr = x.reshape(*x.shape[:-1], -1, 2)
    a, b = xr[..., 0], xr[..., 1]
    return mx.stack([a * c - b * s, a * s + b * c], axis=-1).reshape(x.shape)


def attend(q, k, v, mask, sinks, scale):
    """q [H, T, D], k [N, D], v [N, Dv], mask [T, N] additive (or None), sinks [H] -> [H, T, Dv]."""
    s = (q @ k.T) * scale                                    # [H, T, N]
    if mask is not None:
        s = s + mask
    snk = mx.broadcast_to(sinks[:, None, None], (s.shape[0], s.shape[1], 1))
    m = mx.maximum(mx.max(s, axis=-1, keepdims=True), snk)
    e = mx.exp(s - m)
    den = mx.sum(e, axis=-1, keepdims=True) + mx.exp(snk - m)
    return (e / den) @ v


def hca_prompt_attention(q, raw, compressed, previous, pos, window, ratio, sinks, masks=None):
    """Batch prompt rows in blocks. Each block needs at most window-1 preceding raw keys."""
    rows, heads, width = q.shape
    block = min(128, rows)
    batches = (rows + block - 1) // block
    pad = batches * block - rows
    history = window - 1
    # Raw row zero in the padded buffer represents absolute position pos-history.
    raw = mx.contiguous(mx.pad(raw, [(history - previous, pad), (0, 0)]))
    keys = mx.as_strided(raw, (batches, history + block, width),
                         (block * width, width, 1))
    count = compressed.shape[0] if compressed is not None else 0
    if count:
        keys = mx.concatenate([keys, mx.broadcast_to(compressed, (batches, count, width))], axis=1)
    # The position mask is identical for all HCA layers in this forward pass.
    mask_key = (pos, rows, window, ratio, count)
    mask = masks.get(mask_key) if masks is not None else None
    if mask is None:
        offsets = np.arange(batches)[:, None, None] * block + pos
        queries = offsets + np.arange(block)[None, :, None]
        key_positions = offsets + np.arange(-history, block)[None, None, :]
        age = queries - key_positions
        visible = (key_positions >= 0) & (age >= 0) & (age < window)
        if count:
            complete = np.arange(count)[None, None, :] < (queries + 1) // ratio
            visible = np.concatenate([visible, complete], axis=-1)
        mask = mx.array(np.where(visible, 0, NEG).astype(np.float32))[:, None]
        if masks is not None:
            masks[mask_key] = mask
    queries = mx.pad(q, [(0, pad), (0, 0), (0, 0)]).reshape(batches, block, heads, width)
    output = mx.fast.scaled_dot_product_attention(
        queries.transpose(0, 2, 1, 3), keys[:, None], keys[:, None],
        scale=width ** -0.5, sinks=sinks, mask=mask)
    return output.transpose(0, 2, 1, 3).reshape(-1, heads, width)[:rows].transpose(1, 0, 2)


# ----------------------------------------------------------------------------- model

class Comm:
    def __init__(self, group=None):
        self.g = group
        self.rank = group.rank() if group else 0
        self.size = group.size() if group else 1

    def sum(self, x):
        return mx.distributed.all_sum(x, group=self.g) if self.size > 1 else x

    def gather(self, x):
        return mx.distributed.all_gather(x, group=self.g) if self.size > 1 else x


class Cache:
    """Per-sequence state. HCA: last window-1 raw kv, compressor block buffer, compressed entries.
    MLA: all [kv latent | k_pe] rows and indexer keys."""

    def __init__(self, cfg):
        self.pos = 0
        self.layers = [dict() for _ in range(cfg.n_layer)]



def _q8_0(w):
    """llama.cpp's Q8_0 rounding as gguf-py does it: d = amax/127 per 32, round half away, d stored as f16."""
    shp = w.shape
    b = w.reshape(-1, 32)
    d = mx.max(mx.abs(b), axis=1, keepdims=True) / 127
    idv = mx.where(d == 0, 0, 1 / d)
    x = b * idv
    q = mx.sign(x) * mx.floor(mx.abs(x) + 0.5)
    return (q * d.astype(mx.float16).astype(F32)).reshape(shp)


def emulate_gguf(P):
    """Test-only: turn this model into what the llama.cpp GGUF holds. FP8 matrices -> Q8_0 (in f32),
    bf16 matrices and the router used with f32 activations and f32 outputs. Experts stay MXFP4 (lossless)."""
    def conv(lin):
        if lin.mode == "mxfp8":
            w = mx.dequantize(lin.w, lin.s, group_size=32, bits=8, mode="mxfp8").astype(F32)
            return Lin(_q8_0(w))
        if lin.mode is None:
            return Lin(lin.w.astype(F32))
        return lin
    P["lm_head"] = conv(P["lm_head"])
    for L in P["layers"]:
        for k, v in list(L.items()):
            if isinstance(v, Lin) and not k.startswith("e_") and k != "wo_a":
                L[k] = conv(v)
                mx.eval(L[k].w)
        if "wo_a" in L:      # grouped: keep the per-group mxfp8 call path by emulating in the weights' values
            w = mx.dequantize(L["wo_a"].w, L["wo_a"].s, group_size=32, bits=8, mode="mxfp8").astype(F32)
            L["wo_a"] = Lin(_q8_0(w))
            mx.eval(L["wo_a"].w)
        if "k_b" in L:       # kv_b was dequantized at load; the GGUF stores k_b / v_b as Q8_0 too
            L["k_b"] = mx.swapaxes(_q8_0(mx.swapaxes(L["k_b"], 1, 2)), 1, 2)   # GGUF blocks run along nope
            L["v_b"] = _q8_0(L["v_b"])


NEG = -1e30


class Ernie:
    def __init__(self, cfg, params, comm):
        self.prompt_hc_kernel = os.environ.get("ERNIE_EXPERIMENTAL_PROMPT_HC") == "1"
        self.cfg, self.P, self.comm = cfg, params, comm
        self._prompt_masks = {}
        c = cfg
        part = layout(c, comm.rank, comm.size)
        self.H = part.heads[1] - part.heads[0]
        self.G = part.groups[1] - part.groups[0]
        self.f_hca = mx.array(rope_freqs(c.rope_dim, c.comp_theta,
                                         (1.0 / c.yarn_factor, c.yarn_orig, c.yarn_beta_fast, c.yarn_beta_slow)))
        self.f_mla = mx.array(rope_freqs(c.rope_dim, c.theta))
        self.vocab_off = part.vocab[0]
        if os.environ.get("ERNIE_EMULATE_GGUF") == "1":
            emulate_gguf(params)
        from .kernels import HC, HCFused
        self.hck = HC(c.hidden, c.eps, c.hc_eps, c.sinkhorn)
        self.hcf = HCFused(c.hidden, c.eps, c.hc_eps, c.sinkhorn)
        for L in params["layers"]:
            for kind in ("attn", "ffn"):
                L[f"hc_{kind}_fnT"] = mx.contiguous(L[f"hc_{kind}_fn"].T)
        params["hc_head_fnT"] = mx.contiguous(params["hc_head_fn"].T)
        self.pc0 = mx.array([1.0] * 4 + [0.0] * 16)
        self._prep_decode()
        mx.eval([L[f"hc_{k}_fnT"] for L in params["layers"] for k in ("attn", "ffn")] + [params["hc_head_fnT"], self.pc0])


    # --- mHC
    def hc_pre(self, h, fn, scale, base):
        """h [T, hc, D] -> layer input [T, D], post [T, hc], comb [T, hc(src), hc(dst)]."""
        c = self.cfg
        T = h.shape[0]
        flat = h.reshape(T, -1)
        r = mx.sqrt(mx.mean(flat * flat, axis=-1, keepdims=True)) + c.eps
        mix = (flat @ fn) / r                                       # [T, 24]
        n = c.hc
        if self.prompt_hc_kernel and n == 4 and T >= 16 and mx.metal.is_available() and mx.default_device() == mx.gpu:
            from .kernels import hc_coefficients
            pre, post, comb = hc_coefficients(mix, scale, base, c.hc_eps, c.sinkhorn)
            return mx.sum(pre[:, :, None] * h, axis=1), post, comb
        pre = mx.sigmoid(mix[:, :n] * scale[0] + base[:n]) + c.hc_eps
        post = 2 * mx.sigmoid(mix[:, n:2 * n] * scale[1] + base[n:2 * n])
        comb = (mix[:, 2 * n:] * scale[2] + base[2 * n:]).reshape(T, n, n)    # [T, src, dst]
        comb = mx.softmax(comb, axis=-1) + c.hc_eps
        comb = comb / (mx.sum(comb, axis=1, keepdims=True) + c.hc_eps)
        for _ in range(c.sinkhorn - 1):
            comb = comb / (mx.sum(comb, axis=2, keepdims=True) + c.hc_eps)
            comb = comb / (mx.sum(comb, axis=1, keepdims=True) + c.hc_eps)
        x = mx.sum(pre[:, :, None] * h, axis=1)
        return x, post, comb

    def hc_post(self, x, h, post, comb):
        # out[dst] = post[dst] * x + sum_src comb[src, dst] * h[src]
        if (self.prompt_hc_kernel and h.shape[0] >= 16 and h.shape[1] == 4 and h.shape[2] % 4 == 0
                and h.dtype == x.dtype == mx.float32 and mx.metal.is_available() and mx.default_device() == mx.gpu):
            from .kernels import hc_residual
            return hc_residual(x, h, post, comb)
        return post[:, :, None] * x[:, None, :] + mx.swapaxes(comb, 1, 2) @ h

    # --- attention
    def vha(self, o, L):
        """o [T, H, d] -> o + V (U^T o): the latent is a sum over all heads (one all-reduce)."""
        lat = mx.einsum("hk,thd->tkd", L["vha_U"], o)
        lat = self.comm.sum(lat)
        return o + mx.einsum("hk,tkd->thd", L["vha_V"], lat)

    def hca(self, x, L, st, pos):
        c, H = self.cfg, self.H
        T = x.shape[0]
        p0 = self._p0
        qr = rms(L["wq_a"](x), L["q_norm"], c.eps)
        q = rms(L["wq_b"](qr).reshape(T, H, c.head_dim), None, c.eps)
        nope = c.head_dim - c.rope_dim
        q = mx.concatenate([q[..., :nope], rope(q[..., nope:].transpose(1, 0, 2), pos, self.f_hca).transpose(1, 0, 2)], -1)
        kv = rms(L["wkv"](x), L["kv_norm"], c.eps)                  # [T, 512]
        kv = mx.concatenate([kv[:, :nope], rope(kv[:, nope:], pos, self.f_hca)], -1)
        # compressor: block b covers positions [128b, 128b+127]; written once the block is complete
        # The block's layer inputs are buffered and projected once when the block completes, so a
        # decode step reads the two 4096x512 bf16 compressor matrices once per 128 tokens, not per token.
        R = 128
        bx = mx.concatenate([st["cx"], x]) if "cx" in st else x
        start = p0 - (st["cx"].shape[0] if "cx" in st else 0)       # position of bx[0]; multiple of R
        nfull = bx.shape[0] // R
        if nfull:
            xb = bx[:nfull * R]
            k_ = L["c_wkv"](xb).reshape(nfull, R, -1)
            s_ = (L["c_wgate"](xb).reshape(nfull, R, -1) + L["c_ape"][None])
            w_ = mx.softmax(s_, axis=1)
            comp = rms(mx.sum(k_ * w_, axis=1), L["c_norm"], c.eps)
            cpos = mx.array(np.arange(start, start + nfull * R, R))
            comp = mx.concatenate([comp[:, :nope], rope(comp[:, nope:], cpos, self.f_hca)], -1)
            st["comp"] = mx.concatenate([st["comp"], comp]) if "comp" in st else comp
        st["cx"] = bx[nfull * R:]
        # keys: previous window-1 raw rows, the new rows, then the compressed entries
        prev = st.get("raw")
        kr = mx.concatenate([prev, kv]) if prev is not None else kv
        n_prev = prev.shape[0] if prev is not None else 0
        st["raw"] = kr[-(c.window - 1):]
        o = hca_prompt_attention(q, kr, st.get("comp"), n_prev, p0, c.window, R, L["sinks"], self._prompt_masks)
        o = mx.concatenate([o[..., :nope], rope(o[..., nope:], pos, self.f_hca, inverse=True)], -1)
        o = self.vha(o.transpose(1, 0, 2), L)                        # [T, H, 512]
        G = self.G
        o = o.reshape(T, G, -1)                                      # [T, G, 8*512]
        wa = L["wo_a"]
        if wa.mode is None:
            oa = mx.concatenate([o[:, g] @ wa.w[g * c.o_lora:(g + 1) * c.o_lora].T for g in range(G)], -1)
        else:
          oa = mx.concatenate([mx.quantized_matmul(o[:, g], wa.w[g * c.o_lora:(g + 1) * c.o_lora],
                                                 wa.s[g * c.o_lora:(g + 1) * c.o_lora], transpose=True,
                                                 group_size=32, bits=8, mode="mxfp8") for g in range(G)], -1)
        oa = oa * mx.sigmoid(L["wgate"](qr))
        return self.comm.sum(L["wo_b"](oa))

    def mla(self, x, L, st, pos):
        c, H = self.cfg, self.H
        T = x.shape[0]
        p0 = self._p0
        qc = rms(L["wq_a"](x), L["q_norm"], c.eps)
        gate = mx.sigmoid(L["wgate"](qc))                            # [T, H*256]
        q = L["wq_b"](qc).reshape(T, H, c.mla_nope + c.rope_dim)
        q_nope, q_pe = q[..., :c.mla_nope], q[..., c.mla_nope:]
        q_pe = rope(q_pe.transpose(1, 0, 2), pos, self.f_mla)        # [H, T, 64]
        q_abs = mx.einsum("thn,hnl->htl", q_nope, L["k_b"])          # [H, T, 512]
        Q = mx.concatenate([q_abs, q_pe], -1)
        kvp = L["wkv_a"](x)
        kvc = rms(kvp[:, :c.kv_lora], L["kv_norm"], c.eps)
        kpe = rope(kvp[:, c.kv_lora:], pos, self.f_mla)
        krow = mx.concatenate([kvc, kpe], -1)                        # [T, 576]
        st["kbuf"] = _grow(st.get("kbuf"), p0 + T, krow.shape[1])
        st["kbuf"][p0:p0 + T] = krow
        N = p0 + T
        K = st["kbuf"][:N]
        # indexer keys (always cached); selection only matters past top_k + window keys
        ik = L["i_wk"](x)
        mu = mx.mean(ik, -1, keepdims=True)
        var = mx.mean((ik - mu) ** 2, -1, keepdims=True)
        ik = (ik - mu) * mx.rsqrt(var + 1e-6) * L["i_k_norm"] + L["i_k_norm_b"]
        ik = mx.concatenate([rope(ik[:, :c.rope_dim], pos, self.f_mla, neox=True), ik[:, c.rope_dim:]], -1)
        st["ibuf"] = _grow(st.get("ibuf"), p0 + T, c.idx_dim)
        st["ibuf"][p0:p0 + T] = ik
        IK = st["ibuf"][:N]
        n_top = c.idx_topk + c.window
        if N > n_top:
            # each sub-chunk of query rows attends only to the keys its indexer selects
            xw = L["i_proj"](x)
            outs = []
            for r0 in range(0, T, 128):
                r1 = min(T, r0 + 128)
                Nr = p0 + r1
                top, valid = mla_select(self, L, qc[r0:r1], xw[r0:r1], IK[:Nr], p0 + r0, r1 - r0, Nr)
                outs.append(mla_attend_sel(Q[:, r0:r1], K[:Nr], top, valid, L["sinks"],
                                           1.0 / math.sqrt(c.mla_nope + c.rope_dim), c.kv_lora))
                mx.eval(outs[-1])
            o = mx.concatenate(outs, 1)
        else:
            qpos = np.arange(p0, p0 + T)
            mask = np.where(np.arange(N)[None, :] <= qpos[:, None], 0.0, NEG).astype(np.float32)
            o = attend(Q, K, K[:, :c.kv_lora], mx.array(mask), L["sinks"], 1.0 / math.sqrt(c.mla_nope + c.rope_dim))  # [H,T,512]
        o = mx.einsum("htl,hvl->thv", o, L["v_b"])                   # [T, H, 256]
        o = self.vha(o, L).reshape(T, -1) * gate
        return self.comm.sum(L["wo"](o))

    # --- ffn
    def dense(self, x, L):
        c = self.cfg
        return self.comm.sum(L["down"](situ(L["gate"](x), L["up"](x), c.situ_beta, c.situ_lb)))

    def moe(self, x, L):
        c = self.cfg
        T = x.shape[0]
        logits = L["router"](x)                                      # [T, 2E]
        sel, w = expert_routes(logits, L["e_bias"], L["e_scale"], c.top_k)
        # Both projections consume the same hidden rows and use the same weight format.
        if "d_latent_shared" in L:
            joined = L["d_latent_shared"](x)
            lat, shgu = joined[:, :c.latent], joined[:, c.latent:]
        else:
            lat = L["fc1"](x)
            shgu = mx.concatenate([L["sh_gate"](x), L["sh_up"](x)], axis=-1)
        if T > 16:
            # many rows: sort the (token, expert) pairs by expert so each expert's slice is read once
            flat = sel.reshape(-1)
            order = mx.argsort(flat)
            inv = mx.argsort(order)
            xs = lat[order // c.top_k][:, None, :]                   # [T*k, 1, 2048]
            ids = flat[order]
            gu = mx.gather_qmm(xs, L["e_gu"].w, L["e_gu"].s, rhs_indices=ids, transpose=True, group_size=32,
                               bits=4, mode="mxfp4", sorted_indices=True)
            ffl = gu.shape[-1] // 2
            a_ = situ(gu[..., :ffl], gu[..., ffl:], c.situ_beta, c.situ_lb)
            y = mx.gather_qmm(a_, L["e_down"].w, L["e_down"].s, rhs_indices=ids, transpose=True, group_size=32,
                              bits=4, mode="mxfp4", sorted_indices=True)[:, 0][inv]          # [T*k, 2048]
        else:
            xi = lat[:, None, None, :]                               # [T, 1, 1, 2048]
            def gq(xx, lin):
                return mx.gather_qmm(xx, lin.w, lin.s, rhs_indices=sel, transpose=True, group_size=32,
                                     bits=4, mode="mxfp4")
            gu = gq(xi, L["e_gu"])                                   # [T, k, 1, 2*ff/N]
            ffl = gu.shape[-1] // 2
            g, u = gu[..., :ffl], gu[..., ffl:]
            y = gq(situ(g, u, c.situ_beta, c.situ_lb), L["e_down"]) # [T, k, 1, 2048] partial
        n2 = shgu.shape[-1] // 2
        sh = L["sh_down"](situ(shgu[:, :n2], shgu[:, n2:], c.situ_beta, c.situ_lb))
        both = self.comm.sum(combine_experts(y.reshape(T, c.top_k, -1), w, sh))
        routed, sh = both[:, :c.latent], both[:, c.latent:]
        return L["fc2"](rms(routed, L["latent_norm"], c.eps)) + sh

    def _prep_decode(self):
        """Weights that read the same input are concatenated so decode issues one matmul for them."""
        def cat(*lins):
            if all(l.mode == lins[0].mode for l in lins) and lins[0].mode is not None:
                return Lin(mx.concatenate([l.w for l in lins]), mx.concatenate([l.s for l in lins]), lins[0].mode, lins[0].bits)
            return Lin(mx.concatenate([l.w for l in lins]))
        for L in self.P["layers"]:
            if self.cfg.is_mla(L["i"]):
                L["d_w1"] = cat(L["wq_a"], L["wkv_a"])
                L["d_w2"] = cat(L["wq_b"], L["wgate"])
                L["d_wi"] = cat(L["i_wk"], L["i_proj"])
            else:
                L["d_w1"] = cat(L["wq_a"], L["wkv"])
                L["d_w2"] = cat(L["wq_b"], L["wgate"])
                wa = L["wo_a"]
                if wa.mode:
                    L["d_wo_a"] = (wa.w.reshape(self.G, self.cfg.o_lora, -1), wa.s.reshape(self.G, self.cfg.o_lora, -1))
            if "sh_gate" in L:
                L["d_latent_shared"] = cat(L["fc1"], L["sh_gate"], L["sh_up"])
            if "e_gate" in L:      # [E, ff, .] + [E, ff, .] -> [E, 2ff, .]: gate and up in one gathered matmul
                g, u = L.pop("e_gate"), L.pop("e_up")
                L["e_gu"] = Lin(mx.concatenate([g.w, u.w], 1), mx.concatenate([g.s, u.s], 1), "mxfp4", 4)
                del g, u
                mx.eval(L["e_gu"].w, L["e_gu"].s)
            mx.eval([a for k, v in L.items() if k.startswith("d_") for a in (v.arrays() if isinstance(v, Lin) else v)])
        self.G_idx = mx.arange(self.G)[None]

    @staticmethod
    @mx.compile
    def _rope_tail(x, c, s):
        """Interleaved RoPE on the last 2*len(c) dims of x [..., D] with per-pair cos c / sin s."""
        n = 2 * c.shape[-1]
        head, tail = x[..., :-n], x[..., -n:]
        tr = tail.reshape(*tail.shape[:-1], -1, 2)
        a, b = tr[..., 0], tr[..., 1]
        rot = mx.stack([a * c - b * s, a * s + b * c], axis=-1).reshape(tail.shape)
        return mx.concatenate([head, rot], axis=-1)

    @staticmethod
    @mx.compile
    def _rms(x, w, eps):
        return x * mx.rsqrt(mx.mean(x * x, axis=-1, keepdims=True) + eps) * w

    @staticmethod
    @mx.compile
    def _rms_nw(x, eps):
        return x * mx.rsqrt(mx.mean(x * x, axis=-1, keepdims=True) + eps)

    def hca_decode(self, x, L, st, p, cs):
        c, H, G = self.cfg, self.H, self.G
        R = 128
        eps = mx.array(c.eps, F32)
        y1 = L["d_w1"](x)                                            # [1, 1024 + 512]
        qr = self._rms(y1[:, :c.q_lora], L["q_norm"], eps)
        kv = self._rope_tail(self._rms(y1[:, c.q_lora:], L["kv_norm"], eps), *cs)
        y2 = L["d_w2"](qr)                                           # [1, H*512 + G*1024]
        q = self._rope_tail(self._rms_nw(y2[:, :H * c.head_dim].reshape(H, c.head_dim), eps), *cs)
        gate = y2[:, H * c.head_dim:]
        # 128-slot ring of raw kv (slot = pos % 128): once warm, every slot is inside the window
        if "ring" not in st:
            ring = mx.zeros((R, c.head_dim), F32)
            if "raw" in st:
                n = st["raw"].shape[0]
                slots = mx.array([(p - n + j) % R for j in range(n)])
                ring[slots] = st["raw"]
            st["ring"] = ring
        st["ring"][p % R] = kv[0]
        keys = st["ring"] if p >= R - 1 else st["ring"][:p + 1]
        # compressor: buffer layer inputs, project when the block completes
        st["cx"] = mx.concatenate([st["cx"], x]) if "cx" in st else x
        if (p + 1) % R == 0:
            xb = st["cx"]
            k_ = L["c_wkv"](xb)
            w_ = mx.softmax(L["c_wgate"](xb) + L["c_ape"], axis=0)
            comp = rms(mx.sum(k_ * w_, axis=0, keepdims=True), L["c_norm"], c.eps)
            nope = c.head_dim - c.rope_dim
            comp = mx.concatenate([comp[:, :nope], rope(comp[:, nope:], mx.array([p + 1 - R]), self.f_hca)], -1)
            st["comp"] = mx.concatenate([st["comp"], comp]) if "comp" in st else comp
            del st["cx"]
        if "comp" in st:
            keys = mx.concatenate([keys, st["comp"]])
        o = mx.fast.scaled_dot_product_attention(q[None, :, None], keys[None, None], keys[None, None],
                                                 scale=1.0 / math.sqrt(c.head_dim), sinks=L["sinks"])
        o = self._rope_tail(o[0, :, 0], cs[0], -cs[1])               # inverse RoPE, [H, 512]
        o = self.vha(o[None], L)[0]                                  # [H, 512]
        if "d_wo_a" in L:
            w, sc = L["d_wo_a"]
            oa = mx.gather_qmm(o.reshape(G, 1, -1), w, sc, rhs_indices=self.G_idx, transpose=True,
                               group_size=32, bits=8, mode="mxfp8").reshape(1, -1)
        else:
            oa = mx.concatenate([o.reshape(G, -1)[g:g + 1] @ L["wo_a"].w[g * c.o_lora:(g + 1) * c.o_lora].T
                                 for g in range(G)], -1)
        return self.comm.sum(L["wo_b"](oa * mx.sigmoid(gate)))

    def mla_decode(self, x, L, st, p, cs):
        c, H = self.cfg, self.H
        eps = mx.array(c.eps, F32)
        y1 = L["d_w1"](x)                                            # [1, 1024 + 576]
        qc = self._rms(y1[:, :c.q_lora], L["q_norm"], eps)
        kvc = self._rms(y1[:, c.q_lora:c.q_lora + c.kv_lora], L["kv_norm"], eps)
        krow = mx.concatenate([kvc, self._rope_tail(y1[:, c.q_lora + c.kv_lora:], *cs)], -1)   # [1, 576]
        y2 = L["d_w2"](qc)                                           # [1, H*256 + H*256]
        qk = c.mla_nope + c.rope_dim
        q = y2[:, :H * qk].reshape(H, qk)
        gate = y2[:, H * qk:]
        q_abs = (q[:, None, :c.mla_nope] @ L["k_b"])[:, 0]           # [H, 512]
        Q = mx.concatenate([q_abs, self._rope_tail(q[:, c.mla_nope:], *cs)], -1)    # [H, 576]
        yi = L["d_wi"](x)                                            # [1, 128 + 64]
        ik = yi[:, :c.idx_dim]
        mu = mx.mean(ik, -1, keepdims=True)
        ik = (ik - mu) * mx.rsqrt(mx.mean((ik - mu) ** 2, -1, keepdims=True) + 1e-6) * L["i_k_norm"] + L["i_k_norm_b"]
        ik = mx.concatenate([rope(ik[:, :c.rope_dim], mx.array([p]), self.f_mla, neox=True), ik[:, c.rope_dim:]], -1)
        # preallocated caches, grown by doubling; written in place
        if "kbuf" not in st:
            n = st["k"].shape[0] if "k" in st else 0
            cap = max(4096, 1 << (n + 1).bit_length())
            st["kbuf"] = mx.zeros((cap, krow.shape[1]), F32)
            st["ibuf"] = mx.zeros((cap, c.idx_dim), F32)
            if n:
                st["kbuf"][:n] = st["k"]; st["ibuf"][:n] = st["ik"]
        if p >= st["kbuf"].shape[0]:
            st["kbuf"] = mx.concatenate([st["kbuf"], mx.zeros_like(st["kbuf"])])
            st["ibuf"] = mx.concatenate([st["ibuf"], mx.zeros_like(st["ibuf"])])
        st["kbuf"][p] = krow[0]
        st["ibuf"][p] = ik[0]
        N = p + 1
        K = st["kbuf"][:N]
        s_ = (Q @ K.T) * (1.0 / math.sqrt(qk))                       # [H, N]
        n_top = c.idx_topk + c.window
        if N > n_top:
            iq = L["i_wq_b"](qc).reshape(c.idx_heads, c.idx_dim)
            iq = mx.concatenate([rope(iq[None, :, :c.rope_dim], mx.array([p]), self.f_mla, neox=True)[0], iq[:, c.rope_dim:]], -1)
            iw = yi[0, c.idx_dim:] * (1.0 / math.sqrt(c.idx_dim * c.idx_heads))
            score = (mx.maximum(iq @ st["ibuf"][:N].T, 0) * iw[:, None]).sum(0)    # [N]
            score[N - c.window:] = 1e30                              # the window is always kept
            top = mx.argpartition(-score, kth=n_top - 1)[:n_top]
            keep = mx.full((N,), NEG, F32)
            keep[top] = 0.0
            s_ = s_ + keep
        snk = L["sinks"][:, None]
        m = mx.maximum(s_.max(-1, keepdims=True), snk)
        e = mx.exp(s_ - m)
        pr = e / (e.sum(-1, keepdims=True) + mx.exp(snk - m))
        o = pr @ K[:, :c.kv_lora]                                    # [H, 512]
        o = (o[:, None] @ mx.swapaxes(L["v_b"], 1, 2))[:, 0]         # [H, 256]
        o = self.vha(o[None], L).reshape(1, -1) * mx.sigmoid(gate)
        return self.comm.sum(L["wo"](o))

    # --- decode (one token, fused mHC kernels)
    def decode(self, tok, cache):
        """tok: mx int array [1] (may be lazy). Returns the greedy next token [1]."""
        c, P, hk = self.cfg, self.P, self.hcf
        self._p0 = cache.pos
        p = cache.pos
        ah, am = p * self.f_hca, p * self.f_mla
        cs_h = (mx.cos(ah)[None], mx.sin(ah)[None])
        cs_m = (mx.cos(am)[None], mx.sin(am)[None])
        x = P["embed"][tok].astype(F32).reshape(-1)
        h = mx.zeros((c.hc, c.hidden), F32)
        pc = self.pc0
        for L in P["layers"]:
            i = L["i"]
            st = cache.layers[i]
            h, xn, pc = hk(x, h, pc, L["hc_attn_fn"], L["hc_attn_scale"], L["hc_attn_base"], L["attn_norm"])
            xn = xn[None]
            x = (self.mla_decode(xn, L, st, p, cs_m) if c.is_mla(i) else self.hca_decode(xn, L, st, p, cs_h))[0]
            h, xn, pc = hk(x, h, pc, L["hc_ffn_fn"], L["hc_ffn_scale"], L["hc_ffn_base"], L["ffn_norm"])
            xn = xn[None]
            x = (self.dense(xn, L) if i < c.n_dense else self.moe(xn, L))[0]
        cache.pos += 1
        _, y, _ = hk(x, h, pc, P["hc_head_fn"], P["hc_head_scale"], P["hc_head_base"], P["norm"], head=True)
        return self._head(y[None])[0]

    def _head(self, y, full_logits=False):
        lg = self.P["lm_head"](y)
        r, t = self.P["mm_ranges"], self.P["mm_ts"]
        lg = (lg + t[0] * mx.maximum(r[0] - lg, 0) + t[1] * mx.maximum(lg - r[1], 0)
              + t[2] * mx.maximum(r[2] - lg, 0) ** 2 + t[3] * mx.maximum(lg - r[3], 0) ** 2)
        if full_logits:
            if self.cfg.vocab % self.comm.size:
                ranges = split_units(self.cfg.vocab, self.comm.size)
                width = ranges[0][1]
                padded = mx.pad(lg, [(0, 0), (0, width - lg.shape[-1])])
                gathered = self.comm.gather(padded)
                allg = mx.concatenate([gathered[i, :b - a] for i, (a, b) in enumerate(ranges)])
            else:
                allg = self.comm.gather(lg.reshape(1, -1)).reshape(-1)
            return mx.argmax(allg).astype(mx.int32).reshape(1), allg
        i = mx.argmax(lg[0])
        cand = mx.stack([lg[0, i], (i + self.vocab_off).astype(F32)])
        allc = self.comm.gather(cand.reshape(1, 2))
        best = mx.argmax(allc[:, 0])
        return allc[best, 1].astype(mx.int32).reshape(1), None

    # --- forward
    def forward(self, tokens, cache, full_logits=False):
        """tokens: python list of new token ids. Returns (greedy next token [1] int32, logits or None)."""
        c = self.cfg
        T = len(tokens)
        self._prompt_masks.clear()
        self._p0 = cache.pos
        pos = mx.array(np.arange(cache.pos, cache.pos + T, dtype=np.int32))
        e = self.P["embed"][mx.array(tokens)].astype(F32)            # [T, D]
        h = mx.broadcast_to(e[:, None, :], (T, c.hc, c.hidden))
        for L in self.P["layers"]:
            i = L["i"]
            st = cache.layers[i]
            x, post, comb = self.hc_pre(h, L["hc_attn_fn"], L["hc_attn_scale"], L["hc_attn_base"])
            x = rms(x, L["attn_norm"], c.eps)
            a = self.mla(x, L, st, pos) if c.is_mla(i) else self.hca(x, L, st, pos)
            h = self.hc_post(a, h, post, comb)
            x, post, comb = self.hc_pre(h, L["hc_ffn_fn"], L["hc_ffn_scale"], L["hc_ffn_base"])
            x = rms(x, L["ffn_norm"], c.eps)
            f = self.dense(x, L) if i < c.n_dense else moe_c(self, L)(x)
            h = self.hc_post(f, h, post, comb)
        cache.pos += T
        hl = h[-1:]                                                  # last position only
        flat = hl.reshape(1, -1)
        mix = rms(flat, None, c.eps) @ self.P["hc_head_fn"]          # [1, 4]
        pre = mx.sigmoid(mix * self.P["hc_head_scale"] + self.P["hc_head_base"]) + c.hc_eps
        y = mx.sum(pre[:, :, None] * hl, axis=1)
        y = rms(y, self.P["norm"], c.eps)
        return self._head(y, full_logits)


# ----------------------------------------------------------------------------- shard files

def flatten_layer(L):
    out, meta = {}, {}
    for k, v in L.items():
        if k == "i":
            continue
        if isinstance(v, Lin):
            out[k + ".w"] = v.w
            if v.s is not None:
                out[k + ".s"] = v.s
            meta[k] = f"{v.mode or ''}:{v.bits or 0}"
        else:
            out[k] = v
    return out, meta


def unflatten_layer(arrs, meta, i):
    L = {"i": i}
    for k, mb in meta.items():
        mode, bits = mb.split(":")
        L[k] = Lin(arrs[k + ".w"], arrs.get(k + ".s"), mode or None, int(bits) or None)
    for k, v in arrs.items():
        base = k.rsplit(".", 1)[0]
        if base in meta and k in (base + ".w", base + ".s"):
            continue
        L[k] = v
    return L


def load_shard(dirname, cfg, log=print):
    P = {}
    g = mx.load(os.path.join(dirname, "global.safetensors"), return_metadata=True)
    arrs, meta = g
    P.update({k: v for k, v in arrs.items() if not k.startswith("lm_head")})
    P["lm_head"] = Lin(arrs["lm_head.w"])
    P["layers"] = []
    for i in range(cfg.n_layer):
        arrs, meta = mx.load(os.path.join(dirname, f"layer{i:02d}.safetensors"), return_metadata=True)
        P["layers"].append(unflatten_layer(arrs, json.loads(meta["lin"]), i))
        mx.eval(list(arrs.values()))
    if log:
        log(f"loaded shard {dirname}")
    return P


# Merging consecutive 4-way shards gives the 2-way (or 1-way) shard: every split is contiguous.
_ROW = {"lm_head.w", "wq_b.w", "wq_b.s", "wgate.w", "wgate.s", "wo_a.w", "wo_a.s", "sh_gate.w", "sh_gate.s",
        "sh_up.w", "sh_up.s", "gate.w", "gate.s", "up.w", "up.s", "vha_U", "vha_V", "sinks", "k_b", "v_b"}
_COL = {"wo_b.w", "wo_b.s", "wo.w", "wo.s", "sh_down.w", "sh_down.s", "down.w", "down.s", "e_down.w", "e_down.s"}
_EXP_ROW = {"e_gate.w", "e_gate.s", "e_up.w", "e_up.s"}


def _merge(key, parts):
    if len(parts) == 1:
        return parts[0]
    if key in _ROW:
        return mx.concatenate(parts, 0)
    if key in _COL:
        return mx.concatenate(parts, -1)
    if key in _EXP_ROW:
        return mx.concatenate(parts, 1)
    return parts[0]


def slice_tp4(sources, target):
    """Slice in stored units (including packed words and scales), then join only the overlaps."""
    def select(key, parts):
        if key.startswith("s") and key.partition(".")[0][1:].isdigit():
            key = key.split(".", 1)[1]
        name = key.split(".", 1)[0]
        if key == "mk_w2" or key == "lm_head.w":
            field, axis = "vocab", 0
        elif key in _EXP_ROW or key in _ROW or key in _COL:
            axis = 0
            if key in _EXP_ROW:
                axis = 1
            elif key in _COL:
                axis = -1
            if name.startswith(("sh_", "e_")):
                field = "expert"
            elif name in ("gate", "up", "down"):
                field = "dense"
            else:
                field = "heads"
        else:
            return parts[0]
        lo, hi = getattr(target, field)
        pieces = []
        for (_, old), part in zip(sources, parts):
            a, b = getattr(old, field)
            start, stop = max(a, lo), min(b, hi)
            if start >= stop:
                continue
            width = part.shape[axis]
            first, rem1 = divmod((start - a) * width, b - a)
            last, rem2 = divmod((stop - a) * width, b - a)
            if rem1 or rem2:
                raise ValueError(f"{key}: split would cut through a packed element")
            index = [slice(None)] * part.ndim
            index[axis] = slice(first, last)
            pieces.append(part[tuple(index)])
        return mx.contiguous(pieces[0]) if len(pieces) == 1 else mx.concatenate(pieces, axis)
    return select


def load_merged(dirs, cfg, log=print, merge=None):
    """Load and concatenate consecutive rank shards (e.g. 4-way ranks 2 and 3 -> 2-way rank 1)."""
    merge = merge or _merge
    P = {}
    gs = [mx.load(os.path.join(d, "global.safetensors")) for d in dirs]
    for k in gs[0]:
        v = merge(k, [g[k] for g in gs])
        if k == "lm_head.w":
            P["lm_head"] = Lin(v)
        else:
            P[k] = v
    P["layers"] = []
    for i in range(cfg.n_layer):
        loaded = [mx.load(os.path.join(d, f"layer{i:02d}.safetensors"), return_metadata=True) for d in dirs]
        arrs = {k: merge(k, [a[k] for a, _ in loaded]) for k in loaded[0][0]}
        P["layers"].append(unflatten_layer(arrs, json.loads(loaded[0][1]["lin"]), i))
        mx.eval(list(arrs.values()))
        del loaded
    if log:
        log(f"loaded {dirs}")
    return P


def flatten_draft(D):
    arrs, meta = {}, {"stages": []}
    for k, v in D.items():
        if isinstance(v, mx.array):
            arrs[k] = v
    arrs["feat_proj.w"], arrs["feat_proj.s"] = D["feat_proj"].w, D["feat_proj"].s
    for si, L in enumerate(D["stages"]):
        a, m = flatten_layer(L)
        arrs.update({f"s{si}.{k}": v for k, v in a.items()})
        meta["stages"].append(m)
    return arrs, {"draft": json.dumps(meta)}


def load_draft_file(path, merge_paths=None, merge=None):
    """Load draft.safetensors (or several consecutive ranks' files merged like the trunk shards)."""
    paths = merge_paths or [path]
    loaded = [mx.load(p_, return_metadata=True) for p_ in paths]
    meta = json.loads(loaded[0][1]["draft"])
    def get(k):
        parts = [a[k] for a, _ in loaded]
        if merge is not None:
            return merge(k, parts)
        base = k.split(".", 1)[1] if k.startswith("s") and k[1].isdigit() else k
        if k == "mk_w2":
            return mx.concatenate(parts, 0)
        return _merge(base, parts)
    keys = list(loaded[0][0].keys())
    D = {k: get(k) for k in keys if "." not in k}
    D["feat_proj"] = Lin(get("feat_proj.w"), get("feat_proj.s"), "mxfp8", 8)
    D["stages"] = []
    for si, m in enumerate(meta["stages"]):
        pre = f"s{si}."
        arrs = {k[len(pre):]: get(k) for k in keys if k.startswith(pre)}
        D["stages"].append(unflatten_layer(arrs, m, si))
    mx.eval(list(D[k] for k in D if isinstance(D[k], mx.array)))
    return D


# ----------------------------------------------------------------------------- long-context MLA (DSA indexer)

@mx.compile
def _idx_reduce(sc, iw):
    """sc [T, H, n] raw q.k (bf16), iw [T, H] -> sum_h relu(sc) * w  [T, n] f32."""
    return mx.sum(mx.maximum(sc.astype(F32), 0) * iw[:, :, None], axis=1)


def _index_scores(queries, weights, keys, chunk):
    rows, heads, width = queries.shape
    if (mx.metal.is_available() and mx.default_device() == mx.gpu and heads == 64
            and width == 128 and weights.dtype == F32 and keys.shape[0] >= 4096):
        from .sparse_attention import index_scores
        return index_scores(queries, weights, keys)
    q = queries.reshape(rows * heads, width).astype(BF16)
    parts = []
    for start in range(0, keys.shape[0], chunk):
        k = keys[start:start + chunk].astype(BF16)
        parts.append(_idx_reduce((q @ k.T).reshape(rows, heads, -1), weights))
    return mx.concatenate(parts, axis=-1) if len(parts) > 1 else parts[0]


def mla_select(m, L, qc, xw, IK, p, T, N, chunk=16384):
    """Indices [T, n_top] of the keys each query attends to (top_k by the lightning indexer, the
    window always kept), and an additive mask [T, n_top] for picks that are in the future."""
    c = m.cfg
    n_top = c.idx_topk + c.window
    iq = L["i_wq_b"](qc).reshape(T, c.idx_heads, c.idx_dim)
    pos = mx.array(np.arange(p, p + T))
    iq = mx.concatenate([rope(iq[..., :c.rope_dim].transpose(1, 0, 2), pos, m.f_mla, neox=True).transpose(1, 0, 2),
                         iq[..., c.rope_dim:]], -1)
    iw = xw * (1.0 / math.sqrt(c.idx_dim * c.idx_heads))                     # [T, 64]
    # Indexer queries and keys are replicated. Partitioning full query rows gives
    # each rank the exact global top-k locally; only the selected indices travel.
    R = m.comm.size
    if R > 1 and T >= R:
        stride = (T + R - 1) // R
        first = m.comm.rank * stride
        rows = mx.minimum(mx.arange(first, first + stride), T - 1)
        score = _index_scores(iq[rows], iw[rows], IK[:N], chunk)
        age = (p + rows[:, None]) - mx.arange(N)[None, :]
        score = score + mx.where(age < 0, NEG, mx.where(age < c.window, 1e30, 0.0))
        local = mx.argpartition(-score, kth=n_top - 1, axis=-1)[:, :n_top].astype(mx.int32)
        top = m.comm.gather(local)[:T]
        # Batches straddling the sparse-attention threshold can select future
        # padding. The absolute query positions reconstruct the mask on every rank.
        valid = mx.where(top <= mx.arange(p, p + T)[:, None], 0.0, NEG)
        return top, valid
    # Each rank scores a contiguous quarter of the keys and keeps its own top n_top; the union of the
    # per-rank top-n lists holds the global top-n, so one all-gather of (score, index) finishes it.
    R, r = m.comm.size, m.comm.rank
    per = -(-N // R)
    a0, a1 = min(N, r * per), min(N, (r + 1) * per)
    nloc = a1 - a0
    if nloc:
        score = _index_scores(iq, iw, IK[a0:a1], chunk)
        d = mx.arange(p, p + T, dtype=mx.int32)[:, None] - mx.arange(a0, a1, dtype=mx.int32)[None, :]
        score = score + mx.where(d < 0, NEG, mx.where(d < c.window, 1e30, 0.0))
    kk_ = min(n_top, nloc)
    if kk_ < n_top:          # pad so every rank contributes n_top candidates
        pad = mx.full((T, n_top - kk_), NEG, F32)
        score = mx.concatenate([score, pad], -1) if nloc else pad
        idx = mx.concatenate([mx.arange(a0, a1, dtype=mx.int32)[None].astype(F32) * mx.ones((T, 1)),
                              mx.zeros((T, n_top - kk_), F32)], -1) if nloc else mx.zeros((T, n_top), F32)
        lv, li = score, idx
    else:
        lt = mx.argpartition(-score, kth=n_top - 1, axis=-1)[:, :n_top]
        lv = mx.take_along_axis(score, lt, -1)
        li = (lt + a0).astype(F32)
    if R > 1:
        both = m.comm.gather(mx.stack([lv, li])[None])               # [R, 2, T, n_top]
        lv = mx.concatenate([both[i, 0] for i in range(R)], -1)
        li = mx.concatenate([both[i, 1] for i in range(R)], -1)
    sel_ = mx.argpartition(-lv, kth=n_top - 1, axis=-1)[:, :n_top]
    top = mx.take_along_axis(li, sel_, -1).astype(mx.int32)
    valid = mx.where(mx.take_along_axis(lv, sel_, -1) > NEG / 2, 0.0, NEG)
    return top, valid


def mla_attend_sel(Q, K, top, valid, sinks, scale, kv_lora):
    """Q [H, T, 576], K [N, 576], top/valid [T, n] -> o [H, T, kv_lora] over each row's selected keys."""
    heads, _, width = Q.shape
    if (mx.metal.is_available() and mx.default_device() == mx.gpu and Q.dtype == K.dtype == F32
            and valid.dtype == F32 and top.dtype == mx.int32
            and all(size % 8 == 0 for size in (heads, width, kv_lora, top.shape[1]))):
        from .sparse_attention import selected_attention
        return selected_attention(Q, K, top, valid, sinks, scale, kv_lora)
    Ks = K[top]                                                              # [T, n, 576]
    s_ = mx.einsum("htd,tnd->htn", Q, Ks) * scale + valid[None]
    snk = sinks[:, None, None]
    mm = mx.maximum(s_.max(-1, keepdims=True), snk)
    e = mx.exp(s_ - mm)
    pr = e / (e.sum(-1, keepdims=True) + mx.exp(snk - mm))
    return mx.einsum("htn,tnd->htd", pr, Ks[..., :kv_lora])


# ----------------------------------------------------------------------------- T-token fused step (decode / verify)

def _grow(buf, need, width):
    if buf is None:
        cap = max(4096, 1 << max(need - 1, 1).bit_length())
        return mx.zeros((cap, width), F32)
    if need > buf.shape[0]:
        return mx.concatenate([buf, mx.zeros((max(need, 2 * buf.shape[0]) - buf.shape[0], width), F32)])
    return buf


def _ensure_step_state(m, st, L, p):
    """Convert prefill-format state (forward()) to the step format once."""
    c = m.cfg
    if m.cfg.is_mla(L["i"]) and "kbuf" not in st:   # (forward() now writes kbuf/ibuf itself)
        n = st["k"].shape[0] if "k" in st else 0
        st["kbuf"] = _grow(None, max(n, 1), c.kv_lora + c.rope_dim)
        st["ibuf"] = _grow(None, max(n, 1), c.idx_dim)
        if n:
            st["kbuf"][:n] = st["k"]; st["ibuf"][:n] = st["ik"]
        st.pop("k", None); st.pop("ik", None)
    if not m.cfg.is_mla(L["i"]) and "rawbuf" not in st:
        st["rawbuf"] = mx.zeros((256, c.head_dim), F32)
        n = st["raw"].shape[0] if "raw" in st else 0
        st["rawbase"] = p - n
        if n:
            st["rawbuf"][:n] = st["raw"]
        st.pop("raw", None); st.pop("ring", None)


def _rope_cs(pos, f):
    a = pos.astype(F32)[:, None] * f[None]
    return mx.cos(a), mx.sin(a)


def hca_step(m, x, L, st, p, cs):
    """x [T, D] at positions p..p+T-1. Raw kv rows go into rawbuf in place; compressor state is
    left pending until commit()."""
    c, H, G, T = m.cfg, m.H, m.G, x.shape[0]
    R, eps = 128, mx.array(c.eps, F32)
    nope = c.head_dim - c.rope_dim
    qr, kv, q, gate = _hca_fns(m, L)[0](x, cs[0], cs[1])
    # raw kv lives in a sliding window: rawbuf row j holds position rawbase + j
    WB = 256
    base = st.get("rawbase", 0)
    if p + T - base > WB:                                          # slide: keep the last window-1 rows
        keep = st["rawbuf"][max(0, p - (c.window - 1) - base):p - base]
        nb = mx.zeros((WB, c.head_dim), F32)
        nb[:keep.shape[0]] = keep
        base = p - keep.shape[0]
        st["rawbuf"], st["rawbase"] = nb, base
    st["rawbuf"][p - base:p - base + T] = kv
    k0 = max(0, p - (c.window - 1))
    keys = st["rawbuf"][k0 - base:p + T - base]
    # compressed entries: committed ones are visible to every query; a block completing inside this
    # step is visible to the queries after it
    cx = st.get("cx")
    bx = mx.concatenate([cx, x]) if cx is not None else x
    start = p - (cx.shape[0] if cx is not None else 0)
    nfull = bx.shape[0] // R
    comp = st.get("comp")
    if nfull:
        xb = bx[:nfull * R]
        k_ = L["c_wkv"](xb).reshape(nfull, R, -1)
        w_ = mx.softmax(L["c_wgate"](xb).reshape(nfull, R, -1) + L["c_ape"][None], axis=1)
        newc = rms(mx.sum(k_ * w_, axis=1), L["c_norm"], c.eps)
        cpos = mx.array(np.arange(start, start + nfull * R, R))
        newc = mx.concatenate([newc[:, :nope], rope(newc[:, nope:], cpos, m.f_hca)], -1)
        comp = mx.concatenate([comp, newc]) if comp is not None else newc
    st["_pend"] = (x, comp)
    if comp is not None:
        keys = mx.concatenate([keys, comp])
    mask = None
    if T > 1:
        blocks = comp.shape[0] if comp is not None else 0
        key = ("hca", p, T, k0, blocks)
        mask = m._masks.get(key)
        if mask is None:
            qpos = np.arange(p, p + T)[:, None]
            age = qpos - np.arange(k0, p + T)[None, :]
            visible = (age >= 0) & (age < c.window)
            if blocks:
                visible = np.concatenate([visible, np.arange(blocks) < (qpos + 1) // R], axis=1)
            mask = mx.array(np.where(visible, 0, NEG).astype(np.float32))[None, None]
            m._masks[key] = mask
    o = mx.fast.scaled_dot_product_attention(q.transpose(1, 0, 2)[None], keys[None, None], keys[None, None],
                                             scale=1.0 / math.sqrt(c.head_dim), sinks=L["sinks"], mask=mask)
    f = _hca_fns(m, L)
    o, lat = f[1](o, cs[0], cs[1])
    return m.comm.sum(f[2](o, m.comm.sum(lat), gate))


def _hca_fns(m, L):
    """Three compiled pieces of HCA attention around the attention kernel and the two all-reduces
    (each fuses its chain of small ops; cached per layer, retraced per row count)."""
    f = L.get("_hca_c")
    if f is not None:
        return f
    c, H, G = m.cfg, m.H, m.G
    eps = mx.array(c.eps, F32)

    def pre(x, c0, s0):
        T = x.shape[0]
        y1 = L["d_w1"](x)
        qr = m._rms(y1[:, :c.q_lora], L["q_norm"], eps)
        kv = m._rope_tail(m._rms(y1[:, c.q_lora:], L["kv_norm"], eps), c0, s0)
        y2 = L["d_w2"](qr)
        q = m._rope_tail(m._rms_nw(y2[:, :H * c.head_dim].reshape(T, H, c.head_dim), eps), c0[:, None], s0[:, None])
        return qr, kv, q, y2[:, H * c.head_dim:]

    def mid(o, c0, s0):                    # o [1, H, T, 512] -> de-roped [T, H, 512], VHA latent partial
        o = m._rope_tail(o[0].transpose(1, 0, 2), c0[:, None], -s0[:, None])
        return o, mx.einsum("hk,thd->tkd", L["vha_U"], o)

    def post(o, lat, gate):
        T = o.shape[0]
        o = o + mx.einsum("hk,tkd->thd", L["vha_V"], lat)
        w, sc = L["d_wo_a"]
        grouped = o.reshape(T, G, -1)
        if 2 <= T <= 8 and c.o_lora % 8 == 0:
            gated = _g8().mxfp8(grouped, w, sc, gate.reshape(T, G, c.o_lora))
            return L["wo_b"](gated.reshape(T, -1))
        oa = mx.gather_qmm(grouped.transpose(1, 0, 2), w, sc, rhs_indices=m.G_idx[0],
                           transpose=True, group_size=32, bits=8, mode="mxfp8").transpose(1, 0, 2).reshape(T, -1)
        return L["wo_b"](oa * mx.sigmoid(gate))

    f = L["_hca_c"] = (mx.compile(pre), mx.compile(mid), mx.compile(post))
    return f


def hca_commit(m, L, st, n):
    x, proposed = st.pop("_pend")
    R = 128
    cx = st.get("cx")
    bx = mx.concatenate([cx, x[:n]]) if cx is not None else x[:n]
    nfull = bx.shape[0] // R
    if nfull:
        # Verification already projected these whole blocks. Drop any block
        # that depended on rejected rows; it will be recomputed on a later pass.
        previous = st["comp"].shape[0] if "comp" in st else 0
        st["comp"] = proposed[:previous + nfull]
    st["cx"] = bx[nfull * R:]
    if st["cx"].shape[0] == 0:
        del st["cx"]


def mla_step(m, x, L, st, p, cs):
    c, H, T = m.cfg, m.H, x.shape[0]
    eps = mx.array(c.eps, F32)
    y1 = L["d_w1"](x)
    qc = m._rms(y1[:, :c.q_lora], L["q_norm"], eps)
    kvc = m._rms(y1[:, c.q_lora:c.q_lora + c.kv_lora], L["kv_norm"], eps)
    krow = mx.concatenate([kvc, m._rope_tail(y1[:, c.q_lora + c.kv_lora:], *cs)], -1)
    y2 = L["d_w2"](qc)
    qk = c.mla_nope + c.rope_dim
    q = y2[:, :H * qk].reshape(T, H, qk)
    gate = y2[:, H * qk:]
    q_abs = mx.einsum("thn,hnl->htl", q[..., :c.mla_nope], L["k_b"])                 # [H, T, 512]
    Q = mx.concatenate([q_abs, m._rope_tail(q[..., c.mla_nope:], cs[0][:, None], cs[1][:, None]).transpose(1, 0, 2)], -1)
    yi = L["d_wi"](x)
    ik = yi[:, :c.idx_dim]
    mu = mx.mean(ik, -1, keepdims=True)
    ik = (ik - mu) * mx.rsqrt(mx.mean((ik - mu) ** 2, -1, keepdims=True) + 1e-6) * L["i_k_norm"] + L["i_k_norm_b"]
    ik = mx.concatenate([rope(ik[:, :c.rope_dim], mx.array(np.arange(p, p + T)), m.f_mla, neox=True), ik[:, c.rope_dim:]], -1)
    st["kbuf"] = _grow(st["kbuf"], p + T, krow.shape[1]); st["ibuf"] = _grow(st["ibuf"], p + T, c.idx_dim)
    st["kbuf"][p:p + T] = krow
    st["ibuf"][p:p + T] = ik
    N = p + T
    K = st["kbuf"][:N]
    n_top = c.idx_topk + c.window
    if N > n_top:
        top, valid = mla_select(m, L, qc, yi[:, c.idx_dim:], st["ibuf"][:N], p, T, N)
        o = mla_attend_sel(Q, K, top, valid, L["sinks"], 1.0 / math.sqrt(qk), c.kv_lora)
    else:
        s_ = (Q @ K.T) * (1.0 / math.sqrt(qk))                                       # [H, T, N]
        if T > 1:
            key = ("mla", p, T)
            mk = m._masks.get(key)
            if mk is None:
                qpos = np.arange(p, p + T)
                mk = m._masks[key] = mx.array(np.where(np.arange(N)[None, :] <= qpos[:, None], 0.0, NEG).astype(np.float32))
            s_ = s_ + mk
        snk = L["sinks"][:, None, None]
        mm = mx.maximum(s_.max(-1, keepdims=True), snk)
        e = mx.exp(s_ - mm)
        pr = e / (e.sum(-1, keepdims=True) + mx.exp(snk - mm))
        o = pr @ K[:, :c.kv_lora]
    o = mx.einsum("htl,hvl->thv", o, L["v_b"])                                         # [T, H, 256]
    o = m.vha(o, L).reshape(T, -1) * mx.sigmoid(gate)
    return m.comm.sum(L["wo"](o))


CAPTURE = (40, 41, 42)


def moe_c(m, L):
    """The MoE block compiled (fuses its ~50 small ops into far fewer kernels), one per layer."""
    f = L.get("_moe_c")
    if f is None:
        f = L["_moe_c"] = mx.compile(lambda x, L=L: m.moe(x, L))
    return f


def step(m, tokens, cache, capture=False):
    """Run T tokens at cache.pos.. through the trunk with the fused kernels. Returns greedy argmax per
    row [T] and, if capture, the stream-mean of layers 40-42's outputs [T, 3*D]. The cache is NOT
    advanced: call commit(m, cache, n) with the number of rows to keep."""
    c, P, hk = m.cfg, m.P, m.hcf
    p = cache.pos
    m._masks = {}
    toks = tokens if isinstance(tokens, mx.array) else mx.array(tokens)
    T = toks.shape[0]
    submit_early = capture and T == 8 and m.comm.size == 4 and p + T <= 2048
    pos = mx.array(np.arange(p, p + T, dtype=np.int32))
    csh, csm = _rope_cs(pos, m.f_hca), _rope_cs(pos, m.f_mla)
    x = P["embed"][toks].astype(F32)                                  # [T, D]
    h = mx.zeros((T, c.hc, c.hidden), F32)
    pc = mx.broadcast_to(m.pc0, (T, 20))
    caps = []
    for L in P["layers"]:
        i = L["i"]
        st = cache.layers[i]
        _ensure_step_state(m, st, L, p)
        h, xn, pc = hk(x, h, pc, L["hc_attn_fn"], L["hc_attn_scale"], L["hc_attn_base"], L["attn_norm"])
        if capture and i - 1 in CAPTURE:
            caps.append(mx.mean(h, axis=1))
        x = mla_step(m, xn, L, st, p, csm) if c.is_mla(i) else hca_step(m, xn, L, st, p, csh)
        h, xn, pc = hk(x, h, pc, L["hc_ffn_fn"], L["hc_ffn_scale"], L["hc_ffn_base"], L["ffn_norm"])
        x = m.dense(xn, L) if i < c.n_dense else moe_c(m, L)(xn)
        if submit_early and (i + 1) % 4 == 0:
            # Let Metal execute these layers while Python constructs the rest of the verifier.
            mx.async_eval(x)
    hl, y, _ = hk(x, h, pc, P["hc_head_fn"], P["hc_head_scale"], P["hc_head_base"], P["norm"], head=True)
    if capture:
        caps.append(mx.mean(hl, axis=1))
    lg = P["lm_head"](y)
    r, t = P["mm_ranges"], P["mm_ts"]
    lg = (lg + t[0] * mx.maximum(r[0] - lg, 0) + t[1] * mx.maximum(lg - r[1], 0)
          + t[2] * mx.maximum(r[2] - lg, 0) ** 2 + t[3] * mx.maximum(lg - r[3], 0) ** 2)
    i_ = mx.argmax(lg, axis=-1)
    v_ = mx.take_along_axis(lg, i_[:, None], -1)[:, 0]
    cand = mx.stack([v_, (i_ + m.vocab_off).astype(F32)], -1)        # [T, 2]
    allc = m.comm.gather(cand[None]).reshape(-1, T, 2)                # [N, T, 2]
    best = mx.argmax(allc[:, :, 0], axis=0)                           # [T]
    out = mx.take_along_axis(allc[:, :, 1], best[None], 0)[0].astype(mx.int32)
    return out, (mx.concatenate(caps, -1) if capture else None)


def commit(m, cache, n):
    for L in m.P["layers"]:
        if not m.cfg.is_mla(L["i"]):
            hca_commit(m, L, cache.layers[L["i"]], n)
    cache.pos += n
