"""Fused Metal kernels for ERNIE 5.5 decode (one token).

mHC boundary between two sublayers, in two launches instead of ~60 MLX ops:
  hc_a: residual update of the previous sublayer (h' = post * x + comb^T h) fused with the 24 mixing
        dot products of the next mHC pre and the sum of squares. 24 threadgroups, one per mix row;
        each recomputes h' on the fly (it lives in cache) and threadgroup 0 writes it out.
  hc_b: one threadgroup: mixes -> pre / post / Sinkhorn comb, layer input sum_s pre_s h'_s, RMSNorm.
"""
from functools import lru_cache

import mlx.core as mx

F32 = mx.float32

_HC_A = """
    const uint g = threadgroup_position_in_grid.x;      // mix row (0..NMIX-1)
    const uint t = thread_position_in_threadgroup.x;
    const uint nt = threads_per_threadgroup.x;
    float post[4]; float comb[16];
    for (int i = 0; i < 4; i++) post[i] = pc[i];
    for (int i = 0; i < 16; i++) comb[i] = pc[4 + i];
    float acc = 0.f, ss = 0.f;
    for (uint k = t; k < 4 * D; k += nt) {
        const uint s = k / D, d = k - s * D;
        float v = post[s] * x[d];
        for (int src = 0; src < 4; src++) v += comb[src * 4 + s] * h[src * D + d];
        acc += v * fnT[g * 4 * D + k];
        ss += v * v;
        if (g == 0) hn[k] = v;
    }
    threadgroup float red[64];
    acc = simd_sum(acc); ss = simd_sum(ss);
    const uint w = t / 32, l = t % 32;
    if (l == 0) { red[w] = acc; red[32 + w] = ss; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
        float a = 0.f, b = 0.f;
        for (uint i = 0; i < nt / 32; i++) { a += red[i]; b += red[32 + i]; }
        mix[g] = a;
        if (g == 0) ssq[0] = b;
    }
"""

_HC_B = """
    const uint t = thread_position_in_threadgroup.x;
    const uint nt = threads_per_threadgroup.x;
    const float r = metal::sqrt(ssq[0] / float(4 * D)) + eps;
    float m[24];
    for (int i = 0; i < 24; i++) m[i] = mix[i] / r;
    float pre[4];
    for (int i = 0; i < 4; i++) pre[i] = 1.f / (1.f + metal::exp(-(m[i] * sc[0] + base[i]))) + hc_eps;
    if (t == 0) {
        for (int i = 0; i < 4; i++) pc[i] = 2.f / (1.f + metal::exp(-(m[4 + i] * sc[1] + base[4 + i])));
        float c[16];
        for (int s = 0; s < 4; s++) {               // c[src*4+dst]: softmax over dst
            float mx_ = -INFINITY;
            for (int d = 0; d < 4; d++) { c[s*4+d] = m[8 + s*4+d] * sc[2] + base[8 + s*4+d]; mx_ = metal::max(mx_, c[s*4+d]); }
            float z = 0.f;
            for (int d = 0; d < 4; d++) { c[s*4+d] = metal::exp(c[s*4+d] - mx_); z += c[s*4+d]; }
            for (int d = 0; d < 4; d++) c[s*4+d] = c[s*4+d] / z + hc_eps;
        }
        for (int it = 0; it < iters; it++) {
            if (it > 0) for (int s = 0; s < 4; s++) { float z = hc_eps; for (int d = 0; d < 4; d++) z += c[s*4+d]; for (int d = 0; d < 4; d++) c[s*4+d] /= z; }
            for (int d = 0; d < 4; d++) { float z = hc_eps; for (int s = 0; s < 4; s++) z += c[s*4+d]; for (int s = 0; s < 4; s++) c[s*4+d] /= z; }
        }
        for (int i = 0; i < 16; i++) pc[4 + i] = c[i];
    }
    float xs[8]; float q = 0.f;
    for (uint j = 0; j < D / nt; j++) {
        const uint d = t + j * nt;
        float v = 0.f;
        for (int s = 0; s < 4; s++) v += pre[s] * hn[s * D + d];
        xs[j] = v; q += v * v;
    }
    threadgroup float red[32];
    q = simd_sum(q);
    if (t % 32 == 0) red[t / 32] = q;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.f;
    for (uint i = 0; i < nt / 32; i++) tot += red[i];
    const float inv = metal::rsqrt(tot / float(D) + eps);
    for (uint j = 0; j < D / nt; j++) {
        const uint d = t + j * nt;
        xn[d] = xs[j] * inv * nw[d];
    }
"""


class HC:
    def __init__(self, D, eps, hc_eps, iters):
        hdr = f"constant uint D = {D}; constant float eps = {eps}f; constant float hc_eps = {hc_eps}f; constant int iters = {iters};"
        self.D = D
        self.a = mx.fast.metal_kernel(name="ernie_hc_a", input_names=["x", "h", "pc", "fnT"],
                                      output_names=["hn", "mix", "ssq"], source=_HC_A, header=hdr)
        self.b = mx.fast.metal_kernel(name="ernie_hc_b", input_names=["mix", "ssq", "hn", "sc", "base", "nw"],
                                      output_names=["xn", "pc"], source=_HC_B, header=hdr)

    def boundary(self, x, h, pc, fnT, sc, base, nw):
        """x [D] previous sublayer output, h [4, D] residual, pc [20] its post|comb.
        Returns new residual [4, D], normalized layer input [D], and this sublayer's post|comb [20]."""
        D = self.D
        nmix = fnT.shape[0]
        hn, mix, ssq = self.a(inputs=[x, h, pc, fnT], grid=(nmix * 256, 1, 1), threadgroup=(256, 1, 1),
                              output_shapes=[(4, D), (nmix,), (1,)], output_dtypes=[F32] * 3)
        xn, pc2 = self.b(inputs=[mix, ssq, hn, sc, base, nw], grid=(1024, 1, 1), threadgroup=(1024, 1, 1),
                         output_shapes=[(D,), (20,)], output_dtypes=[F32] * 2)
        return hn, xn, pc2

    def post_and_dots(self, x, h, pc, fnT):
        """Residual update plus dots only (for the final mHC head)."""
        D = self.D
        nmix = fnT.shape[0]
        return self.a(inputs=[x, h, pc, fnT], grid=(nmix * 256, 1, 1), threadgroup=(256, 1, 1),
                      output_shapes=[(4, D), (nmix,), (1,)], output_dtypes=[F32] * 3)


# --------------------------------------------------------------------------- one-launch mHC boundary
# 64 threadgroups x 256 threads, one element of the 4 x 4096 residual per thread. Every threadgroup
# writes its partial dot products; the last one to arrive (a counter that only grows) finishes:
# Sinkhorn, sum_s pre_s h_s and RMSNorm. Partials and the new residual are read back through
# coherent(device) pointers after a device-scope fence.
_HC_FUSED = """
    #define CD coherent(device) device
    const uint tg = threadgroup_position_in_grid.x;
    const uint row = threadgroup_position_in_grid.y;      // one token per grid row
    x += row * D; h += row * 4 * D; pc += row * 20; hn += row * 4 * D; xn += row * D; pcout += row * 20;
    part += row * NTG * (NMIX + 1);
    const uint t = thread_position_in_threadgroup.x;
    const uint lane = t % 32, sg = t / 32;
    const uint k = tg * 256 + t;                   // 0 .. 4D-1
    const uint s = k / D, d = k - s * D;
    float v = pc[s] * x[d];
    for (uint src = 0; src < 4; src++) v += pc[4 + src * 4 + s] * h[src * D + d];
    ((CD float*)hn)[k] = v;
    threadgroup float red[8 * (NMIX + 1)];
    float a[NMIX + 1];
    for (uint g = 0; g < NMIX; g++) a[g] = v * fn[k * NMIX + g];
    a[NMIX] = v * v;
    for (uint g = 0; g <= NMIX; g++) { float r = simd_sum(a[g]); if (lane == 0) red[sg * (NMIX + 1) + g] = r; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t <= NMIX) {
        float r = 0.f;
        for (uint i = 0; i < 8; i++) r += red[i * (NMIX + 1) + t];
        ((CD float*)part)[tg * (NMIX + 1) + t] = r;
    }
    threadgroup uint last;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (t == 0) {
        uint n = atomic_fetch_add_explicit((CD atomic_uint*)(ctr + row), 1u, memory_order_relaxed) + 1u;
        last = (n % NTG) == 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!last) return;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup float mix[NMIX + 1];
    threadgroup float coef[24];                    // pre[4] | post[4] | comb[16]
    {                                              // 8 lanes per mix value, NTG/8 coherent loads each
        const uint g = t / 8, sub = t % 8;
        float r = 0.f;
        if (g <= NMIX) for (uint i = sub; i < NTG; i += 8) r += ((CD float*)part)[i * (NMIX + 1) + g];
        r += simd_shuffle_xor(r, 1); r += simd_shuffle_xor(r, 2); r += simd_shuffle_xor(r, 4);
        if (g <= NMIX && sub == 0) mix[g] = r;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < 32) {                                  // one SIMD group; lane i < 16 owns comb[i / 4][i % 4]
        const float ms = mix[NMIX] / float(4 * D);
        const float scl = HEAD ? metal::rsqrt(ms + eps) : 1.f / (metal::sqrt(ms) + eps);
        if (t < 4) coef[t] = 1.f / (1.f + metal::exp(-(mix[t] * scl * sc[0] + base[t]))) + hc_eps;
        if (!HEAD) {
            if (t >= 4 && t < 8) coef[t] = 2.f / (1.f + metal::exp(-(mix[t] * scl * sc[1] + base[t])));
            const uint i = t & 15u;
            float c = mix[8 + i] * scl * sc[2] + base[8 + i];
            float m_ = metal::max(c, simd_shuffle_xor(c, 1)); m_ = metal::max(m_, simd_shuffle_xor(m_, 2));
            c = metal::exp(c - m_);
            float z = c + simd_shuffle_xor(c, 1); z += simd_shuffle_xor(z, 2);
            c = c / z + hc_eps;
            for (int it = 0; it < iters; it++) {
                if (it > 0) { float r = c + simd_shuffle_xor(c, 1); r += simd_shuffle_xor(r, 2); c = c / (r + hc_eps); }
                float q_ = c + simd_shuffle_xor(c, 4); q_ += simd_shuffle_xor(q_, 8); c = c / (q_ + hc_eps);
            }
            if (t < 16) coef[8 + i] = c;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!HEAD && t < 20) pcout[t] = coef[4 + t];
    float xs[D / 256]; float q = 0.f;
    for (uint j = 0; j < D / 256; j++) {
        const uint dd = t + j * 256;
        float vv = 0.f;
        for (uint ss_ = 0; ss_ < 4; ss_++) vv += coef[ss_] * ((CD float*)hn)[ss_ * D + dd];
        xs[j] = vv; q += vv * vv;
    }
    q = simd_sum(q);
    threadgroup float red2[8];
    if (lane == 0) red2[sg] = q;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.f;
    for (uint i = 0; i < 8; i++) tot += red2[i];
    const float inv = metal::rsqrt(tot / float(D) + eps);
    for (uint j = 0; j < D / 256; j++) { const uint dd = t + j * 256; xn[dd] = xs[j] * inv * nw[dd]; }
"""


class HCFused:
    """One launch per mHC boundary (and one for the mHC head)."""

    def __init__(self, D, eps, hc_eps, iters):
        self.D = D
        self.ntg = 4 * D // 256
        self.ctr = {}
        def make(nmix, head):
            hdr = (f"constant uint D = {D}; constant float eps = {eps}f; constant float hc_eps = {hc_eps}f; "
                   f"constant int iters = {iters}; constant uint NMIX = {nmix}; constant uint NTG = {self.ntg}; "
                   f"constant bool HEAD = {'true' if head else 'false'};")
            return mx.fast.metal_kernel(name=f"ernie_hc_fused_{nmix}", input_names=["x", "h", "pc", "fn", "sc", "base", "nw", "ctr"],
                                        output_names=["hn", "xn", "pcout", "part"], source=_HC_FUSED, header=hdr,
                                        atomic_outputs=False)
        self.k24 = make(24, False)
        self.k4 = make(4, True)
        self.counter = mx.zeros((64,), mx.uint32)      # grows forever; mutated in place by the kernels
        mx.eval(self.counter)

    def __call__(self, x, h, pc, fn, sc, base, nw, head=False):
        """x [T, D], h [T, 4, D], pc [T, 20] (or the unbatched [D], [4, D], [20])."""
        k = self.k4 if head else self.k24
        nm = 4 if head else 24
        T = x.shape[0] if x.ndim == 2 else 1
        assert T <= 64
        hn, xn, pc2, _ = k(inputs=[x, h, pc, fn, sc, base, nw, self.counter], grid=(self.ntg * 256, T, 1),
                           threadgroup=(256, 1, 1),
                           output_shapes=[h.shape, x.shape, pc.shape, (T * self.ntg * (nm + 1),)],
                           output_dtypes=[F32] * 4)
        return hn, xn, pc2


# --------------------------------------------------------------------------- batched GEMV (1..8 rows)
# MLX switches to its tiled matrix kernel above one row, which at 8 rows costs ~4x a single row even
# though the weights are read once. These kernels read every weight byte once and apply it to all
# rows: each SIMD group owns 4 output rows, each lane 16 weight bytes per step.

def _e4m3_lut():
    import numpy as np
    v = []
    for u in range(256):
        s = -1.0 if u & 0x80 else 1.0
        e, m = (u >> 3) & 0xF, u & 7
        if e == 15 and m == 7:
            v.append(float("nan")); continue
        v.append(s * (m / 8.0 * 2.0 ** -6 if e == 0 else (1 + m / 8.0) * 2.0 ** (e - 7)))
    return "constant float E4M3[256] = {" + ",".join(repr(x) if x == x else "NAN" for x in v) + "};"


_FP4 = "constant float E2M1[16] = {0.f,0.5f,1.f,1.5f,2.f,3.f,4.f,6.f,-0.f,-0.5f,-1.f,-1.5f,-2.f,-3.f,-4.f,-6.f};"

_GEMV_HDR = r"""
inline float e8m0(uchar s) { return as_type<float>(uint(s) << 23); }
"""

_QMV8 = """
    // x [M, K] f32, w [N, K/4] u32 (e4m3 bytes), s [N, K/32] u8 -> y [M, N]
    // e4m3 -> half by moving the bits (value * 2^-8), the 2^8 is folded into the block scale.
    const uint sgi = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint row0 = (threadgroup_position_in_grid.x * 4 + sgi) * 4;
    float acc[4][MM];
    for (uint r = 0; r < 4; r++) for (uint m = 0; m < MM; m++) acc[r][m] = 0.f;
    for (uint k0 = lane * 8; k0 < K; k0 += 256) {
        float4 xa[MM], xb[MM];
        for (uint m = 0; m < MM; m++) {
            const device float4* xp = (const device float4*)(x + m * K + k0);
            xa[m] = xp[0]; xb[m] = xp[1];
        }
        for (uint r = 0; r < 4; r++) {
            const uint row = row0 + r;
            if (row >= N) break;
            const uint2 wd = *(const device uint2*)((const device uchar*)w + row * K + k0);
            const float sc = e8m0(s[row * (K / 32) + k0 / 32]) * 256.f;
            // 4 bytes -> 4 halves: sign to bit 15, exponent+mantissa to bits 7..13
            const uint lo = wd.x, hi = wd.y;
            const uint l01 = ((lo & 0x80u) << 8) | ((lo & 0x7Fu) << 7) | ((lo & 0x8000u) << 16) | ((lo & 0x7F00u) << 15);
            const uint l23 = ((lo & 0x800000u) >> 8) | ((lo & 0x7F0000u) >> 9) | (lo & 0x80000000u) | ((lo & 0x7F000000u) >> 1);
            const uint h01 = ((hi & 0x80u) << 8) | ((hi & 0x7Fu) << 7) | ((hi & 0x8000u) << 16) | ((hi & 0x7F00u) << 15);
            const uint h23 = ((hi & 0x800000u) >> 8) | ((hi & 0x7F0000u) >> 9) | (hi & 0x80000000u) | ((hi & 0x7F000000u) >> 1);
            const float4 wa = float4(float2(as_type<half2>(l01)), float2(as_type<half2>(l23))) * sc;
            const float4 wb2 = float4(float2(as_type<half2>(h01)), float2(as_type<half2>(h23))) * sc;
            for (uint m = 0; m < MM; m++) acc[r][m] += dot(wa, xa[m]) + dot(wb2, xb[m]);
        }
    }
    for (uint r = 0; r < 4; r++) {
        const uint row = row0 + r;
        for (uint m = 0; m < MM; m++) {
            float v = simd_sum(acc[r][m]);
            if (lane == 0 && row < N) y[m * N + row] = v;
        }
    }
"""

_QMV_BF16 = """
    // x [M, K] f32, w [N, K] bf16 -> y [M, N] f32
    const uint sgi = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint row0 = (threadgroup_position_in_grid.x * 4 + sgi) * 4;
    float acc[4][MM];
    for (uint r = 0; r < 4; r++) for (uint m = 0; m < MM; m++) acc[r][m] = 0.f;
    for (uint k0 = lane * 8; k0 < K; k0 += 256) {
        float xv[MM][8];
        for (uint m = 0; m < MM; m++) {
            const device float4* xp = (const device float4*)(x + m * K + k0);
            float4 a = xp[0], b = xp[1];
            xv[m][0]=a.x; xv[m][1]=a.y; xv[m][2]=a.z; xv[m][3]=a.w; xv[m][4]=b.x; xv[m][5]=b.y; xv[m][6]=b.z; xv[m][7]=b.w;
        }
        for (uint r = 0; r < 4; r++) {
            const uint row = row0 + r;
            if (row >= N) break;
            const device bfloat4* wp = (const device bfloat4*)(w + row * K + k0);
            const float4 w0 = float4(wp[0]), w1 = float4(wp[1]);
            for (uint m = 0; m < MM; m++)
                acc[r][m] += w0.x*xv[m][0] + w0.y*xv[m][1] + w0.z*xv[m][2] + w0.w*xv[m][3]
                           + w1.x*xv[m][4] + w1.y*xv[m][5] + w1.z*xv[m][6] + w1.w*xv[m][7];
        }
    }
    for (uint r = 0; r < 4; r++) {
        const uint row = row0 + r;
        for (uint m = 0; m < MM; m++) {
            float v = simd_sum(acc[r][m]);
            if (lane == 0 && row < N) y[m * N + row] = v;
        }
    }
"""

_GQMV4 = """
    // pairs: x row xi[p], expert ei[p]; w [E, N, K/8] u32 (e2m1 nibbles), s [E, N, K/32] u8 -> y [P, N]
    const uint sgi = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint row0 = (threadgroup_position_in_grid.x * 4 + sgi) * 4;
    const uint p = threadgroup_position_in_grid.y;
    const uint e = ei[p];
    const device float* xr = x + xi[p] * K;
    const device uchar* wb = (const device uchar*)w + (ulong)e * N * (K / 2);
    const device uchar* sb = s + (ulong)e * N * (K / 32);
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (uint k0 = lane * 32; k0 < K; k0 += 1024) {          // 32 elements = 16 bytes = one scale group
        float xv[32];
        const device float4* xp = (const device float4*)(xr + k0);
        for (uint q = 0; q < 8; q++) { float4 v = xp[q]; xv[4*q] = v.x; xv[4*q+1] = v.y; xv[4*q+2] = v.z; xv[4*q+3] = v.w; }
        for (uint r = 0; r < 4; r++) {
            const uint row = row0 + r;
            if (row >= N) break;
            const uint4 b = *(const device uint4*)(wb + row * (K / 2) + k0 / 2);
            const float sc = e8m0(sb[row * (K / 32) + k0 / 32]);
            float a = 0.f;
            uint words[4] = {b.x, b.y, b.z, b.w};
            for (uint q = 0; q < 4; q++)
                for (uint j = 0; j < 8; j++) a += E2M1[(words[q] >> (4 * j)) & 15u] * xv[q * 8 + j];
            acc[r] += a * sc;
        }
    }
    for (uint r = 0; r < 4; r++) {
        const uint row = row0 + r;
        float v = simd_sum(acc[r]);
        if (lane == 0 && row < N) y[p * N + row] = v;
    }
"""


class Gemv:
    """Batched GEMV for 1..8 rows: mxfp8, bf16, and gathered mxfp4 (experts)."""

    def __init__(self):
        self.k8, self.kb = {}, {}
        self.g4 = None

    def _k8(self, M):
        if M not in self.k8:
            self.k8[M] = mx.fast.metal_kernel(name=f"ernie_qmv8_{M}", input_names=["x", "w", "s"], output_names=["y"],
                                              source=_QMV8.replace("MM", str(M)), header=_GEMV_HDR + _e4m3_lut())
        return self.k8[M]

    def _kb(self, M):
        if M not in self.kb:
            self.kb[M] = mx.fast.metal_kernel(name=f"ernie_qmvbf_{M}", input_names=["x", "w"], output_names=["y"],
                                              source=_QMV_BF16.replace("MM", str(M)), header=_GEMV_HDR)
        return self.kb[M]

    def mxfp8(self, x, w, s):
        M, K = x.shape
        N = w.shape[0]
        return self._k8(M)(inputs=[x, w, s], template=[("K", K), ("N", N)], grid=((N + 15) // 16 * 128, 1, 1),
                           threadgroup=(128, 1, 1), output_shapes=[(M, N)], output_dtypes=[F32])[0]

    def bf16(self, x, w):
        M, K = x.shape
        N = w.shape[0]
        return self._kb(M)(inputs=[x, w], template=[("K", K), ("N", N)], grid=((N + 15) // 16 * 128, 1, 1),
                           threadgroup=(128, 1, 1), output_shapes=[(M, N)], output_dtypes=[F32])[0]

    def mxfp4_gather(self, x, xi, ei, w, s):
        """x [R, K]; pair p uses row xi[p] and expert ei[p]; w [E, N, K/8] u32; -> [P, N]."""
        if self.g4 is None:
            self.g4 = mx.fast.metal_kernel(name="ernie_gqmv4", input_names=["x", "xi", "ei", "w", "s"], output_names=["y"],
                                           source=_GQMV4, header=_GEMV_HDR + _FP4)
        K = x.shape[1]
        N = w.shape[1]
        P = ei.shape[0]
        return self.g4(inputs=[x, xi, ei, w, s], template=[("K", K), ("N", N)], grid=((N + 15) // 16 * 128, P, 1),
                       threadgroup=(128, 1, 1), output_shapes=[(P, N)], output_dtypes=[F32])[0]


# --------------------------------------------------------------------------- 8-row GEMV on simdgroup 8x8 MMA
# C[n, m] = sum_k W[n, k] X[m, k] for 8 weight rows n per SIMD group, all 8 rows m of x (zero-padded
# if fewer). Lane layout of an 8x8 simdgroup matrix: lane l holds (fm, fn) and (fm, fn + 1) with
# fm = (q & 4) + ((l / 2) % 4), fn = (q & 2) * 2 + (l % 2) * 2, q = l / 4.
_MMA8_FP8 = """
    // split-K: the NSG SIMD groups of a threadgroup share 8 weight rows and take every NSG-th 32-chunk
    const uint sgi = simdgroup_index_in_threadgroup, l = thread_index_in_simdgroup;
    // Each y-grid tile handles one independent projection group of every row.
    const uint group = threadgroup_position_in_grid.y;
    w += group * N * (K / 4);
    s += group * N * (K / 32);
    x += group * K;
    y += group * N;
    const uint n0 = threadgroup_position_in_grid.x * 8;
    const uint q = l / 4, fm = (q & 4) + ((l / 2) % 4), fn = (q & 2) * 2 + (l % 2) * 2;
    simdgroup_float8x8 C = simdgroup_float8x8(0.f), Wt, Xt;
    const device uchar* wrow = (const device uchar*)w + (n0 + fm) * K;
    const device uchar* srow = s + (n0 + fm) * (K / 32);
    for (uint k = sgi * 32; k < K; k += 32 * NSG) {
        const float sc = as_type<float>(uint(srow[k / 32]) << 23) * 256.f;
        const uint4 wd = *(const device uint4*)(wrow + k);             // 16 bytes is not enough: two loads
        const uint4 wd2 = *(const device uint4*)(wrow + k + 16);
        uint words[8] = {wd.x, wd.y, wd.z, wd.w, wd2.x, wd2.y, wd2.z, wd2.w};
        for (uint t = 0; t < 4; t++) {                                   // four 8-wide k tiles
            const uint kk = t * 8 + fn;                                  // byte index within the 32
            const uint word = words[kk / 4], sh = (kk % 4) * 8;
            const uint b0 = (word >> sh) & 0xFFu, b1 = (word >> (sh + 8)) & 0xFFu;
            const uint hb = ((b0 & 0x80u) << 8) | ((b0 & 0x7Fu) << 7) | ((b1 & 0x80u) << 24) | ((b1 & 0x7Fu) << 23);
            const float2 wv = float2(as_type<half2>(hb)) * sc;
            thread auto& we = Wt.thread_elements();
            we[0] = wv.x; we[1] = wv.y;
            // Xt[k][m] = x[m][k]: rows of Xt are k (fm), columns m (fn, fn+1)
            const uint xk = k + t * 8 + fm;
            thread auto& xe = Xt.thread_elements();
            xe[0] = fn < MM ? x[fn * GROUPS * K + xk] : 0.f;
            xe[1] = fn + 1 < MM ? x[(fn + 1) * GROUPS * K + xk] : 0.f;
            simdgroup_multiply_accumulate(C, Wt, Xt, C);
        }
    }
    threadgroup float red[NSG][64];
    thread auto& ce = C.thread_elements();
    red[sgi][fm * 8 + fn] = ce[0]; red[sgi][fm * 8 + fn + 1] = ce[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgi == 0) {
        for (uint j = 0; j < 2; j++) {
            const uint e_ = fm * 8 + fn + j;
            float v = 0.f;
            for (uint g_ = 0; g_ < NSG; g_++) v += red[g_][e_];
            if (fn + j < MM) {
                const uint offset = (fn + j) * GROUPS * N + n0 + fm;
                #ifdef ERNIE_GATE
                v *= 1.0f / (1.0f + metal::exp(-gate[group * N + offset]));
                #endif
                y[offset] = v;
            }
        }
    }
"""


_MMA8_BF16 = """
    const uint sgi = simdgroup_index_in_threadgroup, l = thread_index_in_simdgroup;
    const uint n0 = threadgroup_position_in_grid.x * 8;
    const uint q = l / 4, fm = (q & 4) + ((l / 2) % 4), fn = (q & 2) * 2 + (l % 2) * 2;
    simdgroup_float8x8 C = simdgroup_float8x8(0.f), Wt, Xt;
    const device bfloat* wrow = w + (n0 + fm) * K;
    for (uint k = sgi * 32; k < K; k += 32 * NSG) {
        for (uint t = 0; t < 4; t++) {
            const float2 wv = float2(*(const device bfloat2*)(wrow + k + t * 8 + fn));
            thread auto& we = Wt.thread_elements();
            we[0] = wv.x; we[1] = wv.y;
            const uint xk = k + t * 8 + fm;
            thread auto& xe = Xt.thread_elements();
            xe[0] = fn < MM ? x[fn * K + xk] : 0.f;
            xe[1] = fn + 1 < MM ? x[(fn + 1) * K + xk] : 0.f;
            simdgroup_multiply_accumulate(C, Wt, Xt, C);
        }
    }
    threadgroup float red[NSG][64];
    thread auto& ce = C.thread_elements();
    red[sgi][fm * 8 + fn] = ce[0]; red[sgi][fm * 8 + fn + 1] = ce[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgi == 0) {
        for (uint j = 0; j < 2; j++) {
            const uint e_ = fm * 8 + fn + j;
            float v = 0.f;
            for (uint g_ = 0; g_ < NSG; g_++) v += red[g_][e_];
            if (fn + j < MM) y[(fn + j) * N + n0 + fm] = v;
        }
    }
"""


class Gemv8:
    """Up to 8 rows times an mxfp8 or bf16 matrix with simdgroup MMA (split-K over NSG SIMD groups)."""

    def __init__(self, nsg=8):
        self.nsg = nsg
        self.k = {}
        self.kb = {}

    def bf16(self, x, w):
        M, K = x.shape
        N = w.shape[0]
        if M not in self.kb:
            self.kb[M] = mx.fast.metal_kernel(name=f"ernie_mma8_bf16_{M}", input_names=["x", "w"], output_names=["y"],
                                              source=_MMA8_BF16.replace("MM", str(M)).replace("NSG", str(self.nsg)),
                                              header="#include <metal_simdgroup_matrix>\n")
        return self.kb[M](inputs=[x, w], template=[("K", K), ("N", N)], grid=(N // 8 * 32 * self.nsg, 1, 1),
                          threadgroup=(32 * self.nsg, 1, 1), output_shapes=[(M, N)], output_dtypes=[F32])[0]

    def mxfp8(self, x, w, s, gate=None):
        M, K = x.shape[0], x.shape[-1]
        groups = x.shape[1] if x.ndim == 3 else 1
        N = w.shape[-2]
        gated = gate is not None
        key = M, gated
        if key not in self.k:
            header = "#include <metal_simdgroup_matrix>\n"
            inputs = ["x", "w", "s"]
            if gated:
                inputs.append("gate")
                header += "#define ERNIE_GATE 1\n"
            self.k[key] = mx.fast.metal_kernel(
                name=f"ernie_mma8_fp8_{M}_{int(gated)}", input_names=inputs, output_names=["y"],
                source=_MMA8_FP8.replace("MM", str(M)).replace("NSG", str(self.nsg)), header=header)
        inputs = [x, w, s, gate] if gated else [x, w, s]
        return self.k[key](inputs=inputs, template=[("K", K), ("N", N), ("GROUPS", groups)],
                           grid=(N // 8 * 32 * self.nsg, groups, 1), threadgroup=(32 * self.nsg, 1, 1),
                           output_shapes=[(*x.shape[:-1], N)], output_dtypes=[F32])[0]


# Prompt tiles use one SIMD group per token for all Sinkhorn iterations.

@lru_cache(maxsize=1)
def coefficients_kernel():
    return mx.fast.metal_kernel(
        name="ernie_prompt_hc_coefficients",
        input_names=["mix", "scale", "base", "eps"], output_names=["out"], source="""
        const uint token = thread_position_in_grid.x / 32;
        const uint lane = thread_index_in_simdgroup;
        const uint i = lane & 15;
        mix += token * 24;
        out += token * 24;
        if (lane < 4) {
            out[lane] = 1.f / (1.f + metal::exp(-(mix[lane] * scale[0] + base[lane]))) + eps;
            out[4 + lane] = 2.f / (1.f + metal::exp(-(mix[4 + lane] * scale[1] + base[4 + lane])));
        }
        float c = mix[8 + i] * scale[2] + base[8 + i];
        float maximum = max(c, simd_shuffle_xor(c, 1));
        maximum = max(maximum, simd_shuffle_xor(maximum, 2));
        c = metal::exp(c - maximum);
        float row = c + simd_shuffle_xor(c, 1);
        row += simd_shuffle_xor(row, 2);
        c = c / row + eps;
        for (uint it = 0; it < ITERS; ++it) {
            if (it != 0) {
                row = c + simd_shuffle_xor(c, 1);
                row += simd_shuffle_xor(row, 2);
                c /= row + eps;
            }
            float column = c + simd_shuffle_xor(c, 4);
            column += simd_shuffle_xor(column, 8);
            c /= column + eps;
        }
        if (lane < 16) out[8 + i] = c;
    """)


def hc_coefficients(mix, scale, base, eps, iterations):
    rows = mix.shape[0]
    result = coefficients_kernel()(
        inputs=[mix, scale, base, mx.array(eps, mx.float32)], template=[("ITERS", iterations)],
        grid=(rows * 32, 1, 1), threadgroup=(128, 1, 1),
        output_shapes=[(rows, 24)], output_dtypes=[mx.float32])[0]
    return result[:, :4], result[:, 4:8], result[:, 8:].reshape(rows, 4, 4)


@lru_cache(maxsize=1)
def residual_kernel():
    return mx.fast.metal_kernel(
        name="ernie_prompt_hc_residual", input_names=["x", "hidden", "post", "comb"], output_names=["out"],
        source="""
        const uint d = thread_position_in_grid.x;
        const uint t = threadgroup_position_in_grid.y;
        const device float4* h = (const device float4*)hidden + t * 4 * W + d;
        const float4 input = ((const device float4*)x)[t * W + d];
        const float4 h0 = h[0], h1 = h[W], h2 = h[2 * W], h3 = h[3 * W];
        device float4* dst = (device float4*)out + t * 4 * W + d;
        for (uint stream = 0; stream < 4; ++stream) {
            const device float* c = comb + 16 * t + stream;
            float4 v = h0 * c[0] + h1 * c[4] + h2 * c[8] + h3 * c[12];
            dst[stream * W] = v + input * post[t * 4 + stream];
        }
    """)


def hc_residual(x, h, post, comb):
    rows, _, width = h.shape
    return residual_kernel()(
        inputs=[x, h, post, comb], template=[("W", width // 4)],
        grid=(width // 4, rows, 1), threadgroup=(min(width // 4, 256), 1, 1),
        output_shapes=[h.shape], output_dtypes=[mx.float32])[0]
