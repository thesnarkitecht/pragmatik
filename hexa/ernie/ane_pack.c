/* Scale and transpose one row-major feature block directly into a persistent FP16 ANE port. */
#include <arm_neon.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

static float scale_for(float peak) {
    if (peak <= 1) return 1;
    int exponent;
    float fraction = frexpf(peak, &exponent);
    return ldexpf(1, exponent - (fraction == 0.5f));
}

/* Take an owned copy before the next ANE dispatch reuses its output port.
   Check FP16 finiteness in the same pass and preserve the bits of signed zero and subnormals. */
int unpack_ane_half(const uint16_t *src, uint16_t *dst, int rows, int width, int tile) {
    if (rows < 1 || rows > tile || width < 1) return 0;
    uint16x8_t maximum = vdupq_n_u16(0);
    int r = 0;
    for (; r <= rows - 8; r += 8) {
        for (int c = 0; c < width; ++c) {
            uint16x8_t v = vld1q_u16(src + (size_t)c*tile+r);
            maximum = vmaxq_u16(maximum, vandq_u16(v, vdupq_n_u16(0x7fff)));
            uint16_t lane[8];
            vst1q_u16(lane, v);
            for (int i = 0; i < 8; ++i) dst[(size_t)(r+i)*width+c] = lane[i];
        }
    }
    if (vmaxvq_u16(maximum) >= 0x7c00) return 0;
    uint16_t tail_max = 0;
    for (; r < rows; ++r) {
        for (int c = 0; c < width; ++c) {
            uint16_t bits = src[(size_t)c*tile+r];
            dst[(size_t)r*width+c] = bits;
            uint16_t magnitude = bits & 0x7fff;
            if (magnitude > tail_max) tail_max = magnitude;
        }
    }
    return tail_max < 0x7c00;
}

/* Both APIs require positive rows <= tile, widths divisible by eight, and distinct buffers. */
float pack_ane_half(const uint16_t *src, __fp16 *dst, int rows, int width, int tile) {
    if (rows < 1 || rows > tile || width < 8 || width % 8) return 0;
    uint16x8_t maximum = vdupq_n_u16(0);
    for (int i = 0; i < rows * width; i += 8)
        maximum = vmaxq_u16(maximum, vandq_u16(vld1q_u16(src+i), vdupq_n_u16(0x7fff)));
    uint16_t bits = vmaxvq_u16(maximum);
    if (bits >= 0x7c00) return 0;
    __fp16 peak;
    memcpy(&peak, &bits, sizeof(peak));
    float scale = scale_for(peak);
    // Multiply in float so reciprocal scales below the normal FP16 range remain exact.
    for (int c = 0; c < width; c += 8) {
        for (int r = 0; r < rows; ++r) {
            float16x8_t v = vreinterpretq_f16_u16(vld1q_u16(src + r*width+c));
            float16x8_t out = vcombine_f16(vcvt_f16_f32(vmulq_n_f32(vcvt_f32_f16(vget_low_f16(v)),1/scale)),
                                          vcvt_f16_f32(vmulq_n_f32(vcvt_f32_f16(vget_high_f16(v)),1/scale)));
            __fp16 lane[8];
            vst1q_f16(lane,out);
            for (int k = 0; k < 8; ++k) dst[(c+k)*tile+r] = lane[k];
        }
        if (rows < tile)
            for (int k = 0; k < 8; ++k) memset(dst+(c+k)*tile+rows,0,(tile-rows)*sizeof(*dst));
    }
    return scale;
}

float pack_ane_float(const float *src, __fp16 *dst, int rows, int width, int tile) {
    if (rows < 1 || rows > tile || width < 8 || width % 8) return 0;
    uint32x4_t maximum = vdupq_n_u32(0);
    for (int i = 0; i < rows*width; i += 4)
        maximum = vmaxq_u32(maximum, vandq_u32(vreinterpretq_u32_f32(vld1q_f32(src+i)), vdupq_n_u32(0x7fffffff)));
    uint32_t bits = vmaxvq_u32(maximum);
    if (bits >= 0x7f800000) return 0;
    float peak;
    memcpy(&peak, &bits, sizeof(peak));
    float scale = scale_for(peak);
    if (!isfinite(scale)) return 0;
    for (int c = 0; c < width; c += 8) {
        for (int r = 0; r < rows; ++r) {
            const float *v = src+r*width+c;
            float16x8_t out = vcombine_f16(vcvt_f16_f32(vmulq_n_f32(vld1q_f32(v),1/scale)),
                                          vcvt_f16_f32(vmulq_n_f32(vld1q_f32(v+4),1/scale)));
            __fp16 lane[8];
            vst1q_f16(lane,out);
            for (int k = 0; k < 8; ++k) dst[(c+k)*tile+r] = lane[k];
        }
        if (rows < tile)
            for (int k = 0; k < 8; ++k) memset(dst+(c+k)*tile+rows,0,(tile-rows)*sizeof(*dst));
    }
    return scale;
}
