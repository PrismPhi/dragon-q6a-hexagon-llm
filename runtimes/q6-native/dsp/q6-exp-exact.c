#include "q6-binary32-finite.h"
/* Exact HVX exponential + fused L1-chunked IEEE FP32 row sum.
 * Splitting ieee_sub and Q31 quadratic exp across a tiny L1-hot buffer
 * eliminates HVX register spills, enables hardware loop0 in both passes,
 * and preserves exact left-to-right IEEE FP32 row summation order. */
#include "q6-hvx.h"
#include "q6-vector.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static int32_t exp_coefficients[1024] __attribute__((aligned(128)));
static unsigned exp_initialized;

void q6_exp_exact_prepare(uint8_t *vtcm_area) {
    if (!vtcm_area) return;
    if (!exp_initialized) {
        const double step = 0.693147180559945309417232121458176568 / 256.0;
        for (unsigned i = 0; i < 256; ++i) {
            double base = exp2(-((double)i + 0.5) / 256.0) * 2147483648.0;
            uint32_t c0 = (uint32_t)llrint(base);
            memcpy(exp_coefficients + i, &c0, 4);
            exp_coefficients[256 + i] = (int32_t)llrint(-step * base);
            exp_coefficients[512 + i] = (int32_t)llrint(step * step * 0.5 * base);
        }
        exp_initialized = 1;
    }
    memcpy(vtcm_area, exp_coefficients, sizeof(exp_coefficients));
}

static inline __attribute__((always_inline)) HVX_Vector ieee_sub_vec(HVX_Vector left, HVX_Vector right) {
    HVX_Vector zero = Q6_V_vzero(), one = Q6_V_vsplat_R(1), signbit = Q6_V_vsplat_R(0x80000000u);
    HVX_Vector a = Q6_V_vand_VV(left, Q6_V_vsplat_R(0x7fffffff)), b = Q6_V_vand_VV(right, Q6_V_vsplat_R(0x7fffffff));
    HVX_VectorPred swap = Q6_Q_vcmp_gt_VuwVuw(b, a);
    HVX_VectorPred same = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(Q6_V_vxor_VV(left, right), signbit), zero);
    HVX_Vector big = Q6_V_vmux_QVV(swap, b, a), small = Q6_V_vmux_QVV(swap, a, b);
    HVX_Vector eb = Q6_Vuw_vlsr_VuwR(big, 23), es = Q6_Vuw_vlsr_VuwR(small, 23);
    HVX_Vector mb = Q6_V_vor_VV(Q6_V_vand_VV(big, Q6_V_vsplat_R(0x7fffff)),
                                Q6_V_vand_QR(Q6_Q_not_Q(Q6_Q_vcmp_eq_VwVw(eb, zero)), 0x800000));
    HVX_Vector ms = Q6_V_vor_VV(Q6_V_vand_VV(small, Q6_V_vsplat_R(0x7fffff)),
                                Q6_V_vand_QR(Q6_Q_not_Q(Q6_Q_vcmp_eq_VwVw(es, zero)), 0x800000));
    eb = Q6_Vw_vmax_VwVw(eb, one);
    es = Q6_Vw_vmax_VwVw(es, one);
    HVX_Vector distance = Q6_Vw_vmin_VwVw(Q6_Vw_vsub_VwVw(eb, es), Q6_V_vsplat_R(31));
    mb = Q6_Vw_vasl_VwR(mb, 3);
    ms = Q6_Vw_vasl_VwR(ms, 3);
    HVX_Vector discarded = Q6_V_vand_VV(ms, Q6_Vw_vsub_VwVw(Q6_Vw_vasl_VwVw(one, distance), one));
    ms = Q6_V_vor_VV(Q6_Vw_vasr_VwVw(ms, distance),
                     Q6_V_vand_QR(Q6_Q_not_Q(Q6_Q_vcmp_eq_VwVw(discarded, zero)), 1));
    HVX_Vector magnitude = Q6_V_vmux_QVV(same, Q6_Vw_vsub_VwVw(mb, ms), Q6_Vw_vadd_VwVw(mb, ms));
    HVX_Vector leading = Q6_Vuw_vcl0_Vuw(magnitude);
    HVX_Vector shift = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(8), leading);
    HVX_Vector positive = Q6_Vw_vmax_VwVw(shift, one);
    HVX_Vector whole = Q6_Vw_vasr_VwVw(magnitude, positive);
    HVX_Vector half = Q6_Vw_vasl_VwVw(one, Q6_Vw_vsub_VwVw(positive, one));
    HVX_Vector bias = Q6_Vw_vadd_VwVw(Q6_Vw_vsub_VwVw(half, one), Q6_V_vand_VV(whole, one));
    HVX_Vector rounded = Q6_Vw_vasr_VwVw(Q6_Vw_vadd_VwVw(magnitude, bias), positive);
    HVX_Vector exact = Q6_Vw_vasl_VwVw(magnitude, Q6_Vw_vmax_VwVw(Q6_Vw_vsub_VwVw(zero, shift), zero));
    HVX_Vector mantissa = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(shift, zero), rounded, exact);
    HVX_VectorPred carry = Q6_Q_vcmp_gt_VuwVuw(mantissa, Q6_V_vsplat_R(0xffffff));
    mantissa = Q6_V_vmux_QVV(carry, Q6_Vuw_vlsr_VuwR(mantissa, 1), mantissa);
    HVX_Vector exponent = Q6_Vw_vadd_VwVw(Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(eb, Q6_V_vsplat_R(5)), leading),
                                          Q6_V_vand_QR(carry, 1));
    HVX_Vector packed = Q6_V_vor_VV(Q6_Vw_vasl_VwR(exponent, 23), Q6_V_vand_VV(mantissa, Q6_V_vsplat_R(0x7fffff)));
    HVX_Vector sub_shift = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(Q6_Vw_vsub_VwVw(one, exponent), zero), Q6_V_vsplat_R(31));
    packed = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(one, exponent), Q6_Vw_vasr_VwVw(mantissa, sub_shift), packed);
    packed = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(exponent, Q6_V_vsplat_R(254)), Q6_V_vsplat_R(0x7f800000), packed);
    HVX_Vector left_sign = Q6_V_vand_VV(left, signbit), right_sign = Q6_V_vand_VV(right, signbit);
    HVX_Vector sign = Q6_V_vmux_QVV(same, Q6_V_vmux_QVV(swap, Q6_V_vxor_VV(right_sign, signbit), left_sign), left_sign);
    sign = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(magnitude, zero), Q6_V_vmux_QVV(same, zero, left_sign), sign);
    packed = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(magnitude, zero), zero, packed);
    return Q6_V_vor_VV(packed, sign);
}

static inline __attribute__((always_inline)) HVX_Vector multiply_fraction(HVX_Vector a, HVX_Vector b) {
    HVX_Vector q31 = Q6_Vw_vasl_VwR(b, 7);
    HVX_Vector result = Q6_Vw_vmpyoacc_VwVwVh_s1_rnd_sat_shift(Q6_Vw_vmpye_VwVuh(a, q31), a, q31);
    HVX_Vector low = Q6_Vw_vadd_VwVw(Q6_Vw_vmpyie_VwVuh(a, b), Q6_Vw_vasl_VwR(Q6_Vw_vmpyio_VwVh(a, b), 16));
    HVX_Vector tie = Q6_V_vand_QR(Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(low, Q6_V_vsplat_R(0xffffff)), Q6_V_vsplat_R(0x800000)), 1);
    return Q6_Vw_vsub_VwVw(result, Q6_V_vand_VV(tie, Q6_V_vand_VV(result, Q6_V_vsplat_R(1))));
}

static inline __attribute__((always_inline)) HVX_Vector exp_exact_vec(uint8_t *vtcm_area, HVX_Vector x, unsigned worker) {
    HVX_Vector zero = Q6_V_vzero(), one = Q6_V_vsplat_R(1), absolute = Q6_V_vand_VV(x, Q6_V_vsplat_R(0x7fffffff));
    HVX_Vector mantissa = Q6_V_vor_VV(Q6_V_vand_VV(absolute, Q6_V_vsplat_R(0x7fffff)), Q6_V_vsplat_R(0x800000));
    HVX_Vector low_m = Q6_V_vand_VV(mantissa, Q6_V_vsplat_R(65535)), high_m = Q6_Vuw_vlsr_VuwR(mantissa, 16);
    const uint32_t constant = 3098164009u;
    HVX_Vector p00 = Q6_Vuw_vmpye_VuhRuh(low_m, constant & 65535u);
    HVX_Vector middle = Q6_Vw_vadd_VwVw(Q6_Vuw_vlsr_VuwR(p00, 16), Q6_Vuw_vmpye_VuhRuh(low_m, constant >> 16));
    middle = Q6_Vw_vadd_VwVw(middle, Q6_Vuw_vmpye_VuhRuh(high_m, constant & 65535u));
    HVX_Vector low = Q6_V_vor_VV(Q6_Vw_vasl_VwR(middle, 16), Q6_V_vand_VV(p00, Q6_V_vsplat_R(65535)));
    HVX_Vector high = Q6_Vw_vadd_VwVw(Q6_Vuw_vlsr_VuwR(middle, 16), Q6_Vuw_vmpye_VuhRuh(high_m, constant >> 16));
    HVX_Vector shift = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(149), Q6_Vuw_vlsr_VuwR(absolute, 23));
    HVX_VectorPred wide = Q6_Q_vcmp_gt_VwVw(Q6_V_vsplat_R(32), shift);
    HVX_Vector fraction = Q6_V_vmux_QVV(
        wide,
        Q6_V_vor_VV(Q6_Vw_vlsr_VwVw(low, shift), Q6_Vw_vasl_VwVw(high, Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(32), shift))),
        Q6_Vw_vlsr_VwVw(high, Q6_Vw_vsub_VwVw(shift, Q6_V_vsplat_R(32))));
    HVX_Vector integer = Q6_V_vmux_QVV(wide, Q6_Vw_vlsr_VwVw(high, shift), zero);
    HVX_Vector index = Q6_Vw_vasl_VwR(Q6_Vuw_vlsr_VuwR(fraction, 24), 2);
    HVX_Vector t = Q6_Vw_vsub_VwVw(Q6_V_vand_VV(fraction, Q6_V_vsplat_R(0xffffff)), Q6_V_vsplat_R(0x800000));
    HVX_Vector *scratch = (HVX_Vector *)(vtcm_area + 4096 + worker * 512), c[3];
    for (unsigned i = 0; i < 3; ++i) {
        Q6_vgather_ARMVw(scratch + i, (int)(uintptr_t)vtcm_area, 4095, Q6_Vw_vadd_VwVw(index, Q6_V_vsplat_R(i * 1024)));
        c[i] = scratch[i];
    }
    HVX_Vector value = Q6_Vw_vadd_VwVw(c[1], multiply_fraction(c[2], t));
    value = Q6_Vw_vadd_VwVw(c[0], multiply_fraction(value, t));
    HVX_Vector top = Q6_Vuw_vlsr_VuwR(value, 7), tail = Q6_V_vand_VV(value, Q6_V_vsplat_R(127));
    HVX_Vector increment = Q6_V_vand_QR(Q6_Q_vcmp_gt_VwVw(tail, Q6_V_vsplat_R(64)), 1);
    increment = Q6_V_vor_VV(increment, Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(tail, Q6_V_vsplat_R(64)), Q6_V_vand_VV(top, one), zero));
    HVX_Vector bits = Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwR(Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(125), integer), 23), Q6_Vw_vadd_VwVw(top, increment));
    return Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(Q6_V_vsplat_R(0x33000000), absolute), Q6_V_vsplat_R(0x3f800000), bits);
}

static __attribute__((noinline)) void exp_sub_chunk(const float *restrict src, float *restrict dst, unsigned vecs, float maximum) {
    HVX_Vector vmax = q6_splat(maximum);
    for (unsigned v = 0; v < vecs; ++v) {
        *(HVX_Vector *)(dst + v * 32) = ieee_sub_vec(*(const HVX_UVector *)(src + v * 32), vmax);
    }
}

static __attribute__((noinline)) void exp_fixup_chunk(const float *restrict x_buf, float *restrict row, unsigned elems) {
    for (unsigned k = 0; k < elems; ++k) {
        float x = x_buf[k];
        if (x > 0.0f || x != x) {
            row[k] = expf(x);
        } else if (x < -80.0f) {
            uint32_t ux;
            memcpy(&ux, &x, 4);
            row[k] = (x >= -104.0f && ux < 0xff800001u) ? expf(x) : (ux > 0xff800000u ? expf(x) : 0.0f);
        }
    }
}

static __attribute__((noinline)) unsigned exp_eval_chunk(uint8_t *vtcm_area, unsigned worker, const float *restrict x_buf,
                                                         float *restrict row, unsigned vecs, float *restrict chunk_sum) {
    HVX_Vector zero = Q6_V_vzero(), abs_mask = Q6_V_vsplat_R(0x7fffffff), v80_bits = Q6_V_vsplat_R(0x42a00000);
    HVX_Vector v_neg104 = q6_splat(-104.0f), v_inf_end = Q6_V_vsplat_R(0xff800001u);
    HVX_Vector fb_accum = zero, sum_qf = zero;
    for (unsigned v = 0; v < vecs; ++v) {
        HVX_Vector x = *(const HVX_Vector *)(x_buf + v * 32);
        HVX_Vector p = exp_exact_vec(vtcm_area, x, worker);
        HVX_Vector ax = Q6_V_vand_VV(x, abs_mask);
        HVX_VectorPred under = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VsfVsf(v_neg104, x), Q6_Q_vcmp_gt_VuwVuw(v_inf_end, x));
        p = Q6_V_vmux_QVV(under, zero, p);
        HVX_VectorPred out_hi = Q6_Q_vcmp_gt_VwVw(ax, v80_bits);
        HVX_VectorPred need_fb = Q6_Q_or_QQ(Q6_Q_and_QQ(out_hi, Q6_Q_not_Q(under)), Q6_Q_vcmp_gt_VsfVsf(x, zero));
        fb_accum = Q6_V_vor_VV(fb_accum, Q6_V_vand_QR(need_fb, -1));
        sum_qf = Q6_Vqf32_vadd_Vqf32Vsf(sum_qf, p);
        *(HVX_UVector *)(row + v * 32) = p;
    }
    *chunk_sum = q6_reduce(sum_qf);
    for (unsigned s = 4; s < 128; s <<= 1) fb_accum = Q6_V_vor_VV(fb_accum, Q6_V_vror_VR(fb_accum, s));
    return (unsigned)(Q6_R_vextract_VR(fb_accum, 0) != 0);
}

float q6_exp_exact_row_sum(uint8_t *vtcm_area, unsigned worker, float *row, unsigned count, float maximum) {
    float x_buf[256] __attribute__((aligned(128)));
    float sum = 0.0f;
    unsigned i = 0;
    for (; i + 32 <= count;) {
        unsigned rem_vecs = (count - i) / 32;
        if (rem_vecs > 8) rem_vecs = 8;
        unsigned elems = rem_vecs * 32;
        float chunk_sum = 0.0f;
        exp_sub_chunk(row + i, x_buf, rem_vecs, maximum);
        if (__builtin_expect(exp_eval_chunk(vtcm_area, worker, x_buf, row + i, rem_vecs, &chunk_sum), 0)) {
            exp_fixup_chunk(x_buf, row + i, elems);
            const float *restrict p = row + i;
            float s = 0.0f;
            for (unsigned k = 0; k < elems; ++k) s += p[k];
            chunk_sum = s;
        }
        sum += chunk_sum;
        i += elems;
    }
    for (; i < count; ++i) {
        float v = expf(row[i] - maximum);
        row[i] = v;
        sum += v;
    }
    return sum;
}
