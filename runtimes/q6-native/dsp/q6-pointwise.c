/* Dedicated -O2 -fno-lto HVX pointwise batch kernels.
 * Keeps q6-hvx.c code layout untouched to preserve loop0 scheduling in quantize_hvx32. */
#include "q6-hvx.h"
#include "q6-vector.h"
#include <math.h>

void q6_conv_channel_range(float *y, float *state, const float *w, const float *in,
                           unsigned H, unsigned batch, unsigned ch_first, unsigned ch_last) {
    unsigned ch = ch_first;
    for (; ch + 64u <= ch_last; ch += 64u) {
        const HVX_Vector wa0 = *(const HVX_UVector *)(w + 0u * H + ch);
        const HVX_Vector wb0 = *(const HVX_UVector *)(w + 0u * H + ch + 32u);
        const HVX_Vector wa1 = *(const HVX_UVector *)(w + 1u * H + ch);
        const HVX_Vector wb1 = *(const HVX_UVector *)(w + 1u * H + ch + 32u);
        const HVX_Vector wa2 = *(const HVX_UVector *)(w + 2u * H + ch);
        const HVX_Vector wb2 = *(const HVX_UVector *)(w + 2u * H + ch + 32u);
        const HVX_Vector wa3 = *(const HVX_UVector *)(w + 3u * H + ch);
        const HVX_Vector wb3 = *(const HVX_UVector *)(w + 3u * H + ch + 32u);
        const HVX_Vector wa4 = *(const HVX_UVector *)(w + 4u * H + ch);
        const HVX_Vector wb4 = *(const HVX_UVector *)(w + 4u * H + ch + 32u);
        const HVX_Vector wa5 = *(const HVX_UVector *)(w + 5u * H + ch);
        const HVX_Vector wb5 = *(const HVX_UVector *)(w + 5u * H + ch + 32u);
        const HVX_Vector wa6 = *(const HVX_UVector *)(w + 6u * H + ch);
        const HVX_Vector wb6 = *(const HVX_UVector *)(w + 6u * H + ch + 32u);
        HVX_Vector sa0 = *(const HVX_UVector *)(state + 0u * H + ch);
        HVX_Vector sb0 = *(const HVX_UVector *)(state + 0u * H + ch + 32u);
        HVX_Vector sa1 = *(const HVX_UVector *)(state + 1u * H + ch);
        HVX_Vector sb1 = *(const HVX_UVector *)(state + 1u * H + ch + 32u);
        HVX_Vector sa2 = *(const HVX_UVector *)(state + 2u * H + ch);
        HVX_Vector sb2 = *(const HVX_UVector *)(state + 2u * H + ch + 32u);
        HVX_Vector sa3 = *(const HVX_UVector *)(state + 3u * H + ch);
        HVX_Vector sb3 = *(const HVX_UVector *)(state + 3u * H + ch + 32u);
        HVX_Vector sa4 = *(const HVX_UVector *)(state + 4u * H + ch);
        HVX_Vector sb4 = *(const HVX_UVector *)(state + 4u * H + ch + 32u);
        HVX_Vector sa5 = *(const HVX_UVector *)(state + 5u * H + ch);
        HVX_Vector sb5 = *(const HVX_UVector *)(state + 5u * H + ch + 32u);
        for (unsigned t = 0; t < batch; t++) {
            const float *xp = in + (size_t)t * 3u * H;
            if (t + 3u < batch) {
                const float *xp_pf = in + (size_t)(t + 3u) * 3u * H;
                Q6_dcfetch_A((void *)(xp_pf + ch));
                Q6_dcfetch_A((void *)(xp_pf + ch + 32u));
                Q6_dcfetch_A((void *)(xp_pf + H + ch));
                Q6_dcfetch_A((void *)(xp_pf + H + ch + 32u));
                Q6_dcfetch_A((void *)(xp_pf + 2u * H + ch));
                Q6_dcfetch_A((void *)(xp_pf + 2u * H + ch + 32u));
            }
            HVX_Vector bxa = q6_mul(*(const HVX_UVector *)(xp + ch), *(const HVX_UVector *)(xp + 2u * H + ch));
            HVX_Vector bxb = q6_mul(*(const HVX_UVector *)(xp + ch + 32u), *(const HVX_UVector *)(xp + 2u * H + ch + 32u));
            HVX_Vector suma = Q6_V_vzero(), sumb = Q6_V_vzero();
            suma = q6_add(suma, q6_mul(sa0, wa0)); sumb = q6_add(sumb, q6_mul(sb0, wb0));
            suma = q6_add(suma, q6_mul(sa1, wa1)); sumb = q6_add(sumb, q6_mul(sb1, wb1));
            suma = q6_add(suma, q6_mul(sa2, wa2)); sumb = q6_add(sumb, q6_mul(sb2, wb2));
            suma = q6_add(suma, q6_mul(sa3, wa3)); sumb = q6_add(sumb, q6_mul(sb3, wb3));
            suma = q6_add(suma, q6_mul(sa4, wa4)); sumb = q6_add(sumb, q6_mul(sb4, wb4));
            HVX_Vector preva = q6_mul(sa5, wa5), prevb = q6_mul(sb5, wb5);
            HVX_Vector priora = Q6_Vqf32_vadd_VsfVsf(suma, preva), priorb = Q6_Vqf32_vadd_VsfVsf(sumb, prevb);
            HVX_Vector nowa = Q6_Vqf32_vmpy_VsfVsf(bxa, wa6), nowb = Q6_Vqf32_vmpy_VsfVsf(bxb, wb6);
            suma = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(priora, nowa));
            sumb = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(priorb, nowb));
            *(HVX_UVector *)(y + (size_t)t * H + ch) = q6_mul(suma, *(const HVX_UVector *)(xp + H + ch));
            *(HVX_UVector *)(y + (size_t)t * H + ch + 32u) = q6_mul(sumb, *(const HVX_UVector *)(xp + H + ch + 32u));
            sa0 = sa1; sa1 = sa2; sa2 = sa3; sa3 = sa4; sa4 = sa5; sa5 = bxa;
            sb0 = sb1; sb1 = sb2; sb2 = sb3; sb3 = sb4; sb4 = sb5; sb5 = bxb;
        }
        *(HVX_UVector *)(state + 0u * H + ch) = sa0;
        *(HVX_UVector *)(state + 0u * H + ch + 32u) = sb0;
        *(HVX_UVector *)(state + 1u * H + ch) = sa1;
        *(HVX_UVector *)(state + 1u * H + ch + 32u) = sb1;
        *(HVX_UVector *)(state + 2u * H + ch) = sa2;
        *(HVX_UVector *)(state + 2u * H + ch + 32u) = sb2;
        *(HVX_UVector *)(state + 3u * H + ch) = sa3;
        *(HVX_UVector *)(state + 3u * H + ch + 32u) = sb3;
        *(HVX_UVector *)(state + 4u * H + ch) = sa4;
        *(HVX_UVector *)(state + 4u * H + ch + 32u) = sb4;
        *(HVX_UVector *)(state + 5u * H + ch) = sa5;
        *(HVX_UVector *)(state + 5u * H + ch + 32u) = sb5;
    }
    for (; ch < ch_last; ch += 32u) {
        HVX_Vector w0 = *(const HVX_UVector *)(w + 0 * H + ch);
        HVX_Vector w1 = *(const HVX_UVector *)(w + 1 * H + ch);
        HVX_Vector w2 = *(const HVX_UVector *)(w + 2 * H + ch);
        HVX_Vector w3 = *(const HVX_UVector *)(w + 3 * H + ch);
        HVX_Vector w4 = *(const HVX_UVector *)(w + 4 * H + ch);
        HVX_Vector w5 = *(const HVX_UVector *)(w + 5 * H + ch);
        HVX_Vector w6 = *(const HVX_UVector *)(w + 6 * H + ch);
        HVX_Vector s0 = *(const HVX_UVector *)(state + 0 * H + ch);
        HVX_Vector s1 = *(const HVX_UVector *)(state + 1 * H + ch);
        HVX_Vector s2 = *(const HVX_UVector *)(state + 2 * H + ch);
        HVX_Vector s3 = *(const HVX_UVector *)(state + 3 * H + ch);
        HVX_Vector s4 = *(const HVX_UVector *)(state + 4 * H + ch);
        HVX_Vector s5 = *(const HVX_UVector *)(state + 5 * H + ch);
        for (unsigned t = 0; t < batch; t++) {
            const float *xp = in + (size_t)t * 3 * H;
            HVX_Vector bx = q6_mul(*(const HVX_UVector *)(xp + ch), *(const HVX_UVector *)(xp + 2 * H + ch));
            HVX_Vector sum = Q6_V_vzero();
            sum = q6_add(sum, q6_mul(s0, w0));
            sum = q6_add(sum, q6_mul(s1, w1));
            sum = q6_add(sum, q6_mul(s2, w2));
            sum = q6_add(sum, q6_mul(s3, w3));
            sum = q6_add(sum, q6_mul(s4, w4));
            HVX_Vector previous = q6_mul(s5, w5);
            HVX_Vector prior = Q6_Vqf32_vadd_VsfVsf(sum, previous);
            HVX_Vector now = Q6_Vqf32_vmpy_VsfVsf(bx, w6);
            sum = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(prior, now));
            *(HVX_UVector *)(y + (size_t)t * H + ch) = q6_mul(sum, *(const HVX_UVector *)(xp + H + ch));
            s0 = s1; s1 = s2; s2 = s3; s3 = s4; s4 = s5; s5 = bx;
        }
        *(HVX_UVector *)(state + 0 * H + ch) = s0;
        *(HVX_UVector *)(state + 1 * H + ch) = s1;
        *(HVX_UVector *)(state + 2 * H + ch) = s2;
        *(HVX_UVector *)(state + 3 * H + ch) = s3;
        *(HVX_UVector *)(state + 4 * H + ch) = s4;
        *(HVX_UVector *)(state + 5 * H + ch) = s5;
    }
}

void q6_prepare_qk_range128(float *y, const float *qw, const float *kw, const float *angles,
                            unsigned H, unsigned heads, unsigned kv, unsigned layer_type,
                            unsigned tok_first, unsigned tok_last, float eps) {
    const unsigned qs = 3 * H, index = (layer_type == 2), ang = index ? 64u : 32u;
    HVX_Vector qw0 = *(const HVX_UVector *)(qw + 0), qw1 = *(const HVX_UVector *)(qw + 32);
    HVX_Vector qw2 = *(const HVX_UVector *)(qw + 64), qw3 = *(const HVX_UVector *)(qw + 96);
    HVX_Vector kw0 = *(const HVX_UVector *)(kw + 0), kw1 = *(const HVX_UVector *)(kw + 32);
    HVX_Vector kw2 = *(const HVX_UVector *)(kw + 64), kw3 = *(const HVX_UVector *)(kw + 96);
    for (unsigned tok = tok_first; tok < tok_last; tok++) {
        float *q = y + (size_t)tok * qs, *k = q + H;
        const float *cs = angles + (size_t)tok * 256 + index * 128, *sn = cs + 64;
        HVX_Vector c0 = *(const HVX_UVector *)(cs + 0), s0 = *(const HVX_UVector *)(sn + 0);
        HVX_Vector c1 = ang == 64 ? *(const HVX_UVector *)(cs + 32) : Q6_V_vzero();
        HVX_Vector s1 = ang == 64 ? *(const HVX_UVector *)(sn + 32) : Q6_V_vzero();
        for (unsigned h = 0; h < heads; h++) {
            float *p = q + h * 128u;
            HVX_Vector v0 = *(const HVX_UVector *)(p + 0), v1 = *(const HVX_UVector *)(p + 32);
            HVX_Vector v2 = *(const HVX_UVector *)(p + 64), v3 = *(const HVX_UVector *)(p + 96);
            HVX_Vector sum = Q6_Vqf32_vadd_VsfVsf(Q6_V_vzero(), Q6_V_vzero());
            sum = Q6_Vqf32_vadd_Vqf32Vqf32(sum, Q6_Vqf32_vmpy_VsfVsf(v0, v0));
            sum = Q6_Vqf32_vadd_Vqf32Vqf32(sum, Q6_Vqf32_vmpy_VsfVsf(v1, v1));
            sum = Q6_Vqf32_vadd_Vqf32Vqf32(sum, Q6_Vqf32_vmpy_VsfVsf(v2, v2));
            sum = Q6_Vqf32_vadd_Vqf32Vqf32(sum, Q6_Vqf32_vmpy_VsfVsf(v3, v3));
            HVX_Vector factor = q6_splat(1.0f / sqrtf(q6_reduce(sum) / 128.0f + eps));
            v0 = q6_mul(q6_mul(v0, factor), qw0);
            v1 = q6_mul(q6_mul(v1, factor), qw1);
            v2 = q6_mul(q6_mul(v2, factor), qw2);
            v3 = q6_mul(q6_mul(v3, factor), qw3);
            HVX_Vector nv0 = q6_sub(q6_mul(v0, c0), q6_mul(v2, s0));
            HVX_Vector nv2 = q6_add(q6_mul(v0, s0), q6_mul(v2, c0));
            *(HVX_UVector *)(p + 0) = nv0;
            *(HVX_UVector *)(p + 64) = nv2;
            if (ang == 64) {
                HVX_Vector nv1 = q6_sub(q6_mul(v1, c1), q6_mul(v3, s1));
                HVX_Vector nv3 = q6_add(q6_mul(v1, s1), q6_mul(v3, c1));
                *(HVX_UVector *)(p + 32) = nv1;
                *(HVX_UVector *)(p + 96) = nv3;
            } else {
                *(HVX_UVector *)(p + 32) = v1;
                *(HVX_UVector *)(p + 96) = v3;
            }
        }
        for (unsigned h = 0; h < kv; h++) {
            float *p = k + h * 128u;
            HVX_Vector v0 = *(const HVX_UVector *)(p + 0), v1 = *(const HVX_UVector *)(p + 32);
            HVX_Vector v2 = *(const HVX_UVector *)(p + 64), v3 = *(const HVX_UVector *)(p + 96);
            HVX_Vector sum = Q6_Vqf32_vadd_VsfVsf(Q6_V_vzero(), Q6_V_vzero());
            sum = Q6_Vqf32_vadd_Vqf32Vqf32(sum, Q6_Vqf32_vmpy_VsfVsf(v0, v0));
            sum = Q6_Vqf32_vadd_Vqf32Vqf32(sum, Q6_Vqf32_vmpy_VsfVsf(v1, v1));
            sum = Q6_Vqf32_vadd_Vqf32Vqf32(sum, Q6_Vqf32_vmpy_VsfVsf(v2, v2));
            sum = Q6_Vqf32_vadd_Vqf32Vqf32(sum, Q6_Vqf32_vmpy_VsfVsf(v3, v3));
            HVX_Vector factor = q6_splat(1.0f / sqrtf(q6_reduce(sum) / 128.0f + eps));
            v0 = q6_mul(q6_mul(v0, factor), kw0);
            v1 = q6_mul(q6_mul(v1, factor), kw1);
            v2 = q6_mul(q6_mul(v2, factor), kw2);
            v3 = q6_mul(q6_mul(v3, factor), kw3);
            HVX_Vector nv0 = q6_sub(q6_mul(v0, c0), q6_mul(v2, s0));
            HVX_Vector nv2 = q6_add(q6_mul(v0, s0), q6_mul(v2, c0));
            *(HVX_UVector *)(p + 0) = nv0;
            *(HVX_UVector *)(p + 64) = nv2;
            if (ang == 64) {
                HVX_Vector nv1 = q6_sub(q6_mul(v1, c1), q6_mul(v3, s1));
                HVX_Vector nv3 = q6_add(q6_mul(v1, s1), q6_mul(v3, c1));
                *(HVX_UVector *)(p + 32) = nv1;
                *(HVX_UVector *)(p + 96) = nv3;
            } else {
                *(HVX_UVector *)(p + 32) = v1;
                *(HVX_UVector *)(p + 96) = v3;
            }
        }
    }
}
