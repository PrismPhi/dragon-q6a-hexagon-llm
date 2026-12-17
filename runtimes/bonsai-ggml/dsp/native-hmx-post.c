/* Wide QFloat-native HMX consumers (-O2 -fno-lto for zero HVX register spills). */
#include <stdint.h>
#include <string.h>
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#include "native-hmx-pipe.h"

struct bonsai_hmx_post_args {
    struct bonsai_hmx_pipe *pipe;
    const HVX_Vector *weight_scales; /* [oc_count * blocks], normalized Vqf32 */
    const HVX_Vector *corr_vh;       /* [oc_count * blocks], duplicated 128*sum_k(w) int16 */
    const uint32_t *scales_qf_t;     /* [blocks/2][stride_t], transposed Q8_K activation scales in Vqf32 bits */
    float *out_data;
    size_t out_nb1;
    unsigned tile_row_base;
    unsigned rows;
    unsigned tokens;
    unsigned blocks;
    unsigned queries;
    unsigned oc_count;
    unsigned stride_t;
    unsigned start_token;
    unsigned is_first_k;
    unsigned is_last_k;
};

static inline HVX_Vector splat_qf32_bits(uint32_t bits) {
    return Q6_V_vsplat_R((int32_t)bits);
}

static inline __attribute__((always_inline)) HVX_VectorPair qfloat_pair_i16(HVX_Vector x) {
    const HVX_Vector n = Q6_Vh_vnormamt_Vh(x);
    const HVX_Vector fraction = Q6_Vh_vasl_VhVh(x, n);
    HVX_Vector exponent = Q6_Vh_vsub_VhVh(Q6_Vh_vsplat_R(141), n);
    exponent = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VhVh(x, Q6_V_vzero()), Q6_V_vzero(), exponent);
    return Q6_W_vshuff_VVR(fraction, exponent, -2);
}

static __attribute__((noinline)) HVX_Vector load_out_tail(const float *src, unsigned valid) {
    float tail[32] __attribute__((aligned(128))) = {0};
    memcpy(tail, src, valid * 4u);
    return *(const HVX_Vector *)tail;
}

static __attribute__((noinline)) void store_out_tail(float *dst, HVX_Vector v, unsigned valid) {
    float tail[32] __attribute__((aligned(128)));
    *(HVX_Vector *)tail = v;
    memcpy(dst, tail, valid * 4u);
}

static inline HVX_Vector load_out_partial(const float *src, unsigned valid) {
    if (__builtin_expect(valid >= 32u, 1)) {
        return *(const HVX_UVector *)src;
    }
    return load_out_tail(src, valid);
}

static inline void store_out_partial(float *dst, HVX_Vector v, unsigned valid) {
    if (__builtin_expect(valid >= 32u, 1)) {
        *(HVX_UVector *)dst = v;
    } else {
        store_out_tail(dst, v, valid);
    }
}

static __attribute__((noinline)) void consume64_fast4_full(
    const uint8_t * restrict slot_base, const HVX_Vector * restrict ws, const HVX_Vector * restrict corr,
    const uint32_t * restrict scales_qf_t, unsigned stride_t, unsigned blocks, unsigned pair,
    float * restrict y0, float * restrict y1, float * restrict y2, float * restrict y3,
    unsigned t0, unsigned t1, unsigned t2, unsigned t3,
    unsigned is_first_k, unsigned is_last_k
) {
    const HVX_Vector qzero = Q6_Vqf32_vadd_VsfVsf(Q6_V_vzero(), Q6_V_vzero());
    HVX_Vector h0 = is_first_k ? qzero : *(const HVX_UVector *)y0;
    HVX_Vector h1 = is_first_k ? qzero : *(const HVX_UVector *)y1;
    HVX_Vector h2 = is_first_k ? qzero : *(const HVX_UVector *)y2;
    HVX_Vector h3 = is_first_k ? qzero : *(const HVX_UVector *)y3;

    for (unsigned b = 0; b + 1u < blocks; b += 2u) {
        const HVX_Vector *ra = (const HVX_Vector *)(slot_base + (size_t)b * 4096u);
        const HVX_Vector *rb = ra + 32u;
        HVX_Vector u0, u1, u2, u3;
        {
            const HVX_Vector ws0 = ws[b], c0 = corr[b];
            const HVX_Vector se0 = Q6_Vb_vshuffe_VbVb(ra[16u + pair], ra[pair]);
            const HVX_Vector so0 = Q6_Vb_vshuffo_VbVb(ra[16u + pair], ra[pair]);
            const HVX_VectorPair lo16 = Q6_W_vdeal_VVR(so0, se0, -2);
            const HVX_VectorPair q02 = qfloat_pair_i16(Q6_Vh_vsub_VhVh(Q6_V_lo_W(lo16), c0));
            const HVX_VectorPair q13 = qfloat_pair_i16(Q6_Vh_vsub_VhVh(Q6_V_hi_W(lo16), c0));
            u0 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(q02), ws0);
            u2 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(q02), ws0);
            u1 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(q13), ws0);
            u3 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(q13), ws0);
        }
        {
            const HVX_Vector ws1 = ws[b + 1u], c1 = corr[b + 1u];
            const HVX_Vector se1 = Q6_Vb_vshuffe_VbVb(rb[16u + pair], rb[pair]);
            const HVX_Vector so1 = Q6_Vb_vshuffo_VbVb(rb[16u + pair], rb[pair]);
            const HVX_VectorPair lo16 = Q6_W_vdeal_VVR(so1, se1, -2);
            const HVX_VectorPair q02 = qfloat_pair_i16(Q6_Vh_vsub_VhVh(Q6_V_lo_W(lo16), c1));
            const HVX_VectorPair q13 = qfloat_pair_i16(Q6_Vh_vsub_VhVh(Q6_V_hi_W(lo16), c1));
            u0 = Q6_Vqf32_vadd_Vqf32Vqf32(u0, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(q02), ws1));
            u2 = Q6_Vqf32_vadd_Vqf32Vqf32(u2, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(q02), ws1));
            u1 = Q6_Vqf32_vadd_Vqf32Vqf32(u1, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(q13), ws1));
            u3 = Q6_Vqf32_vadd_Vqf32Vqf32(u3, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(q13), ws1));
        }
        const uint32_t *xs = scales_qf_t + (size_t)(b >> 1) * stride_t;
        h0 = Q6_Vqf32_vadd_Vqf32Vqf32(h0, Q6_Vqf32_vmpy_Vqf32Vqf32(u0, splat_qf32_bits(xs[t0])));
        h1 = Q6_Vqf32_vadd_Vqf32Vqf32(h1, Q6_Vqf32_vmpy_Vqf32Vqf32(u1, splat_qf32_bits(xs[t1])));
        h2 = Q6_Vqf32_vadd_Vqf32Vqf32(h2, Q6_Vqf32_vmpy_Vqf32Vqf32(u2, splat_qf32_bits(xs[t2])));
        h3 = Q6_Vqf32_vadd_Vqf32Vqf32(h3, Q6_Vqf32_vmpy_Vqf32Vqf32(u3, splat_qf32_bits(xs[t3])));
    }

    *(HVX_UVector *)y0 = is_last_k ? Q6_Vsf_equals_Vqf32(h0) : h0;
    *(HVX_UVector *)y1 = is_last_k ? Q6_Vsf_equals_Vqf32(h1) : h1;
    *(HVX_UVector *)y2 = is_last_k ? Q6_Vsf_equals_Vqf32(h2) : h2;
    *(HVX_UVector *)y3 = is_last_k ? Q6_Vsf_equals_Vqf32(h3) : h3;
}

static __attribute__((noinline)) void consume64_fast4(
    const uint8_t * restrict slot_base, const HVX_Vector * restrict ws, const HVX_Vector * restrict corr,
    const uint32_t * restrict scales_qf_t, unsigned stride_t, unsigned blocks, unsigned pair,
    float * restrict y0, float * restrict y1, float * restrict y2, float * restrict y3,
    unsigned t0, unsigned t1, unsigned t2, unsigned t3,
    unsigned valid, unsigned is_first_k, unsigned is_last_k
) {
    const HVX_Vector qzero = Q6_Vqf32_vadd_VsfVsf(Q6_V_vzero(), Q6_V_vzero());
    HVX_Vector h0 = is_first_k ? qzero : load_out_partial(y0, valid);
    HVX_Vector h1 = is_first_k ? qzero : load_out_partial(y1, valid);
    HVX_Vector h2 = is_first_k ? qzero : load_out_partial(y2, valid);
    HVX_Vector h3 = is_first_k ? qzero : load_out_partial(y3, valid);

    for (unsigned b = 0; b + 1u < blocks; b += 2u) {
        const HVX_Vector *ra = (const HVX_Vector *)(slot_base + (size_t)b * 4096u);
        const HVX_Vector *rb = ra + 32u;
        HVX_Vector u0, u1, u2, u3;
        {
            const HVX_Vector ws0 = ws[b], c0 = corr[b];
            const HVX_Vector se0 = Q6_Vb_vshuffe_VbVb(ra[16u + pair], ra[pair]);
            const HVX_Vector so0 = Q6_Vb_vshuffo_VbVb(ra[16u + pair], ra[pair]);
            const HVX_VectorPair lo16 = Q6_W_vdeal_VVR(so0, se0, -2);
            const HVX_VectorPair q02 = qfloat_pair_i16(Q6_Vh_vsub_VhVh(Q6_V_lo_W(lo16), c0));
            const HVX_VectorPair q13 = qfloat_pair_i16(Q6_Vh_vsub_VhVh(Q6_V_hi_W(lo16), c0));
            u0 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(q02), ws0);
            u2 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(q02), ws0);
            u1 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(q13), ws0);
            u3 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(q13), ws0);
        }
        {
            const HVX_Vector ws1 = ws[b + 1u], c1 = corr[b + 1u];
            const HVX_Vector se1 = Q6_Vb_vshuffe_VbVb(rb[16u + pair], rb[pair]);
            const HVX_Vector so1 = Q6_Vb_vshuffo_VbVb(rb[16u + pair], rb[pair]);
            const HVX_VectorPair lo16 = Q6_W_vdeal_VVR(so1, se1, -2);
            const HVX_VectorPair q02 = qfloat_pair_i16(Q6_Vh_vsub_VhVh(Q6_V_lo_W(lo16), c1));
            const HVX_VectorPair q13 = qfloat_pair_i16(Q6_Vh_vsub_VhVh(Q6_V_hi_W(lo16), c1));
            u0 = Q6_Vqf32_vadd_Vqf32Vqf32(u0, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(q02), ws1));
            u2 = Q6_Vqf32_vadd_Vqf32Vqf32(u2, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(q02), ws1));
            u1 = Q6_Vqf32_vadd_Vqf32Vqf32(u1, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(q13), ws1));
            u3 = Q6_Vqf32_vadd_Vqf32Vqf32(u3, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(q13), ws1));
        }
        const uint32_t *xs = scales_qf_t + (size_t)(b >> 1) * stride_t;
        h0 = Q6_Vqf32_vadd_Vqf32Vqf32(h0, Q6_Vqf32_vmpy_Vqf32Vqf32(u0, splat_qf32_bits(xs[t0])));
        h1 = Q6_Vqf32_vadd_Vqf32Vqf32(h1, Q6_Vqf32_vmpy_Vqf32Vqf32(u1, splat_qf32_bits(xs[t1])));
        h2 = Q6_Vqf32_vadd_Vqf32Vqf32(h2, Q6_Vqf32_vmpy_Vqf32Vqf32(u2, splat_qf32_bits(xs[t2])));
        h3 = Q6_Vqf32_vadd_Vqf32Vqf32(h3, Q6_Vqf32_vmpy_Vqf32Vqf32(u3, splat_qf32_bits(xs[t3])));
    }

    store_out_partial(y0, is_last_k ? Q6_Vsf_equals_Vqf32(h0) : h0, valid);
    store_out_partial(y1, is_last_k ? Q6_Vsf_equals_Vqf32(h1) : h1, valid);
    store_out_partial(y2, is_last_k ? Q6_Vsf_equals_Vqf32(h2) : h2, valid);
    store_out_partial(y3, is_last_k ? Q6_Vsf_equals_Vqf32(h3) : h3, valid);
}

static __attribute__((noinline)) void consume64_tail(
    const uint8_t *slot_base, const HVX_Vector *ws, const HVX_Vector *corr,
    const uint32_t *scales_qf_t, unsigned stride_t, unsigned blocks, unsigned pair,
    unsigned r0, unsigned tokens, float *out_col, size_t out_nb1,
    unsigned valid, unsigned is_first_k, unsigned is_last_k
) {
    const HVX_Vector qzero = Q6_Vqf32_vadd_VsfVsf(Q6_V_vzero(), Q6_V_vzero());
    const unsigned r1 = r0 + 1u, r2 = r0 + 32u, r3 = r0 + 33u;
    const int l1 = r1 < tokens, l2 = r2 < tokens, l3 = r3 < tokens;
    float *y0 = (float *)((uintptr_t)out_col + (size_t)r0 * out_nb1);
    float *y1 = l1 ? (float *)((uintptr_t)out_col + (size_t)r1 * out_nb1) : y0;
    float *y2 = l2 ? (float *)((uintptr_t)out_col + (size_t)r2 * out_nb1) : y0;
    float *y3 = l3 ? (float *)((uintptr_t)out_col + (size_t)r3 * out_nb1) : y0;
    HVX_Vector h0 = is_first_k ? qzero : load_out_partial(y0, valid);
    HVX_Vector h1 = l1 ? (is_first_k ? qzero : load_out_partial(y1, valid)) : qzero;
    HVX_Vector h2 = l2 ? (is_first_k ? qzero : load_out_partial(y2, valid)) : qzero;
    HVX_Vector h3 = l3 ? (is_first_k ? qzero : load_out_partial(y3, valid)) : qzero;

    for (unsigned b = 0; b + 1u < blocks; b += 2u) {
        const HVX_Vector *ra = (const HVX_Vector *)(slot_base + (size_t)b * 4096u);
        const HVX_Vector *rb = ra + 32u;
        const HVX_Vector se_a = Q6_Vb_vshuffe_VbVb(ra[16u + pair], ra[pair]);
        const HVX_Vector so_a = Q6_Vb_vshuffo_VbVb(ra[16u + pair], ra[pair]);
        const HVX_VectorPair la = Q6_W_vdeal_VVR(so_a, se_a, -2);
        const HVX_VectorPair qa02 = qfloat_pair_i16(Q6_Vh_vsub_VhVh(Q6_V_lo_W(la), corr[b]));
        const HVX_VectorPair qa13 = qfloat_pair_i16(Q6_Vh_vsub_VhVh(Q6_V_hi_W(la), corr[b]));
        const HVX_Vector se_b = Q6_Vb_vshuffe_VbVb(rb[16u + pair], rb[pair]);
        const HVX_Vector so_b = Q6_Vb_vshuffo_VbVb(rb[16u + pair], rb[pair]);
        const HVX_VectorPair lb = Q6_W_vdeal_VVR(so_b, se_b, -2);
        const HVX_VectorPair qb02 = qfloat_pair_i16(Q6_Vh_vsub_VhVh(Q6_V_lo_W(lb), corr[b + 1u]));
        const HVX_VectorPair qb13 = qfloat_pair_i16(Q6_Vh_vsub_VhVh(Q6_V_hi_W(lb), corr[b + 1u]));
        const HVX_Vector ws0 = ws[b], ws1 = ws[b + 1u];
        const uint32_t *xs = scales_qf_t + (size_t)(b >> 1) * stride_t;

        const HVX_Vector u0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(qa02), ws0),
                                                       Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(qb02), ws1));
        h0 = Q6_Vqf32_vadd_Vqf32Vqf32(h0, Q6_Vqf32_vmpy_Vqf32Vqf32(u0, splat_qf32_bits(xs[r0])));
        if (l1) {
            const HVX_Vector u1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(qa13), ws0),
                                                           Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(qb13), ws1));
            h1 = Q6_Vqf32_vadd_Vqf32Vqf32(h1, Q6_Vqf32_vmpy_Vqf32Vqf32(u1, splat_qf32_bits(xs[r1])));
        }
        if (l2) {
            const HVX_Vector u2 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(qa02), ws0),
                                                           Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(qb02), ws1));
            h2 = Q6_Vqf32_vadd_Vqf32Vqf32(h2, Q6_Vqf32_vmpy_Vqf32Vqf32(u2, splat_qf32_bits(xs[r2])));
        }
        if (l3) {
            const HVX_Vector u3 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(qa13), ws0),
                                                           Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(qb13), ws1));
            h3 = Q6_Vqf32_vadd_Vqf32Vqf32(h3, Q6_Vqf32_vmpy_Vqf32Vqf32(u3, splat_qf32_bits(xs[r3])));
        }
    }
    store_out_partial(y0, is_last_k ? Q6_Vsf_equals_Vqf32(h0) : h0, valid);
    if (l1) store_out_partial(y1, is_last_k ? Q6_Vsf_equals_Vqf32(h1) : h1, valid);
    if (l2) store_out_partial(y2, is_last_k ? Q6_Vsf_equals_Vqf32(h2) : h2, valid);
    if (l3) store_out_partial(y3, is_last_k ? Q6_Vsf_equals_Vqf32(h3) : h3, valid);
}

static __attribute__((noinline)) void consume32_fast4(
    const uint8_t * restrict slot_base, const HVX_Vector * restrict ws,
    const uint32_t * restrict scales_qf_t, unsigned stride_t, unsigned blocks, unsigned base_pair,
    float * restrict out_col, size_t out_nb1, unsigned tok0,
    unsigned valid, unsigned is_first_k, unsigned is_last_k
) {
    const HVX_Vector qzero = Q6_Vqf32_vadd_VsfVsf(Q6_V_vzero(), Q6_V_vzero());
    float *y0 = (float *)((uintptr_t)out_col + (size_t)(tok0 + 0u) * out_nb1);
    float *y1 = (float *)((uintptr_t)out_col + (size_t)(tok0 + 1u) * out_nb1);
    float *y2 = (float *)((uintptr_t)out_col + (size_t)(tok0 + 2u) * out_nb1);
    float *y3 = (float *)((uintptr_t)out_col + (size_t)(tok0 + 3u) * out_nb1);
    HVX_Vector h0 = is_first_k ? qzero : load_out_partial(y0, valid);
    HVX_Vector h1 = is_first_k ? qzero : load_out_partial(y1, valid);
    HVX_Vector h2 = is_first_k ? qzero : load_out_partial(y2, valid);
    HVX_Vector h3 = is_first_k ? qzero : load_out_partial(y3, valid);

    for (unsigned b = 0; b + 1u < blocks; b += 2u) {
        const HVX_Vector *ra = (const HVX_Vector *)(slot_base + (size_t)b * 2048u) + base_pair;
        const HVX_Vector *rb = (const HVX_Vector *)(slot_base + (size_t)(b + 1u) * 2048u) + base_pair;
        const HVX_Vector ws0 = ws[b], ws1 = ws[b + 1u];
        const uint32_t *xs = scales_qf_t + (size_t)(b >> 1) * stride_t + tok0;
        const HVX_VectorPair qa0 = qfloat_pair_i16(Q6_Vh_vdeal_Vh(ra[0]));
        const HVX_VectorPair qb0 = qfloat_pair_i16(Q6_Vh_vdeal_Vh(rb[0]));
        const HVX_VectorPair qa1 = qfloat_pair_i16(Q6_Vh_vdeal_Vh(ra[1]));
        const HVX_VectorPair qb1 = qfloat_pair_i16(Q6_Vh_vdeal_Vh(rb[1]));
        const HVX_Vector u0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(qa0), ws0),
                                                       Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(qb0), ws1));
        const HVX_Vector u1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(qa0), ws0),
                                                       Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(qb0), ws1));
        const HVX_Vector u2 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(qa1), ws0),
                                                       Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(qb1), ws1));
        const HVX_Vector u3 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(qa1), ws0),
                                                       Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(qb1), ws1));
        h0 = Q6_Vqf32_vadd_Vqf32Vqf32(h0, Q6_Vqf32_vmpy_Vqf32Vqf32(u0, splat_qf32_bits(xs[0])));
        h1 = Q6_Vqf32_vadd_Vqf32Vqf32(h1, Q6_Vqf32_vmpy_Vqf32Vqf32(u1, splat_qf32_bits(xs[1])));
        h2 = Q6_Vqf32_vadd_Vqf32Vqf32(h2, Q6_Vqf32_vmpy_Vqf32Vqf32(u2, splat_qf32_bits(xs[2])));
        h3 = Q6_Vqf32_vadd_Vqf32Vqf32(h3, Q6_Vqf32_vmpy_Vqf32Vqf32(u3, splat_qf32_bits(xs[3])));
    }
    store_out_partial(y0, is_last_k ? Q6_Vsf_equals_Vqf32(h0) : h0, valid);
    store_out_partial(y1, is_last_k ? Q6_Vsf_equals_Vqf32(h1) : h1, valid);
    store_out_partial(y2, is_last_k ? Q6_Vsf_equals_Vqf32(h2) : h2, valid);
    store_out_partial(y3, is_last_k ? Q6_Vsf_equals_Vqf32(h3) : h3, valid);
}

static __attribute__((noinline)) void consume64_ticket_single_k(
    const uint8_t * restrict slot_base, const HVX_Vector * restrict ws, const HVX_Vector * restrict corr,
    const uint32_t * restrict scales_qf_t, unsigned stride_t, unsigned blocks,
    unsigned pair_start, unsigned pair_end, unsigned q64,
    float * restrict out_col, size_t out_nb1, unsigned out_nt
) {
    const HVX_Vector qzero = Q6_Vqf32_vadd_VsfVsf(Q6_V_vzero(), Q6_V_vzero());
    for (unsigned pair = pair_start; pair < pair_end; ++pair) {
        const unsigned r0 = q64 + pair * 2u;
        const unsigned r1 = r0 + 1u, r2 = r0 + 32u, r3 = r0 + 33u;
        float * restrict y0 = (float *)((uintptr_t)out_col + (size_t)r0 * out_nb1);
        float * restrict y1 = (float *)((uintptr_t)out_col + (size_t)r1 * out_nb1);
        float * restrict y2 = (float *)((uintptr_t)out_col + (size_t)r2 * out_nb1);
        float * restrict y3 = (float *)((uintptr_t)out_col + (size_t)r3 * out_nb1);
        HVX_Vector h0 = qzero, h1 = qzero, h2 = qzero, h3 = qzero;

        for (unsigned b = 0; b + 1u < blocks; b += 2u) {
            const HVX_Vector *ra = (const HVX_Vector *)(slot_base + (size_t)b * 4096u);
            const HVX_Vector *rb = ra + 32u;
            HVX_Vector u0, u1, u2, u3;
            {
                const HVX_Vector ws0 = ws[b], c0 = corr[b];
                const HVX_Vector se0 = Q6_Vb_vshuffe_VbVb(ra[16u + pair], ra[pair]);
                const HVX_Vector so0 = Q6_Vb_vshuffo_VbVb(ra[16u + pair], ra[pair]);
                const HVX_VectorPair lo16 = Q6_W_vdeal_VVR(so0, se0, -2);
                const HVX_VectorPair q02 = qfloat_pair_i16(Q6_Vh_vsub_VhVh(Q6_V_lo_W(lo16), c0));
                const HVX_VectorPair q13 = qfloat_pair_i16(Q6_Vh_vsub_VhVh(Q6_V_hi_W(lo16), c0));
                u0 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(q02), ws0);
                u2 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(q02), ws0);
                u1 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(q13), ws0);
                u3 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(q13), ws0);
            }
            {
                const HVX_Vector ws1 = ws[b + 1u], c1 = corr[b + 1u];
                const HVX_Vector se1 = Q6_Vb_vshuffe_VbVb(rb[16u + pair], rb[pair]);
                const HVX_Vector so1 = Q6_Vb_vshuffo_VbVb(rb[16u + pair], rb[pair]);
                const HVX_VectorPair lo16 = Q6_W_vdeal_VVR(so1, se1, -2);
                const HVX_VectorPair q02 = qfloat_pair_i16(Q6_Vh_vsub_VhVh(Q6_V_lo_W(lo16), c1));
                const HVX_VectorPair q13 = qfloat_pair_i16(Q6_Vh_vsub_VhVh(Q6_V_hi_W(lo16), c1));
                u0 = Q6_Vqf32_vadd_Vqf32Vqf32(u0, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(q02), ws1));
                u2 = Q6_Vqf32_vadd_Vqf32Vqf32(u2, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(q02), ws1));
                u1 = Q6_Vqf32_vadd_Vqf32Vqf32(u1, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(q13), ws1));
                u3 = Q6_Vqf32_vadd_Vqf32Vqf32(u3, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(q13), ws1));
            }
            const uint32_t *xs = scales_qf_t + (size_t)(b >> 1) * stride_t;
            h0 = Q6_Vqf32_vadd_Vqf32Vqf32(h0, Q6_Vqf32_vmpy_Vqf32Vqf32(u0, splat_qf32_bits(xs[r0])));
            h1 = Q6_Vqf32_vadd_Vqf32Vqf32(h1, Q6_Vqf32_vmpy_Vqf32Vqf32(u1, splat_qf32_bits(xs[r1])));
            h2 = Q6_Vqf32_vadd_Vqf32Vqf32(h2, Q6_Vqf32_vmpy_Vqf32Vqf32(u2, splat_qf32_bits(xs[r2])));
            h3 = Q6_Vqf32_vadd_Vqf32Vqf32(h3, Q6_Vqf32_vmpy_Vqf32Vqf32(u3, splat_qf32_bits(xs[r3])));
        }
        const HVX_Vector o0 = Q6_Vsf_equals_Vqf32(h0);
        const HVX_Vector o1 = Q6_Vsf_equals_Vqf32(h1);
        const HVX_Vector o2 = Q6_Vsf_equals_Vqf32(h2);
        const HVX_Vector o3 = Q6_Vsf_equals_Vqf32(h3);
        if (out_nt) {
            __builtin_nontemporal_store(o0, (HVX_Vector *)y0);
            __builtin_nontemporal_store(o1, (HVX_Vector *)y1);
            __builtin_nontemporal_store(o2, (HVX_Vector *)y2);
            __builtin_nontemporal_store(o3, (HVX_Vector *)y3);
        } else {
            *(HVX_UVector *)y0 = o0;
            *(HVX_UVector *)y1 = o1;
            *(HVX_UVector *)y2 = o2;
            *(HVX_UVector *)y3 = o3;
        }
    }
}

void bonsai_hmx_consume(unsigned nth, unsigned ith, void *data) {
    const struct bonsai_hmx_post_args *a = (const struct bonsai_hmx_post_args *)data;
    struct bonsai_hmx_pipe *p = a->pipe;
    const unsigned queries = a->queries;
    const unsigned blocks = a->blocks;
    const unsigned oc_count = a->oc_count;
    const unsigned total_tickets = oc_count * queries;
    const unsigned tokens = a->tokens;
    const unsigned pair_start = ith * 8u;
    const unsigned pair_end = pair_start + 8u;
    const unsigned mode_64 = p->mode_64;
    const size_t ticket_bytes = p->ticket_bytes;
    (void)nth;

    for (unsigned ticket = 0; ticket < total_tickets; ++ticket) {
        while (__atomic_load_n(&p->produced, __ATOMIC_ACQUIRE) <= ticket) {
            if (__atomic_load_n(&p->error, __ATOMIC_ACQUIRE) ||
                __atomic_load_n(&p->stop, __ATOMIC_ACQUIRE)) {
                return;
            }
            asm volatile("pause(#32)");
        }
        const unsigned oc = ticket / queries;
        const unsigned query = ticket % queries;
        const unsigned row = a->tile_row_base + oc * 32u;
        const unsigned valid = a->rows - row < 32u ? a->rows - row : 32u;
        const uint8_t *slot_base = p->raw + (size_t)(ticket & 1u) * ticket_bytes;
        const HVX_Vector *ws = a->weight_scales + (size_t)oc * blocks;
        const HVX_Vector *corr = a->corr_vh + (size_t)oc * blocks;
        float *out_col = (float *)((uintptr_t)a->out_data + (size_t)a->start_token * a->out_nb1) + row;

        if (mode_64) {
            const unsigned q64 = query * 64u;
            if (q64 + pair_start * 2u < tokens) {
                if (valid >= 32u && a->is_first_k && a->is_last_k && q64 + (pair_end - 1u) * 2u + 33u < tokens) {
                    const unsigned out_nt = ((((uintptr_t)out_col) | a->out_nb1) & 127u) == 0u;
                    consume64_ticket_single_k(
                        slot_base, ws, corr, a->scales_qf_t, a->stride_t, blocks,
                        pair_start, pair_end, q64, out_col, a->out_nb1, out_nt);
                } else {
                    for (unsigned pair = pair_start; pair < pair_end; ++pair) {
                        const unsigned r0 = q64 + pair * 2u;
                        if (r0 >= tokens) break;
                        const unsigned r3 = r0 + 33u;
                        if (r3 < tokens) {
                            const unsigned r1 = r0 + 1u, r2 = r0 + 32u;
                            float * restrict y0 = (float *)((uintptr_t)out_col + (size_t)r0 * a->out_nb1);
                            float * restrict y1 = (float *)((uintptr_t)out_col + (size_t)r1 * a->out_nb1);
                            float * restrict y2 = (float *)((uintptr_t)out_col + (size_t)r2 * a->out_nb1);
                            float * restrict y3 = (float *)((uintptr_t)out_col + (size_t)r3 * a->out_nb1);
                            if (valid >= 32u) {
                                consume64_fast4_full(
                                    slot_base, ws, corr, a->scales_qf_t, a->stride_t, blocks, pair,
                                    y0, y1, y2, y3, r0, r1, r2, r3, a->is_first_k, a->is_last_k);
                            } else {
                                consume64_fast4(
                                    slot_base, ws, corr, a->scales_qf_t, a->stride_t, blocks, pair,
                                    y0, y1, y2, y3, r0, r1, r2, r3, valid, a->is_first_k, a->is_last_k);
                            }
                        } else {
                            consume64_tail(slot_base, ws, corr, a->scales_qf_t, a->stride_t, blocks, pair, r0, tokens, out_col, a->out_nb1, valid, a->is_first_k, a->is_last_k);
                        }
                    }
                }
            }
        } else {
            const unsigned q32 = query * 32u;
            if (q32 + pair_start * 2u < tokens) {
                for (unsigned pair = pair_start; pair < pair_end; pair += 2u) {
                    const unsigned tok0 = q32 + pair * 2u;
                    if (tok0 >= tokens) break;
                    if (tok0 + 3u < tokens) {
                        consume32_fast4(slot_base, ws, a->scales_qf_t, a->stride_t, blocks, pair, out_col, a->out_nb1, tok0, valid, a->is_first_k, a->is_last_k);
                    } else {
                        const HVX_Vector qzero = Q6_Vqf32_vadd_VsfVsf(Q6_V_vzero(), Q6_V_vzero());
                        for (unsigned pp = pair; pp < pair + 2u && pp < pair_end; ++pp) {
                            const unsigned t0 = q32 + pp * 2u;
                            if (t0 >= tokens) break;
                            const int l1 = t0 + 1u < tokens;
                            float *y0 = (float *)((uintptr_t)out_col + (size_t)t0 * a->out_nb1);
                            float *y1 = l1 ? (float *)((uintptr_t)out_col + (size_t)(t0 + 1u) * a->out_nb1) : y0;
                            HVX_Vector h0 = a->is_first_k ? qzero : load_out_partial(y0, valid);
                            HVX_Vector h1 = l1 ? (a->is_first_k ? qzero : load_out_partial(y1, valid)) : qzero;
                            for (unsigned b = 0; b + 1u < blocks; b += 2u) {
                                const HVX_Vector r0 = *(const HVX_Vector *)(slot_base + (size_t)b * 2048u + pp * 128u);
                                const HVX_Vector r1 = *(const HVX_Vector *)(slot_base + (size_t)(b + 1u) * 2048u + pp * 128u);
                                const HVX_VectorPair qa = qfloat_pair_i16(Q6_Vh_vdeal_Vh(r0));
                                const HVX_VectorPair qb = qfloat_pair_i16(Q6_Vh_vdeal_Vh(r1));
                                const HVX_Vector ws0 = ws[b], ws1 = ws[b + 1u];
                                const uint32_t *xs = a->scales_qf_t + (size_t)(b >> 1) * a->stride_t;
                                const HVX_Vector u0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(qa), ws0),
                                                                               Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(qb), ws1));
                                h0 = Q6_Vqf32_vadd_Vqf32Vqf32(h0, Q6_Vqf32_vmpy_Vqf32Vqf32(u0, splat_qf32_bits(xs[t0])));
                                if (l1) {
                                    const HVX_Vector u1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(qa), ws0),
                                                                                   Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(qb), ws1));
                                    h1 = Q6_Vqf32_vadd_Vqf32Vqf32(h1, Q6_Vqf32_vmpy_Vqf32Vqf32(u1, splat_qf32_bits(xs[t0 + 1u])));
                                }
                            }
                            store_out_partial(y0, a->is_last_k ? Q6_Vsf_equals_Vqf32(h0) : h0, valid);
                            if (l1) store_out_partial(y1, a->is_last_k ? Q6_Vsf_equals_Vqf32(h1) : h1, valid);
                        }
                    }
                }
            }
        }
        __atomic_store_n(&p->consumed[ith], ticket + 1u, __ATOMIC_RELEASE);
    }
}
