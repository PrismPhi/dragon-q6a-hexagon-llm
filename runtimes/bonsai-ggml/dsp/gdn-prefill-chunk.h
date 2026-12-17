#pragma once

/* Chunkwise WY Gated Delta Net prefill for S_v == 128, K == 1, g->ne[0] == 1.
 * Transposes S[128][128] -> S_T[128][128] in VTCM so Pass 1 (S * k, S * q) and
 * Pass 2 (S <- g * S + W^T * K) use zero horizontal reductions and zero stack spills,
 * with vector-only chunk buffers in VTCM (152 KiB/thread) and scalar-indexed k_buf,
 * q_buf, KK, KQ in L1D-cached DDR scratch (18.5 KiB/thread).
 */
#include "hvx-utils.h"

#define GDN_CHUNK_SIZE 16u
#define GDN_CHUNK_VTCM_BYTES 155648u
#define GDN_CHUNK_L1_STRIDE 18944u

static inline float gdn_dot128_qf(const float * restrict a, const float * restrict b) {
    HVX_Vector acc = Q6_V_vzero();
    #pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
        acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc,
            Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *)(a + j * 32), *(const HVX_Vector *)(b + j * 32)));
    }
    return hvx_vec_get_f32(hvx_vec_reduce_sum_f32(Q6_Vsf_equals_Vqf32(acc)));
}

static inline void gdn_copy128_ua(float * restrict dst, const float * restrict src) {
    #pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
        *(HVX_Vector *)(dst + j * 32) = *(const HVX_UVector *)(src + j * 32);
    }
}

#define GDN_DEFINE_TRANSPOSE(FN_NAME, LOAD_VEC, STORE_VEC)                                         \
static void __attribute__((noinline)) FN_NAME(float * restrict dst, const float * restrict src) {  \
    static const uint8_t bitrev5[32] = {                                                           \
         0, 16,  8, 24,  4, 20, 12, 28,                                                            \
         2, 18, 10, 26,  6, 22, 14, 30,                                                            \
         1, 17,  9, 25,  5, 21, 13, 29,                                                            \
         3, 19, 11, 27,  7, 23, 15, 31                                                             \
    };                                                                                             \
    HVX_Vector t[32];                                                                              \
    for (unsigned r0 = 0; r0 < 128u; r0 += 32u) {                                                  \
        for (unsigned c0 = 0; c0 < 128u; c0 += 32u) {                                              \
            for (unsigned i = 0; i < 32u; i += 2u) {                                               \
                const HVX_Vector v0 = LOAD_VEC(src + (size_t)(r0 + i) * 128u + c0);                \
                const HVX_Vector v1 = LOAD_VEC(src + (size_t)(r0 + i + 1u) * 128u + c0);           \
                const HVX_VectorPair p = Q6_W_vshuff_VVR(v1, v0, -4);                              \
                t[i]      = Q6_V_lo_W(p);                                                          \
                t[i + 1u] = Q6_V_hi_W(p);                                                          \
            }                                                                                      \
            for (unsigned i = 0; i < 32u; i += 4u) {                                               \
                const HVX_VectorPair p0 = Q6_W_vshuff_VVR(t[i + 2u], t[i + 0u], -8);               \
                const HVX_VectorPair p1 = Q6_W_vshuff_VVR(t[i + 3u], t[i + 1u], -8);               \
                t[i + 0u] = Q6_V_lo_W(p0); t[i + 2u] = Q6_V_hi_W(p0);                              \
                t[i + 1u] = Q6_V_lo_W(p1); t[i + 3u] = Q6_V_hi_W(p1);                              \
            }                                                                                      \
            for (unsigned i = 0; i < 32u; i += 8u) {                                               \
                for (unsigned k = 0; k < 4u; ++k) {                                                \
                    const HVX_VectorPair p = Q6_W_vshuff_VVR(t[i + k + 4u], t[i + k], -16);        \
                    t[i + k]      = Q6_V_lo_W(p);                                                  \
                    t[i + k + 4u] = Q6_V_hi_W(p);                                                  \
                }                                                                                  \
            }                                                                                      \
            for (unsigned i = 0; i < 32u; i += 16u) {                                              \
                for (unsigned k = 0; k < 8u; ++k) {                                                \
                    const HVX_VectorPair p = Q6_W_vshuff_VVR(t[i + k + 8u], t[i + k], -32);        \
                    t[i + k]      = Q6_V_lo_W(p);                                                  \
                    t[i + k + 8u] = Q6_V_hi_W(p);                                                  \
                }                                                                                  \
            }                                                                                      \
            for (unsigned k = 0; k < 16u; ++k) {                                                   \
                const HVX_VectorPair p = Q6_W_vshuff_VVR(t[k + 16u], t[k], -64);                   \
                STORE_VEC(dst + (size_t)(c0 + bitrev5[k])       * 128u + r0, Q6_V_lo_W(p));        \
                STORE_VEC(dst + (size_t)(c0 + bitrev5[k + 16u]) * 128u + r0, Q6_V_hi_W(p));        \
            }                                                                                      \
        }                                                                                          \
    }                                                                                              \
}

#define GDN_LOAD_AL(p) (*(const HVX_Vector *)(p))
#define GDN_LOAD_UA(p) (*(const HVX_UVector *)(p))
#define GDN_STORE_AL(p, v) (*(HVX_Vector *)(p) = (v))
#define GDN_STORE_NT(p, v) (__builtin_nontemporal_store((v), (HVX_Vector *)(p)))

GDN_DEFINE_TRANSPOSE(gdn_transpose_128x128, GDN_LOAD_AL, GDN_STORE_AL)
GDN_DEFINE_TRANSPOSE(gdn_transpose_128x128_u, GDN_LOAD_UA, GDN_STORE_AL)
GDN_DEFINE_TRANSPOSE(gdn_transpose_128x128_nt, GDN_LOAD_AL, GDN_STORE_NT)

#undef GDN_STORE_NT
#undef GDN_STORE_AL
#undef GDN_LOAD_UA
#undef GDN_LOAD_AL
#undef GDN_DEFINE_TRANSPOSE

static __attribute__((noinline)) void gdn_prefill_pass1_st(
    const float * restrict S_T,
    const float * restrict k_buf,
    const float * restrict q_buf,
    float * restrict u_buf,
    float * restrict pq_buf,
    unsigned L
) {
    const HVX_Vector vzero = Q6_V_vzero();
    for (unsigned t = 0u; t < L; ++t) {
        const float * restrict kp = k_buf + t * 128u;
        const float * restrict qp = q_buf + t * 128u;
        HVX_Vector ak0 = vzero, ak1 = vzero, ak2 = vzero, ak3 = vzero;
        HVX_Vector aq0 = vzero, aq1 = vzero, aq2 = vzero, aq3 = vzero;
        #pragma clang loop unroll(disable)
        for (unsigned j = 0u; j < 128u; ++j) {
            const HVX_Vector * restrict sr = (const HVX_Vector *)(S_T + (size_t)j * 128u);
            const HVX_Vector sv0 = sr[0], sv1 = sr[1], sv2 = sr[2], sv3 = sr[3];
            const HVX_Vector kv = hvx_vec_splat_f32(kp[j]);
            const HVX_Vector qv = hvx_vec_splat_f32(qp[j]);
            ak0 = Q6_Vqf32_vadd_Vqf32Vqf32(ak0, Q6_Vqf32_vmpy_VsfVsf(sv0, kv));
            aq0 = Q6_Vqf32_vadd_Vqf32Vqf32(aq0, Q6_Vqf32_vmpy_VsfVsf(sv0, qv));
            ak1 = Q6_Vqf32_vadd_Vqf32Vqf32(ak1, Q6_Vqf32_vmpy_VsfVsf(sv1, kv));
            aq1 = Q6_Vqf32_vadd_Vqf32Vqf32(aq1, Q6_Vqf32_vmpy_VsfVsf(sv1, qv));
            ak2 = Q6_Vqf32_vadd_Vqf32Vqf32(ak2, Q6_Vqf32_vmpy_VsfVsf(sv2, kv));
            aq2 = Q6_Vqf32_vadd_Vqf32Vqf32(aq2, Q6_Vqf32_vmpy_VsfVsf(sv2, qv));
            ak3 = Q6_Vqf32_vadd_Vqf32Vqf32(ak3, Q6_Vqf32_vmpy_VsfVsf(sv3, kv));
            aq3 = Q6_Vqf32_vadd_Vqf32Vqf32(aq3, Q6_Vqf32_vmpy_VsfVsf(sv3, qv));
        }
        HVX_Vector * restrict uo  = (HVX_Vector *)(u_buf  + t * 128u);
        HVX_Vector * restrict pqo = (HVX_Vector *)(pq_buf + t * 128u);
        uo[0]  = Q6_Vsf_equals_Vqf32(ak0); uo[1]  = Q6_Vsf_equals_Vqf32(ak1);
        uo[2]  = Q6_Vsf_equals_Vqf32(ak2); uo[3]  = Q6_Vsf_equals_Vqf32(ak3);
        pqo[0] = Q6_Vsf_equals_Vqf32(aq0); pqo[1] = Q6_Vsf_equals_Vqf32(aq1);
        pqo[2] = Q6_Vsf_equals_Vqf32(aq2); pqo[3] = Q6_Vsf_equals_Vqf32(aq3);
    }
}

static __attribute__((noinline)) void gdn_prefill_pass2_st(
    float * restrict S_T,
    const float * restrict k_buf,
    const float * restrict w_buf,
    float g_end,
    unsigned L,
    unsigned t_start
) {
    const HVX_Vector g_chunk = hvx_vec_splat_f32(g_end);
    const HVX_Vector vzero = Q6_V_vzero();
    const bool zero_g = (g_end == 0.0f);
    for (unsigned j = 0; j < 128u; j += 4u) {
        HVX_Vector *s0 = (HVX_Vector *)(S_T + (size_t)(j + 0u) * 128u);
        HVX_Vector *s1 = (HVX_Vector *)(S_T + (size_t)(j + 1u) * 128u);
        HVX_Vector *s2 = (HVX_Vector *)(S_T + (size_t)(j + 2u) * 128u);
        HVX_Vector *s3 = (HVX_Vector *)(S_T + (size_t)(j + 3u) * 128u);
        HVX_Vector a00 = zero_g ? vzero : Q6_Vqf32_vmpy_VsfVsf(s0[0], g_chunk);
        HVX_Vector a01 = zero_g ? vzero : Q6_Vqf32_vmpy_VsfVsf(s0[1], g_chunk);
        HVX_Vector a02 = zero_g ? vzero : Q6_Vqf32_vmpy_VsfVsf(s0[2], g_chunk);
        HVX_Vector a03 = zero_g ? vzero : Q6_Vqf32_vmpy_VsfVsf(s0[3], g_chunk);
        HVX_Vector a10 = zero_g ? vzero : Q6_Vqf32_vmpy_VsfVsf(s1[0], g_chunk);
        HVX_Vector a11 = zero_g ? vzero : Q6_Vqf32_vmpy_VsfVsf(s1[1], g_chunk);
        HVX_Vector a12 = zero_g ? vzero : Q6_Vqf32_vmpy_VsfVsf(s1[2], g_chunk);
        HVX_Vector a13 = zero_g ? vzero : Q6_Vqf32_vmpy_VsfVsf(s1[3], g_chunk);
        HVX_Vector a20 = zero_g ? vzero : Q6_Vqf32_vmpy_VsfVsf(s2[0], g_chunk);
        HVX_Vector a21 = zero_g ? vzero : Q6_Vqf32_vmpy_VsfVsf(s2[1], g_chunk);
        HVX_Vector a22 = zero_g ? vzero : Q6_Vqf32_vmpy_VsfVsf(s2[2], g_chunk);
        HVX_Vector a23 = zero_g ? vzero : Q6_Vqf32_vmpy_VsfVsf(s2[3], g_chunk);
        HVX_Vector a30 = zero_g ? vzero : Q6_Vqf32_vmpy_VsfVsf(s3[0], g_chunk);
        HVX_Vector a31 = zero_g ? vzero : Q6_Vqf32_vmpy_VsfVsf(s3[1], g_chunk);
        HVX_Vector a32 = zero_g ? vzero : Q6_Vqf32_vmpy_VsfVsf(s3[2], g_chunk);
        HVX_Vector a33 = zero_g ? vzero : Q6_Vqf32_vmpy_VsfVsf(s3[3], g_chunk);

        #pragma clang loop unroll(disable)
        for (unsigned t = t_start; t < L; ++t) {
            const HVX_Vector * restrict wp = (const HVX_Vector *)(w_buf + t * 128u);
            const HVX_Vector w0 = wp[0], w1 = wp[1], w2 = wp[2], w3 = wp[3];
            const float * restrict kj = k_buf + t * 128u + j;
            const HVX_Vector k0 = hvx_vec_splat_f32(kj[0]);
            const HVX_Vector k1 = hvx_vec_splat_f32(kj[1]);
            const HVX_Vector k2 = hvx_vec_splat_f32(kj[2]);
            const HVX_Vector k3 = hvx_vec_splat_f32(kj[3]);

            a00 = Q6_Vqf32_vadd_Vqf32Vqf32(a00, Q6_Vqf32_vmpy_VsfVsf(w0, k0));
            a01 = Q6_Vqf32_vadd_Vqf32Vqf32(a01, Q6_Vqf32_vmpy_VsfVsf(w1, k0));
            a02 = Q6_Vqf32_vadd_Vqf32Vqf32(a02, Q6_Vqf32_vmpy_VsfVsf(w2, k0));
            a03 = Q6_Vqf32_vadd_Vqf32Vqf32(a03, Q6_Vqf32_vmpy_VsfVsf(w3, k0));

            a10 = Q6_Vqf32_vadd_Vqf32Vqf32(a10, Q6_Vqf32_vmpy_VsfVsf(w0, k1));
            a11 = Q6_Vqf32_vadd_Vqf32Vqf32(a11, Q6_Vqf32_vmpy_VsfVsf(w1, k1));
            a12 = Q6_Vqf32_vadd_Vqf32Vqf32(a12, Q6_Vqf32_vmpy_VsfVsf(w2, k1));
            a13 = Q6_Vqf32_vadd_Vqf32Vqf32(a13, Q6_Vqf32_vmpy_VsfVsf(w3, k1));

            a20 = Q6_Vqf32_vadd_Vqf32Vqf32(a20, Q6_Vqf32_vmpy_VsfVsf(w0, k2));
            a21 = Q6_Vqf32_vadd_Vqf32Vqf32(a21, Q6_Vqf32_vmpy_VsfVsf(w1, k2));
            a22 = Q6_Vqf32_vadd_Vqf32Vqf32(a22, Q6_Vqf32_vmpy_VsfVsf(w2, k2));
            a23 = Q6_Vqf32_vadd_Vqf32Vqf32(a23, Q6_Vqf32_vmpy_VsfVsf(w3, k2));

            a30 = Q6_Vqf32_vadd_Vqf32Vqf32(a30, Q6_Vqf32_vmpy_VsfVsf(w0, k3));
            a31 = Q6_Vqf32_vadd_Vqf32Vqf32(a31, Q6_Vqf32_vmpy_VsfVsf(w1, k3));
            a32 = Q6_Vqf32_vadd_Vqf32Vqf32(a32, Q6_Vqf32_vmpy_VsfVsf(w2, k3));
            a33 = Q6_Vqf32_vadd_Vqf32Vqf32(a33, Q6_Vqf32_vmpy_VsfVsf(w3, k3));
        }

        s0[0] = Q6_Vsf_equals_Vqf32(a00); s0[1] = Q6_Vsf_equals_Vqf32(a01);
        s0[2] = Q6_Vsf_equals_Vqf32(a02); s0[3] = Q6_Vsf_equals_Vqf32(a03);
        s1[0] = Q6_Vsf_equals_Vqf32(a10); s1[1] = Q6_Vsf_equals_Vqf32(a11);
        s1[2] = Q6_Vsf_equals_Vqf32(a12); s1[3] = Q6_Vsf_equals_Vqf32(a13);
        s2[0] = Q6_Vsf_equals_Vqf32(a20); s2[1] = Q6_Vsf_equals_Vqf32(a21);
        s2[2] = Q6_Vsf_equals_Vqf32(a22); s2[3] = Q6_Vsf_equals_Vqf32(a23);
        s3[0] = Q6_Vsf_equals_Vqf32(a30); s3[1] = Q6_Vsf_equals_Vqf32(a31);
        s3[2] = Q6_Vsf_equals_Vqf32(a32); s3[3] = Q6_Vsf_equals_Vqf32(a33);
    }
}

static void gdn_prefill_chunk_worker(unsigned nth, unsigned ith, void *data) {
    struct htp_ops_context *o = data;
    const struct htp_tensor *q = o->src[0], *k = o->src[1], *v = o->src[2];
    const struct htp_tensor *g = o->src[3], *beta = o->src[4], *state = o->src[5];
    const struct htp_tensor *dst = o->dst;

    const unsigned H = v->ne[1], n_tokens = v->ne[2], n_seqs = v->ne[3];
    const unsigned total_rows = H * n_seqs;
    if (ith >= total_rows) {
        return;
    }

    const unsigned rq3 = n_seqs / q->ne[3], rk3 = n_seqs / k->ne[3];
    const unsigned q_heads = q->ne[1], k_heads = k->ne[1];
    const float scale = 1.0f / sqrtf(128.0f);
    const HVX_Vector vscale = hvx_vec_splat_f32(scale);

    float * restrict S_T    = (float *)((uintptr_t)o->ctx->vtcm_base + (size_t)ith * GDN_CHUNK_VTCM_BYTES);
    float * restrict S_tmp  = S_T + 16384u;    // 64 KiB (VTCM)
    float * restrict pq_buf = S_tmp + 16384u;  // 64 KiB (VTCM)
    float * restrict v_buf  = pq_buf + 2048u;  // 8 KiB (VTCM)
    float * restrict u_buf  = v_buf + 2048u;   // 8 KiB (VTCM, total = 152 KiB)
    uint8_t * const l1_base = (uint8_t *)o->ctx->gdn_prefill_scratch + (size_t)ith * GDN_CHUNK_L1_STRIDE;
    float * restrict k_buf  = (float *)(l1_base + 0u);      // 8 KiB (L1D-cached)
    float * restrict q_buf  = (float *)(l1_base + 8320u);   // 8 KiB (L1D-cached)
    float * restrict KK     = (float *)(l1_base + 16640u);  // 1 KiB (L1D-cached)
    float * restrict KQ     = (float *)(l1_base + 17664u);  // 1 KiB (L1D-cached)

    float * restrict dst_base = (float *)(uintptr_t)dst->data;
    float * restrict state_out_base = dst_base + (size_t)128 * H * n_tokens * n_seqs;

    for (unsigned h_idx = ith; h_idx < total_rows; h_idx += nth) {
        const unsigned iv1 = h_idx % H, iv3 = h_idx / H;
        const unsigned iq1 = iv1 % q_heads, ik1 = iv1 % k_heads;
        const unsigned iq3 = iv3 / rq3, ik3 = iv3 / rk3;

        const size_t s_off = o->src[6]
            ? (size_t)((const int32_t *)(uintptr_t)o->src[6]->data)[iv3] * state->nb[1]
            : (size_t)iv3 * state->nb[3];
        const float * restrict s_in = (const float *)((uintptr_t)state->data + s_off) + (size_t)iv1 * 128 * 128;
        float * restrict s_out = state_out_base + ((size_t)iv3 * H + iv1) * 128 * 128;

        bool has_pos_g = false;
        for (unsigned t = 0; t < n_tokens; ++t) {
            const float gv = *(const float *)((uintptr_t)g->data +
                (size_t)iv3 * g->nb[3] + (size_t)t * g->nb[2] + (size_t)iv1 * g->nb[1]);
            if (!(gv <= 0.0f)) {
                has_pos_g = true;
                break;
            }
        }

        if (has_pos_g) {
            Q6_l2fetch_AP((void *)s_in, Q6_P_combine_RR(512, Q6_R_combine_RlRl(512, 32)));
            for (unsigned r = 0; r < 128u; ++r) {
                if ((r & 15u) == 0 && r + 32u < 128u) {
                    Q6_l2fetch_AP((void *)(s_in + (r + 32u) * 128u), Q6_P_combine_RR(512, Q6_R_combine_RlRl(512, 16)));
                }
                gdn_copy128_ua(S_tmp + r * 128u, s_in + r * 128u);
            }
            for (unsigned t = 0; t < n_tokens; ++t) {
                const float * qt = (const float *)((uintptr_t)q->data +
                    (size_t)iq3 * q->nb[3] + (size_t)t * q->nb[2] + (size_t)iq1 * q->nb[1]);
                const float * kt = (const float *)((uintptr_t)k->data +
                    (size_t)ik3 * k->nb[3] + (size_t)t * k->nb[2] + (size_t)ik1 * k->nb[1]);
                const float * vt = (const float *)((uintptr_t)v->data +
                    (size_t)iv3 * v->nb[3] + (size_t)t * v->nb[2] + (size_t)iv1 * v->nb[1]);
                const float gt = *(const float *)((uintptr_t)g->data +
                    (size_t)iv3 * g->nb[3] + (size_t)t * g->nb[2] + (size_t)iv1 * g->nb[1]);
                const float bt = *(const float *)((uintptr_t)beta->data +
                    (size_t)iv3 * beta->nb[3] + (size_t)t * beta->nb[2] + (size_t)iv1 * beta->nb[1]);
                gdn_copy128_ua(q_buf, qt);
                gdn_copy128_ua(k_buf, kt);
                float * attn_t = dst_base + (((size_t)iv3 * n_tokens + t) * H + iv1) * 128;
                gdn_prefill_fused_128(S_tmp, q_buf, k_buf, vt, expf(gt), bt, scale, attn_t);
            }
            for (unsigned i = 0; i < 128u * 128u; i += 32u) {
                *(HVX_UVector *)(s_out + i) = *(const HVX_Vector *)(S_tmp + i);
            }
            continue;
        }

        Q6_l2fetch_AP((void *)s_in, Q6_P_combine_RR(512, Q6_R_combine_RlRl(512, 128)));
        gdn_transpose_128x128_u(S_T, s_in);

        float b_arr[GDN_CHUNK_SIZE], G_arr[GDN_CHUNK_SIZE], gamma_arr[GDN_CHUNK_SIZE], inv_gamma[GDN_CHUNK_SIZE];
        const HVX_Vector vzero = Q6_V_vzero();

        for (unsigned c0 = 0; c0 < n_tokens; c0 += GDN_CHUNK_SIZE) {
            const unsigned L = (n_tokens - c0 < GDN_CHUNK_SIZE) ? (n_tokens - c0) : GDN_CHUNK_SIZE;
            double G_acc = 0.0;
            for (unsigned t = 0; t < L; ++t) {
                const unsigned tok = c0 + t;
                const float * qt = (const float *)((uintptr_t)q->data +
                    (size_t)iq3 * q->nb[3] + (size_t)tok * q->nb[2] + (size_t)iq1 * q->nb[1]);
                const float * kt = (const float *)((uintptr_t)k->data +
                    (size_t)ik3 * k->nb[3] + (size_t)tok * k->nb[2] + (size_t)ik1 * k->nb[1]);
                const float * vt = (const float *)((uintptr_t)v->data +
                    (size_t)iv3 * v->nb[3] + (size_t)tok * v->nb[2] + (size_t)iv1 * v->nb[1]);
                gdn_copy128_ua(q_buf + t * 128u, qt);
                gdn_copy128_ua(k_buf + t * 128u, kt);
                gdn_copy128_ua(v_buf + t * 128u, vt);
                const float gt = *(const float *)((uintptr_t)g->data +
                    (size_t)iv3 * g->nb[3] + (size_t)tok * g->nb[2] + (size_t)iv1 * g->nb[1]);
                b_arr[t] = *(const float *)((uintptr_t)beta->data +
                    (size_t)iv3 * beta->nb[3] + (size_t)tok * beta->nb[2] + (size_t)iv1 * beta->nb[1]);
                G_acc += (double)gt;
                const float Ga = (float)G_acc;
                G_arr[t] = Ga;
                gamma_arr[t] = (Ga < -88.0f) ? 0.0f : expf(Ga);
            }
            const bool fast_inv = (G_arr[L - 1u] > -34.0f);
            if (fast_inv) {
                for (unsigned t = 0; t < L; ++t) {
                    inv_gamma[t] = 1.0f / gamma_arr[t];
                }
            }

            // Pass 1 on transposed S_T: u_buf = S * k_t, pq_buf = S * q_t.
            gdn_prefill_pass1_st(S_T, k_buf, q_buf, u_buf, pq_buf, L);

            // Intra-chunk KK and KQ lower triangles in VTCM.
            for (unsigned i = 0; i < L; ++i) {
                const float *ki = k_buf + i * 128u;
                const float *qi = q_buf + i * 128u;
                const HVX_Vector ki0 = *(const HVX_Vector *)(ki + 0), ki1 = *(const HVX_Vector *)(ki + 32);
                const HVX_Vector ki2 = *(const HVX_Vector *)(ki + 64), ki3 = *(const HVX_Vector *)(ki + 96);
                const HVX_Vector qi0 = *(const HVX_Vector *)(qi + 0), qi1 = *(const HVX_Vector *)(qi + 32);
                const HVX_Vector qi2 = *(const HVX_Vector *)(qi + 64), qi3 = *(const HVX_Vector *)(qi + 96);
                const float gi = gamma_arr[i];
                const float Gi = G_arr[i];
                unsigned j = 0;
                for (; j + 4u <= i; j += 4u) {
                    float rel4[4];
                    if (fast_inv) {
                        for (unsigned sub = 0; sub < 4u; ++sub) {
                            rel4[sub] = gi * inv_gamma[j + sub];
                        }
                    } else {
                        for (unsigned sub = 0; sub < 4u; ++sub) {
                            const float diff = Gi - G_arr[j + sub];
                            rel4[sub] = (diff < -30.0f) ? 0.0f : expf(diff);
                        }
                        if (rel4[0] == 0.0f && rel4[1] == 0.0f && rel4[2] == 0.0f && rel4[3] == 0.0f) {
                            for (unsigned sub = 0; sub < 4u; ++sub) {
                                KK[i * 16u + j + sub] = 0.0f;
                                KQ[i * 16u + j + sub] = 0.0f;
                            }
                            continue;
                        }
                    }
                    HVX_Vector_x4 ak, aq;
                    #pragma unroll
                    for (unsigned sub = 0; sub < 4u; ++sub) {
                        const float *kj = k_buf + (j + sub) * 128u;
                        const HVX_Vector kj0 = *(const HVX_Vector *)(kj + 0), kj1 = *(const HVX_Vector *)(kj + 32);
                        const HVX_Vector kj2 = *(const HVX_Vector *)(kj + 64), kj3 = *(const HVX_Vector *)(kj + 96);
                        ak.v[sub] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
                            Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(ki0, kj0), Q6_Vqf32_vmpy_VsfVsf(ki1, kj1)),
                            Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(ki2, kj2), Q6_Vqf32_vmpy_VsfVsf(ki3, kj3))));
                        aq.v[sub] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
                            Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(qi0, kj0), Q6_Vqf32_vmpy_VsfVsf(qi1, kj1)),
                            Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(qi2, kj2), Q6_Vqf32_vmpy_VsfVsf(qi3, kj3))));
                    }
                    float dk[32] __attribute__((aligned(128))), dq[32] __attribute__((aligned(128)));
                    *(HVX_Vector *)dk = hvx_vec_reduce_sum_f32x4(ak);
                    *(HVX_Vector *)dq = hvx_vec_reduce_sum_f32x4(aq);
                    for (unsigned sub = 0; sub < 4u; ++sub) {
                        KK[i * 16u + j + sub] = rel4[sub] * dk[sub];
                        KQ[i * 16u + j + sub] = rel4[sub] * dq[sub];
                    }
                }
                for (; j < i; ++j) {
                    float rel;
                    if (fast_inv) {
                        rel = gi * inv_gamma[j];
                    } else {
                        const float diff = Gi - G_arr[j];
                        rel = (diff < -30.0f) ? 0.0f : expf(diff);
                    }
                    if (rel == 0.0f) {
                        KK[i * 16u + j] = 0.0f;
                        KQ[i * 16u + j] = 0.0f;
                    } else {
                        const float *kj = k_buf + j * 128u;
                        KK[i * 16u + j] = rel * gdn_dot128_qf(ki, kj);
                        KQ[i * 16u + j] = rel * gdn_dot128_qf(qi, kj);
                    }
                }
                KQ[i * 16u + i] = gdn_dot128_qf(qi, ki);
            }

            // Causal solve u_i in u_buf (overwriting pk_i in-place).
            for (unsigned i = 0; i < L; ++i) {
                const float gval = gamma_arr[i];
                const HVX_Vector vb = hvx_vec_splat_f32(b_arr[i]);
                const HVX_Vector * restrict pk = (const HVX_Vector *)(u_buf + i * 128u);
                const HVX_Vector * restrict vp = (const HVX_Vector *)(v_buf + i * 128u);
                HVX_Vector * restrict up = (HVX_Vector *)(u_buf + i * 128u);
                HVX_Vector acc[4];
                if (gval == 0.0f) {
                    #pragma unroll
                    for (unsigned c = 0; c < 4; ++c) acc[c] = vzero;
                } else {
                    const HVX_Vector vg = hvx_vec_splat_f32(gval);
                    #pragma unroll
                    for (unsigned c = 0; c < 4; ++c) acc[c] = Q6_Vqf32_vmpy_VsfVsf(pk[c], vg);
                }
                for (unsigned j = 0; j < i; ++j) {
                    const float kv = KK[i * 16u + j];
                    if (!fast_inv && kv == 0.0f) continue;
                    const HVX_Vector coeff = hvx_vec_splat_f32(kv);
                    const HVX_Vector * restrict uj = (const HVX_Vector *)(u_buf + j * 128u);
                    #pragma unroll
                    for (unsigned c = 0; c < 4; ++c) {
                        acc[c] = Q6_Vqf32_vadd_Vqf32Vqf32(acc[c], Q6_Vqf32_vmpy_VsfVsf(uj[c], coeff));
                    }
                }
                #pragma unroll
                for (unsigned c = 0; c < 4; ++c) {
                    const HVX_Vector diff = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(vp[c], Q6_Vsf_equals_Vqf32(acc[c])));
                    up[c] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(diff, vb));
                }
            }

            // Compute and store outputs directly to DDR.
            for (unsigned i = 0; i < L; ++i) {
                const float gval = gamma_arr[i];
                const HVX_Vector * restrict pqp = (const HVX_Vector *)(pq_buf + i * 128u);
                HVX_Vector acc[4];
                if (gval == 0.0f) {
                    #pragma unroll
                    for (unsigned c = 0; c < 4; ++c) acc[c] = vzero;
                } else {
                    const HVX_Vector vg = hvx_vec_splat_f32(gval);
                    #pragma unroll
                    for (unsigned c = 0; c < 4; ++c) acc[c] = Q6_Vqf32_vmpy_VsfVsf(pqp[c], vg);
                }
                for (unsigned j = 0; j <= i; ++j) {
                    const float kqv = KQ[i * 16u + j];
                    if (!fast_inv && kqv == 0.0f) continue;
                    const HVX_Vector coeff = hvx_vec_splat_f32(kqv);
                    const HVX_Vector * restrict uj = (const HVX_Vector *)(u_buf + j * 128u);
                    #pragma unroll
                    for (unsigned c = 0; c < 4; ++c) {
                        acc[c] = Q6_Vqf32_vadd_Vqf32Vqf32(acc[c], Q6_Vqf32_vmpy_VsfVsf(uj[c], coeff));
                    }
                }
                float * restrict attn_t = dst_base + (((size_t)iv3 * n_tokens + c0 + i) * H + iv1) * 128;
                if (((uintptr_t)attn_t & 127u) == 0u) {
                    #pragma unroll
                    for (unsigned c = 0; c < 4; ++c) {
                        __builtin_nontemporal_store(
                            Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(acc[c]), vscale)),
                            (HVX_Vector *)(attn_t + c * 32));
                    }
                } else {
                    #pragma unroll
                    for (unsigned c = 0; c < 4; ++c) {
                        *(HVX_UVector *)(attn_t + c * 32) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(acc[c]), vscale));
                    }
                }
            }

            // Scale u_j -> w_j in-place for chunk-end state update, skipping decayed-out prefix tokens.
            const float g_end = gamma_arr[L - 1u];
            const float G_end = G_arr[L - 1u];
            unsigned t_start = L - 1u;
            for (unsigned j = 0; j + 1u < L; ++j) {
                const float rel_end = fast_inv
                    ? (g_end * inv_gamma[j])
                    : ((G_end - G_arr[j] < -88.0f) ? 0.0f : expf(G_end - G_arr[j]));
                if (rel_end == 0.0f) continue;
                if (j < t_start) t_start = j;
                const HVX_Vector rel_v = hvx_vec_splat_f32(rel_end);
                HVX_Vector * restrict wj = (HVX_Vector *)(u_buf + j * 128u);
                #pragma unroll
                for (unsigned c = 0; c < 4; ++c) {
                    wj[c] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(wj[c], rel_v));
                }
            }

            // Pass 2 on transposed S_T: S_T <- gamma_{L-1} * S_T + sum_{t>=t_start} k_t * w_t^T.
            gdn_prefill_pass2_st(S_T, k_buf, u_buf, g_end, L, t_start);
        }

        if (h_idx + nth < total_rows) {
            const unsigned nh_idx = h_idx + nth;
            const unsigned niv1 = nh_idx % H, niv3 = nh_idx / H;
            const size_t ns_off = o->src[6]
                ? (size_t)((const int32_t *)(uintptr_t)o->src[6]->data)[niv3] * state->nb[1]
                : (size_t)niv3 * state->nb[3];
            const float * restrict ns_in = (const float *)((uintptr_t)state->data + ns_off) + (size_t)niv1 * 128 * 128;
            Q6_l2fetch_AP((void *)ns_in, Q6_P_combine_RR(512, Q6_R_combine_RlRl(512, 128)));
        }
        if (((uintptr_t)s_out & 127u) == 0u) {
            gdn_transpose_128x128_nt(s_out, S_T);
        } else {
            gdn_transpose_128x128(S_tmp, S_T);
            for (unsigned i = 0; i < 128u * 128u; i += 32u) {
                *(HVX_UVector *)(s_out + i) = *(const HVX_Vector *)(S_tmp + i);
            }
        }
    }
}
