#include "q6-hvx.h"
#include "q6-vector.h"
#include "q6-hmx-attn-pipe.h"
#include <HAP_perf.h>
#include <qurt.h>
#include <qurt_hmx.h>
#include <qurt_timer.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    const float *source;
    unsigned cap;
    unsigned heads;
    unsigned valid_len;
    unsigned alloc_blocks;
    uint8_t *k_hmx;
    uint8_t *v_hmx;
} q6_hmx_kv_layer;

typedef struct {
    q6_hmx_kv_layer layers[Q6_MAX_LAYERS];
} q6_hmx_attn_cache_t;

void q6_hmx_attn_reset(q6_hvx *c) {
    if (!c || !c->hmx_attn_cache) return;
    q6_hmx_attn_cache_t *cache = (q6_hmx_attn_cache_t *)c->hmx_attn_cache;
    for (unsigned i = 0; i < Q6_MAX_LAYERS; i++) cache->layers[i].valid_len = 0;
}

void q6_hmx_attn_clear(q6_hvx *c) {
    if (!c || !c->hmx_attn_cache) return;
    q6_hmx_attn_cache_t *cache = (q6_hmx_attn_cache_t *)c->hmx_attn_cache;
    for (unsigned i = 0; i < Q6_MAX_LAYERS; i++) {
        free(cache->layers[i].k_hmx);
        free(cache->layers[i].v_hmx);
    }
    free(cache);
    c->hmx_attn_cache = NULL;
}

static inline HVX_Vector hmx_max_f32(HVX_Vector a, HVX_Vector b) {
    return Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(a, b), a, b);
}

static inline float hmx_reduce_max_f32(HVX_Vector m) {
    for (unsigned s = 4; s < 128; s *= 2) {
        m = hmx_max_f32(m, Q6_V_vror_VR(m, s));
    }
    int bits = Q6_R_vextract_VR(m, 0);
    float val;
    memcpy(&val, &bits, 4);
    return val;
}

static inline float hmx_reduce_absmax_vecs(const HVX_Vector *vecs, unsigned count) {
    const HVX_Vector abs_mask = Q6_V_vsplat_R(0x7fffffff);
    HVX_Vector m = Q6_V_vand_VV(vecs[0], abs_mask);
    for (unsigned i = 1; i < count; i++) {
        m = Q6_Vw_vmax_VwVw(m, Q6_V_vand_VV(vecs[i], abs_mask));
    }
    for (unsigned s = 4; s < 128; s *= 2) {
        m = Q6_Vw_vmax_VwVw(m, Q6_V_vror_VR(m, s));
    }
    int bits = Q6_R_vextract_VR(m, 0);
    float val;
    memcpy(&val, &bits, 4);
    return val;
}

static inline int32_t hmx_reduce_sum_i32(HVX_Vector x) {
    for (unsigned s = 4; s < 128; s *= 2) {
        x = Q6_Vw_vadd_VwVw(x, Q6_V_vror_VR(x, s));
    }
    return Q6_R_vextract_VR(x, 0);
}

static inline HVX_Vector hmx_quant_vec_a8(HVX_Vector in_v, HVX_Vector inv_sc_v) {
    const HVX_Vector abs_mask = Q6_V_vsplat_R(0x7fffffff);
    const HVX_Vector half_v = q6_splat(0.5f);
    const HVX_Vector c127_v = Q6_V_vsplat_R(127);
    HVX_Vector normalized = q6_mul(in_v, inv_sc_v);
    HVX_Vector sign = Q6_Vw_vasr_VwR(normalized, 31);
    HVX_Vector mag = Q6_V_vand_VV(normalized, abs_mask);
    HVX_Vector rounded = q6_float_int(q6_add(mag, half_v));
    rounded = Q6_Vw_vmin_VwVw(rounded, c127_v);
    return Q6_Vw_vsub_VwVw(Q6_V_vxor_VV(rounded, sign), sign);
}

static inline HVX_Vector hmx_ufloat_round_u8(HVX_Vector x, HVX_Vector inv_sc) {
    HVX_Vector y = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
        Q6_Vqf32_vmpy_VsfVsf(x, inv_sc), q6_splat(0.5f)));
    HVX_Vector sh = Q6_Vw_vmax_VwVw(
        Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(150), Q6_Vuw_vlsr_VuwR(y, 23)), Q6_V_vzero());
    HVX_Vector mant = Q6_V_vor_VV(
        Q6_V_vand_VV(y, Q6_V_vsplat_R(0x7fffff)), Q6_V_vsplat_R(0x800000));
    return Q6_Vw_vmin_VwVw(Q6_Vw_vasr_VwVw(mant, sh), Q6_V_vsplat_R(255));
}

static inline HVX_Vector hmx_exp_neg_fast(HVX_Vector x) {
    const HVX_Vector minimum = q6_splat(-80.0f), zero = Q6_V_vzero();
    HVX_VectorPred under = Q6_Q_vcmp_gt_VsfVsf(minimum, x);
    x = Q6_V_vmux_QVV(under, minimum, x);
    x = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(x, zero), zero, x);
    HVX_Vector y = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
        Q6_Vqf32_vmpy_VsfVsf(x, q6_splat(-1.4426950408889634f)), q6_splat(0.5f)));
    HVX_Vector sh = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(150), Q6_Vuw_vlsr_VuwR(y, 23));
    HVX_Vector mant = Q6_V_vor_VV(Q6_V_vand_VV(y, Q6_V_vsplat_R(0x7fffff)), Q6_V_vsplat_R(0x800000));
    HVX_Vector k = Q6_Vw_vasr_VwVw(mant, sh);
    HVX_Vector kf = Q6_Vsf_equals_Vqf32(q6_int_qfloat(k));
    HVX_Vector rq = Q6_Vqf32_vadd_Vqf32Vqf32(
        Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(kf, q6_splat(0.693145751953125f)), x),
        Q6_Vqf32_vmpy_VsfVsf(kf, q6_splat(1.428606765330187e-6f)));
    HVX_Vector r = Q6_Vsf_equals_Vqf32(rq);
    HVX_Vector r2 = q6_mul(r, r);
    HVX_Vector r4 = q6_mul(r2, r2);
    HVX_Vector p01 = Q6_Vqf32_vadd_VsfVsf(q6_splat(1.0f), r);
    HVX_Vector p23 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(r, q6_splat(1.0f / 6.0f)), q6_splat(0.5f)));
    HVX_Vector p45 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(r, q6_splat(1.0f / 120.0f)), q6_splat(1.0f / 24.0f));
    HVX_Vector p456 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(p45, Q6_Vqf32_vmpy_VsfVsf(r2, q6_splat(1.0f / 720.0f))));
    HVX_Vector lo = Q6_Vqf32_vadd_Vqf32Vqf32(p01, Q6_Vqf32_vmpy_VsfVsf(r2, p23));
    HVX_Vector p = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(lo, Q6_Vqf32_vmpy_VsfVsf(r4, p456)));
    p = Q6_Vw_vsub_VwVw(p, Q6_Vw_vasl_VwR(k, 23));
    return Q6_V_vmux_QVV(under, zero, p);
}

static inline void hmx_attn_reconstruct64(
    const HVX_Vector *p0, const HVX_Vector *p1, const HVX_Vector *p2, const HVX_Vector *p3,
    unsigned pair, HVX_Vector *r0, HVX_Vector *r1, HVX_Vector *r2, HVX_Vector *r3) {
    HVX_Vector b0 = Q6_Vb_vdeal_Vb(Q6_Vb_vdeal_Vb(p2[pair]));
    HVX_Vector b1 = Q6_Vb_vdeal_Vb(Q6_Vb_vdeal_Vb(p3[pair]));
    HVX_Vector b2 = Q6_Vb_vdeal_Vb(Q6_Vb_vdeal_Vb(p0[pair]));
    HVX_Vector b3 = Q6_Vb_vdeal_Vb(Q6_Vb_vdeal_Vb(p1[pair]));
    HVX_VectorPair lo16 = Q6_W_vshuff_VVR(b1, b0, -1);
    HVX_VectorPair hi16 = Q6_W_vshuff_VVR(b3, b2, -1);
    HVX_VectorPair w02 = Q6_W_vshuff_VVR(Q6_V_lo_W(hi16), Q6_V_lo_W(lo16), -2);
    HVX_VectorPair w13 = Q6_W_vshuff_VVR(Q6_V_hi_W(hi16), Q6_V_hi_W(lo16), -2);
    *r0 = Q6_V_lo_W(w02); *r2 = Q6_V_hi_W(w02);
    *r1 = Q6_V_lo_W(w13); *r3 = Q6_V_hi_W(w13);
}

static inline size_t row_slot64(unsigned qt, unsigned m) {
    unsigned hi = (m & 31u) >= 16u;
    unsigned idx = ((m >> 5u) << 4u) | (m & 15u);
    return (size_t)qt * 128u + (size_t)hi * 64u + idx;
}

static void kv_store_f16(int kv_f16, float *y, const float *x, unsigned n) {
    if (!kv_f16) { memcpy(y, x, (size_t)n * 4u); return; }
    unsigned i = 0;
    for (; i + 32u <= n; i += 32u) {
        HVX_Vector v = *(const HVX_UVector *)(x + i), a = Q6_V_vand_VV(v, Q6_V_vsplat_R(0x7fffffff));
        HVX_Vector odd = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(v, 13), Q6_V_vsplat_R(1));
        HVX_Vector r = Q6_V_vand_VV(Q6_Vw_vadd_VwVw(v, Q6_Vw_vadd_VwVw(Q6_V_vsplat_R(4095), odd)), Q6_V_vsplat_R(0xffffe000u));
        HVX_Vector risk = Q6_V_vor_VV(Q6_V_vand_QR(Q6_Q_vcmp_gt_VuwVuw(Q6_V_vsplat_R(0x38800000), a), -1),
                                      Q6_V_vand_QR(Q6_Q_vcmp_gt_VuwVuw(a, Q6_V_vsplat_R(0x477fefff)), -1));
        for (unsigned sh = 4; sh < 128; sh *= 2) risk = Q6_V_vor_VV(risk, Q6_V_vror_VR(risk, sh));
        if (Q6_R_vextract_VR(risk, 0)) {
            for (unsigned j = 0; j < 32u; j++) y[i + j] = q6_half_round(x[i + j]);
        } else {
            *(HVX_UVector *)(y + i) = r;
        }
    }
    for (; i < n; i++) y[i] = q6_half_round(x[i]);
}

static const int32_t hmx_attn_lane_idx[32] __attribute__((aligned(128))) = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31
};

typedef struct {
    q6_hvx *c;
    unsigned main;
    int error;
    const float *qkv;
    size_t qs;
    float *keys;
    float *values;
    float *new_keys;
    float *new_values;
    uint8_t *k_hmx;
    uint8_t *v_hmx;
    void *mirror_data;
    unsigned H, cap, past, batch, blk0, end_blk, end_tok, alloc_blocks;
    unsigned sliding_wrap, first_pos, win_base, win_blocks;
    unsigned mirror_padded, sync_from, mirror_is_hf;
    unsigned kh_start, kh_end;
} hmx_kv_pack_job;

static void hmx_kv_pack_worker(void *arg) {
    hmx_kv_pack_job *j = (hmx_kv_pack_job *)arg;
    q6_hvx *c = j->c;
    if (!j->main && !c->worker_locked) {
        j->error = qurt_hvx_lock(QURT_HVX_MODE_128B);
        if (j->error) return;
        c->worker_locked = 1;
    }
    const unsigned d_blk = 4u, D = 128u;
    const unsigned alloc_blocks = j->alloc_blocks;
    const size_t k_blk_bytes = (size_t)d_blk * 1024u + 256u;
    const size_t v_blk_bytes = (size_t)d_blk * 1024u + 128u;
    const HVX_Vector mask_ff = Q6_V_vsplat_R(0xff);

    if (!j->sliding_wrap) {
        /* 1. Store incoming batch into canonical IEEE FP16 keys & values */
        for (unsigned n = 0; n < j->batch; n++) {
            const float *src = j->qkv + (size_t)n * j->qs + j->H;
            for (unsigned kh = j->kh_start; kh < j->kh_end; kh++) {
                float *kd = j->keys + ((size_t)kh * j->cap + j->past + n) * D;
                float *vd = j->values + ((size_t)kh * j->cap + j->past + n) * D;
                kv_store_f16(c->kv_f16, kd, src + kh * D, D);
                kv_store_f16(c->kv_f16, vd, src + 512u + kh * D, D);
            }
        }
    } else {
        /* Sliding wrap: keep keys/values ring untouched until FlashAttention completes */
        for (unsigned n = 0; n < j->batch; n++) {
            const float *src = j->qkv + (size_t)n * j->qs + j->H;
            for (unsigned kh = j->kh_start; kh < j->kh_end; kh++) {
                float *kd = j->new_keys + ((size_t)kh * j->batch + n) * D;
                float *vd = j->new_values + ((size_t)kh * j->batch + n) * D;
                kv_store_f16(c->kv_f16, kd, src + kh * D, D);
                kv_store_f16(c->kv_f16, vd, src + 512u + kh * D, D);
            }
        }
    }

    /* 2. Pack INT8 HMX layout */
    for (unsigned kh = j->kh_start; kh < j->kh_end; kh++) {
        const float *k_src_head = j->keys + (size_t)kh * j->cap * D;
        const float *v_src_head = j->values + (size_t)kh * j->cap * D;
        const float *k_new_head = j->new_keys ? (j->new_keys + (size_t)kh * j->batch * D) : NULL;
        const float *v_new_head = j->new_values ? (j->new_values + (size_t)kh * j->batch * D) : NULL;
        uint8_t *k_dst_head = j->k_hmx + (size_t)kh * alloc_blocks * k_blk_bytes;
        uint8_t *v_dst_head = j->v_hmx + (size_t)kh * alloc_blocks * v_blk_bytes;

        const unsigned loop_start = j->sliding_wrap ? 0u : j->blk0;
        const unsigned loop_end = j->sliding_wrap ? j->win_blocks : j->end_blk;

        for (unsigned b_idx = loop_start; b_idx < loop_end; b_idx++) {
            unsigned ks = j->sliding_wrap ? (j->win_base + b_idx * 32u) : (b_idx * 32u);
            unsigned valid_c = (j->end_tok - ks < 32u) ? (j->end_tok - ks) : 32u;
            uint8_t *k_blk = k_dst_head + (size_t)b_idx * k_blk_bytes;
            if (valid_c < 32u || (j->sliding_wrap && ks < j->first_pos)) memset(k_blk, 0, k_blk_bytes);
            float *k_sc = (float *)(k_blk + (size_t)d_blk * 1024u);
            int32_t *k_colsum = (int32_t *)(k_blk + (size_t)d_blk * 1024u + 128u);

            for (unsigned ci = 0; ci < valid_c; ci++) {
                unsigned pos = ks + ci;
                if (j->sliding_wrap && pos < j->first_pos) {
                    k_sc[ci] = 0.0f;
                    k_colsum[ci] = 0;
                    continue;
                }
                const float *kp;
                if (j->sliding_wrap && pos >= j->past) kp = k_new_head + (size_t)(pos - j->past) * D;
                else if (j->sliding_wrap) kp = k_src_head + (size_t)(pos % j->cap) * D;
                else kp = k_src_head + (size_t)pos * D;

                HVX_Vector kv[4];
                for (unsigned g = 0; g < d_blk; g++) kv[g] = *(const HVX_UVector *)(kp + g * 32u);
                float amax = hmx_reduce_absmax_vecs(kv, d_blk);
                float sc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
                float inv_sc = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
                k_sc[ci] = sc;

                HVX_Vector inv_v = q6_splat(inv_sc);
                HVX_Vector sum_v = Q6_V_vzero();
                for (unsigned g = 0; g < d_blk; g++) {
                    HVX_Vector qi = hmx_quant_vec_a8(kv[g], inv_v);
                    sum_v = Q6_Vw_vadd_VwVw(sum_v, qi);
                    HVX_Vector h16 = Q6_Vh_vpack_VwVw_sat(qi, qi);
                    HVX_Vector b8 = Q6_Vb_vpack_VhVh_sat(h16, h16);
                    uint32_t words[32] __attribute__((aligned(128)));
                    *(HVX_Vector *)words = b8;
                    uint8_t *ktile = k_blk + (size_t)g * 1024u;
                    for (unsigned s = 0; s < 8u; s++) {
                        ((uint32_t *)(ktile + (size_t)s * 128u))[ci] = words[s];
                    }
                }
                k_colsum[ci] = hmx_reduce_sum_i32(sum_v) << 7;
            }

            uint8_t *v_blk = v_dst_head + (size_t)b_idx * v_blk_bytes;
            float *v_sc = (float *)(v_blk + (size_t)d_blk * 1024u);
            for (unsigned s = 0; s < 8u; s++) {
                if (s * 4u >= valid_c) {
                    for (unsigned dt = 0; dt < d_blk; dt++) {
                        *(HVX_Vector *)(v_blk + (size_t)dt * 1024u + (size_t)s * 128u) = Q6_V_vzero();
                    }
                    for (unsigned m = 0; m < 4u; m++) v_sc[s * 4u + m] = 0.0f;
                    continue;
                }
                HVX_Vector vq[4][4];
                for (unsigned m = 0; m < 4u; m++) {
                    unsigned kk = s * 4u + m;
                    unsigned pos = ks + kk;
                    if (kk < valid_c && !(j->sliding_wrap && pos < j->first_pos)) {
                        const float *vp;
                        if (j->sliding_wrap && pos >= j->past) vp = v_new_head + (size_t)(pos - j->past) * D;
                        else if (j->sliding_wrap) vp = v_src_head + (size_t)(pos % j->cap) * D;
                        else vp = v_src_head + (size_t)pos * D;

                        HVX_Vector vv[4];
                        for (unsigned dt = 0; dt < d_blk; dt++) vv[dt] = *(const HVX_UVector *)(vp + dt * 32u);
                        float amax = hmx_reduce_absmax_vecs(vv, d_blk);
                        v_sc[kk] = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
                        HVX_Vector inv_v = q6_splat((amax > 1e-12f) ? (127.0f / amax) : 0.0f);
                        for (unsigned dt = 0; dt < d_blk; dt++) vq[m][dt] = hmx_quant_vec_a8(vv[dt], inv_v);
                    } else {
                        v_sc[kk] = 0.0f;
                        for (unsigned dt = 0; dt < d_blk; dt++) vq[m][dt] = Q6_V_vzero();
                    }
                }
                for (unsigned dt = 0; dt < d_blk; dt++) {
                    HVX_Vector p0 = Q6_V_vand_VV(vq[0][dt], mask_ff);
                    HVX_Vector p1 = Q6_Vw_vasl_VwR(Q6_V_vand_VV(vq[1][dt], mask_ff), 8);
                    HVX_Vector p2 = Q6_Vw_vasl_VwR(Q6_V_vand_VV(vq[2][dt], mask_ff), 16);
                    HVX_Vector p3 = Q6_Vw_vasl_VwR(vq[3][dt], 24);
                    *(HVX_Vector *)(v_blk + (size_t)dt * 1024u + (size_t)s * 128u) =
                        Q6_V_vor_VV(Q6_V_vor_VV(p0, p1), Q6_V_vor_VV(p2, p3));
                }
            }
        }
        if (j->mirror_data) {
            if (j->mirror_is_hf) {
                uint16_t *m_head = (uint16_t *)j->mirror_data + (size_t)kh * j->mirror_padded * 128u;
                if (!j->sliding_wrap) {
                    for (unsigned p = j->sync_from; p < j->end_tok; p++) {
                        q6_pack_key128_hf(m_head + (size_t)(p / 32u) * 4096u, p % 32u, k_src_head + (size_t)p * D);
                    }
                } else if (j->sync_from < j->past) {
                    unsigned ring_start = j->past > j->cap ? j->past - j->cap : 0u;
                    for (unsigned p = ring_start; p < j->past; p++) {
                        unsigned physical = p % j->cap;
                        q6_pack_key128_hf(m_head + (size_t)(physical / 32u) * 4096u, physical % 32u, k_src_head + (size_t)physical * D);
                    }
                }
            } else {
                float *m_head = (float *)j->mirror_data + (size_t)kh * j->mirror_padded * 128u;
                if (!j->sliding_wrap) {
                    for (unsigned p = j->sync_from; p < j->end_tok; p++) {
                        float *dst = m_head + (size_t)(p / 32u) * 4096u + (p % 32u);
                        const float *src = k_src_head + (size_t)p * D;
                        for (unsigned d = 0; d < D; d++) dst[d * 32u] = src[d];
                    }
                } else if (j->sync_from < j->past) {
                    unsigned ring_start = j->past > j->cap ? j->past - j->cap : 0u;
                    for (unsigned p = ring_start; p < j->past; p++) {
                        unsigned physical = p % j->cap;
                        float *dst = m_head + (size_t)(physical / 32u) * 4096u + (physical % 32u);
                        const float *src = k_src_head + (size_t)physical * D;
                        for (unsigned d = 0; d < D; d++) dst[d * 32u] = src[d];
                    }
                }
            }
        }
    }

    if (!j->main && !c->retain_hvx && !c->spin_active) {
        qurt_hvx_unlock();
        c->worker_locked = 0;
    }
}

typedef struct {
    q6_hvx *c;
    q6_hmx_attn_pipe *pipe;
    const float *qkv;
    const float *gates;
    const uint8_t *k_hmx;
    const uint8_t *v_hmx;
    float *out;
    size_t os, qs, gs;
    unsigned alloc_blocks, past, batch, cap;
    float inv_sqrt_d;
    unsigned kh, n_qt, total_q, kb_blk, bn, n_kblk;
    uint8_t *q_vtcm, *p_vtcm, *k_vtcm, *v_vtcm;
    HVX_Vector *o_vtcm;
    float *q_sc_vtcm, *m_vtcm, *l_vtcm, *alpha_vtcm, *ps_vtcm;
    HVX_Vector *k_sc_vtcm, *k_cs_vtcm, *v_sc_vtcm;
    uint32_t *kv_vlo, *kv_vhi;
    uint8_t *kv_nv;
    HVX_Vector *s_vtcm, *pt_vtcm, *p0_vtcm;
} hmx_attn_shared;

typedef struct {
    hmx_attn_shared *s;
    unsigned tid;
    unsigned main;
    int error;
} hmx_attn_worker_arg;

static void hmx_attn_init_q(hmx_attn_shared *s, unsigned tid) {
    const unsigned n_qt = s->n_qt;
    const unsigned qt0 = (n_qt * tid) / 2u;
    const unsigned qt1 = (n_qt * (tid + 1u)) / 2u;
    const unsigned d_blk = 4u, D = 128u, n_qpk = 4u;
    const HVX_Vector v128 = Q6_V_vsplat_R(128);

    for (unsigned qt = qt0; qt < qt1; qt++) {
        for (unsigned pair = 0; pair < 16u; pair++) {
            unsigned ms[4] = { pair * 2u, pair * 2u + 1u, pair * 2u + 32u, pair * 2u + 33u };
            HVX_Vector qv[4][4];
            HVX_Vector inv[4];
            int act[4];
            for (unsigned sub = 0; sub < 4u; sub++) {
                unsigned r = qt * 64u + ms[sub];
                if (r < s->total_q) {
                    act[sub] = 1;
                    unsigned qi = r >> 2u, qh_l = r & 3u;
                    const float *qp = s->qkv + (size_t)qi * s->qs + (size_t)(s->kh * n_qpk + qh_l) * D;
                    for (unsigned g = 0; g < d_blk; g++) qv[sub][g] = *(const HVX_UVector *)(qp + g * 32u);
                    float amax = hmx_reduce_absmax_vecs(qv[sub], d_blk);
                    float sc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
                    s->q_sc_vtcm[row_slot64(qt, ms[sub])] = sc * s->inv_sqrt_d;
                    inv[sub] = q6_splat((amax > 1e-12f) ? (127.0f / amax) : 0.0f);
                } else {
                    act[sub] = 0;
                    s->q_sc_vtcm[row_slot64(qt, ms[sub])] = 0.0f;
                }
            }
            for (unsigned g = 0; g < d_blk; g++) {
                HVX_Vector u0 = act[0] ? Q6_Vw_vadd_VwVw(hmx_quant_vec_a8(qv[0][g], inv[0]), v128) : v128;
                HVX_Vector u1 = act[1] ? Q6_Vw_vadd_VwVw(hmx_quant_vec_a8(qv[1][g], inv[1]), v128) : v128;
                HVX_Vector u2 = act[2] ? Q6_Vw_vadd_VwVw(hmx_quant_vec_a8(qv[2][g], inv[2]), v128) : v128;
                HVX_Vector u3 = act[3] ? Q6_Vw_vadd_VwVw(hmx_quant_vec_a8(qv[3][g], inv[3]), v128) : v128;
                HVX_Vector v02 = Q6_V_vor_VV(u0, Q6_Vw_vasl_VwR(u2, 8));
                HVX_Vector v13 = Q6_V_vor_VV(u1, Q6_Vw_vasl_VwR(u3, 8));
                *(HVX_Vector *)(s->q_vtcm + ((size_t)qt * d_blk + g) * 2048u + (size_t)pair * 128u) =
                    Q6_V_vor_VV(v02, Q6_Vw_vasl_VwR(v13, 16));
            }
        }
        HVX_Vector *op = s->o_vtcm + (size_t)qt * 64u * d_blk;
        for (unsigned i = 0; i < 64u * d_blk; i++) op[i] = Q6_V_vzero();
        for (unsigned m = 0; m < 64u; m++) {
            size_t sl = row_slot64(qt, m);
            s->m_vtcm[sl] = -1e30f;
            s->l_vtcm[sl] = 0.0f;
            s->alpha_vtcm[sl] = 1.0f;
            s->ps_vtcm[sl] = 0.0f;
        }
    }
}

static void hmx_attn_copy_kv(hmx_attn_shared *s, unsigned tid) {
    const unsigned n_kblk = s->n_kblk;
    const unsigned b0 = (n_kblk * tid) / 2u;
    const unsigned b1 = (n_kblk * (tid + 1u)) / 2u;
    const unsigned d_blk = 4u;
    const size_t k_blk_bytes = (size_t)d_blk * 1024u + 256u;
    const size_t v_blk_bytes = (size_t)d_blk * 1024u + 128u;
    const unsigned kb_blk = s->kb_blk;

    const uint8_t *k_head = s->k_hmx + (size_t)s->kh * s->alloc_blocks * k_blk_bytes;
    const uint8_t *v_head = s->v_hmx + (size_t)s->kh * s->alloc_blocks * v_blk_bytes;

    if (b0 < b1) {
        Q6_l2fetch_AP((void *)(k_head + (size_t)(kb_blk + b0) * k_blk_bytes),
                      Q6_P_combine_RR(128, Q6_R_combine_RlRl(128, (int)(k_blk_bytes / 128u))));
        Q6_l2fetch_AP((void *)(v_head + (size_t)(kb_blk + b0) * v_blk_bytes),
                      Q6_P_combine_RR(128, Q6_R_combine_RlRl(128, (int)(v_blk_bytes / 128u))));
    }

    for (unsigned b = b0; b < b1; b++) {
        if (b + 1u < b1) {
            Q6_l2fetch_AP((void *)(k_head + (size_t)(kb_blk + b + 1u) * k_blk_bytes),
                          Q6_P_combine_RR(128, Q6_R_combine_RlRl(128, (int)(k_blk_bytes / 128u))));
            Q6_l2fetch_AP((void *)(v_head + (size_t)(kb_blk + b + 1u) * v_blk_bytes),
                          Q6_P_combine_RR(128, Q6_R_combine_RlRl(128, (int)(v_blk_bytes / 128u))));
        }
        const HVX_Vector *ks = (const HVX_Vector *)(k_head + (size_t)(kb_blk + b) * k_blk_bytes);
        HVX_Vector *kd = (HVX_Vector *)(s->k_vtcm + (size_t)b * d_blk * 1024u);
        size_t kw_vecs = (size_t)d_blk * 8u;
        for (size_t i = 0; i < kw_vecs; i++) kd[i] = ks[i];
        s->k_sc_vtcm[b] = ks[kw_vecs];
        s->k_cs_vtcm[b] = ks[kw_vecs + 1u];

        /* Transpose V block order [b][dt] -> [dt][b] so PV producer uses contiguous :deep */
        const uint8_t *v_blk = v_head + (size_t)(kb_blk + b) * v_blk_bytes;
        for (unsigned dt = 0; dt < d_blk; dt++) {
            const HVX_Vector *vs_dt = (const HVX_Vector *)(v_blk + (size_t)dt * 1024u);
            HVX_Vector *vd_dt = (HVX_Vector *)(s->v_vtcm + ((size_t)dt * n_kblk + b) * 1024u);
            #pragma unroll
            for (size_t i = 0; i < 8u; i++) vd_dt[i] = vs_dt[i];
        }
        s->v_sc_vtcm[b] = *(const HVX_Vector *)(v_blk + (size_t)d_blk * 1024u);
    }
}

static void hmx_attn_stage1(hmx_attn_shared *s, unsigned consumer) {
    q6_hmx_attn_pipe *p = s->pipe;
    const unsigned n_active = p->n_active;
    const unsigned n_kblk = p->n_kblk;
    const unsigned batch = s->batch;
    const unsigned bn = s->bn;
    const unsigned pair_start = consumer * 8u;
    const HVX_Vector neg_inf_v = q6_splat(-1e30f);
    const HVX_Vector vzero = Q6_V_vzero();
    const HVX_Vector lane_idx_v = *(const HVX_Vector *)hmx_attn_lane_idx;

    HVX_Vector *sc_buf[4];
    HVX_Vector *up_buf[4];
    for (unsigned sub = 0; sub < 4u; sub++) {
        sc_buf[sub] = s->s_vtcm + ((size_t)consumer * 4u + sub) * 8u;
        up_buf[sub] = s->p0_vtcm + ((size_t)consumer * 4u + sub) * 8u;
    }
    HVX_Vector *pt_v = s->pt_vtcm + (size_t)consumer * 8u;

    for (unsigned ticket = 0; ticket < n_active; ticket++) {
        while (__atomic_load_n(&p->produced, __ATOMIC_ACQUIRE) <= ticket &&
               !__atomic_load_n(&p->error, __ATOMIC_ACQUIRE)) {
            asm volatile("pause(#64)");
        }
        if (__atomic_load_n(&p->error, __ATOMIC_ACQUIRE)) break;

        unsigned qt = p->active_list[ticket];
        const uint8_t *raw_slot = p->raw + (ticket & 1u) * p->slot_bytes;

        for (unsigned pair = pair_start; pair < pair_start + 8u; pair++) {
            const unsigned ms[4] = { pair * 2u, pair * 2u + 1u, pair * 2u + 32u, pair * 2u + 33u };
            size_t sl[4];
            unsigned qi[4];
            int act[4], any_act = 0, all_unmasked = (bn == 256u);
            for (unsigned sub = 0; sub < 4u; sub++) {
                sl[sub] = row_slot64(qt, ms[sub]);
                unsigned r = qt * 64u + ms[sub];
                qi[sub] = r >> 2u;
                act[sub] = (qi[sub] < batch) && (s->kv_nv[qi[sub]] > 0u);
                if (act[sub]) {
                    any_act = 1;
                    if (s->kv_vlo[qi[sub]] != 0u || s->kv_vhi[qi[sub]] != 256u) all_unmasked = 0;
                } else {
                    all_unmasked = 0;
                }
            }

            if (!any_act) {
                for (unsigned sub = 0; sub < 4u; sub++) {
                    s->alpha_vtcm[sl[sub]] = 1.0f; s->ps_vtcm[sl[sub]] = 0.0f;
                }
                for (unsigned b = 0; b < n_kblk; b++) {
                    *(HVX_Vector *)(s->p_vtcm + ((size_t)qt * 8u + b) * 2048u + (size_t)pair * 128u) = vzero;
                }
                continue;
            }

            if (all_unmasked) {
                HVX_Vector mv[4] = { neg_inf_v, neg_inf_v, neg_inf_v, neg_inf_v };
                HVX_Vector qsc_v[4];
                for (unsigned sub = 0; sub < 4u; sub++) qsc_v[sub] = q6_splat(s->q_sc_vtcm[sl[sub]]);
                for (unsigned b = 0; b < 8u; b++) {
                    const HVX_Vector *p0 = (const HVX_Vector *)(raw_slot + (size_t)b * 8192u);
                    HVX_Vector d[4];
                    hmx_attn_reconstruct64(p0, p0 + 16u, p0 + 32u, p0 + 48u, pair, &d[0], &d[1], &d[2], &d[3]);
                    HVX_Vector ksc = s->k_sc_vtcm[b], kcs = s->k_cs_vtcm[b];
                    #pragma unroll
                    for (unsigned sub = 0; sub < 4u; sub++) {
                        HVX_Vector ksc_q = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(ksc, qsc_v[sub]), vzero);
                        HVX_Vector dot = Q6_Vw_vsub_VwVw(d[sub], kcs);
                        HVX_Vector sc = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(q6_int_qfloat(dot), ksc_q));
                        sc_buf[sub][b] = sc;
                        mv[sub] = hmx_max_f32(mv[sub], sc);
                    }
                }
                unsigned nz_mask = 0u;
                for (unsigned sub = 0; sub < 4u; sub++) {
                    size_t slx = sl[sub];
                    float m_tile = hmx_reduce_max_f32(mv[sub]);
                    float m_old = s->m_vtcm[slx];
                    if (m_old > -1e29f && (m_tile - m_old) < -30.0f) {
                        s->alpha_vtcm[slx] = 1.0f; s->ps_vtcm[slx] = 0.0f;
                        continue;
                    }
                    float m_new = (m_tile > m_old) ? m_tile : m_old;
                    float alpha = (m_old <= -1e29f) ? 0.0f : expf(m_old - m_new);
                    s->alpha_vtcm[slx] = alpha;
                    HVX_Vector mn_v = q6_splat(m_new), sum_qf = vzero, pt_max_v = vzero;
                    for (unsigned b = 0; b < 8u; b++) {
                        HVX_Vector pv = hmx_exp_neg_fast(q6_sub(sc_buf[sub][b], mn_v));
                        sum_qf = Q6_Vqf32_vadd_Vqf32Vsf(sum_qf, pv);
                        HVX_Vector pt = q6_mul(pv, s->v_sc_vtcm[b]);
                        pt_v[b] = pt; pt_max_v = hmx_max_f32(pt_max_v, pt);
                    }
                    s->l_vtcm[slx] = s->l_vtcm[slx] * alpha + q6_reduce(sum_qf);
                    s->m_vtcm[slx] = m_new;
                    float pt_max = hmx_reduce_max_f32(pt_max_v);
                    if (pt_max > 1e-30f) {
                        nz_mask |= (1u << sub);
                        s->ps_vtcm[slx] = pt_max / 255.0f;
                        HVX_Vector inv_ps_v = q6_splat(255.0f / pt_max);
                        for (unsigned b = 0; b < 8u; b++) up_buf[sub][b] = hmx_ufloat_round_u8(pt_v[b], inv_ps_v);
                    } else {
                        s->ps_vtcm[slx] = 0.0f;
                    }
                }
                if (!nz_mask) {
                    for (unsigned b = 0; b < 8u; b++) {
                        *(HVX_Vector *)(s->p_vtcm + ((size_t)qt * 8u + b) * 2048u + (size_t)pair * 128u) = vzero;
                    }
                } else {
                    for (unsigned b = 0; b < 8u; b++) {
                        HVX_Vector u0 = (nz_mask & 1u) ? up_buf[0][b] : vzero;
                        HVX_Vector u1 = (nz_mask & 2u) ? up_buf[1][b] : vzero;
                        HVX_Vector u2 = (nz_mask & 4u) ? up_buf[2][b] : vzero;
                        HVX_Vector u3 = (nz_mask & 8u) ? up_buf[3][b] : vzero;
                        HVX_Vector v02 = Q6_V_vor_VV(u0, Q6_Vw_vasl_VwR(u2, 8));
                        HVX_Vector v13 = Q6_V_vor_VV(u1, Q6_Vw_vasl_VwR(u3, 8));
                        *(HVX_Vector *)(s->p_vtcm + ((size_t)qt * 8u + b) * 2048u + (size_t)pair * 128u) =
                            Q6_V_vor_VV(v02, Q6_Vw_vasl_VwR(v13, 16));
                    }
                }
                continue;
            }

            /* Causal / window masked path */
            uint32_t vlo[4], vhi[4];
            HVX_Vector vlo_v[4], vhi_v[4], qsc_v[4], mv[4];
            unsigned hitmask[4] = { 0u, 0u, 0u, 0u };
            for (unsigned sub = 0; sub < 4u; sub++) {
                vlo[sub] = act[sub] ? s->kv_vlo[qi[sub]] : 0u;
                vhi[sub] = act[sub] ? s->kv_vhi[qi[sub]] : 0u;
                vlo_v[sub] = Q6_V_vsplat_R((int32_t)vlo[sub]);
                vhi_v[sub] = Q6_V_vsplat_R((int32_t)vhi[sub]);
                qsc_v[sub] = q6_splat(s->q_sc_vtcm[sl[sub]]);
                mv[sub] = neg_inf_v;
            }
            for (unsigned b = 0; b < n_kblk; b++) {
                const HVX_Vector *p0 = (const HVX_Vector *)(raw_slot + (size_t)b * 8192u);
                HVX_Vector d[4];
                hmx_attn_reconstruct64(p0, p0 + 16u, p0 + 32u, p0 + 48u, pair, &d[0], &d[1], &d[2], &d[3]);
                HVX_Vector ksc = s->k_sc_vtcm[b], kcs = s->k_cs_vtcm[b];
                unsigned b_start = b * 32u, b_end = b_start + 32u;
                HVX_Vector k_idx = Q6_Vw_vadd_VwVw(lane_idx_v, Q6_V_vsplat_R((int32_t)b_start));
                for (unsigned sub = 0; sub < 4u; sub++) {
                    if (act[sub] && b_end > vlo[sub] && b_start < vhi[sub]) {
                        HVX_Vector ksc_q = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(ksc, qsc_v[sub]), vzero);
                        HVX_Vector dot = Q6_Vw_vsub_VwVw(d[sub], kcs);
                        HVX_Vector sc = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(q6_int_qfloat(dot), ksc_q));
                        if (b_start < vlo[sub] || b_end > vhi[sub]) {
                            HVX_VectorPred vm = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VwVw(vhi_v[sub], k_idx),
                                                            Q6_Q_not_Q(Q6_Q_vcmp_gt_VwVw(vlo_v[sub], k_idx)));
                            sc = Q6_V_vmux_QVV(vm, sc, neg_inf_v);
                        }
                        sc_buf[sub][b] = sc;
                        mv[sub] = hmx_max_f32(mv[sub], sc);
                        hitmask[sub] |= (1u << b);
                    } else {
                        sc_buf[sub][b] = neg_inf_v;
                    }
                }
            }
            for (unsigned sub = 0; sub < 4u; sub++) {
                size_t slx = sl[sub];
                unsigned hm = hitmask[sub];
                if (!hm) {
                    s->alpha_vtcm[slx] = 1.0f; s->ps_vtcm[slx] = 0.0f;
                    for (unsigned b = 0; b < n_kblk; b++) up_buf[sub][b] = vzero;
                    continue;
                }
                float m_tile = hmx_reduce_max_f32(mv[sub]);
                float m_old = s->m_vtcm[slx];
                if (m_tile > -1e29f && !(m_old > -1e29f && (m_tile - m_old) < -30.0f)) {
                    float m_new = (m_tile > m_old) ? m_tile : m_old;
                    float alpha = (m_old <= -1e29f) ? 0.0f : expf(m_old - m_new);
                    s->alpha_vtcm[slx] = alpha;
                    HVX_Vector mn_v = q6_splat(m_new), sum_qf = vzero, pt_max_v = vzero;
                    for (unsigned b = 0; b < n_kblk; b++) {
                        if (hm & (1u << b)) {
                            HVX_Vector pv = hmx_exp_neg_fast(q6_sub(sc_buf[sub][b], mn_v));
                            sum_qf = Q6_Vqf32_vadd_Vqf32Vsf(sum_qf, pv);
                            HVX_Vector pt = q6_mul(pv, s->v_sc_vtcm[b]);
                            pt_v[b] = pt; pt_max_v = hmx_max_f32(pt_max_v, pt);
                        } else {
                            pt_v[b] = vzero;
                        }
                    }
                    s->l_vtcm[slx] = s->l_vtcm[slx] * alpha + q6_reduce(sum_qf);
                    s->m_vtcm[slx] = m_new;
                    float pt_max = hmx_reduce_max_f32(pt_max_v);
                    if (pt_max > 1e-30f) {
                        s->ps_vtcm[slx] = pt_max / 255.0f;
                        HVX_Vector inv_ps_v = q6_splat(255.0f / pt_max);
                        for (unsigned b = 0; b < n_kblk; b++) {
                            up_buf[sub][b] = (hm & (1u << b)) ? hmx_ufloat_round_u8(pt_v[b], inv_ps_v) : vzero;
                        }
                    } else {
                        s->ps_vtcm[slx] = 0.0f;
                        for (unsigned b = 0; b < n_kblk; b++) up_buf[sub][b] = vzero;
                    }
                } else {
                    s->alpha_vtcm[slx] = 1.0f; s->ps_vtcm[slx] = 0.0f;
                    for (unsigned b = 0; b < n_kblk; b++) up_buf[sub][b] = vzero;
                }
            }
            for (unsigned b = 0; b < n_kblk; b++) {
                HVX_Vector v02 = Q6_V_vor_VV(up_buf[0][b], Q6_Vw_vasl_VwR(up_buf[2][b], 8));
                HVX_Vector v13 = Q6_V_vor_VV(up_buf[1][b], Q6_Vw_vasl_VwR(up_buf[3][b], 8));
                *(HVX_Vector *)(s->p_vtcm + ((size_t)qt * 8u + b) * 2048u + (size_t)pair * 128u) =
                    Q6_V_vor_VV(v02, Q6_Vw_vasl_VwR(v13, 16));
            }
        }
        __atomic_store_n(&p->consumed[consumer], ticket + 1u, __ATOMIC_RELEASE);
    }
}

static void hmx_attn_stage2(hmx_attn_shared *s, unsigned consumer) {
    q6_hmx_attn_pipe *p = s->pipe;
    const unsigned n_active = p->n_active;
    const unsigned d_blk = 4u;
    const unsigned pair_start = consumer * 8u;
    const HVX_Vector vzero = Q6_V_vzero();

    for (unsigned ticket = 0; ticket < n_active; ticket++) {
        while (__atomic_load_n(&p->produced, __ATOMIC_ACQUIRE) <= ticket &&
               !__atomic_load_n(&p->error, __ATOMIC_ACQUIRE)) {
            asm volatile("pause(#64)");
        }
        if (__atomic_load_n(&p->error, __ATOMIC_ACQUIRE)) break;

        unsigned qt = p->active_list[ticket];
        const uint8_t *raw_slot = p->raw + (ticket & 1u) * p->slot_bytes;

        for (unsigned pair = pair_start; pair < pair_start + 8u; pair++) {
            const unsigned ms[4] = { pair * 2u, pair * 2u + 1u, pair * 2u + 32u, pair * 2u + 33u };
            float a[4], ps[4];
            int up[4], any_up = 0;
            HVX_Vector alpha_v[4], ps_qf[4];
            HVX_Vector *o[4];
            for (unsigned sub = 0; sub < 4u; sub++) {
                size_t sl = row_slot64(qt, ms[sub]);
                a[sub] = s->alpha_vtcm[sl];
                ps[sub] = s->ps_vtcm[sl];
                up[sub] = (ps[sub] > 0.0f) || (a[sub] != 1.0f);
                if (up[sub]) {
                    any_up = 1;
                    alpha_v[sub] = q6_splat(a[sub]);
                    ps_qf[sub] = Q6_Vqf32_vadd_VsfVsf(q6_splat(ps[sub]), vzero);
                    o[sub] = s->o_vtcm + ((size_t)qt * 64u + ms[sub]) * d_blk;
                }
            }
            if (!any_up) continue;

            for (unsigned dt = 0; dt < d_blk; dt++) {
                const HVX_Vector *p0 = (const HVX_Vector *)(raw_slot + (size_t)dt * 8192u);
                HVX_Vector d[4];
                hmx_attn_reconstruct64(p0, p0 + 16u, p0 + 32u, p0 + 48u, pair, &d[0], &d[1], &d[2], &d[3]);
                #pragma unroll
                for (unsigned sub = 0; sub < 4u; sub++) {
                    if (up[sub]) {
                        HVX_Vector pv = Q6_Vqf32_vmpy_Vqf32Vqf32(q6_int_qfloat(d[sub]), ps_qf[sub]);
                        HVX_Vector acc = (a[sub] == 0.0f) ? pv :
                                         (a[sub] == 1.0f) ? Q6_Vqf32_vadd_Vqf32Vsf(pv, o[sub][dt]) :
                                         Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(o[sub][dt], alpha_v[sub]), pv);
                        o[sub][dt] = Q6_Vsf_equals_Vqf32(acc);
                    }
                }
            }
        }
        __atomic_store_n(&p->consumed[consumer], ticket + 1u, __ATOMIC_RELEASE);
    }
}

static void hmx_attn_finalize(hmx_attn_shared *s, unsigned tid) {
    const unsigned total_q = s->total_q;
    const unsigned r0 = (total_q * tid) / 2u;
    const unsigned r1 = (total_q * (tid + 1u)) / 2u;
    const unsigned d_blk = 4u, D = 128u, n_qpk = 4u;

    for (unsigned r = r0; r < r1; r++) {
        unsigned qt = r >> 6u, m = r & 63u;
        unsigned qi = r >> 2u, qh_l = r & 3u;
        float l = s->l_vtcm[row_slot64(qt, m)];
        float g = s->gates ? (1.0f / (1.0f + expf(-s->gates[(size_t)qi * s->gs + s->kh * n_qpk + qh_l]))) : 1.0f;
        float sc = (l > 0.0f) ? (g / l) : 0.0f;
        HVX_Vector sv = q6_splat(sc);
        const HVX_Vector *op = s->o_vtcm + (size_t)r * d_blk;
        HVX_UVector *dst = (HVX_UVector *)(s->out + (size_t)qi * s->os + (size_t)(s->kh * n_qpk + qh_l) * D);
        for (unsigned dt = 0; dt < d_blk; dt++) dst[dt] = q6_mul(op[dt], sv);
    }
}

static void hmx_worker_init_q(void *arg) {
    hmx_attn_worker_arg *w = (hmx_attn_worker_arg *)arg;
    q6_hvx *c = w->s->c;
    if (!w->main && !c->worker_locked) {
        w->error = qurt_hvx_lock(QURT_HVX_MODE_128B);
        if (w->error) return;
        c->worker_locked = 1;
    }
    hmx_attn_init_q(w->s, w->tid);
    if (!w->main && !c->retain_hvx && !c->spin_active) { qurt_hvx_unlock(); c->worker_locked = 0; }
}

static void hmx_worker_copy_kv(void *arg) {
    hmx_attn_worker_arg *w = (hmx_attn_worker_arg *)arg;
    q6_hvx *c = w->s->c;
    if (!w->main && !c->worker_locked) {
        w->error = qurt_hvx_lock(QURT_HVX_MODE_128B);
        if (w->error) return;
        c->worker_locked = 1;
    }
    hmx_attn_copy_kv(w->s, w->tid);
    if (!w->main && !c->retain_hvx && !c->spin_active) { qurt_hvx_unlock(); c->worker_locked = 0; }
}

static void hmx_worker_stage1(void *arg) {
    hmx_attn_worker_arg *w = (hmx_attn_worker_arg *)arg;
    q6_hvx *c = w->s->c;
    if (!w->main && !c->worker_locked) {
        w->error = qurt_hvx_lock(QURT_HVX_MODE_128B);
        if (w->error) return;
        c->worker_locked = 1;
    }
    hmx_attn_stage1(w->s, w->tid);
    if (!w->main && !c->retain_hvx && !c->spin_active) { qurt_hvx_unlock(); c->worker_locked = 0; }
}

static void hmx_worker_stage2(void *arg) {
    hmx_attn_worker_arg *w = (hmx_attn_worker_arg *)arg;
    q6_hvx *c = w->s->c;
    if (!w->main && !c->worker_locked) {
        w->error = qurt_hvx_lock(QURT_HVX_MODE_128B);
        if (w->error) return;
        c->worker_locked = 1;
    }
    hmx_attn_stage2(w->s, w->tid);
    if (!w->main && !c->retain_hvx && !c->spin_active) { qurt_hvx_unlock(); c->worker_locked = 0; }
}

static void hmx_worker_finalize(void *arg) {
    hmx_attn_worker_arg *w = (hmx_attn_worker_arg *)arg;
    q6_hvx *c = w->s->c;
    if (!w->main && !c->worker_locked) {
        w->error = qurt_hvx_lock(QURT_HVX_MODE_128B);
        if (w->error) return;
        c->worker_locked = 1;
    }
    hmx_attn_finalize(w->s, w->tid);
    if (!w->main && !c->retain_hvx && !c->spin_active) { qurt_hvx_unlock(); c->worker_locked = 0; }
}

int q6_attention_batch_hmx(q6_hvx *c, float *out, size_t os, float *qkv, size_t qs, float *keys, float *values,
                           const float *gates, size_t gs, unsigned H, unsigned D, unsigned heads, unsigned kv_heads,
                           unsigned past, unsigned batch, unsigned cap) {
    if (!c || !c->power_client || c->disable_hmx || c->hmx_legacy || H != 2048u || D != 128u || heads != 16u || kv_heads != 4u ||
        batch < 96u || batch > 256u || !cap || past > ~0u - batch - 31u ||
        ((past + batch > cap) && ((cap & 31u) != 0u)) ||
        !c->vtcm || c->vtcm_bytes < 2u * 1024u * 1024u) {
        return -100;
    }

    const unsigned end_tok = past + batch;
    const unsigned sliding_wrap = (end_tok > cap) ? 1u : 0u;
    const unsigned first_pos = (past + 1u > cap) ? (past + 1u - cap) : 0u;
    const unsigned win_base = sliding_wrap ? (first_pos & ~31u) : 0u;
    const unsigned win_blocks = sliding_wrap ? (((end_tok - win_base) + 31u) >> 5u) : 0u;

    /* Per-layer cache lookup / allocation */
    if (!c->hmx_attn_cache) {
        c->hmx_attn_cache = calloc(1, sizeof(q6_hmx_attn_cache_t));
        if (!c->hmx_attn_cache) return -100;
    }
    q6_hmx_attn_cache_t *cache = (q6_hmx_attn_cache_t *)c->hmx_attn_cache;
    q6_hmx_kv_layer *layer = NULL;
    for (unsigned i = 0; i < Q6_MAX_LAYERS; i++) {
        if (cache->layers[i].source == keys) { layer = &cache->layers[i]; break; }
        if (!cache->layers[i].source && !layer) layer = &cache->layers[i];
    }
    if (!layer) layer = &cache->layers[0];

    const unsigned d_blk = 4u, n_qpk = 4u;
    const unsigned N_blocks = (cap + 31u) / 32u;
    const unsigned max_blocks = N_blocks + (cap <= 4096u ? 8u : 0u);
    const unsigned need_blocks = sliding_wrap ? win_blocks : ((end_tok + 31u) >> 5u);
    const size_t k_blk_bytes = (size_t)d_blk * 1024u + 256u;
    const size_t v_blk_bytes = (size_t)d_blk * 1024u + 128u;
    if (layer->source != keys || layer->cap != cap || !layer->k_hmx || !layer->v_hmx) {
        free(layer->k_hmx);
        free(layer->v_hmx);
        layer->k_hmx = layer->v_hmx = NULL;
        layer->source = keys;
        layer->cap = cap;
        layer->heads = kv_heads;
        layer->alloc_blocks = 0;
        layer->valid_len = 0;
    }
    if (need_blocks > layer->alloc_blocks) {
        unsigned new_blocks = (need_blocks + 127u) & ~127u;
        if (new_blocks < 128u) new_blocks = 128u;
        if (new_blocks > max_blocks) new_blocks = max_blocks;
        if (new_blocks < need_blocks) new_blocks = need_blocks;
        const size_t k_total_bytes = (size_t)kv_heads * new_blocks * k_blk_bytes;
        const size_t v_total_bytes = (size_t)kv_heads * new_blocks * v_blk_bytes;
        uint8_t *nk = (uint8_t *)q6_alloc(k_total_bytes);
        uint8_t *nv = (uint8_t *)q6_alloc(v_total_bytes);
        if (!nk || !nv) {
            free(nk); free(nv);
            if (!layer->k_hmx || !layer->v_hmx) {
                free(layer->k_hmx); free(layer->v_hmx);
                layer->k_hmx = layer->v_hmx = NULL;
                layer->source = NULL;
            }
            return -100;
        }
        unsigned old_valid_blocks = (layer->valid_len + 31u) >> 5u;
        if (old_valid_blocks > layer->alloc_blocks) old_valid_blocks = layer->alloc_blocks;
        if (layer->k_hmx && layer->v_hmx && old_valid_blocks > 0u && !sliding_wrap) {
            for (unsigned kh = 0; kh < kv_heads; kh++) {
                memcpy(nk + (size_t)kh * new_blocks * k_blk_bytes,
                       layer->k_hmx + (size_t)kh * layer->alloc_blocks * k_blk_bytes,
                       (size_t)old_valid_blocks * k_blk_bytes);
                memcpy(nv + (size_t)kh * new_blocks * v_blk_bytes,
                       layer->v_hmx + (size_t)kh * layer->alloc_blocks * v_blk_bytes,
                       (size_t)old_valid_blocks * v_blk_bytes);
            }
        }
        free(layer->k_hmx);
        free(layer->v_hmx);
        layer->k_hmx = nk;
        layer->v_hmx = nv;
        layer->alloc_blocks = new_blocks;
    }
    if (sliding_wrap && win_blocks > layer->alloc_blocks) return -100;

    float *new_keys = NULL, *new_values = NULL;
    if (sliding_wrap) {
        size_t kv_bytes = (size_t)batch * 512u * 2u * sizeof(float);
        if (c->batch_kv_bytes < kv_bytes) {
            float *p = (float *)q6_alloc(kv_bytes);
            if (!p) return -100;
            free(c->batch_kv);
            c->batch_kv = p;
            c->batch_kv_bytes = kv_bytes;
        }
        new_keys = c->batch_kv;
        new_values = new_keys + (size_t)batch * 512u;
    }

    uint64_t t0 = HAP_perf_get_time_us();
    c->quant_valid = 0;
    c->hmx_a_valid = 0;

    const unsigned blk0 = (past < layer->valid_len ? past : layer->valid_len) >> 5u;
    const unsigned end_blk = (end_tok + 31u) >> 5u;
    unsigned mirror_padded = 0, sync_from = 0, mirror_is_hf = 0;
    void *mirror_data = q6_key_mirror_reserve(c, keys, kv_heads, past, batch, cap, &mirror_padded, &sync_from, &mirror_is_hf);

    hmx_kv_pack_job pk[2];
    for (unsigned i = 0; i < 2u; i++) {
        pk[i].c = c;
        pk[i].main = (i == 1u);
        pk[i].error = 0;
        pk[i].qkv = qkv;
        pk[i].qs = qs;
        pk[i].keys = keys;
        pk[i].values = values;
        pk[i].new_keys = new_keys;
        pk[i].new_values = new_values;
        pk[i].k_hmx = layer->k_hmx;
        pk[i].v_hmx = layer->v_hmx;
        pk[i].mirror_data = mirror_data;
        pk[i].H = H;
        pk[i].cap = cap;
        pk[i].past = past;
        pk[i].batch = batch;
        pk[i].blk0 = blk0;
        pk[i].end_blk = end_blk;
        pk[i].end_tok = end_tok;
        pk[i].alloc_blocks = layer->alloc_blocks;
        pk[i].sliding_wrap = sliding_wrap;
        pk[i].first_pos = first_pos;
        pk[i].win_base = win_base;
        pk[i].win_blocks = win_blocks;
        pk[i].mirror_padded = mirror_padded;
        pk[i].sync_from = sync_from;
        pk[i].mirror_is_hf = mirror_is_hf;
        pk[i].kh_start = i * 2u;
        pk[i].kh_end = i * 2u + 2u;
    }
    q6_dispatch2(c, hmx_kv_pack_worker, &pk[0], &pk[1], &pk[0].main);
    if (pk[0].error) { pk[0].main = 1; hmx_kv_pack_worker(&pk[0]); }
    layer->valid_len = sliding_wrap ? 0u : end_tok;

    if (q6_hmx_acquire(c) != 0) return -1;
    if (c->hmx_locked) {
        qurt_hmx_unlock();
        c->hmx_locked = 0;
    }

    uintptr_t vp = ((uintptr_t)c->vtcm + 2047u) & ~(uintptr_t)2047u;
    #define V_CARVE(ptr, type, bytes) do { \
        (ptr) = (type *)vp; \
        vp = (vp + (size_t)(bytes) + 2047u) & ~(uintptr_t)2047u; \
    } while (0)

    uint32_t *bias_b2 = NULL, *bias_b3 = NULL;
    uint8_t *q_vtcm = NULL, *p_vtcm = NULL, *k_vtcm = NULL, *v_vtcm = NULL, *raw = NULL;
    HVX_Vector *o_vtcm = NULL, *k_sc_vtcm = NULL, *k_cs_vtcm = NULL, *v_sc_vtcm = NULL;
    HVX_Vector *s_vtcm = NULL, *pt_vtcm = NULL, *p0_vtcm = NULL;
    float *q_sc_vtcm = NULL, *m_vtcm = NULL, *l_vtcm = NULL, *alpha_vtcm = NULL, *ps_vtcm = NULL;
    uint8_t *active_list = NULL, *kv_nv = NULL;
    uint32_t *kv_vlo = NULL, *kv_vhi = NULL;

    const unsigned max_qt = (batch * n_qpk + 63u) / 64u;
    const unsigned max_rows = max_qt * 64u;
    V_CARVE(bias_b2, uint32_t, 256u);
    V_CARVE(bias_b3, uint32_t, 256u);
    V_CARVE(q_vtcm, uint8_t, (size_t)max_qt * d_blk * 2048u);
    V_CARVE(p_vtcm, uint8_t, (size_t)max_qt * 8u * 2048u);
    V_CARVE(k_vtcm, uint8_t, 8u * (size_t)d_blk * 1024u);
    V_CARVE(v_vtcm, uint8_t, 8u * (size_t)d_blk * 1024u);
    V_CARVE(raw, uint8_t, 2u * 8u * 8192u);
    V_CARVE(o_vtcm, HVX_Vector, (size_t)max_rows * d_blk * 128u);
    V_CARVE(q_sc_vtcm, float, (size_t)max_qt * 128u * sizeof(float));
    V_CARVE(m_vtcm, float, (size_t)max_qt * 128u * sizeof(float));
    V_CARVE(l_vtcm, float, (size_t)max_qt * 128u * sizeof(float));
    V_CARVE(alpha_vtcm, float, (size_t)max_qt * 128u * sizeof(float));
    V_CARVE(ps_vtcm, float, (size_t)max_qt * 128u * sizeof(float));
    V_CARVE(k_sc_vtcm, HVX_Vector, 8u * 128u);
    V_CARVE(k_cs_vtcm, HVX_Vector, 8u * 128u);
    V_CARVE(v_sc_vtcm, HVX_Vector, 8u * 128u);
    V_CARVE(s_vtcm, HVX_Vector, 2u * 4u * 8u * 128u);
    V_CARVE(pt_vtcm, HVX_Vector, 2u * 8u * 128u);
    V_CARVE(p0_vtcm, HVX_Vector, 2u * 4u * 8u * 128u);
    V_CARVE(active_list, uint8_t, 128u);
    V_CARVE(kv_vlo, uint32_t, 128u * sizeof(uint32_t));
    V_CARVE(kv_vhi, uint32_t, 128u * sizeof(uint32_t));
    V_CARVE(kv_nv, uint8_t, 128u);
    #undef V_CARVE

    size_t used = (size_t)((uint8_t *)vp - c->vtcm);
    if ((uint8_t *)vp > c->vtcm + c->vtcm_bytes - 8192u) return -100;
    if (used > c->high_water) c->high_water = used;

    memset(bias_b2, 0, 256u);
    memset(bias_b3, 0, 256u);
    for (unsigned i = 0; i < 32u; i++) {
        bias_b2[i] = 0x2000u;
        bias_b3[i] = 0x200000u;
    }

    q6_hmx_attn_pipe pipe;
    memset(&pipe, 0, sizeof(pipe));
    pipe.raw = raw;
    pipe.bias_b2 = bias_b2;
    pipe.bias_b3 = bias_b3;
    pipe.active_list = active_list;
    pipe.d_blk = d_blk;
    pipe.p_stride_blocks = 8u;
    worker_pool_synctoken_init(&pipe.producer_sync, 1);

    hmx_attn_shared shared;
    memset(&shared, 0, sizeof(shared));
    shared.c = c;
    shared.pipe = &pipe;
    shared.qkv = qkv;
    shared.gates = gates;
    shared.k_hmx = layer->k_hmx;
    shared.v_hmx = layer->v_hmx;
    shared.out = out;
    shared.os = os;
    shared.qs = qs;
    shared.gs = gs;
    shared.alloc_blocks = layer->alloc_blocks;
    shared.past = past;
    shared.batch = batch;
    shared.cap = cap;
    shared.inv_sqrt_d = 1.0f / sqrtf((float)D);
    shared.total_q = batch * n_qpk;
    shared.n_qt = (shared.total_q + 63u) / 64u;
    shared.q_vtcm = q_vtcm;
    shared.p_vtcm = p_vtcm;
    shared.k_vtcm = k_vtcm;
    shared.v_vtcm = v_vtcm;
    shared.o_vtcm = o_vtcm;
    shared.q_sc_vtcm = q_sc_vtcm;
    shared.m_vtcm = m_vtcm;
    shared.l_vtcm = l_vtcm;
    shared.alpha_vtcm = alpha_vtcm;
    shared.ps_vtcm = ps_vtcm;
    shared.k_sc_vtcm = k_sc_vtcm;
    shared.k_cs_vtcm = k_cs_vtcm;
    shared.v_sc_vtcm = v_sc_vtcm;
    shared.kv_vlo = kv_vlo;
    shared.kv_vhi = kv_vhi;
    shared.kv_nv = kv_nv;
    shared.s_vtcm = s_vtcm;
    shared.pt_vtcm = pt_vtcm;
    shared.p0_vtcm = p0_vtcm;

    worker_pool_job_t prod_job = { q6_hmx_attn_producer, &pipe };
    if (worker_pool_submit(c->scalar_pool, prod_job) != 0) {
        worker_pool_synctoken_jobdone(&pipe.producer_sync);
        return -100;
    }

    const unsigned min_k = win_base;
    const unsigned max_k = end_tok;
    uint32_t gen = 0u;
    int failed = 0;
    uint64_t tiles_ran = 0ULL;
    hmx_attn_worker_arg wa[2] = { { &shared, 0u, 0u, 0 }, { &shared, 1u, 1u, 0 } };

    for (unsigned kh = 0; kh < kv_heads && !failed; kh++) {
        shared.kh = kh;
        wa[0].error = wa[1].error = 0;
        wa[0].main = 0; wa[1].main = 1;
        q6_dispatch2(c, hmx_worker_init_q, &wa[0], &wa[1], &wa[0].main);
        if (wa[0].error) { wa[0].main = 1; hmx_worker_init_q(&wa[0]); }

        for (unsigned kb = min_k; kb < max_k && !failed; kb += 256u) {
            unsigned bn = (max_k - kb < 256u) ? (max_k - kb) : 256u;
            unsigned n_kblk = (bn + 31u) / 32u;

            for (unsigned qi = 0; qi < batch; qi++) {
                unsigned qpos = past + qi;
                unsigned lo = (qpos + 1u > cap) ? (qpos + 1u - cap) : 0u;
                unsigned hi = qpos + 1u;
                unsigned a = (lo > kb) ? lo : kb;
                unsigned b = (hi < kb + bn) ? hi : (kb + bn);
                if (b > a) {
                    kv_vlo[qi] = a - kb;
                    kv_vhi[qi] = b - kb;
                    kv_nv[qi] = 1u;
                } else {
                    kv_vlo[qi] = 0u;
                    kv_vhi[qi] = 0u;
                    kv_nv[qi] = 0u;
                }
            }

            unsigned n_active = 0u;
            for (unsigned qt = 0u; qt < shared.n_qt; qt++) {
                int active = 0;
                unsigned r_start = qt * 64u;
                unsigned r_end = (r_start + 64u < shared.total_q) ? (r_start + 64u) : shared.total_q;
                for (unsigned r = r_start; r < r_end; r++) {
                    if (kv_nv[r >> 2u] > 0u) { active = 1; break; }
                }
                if (active) active_list[n_active++] = (uint8_t)qt;
            }
            if (n_active == 0u) continue;

            shared.kb_blk = (kb - win_base) >> 5u;
            shared.bn = bn;
            shared.n_kblk = n_kblk;
            wa[0].error = wa[1].error = 0;
            wa[0].main = 0; wa[1].main = 1;
            q6_dispatch2(c, hmx_worker_copy_kv, &wa[0], &wa[1], &wa[0].main);
            if (wa[0].error) { wa[0].main = 1; hmx_worker_copy_kv(&wa[0]); }

            /* Stage 1: QK^T HMX + HVX online softmax */
            pipe.mode = 1u;
            pipe.a = q_vtcm;
            pipe.w = k_vtcm;
            pipe.slot_bytes = (size_t)n_kblk * 8192u;
            pipe.n_active = n_active;
            pipe.n_kblk = n_kblk;
            __atomic_store_n(&pipe.produced, 0u, __ATOMIC_RELAXED);
            __atomic_store_n(&pipe.consumed[0], 0u, __ATOMIC_RELAXED);
            __atomic_store_n(&pipe.consumed[1], 0u, __ATOMIC_RELAXED);
            __atomic_store_n(&pipe.panel_ready, ++gen, __ATOMIC_RELEASE);

            wa[0].error = wa[1].error = 0;
            wa[0].main = 0; wa[1].main = 1;
            q6_dispatch2(c, hmx_worker_stage1, &wa[0], &wa[1], &wa[0].main);
            if (wa[0].error) { wa[0].main = 1; hmx_worker_stage1(&wa[0]); }
            while (__atomic_load_n(&pipe.panel_done, __ATOMIC_ACQUIRE) != gen &&
                   !__atomic_load_n(&pipe.error, __ATOMIC_ACQUIRE)) {
                asm volatile("pause(#64)");
            }
            if (__atomic_load_n(&pipe.error, __ATOMIC_ACQUIRE)) { failed = 1; break; }

            /* Stage 2: PV HMX + HVX O-rescale accumulate */
            unsigned n_stage2 = 0u;
            for (unsigned ai = 0; ai < n_active; ai++) {
                uint8_t qt = active_list[ai];
                int any_up = 0;
                for (unsigned m = 0; m < 64u; m++) {
                    size_t sl = row_slot64(qt, m);
                    if (ps_vtcm[sl] > 0.0f || alpha_vtcm[sl] != 1.0f) { any_up = 1; break; }
                }
                if (any_up) active_list[n_stage2++] = qt;
            }
            if (n_stage2 > 0u) {
                pipe.mode = 2u;
                pipe.a = p_vtcm;
                pipe.w = v_vtcm;
                pipe.slot_bytes = (size_t)d_blk * 8192u;
                pipe.n_active = n_stage2;
                __atomic_store_n(&pipe.produced, 0u, __ATOMIC_RELAXED);
                __atomic_store_n(&pipe.consumed[0], 0u, __ATOMIC_RELAXED);
                __atomic_store_n(&pipe.consumed[1], 0u, __ATOMIC_RELAXED);
                __atomic_store_n(&pipe.panel_ready, ++gen, __ATOMIC_RELEASE);

                wa[0].error = wa[1].error = 0;
                wa[0].main = 0; wa[1].main = 1;
                q6_dispatch2(c, hmx_worker_stage2, &wa[0], &wa[1], &wa[0].main);
                if (wa[0].error) { wa[0].main = 1; hmx_worker_stage2(&wa[0]); }
                while (__atomic_load_n(&pipe.panel_done, __ATOMIC_ACQUIRE) != gen &&
                       !__atomic_load_n(&pipe.error, __ATOMIC_ACQUIRE)) {
                    asm volatile("pause(#64)");
                }
                if (__atomic_load_n(&pipe.error, __ATOMIC_ACQUIRE)) { failed = 1; break; }
            }
            tiles_ran += (uint64_t)(n_active + n_stage2) * n_kblk * d_blk;
        }

        if (!failed) {
            wa[0].error = wa[1].error = 0;
            wa[0].main = 0; wa[1].main = 1;
            q6_dispatch2(c, hmx_worker_finalize, &wa[0], &wa[1], &wa[0].main);
            if (wa[0].error) { wa[0].main = 1; hmx_worker_finalize(&wa[0]); }
        }
    }

    __atomic_store_n(&pipe.stop, 1u, __ATOMIC_RELEASE);
    worker_pool_synctoken_wait(&pipe.producer_sync);

    if (failed) return -1;
    if (sliding_wrap) {
        for (unsigned kh = 0; kh < kv_heads; kh++) {
            float *k_dst_head = keys + (size_t)kh * cap * D;
            float *v_dst_head = values + (size_t)kh * cap * D;
            const float *k_src_head = new_keys + (size_t)kh * batch * D;
            const float *v_src_head = new_values + (size_t)kh * batch * D;
            uint16_t *m_head_hf = (mirror_data && mirror_is_hf) ? ((uint16_t *)mirror_data + (size_t)kh * mirror_padded * 128u) : NULL;
            float *m_head = (mirror_data && !mirror_is_hf) ? ((float *)mirror_data + (size_t)kh * mirror_padded * 128u) : NULL;
            for (unsigned n = 0; n < batch; n++) {
                unsigned physical = (past + n) % cap;
                float *kd = k_dst_head + (size_t)physical * D;
                float *vd = v_dst_head + (size_t)physical * D;
                const float *ks = k_src_head + (size_t)n * D;
                const float *vs = v_src_head + (size_t)n * D;
                #pragma unroll
                for (unsigned d = 0; d < D; d += 32u) {
                    *(HVX_Vector *)(kd + d) = *(const HVX_Vector *)(ks + d);
                    *(HVX_Vector *)(vd + d) = *(const HVX_Vector *)(vs + d);
                }
                if (m_head_hf) {
                    q6_pack_key128_hf(m_head_hf + (size_t)(physical / 32u) * 4096u, physical % 32u, ks);
                } else if (m_head) {
                    float *md = m_head + (size_t)(physical / 32u) * 4096u + (physical % 32u);
                    for (unsigned d = 0; d < D; d++) md[d * 32u] = ks[d];
                }
            }
        }
    }
    c->hmx_tiles += tiles_ran;
    c->attention_us += HAP_perf_get_time_us() - t0;
    return 0;
}
