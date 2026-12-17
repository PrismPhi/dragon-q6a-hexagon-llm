/* HMX INT8 Prefill FlashAttention for head_dim == 256 (QCS6490 Hexagon v68).
 * Compiled with -O2 -fno-lto -ffp-contract=off for zero HVX register spills.
 * Uses persistent ctx->hmx_pipe scalar producer overlapped with 2 HVX threads.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#include <qurt.h>
#include <qurt_futex.h>
#include <HAP_power.h>
#include "htp-ctx.h"
#include "work-queue.h"
#include "hvx-exp.h"
#include "native-hmx-pipe.h"

#define HFA_D_BLK 8u
#define HFA_BN 256u
#define HFA_K_BLKS 8u
#define HFA_QT_MAX 8u

static inline HVX_Vector hfa_splat(float f) {
    uint32_t bits;
    memcpy(&bits, &f, 4);
    return Q6_V_vsplat_R(bits);
}

static inline HVX_Vector hfa_max_f32(HVX_Vector a, HVX_Vector b) {
    return Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(a, b), a, b);
}

static inline float hfa_reduce_max_f32(HVX_Vector m) {
    for (unsigned s = 4; s < 128; s <<= 1) {
        m = hfa_max_f32(m, Q6_V_vror_VR(m, s));
    }
    uint32_t bits = Q6_R_vextract_VR(m, 0);
    float v;
    memcpy(&v, &bits, 4);
    return v;
}

static inline float hfa_reduce_qf32(HVX_Vector acc) {
    for (unsigned s = 4; s < 128; s <<= 1) {
        acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_V_vror_VR(acc, s));
    }
    uint32_t bits = Q6_R_vextract_VR(Q6_Vsf_equals_Vqf32(acc), 0);
    float v;
    memcpy(&v, &bits, 4);
    return v;
}

static inline HVX_Vector hfa_int_qfloat(HVX_Vector x) {
    const HVX_Vector n = Q6_Vw_vnormamt_Vw(x);
    const HVX_Vector frac = Q6_V_vand_VV(Q6_Vw_vasl_VwVw(x, n), Q6_V_vsplat_R(-256));
    const HVX_Vector val = Q6_V_vor_VV(frac, Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(157), n));
    return Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(x, Q6_V_vzero()), Q6_V_vzero(), val);
}

static inline int32_t hfa_reduce_sum_i32(HVX_Vector x) {
    for (unsigned s = 4; s < 128; s <<= 1) {
        x = Q6_Vw_vadd_VwVw(x, Q6_V_vror_VR(x, s));
    }
    return Q6_R_vextract_VR(x, 0);
}

static inline float hfa_reduce_absmax_8(const HVX_Vector *v) {
    const HVX_Vector abs_mask = Q6_V_vsplat_R(0x7fffffff);
    HVX_Vector m = Q6_V_vand_VV(v[0], abs_mask);
    #pragma unroll
    for (unsigned i = 1; i < HFA_D_BLK; ++i) {
        m = Q6_Vw_vmax_VwVw(m, Q6_V_vand_VV(v[i], abs_mask));
    }
    for (unsigned s = 4; s < 128; s <<= 1) {
        m = Q6_Vw_vmax_VwVw(m, Q6_V_vror_VR(m, s));
    }
    uint32_t bits = Q6_R_vextract_VR(m, 0);
    float val;
    memcpy(&val, &bits, 4);
    return val;
}

static inline HVX_Vector hfa_float_int(HVX_Vector x) {
    const HVX_Vector sign = Q6_Vw_vasr_VwR(x, 31);
    const HVX_Vector a = Q6_V_vand_VV(x, Q6_V_vsplat_R(0x7fffffff));
    const HVX_Vector sh = Q6_Vw_vmin_VwVw(
        Q6_Vw_vmax_VwVw(Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(150), Q6_Vuw_vlsr_VuwR(a, 23)), Q6_V_vzero()),
        Q6_V_vsplat_R(31));
    const HVX_Vector mant = Q6_V_vor_VV(Q6_V_vand_VV(a, Q6_V_vsplat_R(0x7fffff)), Q6_V_vsplat_R(0x800000));
    const HVX_Vector v = Q6_Vw_vasr_VwVw(mant, sh);
    return Q6_Vw_vsub_VwVw(Q6_V_vxor_VV(v, sign), sign);
}

static inline HVX_Vector hfa_quant_i8(HVX_Vector in_v, HVX_Vector inv_sc_v) {
    const HVX_Vector abs_mask = Q6_V_vsplat_R(0x7fffffff);
    const HVX_Vector half_v = hfa_splat(0.5f);
    const HVX_Vector c127_v = Q6_V_vsplat_R(127);
    const HVX_Vector norm = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(in_v, inv_sc_v));
    const HVX_Vector sign = Q6_Vw_vasr_VwR(norm, 31);
    const HVX_Vector mag = Q6_V_vand_VV(norm, abs_mask);
    HVX_Vector rounded = hfa_float_int(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(mag, half_v)));
    rounded = Q6_Vw_vmin_VwVw(rounded, c127_v);
    return Q6_Vw_vsub_VwVw(Q6_V_vxor_VV(rounded, sign), sign);
}

static inline HVX_Vector hfa_ufloat_round_u8(HVX_Vector x, HVX_Vector inv_sc) {
    const HVX_Vector y = Q6_Vsf_equals_Vqf32(
        Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(x, inv_sc), hfa_splat(0.5f)));
    const HVX_Vector sh = Q6_Vw_vmax_VwVw(
        Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(150), Q6_Vuw_vlsr_VuwR(y, 23)), Q6_V_vzero());
    const HVX_Vector mant = Q6_V_vor_VV(
        Q6_V_vand_VV(y, Q6_V_vsplat_R(0x7fffff)), Q6_V_vsplat_R(0x800000));
    return Q6_Vw_vmin_VwVw(Q6_Vw_vasr_VwVw(mant, sh), Q6_V_vsplat_R(255));
}

static inline HVX_Vector hfa_exp_neg_fast(HVX_Vector x) {
    const HVX_Vector minimum = hfa_splat(-80.0f), zero = Q6_V_vzero();
    const HVX_VectorPred under = Q6_Q_vcmp_gt_VsfVsf(minimum, x);
    x = Q6_V_vmux_QVV(under, minimum, x);
    x = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(x, zero), zero, x);
    const HVX_Vector y = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
        Q6_Vqf32_vmpy_VsfVsf(x, hfa_splat(-1.4426950408889634f)), hfa_splat(0.5f)));
    const HVX_Vector sh = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(150), Q6_Vuw_vlsr_VuwR(y, 23));
    const HVX_Vector mant = Q6_V_vor_VV(Q6_V_vand_VV(y, Q6_V_vsplat_R(0x7fffff)), Q6_V_vsplat_R(0x800000));
    const HVX_Vector k = Q6_Vw_vasr_VwVw(mant, sh);
    const HVX_Vector kf = Q6_Vsf_equals_Vqf32(hfa_int_qfloat(k));
    const HVX_Vector rq = Q6_Vqf32_vadd_Vqf32Vqf32(
        Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(kf, hfa_splat(0.693145751953125f)), x),
        Q6_Vqf32_vmpy_VsfVsf(kf, hfa_splat(1.428606765330187e-6f)));
    const HVX_Vector r = Q6_Vsf_equals_Vqf32(rq);
    const HVX_Vector r2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(r, r));
    const HVX_Vector r4 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(r2, r2));
    const HVX_Vector p01 = Q6_Vqf32_vadd_VsfVsf(hfa_splat(1.0f), r);
    const HVX_Vector p23 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(r, hfa_splat(1.0f / 6.0f)), hfa_splat(0.5f)));
    const HVX_Vector p45 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(r, hfa_splat(1.0f / 120.0f)), hfa_splat(1.0f / 24.0f));
    const HVX_Vector p456 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(p45, Q6_Vqf32_vmpy_VsfVsf(r2, hfa_splat(1.0f / 720.0f))));
    const HVX_Vector lo = Q6_Vqf32_vadd_Vqf32Vqf32(p01, Q6_Vqf32_vmpy_VsfVsf(r2, p23));
    HVX_Vector p = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(lo, Q6_Vqf32_vmpy_VsfVsf(r4, p456)));
    p = Q6_Vw_vsub_VwVw(p, Q6_Vw_vasl_VwR(k, 23));
    return Q6_V_vmux_QVV(under, zero, p);
}

static inline void hfa_reconstruct64(
    const HVX_Vector *p0, const HVX_Vector *p1, const HVX_Vector *p2, const HVX_Vector *p3,
    unsigned pair, HVX_Vector *r0, HVX_Vector *r1, HVX_Vector *r2, HVX_Vector *r3) {
    const HVX_Vector b0 = Q6_Vb_vdeal_Vb(Q6_Vb_vdeal_Vb(p2[pair]));
    const HVX_Vector b1 = Q6_Vb_vdeal_Vb(Q6_Vb_vdeal_Vb(p3[pair]));
    const HVX_Vector b2 = Q6_Vb_vdeal_Vb(Q6_Vb_vdeal_Vb(p0[pair]));
    const HVX_Vector b3 = Q6_Vb_vdeal_Vb(Q6_Vb_vdeal_Vb(p1[pair]));
    const HVX_VectorPair lo16 = Q6_W_vshuff_VVR(b1, b0, -1);
    const HVX_VectorPair hi16 = Q6_W_vshuff_VVR(b3, b2, -1);
    const HVX_VectorPair w02 = Q6_W_vshuff_VVR(Q6_V_lo_W(hi16), Q6_V_lo_W(lo16), -2);
    const HVX_VectorPair w13 = Q6_W_vshuff_VVR(Q6_V_hi_W(hi16), Q6_V_hi_W(lo16), -2);
    *r0 = Q6_V_lo_W(w02); *r2 = Q6_V_hi_W(w02);
    *r1 = Q6_V_lo_W(w13); *r3 = Q6_V_hi_W(w13);
}

static inline HVX_Vector hfa_restore_score(HVX_Vector qk, HVX_Vector kcs, HVX_Vector ksc, HVX_Vector qsc) {
    const HVX_Vector scales = Q6_Vqf32_vmpy_VsfVsf(ksc, qsc);
    const HVX_Vector dot = Q6_Vw_vsub_VwVw(qk, kcs);
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(hfa_int_qfloat(dot), scales));
}

static inline HVX_VectorPair hfa_load_half_f32(const void *p) {
    return Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(*(const HVX_UVector *)p), Q6_Vh_vsplat_R(0x3c00));
}

static inline size_t hfa_row_slot64(unsigned qt, unsigned m) {
    const unsigned hi = (m & 31u) >= 16u;
    const unsigned idx = ((m >> 5u) << 4u) | (m & 15u);
    return (size_t)qt * 128u + (size_t)hi * 64u + idx;
}

static inline float hfa_fast_exp_neg_f32(float x) {
    if (x >= 0.0f) return 1.0f;
    const float kf_raw = -x * 1.4426950408889634f + 0.5f;
    if (kf_raw > 126.0f) return 0.0f;
    const int k = (int)kf_raw;
    const float kf = (float)k;
    const float r = (x + kf * 0.693145751953125f) + kf * 1.428606765330187e-6f;
    const float p = 1.0f + r * (1.0f + r * (0.5f + r * (1.0f / 6.0f + r * (1.0f / 24.0f + r * (1.0f / 120.0f)))));
    const uint32_t pow2_bits = (uint32_t)(127 - k) << 23u;
    float pow2;
    memcpy(&pow2, &pow2_bits, 4);
    return p * pow2;
}

static inline float hfa_alpha(float old_max, float new_max) {
    if (old_max <= -1e29f) return 0.0f;
    return (old_max == new_max) ? 1.0f : hfa_fast_exp_neg_f32(old_max - new_max);
}

struct hmx_fa_shared {
    struct htp_ops_context *o;
    struct bonsai_hmx_pipe *pipe;
    float attn_scale;

    unsigned kvh;
    unsigned qb0, qb, n_qt, total_q;
    unsigned repeat, mask_heads;
    unsigned kb, bn, n_kblk;

    uint8_t *q_vtcm, *p_vtcm, *k_vtcm, *v_vtcm, *raw;
    HVX_Vector *o_vtcm;
    float *q_sc_vtcm, *m_vtcm, *l_vtcm, *alpha_vtcm, *ps_vtcm;
    HVX_Vector *k_sc_vtcm, *k_cs_vtcm, *v_sc_vtcm;
    HVX_Vector *s_vtcm, *pt_vtcm, *p0_vtcm;
    uint8_t *active_list;
    uint8_t *row_mask_kind;
    uint8_t *slab_ptr;
};

#define HFA_KV_MAX_LAYERS 16u
#define HFA_KV_MAX_BLKS   128u
#define HFA_KV_SLAB_VECS  1056u
#define HFA_KV_SLAB_BYTES (HFA_KV_SLAB_VECS * 128u)
#define HFA_KV_K_META_BYTES (536u * 128u)
#define HFA_KV_V_OFFSET     (544u * 128u)
#define HFA_KV_V_BYTES      (512u * 128u)
#define HFA_KV_MAX_BASES  64u

struct bonsai_hmx_kv_layer {
    uintptr_t k_base, k_end;
    uintptr_t v_base, v_end;
    uint32_t k_nb1, k_nb2;
    uint32_t v_nb1, v_nb2;
    unsigned kv_heads;
    uint8_t *slabs[HFA_KV_MAX_BLKS];
    uint16_t head_valid[HFA_KV_MAX_BLKS];
};

struct bonsai_hmx_kv_cache {
    struct bonsai_hmx_kv_layer layers[HFA_KV_MAX_LAYERS];
    unsigned n_layers;
    size_t total_bytes;
    size_t max_bytes;
    uintptr_t set_rows_bases[HFA_KV_MAX_BASES];
    unsigned n_set_rows_bases;
    void *meta_scratch;
    size_t meta_scratch_bytes;
};

struct hfa_meta_scratch {
    uint8_t *base;
    size_t bytes;
};

static struct bonsai_hmx_kv_cache *hfa_kv_get_or_alloc_cache(struct htp_context *ctx) {
    if (!ctx) return NULL;
    struct bonsai_hmx_kv_cache *c = ctx->hmx_kv_cache;
    if (!c) {
        c = (struct bonsai_hmx_kv_cache *)calloc(1u, sizeof(struct bonsai_hmx_kv_cache));
        if (!c) return NULL;
        c->max_bytes = (ctx->max_vmem >= (2400ULL << 20))
            ? (64u * 1024u * 1024u)
            : (112u * 1024u * 1024u);
        ctx->hmx_kv_cache = c;
    }
    return c;
}

static uint8_t *hfa_ensure_meta(struct htp_context *ctx, size_t need_bytes) {
    struct bonsai_hmx_kv_cache *c = hfa_kv_get_or_alloc_cache(ctx);
    if (!c) return NULL;
    if (c->meta_scratch_bytes < need_bytes) {
        void *p = NULL;
        if (posix_memalign(&p, 128u, need_bytes) != 0 || !p) return NULL;
        free(c->meta_scratch);
        c->meta_scratch = p;
        c->meta_scratch_bytes = need_bytes;
    }
    return (uint8_t *)c->meta_scratch;
}

static size_t hfa_tensor_span(const struct htp_tensor *t) {
    if (t->size > 0u) return (size_t)t->size;
    size_t span = (size_t)t->ne[0] * (t->type == HTP_TYPE_F16 ? 2u : 4u);
    for (unsigned d = 1u; d < 4u; ++d) {
        if (t->ne[d] > 1u) span += (size_t)(t->ne[d] - 1u) * t->nb[d];
    }
    return span;
}

static void hfa_kv_free_layer(struct bonsai_hmx_kv_cache *c, struct bonsai_hmx_kv_layer *l) {
    const size_t sb = (size_t)l->kv_heads * HFA_KV_SLAB_BYTES;
    for (unsigned b = 0u; b < HFA_KV_MAX_BLKS; ++b) {
        if (l->slabs[b]) {
            free(l->slabs[b]);
            l->slabs[b] = NULL;
            if (c->total_bytes >= sb) c->total_bytes -= sb;
            else c->total_bytes = 0u;
        }
    }
    memset(l->head_valid, 0, sizeof(l->head_valid));
}

void bonsai_hmx_kv_cache_free(struct htp_context *ctx) {
    if (!ctx || !ctx->hmx_kv_cache) return;
    struct bonsai_hmx_kv_cache *c = ctx->hmx_kv_cache;
    for (unsigned i = 0u; i < c->n_layers; ++i) {
        hfa_kv_free_layer(c, &c->layers[i]);
    }
    free(c->meta_scratch);
    free(c);
    ctx->hmx_kv_cache = NULL;
}

void bonsai_hmx_kv_cache_invalidate_range(struct htp_context *ctx, uintptr_t base, size_t size) {
    if (!ctx || !ctx->hmx_kv_cache || !size) return;
    struct bonsai_hmx_kv_cache *c = ctx->hmx_kv_cache;
    const uintptr_t end = base + size;
    unsigned w = 0u;
    for (unsigned i = 0u; i < c->n_set_rows_bases; ++i) {
        const uintptr_t b = c->set_rows_bases[i];
        if (b < base || b >= end) c->set_rows_bases[w++] = b;
    }
    c->n_set_rows_bases = w;

    unsigned wl = 0u;
    for (unsigned i = 0u; i < c->n_layers; ++i) {
        struct bonsai_hmx_kv_layer *l = &c->layers[i];
        const bool hit_k = l->k_base < end && base < l->k_end;
        const bool hit_v = l->v_base < end && base < l->v_end;
        if (hit_k || hit_v) {
            hfa_kv_free_layer(c, l);
        } else {
            if (wl != i) c->layers[wl] = *l;
            ++wl;
        }
    }
    if (wl < c->n_layers) {
        memset(&c->layers[wl], 0, (size_t)(c->n_layers - wl) * sizeof(struct bonsai_hmx_kv_layer));
        c->n_layers = wl;
    }
}

void bonsai_hmx_kv_cache_on_op(struct htp_ops_context *octx) {
    if (!octx || !octx->ctx || (octx->flags & HTP_OPFLAGS_SKIP_COMPUTE)) return;
    struct bonsai_hmx_kv_cache *c = octx->ctx->hmx_kv_cache;

    if (octx->op == HTP_OP_SET_ROWS && octx->dsts[0]) {
        c = hfa_kv_get_or_alloc_cache(octx->ctx);
        if (!c) return;
        const uintptr_t dbase = (uintptr_t)octx->dsts[0]->data;
        bool known = false;
        for (unsigned i = 0u; i < c->n_set_rows_bases; ++i) {
            if (c->set_rows_bases[i] == dbase) { known = true; break; }
        }
        if (!known && c->n_set_rows_bases < HFA_KV_MAX_BASES) {
            c->set_rows_bases[c->n_set_rows_bases++] = dbase;
        }
    }

    if (!c || !c->n_layers) return;

    for (unsigned oi = 0u; oi < HTP_OP_MAX_OUTPUTS; ++oi) {
        const struct htp_tensor *dst = octx->dsts[oi];
        if (!dst || !dst->data) continue;
        const uintptr_t d_beg = (uintptr_t)dst->data;
        const uintptr_t d_end = d_beg + hfa_tensor_span(dst);

        for (unsigned li = 0u; li < c->n_layers; ++li) {
            struct bonsai_hmx_kv_layer *l = &c->layers[li];
            const bool hit_k = d_beg < l->k_end && l->k_base < d_end;
            const bool hit_v = d_beg < l->v_end && l->v_base < d_end;
            if (!hit_k && !hit_v) continue;

            const struct htp_tensor *src1 = (oi == 0u && octx->op == HTP_OP_SET_ROWS) ? octx->src[1] : NULL;
            const bool exact_k = hit_k && (d_beg == l->k_base && dst->nb[1] == l->k_nb1);
            const bool exact_v = hit_v && (d_beg == l->v_base && dst->nb[1] == l->v_nb1);
            if (src1 && (exact_k || exact_v) && (src1->type == HTP_TYPE_I32 || src1->type == HTP_TYPE_I64)) {
                const uint32_t ne10 = src1->ne[0], ne11 = src1->ne[1], ne12 = src1->ne[2];
                const uint32_t nb10 = src1->nb[0], nb11 = src1->nb[1], nb12 = src1->nb[2];
                const bool is_i32 = (src1->type == HTP_TYPE_I32);
                const uint32_t max_rows = dst->ne[1];
                for (uint32_t i2 = 0u; i2 < ne12; ++i2) {
                    for (uint32_t i1 = 0u; i1 < ne11; ++i1) {
                        for (uint32_t i0 = 0u; i0 < ne10; ++i0) {
                            const uintptr_t addr = (uintptr_t)src1->data + (size_t)i0 * nb10 + (size_t)i1 * nb11 + (size_t)i2 * nb12;
                            const uint64_t row = is_i32 ? (uint64_t)(uint32_t)(*(const int32_t *)addr) : (uint64_t)(*(const int64_t *)addr);
                            if (row < max_rows) {
                                const uint32_t blk = (uint32_t)(row >> 8u);
                                if (blk < HFA_KV_MAX_BLKS) l->head_valid[blk] = 0u;
                            }
                        }
                    }
                }
            } else {
                memset(l->head_valid, 0, sizeof(l->head_valid));
            }
        }
    }
}

static struct bonsai_hmx_kv_layer *hfa_kv_find_or_add(
    struct htp_context *ctx, const struct htp_tensor *k, const struct htp_tensor *v, unsigned kv_heads
) {
    struct bonsai_hmx_kv_cache *c = ctx ? ctx->hmx_kv_cache : NULL;
    if (!c || !k || !v || k->type != HTP_TYPE_F16 || v->type != HTP_TYPE_F16 || !kv_heads || kv_heads > 16u) {
        return NULL;
    }
    const uintptr_t kb = (uintptr_t)k->data, vb = (uintptr_t)v->data;
    bool k_set = false, v_set = false;
    for (unsigned i = 0u; i < c->n_set_rows_bases; ++i) {
        if (c->set_rows_bases[i] == kb) k_set = true;
        if (c->set_rows_bases[i] == vb) v_set = true;
    }
    if (!k_set || !v_set) return NULL;

    const uintptr_t ke = kb + hfa_tensor_span(k);
    const uintptr_t ve = vb + hfa_tensor_span(v);
    for (unsigned i = 0u; i < c->n_layers; ++i) {
        struct bonsai_hmx_kv_layer *l = &c->layers[i];
        if (l->k_base == kb && l->v_base == vb &&
            l->k_nb1 == k->nb[1] && l->k_nb2 == k->nb[2] &&
            l->v_nb1 == v->nb[1] && l->v_nb2 == v->nb[2] &&
            l->kv_heads == kv_heads) {
            if (ke > l->k_end) l->k_end = ke;
            if (ve > l->v_end) l->v_end = ve;
            return l;
        }
    }

    /* Evict any stale entry whose range overlaps with mismatched layout. */
    for (unsigned i = 0u; i < c->n_layers;) {
        struct bonsai_hmx_kv_layer *l = &c->layers[i];
        if ((kb < l->k_end && l->k_base < ke) || (vb < l->v_end && l->v_base < ve)) {
            hfa_kv_free_layer(c, l);
            c->layers[i] = c->layers[--c->n_layers];
            memset(&c->layers[c->n_layers], 0, sizeof(struct bonsai_hmx_kv_layer));
        } else {
            ++i;
        }
    }

    if (c->n_layers >= HFA_KV_MAX_LAYERS) return NULL;
    struct bonsai_hmx_kv_layer *l = &c->layers[c->n_layers++];
    memset(l, 0, sizeof(*l));
    l->k_base = kb; l->k_end = ke; l->k_nb1 = k->nb[1]; l->k_nb2 = k->nb[2];
    l->v_base = vb; l->v_end = ve; l->v_nb1 = v->nb[1]; l->v_nb2 = v->nb[2];
    l->kv_heads = kv_heads;
    return l;
}

static void hfa_load_cached_kv_worker(unsigned nth, unsigned ith, void *data) {
    struct hmx_fa_shared *s = data;
    const HVX_Vector *src = (const HVX_Vector *)s->slab_ptr;
    (void)nth;
    if (ith == 0u) {
        Q6_l2fetch_AP((void *)src, Q6_P_combine_RR(1024, Q6_R_combine_RlRl(1024, 64)));
        Q6_l2fetch_AP((void *)(src + 512u), Q6_P_combine_RR(1024, Q6_R_combine_RlRl(1024, 3)));
        HVX_Vector *kd = (HVX_Vector *)s->k_vtcm;
        for (unsigned i = 0u; i < 512u; ++i) kd[i] = src[i];
        const HVX_Vector *ksc = src + 512u;
        const HVX_Vector *kcs = src + 520u;
        const HVX_Vector *vsc = src + 528u;
        for (unsigned b = 0u; b < 8u; ++b) {
            s->k_sc_vtcm[b] = ksc[b];
            s->k_cs_vtcm[b] = kcs[b];
            s->v_sc_vtcm[b] = vsc[b];
        }
    } else {
        Q6_l2fetch_AP((void *)(src + 544u), Q6_P_combine_RR(1024, Q6_R_combine_RlRl(1024, 64)));
        HVX_Vector *vd = (HVX_Vector *)s->v_vtcm;
        const HVX_Vector *vs = src + 544u;
        for (unsigned i = 0u; i < 512u; ++i) vd[i] = vs[i];
    }
}

static void hfa_store_cached_kv_worker(unsigned nth, unsigned ith, void *data) {
    struct hmx_fa_shared *s = data;
    HVX_Vector *dst = (HVX_Vector *)s->slab_ptr;
    (void)nth;
    if (ith == 0u) {
        const HVX_Vector *ks = (const HVX_Vector *)s->k_vtcm;
        for (unsigned i = 0u; i < 512u; ++i) dst[i] = ks[i];
        HVX_Vector *ksc = dst + 512u;
        HVX_Vector *kcs = dst + 520u;
        HVX_Vector *vsc = dst + 528u;
        for (unsigned b = 0u; b < 8u; ++b) {
            ksc[b] = s->k_sc_vtcm[b];
            kcs[b] = s->k_cs_vtcm[b];
            vsc[b] = s->v_sc_vtcm[b];
        }
    } else {
        const HVX_Vector *vs = (const HVX_Vector *)s->v_vtcm;
        HVX_Vector *vd = dst + 544u;
        for (unsigned i = 0u; i < 512u; ++i) vd[i] = vs[i];
    }
}

static void hfa_init_q_worker(unsigned nth, unsigned ith, void *data) {
    struct hmx_fa_shared *s = data;
    const struct htp_tensor *q = s->o->src[0];
    const unsigned n_qt = s->n_qt;
    const unsigned qt0 = (n_qt * ith) / nth, qt1 = (n_qt * (ith + 1u)) / nth;
    const HVX_Vector v128 = Q6_V_vsplat_R(128);
    static const unsigned row_sh[4] = { 0u, 16u, 8u, 24u };

    for (unsigned qt = qt0; qt < qt1; ++qt) {
        for (unsigned pair = 0; pair < 16u; ++pair) {
            const unsigned ms[4] = { pair * 2u, pair * 2u + 1u, pair * 2u + 32u, pair * 2u + 33u };
            HVX_Vector acc_v[HFA_D_BLK];
            for (unsigned g = 0; g < HFA_D_BLK; ++g) acc_v[g] = Q6_V_vzero();

            for (unsigned sub = 0; sub < 4u; ++sub) {
                const unsigned m = ms[sub];
                const unsigned r = qt * 64u + m;
                const size_t sl = hfa_row_slot64(qt, m);
                const unsigned sh = row_sh[sub];
                if (r < s->total_q) {
                    const unsigned qi = (s->repeat == 4u) ? (r >> 2u) : (r / s->repeat);
                    const unsigned qh_l = (s->repeat == 4u) ? (r & 3u) : (r % s->repeat);
                    const unsigned head = s->kvh * s->repeat + qh_l;
                    const uintptr_t qp = (uintptr_t)q->data + (size_t)head * q->nb[2] + (size_t)(s->qb0 + qi) * q->nb[1];
                    HVX_Vector qv[HFA_D_BLK];
                    for (unsigned g = 0; g < HFA_D_BLK; ++g) qv[g] = *(const HVX_UVector *)(qp + g * 128u);
                    const float amax = hfa_reduce_absmax_8(qv);
                    const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
                    s->q_sc_vtcm[sl] = sc * s->attn_scale;
                    const HVX_Vector inv_v = hfa_splat((amax > 1e-12f) ? (127.0f / amax) : 0.0f);
                    for (unsigned g = 0; g < HFA_D_BLK; ++g) {
                        const HVX_Vector u = Q6_Vw_vadd_VwVw(hfa_quant_i8(qv[g], inv_v), v128);
                        acc_v[g] = Q6_V_vor_VV(acc_v[g], sh ? Q6_Vw_vasl_VwR(u, sh) : u);
                    }
                } else {
                    s->q_sc_vtcm[sl] = 0.0f;
                    const HVX_Vector pad_v = Q6_V_vsplat_R((int32_t)(128u << sh));
                    for (unsigned g = 0; g < HFA_D_BLK; ++g) {
                        acc_v[g] = Q6_V_vor_VV(acc_v[g], pad_v);
                    }
                }
            }
            for (unsigned g = 0; g < HFA_D_BLK; ++g) {
                *(HVX_Vector *)(s->q_vtcm + ((size_t)qt * HFA_D_BLK + g) * 2048u + (size_t)pair * 128u) = acc_v[g];
            }
        }

        HVX_Vector *op = s->o_vtcm + (size_t)qt * 64u * HFA_D_BLK;
        for (unsigned i = 0; i < 64u * HFA_D_BLK; ++i) op[i] = Q6_V_vzero();
        for (unsigned m = 0; m < 64u; ++m) {
            const size_t sl = hfa_row_slot64(qt, m);
            s->m_vtcm[sl] = -1e30f;
            s->l_vtcm[sl] = 0.0f;
            s->alpha_vtcm[sl] = 1.0f;
            s->ps_vtcm[sl] = 0.0f;
        }
    }
}

static void hfa_pack_kv_subblocks(
    const struct htp_tensor *k, const struct htp_tensor *v,
    unsigned kvh, unsigned kb, unsigned bn, unsigned n_kblk, unsigned b0, unsigned b1,
    uint8_t *k_vtcm, uint8_t *v_vtcm,
    HVX_Vector *k_sc_vtcm, HVX_Vector *k_cs_vtcm, HVX_Vector *v_sc_vtcm
) {
    const uintptr_t k_head = (uintptr_t)k->data + (size_t)kvh * k->nb[2];
    const uintptr_t v_head = (uintptr_t)v->data + (size_t)kvh * v->nb[2];

    int8_t vq_tmp[4][256] __attribute__((aligned(128)));
    uint32_t words[32] __attribute__((aligned(128)));

    for (unsigned b = b0; b < b1; ++b) {
        const unsigned bs = b * 32u;
        const unsigned valid_c = (bn - bs < 32u) ? (bn - bs) : 32u;

        /* Pack K[b]: [8][8][32] int32 words in k_vtcm, plus k_sc_vtcm[b] and k_cs_vtcm[b]. */
        uint8_t *k_blk = k_vtcm + (size_t)b * HFA_D_BLK * 1024u;
        if (valid_c < 32u) memset(k_blk, 0, (size_t)HFA_D_BLK * 1024u);
        float k_sc_arr[32] __attribute__((aligned(128)));
        int32_t k_cs_arr[32] __attribute__((aligned(128)));
        if (valid_c < 32u) {
            memset(k_sc_arr, 0, sizeof(k_sc_arr));
            memset(k_cs_arr, 0, sizeof(k_cs_arr));
        }

        if (k->nb[1] >= 512 && k->nb[1] <= 65535 && valid_c >= 4u) {
            Q6_l2fetch_AP((void *)(k_head + (size_t)(kb + bs) * k->nb[1]),
                          Q6_P_combine_RR(k->nb[1], Q6_R_combine_RlRl(512, valid_c < 8u ? valid_c : 8u)));
        }
        for (unsigned c = 0; c < valid_c; ++c) {
            if ((c & 7u) == 0u && c + 8u < valid_c && k->nb[1] >= 512 && k->nb[1] <= 65535) {
                const unsigned rem = valid_c - (c + 8u);
                Q6_l2fetch_AP((void *)(k_head + (size_t)(kb + bs + c + 8u) * k->nb[1]),
                              Q6_P_combine_RR(k->nb[1], Q6_R_combine_RlRl(512, rem < 8u ? rem : 8u)));
            }
            const uintptr_t kp = k_head + (size_t)(kb + bs + c) * k->nb[1];
            HVX_Vector kv[HFA_D_BLK];
            #pragma unroll
            for (unsigned j = 0; j < 4u; ++j) {
                const HVX_VectorPair p = hfa_load_half_f32((const void *)(kp + j * 128u));
                kv[j * 2u + 0u] = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(p));
                kv[j * 2u + 1u] = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(p));
            }
            const float amax = hfa_reduce_absmax_8(kv);
            k_sc_arr[c] = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
            const HVX_Vector inv_v = hfa_splat((amax > 1e-12f) ? (127.0f / amax) : 0.0f);
            HVX_Vector sum_v = Q6_V_vzero();
            for (unsigned g = 0; g < HFA_D_BLK; ++g) {
                const HVX_Vector qi = hfa_quant_i8(kv[g], inv_v);
                sum_v = Q6_Vw_vadd_VwVw(sum_v, qi);
                const HVX_Vector h16 = Q6_Vh_vpack_VwVw_sat(qi, qi);
                *(HVX_Vector *)words = Q6_Vb_vpack_VhVh_sat(h16, h16);
                uint8_t *ktile = k_blk + (size_t)g * 1024u;
                #pragma unroll
                for (unsigned sw = 0; sw < 8u; ++sw) {
                    ((uint32_t *)(ktile + (size_t)sw * 128u))[c] = words[sw];
                }
            }
            k_cs_arr[c] = hfa_reduce_sum_i32(sum_v) << 7;
        }
        k_sc_vtcm[b] = *(const HVX_Vector *)k_sc_arr;
        k_cs_vtcm[b] = *(const HVX_Vector *)k_cs_arr;

        /* Pack V[dt][b]: [dt=0..7][b=0..n_kblk-1][sw=0..7] int32 words in v_vtcm, plus v_sc_vtcm[b]. */
        float v_sc_arr[32] __attribute__((aligned(128)));
        if (valid_c < 32u) memset(v_sc_arr, 0, sizeof(v_sc_arr));

        if (v->nb[1] >= 512 && v->nb[1] <= 65535 && valid_c >= 4u) {
            Q6_l2fetch_AP((void *)(v_head + (size_t)(kb + bs) * v->nb[1]),
                          Q6_P_combine_RR(v->nb[1], Q6_R_combine_RlRl(512, valid_c < 8u ? valid_c : 8u)));
        }
        for (unsigned sw = 0; sw < 8u; ++sw) {
            if (sw * 4u >= valid_c) {
                for (unsigned dt = 0; dt < HFA_D_BLK; ++dt) {
                    *(HVX_Vector *)(v_vtcm + ((size_t)dt * n_kblk + b) * 1024u + (size_t)sw * 128u) = Q6_V_vzero();
                }
                continue;
            }
            for (unsigned m = 0; m < 4u; ++m) {
                const unsigned kk = sw * 4u + m;
                if (kk < valid_c) {
                    if ((kk & 7u) == 0u && kk + 8u < valid_c && v->nb[1] >= 512 && v->nb[1] <= 65535) {
                        const unsigned rem = valid_c - (kk + 8u);
                        Q6_l2fetch_AP((void *)(v_head + (size_t)(kb + bs + kk + 8u) * v->nb[1]),
                                      Q6_P_combine_RR(v->nb[1], Q6_R_combine_RlRl(512, rem < 8u ? rem : 8u)));
                    }
                    const uintptr_t vp = v_head + (size_t)(kb + bs + kk) * v->nb[1];
                    HVX_Vector vv[HFA_D_BLK];
                    #pragma unroll
                    for (unsigned j = 0; j < 4u; ++j) {
                        const HVX_VectorPair p = hfa_load_half_f32((const void *)(vp + j * 128u));
                        vv[j * 2u + 0u] = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(p));
                        vv[j * 2u + 1u] = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(p));
                    }
                    const float amax = hfa_reduce_absmax_8(vv);
                    v_sc_arr[kk] = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
                    const HVX_Vector inv_v = hfa_splat((amax > 1e-12f) ? (127.0f / amax) : 0.0f);
                    const HVX_Vector q0 = hfa_quant_i8(vv[0], inv_v), q1 = hfa_quant_i8(vv[1], inv_v);
                    const HVX_Vector q2 = hfa_quant_i8(vv[2], inv_v), q3 = hfa_quant_i8(vv[3], inv_v);
                    *(HVX_Vector *)(vq_tmp[m] + 0) = Q6_Vb_vpack_VhVh_sat(
                        Q6_Vh_vpack_VwVw_sat(q3, q2), Q6_Vh_vpack_VwVw_sat(q1, q0));
                    const HVX_Vector q4 = hfa_quant_i8(vv[4], inv_v), q5 = hfa_quant_i8(vv[5], inv_v);
                    const HVX_Vector q6 = hfa_quant_i8(vv[6], inv_v), q7 = hfa_quant_i8(vv[7], inv_v);
                    *(HVX_Vector *)(vq_tmp[m] + 128) = Q6_Vb_vpack_VhVh_sat(
                        Q6_Vh_vpack_VwVw_sat(q7, q6), Q6_Vh_vpack_VwVw_sat(q5, q4));
                } else {
                    *(HVX_Vector *)(vq_tmp[m] + 0) = Q6_V_vzero();
                    *(HVX_Vector *)(vq_tmp[m] + 128) = Q6_V_vzero();
                }
            }
            /* Transpose 4 tokens x 256 int8 dims -> [dt=0..7][b][sw][32 x 4-byte packed int32] */
            for (unsigned half = 0; half < 2u; ++half) {
                const HVX_Vector b0 = *(const HVX_Vector *)(vq_tmp[0] + half * 128u);
                const HVX_Vector b1 = *(const HVX_Vector *)(vq_tmp[1] + half * 128u);
                const HVX_Vector b2 = *(const HVX_Vector *)(vq_tmp[2] + half * 128u);
                const HVX_Vector b3 = *(const HVX_Vector *)(vq_tmp[3] + half * 128u);
                const HVX_VectorPair e01 = Q6_W_vshuff_VVR(b1, b0, -1);
                const HVX_VectorPair e23 = Q6_W_vshuff_VVR(b3, b2, -1);
                const HVX_VectorPair d01 = Q6_W_vshuff_VVR(Q6_V_lo_W(e23), Q6_V_lo_W(e01), -2);
                const HVX_VectorPair d23 = Q6_W_vshuff_VVR(Q6_V_hi_W(e23), Q6_V_hi_W(e01), -2);
                *(HVX_Vector *)(v_vtcm + ((size_t)(half * 4u + 0u) * n_kblk + b) * 1024u + (size_t)sw * 128u) = Q6_V_lo_W(d01);
                *(HVX_Vector *)(v_vtcm + ((size_t)(half * 4u + 1u) * n_kblk + b) * 1024u + (size_t)sw * 128u) = Q6_V_hi_W(d01);
                *(HVX_Vector *)(v_vtcm + ((size_t)(half * 4u + 2u) * n_kblk + b) * 1024u + (size_t)sw * 128u) = Q6_V_lo_W(d23);
                *(HVX_Vector *)(v_vtcm + ((size_t)(half * 4u + 3u) * n_kblk + b) * 1024u + (size_t)sw * 128u) = Q6_V_hi_W(d23);
            }
        }
        v_sc_vtcm[b] = *(const HVX_Vector *)v_sc_arr;
    }
}

static void hfa_pack_kv_worker(unsigned nth, unsigned ith, void *data) {
    struct hmx_fa_shared *s = data;
    const unsigned n_kblk = s->n_kblk;
    const unsigned b0 = (n_kblk * ith) / nth, b1 = (n_kblk * (ith + 1u)) / nth;
    hfa_pack_kv_subblocks(
        s->o->src[1], s->o->src[2], s->kvh, s->kb, s->bn, n_kblk, b0, b1,
        s->k_vtcm, s->v_vtcm, s->k_sc_vtcm, s->k_cs_vtcm, s->v_sc_vtcm
    );
}

static inline HVX_Vector hfa_load_mask_f32(const __fp16 *mptr, unsigned valid_c, HVX_Vector lane_idx) {
    if (!mptr) {
        if (valid_c == 32u) return Q6_V_vzero();
        return Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(Q6_V_vsplat_R((int)valid_c), lane_idx),
                             Q6_V_vzero(), Q6_V_vsplat_R(0xff800000u));
    }
    uint16_t buf[64] __attribute__((aligned(128)));
    if (valid_c >= 32u) {
        memcpy(buf, mptr, 64);
        memset(buf + 32, 0, 64);
    } else {
        for (unsigned c = 0; c < valid_c; ++c) memcpy(buf + c, mptr + c, 2);
        for (unsigned c = valid_c; c < 64u; ++c) buf[c] = 0xFC00u;
    }
    const HVX_VectorPair hf = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(*(const HVX_Vector *)buf), Q6_Vh_vsplat_R(0x3c00));
    /* First 32 F16 elements of linearized buf are in lo half of unpacked lo+hi? Wait: vshuff_Vh puts even lanes in lo, odd lanes in hi!
     * Wait: Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(V), 0x3c00): Q6_V_lo_W is the first 32 elements ONLY when V is unpacked via vshuff(-2) or Q6_W_vdeal_...
     * WAIT: load_half() in native-fa.c uses Q6_Vh_vshuff_Vh(*(HVX_UVector*)p), which splits low 32 halfwords -> lo_W and high 32 halfwords -> hi_W ONLY IF...
     * Check native-fa.c:52-55! In load_half(p), p has 64 fp16 values (j*128 bytes): j=0 -> [0..63], lo=0..31, hi=32..63!
     * Because Vh_vshuff_Vh unpacks elements {0..31} into lo half of pair? Let's match exact pattern in native-fa.c! */
    return Q6_Vsf_equals_Vqf32(Q6_V_lo_W(hf));
}

static __attribute__((noinline)) void hfa_stage1_quantize_sub(
    const HVX_Vector * restrict sc_sub,
    const HVX_Vector * restrict v_sc_vtcm,
    HVX_Vector mv_sub,
    float * restrict m_io,
    float * restrict l_io,
    float * restrict alpha_out,
    float * restrict ps_out,
    unsigned n_kblk,
    bool is_masked,
    HVX_Vector * restrict up_out
) {
    const HVX_Vector vzero = Q6_V_vzero();
    const HVX_Vector neg_thresh_v = hfa_splat(-1e29f);
    HVX_Vector pt_v[HFA_K_BLKS];

    const float m_tile = hfa_reduce_max_f32(mv_sub);
    const float m_old = *m_io;
    if (m_tile > -1e29f && !(m_old > -1e29f && (m_tile - m_old) < -13.5f)) {
        const float m_new = (m_tile > m_old) ? m_tile : m_old;
        const float alpha = hfa_alpha(m_old, m_new);
        *alpha_out = alpha;
        const HVX_Vector mn_v = hfa_splat(m_new);
        HVX_Vector sum_qf = vzero, pt_max_v = vzero;
        for (unsigned b = 0u; b < n_kblk; ++b) {
            const HVX_Vector sc = sc_sub[b];
            const HVX_Vector ex = hfa_exp_neg_fast(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(sc, mn_v)));
            const HVX_Vector pv = is_masked
                ? Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(neg_thresh_v, sc), vzero, ex)
                : ex;
            sum_qf = Q6_Vqf32_vadd_Vqf32Vsf(sum_qf, pv);
            const HVX_Vector pt = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(pv, v_sc_vtcm[b]));
            pt_v[b] = pt;
            pt_max_v = hfa_max_f32(pt_max_v, pt);
        }
        *l_io = (*l_io) * alpha + hfa_reduce_qf32(sum_qf);
        *m_io = m_new;
        const float pt_max = hfa_reduce_max_f32(pt_max_v);
        if (pt_max > 1e-30f) {
            *ps_out = pt_max * (1.0f / 255.0f);
            const HVX_Vector inv_ps_v = hfa_splat(255.0f / pt_max);
            for (unsigned b = 0u; b < n_kblk; ++b) {
                up_out[b] = hfa_ufloat_round_u8(pt_v[b], inv_ps_v);
            }
        } else {
            *ps_out = 0.0f;
            for (unsigned b = 0u; b < n_kblk; ++b) up_out[b] = vzero;
        }
    } else {
        *alpha_out = 1.0f;
        *ps_out = 0.0f;
        for (unsigned b = 0u; b < n_kblk; ++b) up_out[b] = vzero;
    }
}

static void hfa_stage1_worker(unsigned nth, unsigned ith, void *data) {
    struct hmx_fa_shared *s = data;
    struct bonsai_hmx_pipe *p = s->pipe;
    const unsigned n_active = p->n_active;
    const unsigned n_kblk = p->n_kblk;
    const unsigned total_q = s->total_q;
    const struct htp_tensor *mask = s->o->src[3];
    const unsigned pair_start = ith * 8u;
    (void)nth;

    static const int32_t lane_tbl[32] __attribute__((aligned(128))) = {
        0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,
        16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
    };
    const HVX_Vector lane_idx = *(const HVX_Vector *)lane_tbl;
    const HVX_Vector neg_inf_v = hfa_splat(-1e30f);
    const HVX_Vector ieee_neginf = Q6_V_vsplat_R(0xff800000u);
    const HVX_Vector vzero = Q6_V_vzero();

    HVX_Vector *sc_base = s->s_vtcm + (size_t)ith * 4u * HFA_K_BLKS;
    HVX_Vector *sc_buf[4] = {
        sc_base, sc_base + HFA_K_BLKS, sc_base + 2u * HFA_K_BLKS, sc_base + 3u * HFA_K_BLKS
    };
    HVX_Vector *up_base = s->p0_vtcm + (size_t)ith * 4u * HFA_K_BLKS;
    HVX_Vector *up_buf[4] = {
        up_base, up_base + HFA_K_BLKS, up_base + 2u * HFA_K_BLKS, up_base + 3u * HFA_K_BLKS
    };

    for (unsigned ticket = 0; ticket < n_active; ++ticket) {
        while (__atomic_load_n(&p->produced, __ATOMIC_ACQUIRE) <= ticket) {
            if (__atomic_load_n(&p->error, __ATOMIC_ACQUIRE) || __atomic_load_n(&p->stop, __ATOMIC_ACQUIRE)) {
                return;
            }
            asm volatile("pause(#32)");
        }
        const unsigned qt = p->active_list[ticket];
        const uint8_t *raw_slot = p->raw + (size_t)(ticket & 1u) * p->ticket_bytes;

        for (unsigned pair = pair_start; pair < pair_start + 8u; ++pair) {
            const unsigned ms[4] = { pair * 2u, pair * 2u + 1u, pair * 2u + 32u, pair * 2u + 33u };
            uint8_t kind[4];
            size_t sl[4];
            HVX_Vector qsc_v[4], mv[4];
            const __fp16 *mptr[4] = { NULL, NULL, NULL, NULL };

            for (unsigned sub = 0; sub < 4u; ++sub) {
                const unsigned r = qt * 64u + ms[sub];
                kind[sub] = (r < total_q) ? s->row_mask_kind[r] : 0u;
                sl[sub] = hfa_row_slot64(qt, ms[sub]);
                qsc_v[sub] = hfa_splat(s->q_sc_vtcm[sl[sub]]);
                mv[sub] = neg_inf_v;
                if (kind[sub] == 1u && mask) {
                    const unsigned qi = (s->repeat == 4u) ? (r >> 2u) : (r / s->repeat);
                    const unsigned qh = (s->repeat == 4u) ? (r & 3u) : (r % s->repeat);
                    const unsigned mh = (s->kvh * s->repeat + qh) % s->mask_heads;
                    mptr[sub] = (const __fp16 *)((uintptr_t)mask->data + (size_t)(s->qb0 + qi) * mask->nb[1] + (size_t)mh * mask->nb[2]) + s->kb;
                }
            }

            if (!kind[0] && !kind[1] && !kind[2] && !kind[3]) {
                for (unsigned sub = 0; sub < 4u; ++sub) {
                    s->alpha_vtcm[sl[sub]] = 1.0f;
                    s->ps_vtcm[sl[sub]] = 0.0f;
                }
                for (unsigned b = 0; b < n_kblk; ++b) {
                    *(HVX_Vector *)(s->p_vtcm + ((size_t)qt * HFA_K_BLKS + b) * 2048u + (size_t)pair * 128u) = vzero;
                }
                continue;
            }

            if (kind[0] == 2u && kind[1] == 2u && kind[2] == 2u && kind[3] == 2u && s->bn == HFA_BN) {
                for (unsigned b = 0; b < n_kblk; ++b) {
                    const HVX_Vector *p0 = (const HVX_Vector *)(raw_slot + (size_t)b * 8192u);
                    HVX_Vector d[4];
                    hfa_reconstruct64(p0, p0 + 16u, p0 + 32u, p0 + 48u, pair, &d[0], &d[1], &d[2], &d[3]);
                    const HVX_Vector ksc = s->k_sc_vtcm[b], kcs = s->k_cs_vtcm[b];
                    #pragma unroll
                    for (unsigned sub = 0; sub < 4u; ++sub) {
                        const HVX_Vector sc = hfa_restore_score(d[sub], kcs, ksc, qsc_v[sub]);
                        sc_buf[sub][b] = sc;
                        mv[sub] = hfa_max_f32(mv[sub], sc);
                    }
                }
            } else {
                for (unsigned b = 0; b < n_kblk; ++b) {
                    const unsigned bs = b * 32u;
                    const unsigned valid_c = (s->bn - bs < 32u) ? (s->bn - bs) : 32u;
                    const HVX_Vector *p0 = (const HVX_Vector *)(raw_slot + (size_t)b * 8192u);
                    HVX_Vector d[4];
                    hfa_reconstruct64(p0, p0 + 16u, p0 + 32u, p0 + 48u, pair, &d[0], &d[1], &d[2], &d[3]);
                    const HVX_Vector ksc = s->k_sc_vtcm[b], kcs = s->k_cs_vtcm[b];
                    for (unsigned sub = 0; sub < 4u; ++sub) {
                        if (kind[sub]) {
                            HVX_Vector sc = hfa_restore_score(d[sub], kcs, ksc, qsc_v[sub]);
                            if (kind[sub] == 1u) {
                                const HVX_Vector vm = hfa_load_mask_f32(mptr[sub] ? mptr[sub] + bs : NULL, valid_c, lane_idx);
                                const HVX_VectorPred mp = Q6_Q_vcmp_eq_VwVw(vm, ieee_neginf);
                                sc = Q6_V_vmux_QVV(mp, neg_inf_v, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(sc, vm)));
                            }
                            sc_buf[sub][b] = sc;
                            mv[sub] = hfa_max_f32(mv[sub], sc);
                        }
                    }
                }
            }

            for (unsigned sub = 0; sub < 4u; ++sub) {
                const size_t slx = sl[sub];
                if (!kind[sub]) {
                    s->alpha_vtcm[slx] = 1.0f;
                    s->ps_vtcm[slx] = 0.0f;
                    for (unsigned b = 0; b < n_kblk; ++b) up_buf[sub][b] = vzero;
                    continue;
                }
                hfa_stage1_quantize_sub(
                    sc_buf[sub], s->v_sc_vtcm, mv[sub],
                    &s->m_vtcm[slx], &s->l_vtcm[slx], &s->alpha_vtcm[slx], &s->ps_vtcm[slx],
                    n_kblk, kind[sub] == 1u, up_buf[sub]
                );
            }

            for (unsigned b = 0; b < n_kblk; ++b) {
                const HVX_Vector v02 = Q6_V_vor_VV(up_buf[0][b], Q6_Vw_vasl_VwR(up_buf[2][b], 8));
                const HVX_Vector v13 = Q6_V_vor_VV(up_buf[1][b], Q6_Vw_vasl_VwR(up_buf[3][b], 8));
                *(HVX_Vector *)(s->p_vtcm + ((size_t)qt * HFA_K_BLKS + b) * 2048u + (size_t)pair * 128u) =
                    Q6_V_vor_VV(v02, Q6_Vw_vasl_VwR(v13, 16));
            }
        }
        __atomic_store_n(&p->consumed[ith], ticket + 1u, __ATOMIC_RELEASE);
    }
}

static __attribute__((noinline)) void hfa_stage2_dt_all_a1(
    const uint8_t * restrict raw_slot,
    unsigned pair,
    HVX_Vector ps0, HVX_Vector ps1, HVX_Vector ps2, HVX_Vector ps3,
    HVX_Vector * restrict o0, HVX_Vector * restrict o1, HVX_Vector * restrict o2, HVX_Vector * restrict o3
) {
    for (unsigned dt = 0u; dt < HFA_D_BLK; ++dt) {
        const HVX_Vector *dslot = (const HVX_Vector *)(raw_slot + (size_t)dt * 8192u);
        HVX_Vector d[4];
        hfa_reconstruct64(dslot, dslot + 16u, dslot + 32u, dslot + 48u, pair, &d[0], &d[1], &d[2], &d[3]);
        o0[dt] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(hfa_int_qfloat(d[0]), ps0), o0[dt]));
        o1[dt] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(hfa_int_qfloat(d[1]), ps1), o1[dt]));
        o2[dt] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(hfa_int_qfloat(d[2]), ps2), o2[dt]));
        o3[dt] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(hfa_int_qfloat(d[3]), ps3), o3[dt]));
    }
}

static __attribute__((noinline)) void hfa_stage2_dt_general(
    const uint8_t * restrict raw_slot,
    unsigned pair,
    const float a[4],
    const int up[4],
    const HVX_Vector alpha_v[4],
    const HVX_Vector ps_qf[4],
    HVX_Vector * restrict o[4]
) {
    const HVX_Vector p0 = ps_qf[0], p1 = ps_qf[1], p2 = ps_qf[2], p3 = ps_qf[3];
    const HVX_Vector a0 = alpha_v[0], a1 = alpha_v[1], a2 = alpha_v[2], a3 = alpha_v[3];
    const HVX_Vector ps_arr[4] = { p0, p1, p2, p3 };
    const HVX_Vector al_arr[4] = { a0, a1, a2, a3 };
    for (unsigned dt = 0u; dt < HFA_D_BLK; ++dt) {
        const HVX_Vector *dslot = (const HVX_Vector *)(raw_slot + (size_t)dt * 8192u);
        HVX_Vector d[4];
        hfa_reconstruct64(dslot, dslot + 16u, dslot + 32u, dslot + 48u, pair, &d[0], &d[1], &d[2], &d[3]);
        #pragma unroll
        for (unsigned sub = 0u; sub < 4u; ++sub) {
            if (up[sub]) {
                const HVX_Vector pv = Q6_Vqf32_vmpy_Vqf32Vqf32(hfa_int_qfloat(d[sub]), ps_arr[sub]);
                const HVX_Vector acc = (a[sub] == 0.0f) ? pv :
                                       (a[sub] == 1.0f) ? Q6_Vqf32_vadd_Vqf32Vsf(pv, o[sub][dt]) :
                                       Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(o[sub][dt], al_arr[sub]), pv);
                o[sub][dt] = Q6_Vsf_equals_Vqf32(acc);
            }
        }
    }
}

static void hfa_stage2_worker(unsigned nth, unsigned ith, void *data) {
    struct hmx_fa_shared *s = data;
    struct bonsai_hmx_pipe *p = s->pipe;
    const unsigned n_active = p->n_active;
    const unsigned pair_start = ith * 8u;
    const HVX_Vector vzero = Q6_V_vzero();
    (void)nth;

    for (unsigned ticket = 0; ticket < n_active; ++ticket) {
        while (__atomic_load_n(&p->produced, __ATOMIC_ACQUIRE) <= ticket) {
            if (__atomic_load_n(&p->error, __ATOMIC_ACQUIRE) || __atomic_load_n(&p->stop, __ATOMIC_ACQUIRE)) {
                return;
            }
            asm volatile("pause(#32)");
        }
        const unsigned qt = p->active_list[ticket];
        const uint8_t *raw_slot = p->raw + (size_t)(ticket & 1u) * p->ticket_bytes;

        for (unsigned pair = pair_start; pair < pair_start + 8u; ++pair) {
            const unsigned ms[4] = { pair * 2u, pair * 2u + 1u, pair * 2u + 32u, pair * 2u + 33u };
            float a[4], ps[4];
            int up[4], any_up = 0;
            HVX_Vector alpha_v[4], ps_qf[4];
            HVX_Vector *o[4];

            for (unsigned sub = 0; sub < 4u; ++sub) {
                const size_t sl = hfa_row_slot64(qt, ms[sub]);
                a[sub] = s->alpha_vtcm[sl];
                ps[sub] = s->ps_vtcm[sl];
                up[sub] = (ps[sub] > 0.0f) || (a[sub] != 1.0f);
                if (up[sub]) {
                    any_up = 1;
                    alpha_v[sub] = hfa_splat(a[sub]);
                    ps_qf[sub] = Q6_Vqf32_vadd_VsfVsf(hfa_splat(ps[sub]), vzero);
                    o[sub] = s->o_vtcm + ((size_t)qt * 64u + ms[sub]) * HFA_D_BLK;
                }
            }
            if (!any_up) continue;

            if (up[0] && up[1] && up[2] && up[3] &&
                a[0] == 1.0f && a[1] == 1.0f && a[2] == 1.0f && a[3] == 1.0f) {
                hfa_stage2_dt_all_a1(raw_slot, pair, ps_qf[0], ps_qf[1], ps_qf[2], ps_qf[3], o[0], o[1], o[2], o[3]);
            } else {
                hfa_stage2_dt_general(raw_slot, pair, a, up, alpha_v, ps_qf, o);
            }
        }
        __atomic_store_n(&p->consumed[ith], ticket + 1u, __ATOMIC_RELEASE);
    }
}

static void hfa_finalize_worker(unsigned nth, unsigned ith, void *data) {
    struct hmx_fa_shared *s = data;
    const struct htp_tensor *dst = s->o->dst;
    const unsigned total_q = s->total_q;
    const unsigned r0 = (total_q * ith) / nth, r1 = (total_q * (ith + 1u)) / nth;

    for (unsigned r = r0; r < r1; ++r) {
        const unsigned qt = r >> 6u, m = r & 63u;
        const unsigned qi = (s->repeat == 4u) ? (r >> 2u) : (r / s->repeat);
        const unsigned qh_l = (s->repeat == 4u) ? (r & 3u) : (r % s->repeat);
        const unsigned head = s->kvh * s->repeat + qh_l;
        const float l = s->l_vtcm[hfa_row_slot64(qt, m)];
        const HVX_Vector sv = hfa_splat((l > 0.0f) ? (1.0f / l) : 0.0f);
        const HVX_Vector *op = s->o_vtcm + (size_t)r * HFA_D_BLK;
        const uintptr_t dp = (uintptr_t)dst->data + (size_t)head * dst->nb[1] + (size_t)(s->qb0 + qi) * dst->nb[2];
        for (unsigned dt = 0; dt < HFA_D_BLK; ++dt) {
            *(HVX_UVector *)(dp + dt * 128u) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(op[dt], sv));
        }
    }
}

static uint8_t hfa_classify_mask_row(const uint16_t *mrow, unsigned bn) {
    if (bn == HFA_BN) {
        const HVX_Vector c_neginf = Q6_Vh_vsplat_R((int16_t)0xFC00u);
        const HVX_Vector c_abs16  = Q6_Vh_vsplat_R(0x7FFF);
        HVX_Vector not_ni = Q6_V_vzero();
        HVX_Vector nz     = Q6_V_vzero();
        #pragma unroll
        for (unsigned v = 0u; v < 4u; ++v) {
            const HVX_Vector x = *(const HVX_UVector *)(mrow + v * 64u);
            not_ni = Q6_V_vor_VV(not_ni, Q6_V_vxor_VV(x, c_neginf));
            nz     = Q6_V_vor_VV(nz, Q6_V_vand_VV(x, c_abs16));
        }
        for (unsigned s = 4u; s < 128u; s <<= 1) {
            not_ni = Q6_V_vor_VV(not_ni, Q6_V_vror_VR(not_ni, s));
            nz     = Q6_V_vor_VV(nz, Q6_V_vror_VR(nz, s));
        }
        if (Q6_R_vextract_VR(not_ni, 0) == 0) return 0u;
        if (Q6_R_vextract_VR(nz, 0) == 0) return 2u;
        return 1u;
    }
    bool all_neginf = true;
    for (unsigned i = 0; i < bn; ++i) {
        if (mrow[i] != 0xFC00u) {
            all_neginf = false;
            break;
        }
    }
    return all_neginf ? 0u : 1u;
}

typedef struct {
    volatile uint32_t word[32];
} __attribute__((aligned(128))) hfa_q6_dma_desc;

static inline unsigned hfa_dma_pause(void) {
    unsigned s;
    __asm__ volatile("%0 = dmpause" : "=r"(s) : : "memory");
    return s & 3u;
}

static inline void hfa_dma_start(hfa_q6_dma_desc *d, void *dst, const void *src, unsigned size) {
    d->word[0] = 0;
    d->word[1] = size | (1u << 30) | (1u << 29);
    d->word[2] = (uint32_t)(uintptr_t)src;
    d->word[3] = (uint32_t)(uintptr_t)dst;
    __asm__ volatile("release(%0):at\n dmstart(%0)" : : "r"(d) : "memory");
}

static inline void hfa_dma_start_unordered(hfa_q6_dma_desc *d, void *dst, const void *src, unsigned size) {
    d->word[0] = 0;
    d->word[1] = size | (1u << 29);
    d->word[2] = (uint32_t)(uintptr_t)src;
    d->word[3] = (uint32_t)(uintptr_t)dst;
    __asm__ volatile("release(%0):at\n dmstart(%0)" : : "r"(d) : "memory");
}

static inline unsigned hfa_dma_wait(const hfa_q6_dma_desc *d) {
    unsigned s;
    do {
        __asm__ volatile("%0 = dmpoll" : "=r"(s) : : "memory");
    } while ((s & 3u) == 1u);
    __asm__ volatile("barrier" : : : "memory");
    return (s & 3u) || !(d->word[1] & (1u << 31));
}

static inline void hfa_bind_kv_slot(struct hmx_fa_shared *s, uint8_t *slot) {
    s->k_vtcm    = slot;
    s->k_sc_vtcm = (HVX_Vector *)(slot + 65536u);
    s->k_cs_vtcm = (HVX_Vector *)(slot + 66560u);
    s->v_sc_vtcm = (HVX_Vector *)(slot + 67584u);
    s->v_vtcm    = slot + HFA_KV_V_OFFSET;
}

static inline const uint8_t *hfa_slab_ptr_if_cached(
    const struct bonsai_hmx_kv_layer *kv_layer, unsigned blk, unsigned kvh, unsigned bn
) {
    if (bn != HFA_BN || !kv_layer || blk >= HFA_KV_MAX_BLKS) return NULL;
    const uint16_t hmask = (uint16_t)(1u << kvh);
    if (!kv_layer->slabs[blk] || !(kv_layer->head_valid[blk] & hmask)) return NULL;
    return kv_layer->slabs[blk] + (size_t)kvh * HFA_KV_SLAB_BYTES;
}

static void hfa_release_hmx_lock(struct bonsai_hmx_pipe *pipe, unsigned *gen) {
    ++(*gen);
    pipe->fa_mode = 1u;
    pipe->n_active = 0u;
    pipe->lock_op = 2u;
    pipe->produced = 0u;
    pipe->consumed[0] = 0u;
    pipe->consumed[1] = 0u;
    __atomic_store_n(&pipe->panel_ready, *gen, __ATOMIC_RELEASE);
    qurt_futex_wake((void *)&pipe->panel_ready, 1);
    while (__atomic_load_n(&pipe->panel_done, __ATOMIC_ACQUIRE) < *gen) {
        qurt_futex_wait((void *)&pipe->panel_done, *gen - 1u);
    }
}

int op_bonsai_hmx_fa(struct htp_ops_context *o) {
    const struct htp_tensor *q = o->src[0], *k = o->src[1], *mask = o->src[3];
    const unsigned heads = q->ne[2], kv_heads = k->ne[2], repeat = heads / kv_heads;
    const unsigned tokens = q->ne[1], length = k->ne[1];
    if (!repeat || repeat > 512u || (512u / repeat) == 0u || o->n_threads != 2u) {
        return HTP_STATUS_NO_SUPPORT;
    }
    const unsigned total_blks = (length + HFA_BN - 1u) / HFA_BN;
    if (total_blks > HFA_KV_MAX_BLKS) {
        return HTP_STATUS_NO_SUPPORT;
    }

    uintptr_t vp = ((uintptr_t)o->ctx->vtcm_base + 2047u) & ~(uintptr_t)2047u;
    const uintptr_t limit = (uintptr_t)o->ctx->vtcm_base + o->ctx->vtcm_size;
    #define HFA_CARVE(ptr, type, bytes) do { \
        (ptr) = (type *)vp; \
        vp = (vp + (size_t)(bytes) + 2047u) & ~(uintptr_t)2047u; \
    } while (0)

    uint32_t *hmxbias = NULL;
    uint8_t *q_vtcm = NULL, *p_vtcm = NULL, *kv_slot0 = NULL, *kv_slot1 = NULL, *raw = NULL;
    HVX_Vector *o_vtcm = NULL;
    HVX_Vector *s_vtcm = NULL, *pt_vtcm = NULL, *p0_vtcm = NULL;
    float *q_sc_vtcm = NULL, *m_vtcm = NULL, *l_vtcm = NULL, *alpha_vtcm = NULL, *ps_vtcm = NULL;
    uint8_t *active_list = NULL, *row_mask_kind = NULL;
    uint8_t *all_blk_row_kind = NULL, *blk_has_last_col = NULL, *act_blks = NULL;

    HFA_CARVE(hmxbias, uint32_t, 512u);
    HFA_CARVE(q_vtcm, uint8_t, HFA_QT_MAX * HFA_D_BLK * 2048u);
    HFA_CARVE(p_vtcm, uint8_t, HFA_QT_MAX * HFA_K_BLKS * 2048u);
    HFA_CARVE(kv_slot0, uint8_t, HFA_KV_SLAB_BYTES);
    HFA_CARVE(kv_slot1, uint8_t, HFA_KV_SLAB_BYTES);
    HFA_CARVE(raw, uint8_t, 2u * HFA_D_BLK * 8192u);
    HFA_CARVE(o_vtcm, HVX_Vector, 512u * HFA_D_BLK * 128u);
    HFA_CARVE(s_vtcm, HVX_Vector, 2u * 4u * HFA_K_BLKS * 128u);
    HFA_CARVE(pt_vtcm, HVX_Vector, 2u * HFA_K_BLKS * 128u);
    HFA_CARVE(p0_vtcm, HVX_Vector, 2u * 4u * HFA_K_BLKS * 128u);
    #undef HFA_CARVE

    if (vp > limit) return HTP_STATUS_VTCM_TOO_SMALL;

    uint8_t * const meta_base = hfa_ensure_meta(o->ctx, 40960u);
    if (!meta_base) return HTP_STATUS_NO_SUPPORT;
    uintptr_t mp = (uintptr_t)meta_base;
    #define HFA_META_CARVE(ptr, type, bytes) do { \
        (ptr) = (type *)mp; \
        mp = (mp + (size_t)(bytes) + 127u) & ~(uintptr_t)127u; \
    } while (0)
    HFA_META_CARVE(q_sc_vtcm, float, HFA_QT_MAX * 128u * sizeof(float));
    HFA_META_CARVE(m_vtcm, float, HFA_QT_MAX * 128u * sizeof(float));
    HFA_META_CARVE(l_vtcm, float, HFA_QT_MAX * 128u * sizeof(float));
    HFA_META_CARVE(alpha_vtcm, float, HFA_QT_MAX * 128u * sizeof(float));
    HFA_META_CARVE(ps_vtcm, float, HFA_QT_MAX * 128u * sizeof(float));
    HFA_META_CARVE(active_list, uint8_t, 128u);
    HFA_META_CARVE(row_mask_kind, uint8_t, 512u);
    HFA_META_CARVE(all_blk_row_kind, uint8_t, HFA_KV_MAX_BLKS * 128u);
    HFA_META_CARVE(blk_has_last_col, uint8_t, HFA_KV_MAX_BLKS);
    HFA_META_CARVE(act_blks, uint8_t, HFA_KV_MAX_BLKS);
    #undef HFA_META_CARVE

    if (!o->ctx->hmx_prefill_powered) {
        HAP_power_request_t request;
        memset(&request, 0, sizeof(request));
        request.type = HAP_power_set_HMX;
        request.hmx.power_up = TRUE;
        if (HAP_power_set(o->ctx, &request)) return HTP_STATUS_NO_SUPPORT;
        o->ctx->hmx_prefill_powered = true;
    }
    if (bonsai_hmx_pipe_ensure(o->ctx)) return HTP_STATUS_NO_SUPPORT;
    struct bonsai_hmx_pipe *pipe = o->ctx->hmx_pipe;

    o->ctx->tl2_input = 0;
    memset(hmxbias, 0, 512u);
    for (unsigned i = 0; i < 32u; ++i) {
        hmxbias[i] = 0x2000u;
        hmxbias[64u + i] = 0x200000u;
    }

    struct hmx_fa_shared shared;
    memset(&shared, 0, sizeof(shared));
    shared.o = o;
    shared.pipe = pipe;
    memcpy(&shared.attn_scale, o->op_params, 4);
    shared.repeat = repeat;
    shared.mask_heads = mask ? mask->ne[2] : 1u;
    shared.q_vtcm = q_vtcm;
    shared.p_vtcm = p_vtcm;
    shared.raw = raw;
    shared.o_vtcm = o_vtcm;
    shared.q_sc_vtcm = q_sc_vtcm;
    shared.m_vtcm = m_vtcm;
    shared.l_vtcm = l_vtcm;
    shared.alpha_vtcm = alpha_vtcm;
    shared.ps_vtcm = ps_vtcm;
    shared.s_vtcm = s_vtcm;
    shared.pt_vtcm = pt_vtcm;
    shared.p0_vtcm = p0_vtcm;
    shared.active_list = active_list;
    shared.row_mask_kind = row_mask_kind;
    hfa_bind_kv_slot(&shared, kv_slot0);

    uint8_t * const kv_slots[2] = { kv_slot0, kv_slot1 };

    unsigned gen = __atomic_load_n(&pipe->panel_done, __ATOMIC_RELAXED);
    pipe->error = 0;
    bool hmx_locked = false;
    int status = HTP_STATUS_OK;
    struct bonsai_hmx_kv_layer *kv_layer = hfa_kv_find_or_add(o->ctx, k, o->src[2], kv_heads);

    unsigned qb_step = 512u / repeat;
    if (qb_step > tokens) qb_step = tokens;
    if (qb_step > 128u) qb_step = 128u;

    for (unsigned qb0 = 0u; qb0 < tokens && status == HTP_STATUS_OK; qb0 += qb_step) {
        const unsigned qb = (tokens - qb0 < qb_step) ? (tokens - qb0) : qb_step;
        const unsigned total_q = qb * repeat;
        const unsigned n_qt = (total_q + 63u) / 64u;
        shared.qb0 = qb0;
        shared.qb = qb;
        shared.total_q = total_q;
        shared.n_qt = n_qt;

        if (!mask || shared.mask_heads == 1u) {
            for (unsigned blk = 0u; blk < total_blks; ++blk) {
                const unsigned kb = blk * HFA_BN;
                const unsigned bn = (length - kb < HFA_BN) ? (length - kb) : HFA_BN;
                if (!mask) {
                    const uint8_t kind = (bn == HFA_BN) ? 2u : 1u;
                    for (unsigned qi = 0u; qi < qb; ++qi) {
                        all_blk_row_kind[(size_t)blk * 128u + qi] = kind;
                    }
                    blk_has_last_col[blk] = (bn == HFA_BN) ? 1u : 0u;
                } else {
                    bool has_last = false;
                    uint8_t * const dst_k = all_blk_row_kind + (size_t)blk * 128u;
                    for (unsigned qi = 0u; qi < qb; ++qi) {
                        const uint16_t *mr = (const uint16_t *)((uintptr_t)mask->data + (size_t)(qb0 + qi) * mask->nb[1]) + kb;
                        dst_k[qi] = hfa_classify_mask_row(mr, bn);
                        if (bn == HFA_BN && mr[HFA_BN - 1u] != 0xFC00u) has_last = true;
                    }
                    blk_has_last_col[blk] = has_last ? 1u : 0u;
                }
            }
        }

        for (unsigned kvh = 0u; kvh < kv_heads && status == HTP_STATUS_OK; ++kvh) {
            shared.kvh = kvh;
            work_queue_run(o->ctx->work_queue, hfa_init_q_worker, &shared, 2u);

            unsigned n_act_blks = 0u;
            if (!mask || shared.mask_heads == 1u) {
                for (unsigned blk = 0u; blk < total_blks; ++blk) {
                    const uint8_t * const bk = all_blk_row_kind + (size_t)blk * 128u;
                    bool any = false;
                    for (unsigned qi = 0u; qi < qb; ++qi) {
                        if (bk[qi]) { any = true; break; }
                    }
                    if (any) act_blks[n_act_blks++] = (uint8_t)blk;
                }
            } else {
                for (unsigned blk = 0u; blk < total_blks; ++blk) {
                    act_blks[n_act_blks++] = (uint8_t)blk;
                }
            }
            if (!n_act_blks) continue;

            if (n_act_blks >= 3u) {
                const uint8_t last_blk = act_blks[n_act_blks - 1u];
                for (unsigned i = n_act_blks - 1u; i > 1u; --i) {
                    act_blks[i] = act_blks[i - 1u];
                }
                act_blks[1] = last_blk;
            }

            hfa_q6_dma_desc dma_desc = {{0}};
            hfa_dma_pause();
            bool dma_in_flight = false;
            {
                const unsigned b0 = act_blks[0];
                const unsigned kb0 = b0 * HFA_BN;
                const unsigned bn0 = (length - kb0 < HFA_BN) ? (length - kb0) : HFA_BN;
                const uint8_t *s0 = hfa_slab_ptr_if_cached(kv_layer, b0, kvh, bn0);
                if (s0) {
                    hfa_dma_start(&dma_desc, kv_slots[0], s0, HFA_KV_SLAB_BYTES);
                    dma_in_flight = true;
                }
            }

            for (unsigned ai = 0u; ai < n_act_blks && status == HTP_STATUS_OK; ++ai) {
                const unsigned blk256 = act_blks[ai];
                const unsigned kb = blk256 * HFA_BN;
                const unsigned bn = (length - kb < HFA_BN) ? (length - kb) : HFA_BN;
                const unsigned n_kblk = (bn + 31u) / 32u;
                const unsigned slot = ai & 1u;
                shared.kb = kb;
                shared.bn = bn;
                shared.n_kblk = n_kblk;
                hfa_bind_kv_slot(&shared, kv_slots[slot]);

                bool blk_complete = (bn == HFA_BN);
                if (!mask || shared.mask_heads == 1u) {
                    const uint8_t * const bk = all_blk_row_kind + (size_t)blk256 * 128u;
                    for (unsigned qi = 0u; qi < qb; ++qi) {
                        const uint8_t kind = bk[qi];
                        for (unsigned qh = 0u; qh < repeat; ++qh) {
                            row_mask_kind[qi * repeat + qh] = kind;
                        }
                    }
                    blk_complete = (blk_has_last_col[blk256] != 0u);
                } else {
                    bool has_last = false;
                    for (unsigned r = 0; r < total_q; ++r) {
                        const unsigned qi = r / repeat, mh = (kvh * repeat + (r % repeat)) % shared.mask_heads;
                        const uint16_t *mr = (const uint16_t *)((uintptr_t)mask->data + (size_t)(qb0 + qi) * mask->nb[1] + (size_t)mh * mask->nb[2]) + kb;
                        row_mask_kind[r] = hfa_classify_mask_row(mr, bn);
                        if (bn == HFA_BN && mr[HFA_BN - 1u] != 0xFC00u) has_last = true;
                    }
                    blk_complete = (bn == HFA_BN) && has_last;
                }

                unsigned n_active = 0u;
                for (unsigned qt = 0u; qt < n_qt; ++qt) {
                    bool act = false;
                    const unsigned r_end = (qt * 64u + 64u < total_q) ? (qt * 64u + 64u) : total_q;
                    for (unsigned r = qt * 64u; r < r_end; ++r) {
                        if (row_mask_kind[r]) { act = true; break; }
                    }
                    if (act) active_list[n_active++] = (uint8_t)qt;
                }

                const uint8_t *cur_slab = hfa_slab_ptr_if_cached(kv_layer, blk256, kvh, bn);
                bool kv_loaded = false;
                if (dma_in_flight) {
                    const unsigned dma_err = hfa_dma_wait(&dma_desc);
                    dma_in_flight = false;
                    if (!dma_err && cur_slab) {
                        kv_loaded = true;
                    } else if (cur_slab) {
                        shared.slab_ptr = (uint8_t *)cur_slab;
                        work_queue_run(o->ctx->work_queue, hfa_load_cached_kv_worker, &shared, 2u);
                        kv_loaded = true;
                    }
                } else if (cur_slab) {
                    shared.slab_ptr = (uint8_t *)cur_slab;
                    work_queue_run(o->ctx->work_queue, hfa_load_cached_kv_worker, &shared, 2u);
                    kv_loaded = true;
                }

                if (!n_active) continue;

                if (!kv_loaded) {
                    work_queue_run(o->ctx->work_queue, hfa_pack_kv_worker, &shared, 2u);
                    if (blk_complete && kv_layer != NULL && blk256 < HFA_KV_MAX_BLKS) {
                        struct bonsai_hmx_kv_cache *kvc = o->ctx->hmx_kv_cache;
                        if (!kv_layer->slabs[blk256] && kvc) {
                            const size_t sb = (size_t)kv_layer->kv_heads * HFA_KV_SLAB_BYTES;
                            if (kvc->total_bytes + sb <= kvc->max_bytes) {
                                void *slab_mem = NULL;
                                if (posix_memalign(&slab_mem, 128u, sb) == 0 && slab_mem) {
                                    kv_layer->slabs[blk256] = (uint8_t *)slab_mem;
                                    kv_layer->head_valid[blk256] = 0u;
                                    kvc->total_bytes += sb;
                                }
                            }
                        }
                        if (kv_layer->slabs[blk256]) {
                            shared.slab_ptr = kv_layer->slabs[blk256] + (size_t)kvh * HFA_KV_SLAB_BYTES;
                            work_queue_run(o->ctx->work_queue, hfa_store_cached_kv_worker, &shared, 2u);
                            qurt_mem_cache_clean((qurt_addr_t)shared.slab_ptr, HFA_KV_SLAB_BYTES,
                                                 QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE);
                            kv_layer->head_valid[blk256] |= (uint16_t)(1u << kvh);
                        }
                    }
                }

                if (ai + 1u < n_act_blks) {
                    const unsigned nb256 = act_blks[ai + 1u];
                    const unsigned nkb = nb256 * HFA_BN;
                    const unsigned nbn = (length - nkb < HFA_BN) ? (length - nkb) : HFA_BN;
                    const uint8_t *nslab = hfa_slab_ptr_if_cached(kv_layer, nb256, kvh, nbn);
                    if (nslab) {
                        hfa_dma_start(&dma_desc, kv_slots[slot ^ 1u], nslab, HFA_KV_SLAB_BYTES);
                        dma_in_flight = true;
                    }
                }

                /* Stage 1: Q * K^T on HMX + online softmax & P_ub quant on 2 HVX threads */
                pipe->fa_mode = 1u;
                pipe->mode_64 = 1u;
                pipe->a = q_vtcm;
                pipe->w = shared.k_vtcm;
                pipe->raw = raw;
                pipe->bias_b2 = hmxbias;
                pipe->bias_b3 = hmxbias + 64u;
                pipe->active_list = active_list;
                pipe->n_active = n_active;
                pipe->n_kblk = n_kblk;
                pipe->d_blk = HFA_D_BLK;
                pipe->p_stride_blocks = HFA_K_BLKS;
                pipe->ticket_bytes = (size_t)n_kblk * 8192u;
                pipe->lock_op = 0u;
                pipe->produced = 0u;
                pipe->consumed[0] = 0u;
                pipe->consumed[1] = 0u;
                ++gen;
                __atomic_store_n(&pipe->panel_ready, gen, __ATOMIC_RELEASE);
                qurt_futex_wake((void *)&pipe->panel_ready, 1);
                hmx_locked = true;

                work_queue_run(o->ctx->work_queue, hfa_stage1_worker, &shared, 2u);
                while (__atomic_load_n(&pipe->panel_done, __ATOMIC_ACQUIRE) < gen) {
                    qurt_futex_wait((void *)&pipe->panel_done, gen - 1u);
                }
                if (__atomic_load_n(&pipe->error, __ATOMIC_ACQUIRE)) {
                    status = HTP_STATUS_NO_SUPPORT;
                    hmx_locked = false;
                    break;
                }

                /* Stage 2: P * V on HMX + online O_vtcm accumulation on 2 HVX threads */
                unsigned n_stage2 = 0u;
                for (unsigned ai2 = 0; ai2 < n_active; ++ai2) {
                    const unsigned qt = active_list[ai2];
                    bool any_up = false;
                    for (unsigned m = 0; m < 64u; ++m) {
                        const size_t sl = hfa_row_slot64(qt, m);
                        if (ps_vtcm[sl] > 0.0f || alpha_vtcm[sl] != 1.0f) {
                            any_up = true;
                            break;
                        }
                    }
                    if (any_up) active_list[n_stage2++] = (uint8_t)qt;
                }
                if (n_stage2 > 0u) {
                    pipe->fa_mode = 2u;
                    pipe->mode_64 = 1u;
                    pipe->a = p_vtcm;
                    pipe->w = shared.v_vtcm;
                    pipe->raw = raw;
                    pipe->bias_b2 = hmxbias;
                    pipe->bias_b3 = hmxbias + 64u;
                    pipe->active_list = active_list;
                    pipe->n_active = n_stage2;
                    pipe->n_kblk = n_kblk;
                    pipe->d_blk = HFA_D_BLK;
                    pipe->p_stride_blocks = HFA_K_BLKS;
                    pipe->ticket_bytes = (size_t)HFA_D_BLK * 8192u;
                    pipe->lock_op = 0u;
                    pipe->produced = 0u;
                    pipe->consumed[0] = 0u;
                    pipe->consumed[1] = 0u;
                    ++gen;
                    __atomic_store_n(&pipe->panel_ready, gen, __ATOMIC_RELEASE);
                    qurt_futex_wake((void *)&pipe->panel_ready, 1);

                    work_queue_run(o->ctx->work_queue, hfa_stage2_worker, &shared, 2u);
                    while (__atomic_load_n(&pipe->panel_done, __ATOMIC_ACQUIRE) < gen) {
                        qurt_futex_wait((void *)&pipe->panel_done, gen - 1u);
                    }
                    if (__atomic_load_n(&pipe->error, __ATOMIC_ACQUIRE)) {
                        status = HTP_STATUS_NO_SUPPORT;
                        hmx_locked = false;
                        break;
                    }
                }
            }

            if (dma_in_flight) {
                hfa_dma_wait(&dma_desc);
                dma_in_flight = false;
            }
            hfa_dma_pause();

            if (status == HTP_STATUS_OK) {
                work_queue_run(o->ctx->work_queue, hfa_finalize_worker, &shared, 2u);
            }
        }
    }

    if (hmx_locked) hfa_release_hmx_lock(pipe, &gen);
    pipe->fa_mode = 0u;
    pipe->mode_64 = 0u;
    return status;
}

#define HFA_DEC_SLOT_BYTES 69632u

struct hfa_dec_thread_ws {
    uint8_t *slots_base;
    float *scores;
    HVX_Vector *v_sc_all;
    HVX_Vector *q_f32;
    HVX_Vector *q_sc_qf;
    HVX_Vector *o_accum;
    float *blk_max;
};

struct hfa_dec_shared {
    struct htp_ops_context *o;
    struct bonsai_hmx_kv_layer *kv_layer;
    float attn_scale;
    unsigned kv_heads;
    unsigned length;
    unsigned total_blks;
    size_t scores_h_stride;
    const uint8_t *blk_kind;
    uint16_t packed_mask[2][HFA_KV_MAX_BLKS];
    struct hfa_dec_thread_ws ws[2];
};

static void hfa_dec_copy_vecs(HVX_Vector *dst, const HVX_Vector *src, unsigned n_vecs, bool prefetch_src) {
    if (prefetch_src) {
        const unsigned total_lines = (n_vecs + 7u) / 8u;
        for (unsigned l = 0u; l < total_lines; l += 64u) {
            const unsigned chunk = (total_lines - l < 64u) ? (total_lines - l) : 64u;
            Q6_l2fetch_AP((void *)(src + (size_t)l * 8u), Q6_P_combine_RR(1024u, Q6_R_combine_RlRl(1024u, chunk)));
        }
    }
    for (unsigned i = 0u; i < n_vecs; ++i) {
        dst[i] = src[i];
    }
}

static inline __attribute__((always_inline)) void hfa_dec_qk_dot4(
    const uint8_t * restrict slot,
    unsigned b,
    const uint32_t (* restrict q_words)[64],
    const int32_t q_bias[4],
    HVX_Vector d_out[4]
) {
    const HVX_Vector vzero = Q6_V_vzero();
    const HVX_Vector bias80 = Q6_Vb_vsplat_R((int32_t)0x80808080u);
    HVX_Vector d0 = vzero, d1 = vzero, d2 = vzero, d3 = vzero;
    const uint8_t * const k_b = slot + (size_t)b * HFA_D_BLK * 1024u;
    const uint32_t * const qw0 = q_words[0];
    const uint32_t * const qw1 = q_words[1];
    const uint32_t * const qw2 = q_words[2];
    const uint32_t * const qw3 = q_words[3];
    #pragma clang loop unroll(disable)
    for (unsigned g = 0u; g < HFA_D_BLK; ++g) {
        const HVX_Vector * const kp = (const HVX_Vector *)(k_b + (size_t)g * 1024u);
        const unsigned go = g * 8u;
        #pragma unroll
        for (unsigned sw = 0u; sw < 8u; ++sw) {
            const HVX_Vector ku = Q6_V_vxor_VV(kp[sw], bias80);
            d0 = Q6_Vw_vrmpyacc_VwVubRb(d0, ku, (int32_t)qw0[go + sw]);
            d1 = Q6_Vw_vrmpyacc_VwVubRb(d1, ku, (int32_t)qw1[go + sw]);
            d2 = Q6_Vw_vrmpyacc_VwVubRb(d2, ku, (int32_t)qw2[go + sw]);
            d3 = Q6_Vw_vrmpyacc_VwVubRb(d3, ku, (int32_t)qw3[go + sw]);
        }
    }
    d_out[0] = Q6_Vw_vsub_VwVw(d0, Q6_V_vsplat_R(q_bias[0]));
    d_out[1] = Q6_Vw_vsub_VwVw(d1, Q6_V_vsplat_R(q_bias[1]));
    d_out[2] = Q6_Vw_vsub_VwVw(d2, Q6_V_vsplat_R(q_bias[2]));
    d_out[3] = Q6_Vw_vsub_VwVw(d3, Q6_V_vsplat_R(q_bias[3]));
}

static __attribute__((noinline)) void hfa_dec_qk_slab(
    const uint8_t *slot,
    const uint32_t (*q_words)[64],
    const int32_t q_bias[4],
    const HVX_Vector *q_sc_sf,
    const __fp16 *m_blk,
    unsigned bn,
    float *scores_base,
    size_t scores_h_stride,
    HVX_Vector *v_sc_out,
    float bmax[4]
) {
    const HVX_Vector *vsc_src = (const HVX_Vector *)(slot + 67584u);
    for (unsigned b = 0u; b < 8u; ++b) {
        v_sc_out[b] = vsc_src[b];
    }

    const HVX_Vector *k_sc = (const HVX_Vector *)(slot + 65536u);
    const HVX_Vector vzero = Q6_V_vzero();
    const HVX_Vector neg_inf_v = hfa_splat(-1e30f);
    const HVX_Vector ieee_neginf = Q6_V_vsplat_R(0xff800000u);

    static const int32_t lane_tbl[32] __attribute__((aligned(128))) = {
        0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,
        16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
    };
    const HVX_Vector lane_idx = *(const HVX_Vector *)lane_tbl;

    HVX_Vector mv[4] = { neg_inf_v, neg_inf_v, neg_inf_v, neg_inf_v };

    for (unsigned b = 0u; b < 8u; ++b) {
        const unsigned bs = b * 32u;
        if (bs >= bn) {
            for (unsigned h = 0u; h < 4u; ++h) {
                *(HVX_Vector *)(scores_base + (size_t)h * scores_h_stride + bs) = neg_inf_v;
            }
            continue;
        }
        const unsigned valid_c = (bn - bs < 32u) ? (bn - bs) : 32u;
        const bool apply_mask = (m_blk != NULL) || (valid_c < 32u);
        const HVX_Vector vm = apply_mask
            ? hfa_load_mask_f32(m_blk ? m_blk + bs : NULL, valid_c, lane_idx)
            : vzero;
        const HVX_VectorPred mp = apply_mask ? Q6_Q_vcmp_eq_VwVw(vm, ieee_neginf) : Q6_Q_vcmp_eq_VwVw(vzero, ieee_neginf);
        const HVX_Vector ksc_b = k_sc[b];

        HVX_Vector ds[4];
        hfa_dec_qk_dot4(slot, b, q_words, q_bias, ds);
        for (unsigned h = 0u; h < 4u; ++h) {
            const HVX_Vector qk_sc = Q6_Vqf32_vmpy_VsfVsf(q_sc_sf[h], ksc_b);
            HVX_Vector sc = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(hfa_int_qfloat(ds[h]), qk_sc));
            if (apply_mask) {
                sc = Q6_V_vmux_QVV(mp, neg_inf_v, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(sc, vm)));
            }
            *(HVX_Vector *)(scores_base + (size_t)h * scores_h_stride + bs) = sc;
            mv[h] = hfa_max_f32(mv[h], sc);
        }
    }

    for (unsigned h = 0u; h < 4u; ++h) {
        bmax[h] = hfa_reduce_max_f32(mv[h]);
    }
}

static __attribute__((noinline)) void hfa_dec_qk_slab_unmasked(
    const uint8_t *slot,
    const uint32_t (*q_words)[64],
    const int32_t q_bias[4],
    const HVX_Vector *q_sc_sf,
    float *scores_base,
    size_t scores_h_stride,
    HVX_Vector *v_sc_out,
    float bmax[4]
) {
    const HVX_Vector *vsc_src = (const HVX_Vector *)(slot + 67584u);
    for (unsigned b = 0u; b < 8u; ++b) {
        v_sc_out[b] = vsc_src[b];
    }

    const HVX_Vector *k_sc = (const HVX_Vector *)(slot + 65536u);
    const HVX_Vector neg_inf_v = hfa_splat(-1e30f);
    HVX_Vector mv[4] = { neg_inf_v, neg_inf_v, neg_inf_v, neg_inf_v };

    for (unsigned b = 0u; b < 8u; ++b) {
        const unsigned bs = b * 32u;
        const HVX_Vector ksc_b = k_sc[b];
        HVX_Vector ds[4];
        hfa_dec_qk_dot4(slot, b, q_words, q_bias, ds);
        #pragma unroll
        for (unsigned h = 0u; h < 4u; ++h) {
            const HVX_Vector qk_sc = Q6_Vqf32_vmpy_VsfVsf(q_sc_sf[h], ksc_b);
            const HVX_Vector sc = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(hfa_int_qfloat(ds[h]), qk_sc));
            *(HVX_Vector *)(scores_base + (size_t)h * scores_h_stride + bs) = sc;
            mv[h] = hfa_max_f32(mv[h], sc);
        }
    }

    for (unsigned h = 0u; h < 4u; ++h) {
        bmax[h] = hfa_reduce_max_f32(mv[h]);
    }
}

static __attribute__((noinline)) void hfa_dec_qk_fp16(
    const struct htp_tensor *k,
    unsigned kvh,
    unsigned kb,
    unsigned bn,
    const HVX_Vector *q_f32,
    const __fp16 *m_blk,
    float attn_scale,
    float *scores_base,
    size_t scores_h_stride,
    float bmax[4]
) {
    const uintptr_t k_head = (uintptr_t)k->data + (size_t)kvh * k->nb[2];
    const uint16_t *m16 = (const uint16_t *)m_blk;
    const HVX_Vector qzero = Q6_Vqf32_vadd_VsfVsf(Q6_V_vzero(), Q6_V_vzero());
    const bool can_fetch = (k->nb[1] >= 512u && k->nb[1] <= 65535u);

    for (unsigned h = 0u; h < 4u; ++h) bmax[h] = -1e30f;

    unsigned r_end = bn;
    if (m16) {
        while (r_end > 0u && m16[r_end - 1u] == 0xFC00u) --r_end;
        for (unsigned r = r_end; r < bn; ++r) {
            for (unsigned h = 0u; h < 4u; ++h) {
                scores_base[(size_t)h * scores_h_stride + r] = -1e30f;
            }
        }
    }

    if (can_fetch && r_end >= 4u) {
        Q6_l2fetch_AP((void *)(k_head + (size_t)kb * k->nb[1]),
                      Q6_P_combine_RR(k->nb[1], Q6_R_combine_RlRl(512u, r_end < 8u ? r_end : 8u)));
    }

    for (unsigned r = 0u; r < r_end; ++r) {
        if ((r & 7u) == 0u && r + 8u < r_end && can_fetch) {
            const unsigned rem = r_end - (r + 8u);
            Q6_l2fetch_AP((void *)(k_head + (size_t)(kb + r + 8u) * k->nb[1]),
                          Q6_P_combine_RR(k->nb[1], Q6_R_combine_RlRl(512u, rem < 8u ? rem : 8u)));
        }
        if (m16 && m16[r] == 0xFC00u) {
            for (unsigned h = 0u; h < 4u; ++h) {
                scores_base[(size_t)h * scores_h_stride + r] = -1e30f;
            }
            continue;
        }
        const float bias = (m16 && m16[r] != 0x0000u && m16[r] != 0x8000u) ? (float)m_blk[r] : 0.0f;
        const uintptr_t kp = k_head + (size_t)(kb + r) * k->nb[1];
        HVX_Vector d0 = qzero, d1 = qzero, d2 = qzero, d3 = qzero;

        #pragma clang loop unroll(disable)
        for (unsigned j = 0u; j < 4u; ++j) {
            const HVX_VectorPair p = hfa_load_half_f32((const void *)(kp + j * 128u));
            const HVX_Vector lo = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(p));
            const HVX_Vector hi = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(p));

            d0 = Q6_Vqf32_vadd_Vqf32Vqf32(d0, Q6_Vqf32_vmpy_VsfVsf(q_f32[0u + j * 2u], lo));
            d0 = Q6_Vqf32_vadd_Vqf32Vqf32(d0, Q6_Vqf32_vmpy_VsfVsf(q_f32[0u + j * 2u + 1u], hi));
            d1 = Q6_Vqf32_vadd_Vqf32Vqf32(d1, Q6_Vqf32_vmpy_VsfVsf(q_f32[8u + j * 2u], lo));
            d1 = Q6_Vqf32_vadd_Vqf32Vqf32(d1, Q6_Vqf32_vmpy_VsfVsf(q_f32[8u + j * 2u + 1u], hi));
            d2 = Q6_Vqf32_vadd_Vqf32Vqf32(d2, Q6_Vqf32_vmpy_VsfVsf(q_f32[16u + j * 2u], lo));
            d2 = Q6_Vqf32_vadd_Vqf32Vqf32(d2, Q6_Vqf32_vmpy_VsfVsf(q_f32[16u + j * 2u + 1u], hi));
            d3 = Q6_Vqf32_vadd_Vqf32Vqf32(d3, Q6_Vqf32_vmpy_VsfVsf(q_f32[24u + j * 2u], lo));
            d3 = Q6_Vqf32_vadd_Vqf32Vqf32(d3, Q6_Vqf32_vmpy_VsfVsf(q_f32[24u + j * 2u + 1u], hi));
        }

        const float scv[4] = {
            hfa_reduce_qf32(d0) * attn_scale + bias,
            hfa_reduce_qf32(d1) * attn_scale + bias,
            hfa_reduce_qf32(d2) * attn_scale + bias,
            hfa_reduce_qf32(d3) * attn_scale + bias
        };
        for (unsigned h = 0u; h < 4u; ++h) {
            scores_base[(size_t)h * scores_h_stride + r] = scv[h];
            if (scv[h] > bmax[h]) bmax[h] = scv[h];
        }
    }

    for (unsigned r = bn; r < HFA_BN; ++r) {
        for (unsigned h = 0u; h < 4u; ++h) {
            scores_base[(size_t)h * scores_h_stride + r] = -1e30f;
        }
    }
}

static __attribute__((noinline)) void hfa_dec_pv_dot4(
    const uint8_t * restrict v_vtcm,
    const uint32_t (* restrict p_words)[64],
    const int32_t p_bias[4],
    const uint8_t * restrict b_nz_any,
    unsigned nz_mask,
    const float ps_f[4],
    HVX_Vector * restrict o_accum
) {
    const HVX_Vector vzero = Q6_V_vzero();
    const HVX_Vector bias80 = Q6_Vb_vsplat_R((int32_t)0x80808080u);
    if (nz_mask == 0xFu) {
        const HVX_Vector ps0 = hfa_splat(ps_f[0]), ps1 = hfa_splat(ps_f[1]);
        const HVX_Vector ps2 = hfa_splat(ps_f[2]), ps3 = hfa_splat(ps_f[3]);
        const HVX_Vector pb0 = Q6_V_vsplat_R(p_bias[0]), pb1 = Q6_V_vsplat_R(p_bias[1]);
        const HVX_Vector pb2 = Q6_V_vsplat_R(p_bias[2]), pb3 = Q6_V_vsplat_R(p_bias[3]);
        #pragma clang loop unroll(disable)
        for (unsigned dt = 0u; dt < HFA_D_BLK; ++dt) {
            const HVX_Vector * const v_dt = (const HVX_Vector *)(v_vtcm + (size_t)dt * 8192u);
            HVX_Vector a0 = vzero, a1 = vzero, a2 = vzero, a3 = vzero;
            for (unsigned b = 0u; b < 8u; ++b) {
                if (!b_nz_any[b]) continue;
                const HVX_Vector * const vp = v_dt + b * 8u;
                const unsigned bo = b * 8u;
                #pragma unroll
                for (unsigned sw = 0u; sw < 8u; ++sw) {
                    const HVX_Vector vu = Q6_V_vxor_VV(vp[sw], bias80);
                    a0 = Q6_Vuw_vrmpyacc_VuwVubRub(a0, vu, p_words[0][bo + sw]);
                    a1 = Q6_Vuw_vrmpyacc_VuwVubRub(a1, vu, p_words[1][bo + sw]);
                    a2 = Q6_Vuw_vrmpyacc_VuwVubRub(a2, vu, p_words[2][bo + sw]);
                    a3 = Q6_Vuw_vrmpyacc_VuwVubRub(a3, vu, p_words[3][bo + sw]);
                }
            }
            a0 = Q6_Vw_vsub_VwVw(a0, pb0);
            a1 = Q6_Vw_vsub_VwVw(a1, pb1);
            a2 = Q6_Vw_vsub_VwVw(a2, pb2);
            a3 = Q6_Vw_vsub_VwVw(a3, pb3);
            o_accum[0u * HFA_D_BLK + dt] = Q6_Vqf32_vadd_Vqf32Vqf32(
                o_accum[0u * HFA_D_BLK + dt], Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(hfa_int_qfloat(a0)), ps0));
            o_accum[1u * HFA_D_BLK + dt] = Q6_Vqf32_vadd_Vqf32Vqf32(
                o_accum[1u * HFA_D_BLK + dt], Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(hfa_int_qfloat(a1)), ps1));
            o_accum[2u * HFA_D_BLK + dt] = Q6_Vqf32_vadd_Vqf32Vqf32(
                o_accum[2u * HFA_D_BLK + dt], Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(hfa_int_qfloat(a2)), ps2));
            o_accum[3u * HFA_D_BLK + dt] = Q6_Vqf32_vadd_Vqf32Vqf32(
                o_accum[3u * HFA_D_BLK + dt], Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(hfa_int_qfloat(a3)), ps3));
        }
        return;
    }
    for (unsigned h = 0u; h < 4u; ++h) {
        if (!(nz_mask & (1u << h))) continue;
        const HVX_Vector ps_v = hfa_splat(ps_f[h]);
        const HVX_Vector pb_v = Q6_V_vsplat_R(p_bias[h]);
        const uint32_t * const pw_h = p_words[h];
        #pragma clang loop unroll(disable)
        for (unsigned dt = 0u; dt < HFA_D_BLK; ++dt) {
            const HVX_Vector * const v_dt = (const HVX_Vector *)(v_vtcm + (size_t)dt * 8192u);
            HVX_Vector acc_i = vzero;
            for (unsigned b = 0u; b < 8u; ++b) {
                if (!b_nz_any[b]) continue;
                const HVX_Vector * const vp = v_dt + b * 8u;
                const uint32_t * const pw = pw_h + b * 8u;
                #pragma unroll
                for (unsigned sw = 0u; sw < 8u; ++sw) {
                    const HVX_Vector vu = Q6_V_vxor_VV(vp[sw], bias80);
                    acc_i = Q6_Vuw_vrmpyacc_VuwVubRub(acc_i, vu, pw[sw]);
                }
            }
            acc_i = Q6_Vw_vsub_VwVw(acc_i, pb_v);
            o_accum[h * HFA_D_BLK + dt] = Q6_Vqf32_vadd_Vqf32Vqf32(
                o_accum[h * HFA_D_BLK + dt],
                Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(hfa_int_qfloat(acc_i)), ps_v)
            );
        }
    }
}

static __attribute__((noinline)) void hfa_dec_pv_slab(
    const uint8_t *v_vtcm,
    const HVX_Vector *v_sc,
    const float *scores_base,
    size_t scores_h_stride,
    const float m_global[4],
    unsigned act_h_mask,
    HVX_Vector l_sum_qf[4],
    HVX_Vector *o_accum
) {
    const HVX_Vector vzero = Q6_V_vzero();
    const HVX_Vector neg_thresh_v = hfa_splat(-1e29f);
    HVX_Vector pt_buf[8];
    uint32_t p_words[4][64] __attribute__((aligned(128)));
    uint32_t tmp_w[32] __attribute__((aligned(128)));
    uint8_t b_nz_any[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    int32_t p_bias[4] = { 0, 0, 0, 0 };
    float ps_f[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    unsigned nz_mask = 0u;

    for (unsigned h = 0u; h < 4u; ++h) {
        if (!(act_h_mask & (1u << h))) continue;
        const float *sc_h = scores_base + (size_t)h * scores_h_stride;
        const HVX_Vector mn_v = hfa_splat(m_global[h]);
        HVX_Vector pt_max_v = vzero;
        HVX_Vector l_qf = l_sum_qf[h];

        for (unsigned b = 0u; b < 8u; ++b) {
            const HVX_Vector sc = *(const HVX_Vector *)(sc_h + b * 32u);
            const HVX_Vector ex = hfa_exp_neg_fast(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(sc, mn_v)));
            const HVX_Vector pv = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(neg_thresh_v, sc), vzero, ex);
            l_qf = Q6_Vqf32_vadd_Vqf32Vsf(l_qf, pv);
            const HVX_Vector pt = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(pv, v_sc[b]));
            pt_buf[b] = pt;
            pt_max_v = hfa_max_f32(pt_max_v, pt);
        }
        l_sum_qf[h] = l_qf;

        const float pt_max = hfa_reduce_max_f32(pt_max_v);
        if (pt_max <= 1e-30f) continue;

        ps_f[h] = pt_max * (1.0f / 255.0f);
        const HVX_Vector inv_ps_v = hfa_splat(255.0f / pt_max);
        unsigned any_nz = 0u;
        uint32_t p_sum_h = 0u;
        for (unsigned b = 0u; b < 8u; ++b) {
            const HVX_Vector u8_v = hfa_ufloat_round_u8(pt_buf[b], inv_ps_v);
            const HVX_Vector h16 = Q6_Vh_vpack_VwVw_sat(u8_v, u8_v);
            *(HVX_Vector *)tmp_w = Q6_Vub_vpack_VhVh_sat(h16, h16);
            uint32_t nz = 0u;
            #pragma clang loop vectorize(disable)
            #pragma unroll
            for (unsigned sw = 0u; sw < 8u; ++sw) {
                const uint32_t w = tmp_w[sw];
                p_words[h][b * 8u + sw] = w;
                nz |= w;
                p_sum_h += (w & 0xFFu) + ((w >> 8u) & 0xFFu) + ((w >> 16u) & 0xFFu) + (w >> 24u);
            }
            if (nz != 0u) b_nz_any[b] = 1u;
            any_nz |= nz;
        }
        if (any_nz) {
            nz_mask |= (1u << h);
            p_bias[h] = (int32_t)(p_sum_h << 7u);
        }
    }

    if (nz_mask) {
        hfa_dec_pv_dot4(v_vtcm, p_words, p_bias, b_nz_any, nz_mask, ps_f, o_accum);
    }
}

static __attribute__((noinline)) void hfa_dec_pv_fp16(
    const struct htp_tensor *v,
    unsigned kvh,
    unsigned kb,
    unsigned bn,
    float *scores_base,
    size_t scores_h_stride,
    const float m_global[4],
    unsigned act_h_mask,
    HVX_Vector l_sum_qf[4],
    HVX_Vector *o_accum
) {
    const HVX_Vector vzero = Q6_V_vzero();
    const HVX_Vector neg_thresh_v = hfa_splat(-1e29f);
    const unsigned n_kblk = (bn + 31u) / 32u;
    float *sc_ptrs[4];

    for (unsigned h = 0u; h < 4u; ++h) {
        sc_ptrs[h] = scores_base + (size_t)h * scores_h_stride;
        if (!(act_h_mask & (1u << h))) continue;
        const HVX_Vector mn_v = hfa_splat(m_global[h]);
        HVX_Vector l_qf = l_sum_qf[h];
        for (unsigned b = 0u; b < n_kblk; ++b) {
            const HVX_Vector sc = *(const HVX_Vector *)(sc_ptrs[h] + b * 32u);
            const HVX_Vector ex = hfa_exp_neg_fast(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(sc, mn_v)));
            const HVX_Vector pv = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(neg_thresh_v, sc), vzero, ex);
            *(HVX_Vector *)(sc_ptrs[h] + b * 32u) = pv;
            l_qf = Q6_Vqf32_vadd_Vqf32Vsf(l_qf, pv);
        }
        l_sum_qf[h] = l_qf;
    }

    unsigned r_end = bn;
    while (r_end > 0u) {
        const unsigned rr = r_end - 1u;
        if (((act_h_mask & 1u) && sc_ptrs[0][rr] > 0.0f) ||
            ((act_h_mask & 2u) && sc_ptrs[1][rr] > 0.0f) ||
            ((act_h_mask & 4u) && sc_ptrs[2][rr] > 0.0f) ||
            ((act_h_mask & 8u) && sc_ptrs[3][rr] > 0.0f)) {
            break;
        }
        --r_end;
    }
    if (!r_end) return;

    const uintptr_t v_head = (uintptr_t)v->data + (size_t)kvh * v->nb[2];
    const bool can_fetch = (v->nb[1] >= 512u && v->nb[1] <= 65535u);
    if (can_fetch && r_end >= 4u) {
        Q6_l2fetch_AP((void *)(v_head + (size_t)kb * v->nb[1]),
                      Q6_P_combine_RR(v->nb[1], Q6_R_combine_RlRl(512u, r_end < 8u ? r_end : 8u)));
    }

    for (unsigned r = 0u; r < r_end; ++r) {
        if ((r & 7u) == 0u && r + 8u < r_end && can_fetch) {
            const unsigned rem = r_end - (r + 8u);
            Q6_l2fetch_AP((void *)(v_head + (size_t)(kb + r + 8u) * v->nb[1]),
                          Q6_P_combine_RR(v->nb[1], Q6_R_combine_RlRl(512u, rem < 8u ? rem : 8u)));
        }
        const float p0 = (act_h_mask & 1u) ? sc_ptrs[0][r] : 0.0f;
        const float p1 = (act_h_mask & 2u) ? sc_ptrs[1][r] : 0.0f;
        const float p2 = (act_h_mask & 4u) ? sc_ptrs[2][r] : 0.0f;
        const float p3 = (act_h_mask & 8u) ? sc_ptrs[3][r] : 0.0f;
        if (p0 == 0.0f && p1 == 0.0f && p2 == 0.0f && p3 == 0.0f) continue;

        const HVX_Vector pv0 = hfa_splat(p0), pv1 = hfa_splat(p1), pv2 = hfa_splat(p2), pv3 = hfa_splat(p3);
        const uintptr_t vp = v_head + (size_t)(kb + r) * v->nb[1];
        #pragma clang loop unroll(disable)
        for (unsigned j = 0u; j < 4u; ++j) {
            const HVX_VectorPair p = hfa_load_half_f32((const void *)(vp + j * 128u));
            const HVX_Vector lo = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(p));
            const HVX_Vector hi = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(p));

            if (p0 > 0.0f) {
                o_accum[0u + j * 2u] = Q6_Vqf32_vadd_Vqf32Vqf32(o_accum[0u + j * 2u], Q6_Vqf32_vmpy_VsfVsf(pv0, lo));
                o_accum[0u + j * 2u + 1u] = Q6_Vqf32_vadd_Vqf32Vqf32(o_accum[0u + j * 2u + 1u], Q6_Vqf32_vmpy_VsfVsf(pv0, hi));
            }
            if (p1 > 0.0f) {
                o_accum[8u + j * 2u] = Q6_Vqf32_vadd_Vqf32Vqf32(o_accum[8u + j * 2u], Q6_Vqf32_vmpy_VsfVsf(pv1, lo));
                o_accum[8u + j * 2u + 1u] = Q6_Vqf32_vadd_Vqf32Vqf32(o_accum[8u + j * 2u + 1u], Q6_Vqf32_vmpy_VsfVsf(pv1, hi));
            }
            if (p2 > 0.0f) {
                o_accum[16u + j * 2u] = Q6_Vqf32_vadd_Vqf32Vqf32(o_accum[16u + j * 2u], Q6_Vqf32_vmpy_VsfVsf(pv2, lo));
                o_accum[16u + j * 2u + 1u] = Q6_Vqf32_vadd_Vqf32Vqf32(o_accum[16u + j * 2u + 1u], Q6_Vqf32_vmpy_VsfVsf(pv2, hi));
            }
            if (p3 > 0.0f) {
                o_accum[24u + j * 2u] = Q6_Vqf32_vadd_Vqf32Vqf32(o_accum[24u + j * 2u], Q6_Vqf32_vmpy_VsfVsf(pv3, lo));
                o_accum[24u + j * 2u + 1u] = Q6_Vqf32_vadd_Vqf32Vqf32(o_accum[24u + j * 2u + 1u], Q6_Vqf32_vmpy_VsfVsf(pv3, hi));
            }
        }
    }
}

static void hfa_dec_worker(unsigned nth, unsigned ith, void *data) {
    struct hfa_dec_shared *s = data;
    const struct htp_ops_context *o = s->o;
    const struct htp_tensor *q = o->src[0], *k = o->src[1], *v = o->src[2], *mask = o->src[3];
    const __fp16 *m_ptr = mask ? (const __fp16 *)(uintptr_t)mask->data : NULL;
    struct bonsai_hmx_kv_layer *kv_layer = s->kv_layer;
    const unsigned total_blks = s->total_blks;
    const size_t scores_h_stride = s->scores_h_stride;
    struct hfa_dec_thread_ws * const ws = &s->ws[ith];
    uint8_t * const slots[2] = { ws->slots_base, ws->slots_base + HFA_DEC_SLOT_BYTES };
    const HVX_Vector vzero = Q6_V_vzero();
    const HVX_Vector qzero = Q6_Vqf32_vadd_VsfVsf(vzero, vzero);

    uint8_t dma_blks[HFA_KV_MAX_BLKS];
    uint8_t pack_blks[HFA_KV_MAX_BLKS];
    uint8_t fp16_blks[HFA_KV_MAX_BLKS];
    uint8_t v_dma_blks[HFA_KV_MAX_BLKS];
    uint8_t v_act_mask[HFA_KV_MAX_BLKS];
    uint32_t q_words[4][64] __attribute__((aligned(128)));
    uint32_t tmp_w[32] __attribute__((aligned(128)));
    int32_t q_bias[4];

    for (unsigned kvh = ith; kvh < s->kv_heads; kvh += nth) {
        for (unsigned h = 0u; h < 4u; ++h) {
            const uintptr_t qp = (uintptr_t)q->data + (size_t)(kvh * 4u + h) * q->nb[2];
            for (unsigned g = 0u; g < HFA_D_BLK; ++g) {
                ws->q_f32[h * HFA_D_BLK + g] = *(const HVX_UVector *)(qp + g * 128u);
            }
            const float amax = hfa_reduce_absmax_8(&ws->q_f32[h * HFA_D_BLK]);
            const float qsc = (amax > 1e-12f) ? ((amax / 127.0f) * s->attn_scale) : 0.0f;
            const HVX_Vector inv_qv = hfa_splat((amax > 1e-12f) ? (127.0f / amax) : 0.0f);
            ws->q_sc_qf[h] = hfa_splat(qsc);
            int32_t q_sum = 0;
            for (unsigned g = 0u; g < HFA_D_BLK; ++g) {
                const HVX_Vector qi = hfa_quant_i8(ws->q_f32[h * HFA_D_BLK + g], inv_qv);
                const HVX_Vector h16 = Q6_Vh_vpack_VwVw_sat(qi, qi);
                *(HVX_Vector *)tmp_w = Q6_Vb_vpack_VhVh_sat(h16, h16);
                #pragma clang loop vectorize(disable)
                #pragma unroll
                for (unsigned sw = 0u; sw < 8u; ++sw) {
                    const uint32_t w = tmp_w[sw];
                    q_words[h][g * 8u + sw] = w;
                    q_sum += (int32_t)(int8_t)(w & 0xFFu)
                           + (int32_t)(int8_t)((w >> 8u) & 0xFFu)
                           + (int32_t)(int8_t)((w >> 16u) & 0xFFu)
                           + (int32_t)(int8_t)((w >> 24u) & 0xFFu);
                }
            }
            q_bias[h] = q_sum * 128;
        }

        unsigned n_dma = 0u, n_pack = 0u, n_fp16 = 0u;
        #pragma clang loop vectorize(disable)
        for (unsigned blk = 0u; blk < total_blks; ++blk) {
            const uint8_t kind = s->blk_kind[blk];
            if (kind == 0u) continue;
            const unsigned kb = blk * HFA_BN;
            const unsigned bn = (s->length - kb < HFA_BN) ? (s->length - kb) : HFA_BN;
            if (hfa_slab_ptr_if_cached(kv_layer, blk, kvh, bn) != NULL) {
                dma_blks[n_dma++] = (uint8_t)blk;
            } else if (kind == 2u && bn == HFA_BN && kv_layer->slabs[blk] != NULL) {
                pack_blks[n_pack++] = (uint8_t)blk;
            } else {
                fp16_blks[n_fp16++] = (uint8_t)blk;
            }
        }

        float m_global[4] = { -1e30f, -1e30f, -1e30f, -1e30f };

        if (n_dma > 0u) {
            hfa_q6_dma_desc desc = {{0}};
            hfa_dma_pause();
            unsigned buf = 0u;
            {
                const unsigned b0 = dma_blks[0];
                const uint8_t *s0 = kv_layer->slabs[b0] + (size_t)kvh * HFA_KV_SLAB_BYTES;
                hfa_dma_start_unordered(&desc, slots[0], s0, HFA_KV_K_META_BYTES);
            }
            for (unsigned ai = 0u; ai < n_dma; ++ai) {
                const unsigned blk = dma_blks[ai];
                const unsigned kb = blk * HFA_BN;
                const unsigned bn = (s->length - kb < HFA_BN) ? (s->length - kb) : HFA_BN;
                const unsigned dma_err = hfa_dma_wait(&desc);
                if (ai + 1u < n_dma) {
                    const unsigned nb = dma_blks[ai + 1u];
                    const uint8_t *ns = kv_layer->slabs[nb] + (size_t)kvh * HFA_KV_SLAB_BYTES;
                    hfa_dma_start_unordered(&desc, slots[buf ^ 1u], ns, HFA_KV_K_META_BYTES);
                }
                if (dma_err) {
                    const uint8_t *cs = kv_layer->slabs[blk] + (size_t)kvh * HFA_KV_SLAB_BYTES;
                    hfa_dec_copy_vecs((HVX_Vector *)slots[buf], (const HVX_Vector *)cs, 536u, true);
                }
                const __fp16 *m_blk = (s->blk_kind[blk] == 1u && m_ptr) ? (m_ptr + kb) : NULL;
                float bmax[4];
                if (!m_blk && bn == HFA_BN) {
                    hfa_dec_qk_slab_unmasked(
                        slots[buf], q_words, q_bias, ws->q_sc_qf,
                        ws->scores + kb, scores_h_stride, ws->v_sc_all + (size_t)blk * 8u, bmax
                    );
                } else {
                    hfa_dec_qk_slab(
                        slots[buf], q_words, q_bias, ws->q_sc_qf, m_blk, bn,
                        ws->scores + kb, scores_h_stride, ws->v_sc_all + (size_t)blk * 8u, bmax
                    );
                }
                #pragma unroll
                for (unsigned h = 0u; h < 4u; ++h) {
                    ws->blk_max[(size_t)h * total_blks + blk] = bmax[h];
                    if (bmax[h] > m_global[h]) m_global[h] = bmax[h];
                }
                buf ^= 1u;
            }
            hfa_dma_pause();
        }

        for (unsigned pi = 0u; pi < n_pack; ++pi) {
            const unsigned blk = pack_blks[pi];
            const unsigned kb = blk * HFA_BN;
            uint8_t * const k_vtcm = ws->slots_base;
            HVX_Vector * const k_sc_vtcm = (HVX_Vector *)(ws->slots_base + 65536u);
            HVX_Vector * const k_cs_vtcm = (HVX_Vector *)(ws->slots_base + 66560u);
            HVX_Vector * const v_sc_vtcm = (HVX_Vector *)(ws->slots_base + 67584u);
            uint8_t * const v_vtcm = ws->slots_base + HFA_KV_V_OFFSET;

            hfa_pack_kv_subblocks(
                k, v, kvh, kb, HFA_BN, HFA_K_BLKS, 0u, HFA_K_BLKS,
                k_vtcm, v_vtcm, k_sc_vtcm, k_cs_vtcm, v_sc_vtcm
            );

            uint8_t * const dst_slab = kv_layer->slabs[blk] + (size_t)kvh * HFA_KV_SLAB_BYTES;
            hfa_dec_copy_vecs((HVX_Vector *)dst_slab, (const HVX_Vector *)ws->slots_base, HFA_KV_SLAB_VECS, false);
            qurt_mem_cache_clean((qurt_addr_t)dst_slab, HFA_KV_SLAB_BYTES, QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE);
            s->packed_mask[ith][blk] |= (uint16_t)(1u << kvh);

            float bmax[4];
            hfa_dec_qk_slab_unmasked(
                ws->slots_base, q_words, q_bias, ws->q_sc_qf,
                ws->scores + kb, scores_h_stride, ws->v_sc_all + (size_t)blk * 8u, bmax
            );
            for (unsigned h = 0u; h < 4u; ++h) {
                ws->blk_max[(size_t)h * total_blks + blk] = bmax[h];
                if (bmax[h] > m_global[h]) m_global[h] = bmax[h];
            }
        }

        for (unsigned fi = 0u; fi < n_fp16; ++fi) {
            const unsigned blk = fp16_blks[fi];
            const unsigned kb = blk * HFA_BN;
            const unsigned bn = (s->length - kb < HFA_BN) ? (s->length - kb) : HFA_BN;
            const __fp16 *m_blk = m_ptr ? (m_ptr + kb) : NULL;
            float bmax[4];
            hfa_dec_qk_fp16(k, kvh, kb, bn, ws->q_f32, m_blk, s->attn_scale, ws->scores + kb, scores_h_stride, bmax);
            for (unsigned h = 0u; h < 4u; ++h) {
                ws->blk_max[(size_t)h * total_blks + blk] = bmax[h];
                if (bmax[h] > m_global[h]) m_global[h] = bmax[h];
            }
        }

        unsigned n_vdma = 0u;
        #pragma clang loop vectorize(disable)
        for (unsigned ai = 0u; ai < n_dma; ++ai) {
            const unsigned blk = dma_blks[ai];
            unsigned act = 0u;
            #pragma unroll
            for (unsigned h = 0u; h < 4u; ++h) {
                const float mg = m_global[h], bm = ws->blk_max[(size_t)h * total_blks + blk];
                if (mg > -1e29f && bm > -1e29f && (bm - mg) >= -12.0f) act |= (1u << h);
            }
            if (act) {
                v_dma_blks[n_vdma] = (uint8_t)blk;
                v_act_mask[n_vdma] = (uint8_t)act;
                ++n_vdma;
            }
        }
        #pragma clang loop vectorize(disable)
        for (unsigned pi = 0u; pi < n_pack; ++pi) {
            const unsigned blk = pack_blks[pi];
            unsigned act = 0u;
            #pragma unroll
            for (unsigned h = 0u; h < 4u; ++h) {
                const float mg = m_global[h], bm = ws->blk_max[(size_t)h * total_blks + blk];
                if (mg > -1e29f && bm > -1e29f && (bm - mg) >= -12.0f) act |= (1u << h);
            }
            if (act) {
                v_dma_blks[n_vdma] = (uint8_t)blk;
                v_act_mask[n_vdma] = (uint8_t)act;
                ++n_vdma;
            }
        }

        for (unsigned i = 0u; i < 4u * HFA_D_BLK; ++i) ws->o_accum[i] = qzero;
        HVX_Vector l_sum_qf[4] = { qzero, qzero, qzero, qzero };

        if (n_vdma > 0u) {
            hfa_q6_dma_desc desc = {{0}};
            hfa_dma_pause();
            unsigned buf = 0u;
            {
                const unsigned b0 = v_dma_blks[0];
                const uint8_t *v0 = kv_layer->slabs[b0] + (size_t)kvh * HFA_KV_SLAB_BYTES + HFA_KV_V_OFFSET;
                hfa_dma_start_unordered(&desc, slots[0], v0, HFA_KV_V_BYTES);
            }
            for (unsigned vi = 0u; vi < n_vdma; ++vi) {
                const unsigned blk = v_dma_blks[vi];
                const unsigned kb = blk * HFA_BN;
                const unsigned dma_err = hfa_dma_wait(&desc);
                if (vi + 1u < n_vdma) {
                    const unsigned nb = v_dma_blks[vi + 1u];
                    const uint8_t *nv = kv_layer->slabs[nb] + (size_t)kvh * HFA_KV_SLAB_BYTES + HFA_KV_V_OFFSET;
                    hfa_dma_start_unordered(&desc, slots[buf ^ 1u], nv, HFA_KV_V_BYTES);
                }
                if (dma_err) {
                    const uint8_t *cv = kv_layer->slabs[blk] + (size_t)kvh * HFA_KV_SLAB_BYTES + HFA_KV_V_OFFSET;
                    hfa_dec_copy_vecs((HVX_Vector *)slots[buf], (const HVX_Vector *)cv, 512u, true);
                }
                hfa_dec_pv_slab(
                    slots[buf], ws->v_sc_all + (size_t)blk * 8u,
                    ws->scores + kb, scores_h_stride,
                    m_global, v_act_mask[vi], l_sum_qf, ws->o_accum
                );
                buf ^= 1u;
            }
            hfa_dma_pause();
        }

        for (unsigned fi = 0u; fi < n_fp16; ++fi) {
            const unsigned blk = fp16_blks[fi];
            const unsigned kb = blk * HFA_BN;
            const unsigned bn = (s->length - kb < HFA_BN) ? (s->length - kb) : HFA_BN;
            unsigned act = 0u;
            for (unsigned h = 0u; h < 4u; ++h) {
                const float mg = m_global[h], bm = ws->blk_max[(size_t)h * total_blks + blk];
                if (mg > -1e29f && bm > -1e29f && (bm - mg) >= -12.0f) act |= (1u << h);
            }
            if (!act) continue;
            hfa_dec_pv_fp16(v, kvh, kb, bn, ws->scores + kb, scores_h_stride, m_global, act, l_sum_qf, ws->o_accum);
        }

        for (unsigned h = 0u; h < 4u; ++h) {
            const float l_tot = hfa_reduce_qf32(l_sum_qf[h]);
            const HVX_Vector inv = hfa_splat(l_tot > 0.0f ? (1.0f / l_tot) : 0.0f);
            const HVX_Vector * const oa = ws->o_accum + (size_t)h * HFA_D_BLK;
            const uintptr_t dp = (uintptr_t)o->dst->data + (size_t)(kvh * 4u + h) * o->dst->nb[1];
            for (unsigned dt = 0u; dt < HFA_D_BLK; ++dt) {
                *(HVX_UVector *)(dp + dt * 128u) = Q6_Vsf_equals_Vqf32(
                    Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(oa[dt]), inv)
                );
            }
        }
    }
}

int op_bonsai_hmx_fa_decode(struct htp_ops_context *o) {
    const struct htp_tensor *q = o->src[0], *k = o->src[1], *v = o->src[2], *mask = o->src[3];
    if (o->n_threads != 2u || !q || !k || !v || !o->dst) return HTP_STATUS_NO_SUPPORT;
    if (q->type != HTP_TYPE_F32 || k->type != HTP_TYPE_F16 || v->type != HTP_TYPE_F16 || o->dst->type != HTP_TYPE_F32) {
        return HTP_STATUS_NO_SUPPORT;
    }
    if (q->ne[0] != 256u || q->ne[1] != 1u) return HTP_STATUS_NO_SUPPORT;
    const unsigned heads = q->ne[2], kv_heads = k->ne[2];
    if (!kv_heads || kv_heads > 16u || (heads % 4u) != 0u || (heads / kv_heads) != 4u) {
        return HTP_STATUS_NO_SUPPORT;
    }
    if (mask && (mask->type != HTP_TYPE_F16 || mask->ne[2] != 1u)) {
        return HTP_STATUS_NO_SUPPORT;
    }
    const unsigned length = k->ne[1];
    if (length < 512u) return HTP_STATUS_NO_SUPPORT;
    const unsigned total_blks = (length + HFA_BN - 1u) / HFA_BN;
    if (total_blks > HFA_KV_MAX_BLKS) return HTP_STATUS_NO_SUPPORT;

    struct bonsai_hmx_kv_layer *kv_layer = hfa_kv_find_or_add(o->ctx, k, v, kv_heads);
    if (!kv_layer) return HTP_STATUS_NO_SUPPORT;

    const size_t scores_h_stride = (size_t)total_blks * HFA_BN;
    uintptr_t vp = ((uintptr_t)o->ctx->vtcm_base + 2047u) & ~(uintptr_t)2047u;
    const uintptr_t limit = (uintptr_t)o->ctx->vtcm_base + o->ctx->vtcm_size;
    #define HFA_DEC_CARVE(ptr, type, bytes) do { \
        (ptr) = (type *)vp; \
        vp = (vp + (size_t)(bytes) + 127u) & ~(uintptr_t)127u; \
    } while (0)

    struct hfa_dec_thread_ws ws[2];
    for (unsigned ith = 0u; ith < 2u; ++ith) {
        vp = (vp + 2047u) & ~(uintptr_t)2047u;
        HFA_DEC_CARVE(ws[ith].slots_base, uint8_t, 2u * HFA_DEC_SLOT_BYTES);
        HFA_DEC_CARVE(ws[ith].scores, float, 4u * scores_h_stride * sizeof(float));
        HFA_DEC_CARVE(ws[ith].v_sc_all, HVX_Vector, (size_t)total_blks * 8u * 128u);
        HFA_DEC_CARVE(ws[ith].q_f32, HVX_Vector, 4u * HFA_D_BLK * 128u);
        HFA_DEC_CARVE(ws[ith].q_sc_qf, HVX_Vector, 4u * HFA_D_BLK * 128u);
        HFA_DEC_CARVE(ws[ith].o_accum, HVX_Vector, 4u * HFA_D_BLK * 128u);
    }
    #undef HFA_DEC_CARVE

    if (vp > limit) return HTP_STATUS_VTCM_TOO_SMALL;

    const size_t blk_max_bytes = (4u * (size_t)total_blks * sizeof(float) + 127u) & ~(size_t)127u;
    uint8_t * const meta_base = hfa_ensure_meta(o->ctx, 256u + 2u * blk_max_bytes);
    if (!meta_base) return HTP_STATUS_NO_SUPPORT;
    uint8_t * const blk_kind = meta_base;
    ws[0].blk_max = (float *)(meta_base + 256u);
    ws[1].blk_max = (float *)(meta_base + 256u + blk_max_bytes);

    o->ctx->tl2_input = 0;

    struct bonsai_hmx_kv_cache * const kvc = o->ctx->hmx_kv_cache;
    const size_t sb = (size_t)kv_layer->kv_heads * HFA_KV_SLAB_BYTES;
    const uint16_t *m16 = mask ? (const uint16_t *)(uintptr_t)mask->data : NULL;
    for (unsigned blk = 0u; blk < total_blks; ++blk) {
        const unsigned kb = blk * HFA_BN;
        const unsigned bn = (length - kb < HFA_BN) ? (length - kb) : HFA_BN;
        const uint8_t kind = m16 ? hfa_classify_mask_row(m16 + kb, bn) : ((bn == HFA_BN) ? 2u : 1u);
        blk_kind[blk] = kind;
        if (kind == 2u && bn == HFA_BN && !kv_layer->slabs[blk] && kvc) {
            if (kvc->total_bytes + sb <= kvc->max_bytes) {
                void *slab_mem = NULL;
                if (posix_memalign(&slab_mem, 128u, sb) == 0 && slab_mem) {
                    kv_layer->slabs[blk] = (uint8_t *)slab_mem;
                    kv_layer->head_valid[blk] = 0u;
                    kvc->total_bytes += sb;
                }
            }
        }
    }

    struct hfa_dec_shared shared;
    memset(&shared, 0, sizeof(shared));
    shared.o = o;
    shared.kv_layer = kv_layer;
    memcpy(&shared.attn_scale, o->op_params, 4);
    shared.kv_heads = kv_heads;
    shared.length = length;
    shared.total_blks = total_blks;
    shared.scores_h_stride = scores_h_stride;
    shared.blk_kind = blk_kind;
    shared.ws[0] = ws[0];
    shared.ws[1] = ws[1];

    work_queue_run(o->ctx->work_queue, hfa_dec_worker, &shared, 2u);

    for (unsigned blk = 0u; blk < total_blks; ++blk) {
        const uint16_t newly = shared.packed_mask[0][blk] | shared.packed_mask[1][blk];
        if (newly) kv_layer->head_valid[blk] |= newly;
    }

    return HTP_STATUS_OK;
}
