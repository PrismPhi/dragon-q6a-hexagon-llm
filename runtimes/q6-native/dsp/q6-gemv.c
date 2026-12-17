/* Dedicated -O2 -fno-lto compilation unit for HVX GEMV/dot kernels.
 * Separating from q6-hvx.c prevents -O3 code-layout shifts and stack spills
 * in dot4_gemv_split / dot6_unsigned, preserving hardware loop0 pipelining. */
#include "q6-hvx.h"
#include "q6-vector.h"
#include "q6-dma.h"
#include <qurt.h>
#include <string.h>

#ifndef Q6_GEMV_MODE
#define Q6_GEMV_MODE 2
#endif

static inline __attribute__((always_inline)) HVX_Vector load_weight_vec(const HVX_Vector *ptr) {
#if Q6_GEMV_MODE == 1
    return *ptr;
#else
    return __builtin_nontemporal_load(ptr);
#endif
}

static inline __attribute__((always_inline)) HVX_Vector dot_block_acc(
    const uint8_t *p, const int8_t *x, const float *xs, const int16_t *sums,
    unsigned b, unsigned bits, unsigned G, unsigned split, HVX_Vector mask, int use_vtcm
) {
    HVX_Vector sum = Q6_V_vzero(), other = Q6_V_vzero();
    if (bits == 4) {
        int correction = sums[b];
        if (split) sum = Q6_V_vsplat_R(-8 * correction);
        #pragma unroll
        for (unsigned k = 0; k < 4; k++) {
            const HVX_Vector *vp = (const HVX_Vector *)(p + k * 128);
            HVX_Vector packed = use_vtcm ? *vp : load_weight_vec(vp);
            int lo = *(const int32_t *)(x + b * 32 + k * 4);
            int hi = *(const int32_t *)(x + b * 32 + 16 + k * 4);
            sum = Q6_Vw_vrmpyacc_VwVubRb(sum, Q6_V_vand_VV(packed, mask), lo);
            if (split) other = Q6_Vw_vrmpyacc_VwVubRb(other, Q6_Vub_vlsr_VubR(packed, 4), hi);
            else sum = Q6_Vw_vrmpyacc_VwVubRb(sum, Q6_Vub_vlsr_VubR(packed, 4), hi);
        }
        if (split) sum = Q6_Vw_vadd_VwVw(sum, other);
        else sum = Q6_Vw_vsub_VwVw(sum, Q6_V_vsplat_R(8 * correction));
    } else if (bits == 6) {
        HVX_Vector lo0 = use_vtcm ? *(const HVX_Vector *)p : load_weight_vec((const HVX_Vector *)p);
        HVX_Vector lo1 = use_vtcm ? *(const HVX_Vector *)(p + 128) : load_weight_vec((const HVX_Vector *)(p + 128));
        HVX_Vector hi = use_vtcm ? *(const HVX_Vector *)(p + 256) : load_weight_vec((const HVX_Vector *)(p + 256));
        if (split == 3) {
            sum = Q6_V_vsplat_R(-32 * sums[b]);
            #pragma unroll
            for (unsigned k = 0; k < 4; k++) {
                HVX_Vector low = k & 1 ? lo1 : lo0;
                if (k >= 2) low = Q6_Vub_vlsr_VubR(low, 4);
                low = Q6_V_vand_VV(low, mask);
                HVX_Vector high = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(hi, k * 2), Q6_Vb_vsplat_R(3));
                int val = *(const int32_t *)(x + b * 16 + k * 4);
                sum = Q6_Vw_vrmpyacc_VwVubRb(sum, low, val);
                other = Q6_Vw_vrmpyacc_VwVubRb(other, high, val);
            }
            sum = Q6_Vw_vadd_VwVw(sum, Q6_Vw_vasl_VwR(other, 4));
        } else {
            #pragma unroll
            for (unsigned k = 0; k < 4; k++) {
                HVX_Vector low = k & 1 ? lo1 : lo0;
                if (k >= 2) low = Q6_Vub_vlsr_VubR(low, 4);
                low = Q6_V_vand_VV(low, mask);
                HVX_Vector high = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(hi, k * 2), Q6_Vb_vsplat_R(3));
                high = Q6_Vh_vasl_VhR(high, 4);
                HVX_Vector code = Q6_Vb_vsub_VbVb(Q6_V_vor_VV(low, high), Q6_Vb_vsplat_R(32));
                int val = *(const int32_t *)(x + b * 16 + k * 4);
                sum = Q6_Vw_vrmpyacc_VwVbVb(sum, code, Q6_V_vsplat_R(val));
            }
        }
    } else if (split == 2) {
        sum = Q6_V_vsplat_R(-128 * sums[b]);
        #pragma unroll
        for (unsigned k = 0; k < G / 4; k++) {
            int val = *(const int32_t *)(x + b * G + k * 4);
            const HVX_Vector *vp = (const HVX_Vector *)(p + k * 128);
            HVX_Vector wv = Q6_V_vxor_VV(use_vtcm ? *vp : load_weight_vec(vp), Q6_Vb_vsplat_R(128));
            sum = Q6_Vw_vrmpyacc_VwVubRb(sum, wv, val);
        }
    } else {
        #pragma unroll
        for (unsigned k = 0; k < G / 4; k++) {
            int val = *(const int32_t *)(x + b * G + k * 4);
            const HVX_Vector *vp = (const HVX_Vector *)(p + k * 128);
            HVX_Vector wv = use_vtcm ? *vp : load_weight_vec(vp);
            if (split && (k & 1)) other = Q6_Vw_vrmpyacc_VwVbVb(other, wv, Q6_V_vsplat_R(val));
            else sum = Q6_Vw_vrmpyacc_VwVbVb(sum, wv, Q6_V_vsplat_R(val));
        }
        if (split) sum = Q6_Vw_vadd_VwVw(sum, other);
    }
    return sum;
}

static inline __attribute__((always_inline)) void dot_tiles(
    q6_dot_job *j, unsigned bits, unsigned G, unsigned interleaved,
    unsigned split, unsigned batch, unsigned prefetch, unsigned step, unsigned compact
) {
    const q6_tensor *t = j->t;
    unsigned groups = t->cols / G;
    const uint8_t *w = q6_data(j->model, t);
    const float *s = q6_scales(j->model, t);
    HVX_Vector mask = Q6_Vb_vsplat_R(15);
    size_t stride = compact ? 576u : 32 * G * bits / 8 + (interleaved ? 128 : 0);
#if Q6_GEMV_MODE == 1
    if (batch == 1) prefetch = 1;
#endif
    const unsigned ahead = 8u << prefetch, fetch = ahead / 2;

#if Q6_GEMV_MODE == 2
    const size_t tile_bytes = (size_t)groups * stride;
    const size_t slot_bytes = 504u * 1024u;
    if (batch == 1 && interleaved && (bits == 4 || bits == 6) && j->first < j->last &&
        j->ctx->scratch && j->ctx->scratch_bytes >= 2u * 1024u * 1024u &&
        tile_bytes <= slot_bytes && (tile_bytes & 127u) == 0 &&
        !(((uintptr_t)j->ctx->scratch | (uintptr_t)w) & 127u)) {
        const unsigned worker_id = j->main ? 1u : 0u;
        uint8_t *slot0 = j->ctx->scratch + (size_t)worker_id * 1024u * 1024u;
        uint8_t *slot1 = slot0 + slot_bytes;
        uint8_t *slots[2] = {slot0, slot1};
        const int8_t *x = j->ctx->quant;
        const float *xs = j->ctx->scales;
        const int16_t *sums = j->ctx->input_sums;
        unsigned dma_tiles = (unsigned)(slot_bytes / tile_bytes);
        if (dma_tiles > 8u) dma_tiles = 8u;
        if (bits == 4 && dma_tiles > 2u) dma_tiles &= ~1u;
        if (!dma_tiles) dma_tiles = 1u;

        q6_dma_desc desc = {{0}};
        q6_dma_pause();
        unsigned buf = 0;
        unsigned cur_tile = j->first;
        unsigned cur_rem = j->last - cur_tile;
        unsigned cur_cnt = cur_rem < dma_tiles ? cur_rem : dma_tiles;
        q6_dma_start(&desc, slots[0], w + (size_t)cur_tile * tile_bytes, (unsigned)(cur_cnt * tile_bytes));
        while (cur_tile < j->last) {
            if (q6_dma_wait(&desc)) {
                j->error = -110;
                break;
            }
            unsigned next_tile = cur_tile + cur_cnt;
            unsigned next_cnt = 0;
            if (next_tile < j->last) {
                unsigned next_rem = j->last - next_tile;
                next_cnt = next_rem < dma_tiles ? next_rem : dma_tiles;
                q6_dma_start(&desc, slots[buf ^ 1], w + (size_t)next_tile * tile_bytes, (unsigned)(next_cnt * tile_bytes));
            }
            const uint8_t *chunk = slots[buf];
            unsigned off = 0;
            if (bits == 4) {
                for (; off + 1u < cur_cnt; off += 2u) {
                    const uint8_t *wt0 = chunk + (size_t)off * tile_bytes;
                    const uint8_t *wt1 = wt0 + tile_bytes;
                    HVX_Vector total0 = Q6_Vqf32_vadd_VsfVsf(Q6_V_vzero(), Q6_V_vzero());
                    HVX_Vector total1 = Q6_Vqf32_vadd_VsfVsf(Q6_V_vzero(), Q6_V_vzero());
                    for (unsigned b = 0; b < groups; b++) {
                        const uint8_t *p0 = compact ? q6_compact_codes(wt0,b) : wt0 + (size_t)b * stride;
                        const uint8_t *p1 = compact ? q6_compact_codes(wt1,b) : wt1 + (size_t)b * stride;
                        int correction = sums[b];
                        HVX_Vector s0 = Q6_V_vzero(), o0 = Q6_V_vzero();
                        HVX_Vector s1 = Q6_V_vzero(), o1 = Q6_V_vzero();
                        if (split) {
                            HVX_Vector init = Q6_V_vsplat_R(-8 * correction);
                            s0 = init;
                            s1 = init;
                        }
                        #pragma unroll
                        for (unsigned k = 0; k < 4; k++) {
                            HVX_Vector pk0 = *(const HVX_Vector *)(p0 + k * 128);
                            HVX_Vector pk1 = *(const HVX_Vector *)(p1 + k * 128);
                            int lo = *(const int32_t *)(x + b * 32 + k * 4);
                            int hi = *(const int32_t *)(x + b * 32 + 16 + k * 4);
                            HVX_Vector lo0 = Q6_V_vand_VV(pk0, mask), hi0 = Q6_Vub_vlsr_VubR(pk0, 4);
                            HVX_Vector lo1 = Q6_V_vand_VV(pk1, mask), hi1 = Q6_Vub_vlsr_VubR(pk1, 4);
                            s0 = Q6_Vw_vrmpyacc_VwVubRb(s0, lo0, lo);
                            s1 = Q6_Vw_vrmpyacc_VwVubRb(s1, lo1, lo);
                            if (split) {
                                o0 = Q6_Vw_vrmpyacc_VwVubRb(o0, hi0, hi);
                                o1 = Q6_Vw_vrmpyacc_VwVubRb(o1, hi1, hi);
                            } else {
                                s0 = Q6_Vw_vrmpyacc_VwVubRb(s0, hi0, hi);
                                s1 = Q6_Vw_vrmpyacc_VwVubRb(s1, hi1, hi);
                            }
                        }
                        if (split) {
                            s0 = Q6_Vw_vadd_VwVw(s0, o0);
                            s1 = Q6_Vw_vadd_VwVw(s1, o1);
                        } else {
                            HVX_Vector corr8 = Q6_V_vsplat_R(8 * correction);
                            s0 = Q6_Vw_vsub_VwVw(s0, corr8);
                            s1 = Q6_Vw_vsub_VwVw(s1, corr8);
                        }
                        HVX_Vector xsv = q6_splat(xs[b * G / 32]);
                        HVX_Vector ws0 = compact ? q6_compact_scale_vector(wt0,b) : *(const HVX_Vector *)(p0 + 32 * G * bits / 8);
                        HVX_Vector ws1 = compact ? q6_compact_scale_vector(wt1,b) : *(const HVX_Vector *)(p1 + 32 * G * bits / 8);
                        HVX_Vector sc0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(ws0, xsv), Q6_V_vzero());
                        HVX_Vector sc1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(ws1, xsv), Q6_V_vzero());
                        total0 = Q6_Vqf32_vadd_Vqf32Vqf32(total0, Q6_Vqf32_vmpy_Vqf32Vqf32(q6_int_qfloat(s0), sc0));
                        total1 = Q6_Vqf32_vadd_Vqf32Vqf32(total1, Q6_Vqf32_vmpy_Vqf32Vqf32(q6_int_qfloat(s1), sc1));
                    }
                    HVX_Vector r0 = Q6_Vsf_equals_Vqf32(total0), r1 = Q6_Vsf_equals_Vqf32(total1);
                    unsigned row0 = (cur_tile + off) * 32u, row1 = row0 + 32u;
                    if (row0 + 32u <= t->rows) *(HVX_UVector *)(j->y + row0) = r0;
                    else {
                        float tail[32] __attribute__((aligned(128)));
                        *(HVX_Vector *)tail = r0;
                        memcpy(j->y + row0, tail, (t->rows - row0) * 4);
                    }
                    if (row1 + 32u <= t->rows) *(HVX_UVector *)(j->y + row1) = r1;
                    else {
                        float tail[32] __attribute__((aligned(128)));
                        *(HVX_Vector *)tail = r1;
                        memcpy(j->y + row1, tail, (t->rows - row1) * 4);
                    }
                }
            }
            for (; off < cur_cnt; off++) {
                const uint8_t *wt = chunk + (size_t)off * tile_bytes;
                HVX_Vector total = Q6_Vqf32_vadd_VsfVsf(Q6_V_vzero(), Q6_V_vzero());
                for (unsigned b = 0; b < groups; b++) {
                    const uint8_t *p = compact ? q6_compact_codes(wt,b) : wt + (size_t)b * stride;
                    HVX_Vector sum = dot_block_acc(p, x, xs, sums, b, bits, G, split, mask, 1);
                    const float *scale_ptr = (const float *)(p + 32 * G * bits / 8);
                    HVX_Vector weights = compact ? q6_compact_scale_vector(wt,b) : *(const HVX_Vector *)scale_ptr;
                    total = Q6_Vqf32_vadd_Vqf32Vqf32(total, q6_dot_scaled(sum, weights, xs[b * G / 32]));
                }
                HVX_Vector result = Q6_Vsf_equals_Vqf32(total);
                unsigned row = (cur_tile + off) * 32u;
                if (row + 32 <= t->rows) *(HVX_UVector *)(j->y + row) = result;
                else {
                    float tail[32] __attribute__((aligned(128)));
                    *(HVX_Vector *)tail = result;
                    memcpy(j->y + row, tail, (t->rows - row) * 4);
                }
            }
            cur_tile = next_tile;
            cur_cnt = next_cnt;
            buf ^= 1;
        }
        q6_dma_pause();
        return;
    }
#endif

    for (unsigned tile = j->first; tile < j->last; tile += step) {
        for (unsigned n = 0; n < batch; n++) {
            HVX_Vector total = Q6_Vqf32_vadd_VsfVsf(Q6_V_vzero(), Q6_V_vzero());
            const int8_t *x = j->ctx->quant + n * t->cols;
            const float *xs = j->ctx->scales + n * (t->cols / 32);
            const int16_t *sums = j->ctx->input_sums + n * (t->cols / G);
            const uint8_t *w_tile = w + (size_t)tile * groups * stride;
            unsigned pro_blocks = groups < fetch ? groups : fetch;
            if (pro_blocks) {
                Q6_l2fetch_AP((void *)w_tile, Q6_P_combine_RR(128, Q6_R_combine_RlRl(128, pro_blocks * stride / 128)));
            }
            for (unsigned b = 0; b < groups; b++) {
                const uint8_t *p = compact ? q6_compact_codes(w_tile,b) : w_tile + (size_t)b * stride;
                if (!prefetch) {
                    if (b % 4 == 0 && (b + 8 < groups || (j->ctx->cross_prefetch && tile + 1 < j->last))) {
                        Q6_l2fetch_AP((void *)(p + 8 * stride), Q6_P_combine_RR(128, Q6_R_combine_RlRl(128, 4 * stride / 128)));
                        if (!interleaved) Q6_l2fetch_AP((void *)(s + ((size_t)tile * groups + b + 8) * 32), Q6_P_combine_RR(128, Q6_R_combine_RlRl(128, 4)));
                    }
                } else if (!(b & (fetch - 1)) && (b + ahead < groups || (j->ctx->cross_prefetch && ahead <= groups && tile + 1 < j->last))) {
                    Q6_l2fetch_AP((void *)(p + ahead * stride), Q6_P_combine_RR(128, Q6_R_combine_RlRl(128, fetch * stride / 128)));
                    if (!interleaved) Q6_l2fetch_AP((void *)(s + ((size_t)tile * groups + b + ahead) * 32), Q6_P_combine_RR(128, Q6_R_combine_RlRl(128, fetch)));
                }
                HVX_Vector sum = dot_block_acc(p, x, xs, sums, b, bits, G, split, mask, 0);
                const float *scale_ptr = interleaved ? (const float *)(p + 32 * G * bits / 8) : s + ((size_t)tile * groups + b) * 32;
                HVX_Vector weights = compact ? q6_compact_scale_vector(w_tile,b) : *(const HVX_Vector *)scale_ptr;
                total = Q6_Vqf32_vadd_Vqf32Vqf32(total, q6_dot_scaled(sum, weights, xs[b * G / 32]));
            }
            HVX_Vector result = Q6_Vsf_equals_Vqf32(total);
            unsigned row = tile * 32;
            if (row + 32 <= t->rows) *(HVX_UVector *)(j->y + n * j->ys + row) = result;
            else {
                float tail[32] __attribute__((aligned(128)));
                *(HVX_Vector *)tail = result;
                memcpy(j->y + n * j->ys + row, tail, (t->rows - row) * 4);
            }
        }
    }
}

static __attribute__((noinline)) void dot4_interleaved(q6_dot_job *j) { dot_tiles(j, 4, 32, 1, 0, j->batch, 0, 1, 0); }
static __attribute__((noinline)) void dot4_separate(q6_dot_job *j) { dot_tiles(j, 4, 32, 0, 0, j->batch, 0, 1, 0); }
static __attribute__((noinline)) void dot6_interleaved(q6_dot_job *j) { dot_tiles(j, 6, 16, 1, 0, j->batch, 0, 1, 0); }
static __attribute__((noinline)) void dot6_unsigned(q6_dot_job *j) { dot_tiles(j, 6, 16, 1, 3, j->batch, 0, 1, 0); }
static __attribute__((noinline)) void dot6_unsigned_pf16(q6_dot_job *j) { dot_tiles(j, 6, 16, 1, 3, j->batch, 1, 1, 0); }
static __attribute__((noinline)) void dot6_unsigned_interleave(q6_dot_job *j) { dot_tiles(j, 6, 16, 1, 3, j->batch, 0, 2, 0); }
static __attribute__((noinline)) void dot6_unsigned_pf16_interleave(q6_dot_job *j) { dot_tiles(j, 6, 16, 1, 3, j->batch, 1, 2, 0); }
static __attribute__((noinline)) void dot6_separate(q6_dot_job *j) { dot_tiles(j, 6, 16, 0, 0, j->batch, 0, 1, 0); }
static __attribute__((noinline)) void dot8g16_interleaved(q6_dot_job *j) { dot_tiles(j, 8, 16, 1, 0, j->batch, 0, 1, 0); }
static __attribute__((noinline)) void dot8g16_separate(q6_dot_job *j) { dot_tiles(j, 8, 16, 0, 0, j->batch, 0, 1, 0); }
static __attribute__((noinline)) void dot8g32_interleaved(q6_dot_job *j) { dot_tiles(j, 8, 32, 1, 0, j->batch, 0, 1, 0); }
static __attribute__((noinline)) void dot8g32_separate(q6_dot_job *j) { dot_tiles(j, 8, 32, 0, 0, j->batch, 0, 1, 0); }
static __attribute__((noinline)) void dot4_split(q6_dot_job *j) { dot_tiles(j, 4, 32, 1, 1, j->batch, 0, 1, 0); }
static __attribute__((noinline)) void dot8g16_split(q6_dot_job *j) { dot_tiles(j, 8, 16, 1, 1, j->batch, 0, 1, 0); }
static __attribute__((noinline)) void dot4_gemv(q6_dot_job *j) { dot_tiles(j, 4, 32, 1, 0, 1, 0, 1, 0); }
static __attribute__((noinline)) void dot4_gemv_split(q6_dot_job *j) { dot_tiles(j, 4, 32, 1, 1, 1, 0, 1, 0); }
static __attribute__((noinline)) void dot8g16_gemv(q6_dot_job *j) { dot_tiles(j, 8, 16, 1, 0, 1, 0, 1, 0); }
static __attribute__((noinline)) void dot8g16_gemv_split(q6_dot_job *j) { dot_tiles(j, 8, 16, 1, 1, 1, 0, 1, 0); }
static __attribute__((noinline)) void dot8g16_unsigned(q6_dot_job *j) { dot_tiles(j, 8, 16, 1, 2, j->batch, 0, 1, 0); }
static __attribute__((noinline)) void dot8g16_unsigned_gemv(q6_dot_job *j) { dot_tiles(j, 8, 16, 1, 2, 1, 0, 1, 0); }
static __attribute__((noinline)) void dot8g16_pf16(q6_dot_job *j) { dot_tiles(j, 8, 16, 1, 0, j->batch, 1, 1, 0); }
static __attribute__((noinline)) void dot8g16_split_pf16(q6_dot_job *j) { dot_tiles(j, 8, 16, 1, 1, j->batch, 1, 1, 0); }
static __attribute__((noinline)) void dot8g16_unsigned_pf16(q6_dot_job *j) { dot_tiles(j, 8, 16, 1, 2, j->batch, 1, 1, 0); }
static __attribute__((noinline)) void dot8g16_unsigned_gemv_pf16(q6_dot_job *j) { dot_tiles(j, 8, 16, 1, 2, 1, 1, 1, 0); }

static __attribute__((noinline)) void dot4_compact(q6_dot_job *j){ dot_tiles(j,4,32,1,0,j->batch,0,1,1); }
static __attribute__((noinline)) void dot4_compact_split(q6_dot_job *j){ dot_tiles(j,4,32,1,1,j->batch,0,1,1); }

void q6_dot_worker(void *ptr) {
    q6_dot_job *j = ptr;
    const q6_tensor *t = j->t;
    if (!j->main && !j->ctx->worker_locked) {
        int lock = qurt_hvx_lock(QURT_HVX_MODE_128B);
        if (lock) {
            j->error = lock;
            if (j->sync) worker_pool_synctoken_jobdone(j->sync);
            return;
        }
        j->ctx->worker_locked = 1;
    }
    if (q6_is_compact_q4(t)) {
        if (j->ctx->split_dot) dot4_compact_split(j);
        else dot4_compact(j);
    } else if (t->type == 4) {
        if (t->reserved[4] && j->ctx->specialize_gemv && j->batch == 1) {
            if (j->ctx->split_dot) dot4_gemv_split(j);
            else dot4_gemv(j);
        } else if (t->reserved[4] && j->ctx->split_dot) dot4_split(j);
        else if (t->reserved[4]) dot4_interleaved(j);
        else dot4_separate(j);
    } else if (t->type == 6) {
        if (t->reserved[4] && j->ctx->split_q6) {
            if (j->ctx->head_interleave && t->rows >= 128) {
#if Q6_GEMV_MODE == 2
                if (j->batch == 1) {
                    if (j->ctx->head_prefetch16) dot6_unsigned_pf16(j);
                    else dot6_unsigned(j);
                } else
#endif
                if (j->ctx->head_prefetch16) dot6_unsigned_pf16_interleave(j);
                else dot6_unsigned_interleave(j);
            } else if (j->ctx->head_prefetch16) dot6_unsigned_pf16(j);
            else dot6_unsigned(j);
        } else if (t->reserved[4]) dot6_interleaved(j);
        else dot6_separate(j);
    } else if (t->group == 16) {
        if (t->reserved[4] && j->ctx->unsigned_head) {
            if (j->ctx->head_prefetch16) {
                if (j->ctx->specialize_gemv && j->batch == 1) dot8g16_unsigned_gemv_pf16(j);
                else dot8g16_unsigned_pf16(j);
            } else if (j->ctx->specialize_gemv && j->batch == 1) dot8g16_unsigned_gemv(j);
            else dot8g16_unsigned(j);
        } else if (t->reserved[4] && j->ctx->head_prefetch16) {
            if (j->ctx->split_dot) dot8g16_split_pf16(j);
            else dot8g16_pf16(j);
        } else if (t->reserved[4] && j->ctx->specialize_gemv && j->batch == 1) {
            if (j->ctx->split_dot) dot8g16_gemv_split(j);
            else dot8g16_gemv(j);
        } else if (t->reserved[4] && j->ctx->split_dot) dot8g16_split(j);
        else if (t->reserved[4]) dot8g16_interleaved(j);
        else dot8g16_separate(j);
    } else {
        if (t->reserved[4]) dot8g32_interleaved(j);
        else dot8g32_separate(j);
    }
    if (!j->main && !j->ctx->retain_hvx && !j->ctx->spin_active) {
        qurt_hvx_unlock();
        j->ctx->worker_locked = 0;
    }
    if (j->sync) worker_pool_synctoken_jobdone(j->sync);
}
