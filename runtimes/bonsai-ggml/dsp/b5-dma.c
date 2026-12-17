/* Dedicated -O2 -fno-lto compilation unit for double-buffered VTCM DMA B5
 * GEMV and fused B5 LM-head + ARGMAX_ADD on QCS6490 (Hexagon v68).
 */
#include <hexagon_protos.h>
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#include "b5-dma.h"
#include "bonsai-int16.h"
#include "../include/bonsai-layout.h"

typedef struct {
    volatile uint32_t word[32];
} __attribute__((aligned(128))) b5_q6_dma_desc;

static inline unsigned b5_dma_pause(void) {
    unsigned status;
    __asm__ volatile("%0 = dmpause" : "=r"(status) : : "memory");
    return status & 3u;
}

static inline void b5_dma_start(b5_q6_dma_desc *desc, void *dst, const void *src, unsigned size) {
    desc->word[0] = 0;
    /* bit 30 = 0 (unordered 1D DMA); bit 29: bypass L2 allocation on immutable weights (never dst_bypass on VTCM). */
    desc->word[1] = size | (1u << 29);
    desc->word[2] = (uint32_t)(uintptr_t)src;
    desc->word[3] = (uint32_t)(uintptr_t)dst;
    __asm__ volatile("release(%0):at\n dmstart(%0)" : : "r"(desc) : "memory");
}

static inline unsigned b5_dma_wait(const b5_q6_dma_desc *desc) {
    unsigned status;
    do {
        __asm__ volatile("%0 = dmpoll" : "=r"(status) : : "memory");
    } while ((status & 3u) == 1u);
    __asm__ volatile("barrier" : : : "memory");
    return (status & 3u) || !(desc->word[1] & (1u << 31));
}

static inline HVX_Vector b5_splat_float(float f) {
    uint32_t bits;
    memcpy(&bits, &f, 4);
    return Q6_V_vsplat_R(bits);
}

static inline HVX_Vector b5_int_to_float(HVX_Vector v) {
    const HVX_Vector biased = Q6_Vsf_equals_Vqf32(Q6_V_vor_VV(Q6_Vw_vasl_VwR(v, 15), Q6_V_vsplat_R(142)));
    return Q6_V_vand_VV(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(biased, b5_splat_float(1.0f / 256.0f))), Q6_V_vsplat_R(-2));
}

#define B5_TILE_DOT_BODY(B5_DMA_LOAD, FN_PREFETCH) do {                                           \
    const HVX_Vector zero = Q6_V_vzero(), factor = Q6_Vb_vsplat_R(57);                            \
    const HVX_Vector qzero = Q6_Vqf32_vadd_VsfVsf(zero, zero);                                    \
    HVX_Vector t0 = qzero, t1 = qzero, t2 = qzero, t3 = qzero;                                    \
    for (unsigned b = 0; b < blocks; ++b) {                                                       \
        const uint8_t *weights = wt + (size_t)b * BONSAI_B5_TILE;                                 \
        FN_PREFETCH                                                                               \
        HVX_Vector sum0a = zero, sum0b = zero, sum1a = zero, sum1b = zero;                        \
        _Pragma("clang loop unroll(disable)")                                                     \
        for (unsigned g = 0; g < 26u; g += 2u) {                                                  \
            const HVX_Vector *cp0 = (const HVX_Vector *)(weights + g * 128u);                     \
            const HVX_Vector *cp1 = (const HVX_Vector *)(weights + (g + 1u) * 128u);              \
            const HVX_Vector code0 = B5_DMA_LOAD(cp0);                                            \
            const HVX_Vector code1 = B5_DMA_LOAD(cp1);                                            \
            const HVX_Vector table0 = tables[b * 26u + g];                                        \
            const HVX_Vector table1 = tables[b * 26u + g + 1u];                                   \
                                                                                                  \
            const HVX_VectorPair p0 = Q6_Wuh_vmpy_VubVub(code0, factor);                          \
            const HVX_Vector hi0 = Q6_Vub_vlsr_VubR(Q6_Vb_vshuffo_VbVb(Q6_V_hi_W(p0), Q6_V_lo_W(p0)), 1); \
            const HVX_Vector lo0 = Q6_Vb_vsub_VbVb(code0, Q6_Vb_vadd_VbVb(hi0, Q6_Vh_vasl_VhR(hi0, 3))); \
            const HVX_VectorPair a0 = Q6_Wh_vlut16_VbVhR_nomatch(lo0, table0, 2);                 \
            HVX_VectorPair c0 = Q6_Wh_vlut16_VbVhR(hi0, table0, 0);                               \
            c0 = Q6_Wh_vlut16or_WhVbVhR(c0, hi0, table0, 1);                                      \
            sum0a = Q6_Vh_vadd_VhVh(sum0a, Q6_Vh_vadd_VhVh(Q6_V_lo_W(a0), Q6_V_lo_W(c0)));        \
            sum1a = Q6_Vh_vadd_VhVh(sum1a, Q6_Vh_vadd_VhVh(Q6_V_hi_W(a0), Q6_V_hi_W(c0)));        \
                                                                                                  \
            const HVX_VectorPair p1 = Q6_Wuh_vmpy_VubVub(code1, factor);                          \
            const HVX_Vector hi1 = Q6_Vub_vlsr_VubR(Q6_Vb_vshuffo_VbVb(Q6_V_hi_W(p1), Q6_V_lo_W(p1)), 1); \
            const HVX_Vector lo1 = Q6_Vb_vsub_VbVb(code1, Q6_Vb_vadd_VbVb(hi1, Q6_Vh_vasl_VhR(hi1, 3))); \
            const HVX_VectorPair a1 = Q6_Wh_vlut16_VbVhR_nomatch(lo1, table1, 2);                 \
            HVX_VectorPair c1 = Q6_Wh_vlut16_VbVhR(hi1, table1, 0);                               \
            c1 = Q6_Wh_vlut16or_WhVbVhR(c1, hi1, table1, 1);                                      \
            sum0b = Q6_Vh_vadd_VhVh(sum0b, Q6_Vh_vadd_VhVh(Q6_V_lo_W(a1), Q6_V_lo_W(c1)));        \
            sum1b = Q6_Vh_vadd_VhVh(sum1b, Q6_Vh_vadd_VhVh(Q6_V_hi_W(a1), Q6_V_hi_W(c1)));        \
        }                                                                                         \
        const HVX_Vector sum0 = Q6_Vh_vadd_VhVh(sum0a, sum0b);                                    \
        const HVX_Vector sum1 = Q6_Vh_vadd_VhVh(sum1a, sum1b);                                    \
        const HVX_Vector one = Q6_Vh_vsplat_R(0x3c00);                                            \
        const HVX_Vector *sp0 = (const HVX_Vector *)(weights + BONSAI_B5_CODES);                  \
        const HVX_Vector *sp1 = (const HVX_Vector *)(weights + BONSAI_B5_CODES + 128u);           \
        const HVX_VectorPair s0 = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(B5_DMA_LOAD(sp0)), one);   \
        const HVX_VectorPair s1 = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(B5_DMA_LOAD(sp1)), one);   \
        const HVX_Vector scales[4] = {Q6_V_lo_W(s0), Q6_V_hi_W(s0), Q6_V_lo_W(s1), Q6_V_hi_W(s1)};\
        const HVX_Vector act_sf = b5_splat_float(act_scales[b]);                                  \
        const HVX_Vector d0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(scales[0]), act_sf)); \
        const HVX_Vector d1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(scales[1]), act_sf)); \
        const HVX_Vector d2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(scales[2]), act_sf)); \
        const HVX_Vector d3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(scales[3]), act_sf)); \
        if (packed_int16) {                                                                       \
            const HVX_VectorPair f0 = bonsai_int16_float_pair(sum0), f1 = bonsai_int16_float_pair(sum1); \
            t0 = Q6_Vqf32_vadd_Vqf32Vqf32(t0, Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(f0), d0));           \
            t1 = Q6_Vqf32_vadd_Vqf32Vqf32(t1, Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(f0), d1));           \
            t2 = Q6_Vqf32_vadd_Vqf32Vqf32(t2, Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(f1), d2));           \
            t3 = Q6_Vqf32_vadd_Vqf32Vqf32(t3, Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(f1), d3));           \
        } else {                                                                                  \
            const HVX_VectorPair i0 = Q6_Ww_vunpack_Vh(sum0), i1 = Q6_Ww_vunpack_Vh(sum1);        \
            t0 = Q6_Vqf32_vadd_Vqf32Vqf32(t0, Q6_Vqf32_vmpy_VsfVsf(b5_int_to_float(Q6_V_lo_W(i0)), d0)); \
            t1 = Q6_Vqf32_vadd_Vqf32Vqf32(t1, Q6_Vqf32_vmpy_VsfVsf(b5_int_to_float(Q6_V_hi_W(i0)), d1)); \
            t2 = Q6_Vqf32_vadd_Vqf32Vqf32(t2, Q6_Vqf32_vmpy_VsfVsf(b5_int_to_float(Q6_V_lo_W(i1)), d2)); \
            t3 = Q6_Vqf32_vadd_Vqf32Vqf32(t3, Q6_Vqf32_vmpy_VsfVsf(b5_int_to_float(Q6_V_hi_W(i1)), d3)); \
        }                                                                                         \
    }                                                                                             \
    total[0] = t0;                                                                                \
    total[1] = t1;                                                                                \
    total[2] = t2;                                                                                \
    total[3] = t3;                                                                                \
} while (0)

#define B5_LOAD_VTCM(p) (*(p))
#define B5_LOAD_NT(p) (__builtin_nontemporal_load(p))
#define B5_NT_PREFETCH                                                                            \
    do {                                                                                          \
        const unsigned trigger = (is_first_tile && b < 4u) ? (b == 2u) : ((b & 3u) == 0u);        \
        if (trigger) {                                                                            \
            const unsigned lead = (is_first_tile && b == 2u) ? 2u : 4u;                           \
            const unsigned remaining = tiles_rem * blocks - b;                                    \
            if (remaining > lead) {                                                               \
                const unsigned rem_after = remaining - lead;                                      \
                const unsigned count = rem_after > 4u ? 4u : rem_after;                           \
                Q6_l2fetch_AP((void *)(weights + (size_t)lead * BONSAI_B5_TILE),                  \
                              Q6_P_combine_RR(128, Q6_R_combine_RlRl(128, count * 28u)));         \
            }                                                                                     \
        }                                                                                         \
    } while (0);

/* Out-of-line specializations keep b5_argmax_impl's state out of the inner HVX register file. */
static __attribute__((noinline)) void b5_tile_dot_vtcm(
    const uint8_t *wt, const HVX_Vector *tables, const float *act_scales,
    uint32_t blocks, unsigned packed_int16, HVX_Vector total[4]
) {
    B5_TILE_DOT_BODY(B5_LOAD_VTCM, /* no prefetch inside VTCM */);
}

static __attribute__((noinline)) void b5_tile_dot_nt(
    const uint8_t *wt, const HVX_Vector *tables, const float *act_scales,
    uint32_t blocks, uint32_t tiles_rem, unsigned is_first_tile, unsigned packed_int16, HVX_Vector total[4]
) {
    B5_TILE_DOT_BODY(B5_LOAD_NT, B5_NT_PREFETCH);
}

#undef B5_NT_PREFETCH
#undef B5_LOAD_NT
#undef B5_LOAD_VTCM
#undef B5_TILE_DOT_BODY

static inline void b5_store_tile_out(float *out, unsigned rows, unsigned tile, const HVX_Vector total[4]) {
    for (unsigned q = 0; q < 4u; ++q) {
        const unsigned row = tile * 128u + q * 32u;
        if (row >= rows) break;
        const HVX_Vector value = Q6_Vsf_equals_Vqf32(total[q]);
        if (row + 32u <= rows) {
            *(HVX_UVector *)(out + row) = value;
        } else {
            float tail_buf[32] __attribute__((aligned(128)));
            *(HVX_Vector *)tail_buf = value;
            memcpy(out + row, tail_buf, (size_t)(rows - row) * 4u);
        }
    }
}

void bonsai_b5_dma_worker(unsigned nth, unsigned ith, void *data) {
    struct b5_dma_job *j = data;
    const unsigned tiles = (j->rows + 127u) / 128u;
    const unsigned first = tiles * ith / nth, last = tiles * (ith + 1u) / nth;
    if (first >= last) return;

    const size_t tile_bytes = (size_t)j->blocks * BONSAI_B5_TILE;
    if (last - first == 1u) {
        HVX_Vector total[4];
        b5_tile_dot_nt(j->weights + (size_t)first * tile_bytes, j->tables, j->scales, j->blocks, 1u, 0u, j->packed_int16, total);
        b5_store_tile_out(j->out, j->rows, first, total);
        return;
    }

    const unsigned step = j->dma_tiles ? j->dma_tiles : 1u;
    uint8_t *slots[2];
    slots[0] = j->vtcm_slots + (size_t)(ith * 2u) * j->slot_bytes;
    slots[1] = slots[0] + j->slot_bytes;
    b5_q6_dma_desc desc = {{0}};
    b5_dma_pause();
    unsigned buf = 0u;
    /* Start only 1 tile on the initial DMA so tile `first` NT compute and tile `first+1` DMA overlap cleanly. */
    b5_dma_start(&desc, slots[0], j->weights + (size_t)(first + 1u) * tile_bytes, (unsigned)tile_bytes);

    {
        HVX_Vector total0[4];
        b5_tile_dot_nt(j->weights + (size_t)first * tile_bytes, j->tables, j->scales, j->blocks, 1u, 0u, j->packed_int16, total0);
        b5_store_tile_out(j->out, j->rows, first, total0);
    }

    for (unsigned base_tile = first + 1u; base_tile < last; ) {
        const unsigned cur_tiles = (base_tile == first + 1u) ? 1u : ((last - base_tile < step) ? (last - base_tile) : step);
        if (b5_dma_wait(&desc)) {
            __atomic_store_n(&j->error, 1, __ATOMIC_RELEASE);
            break;
        }
        const unsigned next_base = base_tile + cur_tiles;
        if (next_base < last) {
            const unsigned next_tiles = (last - next_base < step) ? (last - next_base) : step;
            b5_dma_start(&desc, slots[buf ^ 1u], j->weights + (size_t)next_base * tile_bytes, (unsigned)(next_tiles * tile_bytes));
        }
        for (unsigned sub = 0u; sub < cur_tiles; ++sub) {
            const unsigned tile = base_tile + sub;
            HVX_Vector total[4];
            b5_tile_dot_vtcm(slots[buf] + (size_t)sub * tile_bytes, j->tables, j->scales, j->blocks, j->packed_int16, total);
            b5_store_tile_out(j->out, j->rows, tile, total);
        }
        buf ^= 1u;
        base_tile = next_base;
    }
    b5_dma_pause();
}

static inline uint32_t b5_ordered_float(float f) {
    uint32_t bits;
    memcpy(&bits, &f, 4);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return 0u;
    if ((bits & 0x7fffffffu) == 0u) bits = 0u;
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

static inline float b5_scalar_add(float x, float b) {
    uint32_t xa, xb;
    memcpy(&xa, &x, 4);
    memcpy(&xb, &b, 4);
    const uint32_t bits = Q6_R_vextract_VR(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(Q6_V_vsplat_R(xa), Q6_V_vsplat_R(xb))), 0);
    float res;
    memcpy(&res, &bits, 4);
    return res;
}

static inline void b5_prefetch_bias(const float *bias, unsigned tile_idx, unsigned last_tile, unsigned total_rows) {
    const unsigned start_row = tile_idx * 128u;
    if (tile_idx >= last_tile || start_row >= total_rows) return;
    const unsigned max_rows = (last_tile - tile_idx) * 128u;
    unsigned rem_rows = total_rows - start_row;
    if (rem_rows > max_rows) rem_rows = max_rows;
    if (rem_rows > 512u) rem_rows = 512u;
    const unsigned lines = (rem_rows + 31u) >> 5;
    if (lines > 0u) {
        Q6_l2fetch_AP((void *)(bias + start_row), Q6_P_combine_RR(128, Q6_R_combine_RlRl(128, lines)));
    }
}

static __attribute__((noinline)) void b5_argmax_update_tile(
    const HVX_Vector total[4],
    const float *bias,
    unsigned tile,
    unsigned rows,
    int bias_aligned,
    HVX_Vector *best_io,
    HVX_Vector *ids_io,
    uint32_t *tail_val_io,
    uint32_t *tail_idx_io
) {
    static const uint32_t lane_tbl[32] __attribute__((aligned(128))) = {
        0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
    };
    const HVX_Vector lane_v = *(const HVX_Vector *)lane_tbl;
    const HVX_Vector zero = Q6_V_vzero();
    const HVX_Vector sign = Q6_V_vsplat_R(0x80000000u);
    const HVX_Vector abs_mask = Q6_V_vsplat_R(0x7fffffffu);
    const HVX_Vector nan_thresh = Q6_V_vsplat_R(0x7f800000u);

    HVX_Vector best = *best_io, ids = *ids_io;
    uint32_t tail_val = *tail_val_io, tail_idx = *tail_idx_io;

    for (unsigned q = 0; q < 4u; ++q) {
        const unsigned row = tile * 128u + q * 32u;
        if (row >= rows) break;
        const HVX_Vector val = Q6_Vsf_equals_Vqf32(total[q]);
        if (row + 32u <= rows) {
            const HVX_Vector bv = bias_aligned
                ? __builtin_nontemporal_load((const HVX_Vector *)(bias + row))
                : *(const HVX_UVector *)(bias + row);
            HVX_Vector bits = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(val, bv));
            const HVX_Vector a = Q6_V_vand_VV(bits, abs_mask);
            bits = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(a, zero), zero, bits);
            HVX_Vector order = Q6_V_vxor_VV(bits, Q6_V_vor_VV(Q6_Vw_vasr_VwR(bits, 31), sign));
            order = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VuwVuw(a, nan_thresh), zero, order);
            const HVX_VectorPred update = Q6_Q_vcmp_gt_VuwVuw(order, best);
            best = Q6_V_vmux_QVV(update, order, best);
            ids = Q6_V_vmux_QVV(update, Q6_Vw_vadd_VwVw(lane_v, Q6_V_vsplat_R((int)row)), ids);
        } else {
            float tail[32] __attribute__((aligned(128)));
            *(HVX_Vector *)tail = val;
            const unsigned n_tail = rows - row;
            for (unsigned k = 0; k < n_tail; ++k) {
                const uint32_t v = b5_ordered_float(b5_scalar_add(tail[k], bias[row + k]));
                if (v > tail_val || (v == tail_val && (row + k) < tail_idx)) {
                    tail_val = v;
                    tail_idx = row + k;
                }
            }
        }
    }
    *best_io = best;
    *ids_io = ids;
    *tail_val_io = tail_val;
    *tail_idx_io = tail_idx;
}

static inline __attribute__((always_inline)) void b5_argmax_impl(unsigned nth, unsigned ith, struct b5_dma_job *j, int use_dma) {
    j->best[ith] = 0u;
    j->index[ith] = j->rows;
    const unsigned tiles = (j->rows + 127u) / 128u;
    const unsigned first = tiles * ith / nth, last = tiles * (ith + 1u) / nth;
    if (first >= last || first * 128u >= j->rows) return;

    HVX_Vector best = Q6_V_vzero(), ids = Q6_V_vsplat_R(-1);
    uint32_t tail_val = 0u, tail_idx = j->rows;
    const int bias_aligned = (((uintptr_t)j->bias) & 127u) == 0u;
    const size_t tile_bytes = (size_t)j->blocks * BONSAI_B5_TILE;
    const unsigned step = (use_dma && j->dma_tiles) ? j->dma_tiles : 1u;

    if (use_dma && (last - first >= 2u)) {
        uint8_t *slots[2];
        slots[0] = j->vtcm_slots + (size_t)(ith * 2u) * j->slot_bytes;
        slots[1] = slots[0] + j->slot_bytes;
        b5_q6_dma_desc desc = {{0}};
        b5_dma_pause();
        b5_dma_start(&desc, slots[0], j->weights + (size_t)(first + 1u) * tile_bytes, (unsigned)tile_bytes);
        b5_prefetch_bias(j->bias, first, last, j->rows);

        {
            HVX_Vector total0[4];
            b5_tile_dot_nt(j->weights + (size_t)first * tile_bytes, j->tables, j->scales, j->blocks, 1u, 0u, j->packed_int16, total0);
            b5_argmax_update_tile(total0, j->bias, first, j->rows, bias_aligned, &best, &ids, &tail_val, &tail_idx);
        }

        unsigned buf = 0u;
        for (unsigned base_tile = first + 1u; base_tile < last; ) {
            const unsigned cur_tiles = (base_tile == first + 1u) ? 1u : ((last - base_tile < step) ? (last - base_tile) : step);
            if (b5_dma_wait(&desc)) {
                __atomic_store_n(&j->error, 1, __ATOMIC_RELEASE);
                break;
            }
            const unsigned next_base = base_tile + cur_tiles;
            if (next_base < last) {
                const unsigned next_tiles = (last - next_base < step) ? (last - next_base) : step;
                b5_dma_start(&desc, slots[buf ^ 1u], j->weights + (size_t)next_base * tile_bytes, (unsigned)(next_tiles * tile_bytes));
            }
            for (unsigned sub = 0u; sub < cur_tiles; ++sub) {
                const unsigned tile = base_tile + sub;
                if (((tile - first) & 3u) == 0u && tile + 4u < last) {
                    b5_prefetch_bias(j->bias, tile + 4u, last, j->rows);
                }
                HVX_Vector total[4];
                b5_tile_dot_vtcm(slots[buf] + (size_t)sub * tile_bytes, j->tables, j->scales, j->blocks, j->packed_int16, total);
                b5_argmax_update_tile(total, j->bias, tile, j->rows, bias_aligned, &best, &ids, &tail_val, &tail_idx);
            }
            buf ^= 1u;
            base_tile = next_base;
        }
        b5_dma_pause();
    } else {
        const unsigned remaining = (last - first) * j->blocks;
        const unsigned count = remaining > 4u ? 4u : remaining;
        Q6_l2fetch_AP((void *)(j->weights + (size_t)first * tile_bytes),
                      Q6_P_combine_RR(128, Q6_R_combine_RlRl(128, count * 28u)));
        for (unsigned tile = first; tile < last; ++tile) {
            HVX_Vector total[4];
            b5_tile_dot_nt(j->weights + (size_t)tile * tile_bytes, j->tables, j->scales, j->blocks, last - tile, tile == first, j->packed_int16, total);
            /* Prefetch bias AFTER weights l2fetch is issued inside b5_tile_dot_nt so weight streaming isn't cancelled. */
            if (((tile - first) & 3u) == 0u) {
                b5_prefetch_bias(j->bias, tile, last, j->rows);
            }
            b5_argmax_update_tile(total, j->bias, tile, j->rows, bias_aligned, &best, &ids, &tail_val, &tail_idx);
        }
    }

    HVX_Vector global = best;
    for (unsigned s = 4u; s < 128u; s <<= 1) {
        const HVX_Vector other = Q6_V_vror_VR(global, s);
        global = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VuwVuw(other, global), other, global);
    }
    ids = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(best, global), ids, Q6_V_vsplat_R(-1));
    ids = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(ids, Q6_V_vsplat_R(-1)), Q6_V_vsplat_R((int)j->rows), ids);
    for (unsigned s = 4u; s < 128u; s <<= 1) ids = Q6_Vw_vmin_VwVw(ids, Q6_V_vror_VR(ids, s));
    uint32_t best_val = Q6_R_vextract_VR(global, 0);
    uint32_t best_idx = Q6_R_vextract_VR(ids, 0);
    if (tail_val > best_val || (tail_val == best_val && tail_idx < best_idx)) {
        best_val = tail_val;
        best_idx = tail_idx;
    }
    if (!best_val) best_idx = first * 128u;
    j->best[ith] = best_val;
    j->index[ith] = best_idx;
}

void bonsai_b5_argmax_dma_worker(unsigned nth, unsigned ith, void *data) {
    b5_argmax_impl(nth, ith, (struct b5_dma_job *)data, 1);
}

void bonsai_b5_argmax_stream_worker(unsigned nth, unsigned ith, void *data) {
    b5_argmax_impl(nth, ith, (struct b5_dma_job *)data, 0);
}
