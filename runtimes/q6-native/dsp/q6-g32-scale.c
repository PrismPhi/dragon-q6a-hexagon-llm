/* Dedicated -O2 -fno-lto compilation unit for HMX G32 weight packing and rescaling.
 * Specializes constant batch=32 with 8-token accumulator unrolling (h0..h7) and
 * contiguous transposed scales (scales_t[group][token]) so Hexagon Clang emits
 * a hardware loop0 with zero HVX register spills while halving ws loads. */
#include "q6-hvx.h"
#include "q6-vector.h"
#include <qurt.h>

/* The IEEE half table is reversible to the input of the existing panel
 * packer, including negative zero and half subnormals. Apply the same
 * exponent shift and QFloat conversion to that reconstructed F32 value. */
static inline __attribute__((always_inline)) HVX_Vector panel_weight_hf(HVX_Vector ws) {
    const HVX_Vector zero = Q6_V_vzero();
    HVX_Vector magnitude = Q6_V_vand_VV(ws, Q6_V_vsplat_R(0x7fffffffu));
    HVX_Vector shifted = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(magnitude, zero), ws,
                                        Q6_Vw_vadd_VwVw(ws, Q6_V_vsplat_R(10 << 23)));
    HVX_Vector qws = Q6_Vqf32_vadd_VsfVsf(shifted, zero);
    return Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(qws, qws));
}

static inline __attribute__((always_inline)) void unpack_panel_codes(
    const uint8_t *restrict source,uint8_t *restrict dest) {
    const HVX_Vector mask=Q6_Vb_vsplat_R(15), offset=Q6_Vb_vsplat_R(8);
    #pragma unroll
    for(unsigned k=0;k<4;k++){
        HVX_Vector q=*(const HVX_Vector*)(source+k*128u);
        *(HVX_Vector*)(dest+k*128u)=Q6_Vb_vsub_VbVb(Q6_V_vand_VV(q,mask),offset);
        *(HVX_Vector*)(dest+(k+4u)*128u)=Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(q,4),offset);
    }
}

/* The loader checked all lanes of the tensor for an exact binary16
 * representation, a zero or normal exponent, and no overflow on +10. */
static inline __attribute__((always_inline)) HVX_Vector bounded_scale_f32(HVX_Vector bits) {
    HVX_Vector mag=Q6_V_vand_VV(bits,Q6_V_vsplat_R(0x7fff));
    HVX_Vector norm=Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwR(mag,13),Q6_V_vsplat_R(0x38000000));
    HVX_Vector sign=Q6_V_vand_VV(Q6_Vw_vasl_VwR(bits,16),Q6_V_vsplat_R(0x80000000u));
    return Q6_V_vor_VV(sign,Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(mag,Q6_V_vzero()),Q6_V_vzero(),norm));
}

static inline __attribute__((always_inline)) HVX_VectorPair bounded_panel_scales(
    const uint8_t *pair,int use_half) {
    HVX_Vector raw=*(const HVX_Vector*)(pair+1024u);
    if(use_half){
        HVX_Vector mag=Q6_V_vand_VV(raw,Q6_Vh_vsplat_R(0x7fff));
        HVX_Vector shifted=Q6_Vh_vadd_VhVh(raw,Q6_Vh_vsplat_R(0x2800));
        /* The established v68 SF + positive zero and QFloat-to-HF operations
         * produce positive zero for either input sign. Keep the raw sign in
         * the shared table and in the F32 path. */
        HVX_Vector scales=Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VhVh(mag,Q6_V_vzero()),Q6_V_vzero(),shifted);
        return Q6_W_vshuff_VVR(scales,scales,-2);
    }
    HVX_VectorPair wide=Q6_Wuw_vunpack_Vuh(raw);
    return Q6_W_vcombine_VV(bounded_scale_f32(Q6_V_hi_W(wide)),bounded_scale_f32(Q6_V_lo_W(wide)));
}

static inline __attribute__((always_inline)) void pack_bounded_panel_range(
    const q6_pack_job *job,HVX_Vector *restrict scales,int use_half) {
    const unsigned parts=job->parts;
    unsigned tile=job->first/parts,b=job->first%parts;
    for(;tile*parts<job->last;tile++,b=0){
        unsigned end=job->last-tile*parts;
        if(end>parts)end=parts;
        size_t block=(size_t)(job->tile+tile)*job->groups+job->start+b;
        const uint8_t *pair=q6_compact_codes(job->codes,block&~(size_t)1u);
        size_t slot=(size_t)tile*parts+b;
        uint8_t *dest=job->w+slot*1024u;
        HVX_Vector *ws=scales+slot;
        if(block&1u){
            unpack_panel_codes(pair+512u,dest);
            *ws++=Q6_V_hi_W(bounded_panel_scales(pair,use_half));
            b++;block++;pair+=1152u;dest+=1024u;
        }
        for(;b+1u<end;b+=2u,block+=2u,pair+=1152u,dest+=2048u,ws+=2){
            if(!(block&2u)&&b+8u<end){
                unsigned lines=b+11u<end?18u:9u;
                Q6_l2fetch_AP((void*)(pair+4u*1152u),Q6_P_combine_RR(128,Q6_R_combine_RlRl(128,lines)));
            }
            HVX_VectorPair scale_pair=bounded_panel_scales(pair,use_half);
            unpack_panel_codes(pair,dest);
            unpack_panel_codes(pair+512u,dest+1024u);
            ws[0]=Q6_V_lo_W(scale_pair);
            ws[1]=Q6_V_hi_W(scale_pair);
        }
        if(b<end){
            unpack_panel_codes(pair,dest);
            *ws=Q6_V_lo_W(bounded_panel_scales(pair,use_half));
        }
    }
}

static inline __attribute__((always_inline)) void pack_compact_panel_range(
    const q6_pack_job *job, HVX_Vector *restrict scales, int use_half) {
    const HVX_Vector mask = Q6_Vb_vsplat_R(15), shift = Q6_Vb_vsplat_R(8);
    const unsigned parts = job->parts;
    unsigned tile = job->first / parts;
    unsigned b = job->first % parts;
    for (; tile * parts < job->last; tile++, b = 0) {
        unsigned end = job->last - tile * parts;
        if (end > parts) end = parts;
        size_t first = (size_t)(job->tile + tile) * job->groups + job->start;
        for (; b < end; b++) {
            size_t block = first + b;
            if ((b & 3u) == 0 && b + 8u < end) {
                size_t first_pair = (block + 8u) & ~(size_t)1u;
                const uint8_t *ahead = q6_compact_codes(job->codes, first_pair);
                unsigned rows = b + 11u < end ? 18u : 9u;
                Q6_l2fetch_AP((void *)ahead, Q6_P_combine_RR(128, Q6_R_combine_RlRl(128, rows)));
            }
            const uint8_t *codes = q6_compact_codes(job->codes, block);
            const size_t slot = (size_t)tile * parts + b;
            uint8_t *w = job->w + slot * 1024u;
            #pragma unroll
            for (unsigned k = 0; k < 4; k++) {
                HVX_Vector bytes = *(const HVX_Vector *)(codes + k * 128u);
                *(HVX_Vector *)(w + k * 128u) = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(bytes, mask), shift);
                *(HVX_Vector *)(w + (k + 4u) * 128u) = Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(bytes, 4), shift);
            }
            HVX_Vector ws = q6_compact_scale_vector(job->codes, block);
            scales[slot] = use_half ? panel_weight_hf(ws) : ws;
        }
    }
}

static __attribute__((noinline)) void pack_panel_range_hf(
    const uint8_t *restrict codes, uint8_t *restrict w, HVX_Vector *restrict scales,
    unsigned tile, unsigned groups, unsigned start, unsigned parts, unsigned stride,
    unsigned begin_work, unsigned end_work) {
    const HVX_Vector mask = Q6_Vb_vsplat_R(15), shift = Q6_Vb_vsplat_R(8);
    unsigned n = begin_work / parts, b = begin_work % parts;
    for (; n * parts < end_work; n++, b = 0) {
        unsigned end = parts;
        if ((n + 1u) * parts > end_work) end = end_work - n * parts;
        const uint8_t *src = codes + ((size_t)(tile + n) * groups + start + b) * stride;
        uint8_t *dest = w + ((size_t)n * parts + b) * 1024u;
        HVX_Vector *sc_dst = scales + (size_t)n * parts + b;
        while (b < end) {
            unsigned step = end - b < 4u ? end - b : 4u;
            if (b + 8u < parts) {
                unsigned rows = parts - (b + 8u);
                if (rows > 4u) rows = 4u;
                Q6_l2fetch_AP((void *)(src + 8u * stride), Q6_P_combine_RR(stride, Q6_R_combine_RlRl(640, rows)));
            }
            #pragma nounroll
            for (unsigned bi = 0; bi < step; bi++) {
                #pragma unroll
                for (unsigned k = 0; k < 4u; k++) {
                    HVX_Vector q = *(const HVX_Vector *)(src + k * 128u);
                    *(HVX_Vector *)(dest + k * 128u) = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(q, mask), shift);
                    *(HVX_Vector *)(dest + (k + 4u) * 128u) = Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(q, 4), shift);
                }
                HVX_Vector ws = *(const HVX_Vector *)(src + 512u);
                *sc_dst++ = panel_weight_hf(ws);
                src += stride;
                dest += 1024u;
            }
            b += step;
        }
    }
}

static __attribute__((noinline)) void pack_panel_range_sf(
    const uint8_t *restrict codes, uint8_t *restrict w, HVX_Vector *restrict scales,
    unsigned tile, unsigned groups, unsigned start, unsigned parts, unsigned stride,
    unsigned begin_work, unsigned end_work) {
    const HVX_Vector mask = Q6_Vb_vsplat_R(15), shift = Q6_Vb_vsplat_R(8);
    unsigned n = begin_work / parts, b = begin_work % parts;
    for (; n * parts < end_work; n++, b = 0) {
        unsigned end = parts;
        if ((n + 1u) * parts > end_work) end = end_work - n * parts;
        const uint8_t *src = codes + ((size_t)(tile + n) * groups + start + b) * stride;
        uint8_t *dest = w + ((size_t)n * parts + b) * 1024u;
        HVX_Vector *sc_dst = scales + (size_t)n * parts + b;
        while (b < end) {
            unsigned step = end - b < 4u ? end - b : 4u;
            if (b + 8u < parts) {
                unsigned rows = parts - (b + 8u);
                if (rows > 4u) rows = 4u;
                Q6_l2fetch_AP((void *)(src + 8u * stride), Q6_P_combine_RR(stride, Q6_R_combine_RlRl(640, rows)));
            }
            #pragma nounroll
            for (unsigned bi = 0; bi < step; bi++) {
                #pragma unroll
                for (unsigned k = 0; k < 4u; k++) {
                    HVX_Vector q = *(const HVX_Vector *)(src + k * 128u);
                    *(HVX_Vector *)(dest + k * 128u) = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(q, mask), shift);
                    *(HVX_Vector *)(dest + (k + 4u) * 128u) = Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(q, 4), shift);
                }
                *sc_dst++ = *(const HVX_Vector *)(src + 512u);
                src += stride;
                dest += 1024u;
            }
            b += step;
        }
    }
}

void q6_pack_panel_worker(void *argument) {
    q6_panel_pack_job *job = argument;
    q6_pack_job *j = &job->base;
    q6_hvx *c = j->c;
    if (!j->main && !c->worker_locked) {
        j->error = qurt_hvx_lock(QURT_HVX_MODE_128B);
        if (j->error) {
            if (j->sync) worker_pool_synctoken_jobdone(j->sync);
            return;
        }
        c->worker_locked = 1;
    }
    if (job->compact_normal) {
        if (job->pack_hf) pack_bounded_panel_range(j, job->scales, 1);
        else pack_bounded_panel_range(j, job->scales, 0);
    } else if (j->stride == 512u + 32u * sizeof(uint16_t)) {
        if (job->pack_hf) pack_compact_panel_range(j, job->scales, 1);
        else pack_compact_panel_range(j, job->scales, 0);
    } else if (job->pack_hf) {
        pack_panel_range_hf(j->codes, j->w, job->scales, j->tile, j->groups, j->start, j->parts, j->stride,
                            j->first, j->last);
    } else {
        pack_panel_range_sf(j->codes, j->w, job->scales, j->tile, j->groups, j->start, j->parts, j->stride,
                            j->first, j->last);
    }
    if (!j->main && !c->retain_hvx && !c->spin_active) {
        qurt_hvx_unlock();
        c->worker_locked = 0;
    }
    if (j->sync) worker_pool_synctoken_jobdone(j->sync);
}

static __attribute__((noinline)) void scale_panel_exact32(
    q6_scale_job *j, const HVX_Vector *restrict scales,
    const float *restrict scales_t, unsigned stride_t,
    float *restrict y, size_t ys, unsigned out_row_base,
    unsigned first_k, unsigned final_k, unsigned direct_y) {
    HVX_Vector *restrict acc = j->acc;
    const uint8_t *restrict raw = j->raw;
    const unsigned parts = j->parts, start = j->start;
    const HVX_Vector v_zero = Q6_V_vzero();
    for (unsigned n = j->first; n < j->last; n++) {
        const unsigned out_row = out_row_base + n * 32u;
        for (unsigned base = 0; base < 16; base += 4) {
            const unsigned t0 = j->token_base + base * 2u;
            HVX_Vector h0, h1, h2, h3, h4, h5, h6, h7;
            if (first_k) {
                h0 = h1 = h2 = h3 = h4 = h5 = h6 = h7 = v_zero;
            } else if (direct_y) {
                h0 = *(const HVX_Vector *)(y + (size_t)(t0 + 0u) * ys + out_row);
                h1 = *(const HVX_Vector *)(y + (size_t)(t0 + 1u) * ys + out_row);
                h2 = *(const HVX_Vector *)(y + (size_t)(t0 + 2u) * ys + out_row);
                h3 = *(const HVX_Vector *)(y + (size_t)(t0 + 3u) * ys + out_row);
                h4 = *(const HVX_Vector *)(y + (size_t)(t0 + 4u) * ys + out_row);
                h5 = *(const HVX_Vector *)(y + (size_t)(t0 + 5u) * ys + out_row);
                h6 = *(const HVX_Vector *)(y + (size_t)(t0 + 6u) * ys + out_row);
                h7 = *(const HVX_Vector *)(y + (size_t)(t0 + 7u) * ys + out_row);
            } else {
                h0 = acc[n * 32 + base * 2];
                h1 = acc[n * 32 + base * 2 + 1];
                h2 = acc[n * 32 + base * 2 + 2];
                h3 = acc[n * 32 + base * 2 + 3];
                h4 = acc[n * 32 + base * 2 + 4];
                h5 = acc[n * 32 + base * 2 + 5];
                h6 = acc[n * 32 + base * 2 + 6];
                h7 = acc[n * 32 + base * 2 + 7];
            }
            for (unsigned b = 0; b < parts; b++) {
                HVX_Vector ws = scales[(size_t)n * parts + b];
                const HVX_Vector *r = (const HVX_Vector *)(raw + ((size_t)n * parts + b) * 2048) + base;
                const float *xs = scales_t + (size_t)(start + b) * stride_t + j->token_base + (size_t)base * 2;
                #define SCALE_PAIR(Q, L, R) do { \
                    HVX_VectorPair sums = q6_int16_qfloat_pair(Q6_Vh_vdeal_Vh(r[Q])); \
                    HVX_Vector sc0 = Q6_Vqf32_vmpy_VsfVsf(ws, q6_splat(xs[2 * (Q)])); \
                    HVX_Vector sc1 = Q6_Vqf32_vmpy_VsfVsf(ws, q6_splat(xs[2 * (Q) + 1])); \
                    L = Q6_Vqf32_vadd_Vqf32Vqf32(L, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(sums), sc0)); \
                    R = Q6_Vqf32_vadd_Vqf32Vqf32(R, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(sums), sc1)); \
                } while (0)
                SCALE_PAIR(0, h0, h1);
                SCALE_PAIR(1, h2, h3);
                SCALE_PAIR(2, h4, h5);
                SCALE_PAIR(3, h6, h7);
                #undef SCALE_PAIR
            }
            if (direct_y) {
                *(HVX_Vector *)(y + (size_t)(t0 + 0u) * ys + out_row) = final_k ? Q6_Vsf_equals_Vqf32(h0) : h0;
                *(HVX_Vector *)(y + (size_t)(t0 + 1u) * ys + out_row) = final_k ? Q6_Vsf_equals_Vqf32(h1) : h1;
                *(HVX_Vector *)(y + (size_t)(t0 + 2u) * ys + out_row) = final_k ? Q6_Vsf_equals_Vqf32(h2) : h2;
                *(HVX_Vector *)(y + (size_t)(t0 + 3u) * ys + out_row) = final_k ? Q6_Vsf_equals_Vqf32(h3) : h3;
                *(HVX_Vector *)(y + (size_t)(t0 + 4u) * ys + out_row) = final_k ? Q6_Vsf_equals_Vqf32(h4) : h4;
                *(HVX_Vector *)(y + (size_t)(t0 + 5u) * ys + out_row) = final_k ? Q6_Vsf_equals_Vqf32(h5) : h5;
                *(HVX_Vector *)(y + (size_t)(t0 + 6u) * ys + out_row) = final_k ? Q6_Vsf_equals_Vqf32(h6) : h6;
                *(HVX_Vector *)(y + (size_t)(t0 + 7u) * ys + out_row) = final_k ? Q6_Vsf_equals_Vqf32(h7) : h7;
            } else {
                acc[n * 32 + base * 2] = h0;
                acc[n * 32 + base * 2 + 1] = h1;
                acc[n * 32 + base * 2 + 2] = h2;
                acc[n * 32 + base * 2 + 3] = h3;
                acc[n * 32 + base * 2 + 4] = h4;
                acc[n * 32 + base * 2 + 5] = h5;
                acc[n * 32 + base * 2 + 6] = h6;
                acc[n * 32 + base * 2 + 7] = h7;
            }
        }
    }
}

static __attribute__((noinline)) void scale_panel_exactN(
    q6_scale_job *j, const HVX_Vector *restrict scales,
    const float *restrict scales_t, unsigned stride_t,
    float *restrict y, size_t ys, unsigned out_row_base,
    unsigned first_k, unsigned final_k, unsigned direct_y) {
    HVX_Vector *restrict acc = j->acc;
    const uint8_t *restrict raw = j->raw;
    const unsigned parts = j->parts, start = j->start, batch = j->batch, pairs = (batch + 1) / 2;
    const HVX_Vector v_zero = Q6_V_vzero();
    for (unsigned n = j->first; n < j->last; n++) {
        const unsigned out_row = out_row_base + n * 32u;
        for (unsigned base = 0; base < pairs; base += 2) {
            HVX_Vector hold[4];
            #pragma unroll
            for (unsigned q = 0; q < 2; q++) {
                if (base + q < pairs) {
                    const unsigned t0 = j->token_base + (base + q) * 2u;
                    if (first_k) {
                        hold[2 * q] = v_zero;
                        hold[2 * q + 1] = v_zero;
                    } else if (direct_y) {
                        hold[2 * q] = *(const HVX_Vector *)(y + (size_t)t0 * ys + out_row);
                        if (t0 + 1u < j->token_base + batch) hold[2 * q + 1] = *(const HVX_Vector *)(y + (size_t)(t0 + 1u) * ys + out_row);
                    } else {
                        hold[2 * q] = acc[n * 32 + (base + q) * 2];
                        hold[2 * q + 1] = acc[n * 32 + (base + q) * 2 + 1];
                    }
                }
            }
            for (unsigned b = 0; b < parts; b++) {
                HVX_Vector ws = scales[(size_t)n * parts + b];
                const HVX_Vector *r = (const HVX_Vector *)(raw + ((size_t)n * parts + b) * 2048) + base;
                const float *xs = scales_t + (size_t)(start + b) * stride_t + j->token_base + (size_t)base * 2;
                #pragma unroll
                for (unsigned q = 0; q < 2; q++) {
                    if (base + q < pairs) {
                        HVX_VectorPair sums = q6_int16_qfloat_pair(Q6_Vh_vdeal_Vh(r[q]));
                        HVX_Vector sc0 = Q6_Vqf32_vmpy_VsfVsf(ws, q6_splat(xs[2 * q]));
                        hold[2 * q] = Q6_Vqf32_vadd_Vqf32Vqf32(hold[2 * q],
                            Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(sums), sc0));
                        if ((base + q) * 2 + 1 < batch) {
                            HVX_Vector sc1 = Q6_Vqf32_vmpy_VsfVsf(ws, q6_splat(xs[2 * q + 1]));
                            hold[2 * q + 1] = Q6_Vqf32_vadd_Vqf32Vqf32(hold[2 * q + 1],
                                Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(sums), sc1));
                        }
                    }
                }
            }
            #pragma unroll
            for (unsigned q = 0; q < 2; q++) {
                if (base + q < pairs) {
                    if (direct_y) {
                        const unsigned t0 = j->token_base + (base + q) * 2u;
                        *(HVX_Vector *)(y + (size_t)t0 * ys + out_row) = final_k ? Q6_Vsf_equals_Vqf32(hold[2 * q]) : hold[2 * q];
                        if ((base + q) * 2 + 1 < batch) {
                            *(HVX_Vector *)(y + (size_t)(t0 + 1u) * ys + out_row) = final_k ? Q6_Vsf_equals_Vqf32(hold[2 * q + 1]) : hold[2 * q + 1];
                        }
                    } else {
                        acc[n * 32 + (base + q) * 2] = hold[2 * q];
                        acc[n * 32 + (base + q) * 2 + 1] = hold[2 * q + 1];
                    }
                }
            }
        }
    }
}

static __attribute__((noinline)) void scale_panel_exact32_hf(
    q6_scale_job *j, const HVX_Vector *restrict scales,
    const uint32_t *restrict scales_t_hf, int exp_const,
    float *restrict y, size_t ys, unsigned out_row_base,
    unsigned first_k, unsigned final_k, unsigned direct_y) {
    HVX_Vector *restrict acc = j->acc;
    const uint8_t *restrict raw = j->raw;
    const unsigned parts = j->parts, start = j->start, groups = j->groups;
    const unsigned query_idx = j->token_base / 32u, blk_xor = j->main ? 2u : 0u;
    const HVX_Vector v_zero = Q6_V_vzero();
    const HVX_Vector v_exp_bias = Q6_Vh_vsplat_R(exp_const);
    for (unsigned n = j->first; n < j->last; n++) {
        const unsigned out_row = out_row_base + n * 32u;
        for (unsigned bi = 0; bi < 4u; bi++) {
            unsigned blk = bi ^ blk_xor, base = blk * 4u;
            const unsigned t0 = j->token_base + blk * 8u;
            HVX_Vector h0, h1, h2, h3, h4, h5, h6, h7;
            if (first_k) {
                h0 = h1 = h2 = h3 = h4 = h5 = h6 = h7 = v_zero;
            } else if (direct_y) {
                h0 = *(const HVX_Vector *)(y + (size_t)(t0 + 0u) * ys + out_row);
                h1 = *(const HVX_Vector *)(y + (size_t)(t0 + 1u) * ys + out_row);
                h2 = *(const HVX_Vector *)(y + (size_t)(t0 + 2u) * ys + out_row);
                h3 = *(const HVX_Vector *)(y + (size_t)(t0 + 3u) * ys + out_row);
                h4 = *(const HVX_Vector *)(y + (size_t)(t0 + 4u) * ys + out_row);
                h5 = *(const HVX_Vector *)(y + (size_t)(t0 + 5u) * ys + out_row);
                h6 = *(const HVX_Vector *)(y + (size_t)(t0 + 6u) * ys + out_row);
                h7 = *(const HVX_Vector *)(y + (size_t)(t0 + 7u) * ys + out_row);
            } else {
                h0 = acc[n * 32 + base * 2];
                h1 = acc[n * 32 + base * 2 + 1];
                h2 = acc[n * 32 + base * 2 + 2];
                h3 = acc[n * 32 + base * 2 + 3];
                h4 = acc[n * 32 + base * 2 + 4];
                h5 = acc[n * 32 + base * 2 + 5];
                h6 = acc[n * 32 + base * 2 + 6];
                h7 = acc[n * 32 + base * 2 + 7];
            }
            const uint64_t *restrict xs64 = (const uint64_t *)(scales_t_hf + ((size_t)(query_idx * 4u + blk) * groups + start) * 4u);
            const HVX_Vector *restrict ws_ptr = scales + (size_t)n * parts;
            const uint8_t *restrict raw_base = raw + (size_t)n * parts * 2048u + base * 128u;
            Q6_l2fetch_AP((void *)xs64, Q6_P_combine_RR(128, Q6_R_combine_RlRl(128, (parts * 16u + 127u) / 128u)));
            for (unsigned b = 0; b < parts; b++) {
                uint64_t x01 = xs64[(size_t)b * 2u];
                uint64_t x23 = xs64[(size_t)b * 2u + 1u];
                HVX_Vector ws_hf = ws_ptr[b];
                const HVX_Vector *r = (const HVX_Vector *)(raw_base + (size_t)b * 2048u);
                #define SCALE_PAIR_HF(Q, XW, L, R) do { \
                    HVX_Vector x = Q6_Vh_vdeal_Vh(r[Q]); \
                    HVX_Vector na = Q6_Vh_vnormamt_Vh(x), fr = Q6_Vh_vasl_VhVh(x, na); \
                    HVX_Vector ex = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VhVh(x, v_zero), v_zero, Q6_Vh_vsub_VhVh(v_exp_bias, na)); \
                    HVX_VectorPair sums = Q6_W_vshuff_VVR(fr, ex, -2); \
                    HVX_VectorPair sc = Q6_Wqf32_vmpy_VhfVhf(ws_hf, Q6_V_vsplat_R((int)(XW))); \
                    L = Q6_Vqf32_vadd_Vqf32Vqf32(L, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(sums), Q6_V_lo_W(sc))); \
                    R = Q6_Vqf32_vadd_Vqf32Vqf32(R, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(sums), Q6_V_hi_W(sc))); \
                } while (0)
                SCALE_PAIR_HF(0, (uint32_t)x01, h0, h1);
                SCALE_PAIR_HF(1, (uint32_t)(x01 >> 32), h2, h3);
                SCALE_PAIR_HF(2, (uint32_t)x23, h4, h5);
                SCALE_PAIR_HF(3, (uint32_t)(x23 >> 32), h6, h7);
                #undef SCALE_PAIR_HF
            }
            if (direct_y) {
                *(HVX_Vector *)(y + (size_t)(t0 + 0u) * ys + out_row) = final_k ? Q6_Vsf_equals_Vqf32(h0) : h0;
                *(HVX_Vector *)(y + (size_t)(t0 + 1u) * ys + out_row) = final_k ? Q6_Vsf_equals_Vqf32(h1) : h1;
                *(HVX_Vector *)(y + (size_t)(t0 + 2u) * ys + out_row) = final_k ? Q6_Vsf_equals_Vqf32(h2) : h2;
                *(HVX_Vector *)(y + (size_t)(t0 + 3u) * ys + out_row) = final_k ? Q6_Vsf_equals_Vqf32(h3) : h3;
                *(HVX_Vector *)(y + (size_t)(t0 + 4u) * ys + out_row) = final_k ? Q6_Vsf_equals_Vqf32(h4) : h4;
                *(HVX_Vector *)(y + (size_t)(t0 + 5u) * ys + out_row) = final_k ? Q6_Vsf_equals_Vqf32(h5) : h5;
                *(HVX_Vector *)(y + (size_t)(t0 + 6u) * ys + out_row) = final_k ? Q6_Vsf_equals_Vqf32(h6) : h6;
                *(HVX_Vector *)(y + (size_t)(t0 + 7u) * ys + out_row) = final_k ? Q6_Vsf_equals_Vqf32(h7) : h7;
            } else {
                acc[n * 32 + base * 2] = h0;
                acc[n * 32 + base * 2 + 1] = h1;
                acc[n * 32 + base * 2 + 2] = h2;
                acc[n * 32 + base * 2 + 3] = h3;
                acc[n * 32 + base * 2 + 4] = h4;
                acc[n * 32 + base * 2 + 5] = h5;
                acc[n * 32 + base * 2 + 6] = h6;
                acc[n * 32 + base * 2 + 7] = h7;
            }
        }
    }
}

static __attribute__((noinline)) void scale_panel_exactN_hf(
    q6_scale_job *j, const HVX_Vector *restrict scales,
    const uint32_t *restrict scales_t_hf, int exp_const,
    float *restrict y, size_t ys, unsigned out_row_base,
    unsigned first_k, unsigned final_k, unsigned direct_y) {
    HVX_Vector *restrict acc = j->acc;
    const uint8_t *restrict raw = j->raw;
    const unsigned parts = j->parts, start = j->start, groups = j->groups, batch = j->batch;
    const unsigned query_idx = j->token_base / 32u, blk_start = (j->token_base % 32u) / 8u;
    const unsigned blk_count = (batch + 7u) / 8u;
    const HVX_Vector v_zero = Q6_V_vzero();
    const HVX_Vector v_exp_bias = Q6_Vh_vsplat_R(exp_const);
    for (unsigned n = j->first; n < j->last; n++) {
        const unsigned out_row = out_row_base + n * 32u;
        for (unsigned blk_rel = 0; blk_rel < blk_count; blk_rel++) {
            unsigned blk_abs = blk_start + blk_rel, base_rel = blk_rel * 4u;
            unsigned rem = batch - blk_rel * 8u;
            if (rem > 8u) rem = 8u;
            const unsigned t0 = j->token_base + blk_rel * 8u;
            HVX_Vector hold[8];
            #pragma unroll
            for (unsigned t = 0; t < 8u; t++) {
                if (t < rem) {
                    if (first_k) hold[t] = v_zero;
                    else if (direct_y) hold[t] = *(const HVX_Vector *)(y + (size_t)(t0 + t) * ys + out_row);
                    else hold[t] = acc[n * 32 + base_rel * 2u + t];
                }
            }
            const uint64_t *restrict xs64 = (const uint64_t *)(scales_t_hf + ((size_t)(query_idx * 4u + blk_abs) * groups + start) * 4u);
            const HVX_Vector *restrict ws_ptr = scales + (size_t)n * parts;
            const uint8_t *restrict raw_base = raw + (size_t)n * parts * 2048u + base_rel * 128u;
            Q6_l2fetch_AP((void *)xs64, Q6_P_combine_RR(128, Q6_R_combine_RlRl(128, (parts * 16u + 127u) / 128u)));
            for (unsigned b = 0; b < parts; b++) {
                uint64_t x01 = xs64[(size_t)b * 2u];
                uint64_t x23 = xs64[(size_t)b * 2u + 1u];
                HVX_Vector ws_hf = ws_ptr[b];
                const HVX_Vector *r = (const HVX_Vector *)(raw_base + (size_t)b * 2048u);
                #define SCALE_PAIR_HFN(Q, XW, L, R) do { \
                    HVX_Vector x = Q6_Vh_vdeal_Vh(r[Q]); \
                    HVX_Vector na = Q6_Vh_vnormamt_Vh(x), fr = Q6_Vh_vasl_VhVh(x, na); \
                    HVX_Vector ex = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VhVh(x, v_zero), v_zero, Q6_Vh_vsub_VhVh(v_exp_bias, na)); \
                    HVX_VectorPair sums = Q6_W_vshuff_VVR(fr, ex, -2); \
                    HVX_VectorPair sc = Q6_Wqf32_vmpy_VhfVhf(ws_hf, Q6_V_vsplat_R((int)(XW))); \
                    L = Q6_Vqf32_vadd_Vqf32Vqf32(L, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(sums), Q6_V_lo_W(sc))); \
                    R = Q6_Vqf32_vadd_Vqf32Vqf32(R, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(sums), Q6_V_hi_W(sc))); \
                } while (0)
                SCALE_PAIR_HFN(0, (uint32_t)x01, hold[0], hold[1]);
                if (rem > 2u) SCALE_PAIR_HFN(1, (uint32_t)(x01 >> 32), hold[2], hold[3]);
                if (rem > 4u) SCALE_PAIR_HFN(2, (uint32_t)x23, hold[4], hold[5]);
                if (rem > 6u) SCALE_PAIR_HFN(3, (uint32_t)(x23 >> 32), hold[6], hold[7]);
                #undef SCALE_PAIR_HFN
            }
            #pragma unroll
            for (unsigned t = 0; t < 8u; t++) {
                if (t < rem) {
                    if (direct_y) *(HVX_Vector *)(y + (size_t)(t0 + t) * ys + out_row) = final_k ? Q6_Vsf_equals_Vqf32(hold[t]) : hold[t];
                    else acc[n * 32 + base_rel * 2u + t] = hold[t];
                }
            }
        }
    }
}

void q6_scale_panel_worker(void *argument) {
    q6_panel_scale_job *job = argument;
    q6_scale_job *j = &job->base;
    q6_hvx *c = j->c;
    if (!j->main && !c->worker_locked) {
        j->error = qurt_hvx_lock(QURT_HVX_MODE_128B);
        if (j->error) {
            if (j->sync) worker_pool_synctoken_jobdone(j->sync);
            return;
        }
        c->worker_locked = 1;
    }
    if (job->use_hf && c->scales_t_hf_valid) {
        int exp_const = 141 - 10 - c->scales_t_hf_shift;
        if (j->batch == 32u && (j->token_base & 31u) == 0u)
            scale_panel_exact32_hf(j, job->scales, c->scales_t_hf, exp_const, job->y, job->ys, job->out_row_base, job->first_k, job->final_k, job->direct_y);
        else
            scale_panel_exactN_hf(j, job->scales, c->scales_t_hf, exp_const, job->y, job->ys, job->out_row_base, job->first_k, job->final_k, job->direct_y);
    } else if (j->batch == 32u) {
        scale_panel_exact32(j, job->scales, c->scales_t, c->scales_t_stride, job->y, job->ys, job->out_row_base, job->first_k, job->final_k, job->direct_y);
    } else {
        scale_panel_exactN(j, job->scales, c->scales_t, c->scales_t_stride, job->y, job->ys, job->out_row_base, job->first_k, job->final_k, job->direct_y);
    }
    if (!j->main && !c->retain_hvx && !c->spin_active) {
        qurt_hvx_unlock();
        c->worker_locked = 0;
    }
    if (j->sync) worker_pool_synctoken_jobdone(j->sync);
}
