#pragma once

/* Register-resident tiled FlashAttention for QCS6490 (Hexagon v68), head_dim == 256.
 * Keeps query[2][8] and accum[2][8] in HVX registers (never VTCM scratch arrays).
 * - Prefill: when full-KV FP32 cache exceeds VTCM (length > 256 on 4 KV heads),
 *   processes one KV head and K_TILE rows (<= 512) at a time in VTCM (<= 1 MiB)
 *   shared across all repeat*pairs query tasks, cutting DDR KV traffic by repeat*pairs.
 * - Decode: for length > 4096, runs K_TILE=512 online-softmax keeping accum in registers.
 */

#define FA_TILE_MAX 512u

static inline HVX_Vector fa_vzero(void) {
    return Q6_V_vzero();
}

static void decode_fa_long(unsigned nth, unsigned ith, void *data) {
    struct htp_ops_context *o = data;
    const struct htp_tensor *q = o->src[0], *k = o->src[1], *v = o->src[2], *mask = o->src[3];
    const unsigned heads = q->ne[2], length = k->ne[1], repeat = heads / k->ne[2];
    float scale;
    memcpy(&scale, o->op_params, 4);
    float scores[FA_TILE_MAX] __attribute__((aligned(128)));
    for (unsigned head = ith; head < heads; head += nth) {
        HVX_Vector query[8], accum[8];
        for (unsigned j = 0; j < 8; ++j) {
            query[j] = *(const HVX_UVector *)((uintptr_t)q->data + (size_t)head * q->nb[2] + j * 128);
            accum[j] = Q6_V_vzero();
        }
        const uintptr_t keys = (uintptr_t)k->data + (size_t)(head / repeat) * k->nb[2];
        const uintptr_t values = (uintptr_t)v->data + (size_t)(head / repeat) * v->nb[2];
        const __fp16 *m = mask ? (const __fp16 *)((uintptr_t)mask->data + (size_t)(head % mask->ne[2]) * mask->nb[2]) : NULL;
        float m_old = -INFINITY, l_sum = 0.0f;

        for (unsigned t0 = 0; t0 < length; t0 += FA_TILE_MAX) {
            const unsigned tlen = (length - t0 < FA_TILE_MAX) ? (length - t0) : FA_TILE_MAX;
            float m_tile = -INFINITY;
            for (unsigned i = 0; i < tlen; ++i) {
                const unsigned idx = t0 + i;
                const float bias = m ? (float)m[idx] : 0.0f;
                if (bias == -INFINITY) { scores[i] = -INFINITY; continue; }
                if ((i & 7u) == 0 && i + 16u <= tlen && k->nb[1] >= 512 && k->nb[1] <= 65535) {
                    Q6_l2fetch_AP((void *)(keys + (size_t)(idx + 8u) * k->nb[1]),
                                  Q6_P_combine_RR(k->nb[1], Q6_R_combine_RlRl(512, 8)));
                }
                HVX_Vector dot = Q6_V_vzero();
                #pragma unroll
                for (unsigned j = 0; j < 4; ++j) {
                    const HVX_VectorPair key = load_half((const void *)(keys + (size_t)idx * k->nb[1] + j * 128));
                    dot = Q6_Vqf32_vadd_Vqf32Vqf32(dot, Q6_Vqf32_vmpy_VsfVsf(query[j * 2], Q6_Vsf_equals_Vqf32(Q6_V_lo_W(key))));
                    dot = Q6_Vqf32_vadd_Vqf32Vqf32(dot, Q6_Vqf32_vmpy_VsfVsf(query[j * 2 + 1], Q6_Vsf_equals_Vqf32(Q6_V_hi_W(key))));
                }
                const float sc = reduce(dot) * scale + bias;
                scores[i] = sc;
                if (sc > m_tile) m_tile = sc;
            }
            if (m_tile == -INFINITY) continue;
            const float m_new = m_tile > m_old ? m_tile : m_old;
            if (m_old != -INFINITY && m_new > m_old) {
                const float alpha = expf(m_old - m_new);
                l_sum *= alpha;
                const HVX_Vector va = splat(alpha);
                for (unsigned j = 0; j < 8; ++j) accum[j] = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(accum[j]), va);
            }
            l_sum += softmax_exp(scores, tlen, m_new);
            m_old = m_new;
            for (unsigned i = 0; i < tlen; ++i) {
                if ((i & 7u) == 0 && i + 16u <= tlen && v->nb[1] >= 512 && v->nb[1] <= 65535) {
                    Q6_l2fetch_AP((void *)(values + (size_t)(t0 + i + 8u) * v->nb[1]),
                                  Q6_P_combine_RR(v->nb[1], Q6_R_combine_RlRl(512, 8)));
                }
                if (scores[i] == 0.0f) continue;
                const HVX_Vector prob = splat(scores[i]);
                #pragma unroll
                for (unsigned j = 0; j < 4; ++j) {
                    const HVX_VectorPair val = load_half((const void *)(values + (size_t)(t0 + i) * v->nb[1] + j * 128));
                    accum[j * 2] = Q6_Vqf32_vadd_Vqf32Vqf32(accum[j * 2], Q6_Vqf32_vmpy_VsfVsf(prob, Q6_Vsf_equals_Vqf32(Q6_V_lo_W(val))));
                    accum[j * 2 + 1] = Q6_Vqf32_vadd_Vqf32Vqf32(accum[j * 2 + 1], Q6_Vqf32_vmpy_VsfVsf(prob, Q6_Vsf_equals_Vqf32(Q6_V_hi_W(val))));
                }
            }
        }
        const HVX_Vector inv = splat(l_sum > 0.0f ? 1.0f / l_sum : 0.0f);
        for (unsigned j = 0; j < 8; ++j) {
            *(HVX_UVector *)((uintptr_t)o->dst->data + (size_t)head * o->dst->nb[1] + j * 128) =
                Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(accum[j]), inv));
        }
    }
}

#define FA_GQA_TILE 256u

static inline float fa_qf_to_scalar(HVX_Vector v) {
    uint32_t bits = Q6_R_vextract_VR(Q6_Vsf_equals_Vqf32(v), 0);
    float result;
    memcpy(&result, &bits, 4);
    return result;
}

static __attribute__((noinline)) void fa_gqa4_qk_tile(
    const uintptr_t keys, const size_t k_nb1, const HVX_Vector *query_vtcm,
    const __fp16 *m, unsigned t0, unsigned tlen, float scale,
    float *sc0, float *sc1, float *sc2, float *sc3, float m_tile[4]
) {
    float * const scores[4] = {sc0, sc1, sc2, sc3};
    const HVX_Vector qzero = Q6_Vqf32_vadd_VsfVsf(Q6_V_vzero(), Q6_V_vzero());
    const bool k_can_fetch = (k_nb1 >= 512u && k_nb1 <= 65535u);
    unsigned next_fetch_k = 0u;
    if (k_can_fetch && tlen >= 4u) {
        Q6_l2fetch_AP((void *)(keys + (size_t)t0 * k_nb1),
                      Q6_P_combine_RR(k_nb1, Q6_R_combine_RlRl(512, tlen < 8u ? tlen : 8u)));
    }
    for (unsigned i = 0; i < tlen; ) {
        if (k_can_fetch && i >= next_fetch_k && i + 8u < tlen) {
            const unsigned rem = tlen - (i + 8u);
            Q6_l2fetch_AP((void *)(keys + (size_t)(t0 + i + 8u) * k_nb1),
                          Q6_P_combine_RR(k_nb1, Q6_R_combine_RlRl(512, rem < 8u ? rem : 8u)));
            next_fetch_k += 8u;
        }
        const float bias0 = m ? (float)m[t0 + i] : 0.0f;
        if (i + 1u < tlen) {
            const float bias1 = m ? (float)m[t0 + i + 1u] : 0.0f;
            if (bias0 != -INFINITY && bias1 != -INFINITY) {
                HVX_Vector dotA0 = qzero, dotA1 = qzero, dotA2 = qzero, dotA3 = qzero;
                HVX_Vector dotB0 = qzero, dotB1 = qzero, dotB2 = qzero, dotB3 = qzero;
                const uintptr_t ka_base = keys + (size_t)(t0 + i) * k_nb1;
                const uintptr_t kb_base = keys + (size_t)(t0 + i + 1u) * k_nb1;
                #pragma clang loop unroll(disable)
                for (unsigned j = 0; j < 4u; ++j) {
                    const HVX_VectorPair ka = load_half((const void *)(ka_base + j * 128u));
                    const HVX_Vector ka_lo = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(ka));
                    const HVX_Vector ka_hi = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(ka));
                    const HVX_VectorPair kb = load_half((const void *)(kb_base + j * 128u));
                    const HVX_Vector kb_lo = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(kb));
                    const HVX_Vector kb_hi = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(kb));

                    HVX_Vector ql = query_vtcm[0u + j * 2u], qh = query_vtcm[0u + j * 2u + 1u];
                    dotA0 = Q6_Vqf32_vadd_Vqf32Vqf32(dotA0, Q6_Vqf32_vmpy_VsfVsf(ql, ka_lo));
                    dotA0 = Q6_Vqf32_vadd_Vqf32Vqf32(dotA0, Q6_Vqf32_vmpy_VsfVsf(qh, ka_hi));
                    dotB0 = Q6_Vqf32_vadd_Vqf32Vqf32(dotB0, Q6_Vqf32_vmpy_VsfVsf(ql, kb_lo));
                    dotB0 = Q6_Vqf32_vadd_Vqf32Vqf32(dotB0, Q6_Vqf32_vmpy_VsfVsf(qh, kb_hi));

                    ql = query_vtcm[8u + j * 2u]; qh = query_vtcm[8u + j * 2u + 1u];
                    dotA1 = Q6_Vqf32_vadd_Vqf32Vqf32(dotA1, Q6_Vqf32_vmpy_VsfVsf(ql, ka_lo));
                    dotA1 = Q6_Vqf32_vadd_Vqf32Vqf32(dotA1, Q6_Vqf32_vmpy_VsfVsf(qh, ka_hi));
                    dotB1 = Q6_Vqf32_vadd_Vqf32Vqf32(dotB1, Q6_Vqf32_vmpy_VsfVsf(ql, kb_lo));
                    dotB1 = Q6_Vqf32_vadd_Vqf32Vqf32(dotB1, Q6_Vqf32_vmpy_VsfVsf(qh, kb_hi));

                    ql = query_vtcm[16u + j * 2u]; qh = query_vtcm[16u + j * 2u + 1u];
                    dotA2 = Q6_Vqf32_vadd_Vqf32Vqf32(dotA2, Q6_Vqf32_vmpy_VsfVsf(ql, ka_lo));
                    dotA2 = Q6_Vqf32_vadd_Vqf32Vqf32(dotA2, Q6_Vqf32_vmpy_VsfVsf(qh, ka_hi));
                    dotB2 = Q6_Vqf32_vadd_Vqf32Vqf32(dotB2, Q6_Vqf32_vmpy_VsfVsf(ql, kb_lo));
                    dotB2 = Q6_Vqf32_vadd_Vqf32Vqf32(dotB2, Q6_Vqf32_vmpy_VsfVsf(qh, kb_hi));

                    ql = query_vtcm[24u + j * 2u]; qh = query_vtcm[24u + j * 2u + 1u];
                    dotA3 = Q6_Vqf32_vadd_Vqf32Vqf32(dotA3, Q6_Vqf32_vmpy_VsfVsf(ql, ka_lo));
                    dotA3 = Q6_Vqf32_vadd_Vqf32Vqf32(dotA3, Q6_Vqf32_vmpy_VsfVsf(qh, ka_hi));
                    dotB3 = Q6_Vqf32_vadd_Vqf32Vqf32(dotB3, Q6_Vqf32_vmpy_VsfVsf(ql, kb_lo));
                    dotB3 = Q6_Vqf32_vadd_Vqf32Vqf32(dotB3, Q6_Vqf32_vmpy_VsfVsf(qh, kb_hi));
                }
                for (unsigned s = 4u; s < 128u; s <<= 1) {
                    dotA0 = Q6_Vqf32_vadd_Vqf32Vqf32(dotA0, Q6_V_vror_VR(dotA0, s));
                    dotA1 = Q6_Vqf32_vadd_Vqf32Vqf32(dotA1, Q6_V_vror_VR(dotA1, s));
                    dotA2 = Q6_Vqf32_vadd_Vqf32Vqf32(dotA2, Q6_V_vror_VR(dotA2, s));
                    dotA3 = Q6_Vqf32_vadd_Vqf32Vqf32(dotA3, Q6_V_vror_VR(dotA3, s));
                    dotB0 = Q6_Vqf32_vadd_Vqf32Vqf32(dotB0, Q6_V_vror_VR(dotB0, s));
                    dotB1 = Q6_Vqf32_vadd_Vqf32Vqf32(dotB1, Q6_V_vror_VR(dotB1, s));
                    dotB2 = Q6_Vqf32_vadd_Vqf32Vqf32(dotB2, Q6_V_vror_VR(dotB2, s));
                    dotB3 = Q6_Vqf32_vadd_Vqf32Vqf32(dotB3, Q6_V_vror_VR(dotB3, s));
                }
                const float sA[4] = {
                    fa_qf_to_scalar(dotA0) * scale + bias0,
                    fa_qf_to_scalar(dotA1) * scale + bias0,
                    fa_qf_to_scalar(dotA2) * scale + bias0,
                    fa_qf_to_scalar(dotA3) * scale + bias0
                };
                const float sB[4] = {
                    fa_qf_to_scalar(dotB0) * scale + bias1,
                    fa_qf_to_scalar(dotB1) * scale + bias1,
                    fa_qf_to_scalar(dotB2) * scale + bias1,
                    fa_qf_to_scalar(dotB3) * scale + bias1
                };
                for (unsigned h = 0; h < 4u; ++h) {
                    scores[h][i] = sA[h];
                    scores[h][i + 1u] = sB[h];
                    if (sA[h] > m_tile[h]) m_tile[h] = sA[h];
                    if (sB[h] > m_tile[h]) m_tile[h] = sB[h];
                }
                i += 2u;
                continue;
            }
        }
        if (bias0 == -INFINITY) {
            for (unsigned h = 0; h < 4u; ++h) scores[h][i] = -INFINITY;
            ++i;
            continue;
        }
        HVX_Vector dot0 = qzero, dot1 = qzero, dot2 = qzero, dot3 = qzero;
        const uintptr_t ka_base = keys + (size_t)(t0 + i) * k_nb1;
        #pragma unroll
        for (unsigned j = 0; j < 4u; ++j) {
            const HVX_VectorPair ka = load_half((const void *)(ka_base + j * 128u));
            const HVX_Vector lo = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(ka));
            const HVX_Vector hi = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(ka));
            dot0 = Q6_Vqf32_vadd_Vqf32Vqf32(dot0, Q6_Vqf32_vmpy_VsfVsf(query_vtcm[0u + j * 2u], lo));
            dot0 = Q6_Vqf32_vadd_Vqf32Vqf32(dot0, Q6_Vqf32_vmpy_VsfVsf(query_vtcm[0u + j * 2u + 1u], hi));
            dot1 = Q6_Vqf32_vadd_Vqf32Vqf32(dot1, Q6_Vqf32_vmpy_VsfVsf(query_vtcm[8u + j * 2u], lo));
            dot1 = Q6_Vqf32_vadd_Vqf32Vqf32(dot1, Q6_Vqf32_vmpy_VsfVsf(query_vtcm[8u + j * 2u + 1u], hi));
            dot2 = Q6_Vqf32_vadd_Vqf32Vqf32(dot2, Q6_Vqf32_vmpy_VsfVsf(query_vtcm[16u + j * 2u], lo));
            dot2 = Q6_Vqf32_vadd_Vqf32Vqf32(dot2, Q6_Vqf32_vmpy_VsfVsf(query_vtcm[16u + j * 2u + 1u], hi));
            dot3 = Q6_Vqf32_vadd_Vqf32Vqf32(dot3, Q6_Vqf32_vmpy_VsfVsf(query_vtcm[24u + j * 2u], lo));
            dot3 = Q6_Vqf32_vadd_Vqf32Vqf32(dot3, Q6_Vqf32_vmpy_VsfVsf(query_vtcm[24u + j * 2u + 1u], hi));
        }
        for (unsigned s = 4u; s < 128u; s <<= 1) {
            dot0 = Q6_Vqf32_vadd_Vqf32Vqf32(dot0, Q6_V_vror_VR(dot0, s));
            dot1 = Q6_Vqf32_vadd_Vqf32Vqf32(dot1, Q6_V_vror_VR(dot1, s));
            dot2 = Q6_Vqf32_vadd_Vqf32Vqf32(dot2, Q6_V_vror_VR(dot2, s));
            dot3 = Q6_Vqf32_vadd_Vqf32Vqf32(dot3, Q6_V_vror_VR(dot3, s));
        }
        const float scs[4] = {
            fa_qf_to_scalar(dot0) * scale + bias0,
            fa_qf_to_scalar(dot1) * scale + bias0,
            fa_qf_to_scalar(dot2) * scale + bias0,
            fa_qf_to_scalar(dot3) * scale + bias0
        };
        for (unsigned h = 0; h < 4u; ++h) {
            scores[h][i] = scs[h];
            if (scs[h] > m_tile[h]) m_tile[h] = scs[h];
        }
        ++i;
    }
}

static __attribute__((noinline)) void fa_gqa4_pv_tile(
    const uintptr_t values, const size_t v_nb1, HVX_Vector *accum_vtcm,
    unsigned t0, unsigned tlen,
    const float *sc0, const float *sc1, const float *sc2, const float *sc3
) {
    const float * const scores[4] = {sc0, sc1, sc2, sc3};
    const bool v_can_fetch = (v_nb1 >= 512u && v_nb1 <= 65535u);
    unsigned next_fetch_v = 0u;
    if (v_can_fetch && tlen >= 4u) {
        Q6_l2fetch_AP((void *)(values + (size_t)t0 * v_nb1),
                      Q6_P_combine_RR(v_nb1, Q6_R_combine_RlRl(512, tlen < 8u ? tlen : 8u)));
    }
    for (unsigned i = 0; i < tlen; ) {
        if (v_can_fetch && i >= next_fetch_v && i + 8u < tlen) {
            const unsigned rem = tlen - (i + 8u);
            Q6_l2fetch_AP((void *)(values + (size_t)(t0 + i + 8u) * v_nb1),
                          Q6_P_combine_RR(v_nb1, Q6_R_combine_RlRl(512, rem < 8u ? rem : 8u)));
            next_fetch_v += 8u;
        }
        if (scores[0][i] == 0.0f && scores[1][i] == 0.0f &&
            scores[2][i] == 0.0f && scores[3][i] == 0.0f) {
            ++i;
            continue;
        }
        const HVX_Vector pA0 = splat(scores[0][i]), pA1 = splat(scores[1][i]);
        const HVX_Vector pA2 = splat(scores[2][i]), pA3 = splat(scores[3][i]);
        const uintptr_t va_base = values + (size_t)(t0 + i) * v_nb1;
        if (i + 1u < tlen && (scores[0][i + 1u] != 0.0f || scores[1][i + 1u] != 0.0f ||
                              scores[2][i + 1u] != 0.0f || scores[3][i + 1u] != 0.0f)) {
            const HVX_Vector pB0 = splat(scores[0][i + 1u]), pB1 = splat(scores[1][i + 1u]);
            const HVX_Vector pB2 = splat(scores[2][i + 1u]), pB3 = splat(scores[3][i + 1u]);
            const uintptr_t vb_base = values + (size_t)(t0 + i + 1u) * v_nb1;
            #pragma unroll
            for (unsigned j = 0; j < 4u; ++j) {
                const HVX_VectorPair va = load_half((const void *)(va_base + j * 128u));
                const HVX_Vector loa = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(va));
                const HVX_Vector hia = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(va));
                const HVX_VectorPair vb = load_half((const void *)(vb_base + j * 128u));
                const HVX_Vector lob = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vb));
                const HVX_Vector hib = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(vb));

                HVX_Vector al = accum_vtcm[0u + j * 2u], ah = accum_vtcm[0u + j * 2u + 1u];
                al = Q6_Vqf32_vadd_Vqf32Vqf32(al, Q6_Vqf32_vmpy_VsfVsf(pA0, loa));
                ah = Q6_Vqf32_vadd_Vqf32Vqf32(ah, Q6_Vqf32_vmpy_VsfVsf(pA0, hia));
                al = Q6_Vqf32_vadd_Vqf32Vqf32(al, Q6_Vqf32_vmpy_VsfVsf(pB0, lob));
                ah = Q6_Vqf32_vadd_Vqf32Vqf32(ah, Q6_Vqf32_vmpy_VsfVsf(pB0, hib));
                accum_vtcm[0u + j * 2u] = al; accum_vtcm[0u + j * 2u + 1u] = ah;

                al = accum_vtcm[8u + j * 2u]; ah = accum_vtcm[8u + j * 2u + 1u];
                al = Q6_Vqf32_vadd_Vqf32Vqf32(al, Q6_Vqf32_vmpy_VsfVsf(pA1, loa));
                ah = Q6_Vqf32_vadd_Vqf32Vqf32(ah, Q6_Vqf32_vmpy_VsfVsf(pA1, hia));
                al = Q6_Vqf32_vadd_Vqf32Vqf32(al, Q6_Vqf32_vmpy_VsfVsf(pB1, lob));
                ah = Q6_Vqf32_vadd_Vqf32Vqf32(ah, Q6_Vqf32_vmpy_VsfVsf(pB1, hib));
                accum_vtcm[8u + j * 2u] = al; accum_vtcm[8u + j * 2u + 1u] = ah;

                al = accum_vtcm[16u + j * 2u]; ah = accum_vtcm[16u + j * 2u + 1u];
                al = Q6_Vqf32_vadd_Vqf32Vqf32(al, Q6_Vqf32_vmpy_VsfVsf(pA2, loa));
                ah = Q6_Vqf32_vadd_Vqf32Vqf32(ah, Q6_Vqf32_vmpy_VsfVsf(pA2, hia));
                al = Q6_Vqf32_vadd_Vqf32Vqf32(al, Q6_Vqf32_vmpy_VsfVsf(pB2, lob));
                ah = Q6_Vqf32_vadd_Vqf32Vqf32(ah, Q6_Vqf32_vmpy_VsfVsf(pB2, hib));
                accum_vtcm[16u + j * 2u] = al; accum_vtcm[16u + j * 2u + 1u] = ah;

                al = accum_vtcm[24u + j * 2u]; ah = accum_vtcm[24u + j * 2u + 1u];
                al = Q6_Vqf32_vadd_Vqf32Vqf32(al, Q6_Vqf32_vmpy_VsfVsf(pA3, loa));
                ah = Q6_Vqf32_vadd_Vqf32Vqf32(ah, Q6_Vqf32_vmpy_VsfVsf(pA3, hia));
                al = Q6_Vqf32_vadd_Vqf32Vqf32(al, Q6_Vqf32_vmpy_VsfVsf(pB3, lob));
                ah = Q6_Vqf32_vadd_Vqf32Vqf32(ah, Q6_Vqf32_vmpy_VsfVsf(pB3, hib));
                accum_vtcm[24u + j * 2u] = al; accum_vtcm[24u + j * 2u + 1u] = ah;
            }
            i += 2u;
            continue;
        }
        #pragma unroll
        for (unsigned j = 0; j < 4u; ++j) {
            const HVX_VectorPair va = load_half((const void *)(va_base + j * 128u));
            const HVX_Vector lo = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(va));
            const HVX_Vector hi = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(va));
            accum_vtcm[0u + j * 2u] = Q6_Vqf32_vadd_Vqf32Vqf32(accum_vtcm[0u + j * 2u], Q6_Vqf32_vmpy_VsfVsf(pA0, lo));
            accum_vtcm[0u + j * 2u + 1u] = Q6_Vqf32_vadd_Vqf32Vqf32(accum_vtcm[0u + j * 2u + 1u], Q6_Vqf32_vmpy_VsfVsf(pA0, hi));
            accum_vtcm[8u + j * 2u] = Q6_Vqf32_vadd_Vqf32Vqf32(accum_vtcm[8u + j * 2u], Q6_Vqf32_vmpy_VsfVsf(pA1, lo));
            accum_vtcm[8u + j * 2u + 1u] = Q6_Vqf32_vadd_Vqf32Vqf32(accum_vtcm[8u + j * 2u + 1u], Q6_Vqf32_vmpy_VsfVsf(pA1, hi));
            accum_vtcm[16u + j * 2u] = Q6_Vqf32_vadd_Vqf32Vqf32(accum_vtcm[16u + j * 2u], Q6_Vqf32_vmpy_VsfVsf(pA2, lo));
            accum_vtcm[16u + j * 2u + 1u] = Q6_Vqf32_vadd_Vqf32Vqf32(accum_vtcm[16u + j * 2u + 1u], Q6_Vqf32_vmpy_VsfVsf(pA2, hi));
            accum_vtcm[24u + j * 2u] = Q6_Vqf32_vadd_Vqf32Vqf32(accum_vtcm[24u + j * 2u], Q6_Vqf32_vmpy_VsfVsf(pA3, lo));
            accum_vtcm[24u + j * 2u + 1u] = Q6_Vqf32_vadd_Vqf32Vqf32(accum_vtcm[24u + j * 2u + 1u], Q6_Vqf32_vmpy_VsfVsf(pA3, hi));
        }
        ++i;
    }
}

static void decode_fa_gqa4(unsigned nth, unsigned ith, void *data) {
    struct htp_ops_context *o = data;
    const struct htp_tensor *q = o->src[0], *k = o->src[1], *v = o->src[2], *mask = o->src[3];
    const unsigned kv_heads = k->ne[2], length = k->ne[1];
    float scale;
    memcpy(&scale, o->op_params, 4);

    uintptr_t tbase = (uintptr_t)o->ctx->vtcm_base + (size_t)ith * 16384u;
    HVX_Vector *query_vtcm = (HVX_Vector *)tbase;
    HVX_Vector *accum_vtcm = (HVX_Vector *)(tbase + 4096u);
    float *sc0 = (float *)(tbase + 8192u);
    float *sc1 = sc0 + FA_GQA_TILE;
    float *sc2 = sc1 + FA_GQA_TILE;
    float *sc3 = sc2 + FA_GQA_TILE;
    float * const scores[4] = {sc0, sc1, sc2, sc3};

    const HVX_Vector qzero = Q6_Vqf32_vadd_VsfVsf(Q6_V_vzero(), Q6_V_vzero());
    const __fp16 *m = mask ? (const __fp16 *)(uintptr_t)mask->data : NULL;

    for (unsigned kvh = ith; kvh < kv_heads; kvh += nth) {
        const unsigned head0 = kvh * 4u;
        for (unsigned h = 0; h < 4u; ++h) {
            const uintptr_t qp = (uintptr_t)q->data + (size_t)(head0 + h) * q->nb[2];
            for (unsigned j = 0; j < 8u; ++j) {
                query_vtcm[h * 8u + j] = *(const HVX_UVector *)(qp + j * 128u);
                accum_vtcm[h * 8u + j] = qzero;
            }
        }
        const uintptr_t keys = (uintptr_t)k->data + (size_t)kvh * k->nb[2];
        const uintptr_t values = (uintptr_t)v->data + (size_t)kvh * v->nb[2];
        float m_old[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
        float l_sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (unsigned t0 = 0; t0 < length; t0 += FA_GQA_TILE) {
            const unsigned tlen = (length - t0 < FA_GQA_TILE) ? (length - t0) : FA_GQA_TILE;
            float m_tile[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
            fa_gqa4_qk_tile(keys, k->nb[1], query_vtcm, m, t0, tlen, scale, sc0, sc1, sc2, sc3, m_tile);

            if (m_tile[0] == -INFINITY && m_tile[1] == -INFINITY &&
                m_tile[2] == -INFINITY && m_tile[3] == -INFINITY) {
                continue;
            }
            for (unsigned h = 0; h < 4u; ++h) {
                if (m_tile[h] == -INFINITY) {
                    for (unsigned i = 0; i < tlen; ++i) scores[h][i] = 0.0f;
                    continue;
                }
                const float m_new = m_tile[h] > m_old[h] ? m_tile[h] : m_old[h];
                if (m_old[h] != -INFINITY && m_new > m_old[h]) {
                    const float alpha = expf(m_old[h] - m_new);
                    l_sum[h] *= alpha;
                    const HVX_Vector va = splat(alpha);
                    for (unsigned j = 0; j < 8u; ++j) {
                        accum_vtcm[h * 8u + j] = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(accum_vtcm[h * 8u + j]), va);
                    }
                }
                l_sum[h] += softmax_exp(scores[h], tlen, m_new);
                m_old[h] = m_new;
            }

            fa_gqa4_pv_tile(values, v->nb[1], accum_vtcm, t0, tlen, sc0, sc1, sc2, sc3);
        }

        for (unsigned h = 0; h < 4u; ++h) {
            const HVX_Vector inv = splat(l_sum[h] > 0.0f ? 1.0f / l_sum[h] : 0.0f);
            const uintptr_t dp = (uintptr_t)o->dst->data + (size_t)(head0 + h) * o->dst->nb[1];
            for (unsigned j = 0; j < 8u; ++j) {
                *(HVX_UVector *)(dp + j * 128u) =
                    Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(accum_vtcm[h * 8u + j]), inv));
            }
        }
    }
}

struct fa_kv_tile_job {
    struct htp_ops_context *o;
    unsigned kvh;
    unsigned t0;
    unsigned tlen;
    bool is_first;
    bool is_last;
    float *ml_state; // [repeat * tokens * 2]: (m_old, l_sum)
};

static void prepare_fa_kv_tile(unsigned nth, unsigned ith, void *data) {
    const struct fa_kv_tile_job *job = data;
    struct htp_ops_context *o = job->o;
    const struct htp_tensor *k = o->src[1], *v = o->src[2];
    const unsigned tlen = job->tlen, kvh = job->kvh, t0 = job->t0;
    HVX_Vector *k_cache = (HVX_Vector *)o->ctx->vtcm_base;
    HVX_Vector *v_cache = k_cache + (size_t)tlen * 8u;
    const uintptr_t k_base = (uintptr_t)k->data + (size_t)kvh * k->nb[2];
    const uintptr_t v_base = (uintptr_t)v->data + (size_t)kvh * v->nb[2];
    for (unsigned i = ith; i < tlen; i += nth) {
        const unsigned row = t0 + i;
        if ((i & 7u) == 0 && i + 16u <= tlen && k->nb[1] >= 512 && k->nb[1] <= 65535) {
            Q6_l2fetch_AP((void *)(k_base + (size_t)(row + 8u) * k->nb[1]),
                          Q6_P_combine_RR(k->nb[1], Q6_R_combine_RlRl(512, 8)));
            Q6_l2fetch_AP((void *)(v_base + (size_t)(row + 8u) * v->nb[1]),
                          Q6_P_combine_RR(v->nb[1], Q6_R_combine_RlRl(512, 8)));
        }
        const uintptr_t ks = k_base + (size_t)row * k->nb[1];
        const uintptr_t vs = v_base + (size_t)row * v->nb[1];
        HVX_Vector *kd = k_cache + (size_t)i * 8u;
        HVX_Vector *vd = v_cache + (size_t)i * 8u;
        #pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            const HVX_VectorPair kp = load_half((const void *)(ks + j * 128));
            kd[j * 2 + 0] = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(kp));
            kd[j * 2 + 1] = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(kp));
            const HVX_VectorPair vp = load_half((const void *)(vs + j * 128));
            vd[j * 2 + 0] = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vp));
            vd[j * 2 + 1] = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(vp));
        }
    }
}

static void prefill_fa_kv_tile(unsigned nth, unsigned ith, void *data) {
    const struct fa_kv_tile_job *job = data;
    struct htp_ops_context *o = job->o;
    const struct htp_tensor *q = o->src[0], *mask = o->src[3];
    const unsigned heads = q->ne[2], tokens = q->ne[1], pairs = (tokens + 1u) / 2u;
    const unsigned repeat = heads / o->src[1]->ne[2], tlen = job->tlen, t0 = job->t0;
    float scale;
    memcpy(&scale, o->op_params, 4);

    const uintptr_t keys = (uintptr_t)o->ctx->vtcm_base;
    const uintptr_t values = keys + (size_t)tlen * 1024u;
    float scores[2][FA_TILE_MAX] __attribute__((aligned(128)));

    const unsigned tasks = repeat * pairs;
    for (unsigned task = ith; task < tasks; task += nth) {
        const unsigned r_head = task / pairs;
        const unsigned head = job->kvh * repeat + r_head;
        const unsigned token = (task % pairs) * 2u;
        const unsigned live = (tokens - token < 2u) ? 1u : 2u;

        HVX_Vector query[2][8];
        for (unsigned h = 0; h < 2; ++h) {
            for (unsigned j = 0; j < 8; ++j) {
                query[h][j] = h < live
                    ? *(const HVX_UVector *)((uintptr_t)q->data + (size_t)head * q->nb[2] + (size_t)(token + h) * q->nb[1] + j * 128)
                    : Q6_V_vzero();
            }
        }
        const __fp16 *m[2];
        for (unsigned h = 0; h < 2; ++h) {
            m[h] = mask ? (const __fp16 *)((uintptr_t)mask->data + (size_t)(token + h) * mask->nb[1] + (size_t)(head % mask->ne[2]) * mask->nb[2]) : NULL;
        }

        float m_tile[2] = {-INFINITY, -INFINITY};
        for (unsigned i = 0; i < tlen; ++i) {
            const float bias0 = m[0] ? (float)m[0][t0 + i] : 0.0f;
            const float bias1 = live < 2u ? -INFINITY : (m[1] ? (float)m[1][t0 + i] : 0.0f);
            if (bias0 == -INFINITY && bias1 == -INFINITY) {
                scores[0][i] = -INFINITY;
                scores[1][i] = -INFINITY;
                continue;
            }
            const HVX_Vector *kp = (const HVX_Vector *)(keys + (size_t)i * 1024u);
            HVX_Vector dot0 = Q6_V_vzero(), dot1 = Q6_V_vzero();
            #pragma unroll
            for (unsigned j = 0; j < 8; ++j) {
                const HVX_Vector kv = kp[j];
                dot0 = Q6_Vqf32_vadd_Vqf32Vqf32(dot0, Q6_Vqf32_vmpy_VsfVsf(query[0][j], kv));
                dot1 = Q6_Vqf32_vadd_Vqf32Vqf32(dot1, Q6_Vqf32_vmpy_VsfVsf(query[1][j], kv));
            }
            const float s0 = bias0 == -INFINITY ? -INFINITY : reduce(dot0) * scale + bias0;
            const float s1 = bias1 == -INFINITY ? -INFINITY : reduce(dot1) * scale + bias1;
            scores[0][i] = s0;
            scores[1][i] = s1;
            if (s0 > m_tile[0]) m_tile[0] = s0;
            if (s1 > m_tile[1]) m_tile[1] = s1;
        }

        if (m_tile[0] == -INFINITY && m_tile[1] == -INFINITY) {
            for (unsigned h = 0; h < live; ++h) {
                float *ml = job->ml_state + (size_t)(r_head * tokens + token + h) * 2u;
                if (job->is_first) {
                    ml[0] = -INFINITY;
                    ml[1] = 0.0f;
                    if (job->is_last) {
                        for (unsigned j = 0; j < 8; ++j) {
                            *(HVX_UVector *)((uintptr_t)o->dst->data + (size_t)head * o->dst->nb[1] + (size_t)(token + h) * o->dst->nb[2] + j * 128) = Q6_V_vzero();
                        }
                    }
                } else if (job->is_last) {
                    const float l_old = ml[1];
                    const HVX_Vector inv = splat(l_old > 0.0f ? 1.0f / l_old : 0.0f);
                    for (unsigned j = 0; j < 8; ++j) {
                        uintptr_t dp = (uintptr_t)o->dst->data + (size_t)head * o->dst->nb[1] + (size_t)(token + h) * o->dst->nb[2] + j * 128;
                        *(HVX_UVector *)dp = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(*(const HVX_UVector *)dp, inv));
                    }
                }
            }
            continue;
        }

        HVX_Vector accum[2][8];
        float l_sum[2] = {0.0f, 0.0f};
        for (unsigned h = 0; h < live; ++h) {
            float *ml = job->ml_state + (size_t)(r_head * tokens + token + h) * 2u;
            float m_old = job->is_first ? -INFINITY : ml[0];
            float l_old = job->is_first ? 0.0f : ml[1];
            const float m_new = m_tile[h] > m_old ? m_tile[h] : m_old;
            if (m_old == -INFINITY) {
                for (unsigned j = 0; j < 8; ++j) accum[h][j] = Q6_V_vzero();
            } else {
                const float alpha = (m_new > m_old) ? expf(m_old - m_new) : 1.0f;
                l_old *= alpha;
                const HVX_Vector va = splat(alpha);
                for (unsigned j = 0; j < 8; ++j) {
                    const HVX_Vector prev = *(const HVX_UVector *)((uintptr_t)o->dst->data + (size_t)head * o->dst->nb[1] + (size_t)(token + h) * o->dst->nb[2] + j * 128);
                    accum[h][j] = (m_new > m_old) ? Q6_Vqf32_vmpy_VsfVsf(prev, va) : Q6_Vqf32_vadd_VsfVsf(prev, Q6_V_vzero());
                }
            }
            const float tile_sum = (m_tile[h] == -INFINITY) ? 0.0f : softmax_exp(scores[h], tlen, m_new);
            if (m_tile[h] == -INFINITY) {
                for (unsigned i = 0; i < tlen; ++i) scores[h][i] = 0.0f;
            }
            l_sum[h] = l_old + tile_sum;
            ml[0] = m_new;
            ml[1] = l_sum[h];
        }
        if (live < 2u) {
            for (unsigned j = 0; j < 8; ++j) accum[1][j] = Q6_V_vzero();
            for (unsigned i = 0; i < tlen; ++i) scores[1][i] = 0.0f;
        }

        for (unsigned i = 0; i < tlen; ++i) {
            if (scores[0][i] == 0.0f && scores[1][i] == 0.0f) continue;
            const HVX_Vector p0 = splat(scores[0][i]), p1 = splat(scores[1][i]);
            const HVX_Vector *vp = (const HVX_Vector *)(values + (size_t)i * 1024u);
            #pragma unroll
            for (unsigned j = 0; j < 8; ++j) {
                const HVX_Vector vv = vp[j];
                accum[0][j] = Q6_Vqf32_vadd_Vqf32Vqf32(accum[0][j], Q6_Vqf32_vmpy_VsfVsf(p0, vv));
                accum[1][j] = Q6_Vqf32_vadd_Vqf32Vqf32(accum[1][j], Q6_Vqf32_vmpy_VsfVsf(p1, vv));
            }
        }

        for (unsigned h = 0; h < live; ++h) {
            if (job->is_last) {
                const HVX_Vector inv = splat(l_sum[h] > 0.0f ? 1.0f / l_sum[h] : 0.0f);
                for (unsigned j = 0; j < 8; ++j) {
                    *(HVX_UVector *)((uintptr_t)o->dst->data + (size_t)head * o->dst->nb[1] + (size_t)(token + h) * o->dst->nb[2] + j * 128) =
                        Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(accum[h][j]), inv));
                }
            } else {
                for (unsigned j = 0; j < 8; ++j) {
                    *(HVX_UVector *)((uintptr_t)o->dst->data + (size_t)head * o->dst->nb[1] + (size_t)(token + h) * o->dst->nb[2] + j * 128) =
                        Q6_Vsf_equals_Vqf32(accum[h][j]);
                }
            }
        }
    }
}

static int prefill_fa_kv_tiled(struct htp_ops_context *o) {
    const unsigned heads = o->src[0]->ne[2], kv_heads = o->src[1]->ne[2];
    const unsigned tokens = o->src[0]->ne[1], length = o->src[1]->ne[1];
    const unsigned repeat = heads / kv_heads;
    const size_t ml_bytes = ((size_t)repeat * tokens * 8u + 127u) & ~(size_t)127u;
    if (o->ctx->vtcm_size < ml_bytes + 64u * 2048u) return HTP_STATUS_NO_SUPPORT;
    unsigned k_tile = (unsigned)((o->ctx->vtcm_size - ml_bytes) / 2048u);
    k_tile &= ~31u;
    if (k_tile > FA_TILE_MAX) k_tile = FA_TILE_MAX;
    if (k_tile < 32u) return HTP_STATUS_NO_SUPPORT;

    o->ctx->tl2_input = 0;
    float *ml_state = (float *)((uintptr_t)o->ctx->vtcm_base + (size_t)k_tile * 2048u);

    for (unsigned kvh = 0; kvh < kv_heads; ++kvh) {
        for (unsigned t0 = 0; t0 < length; t0 += k_tile) {
            const unsigned tlen = (length - t0 < k_tile) ? (length - t0) : k_tile;
            struct fa_kv_tile_job job = {
                o, kvh, t0, tlen, (t0 == 0u), (t0 + tlen >= length), ml_state
            };
            work_queue_run(o->ctx->work_queue, prepare_fa_kv_tile, &job, o->n_threads);
            work_queue_run(o->ctx->work_queue, prefill_fa_kv_tile, &job, o->n_threads);
        }
    }
    return HTP_STATUS_OK;
}
