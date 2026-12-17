/* Direct-DDR HVX kernels for L2-norm.
 * Eliminates synchronous VTCM DMA roundtrips on QCS6490 (Hexagon v68) while
 * preserving exact HVX rounding parity.
 */
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#include "htp-ctx.h"
#include "htp-ops.h"
#include "htp-tensor.h"
#include "work-queue.h"
#include "hvx-utils.h"
#include "hvx-norm.h"

static inline size_t aux_row_offset(const struct htp_tensor *t, uint32_t row) {
    const uint32_t i1 = row % t->ne[1];
    const uint32_t t1 = row / t->ne[1];
    const uint32_t i2 = t1 % t->ne[2];
    const uint32_t i3 = t1 / t->ne[2];
    return (size_t)i1 * t->nb[1] + (size_t)i2 * t->nb[2] + (size_t)i3 * t->nb[3];
}

static size_t aux_tensor_span(const struct htp_tensor *t) {
    size_t span = (size_t)t->ne[0] * 4;
    for (unsigned d = 1; d < 4; ++d) {
        span += (size_t)(t->ne[d] - 1) * t->nb[d];
    }
    return span;
}

static bool aux_tensors_overlap(const struct htp_tensor *a, const struct htp_tensor *b) {
    const size_t as = aux_tensor_span(a), bs = aux_tensor_span(b);
    return a->data < b->data + bs && b->data < a->data + as;
}

static bool aux_exact_inplace(const struct htp_tensor *a, const struct htp_tensor *b) {
    if (a->data != b->data) return false;
    for (unsigned d = 0; d < 4; ++d) {
        if (a->ne[d] != b->ne[d] || a->nb[d] != b->nb[d]) return false;
    }
    return true;
}

static bool aux_partial_overlap(const struct htp_tensor *a, const struct htp_tensor *b) {
    return aux_tensors_overlap(a, b) && !aux_exact_inplace(a, b);
}

static void aux_copy_f32_direct(float * restrict dst, const float * restrict src, uint32_t n) {
    uint32_t j = 0;
    for (; j + 32 <= n; j += 32) {
        *(HVX_UVector *)(dst + j) = *(const HVX_UVector *)(src + j);
    }
    if (j < n) {
        memcpy(dst + j, src + j, (size_t)(n - j) * 4);
    }
}

static void unary_l2_norm_direct_worker(unsigned nth, unsigned ith, void *data) {
    struct htp_ops_context *o = data;
    const struct htp_tensor *src0 = o->src[0], *dst = o->dst;
    const uint32_t ne0 = dst->ne[0], nrows = dst->ne[1] * dst->ne[2] * dst->ne[3];
    float epsilon = 0.0f;
    memcpy(&epsilon, o->op_params, sizeof(float));
    const HVX_Vector eps2_v = hvx_vec_splat_f32(epsilon * epsilon);

    if (ne0 == 128) {
        const bool is_contig =
            src0->nb[2] == (size_t)src0->ne[1] * src0->nb[1] &&
            src0->nb[3] == (size_t)src0->ne[2] * src0->nb[2] &&
            dst->nb[2]  == (size_t)dst->ne[1]  * dst->nb[1]  &&
            dst->nb[3]  == (size_t)dst->ne[2]  * dst->nb[2];
        const bool src_aligned = is_contig && ((((uintptr_t)src0->data) | src0->nb[1]) & 127u) == 0u;
        const bool dst_aligned = is_contig && ((((uintptr_t)dst->data)  | dst->nb[1])  & 127u) == 0u;

        if (is_contig) {
            const uint32_t r_first = nrows * ith / nth;
            const uint32_t r_last  = nrows * (ith + 1u) / nth;
            if (r_first < r_last && src0->nb[1] <= 65535u) {
                const uint32_t init = (r_last - r_first < 8u) ? (r_last - r_first) : 8u;
                Q6_l2fetch_AP((void *)((uintptr_t)src0->data + (size_t)r_first * src0->nb[1]),
                              Q6_P_combine_RR((uint32_t)src0->nb[1], Q6_R_combine_RlRl(512u, init)));
            }
            uint32_t r = r_first;
            for (; r + 4u <= r_last; r += 4u) {
                if (((r - r_first) & 3u) == 0u && r + 8u < r_last && src0->nb[1] <= 65535u) {
                    const uint32_t rem = r_last - (r + 8u);
                    const uint32_t fetch_n = rem < 8u ? rem : 8u;
                    Q6_l2fetch_AP((void *)((uintptr_t)src0->data + (size_t)(r + 8u) * src0->nb[1]),
                                  Q6_P_combine_RR((uint32_t)src0->nb[1], Q6_R_combine_RlRl(512u, fetch_n)));
                }
                HVX_Vector_x4 acc;
                #pragma unroll
                for (unsigned m = 0u; m < 4u; ++m) {
                    const float *px = (const float *)((uintptr_t)src0->data + (size_t)(r + m) * src0->nb[1]);
                    const HVX_Vector v0 = src_aligned ? ((const HVX_Vector *)px)[0] : *(const HVX_UVector *)(px + 0);
                    const HVX_Vector v1 = src_aligned ? ((const HVX_Vector *)px)[1] : *(const HVX_UVector *)(px + 32);
                    const HVX_Vector v2 = src_aligned ? ((const HVX_Vector *)px)[2] : *(const HVX_UVector *)(px + 64);
                    const HVX_Vector v3 = src_aligned ? ((const HVX_Vector *)px)[3] : *(const HVX_UVector *)(px + 96);
                    HVX_Vector sv = Q6_Vqf32_vadd_Vqf32Vqf32(
                        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(v0, v0), Q6_Vqf32_vmpy_VsfVsf(v1, v1)),
                        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(v2, v2), Q6_Vqf32_vmpy_VsfVsf(v3, v3)));
                    acc.v[m] = Q6_Vsf_equals_Vqf32(sv);
                }
                const HVX_Vector sum4 = hvx_vec_reduce_sum_f32x4(acc);
                const HVX_Vector scale4 = (epsilon > 0.0f)
                    ? hvx_vec_rsqrt_f32(Q6_Vsf_vmax_VsfVsf(sum4, eps2_v))
                    : Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(sum4, Q6_V_vzero()), Q6_V_vzero(), hvx_vec_rsqrt_f32(sum4));
                #pragma unroll
                for (unsigned m = 0u; m < 4u; ++m) {
                    const float *px = (const float *)((uintptr_t)src0->data + (size_t)(r + m) * src0->nb[1]);
                    float *pd = (float *)((uintptr_t)dst->data + (size_t)(r + m) * dst->nb[1]);
                    const HVX_Vector sv = Q6_V_vsplat_R(Q6_R_vextract_VR(scale4, m * 4u));
                    const HVX_Vector v0 = src_aligned ? ((const HVX_Vector *)px)[0] : *(const HVX_UVector *)(px + 0);
                    const HVX_Vector v1 = src_aligned ? ((const HVX_Vector *)px)[1] : *(const HVX_UVector *)(px + 32);
                    const HVX_Vector v2 = src_aligned ? ((const HVX_Vector *)px)[2] : *(const HVX_UVector *)(px + 64);
                    const HVX_Vector v3 = src_aligned ? ((const HVX_Vector *)px)[3] : *(const HVX_UVector *)(px + 96);
                    const HVX_Vector o0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v0, sv));
                    const HVX_Vector o1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v1, sv));
                    const HVX_Vector o2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v2, sv));
                    const HVX_Vector o3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v3, sv));
                    if (dst_aligned) {
                        ((HVX_Vector *)pd)[0] = o0; ((HVX_Vector *)pd)[1] = o1;
                        ((HVX_Vector *)pd)[2] = o2; ((HVX_Vector *)pd)[3] = o3;
                    } else {
                        *(HVX_UVector *)(pd + 0)  = o0; *(HVX_UVector *)(pd + 32) = o1;
                        *(HVX_UVector *)(pd + 64) = o2; *(HVX_UVector *)(pd + 96) = o3;
                    }
                }
            }
            for (; r < r_last; ++r) {
                const float *px = (const float *)((uintptr_t)src0->data + (size_t)r * src0->nb[1]);
                float *pd = (float *)((uintptr_t)dst->data + (size_t)r * dst->nb[1]);
                const HVX_Vector v0 = src_aligned ? ((const HVX_Vector *)px)[0] : *(const HVX_UVector *)(px + 0);
                const HVX_Vector v1 = src_aligned ? ((const HVX_Vector *)px)[1] : *(const HVX_UVector *)(px + 32);
                const HVX_Vector v2 = src_aligned ? ((const HVX_Vector *)px)[2] : *(const HVX_UVector *)(px + 64);
                const HVX_Vector v3 = src_aligned ? ((const HVX_Vector *)px)[3] : *(const HVX_UVector *)(px + 96);
                HVX_Vector sum_v = Q6_Vqf32_vmpy_VsfVsf(v0, v0);
                sum_v = Q6_Vqf32_vadd_Vqf32Vqf32(sum_v, Q6_Vqf32_vmpy_VsfVsf(v1, v1));
                sum_v = Q6_Vqf32_vadd_Vqf32Vqf32(sum_v, Q6_Vqf32_vmpy_VsfVsf(v2, v2));
                sum_v = Q6_Vqf32_vadd_Vqf32Vqf32(sum_v, Q6_Vqf32_vmpy_VsfVsf(v3, v3));
                const HVX_Vector sum_sf  = hvx_vec_reduce_sum_f32(Q6_Vsf_equals_Vqf32(sum_v));
                const HVX_Vector denom2  = Q6_Vsf_vmax_VsfVsf(sum_sf, eps2_v);
                const HVX_Vector scale_v = (epsilon > 0.0f)
                    ? hvx_vec_rsqrt_f32(denom2)
                    : Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(sum_sf, Q6_V_vzero()), Q6_V_vzero(), hvx_vec_rsqrt_f32(sum_sf));
                const HVX_Vector o0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v0, scale_v));
                const HVX_Vector o1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v1, scale_v));
                const HVX_Vector o2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v2, scale_v));
                const HVX_Vector o3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v3, scale_v));
                if (dst_aligned) {
                    ((HVX_Vector *)pd)[0] = o0; ((HVX_Vector *)pd)[1] = o1;
                    ((HVX_Vector *)pd)[2] = o2; ((HVX_Vector *)pd)[3] = o3;
                } else {
                    *(HVX_UVector *)(pd + 0)  = o0; *(HVX_UVector *)(pd + 32) = o1;
                    *(HVX_UVector *)(pd + 64) = o2; *(HVX_UVector *)(pd + 96) = o3;
                }
            }
            return;
        }
        if (src0->nb[1] == 512u && dst->nb[1] == 512u && src0->ne[3] == 1u && (src0->ne[1] % 4u) == 0u) {
            const uint32_t ne1 = src0->ne[1], ne2 = src0->ne[2];
            const uint32_t i2_first = ne2 * ith / nth, i2_last = ne2 * (ith + 1u) / nth;
            if (i2_first >= i2_last) return;
            const bool s_al = ((((uintptr_t)src0->data) | src0->nb[2]) & 127u) == 0u;
            const bool d_al = ((((uintptr_t)dst->data)  | dst->nb[2])  & 127u) == 0u;
            const bool use_nt = d_al && !aux_tensors_overlap(src0, dst) && ne2 >= 8u;
            const uint32_t fetch_l = (ne1 * 4u < 255u) ? (ne1 * 4u) : 255u;
            if (fetch_l > 0u) {
                Q6_l2fetch_AP((void *)((uintptr_t)src0->data + (size_t)i2_first * src0->nb[2]),
                              Q6_P_combine_RR(128, Q6_R_combine_RlRl(128, fetch_l)));
            }
            for (uint32_t i2 = i2_first; i2 < i2_last; ++i2) {
                if (i2 + 1u < i2_last && fetch_l > 0u) {
                    Q6_l2fetch_AP((void *)((uintptr_t)src0->data + (size_t)(i2 + 1u) * src0->nb[2]),
                                  Q6_P_combine_RR(128, Q6_R_combine_RlRl(128, fetch_l)));
                }
                const uintptr_t sp_base = (uintptr_t)src0->data + (size_t)i2 * src0->nb[2];
                const uintptr_t dp_base = (uintptr_t)dst->data  + (size_t)i2 * dst->nb[2];
                for (uint32_t i1 = 0u; i1 < ne1; i1 += 4u) {
                    HVX_Vector_x4 acc;
                    #pragma unroll
                    for (unsigned m = 0u; m < 4u; ++m) {
                        const float *px = (const float *)(sp_base + (size_t)(i1 + m) * 512u);
                        const HVX_Vector v0 = s_al ? ((const HVX_Vector *)px)[0] : *(const HVX_UVector *)(px + 0);
                        const HVX_Vector v1 = s_al ? ((const HVX_Vector *)px)[1] : *(const HVX_UVector *)(px + 32);
                        const HVX_Vector v2 = s_al ? ((const HVX_Vector *)px)[2] : *(const HVX_UVector *)(px + 64);
                        const HVX_Vector v3 = s_al ? ((const HVX_Vector *)px)[3] : *(const HVX_UVector *)(px + 96);
                        HVX_Vector sv = Q6_Vqf32_vadd_Vqf32Vqf32(
                            Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(v0, v0), Q6_Vqf32_vmpy_VsfVsf(v1, v1)),
                            Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(v2, v2), Q6_Vqf32_vmpy_VsfVsf(v3, v3)));
                        acc.v[m] = Q6_Vsf_equals_Vqf32(sv);
                    }
                    const HVX_Vector sum4 = hvx_vec_reduce_sum_f32x4(acc);
                    const HVX_Vector scale4 = (epsilon > 0.0f)
                        ? hvx_vec_rsqrt_f32(Q6_Vsf_vmax_VsfVsf(sum4, eps2_v))
                        : Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(sum4, Q6_V_vzero()), Q6_V_vzero(), hvx_vec_rsqrt_f32(sum4));
                    #pragma unroll
                    for (unsigned m = 0u; m < 4u; ++m) {
                        const float *px = (const float *)(sp_base + (size_t)(i1 + m) * 512u);
                        float *pd       = (float *)(dp_base + (size_t)(i1 + m) * 512u);
                        const HVX_Vector sv = Q6_V_vsplat_R(Q6_R_vextract_VR(scale4, m * 4u));
                        const HVX_Vector v0 = s_al ? ((const HVX_Vector *)px)[0] : *(const HVX_UVector *)(px + 0);
                        const HVX_Vector v1 = s_al ? ((const HVX_Vector *)px)[1] : *(const HVX_UVector *)(px + 32);
                        const HVX_Vector v2 = s_al ? ((const HVX_Vector *)px)[2] : *(const HVX_UVector *)(px + 64);
                        const HVX_Vector v3 = s_al ? ((const HVX_Vector *)px)[3] : *(const HVX_UVector *)(px + 96);
                        const HVX_Vector o0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v0, sv));
                        const HVX_Vector o1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v1, sv));
                        const HVX_Vector o2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v2, sv));
                        const HVX_Vector o3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v3, sv));
                        if (use_nt) {
                            HVX_Vector * restrict vd = (HVX_Vector *)pd;
                            __builtin_nontemporal_store(o0, &vd[0]);
                            __builtin_nontemporal_store(o1, &vd[1]);
                            __builtin_nontemporal_store(o2, &vd[2]);
                            __builtin_nontemporal_store(o3, &vd[3]);
                        } else if (d_al) {
                            ((HVX_Vector *)pd)[0] = o0; ((HVX_Vector *)pd)[1] = o1;
                            ((HVX_Vector *)pd)[2] = o2; ((HVX_Vector *)pd)[3] = o3;
                        } else {
                            *(HVX_UVector *)(pd + 0)  = o0; *(HVX_UVector *)(pd + 32) = o1;
                            *(HVX_UVector *)(pd + 64) = o2; *(HVX_UVector *)(pd + 96) = o3;
                        }
                    }
                }
            }
            return;
        }
        for (uint32_t r = ith; r < nrows; r += nth) {
            if (r + nth < nrows) {
                Q6_l2fetch_AP((void *)((uintptr_t)src0->data + aux_row_offset(src0, r + nth)),
                              Q6_P_combine_RR(128, Q6_R_combine_RlRl(128, 4)));
            }
            const float *px = (const float *)((uintptr_t)src0->data + aux_row_offset(src0, r));
            float *pd       = (float *)((uintptr_t)dst->data  + aux_row_offset(dst, r));
            const HVX_Vector v0 = *(const HVX_UVector *)(px + 0);
            const HVX_Vector v1 = *(const HVX_UVector *)(px + 32);
            const HVX_Vector v2 = *(const HVX_UVector *)(px + 64);
            const HVX_Vector v3 = *(const HVX_UVector *)(px + 96);
            HVX_Vector sum_v = Q6_Vqf32_vmpy_VsfVsf(v0, v0);
            sum_v = Q6_Vqf32_vadd_Vqf32Vqf32(sum_v, Q6_Vqf32_vmpy_VsfVsf(v1, v1));
            sum_v = Q6_Vqf32_vadd_Vqf32Vqf32(sum_v, Q6_Vqf32_vmpy_VsfVsf(v2, v2));
            sum_v = Q6_Vqf32_vadd_Vqf32Vqf32(sum_v, Q6_Vqf32_vmpy_VsfVsf(v3, v3));
            const HVX_Vector sum_sf  = hvx_vec_reduce_sum_f32(Q6_Vsf_equals_Vqf32(sum_v));
            const HVX_Vector denom2  = Q6_Vsf_vmax_VsfVsf(sum_sf, eps2_v);
            const HVX_Vector scale_v = (epsilon > 0.0f)
                ? hvx_vec_rsqrt_f32(denom2)
                : Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(sum_sf, Q6_V_vzero()), Q6_V_vzero(), hvx_vec_rsqrt_f32(sum_sf));
            *(HVX_UVector *)(pd + 0)  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v0, scale_v));
            *(HVX_UVector *)(pd + 32) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v1, scale_v));
            *(HVX_UVector *)(pd + 64) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v2, scale_v));
            *(HVX_UVector *)(pd + 96) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v3, scale_v));
        }
        return;
    }

    float tmp[512] __attribute__((aligned(128)));
    const uint32_t aligned_words = (ne0 + 31u) & ~31u;
    for (uint32_t r = ith; r < nrows; r += nth) {
        const float *px = (const float *)((uintptr_t)src0->data + aux_row_offset(src0, r));
        float *pd = (float *)((uintptr_t)dst->data + aux_row_offset(dst, r));
        aux_copy_f32_direct(tmp, px, ne0);
        if (aligned_words > ne0) {
            memset(tmp + ne0, 0, (size_t)(aligned_words - ne0) * 4);
        }
        hvx_fast_l2_norm_f32((const uint8_t *)tmp, (uint8_t *)tmp, (int)ne0, epsilon);
        aux_copy_f32_direct(pd, tmp, ne0);
    }
}

static bool aux_flat_contiguous(const struct htp_tensor *t) {
    if (t->nb[0] != 4u) return false;
    if (t->nb[1] != (uint64_t)t->ne[0] * 4u) return false;
    if (t->nb[2] != (uint64_t)t->ne[1] * t->nb[1]) return false;
    if (t->nb[3] != (uint64_t)t->ne[2] * t->nb[2]) return false;
    return true;
}

static inline HVX_Vector aux_softplus_vec(HVX_Vector x) {
    const HVX_Vector zero   = Q6_V_vzero();
    const HVX_Vector half_v = hvx_vec_splat_f32(0.5f);
    const HVX_Vector one_v  = hvx_vec_splat_f32(1.0f);
    const HVX_Vector two_v  = hvx_vec_splat_f32(2.0f);
    const HVX_Vector c3_v   = hvx_vec_splat_f32(1.0f / 3.0f);
    const HVX_Vector c5_v   = hvx_vec_splat_f32(1.0f / 5.0f);
    const HVX_Vector c7_v   = hvx_vec_splat_f32(1.0f / 7.0f);
    const HVX_Vector c9_v   = hvx_vec_splat_f32(1.0f / 9.0f);

    const HVX_Vector u     = hvx_vec_exp_neg_abs_f32(x);
    const HVX_Vector e     = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(half_v, u));
    const HVX_Vector denom = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(one_v, e));
    const HVX_Vector y     = hvx_sigmoid_inverse_one_plus_e(e, denom);
    const HVX_Vector t     = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(e, y));
    const HVX_Vector t2    = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(t, t));

    HVX_Vector poly = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(t2, c9_v), c7_v));
    poly = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(t2, poly), c5_v));
    poly = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(t2, poly), c3_v));
    poly = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(t2, poly), one_v));
    const HVX_Vector lp    = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(two_v, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(t, poly))));
    const HVX_Vector pos_x = Q6_Vsf_vmax_VsfVsf(x, zero);
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(pos_x, lp));
}

static void unary_sigmoid_flat_worker(unsigned nth, unsigned ith, void *data) {
    struct htp_ops_context *o = data;
    const struct htp_tensor *src0 = o->src[0], *dst = o->dst;
    const float * restrict x = (const float *)(uintptr_t)src0->data;
    float * restrict y       = (float *)(uintptr_t)dst->data;
    const size_t total_elems = (size_t)dst->ne[0] * dst->ne[1] * dst->ne[2] * dst->ne[3];
    const size_t total_vecs  = total_elems / 32u;
    const size_t v0 = (total_vecs * ith) / nth, v1 = (total_vecs * (ith + 1u)) / nth;
    const bool aligned = ((((uintptr_t)x | (uintptr_t)y) & 127u) == 0u);
    const bool use_nt  = aligned && total_vecs >= 512u && !aux_tensors_overlap(src0, dst);
    const HVX_Vector one     = hvx_vec_splat_f32(1.0f);
    const HVX_Vector max_exp = hvx_vec_splat_f32(87.0f);
    const HVX_Vector min_exp = hvx_vec_splat_f32(-87.0f);

    if (v0 < v1) {
        const size_t init = (v1 - v0 < 16u) ? (v1 - v0) : 16u;
        Q6_l2fetch_AP((void *)(x + v0 * 32u), Q6_P_combine_RR(128u, Q6_R_combine_RlRl(128u, init)));
    }
    if (aligned) {
        const HVX_Vector * restrict vx = (const HVX_Vector *)x;
        HVX_Vector * restrict vy       = (HVX_Vector *)y;
        #pragma clang loop unroll(disable)
        for (size_t j = v0; j < v1; ++j) {
            if (((j - v0) & 15u) == 0u && j + 16u < v1) {
                const size_t rem = v1 - (j + 16u);
                Q6_l2fetch_AP((void *)(vx + j + 16u), Q6_P_combine_RR(128u, Q6_R_combine_RlRl(128u, rem < 16u ? rem : 16u)));
            }
            const HVX_Vector out = hvx_vec_fast_sigmoid_f32_guard(vx[j], one, max_exp, min_exp);
            if (use_nt) __builtin_nontemporal_store(out, &vy[j]);
            else vy[j] = out;
        }
    } else {
        #pragma clang loop unroll(disable)
        for (size_t j = v0; j < v1; ++j) {
            if (((j - v0) & 15u) == 0u && j + 16u < v1) {
                const size_t rem = v1 - (j + 16u);
                Q6_l2fetch_AP((void *)(x + (j + 16u) * 32u), Q6_P_combine_RR(128u, Q6_R_combine_RlRl(128u, rem < 16u ? rem : 16u)));
            }
            *(HVX_UVector *)(y + j * 32u) = hvx_vec_fast_sigmoid_f32_guard(*(const HVX_UVector *)(x + j * 32u), one, max_exp, min_exp);
        }
    }
    if (ith + 1u == nth && (total_elems & 31u) != 0u) {
        for (size_t k = total_vecs * 32u; k < total_elems; ++k) {
            const float xv = x[k];
            y[k] = (xv > 87.0f) ? 1.0f : (xv < -87.0f ? 0.0f : 1.0f / (1.0f + expf(-xv)));
        }
    }
}

static void unary_softplus_flat_worker(unsigned nth, unsigned ith, void *data) {
    struct htp_ops_context *o = data;
    const struct htp_tensor *src0 = o->src[0], *dst = o->dst;
    const float * restrict x = (const float *)(uintptr_t)src0->data;
    float * restrict y       = (float *)(uintptr_t)dst->data;
    const size_t total_elems = (size_t)dst->ne[0] * dst->ne[1] * dst->ne[2] * dst->ne[3];
    const size_t total_vecs  = total_elems / 32u;
    const size_t v0 = (total_vecs * ith) / nth, v1 = (total_vecs * (ith + 1u)) / nth;
    const bool aligned = ((((uintptr_t)x | (uintptr_t)y) & 127u) == 0u);
    const bool use_nt  = aligned && total_vecs >= 512u && !aux_tensors_overlap(src0, dst);

    if (v0 < v1) {
        const size_t init = (v1 - v0 < 16u) ? (v1 - v0) : 16u;
        Q6_l2fetch_AP((void *)(x + v0 * 32u), Q6_P_combine_RR(128u, Q6_R_combine_RlRl(128u, init)));
    }
    if (aligned) {
        const HVX_Vector * restrict vx = (const HVX_Vector *)x;
        HVX_Vector * restrict vy       = (HVX_Vector *)y;
        #pragma clang loop unroll(disable)
        for (size_t j = v0; j < v1; ++j) {
            if (((j - v0) & 15u) == 0u && j + 16u < v1) {
                const size_t rem = v1 - (j + 16u);
                Q6_l2fetch_AP((void *)(vx + j + 16u), Q6_P_combine_RR(128u, Q6_R_combine_RlRl(128u, rem < 16u ? rem : 16u)));
            }
            const HVX_Vector out = aux_softplus_vec(vx[j]);
            if (use_nt) __builtin_nontemporal_store(out, &vy[j]);
            else vy[j] = out;
        }
    } else {
        #pragma clang loop unroll(disable)
        for (size_t j = v0; j < v1; ++j) {
            if (((j - v0) & 15u) == 0u && j + 16u < v1) {
                const size_t rem = v1 - (j + 16u);
                Q6_l2fetch_AP((void *)(x + (j + 16u) * 32u), Q6_P_combine_RR(128u, Q6_R_combine_RlRl(128u, rem < 16u ? rem : 16u)));
            }
            *(HVX_UVector *)(y + j * 32u) = aux_softplus_vec(*(const HVX_UVector *)(x + j * 32u));
        }
    }
    if (ith + 1u == nth && (total_elems & 31u) != 0u) {
        for (size_t k = total_vecs * 32u; k < total_elems; ++k) {
            const float xv = x[k];
            y[k] = (xv > 20.0f) ? xv : logf(1.0f + expf(xv));
        }
    }
}

int op_bonsai_unary_direct(struct htp_ops_context *o) {
    if (!(o->ctx->tuning_flags & BONSAI_AUX_DIRECT)) {
        return HTP_STATUS_NO_SUPPORT;
    }
    const struct htp_tensor *src0 = o->src[0], *dst = o->dst;
    if (!src0 || !dst || src0->type != HTP_TYPE_F32 || dst->type != HTP_TYPE_F32 ||
        src0->nb[0] != 4 || dst->nb[0] != 4) {
        return HTP_STATUS_NO_SUPPORT;
    }
    for (unsigned d = 0; d < 4; ++d) {
        if (src0->ne[d] != dst->ne[d]) return HTP_STATUS_NO_SUPPORT;
    }
    if (o->op == HTP_OP_L2_NORM) {
        if (dst->ne[0] > 512 || aux_partial_overlap(src0, dst)) return HTP_STATUS_NO_SUPPORT;
        if (o->flags & HTP_OPFLAGS_SKIP_COMPUTE) return HTP_STATUS_OK;

        o->ctx->tl2_op_preserves_vtcm = true;
        const uint32_t nrows = dst->ne[1] * dst->ne[2] * dst->ne[3];
        const uint32_t nth = o->n_threads < (nrows ? nrows : 1) ? o->n_threads : (nrows ? nrows : 1);
        work_queue_run(o->ctx->work_queue, unary_l2_norm_direct_worker, o, nth);
        return HTP_STATUS_OK;
    }
    if (o->op == HTP_OP_UNARY_SIGMOID || o->op == HTP_OP_UNARY_SOFTPLUS) {
        if (!aux_flat_contiguous(src0) || !aux_flat_contiguous(dst) || aux_partial_overlap(src0, dst)) {
            return HTP_STATUS_NO_SUPPORT;
        }
        if (o->flags & HTP_OPFLAGS_SKIP_COMPUTE) return HTP_STATUS_OK;

        o->ctx->tl2_op_preserves_vtcm = true;
        const size_t total_elems = (size_t)dst->ne[0] * dst->ne[1] * dst->ne[2] * dst->ne[3];
        const size_t total_vecs  = total_elems / 32u;
        const uint32_t nth = (total_vecs >= 4u) ? o->n_threads : 1u;
        work_queue_run(
            o->ctx->work_queue,
            (o->op == HTP_OP_UNARY_SIGMOID) ? unary_sigmoid_flat_worker : unary_softplus_flat_worker,
            o, nth);
        return HTP_STATUS_OK;
    }
    return HTP_STATUS_NO_SUPPORT;
}
