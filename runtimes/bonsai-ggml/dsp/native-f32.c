/* Keep the small, non-ternary SSM alpha/beta projections in float32. */
#include <string.h>
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#include "htp-ctx.h"
#include "hvx-utils.h"
#include "work-queue.h"

static void dense_f32(unsigned nth,unsigned ith,void *data) {
    struct htp_ops_context *o=data;
    const struct htp_tensor *w=o->src[0],*x=o->src[1],*out=o->dst;
    const unsigned k=w->ne[0],m=w->ne[1],batch=x->ne[1];
    const unsigned pref_lines=k/32>64 ? 64 : k/32;
    if(batch>=4) {
        for(unsigned t0=ith*8u;t0<batch;t0+=nth*8u) {
            const unsigned cur=(batch-t0)<8u ? (batch-t0) : 8u;
            if(t0+nth*8u<batch && pref_lines) {
                const unsigned nt0=t0+nth*8u;
                const unsigned ncur=(batch-nt0)<8u ? (batch-nt0) : 8u;
                for(unsigned q=0;q<ncur;++q) {
                    Q6_l2fetch_AP((void *)((uintptr_t)x->data+(size_t)(nt0+q)*x->nb[1]),
                                  Q6_P_combine_RR(128,Q6_R_combine_RlRl(128,pref_lines)));
                }
            }
            for(unsigned r=0;r<m;++r) {
                const float *a=(const float *)((uintptr_t)w->data+(size_t)r*w->nb[1]);
                if(cur==8u) {
                    const float *b0=(const float *)((uintptr_t)x->data+(size_t)(t0+0u)*x->nb[1]);
                    const float *b1=(const float *)((uintptr_t)x->data+(size_t)(t0+1u)*x->nb[1]);
                    const float *b2=(const float *)((uintptr_t)x->data+(size_t)(t0+2u)*x->nb[1]);
                    const float *b3=(const float *)((uintptr_t)x->data+(size_t)(t0+3u)*x->nb[1]);
                    const float *b4=(const float *)((uintptr_t)x->data+(size_t)(t0+4u)*x->nb[1]);
                    const float *b5=(const float *)((uintptr_t)x->data+(size_t)(t0+5u)*x->nb[1]);
                    const float *b6=(const float *)((uintptr_t)x->data+(size_t)(t0+6u)*x->nb[1]);
                    const float *b7=(const float *)((uintptr_t)x->data+(size_t)(t0+7u)*x->nb[1]);
                    HVX_Vector_x4 lo={{{0}}},hi={{{0}}};
                    for(unsigned j=0;j<k;j+=32u) {
                        const HVX_Vector av=*(const HVX_UVector *)(a+j);
                        lo.v[0]=Q6_Vqf32_vadd_Vqf32Vqf32(lo.v[0],Q6_Vqf32_vmpy_VsfVsf(av,*(const HVX_UVector *)(b0+j)));
                        lo.v[1]=Q6_Vqf32_vadd_Vqf32Vqf32(lo.v[1],Q6_Vqf32_vmpy_VsfVsf(av,*(const HVX_UVector *)(b1+j)));
                        lo.v[2]=Q6_Vqf32_vadd_Vqf32Vqf32(lo.v[2],Q6_Vqf32_vmpy_VsfVsf(av,*(const HVX_UVector *)(b2+j)));
                        lo.v[3]=Q6_Vqf32_vadd_Vqf32Vqf32(lo.v[3],Q6_Vqf32_vmpy_VsfVsf(av,*(const HVX_UVector *)(b3+j)));
                        hi.v[0]=Q6_Vqf32_vadd_Vqf32Vqf32(hi.v[0],Q6_Vqf32_vmpy_VsfVsf(av,*(const HVX_UVector *)(b4+j)));
                        hi.v[1]=Q6_Vqf32_vadd_Vqf32Vqf32(hi.v[1],Q6_Vqf32_vmpy_VsfVsf(av,*(const HVX_UVector *)(b5+j)));
                        hi.v[2]=Q6_Vqf32_vadd_Vqf32Vqf32(hi.v[2],Q6_Vqf32_vmpy_VsfVsf(av,*(const HVX_UVector *)(b6+j)));
                        hi.v[3]=Q6_Vqf32_vadd_Vqf32Vqf32(hi.v[3],Q6_Vqf32_vmpy_VsfVsf(av,*(const HVX_UVector *)(b7+j)));
                    }
                    #pragma unroll
                    for(unsigned q=0;q<4u;++q) {
                        lo.v[q]=Q6_Vsf_equals_Vqf32(lo.v[q]);
                        hi.v[q]=Q6_Vsf_equals_Vqf32(hi.v[q]);
                    }
                    float s[8] __attribute__((aligned(128)));
                    hvx_vec_store_u(s+0,16,hvx_vec_reduce_sum_f32x4(lo));
                    hvx_vec_store_u(s+4,16,hvx_vec_reduce_sum_f32x4(hi));
                    for(unsigned q=0;q<8u;++q) *(float *)((uintptr_t)out->data+(size_t)(t0+q)*out->nb[1]+r*4u)=s[q];
                } else {
                    HVX_Vector acc[8];
                    for(unsigned q=0;q<cur;++q) acc[q]=Q6_V_vzero();
                    for(unsigned j=0;j<k;j+=32u) {
                        const HVX_Vector av=*(const HVX_UVector *)(a+j);
                        for(unsigned q=0;q<cur;++q) {
                            const float *bq=(const float *)((uintptr_t)x->data+(size_t)(t0+q)*x->nb[1]);
                            acc[q]=Q6_Vqf32_vadd_Vqf32Vqf32(acc[q],Q6_Vqf32_vmpy_VsfVsf(av,*(const HVX_UVector *)(bq+j)));
                        }
                    }
                    for(unsigned q=0;q<cur;++q) {
                        HVX_Vector v=acc[q];
                        for(unsigned shift=4u;shift<128u;shift<<=1) v=Q6_Vqf32_vadd_Vqf32Vqf32(v,Q6_V_vror_VR(v,shift));
                        const uint32_t bits=Q6_R_vextract_VR(Q6_Vsf_equals_Vqf32(v),0);
                        memcpy((void *)((uintptr_t)out->data+(size_t)(t0+q)*out->nb[1]+r*4u),&bits,4);
                    }
                }
            }
        }
        return;
    }
    if(batch==1 && (k%32u)==0u) {
        const unsigned r_first=m*ith/nth,r_last=m*(ith+1u)/nth;
        const float *b=(const float *)(uintptr_t)x->data;
        const bool a_aligned=((((uintptr_t)w->data)|w->nb[1])&127u)==0u;
        const bool b_aligned=(((uintptr_t)b)&127u)==0u;
        unsigned r=r_first;
        if(r+4u<=r_last && pref_lines && w->nb[1]<=65535u) {
            Q6_l2fetch_AP((void *)((uintptr_t)w->data+(size_t)r*w->nb[1]),
                          Q6_P_combine_RR(w->nb[1],Q6_R_combine_RlRl(pref_lines*128u,4u)));
        }
        for(;r+4u<=r_last;r+=4u) {
            const float *a0=(const float *)((uintptr_t)w->data+(size_t)(r+0u)*w->nb[1]);
            const float *a1=(const float *)((uintptr_t)w->data+(size_t)(r+1u)*w->nb[1]);
            const float *a2=(const float *)((uintptr_t)w->data+(size_t)(r+2u)*w->nb[1]);
            const float *a3=(const float *)((uintptr_t)w->data+(size_t)(r+3u)*w->nb[1]);
            if(r+4u<r_last && pref_lines && w->nb[1]<=65535u) {
                const unsigned n_next=(r_last-(r+4u)<4u) ? (r_last-(r+4u)) : 4u;
                Q6_l2fetch_AP((void *)((uintptr_t)w->data+(size_t)(r+4u)*w->nb[1]),
                              Q6_P_combine_RR(w->nb[1],Q6_R_combine_RlRl(pref_lines*128u,n_next)));
            }
            HVX_Vector_x4 acc={{{0}}};
            for(unsigned j=0;j<k;j+=32) {
                const HVX_Vector bv=b_aligned ? *(const HVX_Vector *)(b+j) : *(const HVX_UVector *)(b+j);
                const HVX_Vector v0=a_aligned ? __builtin_nontemporal_load((const HVX_Vector *)(a0+j)) : *(const HVX_UVector *)(a0+j);
                const HVX_Vector v1=a_aligned ? __builtin_nontemporal_load((const HVX_Vector *)(a1+j)) : *(const HVX_UVector *)(a1+j);
                const HVX_Vector v2=a_aligned ? __builtin_nontemporal_load((const HVX_Vector *)(a2+j)) : *(const HVX_UVector *)(a2+j);
                const HVX_Vector v3=a_aligned ? __builtin_nontemporal_load((const HVX_Vector *)(a3+j)) : *(const HVX_UVector *)(a3+j);
                acc.v[0]=Q6_Vqf32_vadd_Vqf32Vqf32(acc.v[0],Q6_Vqf32_vmpy_VsfVsf(v0,bv));
                acc.v[1]=Q6_Vqf32_vadd_Vqf32Vqf32(acc.v[1],Q6_Vqf32_vmpy_VsfVsf(v1,bv));
                acc.v[2]=Q6_Vqf32_vadd_Vqf32Vqf32(acc.v[2],Q6_Vqf32_vmpy_VsfVsf(v2,bv));
                acc.v[3]=Q6_Vqf32_vadd_Vqf32Vqf32(acc.v[3],Q6_Vqf32_vmpy_VsfVsf(v3,bv));
            }
            #pragma unroll
            for(unsigned q=0;q<4u;++q) acc.v[q]=Q6_Vsf_equals_Vqf32(acc.v[q]);
            hvx_vec_store_u((float *)(uintptr_t)out->data+r,16,hvx_vec_reduce_sum_f32x4(acc));
        }
        for(;r<r_last;++r) {
            const float *a=(const float *)((uintptr_t)w->data+(size_t)r*w->nb[1]);
            HVX_Vector acc=Q6_V_vzero();
            for(unsigned j=0;j<k;j+=32) {
                const HVX_Vector bv=b_aligned ? *(const HVX_Vector *)(b+j) : *(const HVX_UVector *)(b+j);
                const HVX_Vector av=a_aligned ? __builtin_nontemporal_load((const HVX_Vector *)(a+j)) : *(const HVX_UVector *)(a+j);
                acc=Q6_Vqf32_vadd_Vqf32Vqf32(acc,Q6_Vqf32_vmpy_VsfVsf(av,bv));
            }
            for(unsigned shift=4;shift<128;shift<<=1) acc=Q6_Vqf32_vadd_Vqf32Vqf32(acc,Q6_V_vror_VR(acc,shift));
            const uint32_t bits=Q6_R_vextract_VR(Q6_Vsf_equals_Vqf32(acc),0);
            memcpy((void *)((uintptr_t)out->data+r*4u),&bits,4);
        }
        return;
    }
    for(unsigned t=0;t<batch;++t) for(unsigned r=ith;r<m;r+=nth) {
        const float *a=(const float *)((uintptr_t)w->data+(size_t)r*w->nb[1]);
        const float *b=(const float *)((uintptr_t)x->data+(size_t)t*x->nb[1]);
        if(r+nth<m && pref_lines) Q6_l2fetch_AP((void *)((uintptr_t)w->data+(size_t)(r+nth)*w->nb[1]),Q6_P_combine_RR(128,Q6_R_combine_RlRl(128,pref_lines)));
        HVX_Vector acc=Q6_V_vzero();
        for(unsigned j=0;j<k;j+=32) {
            const HVX_Vector av=*(const HVX_UVector *)(a+j),bv=*(const HVX_UVector *)(b+j);
            acc=Q6_Vqf32_vadd_Vqf32Vqf32(acc,Q6_Vqf32_vmpy_VsfVsf(av,bv));
        }
        for(unsigned shift=4;shift<128;shift<<=1) acc=Q6_Vqf32_vadd_Vqf32Vqf32(acc,Q6_V_vror_VR(acc,shift));
        const HVX_Vector sum=Q6_Vsf_equals_Vqf32(acc);
        const uint32_t bits=Q6_R_vextract_VR(sum,0);
        memcpy((void *)((uintptr_t)out->data+(size_t)t*out->nb[1]+r*4),&bits,4);
    }
}
int op_bonsai_f32(struct htp_ops_context *o) {
    if(o->flags&HTP_OPFLAGS_SKIP_COMPUTE) return HTP_STATUS_OK;
    o->ctx->tl2_op_preserves_vtcm=true;
    work_queue_run(o->ctx->work_queue,dense_f32,o,o->n_threads);
    return HTP_STATUS_OK;
}
