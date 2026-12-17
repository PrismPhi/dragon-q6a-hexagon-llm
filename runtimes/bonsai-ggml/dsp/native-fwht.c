/* Normalized Sylvester Hadamard transform, matching Prism's CPU FWHT.
 * The GGML Hadamard hint is set only after Prism validates the rotation.
 */
#include <math.h>
#include <stdint.h>
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#include "htp-ctx.h"
#include "work-queue.h"
#include "../include/bonsai-layout.h"

static const uint32_t lane[32] __attribute__((aligned(128))) = {
    0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,
    16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
};
static inline HVX_Vector fwht_add(HVX_Vector a,HVX_Vector b) {
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(a,b));
}
static inline HVX_Vector fwht_sub(HVX_Vector a,HVX_Vector b) {
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(a,b));
}
static inline HVX_Vector fwht_intra32(HVX_Vector v,HVX_Vector vs,
        HVX_VectorPred p1,HVX_VectorPred p2,HVX_VectorPred p4,HVX_VectorPred p8,
        HVX_Vector sm1,HVX_Vector sm2,HVX_Vector sm4,HVX_Vector sm8,HVX_Vector sm16) {
    v=Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v,vs));
    HVX_Vector p=Q6_V_vmux_QVV(p1,Q6_V_vror_VR(v,4),Q6_V_vror_VR(v,124));
    v=fwht_add(p,Q6_V_vxor_VV(v,sm1));
    p=Q6_V_vmux_QVV(p2,Q6_V_vror_VR(v,8),Q6_V_vror_VR(v,120));
    v=fwht_add(p,Q6_V_vxor_VV(v,sm2));
    p=Q6_V_vmux_QVV(p4,Q6_V_vror_VR(v,16),Q6_V_vror_VR(v,112));
    v=fwht_add(p,Q6_V_vxor_VV(v,sm4));
    p=Q6_V_vmux_QVV(p8,Q6_V_vror_VR(v,32),Q6_V_vror_VR(v,96));
    v=fwht_add(p,Q6_V_vxor_VV(v,sm8));
    p=Q6_V_vror_VR(v,64);
    return fwht_add(p,Q6_V_vxor_VV(v,sm16));
}
static void fwht_worker(unsigned nth,unsigned ith,void *data) {
    struct htp_ops_context *o=data;
    const struct htp_tensor *x=o->src[1],*out=o->dst;
    if(o->ctx->fwht_weight) {
        const unsigned tiles=(o->ctx->fwht_rows+127)/128,blocks=o->ctx->fwht_blocks;
        const unsigned first=tiles*ith/nth,last=tiles*(ith+1)/nth;
        if(first<last) {
            const unsigned remaining=(last-first)*blocks,count=remaining<4 ? remaining : 4;
            void *weights=(void *)((uintptr_t)o->ctx->fwht_weight+(size_t)first*blocks*BONSAI_B5_TILE);
            Q6_l2fetch_AP(weights,Q6_P_combine_RR(128,Q6_R_combine_RlRl(128,count*28)));
        }
    }
    const unsigned n=x->ne[0],nr=x->ne[1]*x->ne[2]*x->ne[3];
    const float scale=1.0f/sqrtf((float)n);
    union {float f;int i;} s={scale};
    const HVX_Vector vs=Q6_V_vsplat_R(s.i),lv=*(const HVX_Vector *)lane;
    const HVX_Vector vzero=Q6_V_vzero(),sign_bit=Q6_V_vsplat_R((int32_t)0x80000000u);
    const HVX_VectorPred p1=Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(lv,Q6_V_vsplat_R(1)),vzero);
    const HVX_VectorPred p2=Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(lv,Q6_V_vsplat_R(2)),vzero);
    const HVX_VectorPred p4=Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(lv,Q6_V_vsplat_R(4)),vzero);
    const HVX_VectorPred p8=Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(lv,Q6_V_vsplat_R(8)),vzero);
    const HVX_VectorPred p16=Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(lv,Q6_V_vsplat_R(16)),vzero);
    const HVX_Vector sm1=Q6_V_vmux_QVV(p1,vzero,sign_bit);
    const HVX_Vector sm2=Q6_V_vmux_QVV(p2,vzero,sign_bit);
    const HVX_Vector sm4=Q6_V_vmux_QVV(p4,vzero,sign_bit);
    const HVX_Vector sm8=Q6_V_vmux_QVV(p8,vzero,sign_bit);
    const HVX_Vector sm16=Q6_V_vmux_QVV(p16,vzero,sign_bit);
    const bool use_vtcm=(x->type==HTP_TYPE_F32 && n>=64 && (o->ctx->tuning_flags&BONSAI_FWHT_VTCM) && (size_t)n*4*nth<=o->ctx->vtcm_size);
    const bool src_aligned=(x->type==HTP_TYPE_F32 && ((((uintptr_t)x->data)|x->nb[1]|x->nb[2]|x->nb[3])&127u)==0u);
    const bool dst_aligned=((((uintptr_t)out->data)|out->nb[1]|out->nb[2]|out->nb[3])&127u)==0u;
    const bool use_nt=dst_aligned && nr>=64u && (uintptr_t)x->data!=(uintptr_t)out->data;
    HVX_Vector *vtcm=use_vtcm ? (HVX_Vector *)((uintptr_t)o->ctx->vtcm_base+(size_t)ith*n*4) : NULL;
    for(unsigned r=ith;r<nr;r+=nth) {
        if(x->type==HTP_TYPE_F32 && r+2u*nth<nr) {
            const unsigned nr1=(r+2u*nth)%x->ne[1],nr2=((r+2u*nth)/x->ne[1])%x->ne[2],nr3=(r+2u*nth)/(x->ne[1]*x->ne[2]);
            const unsigned lines=n/32<64 ? n/32 : 64;
            Q6_l2fetch_AP((void *)((uintptr_t)x->data+nr1*x->nb[1]+nr2*x->nb[2]+nr3*x->nb[3]),Q6_P_combine_RR(128,Q6_R_combine_RlRl(128,lines)));
        }
        const unsigned i1=r%x->ne[1],i2=(r/x->ne[1])%x->ne[2],i3=r/(x->ne[1]*x->ne[2]);
        const uint8_t *src=(const uint8_t *)(uintptr_t)x->data+i1*x->nb[1]+i2*x->nb[2]+i3*x->nb[3];
        float *y=(float *)((uintptr_t)out->data+i1*out->nb[1]+i2*out->nb[2]+i3*out->nb[3]);
        if(use_vtcm) {
            const unsigned nv=n/32;
            if(nv==2) {
                const HVX_Vector a=fwht_intra32(*(const HVX_UVector *)(src),vs,p1,p2,p4,p8,sm1,sm2,sm4,sm8,sm16);
                const HVX_Vector b=fwht_intra32(*(const HVX_UVector *)(src+128),vs,p1,p2,p4,p8,sm1,sm2,sm4,sm8,sm16);
                *(HVX_UVector *)(y)=fwht_add(a,b);
                *(HVX_UVector *)(y+32)=fwht_sub(a,b);
            } else if(nv==4) {
                const HVX_Vector a0=fwht_intra32(*(const HVX_UVector *)(src),vs,p1,p2,p4,p8,sm1,sm2,sm4,sm8,sm16);
                const HVX_Vector a1=fwht_intra32(*(const HVX_UVector *)(src+128),vs,p1,p2,p4,p8,sm1,sm2,sm4,sm8,sm16);
                const HVX_Vector a2=fwht_intra32(*(const HVX_UVector *)(src+256),vs,p1,p2,p4,p8,sm1,sm2,sm4,sm8,sm16);
                const HVX_Vector a3=fwht_intra32(*(const HVX_UVector *)(src+384),vs,p1,p2,p4,p8,sm1,sm2,sm4,sm8,sm16);
                const HVX_Vector t0=fwht_add(a0,a1),t1=fwht_sub(a0,a1),t2=fwht_add(a2,a3),t3=fwht_sub(a2,a3);
                *(HVX_UVector *)(y)=fwht_add(t0,t2);
                *(HVX_UVector *)(y+32)=fwht_add(t1,t3);
                *(HVX_UVector *)(y+64)=fwht_sub(t0,t2);
                *(HVX_UVector *)(y+96)=fwht_sub(t1,t3);
            } else {
                if(src_aligned) {
                    for(unsigned j=0;j<nv;j+=4) {
                        const HVX_Vector a0=fwht_intra32(*(const HVX_Vector *)(src+(j+0)*128),vs,p1,p2,p4,p8,sm1,sm2,sm4,sm8,sm16);
                        const HVX_Vector a1=fwht_intra32(*(const HVX_Vector *)(src+(j+1)*128),vs,p1,p2,p4,p8,sm1,sm2,sm4,sm8,sm16);
                        const HVX_Vector a2=fwht_intra32(*(const HVX_Vector *)(src+(j+2)*128),vs,p1,p2,p4,p8,sm1,sm2,sm4,sm8,sm16);
                        const HVX_Vector a3=fwht_intra32(*(const HVX_Vector *)(src+(j+3)*128),vs,p1,p2,p4,p8,sm1,sm2,sm4,sm8,sm16);
                        const HVX_Vector t0=fwht_add(a0,a1),t1=fwht_sub(a0,a1),t2=fwht_add(a2,a3),t3=fwht_sub(a2,a3);
                        vtcm[j+0]=fwht_add(t0,t2);vtcm[j+1]=fwht_add(t1,t3);
                        vtcm[j+2]=fwht_sub(t0,t2);vtcm[j+3]=fwht_sub(t1,t3);
                    }
                } else {
                    for(unsigned j=0;j<nv;j+=4) {
                        const HVX_Vector a0=fwht_intra32(*(const HVX_UVector *)(src+(j+0)*128),vs,p1,p2,p4,p8,sm1,sm2,sm4,sm8,sm16);
                        const HVX_Vector a1=fwht_intra32(*(const HVX_UVector *)(src+(j+1)*128),vs,p1,p2,p4,p8,sm1,sm2,sm4,sm8,sm16);
                        const HVX_Vector a2=fwht_intra32(*(const HVX_UVector *)(src+(j+2)*128),vs,p1,p2,p4,p8,sm1,sm2,sm4,sm8,sm16);
                        const HVX_Vector a3=fwht_intra32(*(const HVX_UVector *)(src+(j+3)*128),vs,p1,p2,p4,p8,sm1,sm2,sm4,sm8,sm16);
                        const HVX_Vector t0=fwht_add(a0,a1),t1=fwht_sub(a0,a1),t2=fwht_add(a2,a3),t3=fwht_sub(a2,a3);
                        vtcm[j+0]=fwht_add(t0,t2);vtcm[j+1]=fwht_add(t1,t3);
                        vtcm[j+2]=fwht_sub(t0,t2);vtcm[j+3]=fwht_sub(t1,t3);
                    }
                }
                unsigned step=4;
                for(;step*4<nv;step*=4) {
                    for(unsigned base=0;base<nv;base+=4*step) for(unsigned j=0;j<step;++j) {
                        const HVX_Vector a0=vtcm[base+j],a1=vtcm[base+step+j],a2=vtcm[base+2*step+j],a3=vtcm[base+3*step+j];
                        const HVX_Vector t0=fwht_add(a0,a1),t1=fwht_sub(a0,a1),t2=fwht_add(a2,a3),t3=fwht_sub(a2,a3);
                        vtcm[base+j]=fwht_add(t0,t2);vtcm[base+step+j]=fwht_add(t1,t3);
                        vtcm[base+2*step+j]=fwht_sub(t0,t2);vtcm[base+3*step+j]=fwht_sub(t1,t3);
                    }
                }
                if(step*4==nv) {
                    if(use_nt) {
                        for(unsigned j=0;j<step;++j) {
                            const HVX_Vector a0=vtcm[j],a1=vtcm[step+j],a2=vtcm[2*step+j],a3=vtcm[3*step+j];
                            const HVX_Vector t0=fwht_add(a0,a1),t1=fwht_sub(a0,a1),t2=fwht_add(a2,a3),t3=fwht_sub(a2,a3);
                            __builtin_nontemporal_store(fwht_add(t0,t2),(HVX_Vector *)(y+j*32));
                            __builtin_nontemporal_store(fwht_add(t1,t3),(HVX_Vector *)(y+(step+j)*32));
                            __builtin_nontemporal_store(fwht_sub(t0,t2),(HVX_Vector *)(y+(2*step+j)*32));
                            __builtin_nontemporal_store(fwht_sub(t1,t3),(HVX_Vector *)(y+(3*step+j)*32));
                        }
                    } else if(dst_aligned) {
                        for(unsigned j=0;j<step;++j) {
                            const HVX_Vector a0=vtcm[j],a1=vtcm[step+j],a2=vtcm[2*step+j],a3=vtcm[3*step+j];
                            const HVX_Vector t0=fwht_add(a0,a1),t1=fwht_sub(a0,a1),t2=fwht_add(a2,a3),t3=fwht_sub(a2,a3);
                            *(HVX_Vector *)(y+j*32)=fwht_add(t0,t2);
                            *(HVX_Vector *)(y+(step+j)*32)=fwht_add(t1,t3);
                            *(HVX_Vector *)(y+(2*step+j)*32)=fwht_sub(t0,t2);
                            *(HVX_Vector *)(y+(3*step+j)*32)=fwht_sub(t1,t3);
                        }
                    } else {
                        for(unsigned j=0;j<step;++j) {
                            const HVX_Vector a0=vtcm[j],a1=vtcm[step+j],a2=vtcm[2*step+j],a3=vtcm[3*step+j];
                            const HVX_Vector t0=fwht_add(a0,a1),t1=fwht_sub(a0,a1),t2=fwht_add(a2,a3),t3=fwht_sub(a2,a3);
                            *(HVX_UVector *)(y+j*32)=fwht_add(t0,t2);
                            *(HVX_UVector *)(y+(step+j)*32)=fwht_add(t1,t3);
                            *(HVX_UVector *)(y+(2*step+j)*32)=fwht_sub(t0,t2);
                            *(HVX_UVector *)(y+(3*step+j)*32)=fwht_sub(t1,t3);
                        }
                    }
                } else {
                    for(unsigned j=0;j<step;++j) {
                        const HVX_Vector a0=vtcm[j],a1=vtcm[step+j];
                        *(HVX_UVector *)(y+j*32)=fwht_add(a0,a1);
                        *(HVX_UVector *)(y+(step+j)*32)=fwht_sub(a0,a1);
                    }
                }
            }
        } else if(x->type==HTP_TYPE_F32 && n>=32) {
            for(unsigned j=0;j<n;j+=32)
                *(HVX_UVector *)(y+j)=fwht_intra32(*(const HVX_UVector *)(src+j*4),vs,p1,p2,p4,p8,sm1,sm2,sm4,sm8,sm16);
            for(unsigned len=32;len<n;len<<=1) for(unsigned base=0;base<n;base+=2*len) for(unsigned j=0;j<len;j+=32) {
                HVX_Vector a=*(HVX_UVector *)(y+base+j),b=*(HVX_UVector *)(y+base+len+j);
                *(HVX_UVector *)(y+base+j)=fwht_add(a,b);
                *(HVX_UVector *)(y+base+len+j)=fwht_sub(a,b);
            }
        } else {
            for(unsigned j=0;j<n;++j) y[j]=(x->type==HTP_TYPE_F32 ? ((const float *)src)[j] : (float)((const __fp16 *)src)[j])*scale;
            for(unsigned len=1;len<n;len<<=1) for(unsigned base=0;base<n;base+=2*len) for(unsigned j=0;j<len;++j) {
                const float a=y[base+j],b=y[base+len+j];
                y[base+j]=a+b; y[base+len+j]=a-b;
            }
        }
    }
}
int op_bonsai_fwht(struct htp_ops_context *o) {
    const unsigned n=o->src[1]->ne[0];
    if(!n || (n&(n-1)) || (o->src[1]->type!=HTP_TYPE_F32 && o->src[1]->type!=HTP_TYPE_F16)) return HTP_STATUS_NO_SUPPORT;
    if(o->flags&HTP_OPFLAGS_SKIP_COMPUTE) return HTP_STATUS_OK;
    if(o->src[1]->type==HTP_TYPE_F32 && n>=64 && (o->ctx->tuning_flags&BONSAI_FWHT_VTCM) && (size_t)n*4*o->n_threads<=o->ctx->vtcm_size)
        o->ctx->tl2_input=0;
    work_queue_run(o->ctx->work_queue,fwht_worker,o,o->n_threads);
    return HTP_STATUS_OK;
}
