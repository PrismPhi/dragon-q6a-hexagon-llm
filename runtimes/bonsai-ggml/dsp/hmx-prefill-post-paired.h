#pragma once
#include "bonsai-int16.h"

static inline HVX_Vector hmx_integer_normalized(HVX_Vector v) {
    const HVX_Vector shift=Q6_Vw_vnormamt_Vw(v);
    const HVX_Vector exponent=Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(157),shift);
    const HVX_Vector packed=Q6_V_vor_VV(Q6_Vw_vasl_VwVw(v,shift),exponent);
    const HVX_Vector value=Q6_V_vand_VV(Q6_Vsf_equals_Vqf32(packed),Q6_V_vsplat_R(-2));
    return Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(v,Q6_V_vzero()),Q6_V_vzero(),value);
}

static inline __attribute__((always_inline)) void hmx_post_add(
        const struct hmx_prefill_job *p,unsigned block,unsigned oc,unsigned pair,
        HVX_Vector a0,HVX_Vector a1,HVX_Vector *sum0,HVX_Vector *sum1,bool packed) {
    const HVX_Vector raw=Q6_Vh_vdeal_Vh(*(const HVX_Vector *)(p->result+(size_t)(block*4+oc)*1024+pair*64));
    HVX_VectorPair values;
    if(packed) values=bonsai_int16_float_pair(raw);
    else {
        const HVX_VectorPair integers=Q6_Ww_vunpack_Vh(raw);
        values=Q6_W_vcombine_VV(hmx_integer_normalized(Q6_V_hi_W(integers)),hmx_integer_normalized(Q6_V_lo_W(integers)));
    }
    const HVX_Vector ws=p->weight_scales[block*4+oc];
    const HVX_Vector d0=Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(ws,a0));
    const HVX_Vector d1=Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(ws,a1));
    *sum0=Q6_Vqf32_vadd_Vqf32Vqf32(*sum0,Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(values),d0));
    *sum1=Q6_Vqf32_vadd_Vqf32Vqf32(*sum1,Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(values),d1));
}

static inline HVX_Vector hmx_load_partial(const float *src,unsigned valid) {
    if(valid==32) return *(const HVX_UVector *)src;
    float tail[32] __attribute__((aligned(128)))={0};
    memcpy(tail,src,valid*4);return *(const HVX_Vector *)tail;
}

static inline __attribute__((always_inline)) void hmx_postprocess_paired_impl(const struct hmx_prefill_job *p,unsigned nth,unsigned ith,
        unsigned offset,HVX_Vector *accumulators,bool packed) {
    const unsigned pairs=(p->tokens+1)/2,first=pairs*ith/nth,last=pairs*(ith+1)/nth;
    const unsigned total_blocks=p->cols/128;
    const bool final=offset+p->blocks==total_blocks;
    const HVX_Vector qzero=Q6_Vqf32_vadd_VsfVsf(Q6_V_vzero(),Q6_V_vzero());
    for(unsigned oc=0;oc<4;++oc) {
        const unsigned row=p->tile*128+oc*32;if(row>=p->rows) break;
        const unsigned valid=p->rows-row<32 ? p->rows-row : 32;
        for(unsigned pair=first;pair<last;++pair) {
            const unsigned token=pair*2,index=(oc*pairs+pair)*2;
            const bool live=token+1<p->tokens;
            float *dst0=(float *)((uintptr_t)p->o->dst->data+(size_t)(p->start+token)*p->o->dst->nb[1])+row;
            float *dst1=live ? (float *)((uintptr_t)p->o->dst->data+(size_t)(p->start+token+1)*p->o->dst->nb[1])+row : dst0;
            HVX_Vector sum0=!offset ? qzero : accumulators ? accumulators[index] : hmx_load_partial(dst0,valid);
            HVX_Vector sum1=!offset ? qzero : accumulators ? accumulators[index+1] : hmx_load_partial(dst1,valid);
            const float *scale0=p->scales+(size_t)token*total_blocks+offset;
            const float *scale1=live ? scale0+total_blocks : scale0;
            unsigned block=0;
            if((offset&1) && p->blocks) {
                hmx_post_add(p,block,oc,pair,splat_float(scale0[block]),splat_float(scale1[block]),&sum0,&sum1,packed);++block;
            }
            // Q8_K has one scale per 256 columns. Keep both 128-term sums in order.
            for(;block+1<p->blocks;block+=2) {
                const HVX_Vector a0=splat_float(scale0[block]),a1=splat_float(scale1[block]);
                hmx_post_add(p,block,oc,pair,a0,a1,&sum0,&sum1,packed);
                hmx_post_add(p,block+1,oc,pair,a0,a1,&sum0,&sum1,packed);
            }
            if(block<p->blocks) hmx_post_add(p,block,oc,pair,splat_float(scale0[block]),splat_float(scale1[block]),&sum0,&sum1,packed);
            if(!final && accumulators) {accumulators[index]=sum0;accumulators[index+1]=sum1;}
            else {
                hmx_store(dst0,final ? Q6_Vsf_equals_Vqf32(sum0) : sum0,valid);
                if(live) hmx_store(dst1,final ? Q6_Vsf_equals_Vqf32(sum1) : sum1,valid);
            }
        }
    }
}

static void hmx_postprocess_paired(const struct hmx_prefill_job *p,unsigned nth,unsigned ith,
        unsigned offset,HVX_Vector *accumulators) {
    if(p->o->ctx->tuning_flags&BONSAI_INT16_PACKED) hmx_postprocess_paired_impl(p,nth,ith,offset,accumulators,true);
    else hmx_postprocess_paired_impl(p,nth,ith,offset,accumulators,false);
}
