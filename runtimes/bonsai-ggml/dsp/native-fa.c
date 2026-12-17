#include <math.h>
#include <stdint.h>
#include <string.h>
#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <hvx_hexagon_protos.h>
#include "htp-ctx.h"
#include "work-queue.h"
#include "hvx-exp.h"
#include "hvx-reduce.h"

static inline HVX_Vector splat(float f) {
    uint32_t bits; memcpy(&bits,&f,4);return Q6_V_vsplat_R(bits);
}
static float reduce(HVX_Vector v) {
    for(unsigned s=4;s<128;s<<=1) v=Q6_Vqf32_vadd_Vqf32Vqf32(v,Q6_V_vror_VR(v,s));
    uint32_t bits=Q6_R_vextract_VR(Q6_Vsf_equals_Vqf32(v),0);
    float result;memcpy(&result,&bits,4);return result;
}
static HVX_VectorPair load_half(const void *p) {
    return Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(*(const HVX_UVector *)p),Q6_Vh_vsplat_R(0x3c00));
}
static __attribute__((noinline)) float softmax_exp(float *scores,unsigned length,float maximum) {
    const HVX_Vector vm=splat(maximum),negative_infinity=Q6_V_vsplat_R(0xff800000u),zero=Q6_V_vzero();
    const HVX_Vector neg20=splat(-20.0f);
    HVX_Vector sum_qf=Q6_Vqf32_vadd_VsfVsf(zero,zero);
    unsigned i=0;
    for(;i+32<=length;i+=32) {
        const HVX_Vector values=*(const HVX_Vector *)(scores+i);
        const HVX_Vector shifted=Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(values,vm));
        const HVX_Vector result=hvx_vec_exp_f32(shifted);
        const HVX_VectorPred zero_pred=Q6_Q_or_QQ(
            Q6_Q_vcmp_eq_VwVw(values,negative_infinity),
            Q6_Q_vcmp_gt_VsfVsf(neg20,shifted));
        const HVX_Vector p=Q6_V_vmux_QVV(zero_pred,zero,result);
        *(HVX_Vector *)(scores+i)=p;
        sum_qf=Q6_Vqf32_vadd_Vqf32Vsf(sum_qf,p);
    }
    float sum=reduce(sum_qf);
    for(;i<length;++i) {
        const float diff=scores[i]-maximum;
        const float p=(scores[i]==-INFINITY || diff<-20.0f) ? 0.0f : expf(diff);
        scores[i]=p;
        sum+=p;
    }
    return sum;
}
static void decode_fa(unsigned nth,unsigned ith,void *data) {
    struct htp_ops_context *o=data;
    const struct htp_tensor *q=o->src[0],*k=o->src[1],*v=o->src[2],*mask=o->src[3];
    const unsigned heads=q->ne[2],length=k->ne[1],repeat=heads/k->ne[2];
    float scale;memcpy(&scale,o->op_params,4);
    float scores[4096] __attribute__((aligned(128)));
    for(unsigned head=ith;head<heads;head+=nth) {
        HVX_Vector query[8];
        for(unsigned j=0;j<8;++j) query[j]=*(const HVX_UVector *)((uintptr_t)q->data+head*q->nb[2]+j*128);
        const uintptr_t keys=(uintptr_t)k->data+(head/repeat)*k->nb[2];
        const uintptr_t values=(uintptr_t)v->data+(head/repeat)*v->nb[2];
        const __fp16 *m=mask ? (const __fp16 *)((uintptr_t)mask->data+(head%mask->ne[2])*mask->nb[2]) : NULL;
        float maximum=-INFINITY;
        for(unsigned i=0;i<length;++i) {
            float bias=m ? (float)m[i] : 0;
            if(bias==-INFINITY) {scores[i]=-INFINITY;continue;}
            HVX_Vector dot=Q6_V_vzero();
            #pragma unroll
            for(unsigned j=0;j<4;++j) {
                HVX_VectorPair key=load_half((const void *)(keys+i*k->nb[1]+j*128));
                dot=Q6_Vqf32_vadd_Vqf32Vqf32(dot,Q6_Vqf32_vmpy_VsfVsf(query[j*2],Q6_Vsf_equals_Vqf32(Q6_V_lo_W(key))));
                dot=Q6_Vqf32_vadd_Vqf32Vqf32(dot,Q6_Vqf32_vmpy_VsfVsf(query[j*2+1],Q6_Vsf_equals_Vqf32(Q6_V_hi_W(key))));
            }
            scores[i]=reduce(dot)*scale+bias;
            if(scores[i]>maximum) maximum=scores[i];
        }
        const float sum=softmax_exp(scores,length,maximum);
        HVX_Vector accum[8];
        for(unsigned j=0;j<8;++j) accum[j]=Q6_V_vzero();
        for(unsigned i=0;i<length;++i) {
            if(scores[i]==0) continue;
            const HVX_Vector probability=splat(scores[i]);
            #pragma unroll
            for(unsigned j=0;j<4;++j) {
                HVX_VectorPair value=load_half((const void *)(values+i*v->nb[1]+j*128));
                accum[j*2]=Q6_Vqf32_vadd_Vqf32Vqf32(accum[j*2],Q6_Vqf32_vmpy_VsfVsf(probability,Q6_Vsf_equals_Vqf32(Q6_V_lo_W(value))));
                accum[j*2+1]=Q6_Vqf32_vadd_Vqf32Vqf32(accum[j*2+1],Q6_Vqf32_vmpy_VsfVsf(probability,Q6_Vsf_equals_Vqf32(Q6_V_hi_W(value))));
            }
        }
        const HVX_Vector inverse=splat(sum>0 ? 1.0f/sum : 0);
        for(unsigned j=0;j<8;++j) *(HVX_UVector *)((uintptr_t)o->dst->data+head*o->dst->nb[1]+j*128)=
            Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(accum[j]),inverse));
    }
}
static void decode_fa_pairs(unsigned nth,unsigned ith,void *data) {
    struct htp_ops_context *o=data;
    const struct htp_tensor *q=o->src[0],*k=o->src[1],*v=o->src[2],*mask=o->src[3];
    const unsigned heads=q->ne[2],length=k->ne[1],repeat=heads/k->ne[2];
    float scale;memcpy(&scale,o->op_params,4);
    float scores[2][4096] __attribute__((aligned(128)));
    for(unsigned pair=ith;pair<heads/2;pair+=nth) {
        const unsigned head=pair*2;
        HVX_Vector query[2][8];
        for(unsigned h=0;h<2;++h) for(unsigned j=0;j<8;++j)
            query[h][j]=*(const HVX_UVector *)((uintptr_t)q->data+(head+h)*q->nb[2]+j*128);
        const uintptr_t keys=(uintptr_t)k->data+(head/repeat)*k->nb[2];
        const uintptr_t values=(uintptr_t)v->data+(head/repeat)*v->nb[2];
        const __fp16 *m=mask ? (const __fp16 *)(uintptr_t)mask->data : NULL;
        float maximum[2]={-INFINITY,-INFINITY};
        for(unsigned i=0;i<length;++i) {
            const float bias=m ? (float)m[i] : 0;
            if(bias==-INFINITY) {scores[0][i]=scores[1][i]=-INFINITY;continue;}
            if((i%8)==0 && i+16<=length && k->nb[1]>=512 && k->nb[1]<=65535)
                Q6_l2fetch_AP((void *)(keys+(i+8)*k->nb[1]),Q6_P_combine_RR(k->nb[1],Q6_R_combine_RlRl(512,8)));
            HVX_Vector dot0=Q6_V_vzero(),dot1=Q6_V_vzero();
            #pragma unroll
            for(unsigned j=0;j<4;++j) {
                const HVX_VectorPair key=load_half((const void *)(keys+i*k->nb[1]+j*128));
                const HVX_Vector lo=Q6_Vsf_equals_Vqf32(Q6_V_lo_W(key)),hi=Q6_Vsf_equals_Vqf32(Q6_V_hi_W(key));
                dot0=Q6_Vqf32_vadd_Vqf32Vqf32(dot0,Q6_Vqf32_vmpy_VsfVsf(query[0][j*2],lo));
                dot0=Q6_Vqf32_vadd_Vqf32Vqf32(dot0,Q6_Vqf32_vmpy_VsfVsf(query[0][j*2+1],hi));
                dot1=Q6_Vqf32_vadd_Vqf32Vqf32(dot1,Q6_Vqf32_vmpy_VsfVsf(query[1][j*2],lo));
                dot1=Q6_Vqf32_vadd_Vqf32Vqf32(dot1,Q6_Vqf32_vmpy_VsfVsf(query[1][j*2+1],hi));
            }
            scores[0][i]=reduce(dot0)*scale+bias;scores[1][i]=reduce(dot1)*scale+bias;
            for(unsigned h=0;h<2;++h) if(scores[h][i]>maximum[h]) maximum[h]=scores[h][i];
        }
        float sum[2];for(unsigned h=0;h<2;++h) sum[h]=softmax_exp(scores[h],length,maximum[h]);
        HVX_Vector accum[2][8];
        for(unsigned h=0;h<2;++h) for(unsigned j=0;j<8;++j) accum[h][j]=Q6_V_vzero();
        for(unsigned i=0;i<length;++i) {
            if(scores[0][i]==0 && scores[1][i]==0) continue;
            if((i%8)==0 && i+16<=length && v->nb[1]>=512 && v->nb[1]<=65535)
                Q6_l2fetch_AP((void *)(values+(i+8)*v->nb[1]),Q6_P_combine_RR(v->nb[1],Q6_R_combine_RlRl(512,8)));
            const HVX_Vector p0=splat(scores[0][i]),p1=splat(scores[1][i]);
            #pragma unroll
            for(unsigned j=0;j<4;++j) {
                const HVX_VectorPair value=load_half((const void *)(values+i*v->nb[1]+j*128));
                const HVX_Vector lo=Q6_Vsf_equals_Vqf32(Q6_V_lo_W(value)),hi=Q6_Vsf_equals_Vqf32(Q6_V_hi_W(value));
                accum[0][j*2]=Q6_Vqf32_vadd_Vqf32Vqf32(accum[0][j*2],Q6_Vqf32_vmpy_VsfVsf(p0,lo));
                accum[0][j*2+1]=Q6_Vqf32_vadd_Vqf32Vqf32(accum[0][j*2+1],Q6_Vqf32_vmpy_VsfVsf(p0,hi));
                accum[1][j*2]=Q6_Vqf32_vadd_Vqf32Vqf32(accum[1][j*2],Q6_Vqf32_vmpy_VsfVsf(p1,lo));
                accum[1][j*2+1]=Q6_Vqf32_vadd_Vqf32Vqf32(accum[1][j*2+1],Q6_Vqf32_vmpy_VsfVsf(p1,hi));
            }
        }
        for(unsigned h=0;h<2;++h) {
            const HVX_Vector inverse=splat(sum[h]>0 ? 1.0f/sum[h] : 0);
            for(unsigned j=0;j<8;++j) *(HVX_UVector *)((uintptr_t)o->dst->data+(head+h)*o->dst->nb[1]+j*128)=
                Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(accum[h][j]),inverse));
        }
    }
}

static HVX_VectorPair load_cached_pair(const void *p) {
    const HVX_Vector *v=p;
    return Q6_W_vcombine_VV(v[1],v[0]);
}
#define PREFILL_FA_WORKER prefill_fa_pairs
#define PREFILL_FA_CACHED 0
#define PREFILL_FA_LOAD(p) load_half(p)
#define PREFILL_FA_LO(v) Q6_Vsf_equals_Vqf32(Q6_V_lo_W(v))
#define PREFILL_FA_HI(v) Q6_Vsf_equals_Vqf32(Q6_V_hi_W(v))
#define PREFILL_FA_ROW_BYTES 512
#include "prefill-fa-worker.h"

#define PREFILL_FA_WORKER prefill_fa_cached
#define PREFILL_FA_CACHED 1
#define PREFILL_FA_LOAD(p) load_cached_pair(p)
#define PREFILL_FA_LO(v) Q6_V_lo_W(v)
#define PREFILL_FA_HI(v) Q6_V_hi_W(v)
#define PREFILL_FA_ROW_BYTES 1024
#include "prefill-fa-worker.h"

static void prepare_fa_cache(unsigned nth,unsigned ith,void *data) {
    struct htp_ops_context *o=data;
    const unsigned heads=o->src[1]->ne[2],length=o->src[1]->ne[1],rows=heads*length;
    HVX_Vector *cache=(HVX_Vector *)o->ctx->vtcm_base;
    for(unsigned task=ith;task<2*rows;task+=nth) {
        const struct htp_tensor *src=o->src[task<rows ? 1 : 2];
        const unsigned head=(task%rows)/length,row=task%length;
        const uintptr_t source=(uintptr_t)src->data+head*src->nb[2]+row*src->nb[1];
        for(unsigned j=0;j<4;++j) {
            const HVX_VectorPair p=load_half((const void *)(source+j*128));
            cache[task*8+j*2]=Q6_Vsf_equals_Vqf32(Q6_V_lo_W(p));
            cache[task*8+j*2+1]=Q6_Vsf_equals_Vqf32(Q6_V_hi_W(p));
        }
    }
}

#include "fa-opt.h"

int op_bonsai_fa_prefill(struct htp_ops_context *o) {
    if(o->flags&HTP_OPFLAGS_SKIP_COMPUTE) return HTP_STATUS_OK;
    if((o->ctx->tuning_flags&BONSAI_FA_HMX_INT8) && o->n_threads==2 && o->src[0]->ne[1]>=16 && o->src[1]->ne[1]>=64) {
        extern int op_bonsai_hmx_fa(struct htp_ops_context *);
        const int st=op_bonsai_hmx_fa(o);
        if(st!=HTP_STATUS_NO_SUPPORT && st!=HTP_STATUS_VTCM_TOO_SMALL) return st;
    }
    const size_t bytes=(size_t)o->src[1]->ne[2]*o->src[1]->ne[1]*256*8;
    const bool cached=(o->ctx->tuning_flags&BONSAI_FA_CACHE) && o->src[0]->ne[1]>=16 && bytes<=o->ctx->vtcm_size;
    if(cached) {
        o->ctx->tl2_input=0;
        work_queue_run(o->ctx->work_queue,prepare_fa_cache,o,o->n_threads);
        work_queue_run(o->ctx->work_queue,prefill_fa_cached,o,o->n_threads);
        return HTP_STATUS_OK;
    }
    if((o->ctx->tuning_flags&BONSAI_FA_OPT) && (o->src[0]->ne[1]>=16 || o->src[1]->ne[1]>4096)) {
        const int tiled_status=prefill_fa_kv_tiled(o);
        if(tiled_status!=HTP_STATUS_NO_SUPPORT) return tiled_status;
    }
    if(o->src[1]->ne[1]>4096) return HTP_STATUS_NO_SUPPORT;
    work_queue_run(o->ctx->work_queue,prefill_fa_pairs,o,o->n_threads);
    return HTP_STATUS_OK;
}
int op_bonsai_fa_decode(struct htp_ops_context *o) {
    if(o->flags&HTP_OPFLAGS_SKIP_COMPUTE) return HTP_STATUS_OK;
    if((o->ctx->tuning_flags&BONSAI_FA_HMX_INT8) && o->n_threads==2u && o->src[1]->ne[1]>=512u) {
        extern int op_bonsai_hmx_fa_decode(struct htp_ops_context *);
        const int st=op_bonsai_hmx_fa_decode(o);
        if(st!=HTP_STATUS_NO_SUPPORT && st!=HTP_STATUS_VTCM_TOO_SMALL) return st;
    }
    const unsigned heads=o->src[0]->ne[2],kv_heads=o->src[1]->ne[2],repeat=heads/kv_heads;
    const bool pairs=heads%2==0 && repeat%2==0 && (!o->src[3] || o->src[3]->ne[2]==1);
    const bool gqa4=(o->ctx->tuning_flags&BONSAI_FA_OPT) && repeat==4u && (heads%4u)==0u &&
        (!o->src[3] || o->src[3]->ne[2]==1u) && o->ctx->vtcm_size>=(size_t)o->n_threads*16384u &&
        (o->src[1]->ne[1]>512u || !pairs);
    if(gqa4) {
        o->ctx->tl2_input=0;
        work_queue_run(o->ctx->work_queue,decode_fa_gqa4,o,o->n_threads);
        return HTP_STATUS_OK;
    }
    if(o->src[1]->ne[1]>4096) {
        if(!(o->ctx->tuning_flags&BONSAI_FA_OPT)) return HTP_STATUS_NO_SUPPORT;
        work_queue_run(o->ctx->work_queue,decode_fa_long,o,o->n_threads);
        return HTP_STATUS_OK;
    }
    work_queue_run(o->ctx->work_queue,pairs ? decode_fa_pairs : decode_fa,o,o->n_threads);
    return HTP_STATUS_OK;
}
