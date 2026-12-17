#include <stdint.h>
#include <string.h>
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#include <qurt_hmx.h>
#include <HAP_power.h>
#include <HAP_perf.h>
#include "htp-ctx.h"
#include "hmx_v68_inline.h"
#include "work-queue.h"
#include "bonsai-layout.h"
#include "hex-utils.h"
#include "hmx-prefill-expand.h"
#include "hmx-prefill-expand-fused.h"
#include "bonsai-tuning.h"
#include "bonsai-scale-cache.h"
#include "native-hmx-pipe.h"

void bonsai_hmx_prefill_idle(struct htp_context *ctx) {
    if(!ctx->hmx_prefill_powered || ctx->hmx_enabled) return;
    HAP_power_request_t request;memset(&request,0,sizeof(request));
    request.type=HAP_power_set_HMX;request.hmx.power_up=FALSE;
    if(HAP_power_set(ctx,&request)==0) ctx->hmx_prefill_powered=false;
}
struct hmx_prefill_job {
    struct htp_ops_context *o;
    unsigned cols,blocks,rows,tokens,start,tile;
    int8_t *q;
    float *scales;
    uint8_t *activation,*linear,*weight;
    const uint8_t *packed;
    int16_t *result;
    HVX_Vector *weight_scales;
};
static uintptr_t hmx_align(uintptr_t p,size_t alignment) { return (p+alignment-1)&~(uintptr_t)(alignment-1); }
static inline HVX_Vector splat_float(float f) { int bits;memcpy(&bits,&f,4);return Q6_V_vsplat_R(bits); }
static inline HVX_Vector hmx_integer(HVX_Vector v) {
    HVX_Vector biased=Q6_Vsf_equals_Vqf32(Q6_V_vor_VV(Q6_Vw_vasl_VwR(v,15),Q6_V_vsplat_R(142)));
    return Q6_V_vand_VV(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(biased,splat_float(1.0f/256.0f))),Q6_V_vsplat_R(-2));
}
#include "native-q8-quantize.h"

static void hmx_prepare_q(unsigned nth,unsigned ith,void *data) {
    struct hmx_prefill_job *p=data;
    const struct htp_tensor *x=p->o->src[1];
    const unsigned groups=p->cols/256,first=groups*p->tokens*ith/nth,last=groups*p->tokens*(ith+1)/nth;
    for(unsigned g=first;g<last;) {
        const unsigned token=g/groups,k=g%groups,count=last-g<groups-k ? last-g : groups-k;
        const float *src=(const float *)((uintptr_t)x->data+(size_t)(p->start+token)*x->nb[1])+k*256;
        quantize_q8k(src,p->q+(size_t)token*p->cols+k*256,p->scales+(size_t)token*p->blocks+k*2,count*256,(p->o->ctx->tuning_flags&BONSAI_Q8_LANE_REPAIR)!=0);
        g+=count;
    }
}
static void hmx_prepare_a(unsigned nth,unsigned ith,void *data) {
    const struct hmx_prefill_job *p=data;
    const unsigned pairs=(p->tokens+1)/2,tiles=p->cols/32,total=pairs*tiles;
    for(unsigned i=total*ith/nth;i<total*(ith+1)/nth;++i) {
        const unsigned pair=i/tiles,k=i%tiles,token=pair*2;
        const HVX_Vector q0=*(const HVX_UVector *)(p->q+(size_t)token*p->cols+k*32);
        const HVX_Vector q1=token+1<p->tokens ? *(const HVX_UVector *)(p->q+(size_t)(token+1)*p->cols+k*32) : Q6_V_vzero();
        const HVX_Vector a0=Q6_V_lo_W(Q6_Wh_vunpack_Vb(q0)),a1=Q6_V_lo_W(Q6_Wh_vunpack_Vb(q1));
        *(HVX_Vector *)(p->activation+(size_t)(token/32)*(p->cols/32)*2048+(size_t)k*2048+(pair%16)*128)=Q6_V_lo_W(Q6_W_vshuff_VVR(a1,a0,-2));
    }
}
static void hmx_prepare_weights(unsigned nth,unsigned ith,void *data) {
    struct hmx_prefill_job *p=data;
    const unsigned first=p->blocks*ith/nth,last=p->blocks*(ith+1)/nth;
    uint8_t *linear=p->linear+ith*16384;
    const HVX_Vector one=Q6_Vh_vsplat_R(0x3c00);
    const bool fused=(p->o->ctx->tuning_flags&BONSAI_HMX_EXPAND_FUSED)!=0;
    if(first<last) hex_l2fetch(p->packed+(size_t)first*BONSAI_B5_TILE,128,128,(last-first<4 ? last-first : 4)*28);
    for(unsigned block=first;block<last;++block) {
        const uint8_t *packed=p->packed+(size_t)block*BONSAI_B5_TILE;
        if(!((block-first)&3) && block+4<last) hex_l2fetch(packed+4*BONSAI_B5_TILE,128,128,(last-block-4<4 ? last-block-4 : 4)*28);
        if(fused) hmx_expand_b5_fused(packed,p->weight+(size_t)block*16384);
        else hmx_expand_b5(packed,linear,p->weight+(size_t)block*16384);
        const HVX_VectorPair s0=Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(*(const HVX_Vector *)(packed+BONSAI_B5_CODES)),one);
        const HVX_VectorPair s1=Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(*(const HVX_Vector *)(packed+BONSAI_B5_CODES+128)),one);
        p->weight_scales[block*4]=Q6_Vsf_equals_Vqf32(Q6_V_lo_W(s0));
        p->weight_scales[block*4+1]=Q6_Vsf_equals_Vqf32(Q6_V_hi_W(s0));
        p->weight_scales[block*4+2]=Q6_Vsf_equals_Vqf32(Q6_V_lo_W(s1));
        p->weight_scales[block*4+3]=Q6_Vsf_equals_Vqf32(Q6_V_hi_W(s1));
    }
}
static void hmx_dot128(int16_t *result,const uint8_t *activation,const uint8_t *weight) {
    HEX_HMX_CLRACC();
    #pragma unroll
    for(unsigned k=0;k<4;++k)
        HEX_HMX_MPY_UB_B(activation+k*2048,weight+k*1024,2047);
    HEX_HMX_SHL16();
    HEX_HMX_STORE_UH(result,0);
}
static void hmx_store(float *dst,HVX_Vector value,unsigned valid) {
    if(valid>=32) *(HVX_UVector *)dst=value;
    else {float tail[32] __attribute__((aligned(128)));*(HVX_Vector *)tail=value;memcpy(dst,tail,valid*4);}
}
#include "hmx-prefill-post-paired.h"
static void hmx_postprocess(unsigned nth,unsigned ith,void *data) {
    const struct hmx_prefill_job *p=data;
    if(p->o->ctx->tuning_flags&BONSAI_HMX_POST_PAIRED) {
        hmx_postprocess_paired(p,nth,ith,0,NULL);return;
    }
    const struct htp_tensor *out=p->o->dst;
    const unsigned pairs=(p->tokens+1)/2,first=pairs*ith/nth,last=pairs*(ith+1)/nth,blocks=p->blocks;
    const HVX_Vector zero=Q6_V_vzero(),qzero=Q6_Vqf32_vadd_VsfVsf(zero,zero);
    for(unsigned oc=0;oc<4;++oc) {
        const unsigned row=p->tile*128+oc*32;if(row>=p->rows) break;
        const unsigned valid=p->rows-row<32 ? p->rows-row : 32;
        for(unsigned pair=first;pair<last;++pair) {
            const unsigned token=pair*2;
            const float *scale0=p->scales+(size_t)token*blocks;
            const float *scale1=token+1<p->tokens ? scale0+blocks : scale0;
            HVX_Vector total0=qzero,total1=qzero;
            for(unsigned block=0;block<blocks;++block) {
                const HVX_Vector raw=Q6_Vh_vdeal_Vh(*(const HVX_Vector *)(p->result+(size_t)(block*4+oc)*1024+pair*64));
                const HVX_VectorPair integers=Q6_Ww_vunpack_Vh(raw);
                const HVX_Vector ws=p->weight_scales[block*4+oc];
                const HVX_Vector d0=Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(ws,splat_float(scale0[block])));
                const HVX_Vector d1=Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(ws,splat_float(scale1[block])));
                total0=Q6_Vqf32_vadd_Vqf32Vqf32(total0,Q6_Vqf32_vmpy_VsfVsf(hmx_integer(Q6_V_lo_W(integers)),d0));
                total1=Q6_Vqf32_vadd_Vqf32Vqf32(total1,Q6_Vqf32_vmpy_VsfVsf(hmx_integer(Q6_V_hi_W(integers)),d1));
            }
            hmx_store((float *)((uintptr_t)out->data+(size_t)(p->start+token)*out->nb[1])+row,Q6_Vsf_equals_Vqf32(total0),valid);
            if(token+1<p->tokens) hmx_store((float *)((uintptr_t)out->data+(size_t)(p->start+token+1)*out->nb[1])+row,Q6_Vsf_equals_Vqf32(total1),valid);
        }
    }
}
struct hmx_chunk_job {
    struct hmx_prefill_job *p;
    unsigned first_block;
    HVX_Vector *accumulators;
};
static void hmx_postprocess_chunk(unsigned nth,unsigned ith,void *data) {
    const struct hmx_chunk_job *chunk=data;
    const struct hmx_prefill_job *p=chunk->p;
    if(p->o->ctx->tuning_flags&BONSAI_HMX_POST_PAIRED) {
        hmx_postprocess_paired(p,nth,ith,chunk->first_block,chunk->accumulators);return;
    }
    const struct htp_tensor *out=p->o->dst;
    const unsigned pairs=(p->tokens+1)/2,first=pairs*ith/nth,last=pairs*(ith+1)/nth;
    const unsigned total_blocks=p->cols/128,offset=chunk->first_block;
    const bool final=offset+p->blocks==total_blocks;
    const HVX_Vector zero=Q6_V_vzero(),qzero=Q6_Vqf32_vadd_VsfVsf(zero,zero);
    for(unsigned oc=0;oc<4;++oc) {
        const unsigned row=p->tile*128+oc*32;if(row>=p->rows) break;
        const unsigned valid=p->rows-row<32 ? p->rows-row : 32;
        for(unsigned pair=first;pair<last;++pair) {
            const unsigned token=pair*2,index=(oc*pairs+pair)*2;
            const float *scale0=p->scales+(size_t)token*total_blocks+offset;
            const float *scale1=token+1<p->tokens ? scale0+total_blocks : scale0;
            HVX_Vector total0=offset ? chunk->accumulators[index] : qzero;
            HVX_Vector total1=offset ? chunk->accumulators[index+1] : qzero;
            for(unsigned block=0;block<p->blocks;++block) {
                const HVX_Vector raw=Q6_Vh_vdeal_Vh(*(const HVX_Vector *)(p->result+(size_t)(block*4+oc)*1024+pair*64));
                const HVX_VectorPair integers=Q6_Ww_vunpack_Vh(raw);
                const HVX_Vector ws=p->weight_scales[block*4+oc];
                const HVX_Vector d0=Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(ws,splat_float(scale0[block])));
                const HVX_Vector d1=Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(ws,splat_float(scale1[block])));
                total0=Q6_Vqf32_vadd_Vqf32Vqf32(total0,Q6_Vqf32_vmpy_VsfVsf(hmx_integer(Q6_V_lo_W(integers)),d0));
                total1=Q6_Vqf32_vadd_Vqf32Vqf32(total1,Q6_Vqf32_vmpy_VsfVsf(hmx_integer(Q6_V_hi_W(integers)),d1));
            }
            if(final) {
                hmx_store((float *)((uintptr_t)out->data+(size_t)(p->start+token)*out->nb[1])+row,Q6_Vsf_equals_Vqf32(total0),valid);
                if(token+1<p->tokens) hmx_store((float *)((uintptr_t)out->data+(size_t)(p->start+token+1)*out->nb[1])+row,Q6_Vsf_equals_Vqf32(total1),valid);
            } else {
                // Keep qfloat bits between chunks; convert to float only once.
                chunk->accumulators[index]=total0;chunk->accumulators[index+1]=total1;
            }
        }
    }
}
static int hmx_prefill_chunked(struct htp_ops_context *o,int8_t *q,float *scales,uint8_t *activation,uint8_t *linear) {
    const struct htp_tensor *w=o->src[0],*x=o->src[1],*out=o->dst;
    const unsigned cols=w->ne[0],blocks=cols/128,rows=out->ne[0],batch=x->ne[1],capacity=batch<32 ? batch : 32,tiles=(rows+127)/128;
    const uintptr_t limit=(uintptr_t)o->ctx->vtcm_base+o->ctx->vtcm_size;
    uintptr_t address=(uintptr_t)linear+32768;
    HVX_Vector *accumulators=(HVX_Vector *)address;address+=(size_t)((capacity+1)/2)*8*128;
    uint32_t *bias=(uint32_t *)address;address+=256;
    address=hmx_align(address,2048);
    if(address>limit || limit-address<25088) return HTP_STATUS_VTCM_TOO_SMALL;
    unsigned chunk_blocks=(limit-address)/25088;if(chunk_blocks>blocks) chunk_blocks=blocks;
    uint8_t *weights=(uint8_t *)address;address+=(size_t)chunk_blocks*16384;
    int16_t *result=(int16_t *)address;address+=(size_t)chunk_blocks*8192;
    HVX_Vector *weight_scales=(HVX_Vector *)address;
    if(!o->ctx->hmx_prefill_powered) {
        HAP_power_request_t request;memset(&request,0,sizeof(request));request.type=HAP_power_set_HMX;request.hmx.power_up=TRUE;
        if(HAP_power_set(o->ctx,&request)) return HTP_STATUS_NO_SUPPORT;
        o->ctx->hmx_prefill_powered=true;
    }
    if(qurt_hmx_try_lock()) return HTP_STATUS_NO_SUPPORT;
    memset(bias,0,256);for(unsigned i=0;i<32;++i) bias[i]=0x2000;
    HEX_HMX_BIAS(bias);
    unsigned prep_us=0,compute_us=0,unpack_us=0,dot_us=0,post_us=0;
    o->ctx->tl2_input=0;
    for(unsigned start=0;start<batch;start+=32) {
        const unsigned tokens=batch-start<32 ? batch-start : 32;
        struct hmx_prefill_job p={o,cols,blocks,rows,tokens,start,0,q,scales,activation,linear,weights,NULL,result,weight_scales};
        uint64_t begin=o->ctx->profiler ? HAP_perf_get_time_us() : 0;
        worker_pool_run_func(o->ctx->worker_pool,hmx_prepare_q,&p,2);
        worker_pool_run_func(o->ctx->worker_pool,hmx_prepare_a,&p,2);
        if(o->ctx->profiler) prep_us+=HAP_perf_get_time_us()-begin;
        begin=o->ctx->profiler ? HAP_perf_get_time_us() : 0;
        for(unsigned tile=0;tile<tiles;++tile) for(unsigned first=0;first<blocks;first+=chunk_blocks) {
            p.tile=tile;p.blocks=blocks-first<chunk_blocks ? blocks-first : chunk_blocks;
            p.packed=(const uint8_t *)(uintptr_t)w->data+((size_t)tile*blocks+first)*BONSAI_B5_TILE;
            uint64_t phase=o->ctx->profiler ? HAP_perf_get_time_us() : 0;
            worker_pool_run_func(o->ctx->worker_pool,hmx_prepare_weights,&p,2);
            if(o->ctx->profiler) {const uint64_t now=HAP_perf_get_time_us();unpack_us+=now-phase;phase=now;}
            for(unsigned block=0;block<p.blocks;++block) for(unsigned oc=0;oc<4;++oc)
                hmx_dot128(result+(size_t)(block*4+oc)*1024,activation+(size_t)(first+block)*8192,weights+(size_t)block*16384+oc*4096);
            if(o->ctx->profiler) {const uint64_t now=HAP_perf_get_time_us();dot_us+=now-phase;phase=now;}
            struct hmx_chunk_job chunk={&p,first,accumulators};
            worker_pool_run_func(o->ctx->worker_pool,hmx_postprocess_chunk,&chunk,2);
            if(o->ctx->profiler) post_us+=HAP_perf_get_time_us()-phase;
        }
        if(o->ctx->profiler) compute_us+=HAP_perf_get_time_us()-begin;
    }
    o->kernel_params[24]=unpack_us;o->kernel_params[25]=dot_us;o->kernel_params[26]=post_us;
    o->kernel_params[27]=tiles*blocks*((batch+31)/32);o->kernel_params[28]=1;
    o->kernel_params[29]=16*tiles*blocks*((batch+31)/32);o->kernel_params[30]=prep_us;o->kernel_params[31]=compute_us;
    return qurt_hmx_unlock() ? HTP_STATUS_NO_SUPPORT : HTP_STATUS_OK;
}
static int hmx_prefill_reuse(struct htp_ops_context *o) {
    const struct htp_tensor *w=o->src[0],*x=o->src[1],*out=o->dst;
    const unsigned cols=w->ne[0],blocks=cols/128,rows=out->ne[0],batch=x->ne[1];
    unsigned capacity=batch<128 ? batch : 128;
    if(o->ctx->tuning_flags&BONSAI_HMX_FIT_REUSE) {
        const uintptr_t limit=(uintptr_t)o->ctx->vtcm_base+o->ctx->vtcm_size;
        while(capacity>32) {
            uintptr_t end=hmx_align((uintptr_t)o->ctx->vtcm_base+(size_t)capacity*blocks*4,2048);
            end+=(size_t)blocks*((capacity+31)/32)*8192+32768+(size_t)blocks*16384;
            end=hmx_align(end+(size_t)blocks*8192,256)+(size_t)blocks*512+256;
            if(end<=limit) break;
            // Retain reusable weights when a smaller token group fits VTCM.
            capacity=capacity>64 ? 64 : 32;
        }
    }
    const unsigned token_tiles=(capacity+31)/32,tiles=(rows+127)/128;
    uintptr_t address=(uintptr_t)o->ctx->vtcm_base;
    float *scales=(float *)address;address=hmx_align(address+(size_t)capacity*blocks*4,2048);
    float *cached_scales=bonsai_cached_scales(o->ctx,(size_t)capacity*blocks);
    if(cached_scales) scales=cached_scales;
    uint8_t *activation=(uint8_t *)address;address+=(size_t)blocks*token_tiles*8192;
    uint8_t *linear=(uint8_t *)address;address+=32768;
    uint8_t *weights=(uint8_t *)address;address+=(size_t)blocks*16384;
    int16_t *result=(int16_t *)address;address=hmx_align(address+(size_t)blocks*8192,256);
    HVX_Vector *weight_scales=(HVX_Vector *)address;address+=(size_t)blocks*512;
    uint32_t *bias=(uint32_t *)address;address+=256;
    if(address>(uintptr_t)o->ctx->vtcm_base+o->ctx->vtcm_size) return HTP_STATUS_VTCM_TOO_SMALL;
    // Quantized inputs die after activation packing. Reuse weight storage.
    int8_t *q=(int8_t *)weights;
    if(!o->ctx->hmx_prefill_powered) {
        HAP_power_request_t request;memset(&request,0,sizeof(request));request.type=HAP_power_set_HMX;request.hmx.power_up=TRUE;
        if(HAP_power_set(o->ctx,&request)) return HTP_STATUS_NO_SUPPORT;
        o->ctx->hmx_prefill_powered=true;
    }
    if(qurt_hmx_try_lock()) return HTP_STATUS_NO_SUPPORT;
    memset(bias,0,256);for(unsigned i=0;i<32;++i) bias[i]=0x2000;
    HEX_HMX_BIAS(bias);
    unsigned prep_us=0,compute_us=0,unpack_us=0,dot_us=0,post_us=0;
    // Only an entire contiguous batch can survive here: a chunked batch leaves
    // just its final chunk in VTCM. Any intervening op changes debug_index;
    // each RPC submission also invalidates tl2_input. The format tag includes
    // the batch/layout and the actual scale allocation (including fallback).
    const unsigned input_format=65536u|batch|(cached_scales ? 131072u : 0u);
    const uint64_t input_begin=(uintptr_t)x->data,input_end=input_begin+(uint64_t)batch*cols*4;
    const uint64_t output_begin=(uintptr_t)out->data;
    const uint64_t output_end=output_begin+(uint64_t)(batch-1)*out->nb[1]+(uint64_t)rows*4;
    const bool can_cache=(o->ctx->tuning_flags&BONSAI_HMX_A_CACHE) && capacity==batch &&
        x->nb[1]==(size_t)cols*4 && (output_end<=input_begin || input_end<=output_begin);
    const bool reuse=can_cache && o->ctx->tl2_input==(uintptr_t)x->data && o->ctx->tl2_cols==cols &&
        o->ctx->tl2_format==input_format;
    o->ctx->tl2_input=0;
    for(unsigned start=0;start<batch;start+=capacity) {
        const unsigned tokens=batch-start<capacity ? batch-start : capacity;
        struct hmx_prefill_job p={o,cols,blocks,rows,tokens,start,0,q,scales,activation,linear,weights,NULL,result,weight_scales};
        uint64_t begin=o->ctx->profiler ? HAP_perf_get_time_us() : 0;
        if(!reuse) {
            worker_pool_run_func(o->ctx->worker_pool,hmx_prepare_q,&p,2);
            worker_pool_run_func(o->ctx->worker_pool,hmx_prepare_a,&p,2);
            if(o->ctx->profiler) prep_us+=HAP_perf_get_time_us()-begin;
        }
        begin=o->ctx->profiler ? HAP_perf_get_time_us() : 0;
        for(unsigned tile=0;tile<tiles;++tile) {
            p.tile=tile;p.packed=(const uint8_t *)(uintptr_t)w->data+(size_t)tile*blocks*BONSAI_B5_TILE;
            uint64_t phase=o->ctx->profiler ? HAP_perf_get_time_us() : 0;
            worker_pool_run_func(o->ctx->worker_pool,hmx_prepare_weights,&p,2);
            if(o->ctx->profiler) {const uint64_t now=HAP_perf_get_time_us();unpack_us+=now-phase;phase=now;}
            for(unsigned nt=0;nt<tokens;nt+=32) {
                p.tokens=tokens-nt<32 ? tokens-nt : 32;p.start=start+nt;p.scales=scales+(size_t)nt*blocks;
                for(unsigned block=0;block<blocks;++block) for(unsigned oc=0;oc<4;++oc)
                    hmx_dot128(result+(size_t)(block*4+oc)*1024,activation+((size_t)(nt/32)*blocks+block)*8192,weights+(size_t)block*16384+oc*4096);
                if(o->ctx->profiler) {const uint64_t now=HAP_perf_get_time_us();dot_us+=now-phase;phase=now;}
                worker_pool_run_func(o->ctx->worker_pool,hmx_postprocess,&p,2);
                if(o->ctx->profiler) {const uint64_t now=HAP_perf_get_time_us();post_us+=now-phase;phase=now;}
            }
        }
        if(o->ctx->profiler) compute_us+=HAP_perf_get_time_us()-begin;
    }
    o->kernel_params[24]=unpack_us;o->kernel_params[25]=dot_us;o->kernel_params[26]=post_us;
    o->kernel_params[27]=tiles*blocks*((batch+31)/32);o->kernel_params[28]=1;
    o->kernel_params[29]=16*tiles*blocks*((batch+31)/32);o->kernel_params[30]=prep_us;o->kernel_params[31]=compute_us;
    if(qurt_hmx_unlock()) return HTP_STATUS_NO_SUPPORT;
    if(can_cache) {
        o->ctx->tl2_input=(uintptr_t)x->data;o->ctx->tl2_cols=cols;
        o->ctx->tl2_bytes=(size_t)batch*cols*4u;
        o->ctx->tl2_format=input_format;o->ctx->tl2_index=o->ctx->debug_index;
        o->ctx->tl2_op_preserves_vtcm=true;
    }
    return HTP_STATUS_OK;
}
#include "hmx-prefill-local-quant.h"

struct hmx_pipe_prepare_q_args {
    const struct htp_tensor *x;
    int8_t *q;
    uint32_t *scales_qf_t;
    unsigned cols, first_block, slice_blocks, start_token, tokens, stride_t;
    bool selective;
};
static void hmx_pipe_prepare_q(unsigned nth,unsigned ith,void *data) {
    const struct hmx_pipe_prepare_q_args *p=data;
    const unsigned groups=p->slice_blocks/2u,total=groups*p->tokens;
    const unsigned first=total*ith/nth,last=total*(ith+1)/nth;
    const size_t q_stride=(size_t)p->slice_blocks*128u;
    float sc_pair[2];
    for(unsigned g=first;g<last;++g) {
        if(g+1u<last) {
            const unsigned ng=g+1u,nt=ng/groups,nk=ng%groups;
            const float *nsrc=(const float *)((uintptr_t)p->x->data+(size_t)(p->start_token+nt)*p->x->nb[1])+(size_t)(p->first_block+nk*2u)*128u;
            Q6_l2fetch_AP((void *)nsrc,Q6_P_combine_RR(128,Q6_R_combine_RlRl(128,8)));
        }
        const unsigned token=g/groups,k=g%groups;
        const float *src=(const float *)((uintptr_t)p->x->data+(size_t)(p->start_token+token)*p->x->nb[1])+(size_t)(p->first_block+k*2u)*128u;
        quantize_q8k(src,p->q+(size_t)token*q_stride+k*256u,sc_pair,256u,true);
        ((float *)p->scales_qf_t)[(size_t)k*p->stride_t+token]=sc_pair[0];
    }
}

struct hmx_pipe_prepare_qa64_args {
    const struct htp_tensor *x;
    uint8_t *activation;
    uint32_t *scales_qf_t;
    unsigned first_block, slice_blocks, start_token, tokens, queries, stride_t;
};
static inline __attribute__((always_inline)) void hmx_pipe_store_a64_block(
    uint8_t *activation, unsigned slice_blocks, unsigned q64, unsigned b, unsigned pair,
    HVX_Vector s0, HVX_Vector s1, HVX_Vector s2, HVX_Vector s3
) {
    const HVX_VectorPair ab=Q6_W_vshuff_VVR(s2,s0,-1);
    const HVX_VectorPair cd=Q6_W_vshuff_VVR(s3,s1,-1);
    const HVX_VectorPair lo=Q6_W_vshuff_VVR(Q6_V_lo_W(cd),Q6_V_lo_W(ab),-2);
    const HVX_VectorPair hi=Q6_W_vshuff_VVR(Q6_V_hi_W(cd),Q6_V_hi_W(ab),-2);
    uint8_t *dst=activation+((size_t)q64*slice_blocks+b)*8192u+pair*128u;
    *(HVX_Vector *)(dst+0u)=Q6_V_lo_W(lo);
    *(HVX_Vector *)(dst+2048u)=Q6_V_hi_W(lo);
    *(HVX_Vector *)(dst+4096u)=Q6_V_lo_W(hi);
    *(HVX_Vector *)(dst+6144u)=Q6_V_hi_W(hi);
}
static void hmx_pipe_prepare_qa64(unsigned nth,unsigned ith,void *data) {
    const struct hmx_pipe_prepare_qa64_args *p=data;
    const unsigned groups=p->slice_blocks/2u,pairs=p->queries*16u,total=pairs*groups;
    const HVX_Vector bias80=Q6_Vb_vsplat_R((int32_t)0x80808080u);
    const uintptr_t x_base=(uintptr_t)p->x->data;
    const size_t x_nb1=p->x->nb[1];
    unsigned qp=0u,k=ith;
    while(k>=groups) {
        k-=groups;
        ++qp;
    }
    for(unsigned idx=ith;idx<total;idx+=nth) {
        unsigned nqp=qp,nk=k+nth;
        while(nk>=groups) {
            nk-=groups;
            ++nqp;
        }
        const unsigned q64=qp>>4u,pair=qp&15u;
        const unsigned rs[4]={q64*64u+pair*2u,q64*64u+pair*2u+1u,q64*64u+pair*2u+32u,q64*64u+pair*2u+33u};
        const size_t k_off=(size_t)(p->first_block+k*2u)*512u;
        const bool have_next=(idx+nth<total);
        const unsigned nq64=nqp>>4u,npair=nqp&15u;
        const unsigned nrs[4]={nq64*64u+npair*2u,nq64*64u+npair*2u+1u,nq64*64u+npair*2u+32u,nq64*64u+npair*2u+33u};
        const size_t nk_off=(size_t)(p->first_block+nk*2u)*512u;
        HVX_Vector ql[4],qh[4];
        for(unsigned w=0;w<4u;++w) {
            if(have_next && nrs[w]<p->tokens) {
                Q6_l2fetch_AP((void *)(x_base+(size_t)(p->start_token+nrs[w])*x_nb1+nk_off),Q6_P_combine_RR(128,Q6_R_combine_RlRl(128,8)));
            }
            const unsigned ri=rs[w];
            if(ri<p->tokens) {
                const float *src=(const float *)(x_base+(size_t)(p->start_token+ri)*x_nb1+k_off);
                HVX_Vector v0,v1;
                float sc=0.0f;
                quantize_q8k_256_vecs(src,&v0,&v1,&sc);
                ((float *)p->scales_qf_t)[(size_t)k*p->stride_t+ri]=sc;
                ql[w]=Q6_V_vxor_VV(v0,bias80);
                qh[w]=Q6_V_vxor_VV(v1,bias80);
            } else {
                ql[w]=bias80;
                qh[w]=bias80;
            }
        }
        hmx_pipe_store_a64_block(p->activation,p->slice_blocks,q64,k*2u,pair,ql[0],ql[1],ql[2],ql[3]);
        hmx_pipe_store_a64_block(p->activation,p->slice_blocks,q64,k*2u+1u,pair,qh[0],qh[1],qh[2],qh[3]);
        qp=nqp;
        k=nk;
    }
}

struct hmx_pipe_prepare_a_args {
    const int8_t *q;
    uint8_t *activation;
    unsigned tokens, slice_blocks, queries, mode_64;
};
static void hmx_pipe_prepare_a(unsigned nth,unsigned ith,void *data) {
    const struct hmx_pipe_prepare_a_args *p=data;
    const unsigned pairs=p->queries*16u,total=pairs*p->slice_blocks;
    const size_t q_stride=(size_t)p->slice_blocks*128u;
    if(p->mode_64) {
        const HVX_Vector bias80=Q6_Vb_vsplat_R((int32_t)0x80808080u);
        for(unsigned idx=ith;idx<total;idx+=nth) {
            const unsigned qp=idx/p->slice_blocks,b=idx%p->slice_blocks;
            const unsigned q64=qp>>4u,pair=qp&15u;
            const unsigned r0=q64*64u+pair*2u,r1=r0+1u,r2=r0+32u,r3=r0+33u;
            const HVX_Vector s0=r0<p->tokens ? Q6_V_vxor_VV(*(const HVX_UVector *)(p->q+(size_t)r0*q_stride+b*128u),bias80) : bias80;
            const HVX_Vector s1=r1<p->tokens ? Q6_V_vxor_VV(*(const HVX_UVector *)(p->q+(size_t)r1*q_stride+b*128u),bias80) : bias80;
            const HVX_Vector s2=r2<p->tokens ? Q6_V_vxor_VV(*(const HVX_UVector *)(p->q+(size_t)r2*q_stride+b*128u),bias80) : bias80;
            const HVX_Vector s3=r3<p->tokens ? Q6_V_vxor_VV(*(const HVX_UVector *)(p->q+(size_t)r3*q_stride+b*128u),bias80) : bias80;
            const HVX_VectorPair ab=Q6_W_vshuff_VVR(s2,s0,-1);
            const HVX_VectorPair cd=Q6_W_vshuff_VVR(s3,s1,-1);
            const HVX_VectorPair lo=Q6_W_vshuff_VVR(Q6_V_lo_W(cd),Q6_V_lo_W(ab),-2);
            const HVX_VectorPair hi=Q6_W_vshuff_VVR(Q6_V_hi_W(cd),Q6_V_hi_W(ab),-2);
            uint8_t *dst=p->activation+((size_t)q64*p->slice_blocks+b)*8192u+pair*128u;
            *(HVX_Vector *)(dst+0u)=Q6_V_lo_W(lo);
            *(HVX_Vector *)(dst+2048u)=Q6_V_hi_W(lo);
            *(HVX_Vector *)(dst+4096u)=Q6_V_lo_W(hi);
            *(HVX_Vector *)(dst+6144u)=Q6_V_hi_W(hi);
        }
    } else {
        for(unsigned idx=ith;idx<total;idx+=nth) {
            const unsigned pair=idx/p->slice_blocks,b=idx%p->slice_blocks,t0=pair*2u;
            const HVX_Vector q0=t0<p->tokens ? *(const HVX_UVector *)(p->q+(size_t)t0*q_stride+b*128u) : Q6_V_vzero();
            const HVX_Vector q1=t0+1u<p->tokens ? *(const HVX_UVector *)(p->q+(size_t)(t0+1u)*q_stride+b*128u) : Q6_V_vzero();
            const HVX_VectorPair a0=Q6_Wh_vunpack_Vb(q0),a1=Q6_Wh_vunpack_Vb(q1);
            const HVX_VectorPair lo=Q6_W_vshuff_VVR(Q6_V_lo_W(a1),Q6_V_lo_W(a0),-2);
            const HVX_VectorPair hi=Q6_W_vshuff_VVR(Q6_V_hi_W(a1),Q6_V_hi_W(a0),-2);
            uint8_t *dst=p->activation+(size_t)b*8192u+pair*128u;
            *(HVX_Vector *)(dst+0u)=Q6_V_lo_W(lo);
            *(HVX_Vector *)(dst+2048u)=Q6_V_hi_W(lo);
            *(HVX_Vector *)(dst+4096u)=Q6_V_lo_W(hi);
            *(HVX_Vector *)(dst+6144u)=Q6_V_hi_W(hi);
        }
    }
}

struct hmx_pipe_prepare_w_args {
    const uint8_t *packed_tile;
    uint8_t *weights;
    HVX_Vector *weight_scales; /* [cur_tiles * 4][slice_blocks] */
    HVX_Vector *corr_vh;       /* [cur_tiles * 4][slice_blocks] */
    unsigned full_blocks;
    unsigned slice_blocks;
    unsigned cur_tiles;
    unsigned use_b5;
    unsigned mode_64;
};
static void hmx_pipe_prepare_weights(unsigned nth,unsigned ith,void *data) {
    const struct hmx_pipe_prepare_w_args *p=data;
    const unsigned slice_b=p->slice_blocks,full_b=p->full_blocks;
    const unsigned total=p->cur_tiles*slice_b,first=total*ith/nth,last=total*(ith+1u)/nth;
    const size_t tile_bytes=p->use_b5 ? (size_t)BONSAI_B5_TILE : (size_t)4352u;
    const unsigned scale_off=p->use_b5 ? BONSAI_B5_CODES : 4096u;
    const unsigned fetch_lines=p->use_b5 ? 28u : 34u;
    const HVX_Vector one=Q6_Vh_vsplat_R(0x3c00),qzero=Q6_Vqf32_vadd_VsfVsf(Q6_V_vzero(),Q6_V_vzero());
    const bool contig=(slice_b==full_b);
    if(first<last) {
        if(contig) {
            const unsigned nblk=last-first;
            const unsigned init_b=(nblk*fetch_lines<=255u) ? nblk : (nblk<4u ? nblk : 4u);
            hex_l2fetch(p->packed_tile+(size_t)first*tile_bytes,128,128,init_b*fetch_lines);
        } else {
            const unsigned ti0=first/slice_b,b0=first%slice_b;
            const unsigned rem0=slice_b-b0;
            const unsigned init_b=rem0<4u ? rem0 : 4u;
            hex_l2fetch(p->packed_tile+((size_t)ti0*full_b+b0)*tile_bytes,128,128,init_b*fetch_lines);
        }
    }
    const bool single_fetch=contig && ((last-first)*fetch_lines<=255u);
    for(unsigned idx=first;idx<last;++idx) {
        const unsigned ti=idx/slice_b,b=idx%slice_b;
        const uint8_t *src=p->packed_tile+((size_t)ti*full_b+b)*tile_bytes;
        if(!single_fetch) {
            if(contig) {
                if(((idx-first)&3u)==1u && idx+3u<last) {
                    const unsigned rem=last-(idx+3u);
                    hex_l2fetch(src+3u*tile_bytes,128,128,(rem<4u?rem:4u)*fetch_lines);
                }
            } else if((b&3u)==1u && b+3u<slice_b && idx+3u<last) {
                const unsigned rem=slice_b-(b+3u);
                const unsigned lim=last-(idx+3u);
                const unsigned cnt=rem<lim?rem:lim;
                hex_l2fetch(src+3u*tile_bytes,128,128,(cnt<4u?cnt:4u)*fetch_lines);
            }
        }
        uint8_t *w_dst=p->weights+(size_t)idx*16384u;
        const unsigned oc_base=ti*4u;
        if(p->mode_64) {
            HVX_Vector corr[4];
            if(p->use_b5) hmx_expand_b5_fused_corr(src,w_dst,corr);
            else hmx_expand_tl2_fused_corr(src,w_dst,corr);
            p->corr_vh[(size_t)(oc_base+0u)*slice_b+b]=corr[0];
            p->corr_vh[(size_t)(oc_base+1u)*slice_b+b]=corr[1];
            p->corr_vh[(size_t)(oc_base+2u)*slice_b+b]=corr[2];
            p->corr_vh[(size_t)(oc_base+3u)*slice_b+b]=corr[3];
        } else {
            if(p->use_b5) hmx_expand_b5_fused(src,w_dst);
            else hmx_expand_tl2_fused_nocs(src,w_dst);
        }
        const HVX_VectorPair s0=Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(__builtin_nontemporal_load((const HVX_Vector *)(src+scale_off))),one);
        const HVX_VectorPair s1=Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(__builtin_nontemporal_load((const HVX_Vector *)(src+scale_off+128u))),one);
        p->weight_scales[(size_t)(oc_base+0u)*slice_b+b]=Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(s0),qzero);
        p->weight_scales[(size_t)(oc_base+1u)*slice_b+b]=Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(s0),qzero);
        p->weight_scales[(size_t)(oc_base+2u)*slice_b+b]=Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(s1),qzero);
        p->weight_scales[(size_t)(oc_base+3u)*slice_b+b]=Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(s1),qzero);
    }
}

struct bonsai_hmx_post_args {
    struct bonsai_hmx_pipe *pipe;
    const HVX_Vector *weight_scales;
    const HVX_Vector *corr_vh;
    const uint32_t *scales_qf_t;
    float *out_data;
    size_t out_nb1;
    unsigned tile_row_base,rows,tokens,blocks,queries,oc_count,stride_t,start_token,is_first_k,is_last_k;
};
extern void bonsai_hmx_consume(unsigned nth,unsigned ith,void *data);

static int hmx_prefill_pipe64(struct htp_ops_context *o) {
    const struct htp_tensor *w=o->src[0],*x=o->src[1],*out=o->dst;
    const unsigned cols=w->ne[0],blocks=cols/128u,rows=out->ne[0],batch=x->ne[1],tiles=(rows+127u)/128u;
    const unsigned use_b5=bonsai_use_b5(rows) ? 1u : 0u;
    const size_t tile_bytes=use_b5 ? (size_t)BONSAI_B5_TILE : (size_t)4352u;
    const unsigned capacity=batch<128u ? batch : 128u;
    const unsigned stride_t=(capacity+31u)&~31u;
    const unsigned queries_cap=capacity>64u ? 2u : 1u,mode64_cap=capacity>32u ? 1u : 0u;
    const uintptr_t base=(uintptr_t)o->ctx->vtcm_base,limit=base+o->ctx->vtcm_size;
    const size_t per_block=(size_t)queries_cap*8192u+16384u+2u*(mode64_cap?4096u:2048u)+512u+(mode64_cap?512u:0u);
    const size_t fixed_vtcm=4096u; /* 512B bias + alignment slack */
    if(o->ctx->vtcm_size<=fixed_vtcm || (o->ctx->vtcm_size-fixed_vtcm)/per_block<2u) return HTP_STATUS_VTCM_TOO_SMALL;
    unsigned max_slice=((unsigned)((o->ctx->vtcm_size-fixed_vtcm)/per_block))&~1u;
    if(max_slice<2u) return HTP_STATUS_VTCM_TOO_SMALL;
    unsigned n_slices=(blocks+max_slice-1u)/max_slice;
    unsigned balanced=((blocks+n_slices-1u)/n_slices+1u)&~1u;
    if(balanced>max_slice) balanced=max_slice;
    uint32_t *scales_qf_t=(uint32_t *)bonsai_cached_scales(o->ctx,(size_t)(balanced/2u)*stride_t);
    if(!scales_qf_t) return HTP_STATUS_NO_SUPPORT;
    if(!o->ctx->hmx_prefill_powered) {
        HAP_power_request_t request;memset(&request,0,sizeof(request));request.type=HAP_power_set_HMX;request.hmx.power_up=TRUE;
        if(HAP_power_set(o->ctx,&request)) return HTP_STATUS_NO_SUPPORT;
        o->ctx->hmx_prefill_powered=true;
    }
    if(bonsai_hmx_pipe_ensure(o->ctx)) return HTP_STATUS_NO_SUPPORT;
    struct bonsai_hmx_pipe *pipe=o->ctx->hmx_pipe;

    const unsigned single_slice=(balanced==blocks && capacity==batch);
    const unsigned input_format=262144u|(mode64_cap?131072u:0u)|batch;
    const uint64_t input_begin=(uintptr_t)x->data,input_end=input_begin+(uint64_t)batch*cols*4u;
    const uint64_t output_begin=(uintptr_t)out->data,output_end=output_begin+(uint64_t)(batch-1u)*out->nb[1]+(uint64_t)rows*4u;
    const bool can_cache=(o->ctx->tuning_flags&BONSAI_HMX_A_CACHE) && single_slice &&
        x->nb[1]==(size_t)cols*4u && (output_end<=input_begin || input_end<=output_begin);
    const bool reuse=can_cache && o->ctx->tl2_input==(uintptr_t)x->data && o->ctx->tl2_cols==cols &&
        o->ctx->tl2_format==input_format;
    o->ctx->tl2_input=0;

    unsigned prep_us=0,compute_us=0,unpack_us=0,dot_us=0,post_us=0;
    unsigned gen=__atomic_load_n(&pipe->panel_done,__ATOMIC_RELAXED);
    pipe->error=0;

    for(unsigned start=0;start<batch;start+=128u) {
        const unsigned tokens=batch-start<128u ? batch-start : 128u;
        const unsigned mode_64=tokens>32u ? 1u : 0u;
        const unsigned queries=mode_64 ? (tokens+63u)/64u : 1u;
        const size_t t_block_bytes=mode_64 ? 4096u : 2048u;
        for(unsigned first_b=0;first_b<blocks;first_b+=balanced) {
            const unsigned slice_b=blocks-first_b<balanced ? blocks-first_b : balanced;
            uintptr_t addr=base;
            uint8_t *activation=(uint8_t *)addr; addr+=(size_t)queries*slice_b*8192u;
            addr=hmx_align(addr,2048u);
            uint8_t *raw=(uint8_t *)addr; addr+=2u*(size_t)slice_b*t_block_bytes;
            addr=hmx_align(addr,256u);
            uint32_t *bias_b2=(uint32_t *)addr,*bias_b3=bias_b2+64u;
            addr+=512u;
            const size_t avail_w=(limit>addr) ? (size_t)(limit-addr) : 0u;
            const size_t per_tile_w=(size_t)slice_b*(16384u+512u+(mode_64?512u:0u));
            unsigned tpp=per_tile_w ? (unsigned)(avail_w/per_tile_w) : 1u;
            if(tpp>4u) tpp=4u;
            if(tpp>tiles) tpp=tiles;
            if(tpp<1u) return HTP_STATUS_VTCM_TOO_SMALL;
            uint8_t *weights=(uint8_t *)addr; addr+=(size_t)tpp*slice_b*16384u;
            HVX_Vector *weight_scales=(HVX_Vector *)addr; addr+=(size_t)tpp*slice_b*512u;
            HVX_Vector *corr_vh=mode_64 ? (HVX_Vector *)addr : NULL; if(mode_64) addr+=(size_t)tpp*slice_b*512u;
            if(addr>limit) return HTP_STATUS_VTCM_TOO_SMALL;
            memset(bias_b2,0,512u);
            for(unsigned i=0;i<32u;++i) {bias_b2[i]=0x2000u;bias_b3[i]=0x200000u;}

            uint64_t t_begin=o->ctx->profiler ? HAP_perf_get_time_us() : 0;
            if(!reuse || start || first_b) {
                if(mode_64) {
                    struct hmx_pipe_prepare_qa64_args qaa={x,activation,scales_qf_t,first_b,slice_b,start,tokens,queries,stride_t};
                    worker_pool_run_func(o->ctx->worker_pool,hmx_pipe_prepare_qa64,&qaa,2);
                } else {
                    int8_t *q=(int8_t *)weights;
                    struct hmx_pipe_prepare_q_args qa={x,q,scales_qf_t,cols,first_b,slice_b,start,tokens,stride_t,true};
                    worker_pool_run_func(o->ctx->worker_pool,hmx_pipe_prepare_q,&qa,2);
                    struct hmx_pipe_prepare_a_args aa={q,activation,tokens,slice_b,queries,mode_64};
                    worker_pool_run_func(o->ctx->worker_pool,hmx_pipe_prepare_a,&aa,2);
                }
                const unsigned n_sc_vecs=((slice_b/2u)*stride_t)/32u;
                const HVX_Vector vzero_sc=Q6_V_vzero();
                for(unsigned sv=0u;sv<n_sc_vecs;++sv) {
                    HVX_UVector *vp=(HVX_UVector *)((uint8_t *)scales_qf_t+(size_t)sv*128u);
                    *vp=Q6_Vqf32_vadd_VsfVsf(*vp,vzero_sc);
                }
                if(o->ctx->profiler) prep_us+=HAP_perf_get_time_us()-t_begin;
            }

            const unsigned is_first_k=(first_b==0u) ? 1u : 0u;
            const unsigned is_last_k=(first_b+slice_b==blocks) ? 1u : 0u;
            const uint64_t comp_start=o->ctx->profiler ? HAP_perf_get_time_us() : 0;

            for(unsigned tile=0;tile<tiles;tile+=tpp) {
                const unsigned cur_tiles=(tiles-tile<tpp) ? (tiles-tile) : tpp;
                const unsigned row_base=tile*128u;
                const unsigned rem_rows=rows-row_base;
                const unsigned rem_ocs=(rem_rows+31u)/32u;
                const unsigned oc_count=rem_ocs>(cur_tiles*4u) ? (cur_tiles*4u) : rem_ocs;
                const uint8_t *packed_tile=(const uint8_t *)(uintptr_t)w->data+((size_t)tile*blocks+first_b)*tile_bytes;

                uint64_t ph=o->ctx->profiler ? HAP_perf_get_time_us() : 0;
                struct hmx_pipe_prepare_w_args wa={packed_tile,weights,weight_scales,corr_vh,blocks,slice_b,cur_tiles,use_b5,mode_64};
                worker_pool_run_func(o->ctx->worker_pool,hmx_pipe_prepare_weights,&wa,2);
                if(o->ctx->profiler) {const uint64_t now=HAP_perf_get_time_us();unpack_us+=now-ph;ph=now;}

                const bool final_panel=(start+128u>=batch && is_last_k && tile+cur_tiles>=tiles);
                pipe->fa_mode=0u;
                pipe->a=activation; pipe->w=weights; pipe->raw=raw;
                pipe->bias_b2=bias_b2; pipe->bias_b3=bias_b3;
                pipe->blocks=slice_b; pipe->queries=queries; pipe->oc_count=oc_count;
                pipe->mode_64=mode_64; pipe->lock_op=final_panel ? 2u : 0u;
                pipe->ticket_bytes=(size_t)slice_b*t_block_bytes;
                pipe->produced=0u; pipe->consumed[0]=0u; pipe->consumed[1]=0u;
                ++gen;
                __atomic_store_n(&pipe->panel_ready,gen,__ATOMIC_RELEASE);
                qurt_futex_wake((void *)&pipe->panel_ready,1);

                struct bonsai_hmx_post_args pa={
                    pipe,weight_scales,corr_vh,scales_qf_t,(float *)(uintptr_t)out->data,out->nb[1],
                    row_base,rows,tokens,slice_b,queries,oc_count,stride_t,start,is_first_k,is_last_k};
                worker_pool_run_func(o->ctx->worker_pool,bonsai_hmx_consume,&pa,2);

                while(__atomic_load_n(&pipe->panel_done,__ATOMIC_ACQUIRE)<gen) {
                    qurt_futex_wait((void *)&pipe->panel_done,gen-1u);
                }
                if(__atomic_load_n(&pipe->error,__ATOMIC_ACQUIRE)) return HTP_STATUS_NO_SUPPORT;
                if(o->ctx->profiler) post_us+=HAP_perf_get_time_us()-ph;
            }
            if(o->ctx->profiler) compute_us+=HAP_perf_get_time_us()-comp_start;
        }
    }
    o->kernel_params[24]=unpack_us;o->kernel_params[25]=dot_us;o->kernel_params[26]=post_us;
    o->kernel_params[27]=tiles*blocks*((batch+31)/32);o->kernel_params[28]=1;
    o->kernel_params[29]=16*tiles*blocks*((batch+63)/64);o->kernel_params[30]=prep_us;o->kernel_params[31]=compute_us;
    if(can_cache) {
        o->ctx->tl2_input=(uintptr_t)x->data;o->ctx->tl2_cols=cols;
        o->ctx->tl2_bytes=(size_t)batch*cols*4u;
        o->ctx->tl2_format=input_format;o->ctx->tl2_index=o->ctx->debug_index;
        o->ctx->tl2_op_preserves_vtcm=true;
    }
    return HTP_STATUS_OK;
}

int op_bonsai_hmx_prefill(struct htp_ops_context *o) {
    const struct htp_tensor *w=o->src[0],*x=o->src[1],*out=o->dst;
    const unsigned cols=w->ne[0],rows=out->ne[0],batch=x->ne[1],blocks=cols/128;
    if(!rows || rows>w->ne[1] || cols%256 || !batch || o->n_threads!=2) return HTP_STATUS_NO_SUPPORT;
    if(o->flags&HTP_OPFLAGS_SKIP_COMPUTE) return HTP_STATUS_OK;
    if(o->ctx->tuning_flags&BONSAI_HMX_PIPE64) {
        int status=hmx_prefill_pipe64(o);
        if(status!=HTP_STATUS_NO_SUPPORT && status!=HTP_STATUS_VTCM_TOO_SMALL) return status;
        if(!bonsai_use_b5(rows)) return status;
    }
    if(!bonsai_use_b5(rows)) return HTP_STATUS_NO_SUPPORT;
    if(batch>32 && (o->ctx->tuning_flags&BONSAI_HMX_REUSE)) {
        int status=hmx_prefill_reuse(o);
        if(status==HTP_STATUS_VTCM_TOO_SMALL && (o->ctx->tuning_flags&BONSAI_HMX_CHUNK_QUANT))
            status=hmx_prefill_local_quant(o);
        if(status!=HTP_STATUS_VTCM_TOO_SMALL) return status;
    }
    const unsigned capacity=batch<32 ? batch : 32,tiles=(rows+127)/128;
    uintptr_t address=(uintptr_t)o->ctx->vtcm_base;
    int8_t *q=(int8_t *)address;address=hmx_align(address+(size_t)capacity*cols+128,128);
    float *scales=(float *)address;address=hmx_align(address+(size_t)capacity*blocks*4,2048);
    float *cached_scales=bonsai_cached_scales(o->ctx,(size_t)capacity*blocks);
    if(cached_scales) scales=cached_scales;
    uint8_t *activation=(uint8_t *)address;address=hmx_align(address+(size_t)(cols/32)*2048,128);
    uint8_t *linear=(uint8_t *)address;address+=32768;
    uint8_t *weights=(uint8_t *)address;address+=(size_t)blocks*16384;
    int16_t *result=(int16_t *)address;address=hmx_align(address+(size_t)blocks*8192,256);
    HVX_Vector *weight_scales=(HVX_Vector *)address;address+=(size_t)blocks*512;
    uint32_t *bias=(uint32_t *)address;address+=256;
    if(address>(uintptr_t)o->ctx->vtcm_base+o->ctx->vtcm_size) {
        if(o->ctx->tuning_flags&BONSAI_HMX_CHUNKED) return hmx_prefill_chunked(o,q,scales,activation,linear);
        return HTP_STATUS_VTCM_TOO_SMALL;
    }
    if(!o->ctx->hmx_prefill_powered) {
        HAP_power_request_t request;memset(&request,0,sizeof(request));request.type=HAP_power_set_HMX;request.hmx.power_up=TRUE;
        if(HAP_power_set(o->ctx,&request)) return HTP_STATUS_NO_SUPPORT;
        o->ctx->hmx_prefill_powered=true;
    }
    if(qurt_hmx_try_lock()) return HTP_STATUS_NO_SUPPORT;
    memset(bias,0,256);for(unsigned i=0;i<32;++i) bias[i]=0x2000;
    HEX_HMX_BIAS(bias);
    unsigned prep_us=0,compute_us=0,unpack_us=0,dot_us=0,post_us=0;
    o->ctx->tl2_input=0;
    for(unsigned start=0;start<batch;start+=32) {
        const unsigned tokens=batch-start<32 ? batch-start : 32;
        struct hmx_prefill_job p={o,cols,blocks,rows,tokens,start,0,q,scales,activation,linear,weights,NULL,result,weight_scales};
        uint64_t begin=o->ctx->profiler ? HAP_perf_get_time_us() : 0;
        worker_pool_run_func(o->ctx->worker_pool,hmx_prepare_q,&p,2);
        worker_pool_run_func(o->ctx->worker_pool,hmx_prepare_a,&p,2);
        if(o->ctx->profiler) prep_us+=HAP_perf_get_time_us()-begin;
        begin=o->ctx->profiler ? HAP_perf_get_time_us() : 0;
        for(unsigned tile=0;tile<tiles;++tile) {
            p.tile=tile;p.packed=(const uint8_t *)(uintptr_t)w->data+(size_t)tile*blocks*BONSAI_B5_TILE;
            uint64_t phase=o->ctx->profiler ? HAP_perf_get_time_us() : 0;
            worker_pool_run_func(o->ctx->worker_pool,hmx_prepare_weights,&p,2);
            if(o->ctx->profiler) {const uint64_t now=HAP_perf_get_time_us();unpack_us+=now-phase;phase=now;}
            for(unsigned block=0;block<blocks;++block) for(unsigned oc=0;oc<4;++oc)
                hmx_dot128(result+(size_t)(block*4+oc)*1024,activation+(size_t)block*8192,weights+(size_t)block*16384+oc*4096);
            if(o->ctx->profiler) {const uint64_t now=HAP_perf_get_time_us();dot_us+=now-phase;phase=now;}
            worker_pool_run_func(o->ctx->worker_pool,hmx_postprocess,&p,2);
            if(o->ctx->profiler) post_us+=HAP_perf_get_time_us()-phase;
        }
        if(o->ctx->profiler) compute_us+=HAP_perf_get_time_us()-begin;
    }
    o->kernel_params[24]=unpack_us;o->kernel_params[25]=dot_us;o->kernel_params[26]=post_us;
    o->kernel_params[27]=tiles*blocks*((batch+31)/32);o->kernel_params[28]=1;
    o->kernel_params[29]=16*tiles*blocks*((batch+31)/32);o->kernel_params[30]=prep_us;o->kernel_params[31]=compute_us;
    return qurt_hmx_unlock() ? HTP_STATUS_NO_SUPPORT : HTP_STATUS_OK;
}
