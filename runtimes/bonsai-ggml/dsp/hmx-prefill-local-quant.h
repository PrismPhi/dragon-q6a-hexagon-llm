#include "hmx_v68_inline.h"
static void hmx_postprocess_spilled(unsigned nth,unsigned ith,void *data) {
    const struct hmx_chunk_job *chunk=data;
    const struct hmx_prefill_job *p=chunk->p;
    if(p->o->ctx->tuning_flags&BONSAI_HMX_POST_PAIRED) {
        hmx_postprocess_paired(p,nth,ith,chunk->first_block,NULL);return;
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
            const unsigned token=pair*2;
            const bool live=token+1<p->tokens;
            float *dst0=(float *)((uintptr_t)out->data+(size_t)(p->start+token)*out->nb[1])+row;
            float *dst1=live ? (float *)((uintptr_t)out->data+(size_t)(p->start+token+1)*out->nb[1])+row : dst0;
            HVX_Vector total0=qzero,total1=qzero;
            if(offset) {
                if(valid==32) {total0=*(const HVX_UVector *)dst0;total1=*(const HVX_UVector *)dst1;}
                else {
                    float tail[32] __attribute__((aligned(128)))={0};
                    memcpy(tail,dst0,valid*4);total0=*(const HVX_Vector *)tail;
                    memcpy(tail,dst1,valid*4);total1=*(const HVX_Vector *)tail;
                }
            }
            const float *scale0=p->scales+(size_t)token*total_blocks+offset;
            const float *scale1=live ? scale0+total_blocks : scale0;
            for(unsigned block=0;block<p->blocks;++block) {
                const HVX_Vector raw=Q6_Vh_vdeal_Vh(*(const HVX_Vector *)(p->result+(size_t)(block*4+oc)*1024+pair*64));
                const HVX_VectorPair integers=Q6_Ww_vunpack_Vh(raw);
                const HVX_Vector ws=p->weight_scales[block*4+oc];
                const HVX_Vector d0=Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(ws,splat_float(scale0[block])));
                const HVX_Vector d1=Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(ws,splat_float(scale1[block])));
                total0=Q6_Vqf32_vadd_Vqf32Vqf32(total0,Q6_Vqf32_vmpy_VsfVsf(hmx_integer(Q6_V_lo_W(integers)),d0));
                total1=Q6_Vqf32_vadd_Vqf32Vqf32(total1,Q6_Vqf32_vmpy_VsfVsf(hmx_integer(Q6_V_hi_W(integers)),d1));
            }
            // Keep qfloat bits in the destination until the final K chunk.
            hmx_store(dst0,final ? Q6_Vsf_equals_Vqf32(total0) : total0,valid);
            if(live) hmx_store(dst1,final ? Q6_Vsf_equals_Vqf32(total1) : total1,valid);
        }
    }
}

static void hmx_prepare_local_q(unsigned nth,unsigned ith,void *data) {
    const struct hmx_chunk_job *chunk=data;
    const struct hmx_prefill_job *p=chunk->p;
    const struct htp_tensor *x=p->o->src[1];
    const unsigned groups=p->blocks/2,total=groups*p->tokens,first=total*ith/nth,last=total*(ith+1)/nth;
    for(unsigned g=first;g<last;) {
        const unsigned token=g/groups,k=g%groups,count=last-g<groups-k ? last-g : groups-k;
        const float *src=(const float *)((uintptr_t)x->data+(size_t)(p->start+token)*x->nb[1])+chunk->first_block*128+k*256;
        quantize_q8k(src,p->q+(size_t)token*p->blocks*128+k*256,
                     p->scales+(size_t)token*(p->cols/128)+chunk->first_block+k*2,count*256,(p->o->ctx->tuning_flags&BONSAI_Q8_LANE_REPAIR)!=0);
        g+=count;
    }
}

static void hmx_prepare_local_a(unsigned nth,unsigned ith,void *data) {
    const struct hmx_prefill_job *p=data;
    const unsigned pairs=(p->tokens+1)/2,tiles=p->blocks*4,total=pairs*tiles;
    for(unsigned i=total*ith/nth;i<total*(ith+1)/nth;++i) {
        const unsigned pair=i/tiles,k=i%tiles,token=pair*2;
        const HVX_Vector q0=*(const HVX_UVector *)(p->q+(size_t)token*p->blocks*128+k*32);
        const HVX_Vector q1=token+1<p->tokens ? *(const HVX_UVector *)(p->q+(size_t)(token+1)*p->blocks*128+k*32) : Q6_V_vzero();
        const HVX_Vector a0=Q6_V_lo_W(Q6_Wh_vunpack_Vb(q0)),a1=Q6_V_lo_W(Q6_Wh_vunpack_Vb(q1));
        *(HVX_Vector *)(p->activation+(size_t)(token/32)*p->blocks*8192+(size_t)k*2048+(pair%16)*128)=Q6_V_lo_W(Q6_W_vshuff_VVR(a1,a0,-2));
    }
}

static int hmx_prefill_local_quant(struct htp_ops_context *o) {
    const struct htp_tensor *w=o->src[0],*x=o->src[1],*out=o->dst;
    const unsigned cols=w->ne[0],blocks=cols/128,rows=out->ne[0],batch=x->ne[1];
    const unsigned capacity=batch<128 ? batch : 128,token_tiles=(capacity+31)/32,tiles=(rows+127)/128;
    const uintptr_t limit=(uintptr_t)o->ctx->vtcm_base+o->ctx->vtcm_size;
    uintptr_t address=(uintptr_t)o->ctx->vtcm_base;
    float *scales=(float *)address;address=hmx_align(address+(size_t)capacity*blocks*4,128);
    float *cached_scales=bonsai_cached_scales(o->ctx,(size_t)capacity*blocks);
    if(cached_scales) scales=cached_scales;
    uint8_t *linear=(uint8_t *)address;address=hmx_align(address+32768,256);
    uint32_t *bias=(uint32_t *)address;address=hmx_align(address+256,2048);
    const unsigned per_block=token_tiles*8192+25088;
    if(address>limit || limit-address<2*per_block) return HTP_STATUS_VTCM_TOO_SMALL;
    unsigned chunk_blocks=((limit-address)/per_block)&~1u;if(chunk_blocks>blocks) chunk_blocks=blocks;
    uint8_t *activation=(uint8_t *)address;address+=(size_t)chunk_blocks*token_tiles*8192;
    uint8_t *weights=(uint8_t *)address;address+=(size_t)chunk_blocks*16384;
    int16_t *result=(int16_t *)address;address+=(size_t)chunk_blocks*8192;
    HVX_Vector *weight_scales=(HVX_Vector *)address;
    // Q8 inputs die after activation packing and fit in the weight area.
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
    o->ctx->tl2_input=0;
    for(unsigned start=0;start<batch;start+=capacity) {
        const unsigned tokens=batch-start<capacity ? batch-start : capacity;
        struct hmx_prefill_job p={o,cols,blocks,rows,tokens,start,0,q,scales,activation,linear,weights,NULL,result,weight_scales};
        for(unsigned first=0;first<blocks;first+=chunk_blocks) {
            p.blocks=blocks-first<chunk_blocks ? blocks-first : chunk_blocks;
            p.tokens=tokens;p.start=start;p.scales=scales;
            struct hmx_chunk_job chunk={&p,first,NULL};
            uint64_t phase=o->ctx->profiler ? HAP_perf_get_time_us() : 0;
            worker_pool_run_func(o->ctx->worker_pool,hmx_prepare_local_q,&chunk,2);
            worker_pool_run_func(o->ctx->worker_pool,hmx_prepare_local_a,&p,2);
            if(o->ctx->profiler) {const uint64_t now=HAP_perf_get_time_us();prep_us+=now-phase;phase=now;}
            for(unsigned tile=0;tile<tiles;++tile) {
                p.tile=tile;p.packed=(const uint8_t *)(uintptr_t)w->data+((size_t)tile*blocks+first)*BONSAI_B5_TILE;
                worker_pool_run_func(o->ctx->worker_pool,hmx_prepare_weights,&p,2);
                if(o->ctx->profiler) {const uint64_t now=HAP_perf_get_time_us();unpack_us+=now-phase;phase=now;}
                for(unsigned nt=0;nt<tokens;nt+=32) {
                    p.tokens=tokens-nt<32 ? tokens-nt : 32;p.start=start+nt;p.scales=scales+(size_t)nt*blocks;
                    for(unsigned block=0;block<p.blocks;++block) for(unsigned oc=0;oc<4;++oc)
                        hmx_dot128(result+(size_t)(block*4+oc)*1024,activation+((size_t)(nt/32)*p.blocks+block)*8192,weights+(size_t)block*16384+oc*4096);
                    if(o->ctx->profiler) {const uint64_t now=HAP_perf_get_time_us();dot_us+=now-phase;phase=now;}
                    worker_pool_run_func(o->ctx->worker_pool,hmx_postprocess_spilled,&chunk,2);
                    if(o->ctx->profiler) {const uint64_t now=HAP_perf_get_time_us();post_us+=now-phase;phase=now;}
                }
            }
        }
    }
    compute_us=unpack_us+dot_us+post_us;
    o->kernel_params[24]=unpack_us;o->kernel_params[25]=dot_us;o->kernel_params[26]=post_us;
    o->kernel_params[27]=tiles*blocks*((batch+31)/32);o->kernel_params[28]=1;
    o->kernel_params[29]=16*tiles*blocks*((batch+31)/32);o->kernel_params[30]=prep_us;o->kernel_params[31]=compute_us;
    return qurt_hmx_unlock() ? HTP_STATUS_NO_SUPPORT : HTP_STATUS_OK;
}
