/* Batch GQA scheduling with bulk-score and bounded-PV tiling.
 * Keep LFM's original qk_tree32, expf/ordered SF sum, and chronological QFloat
 * PV fold. Only independent queries/heads move; no quantization changes.
 * Each HVX owns a disjoint VTCM tile and all queries' raw QFloat accumulators.
 * Source rings are committed only after both jobs finish. */
void q6_tiled_attention_clear(q6_hvx*c){
    free(c->tiled_scores);free(c->tiled_new_keys);free(c->tiled_norm);
    c->tiled_scores=c->tiled_new_keys=c->tiled_norm=NULL;
    c->tiled_scores_bytes=c->tiled_new_bytes=c->tiled_norm_bytes=0;
}
static int tiled_reserve(float**pointer,size_t*capacity,size_t bytes){
    if(*capacity>=bytes)return 0;float*next=memalign(128,bytes);if(!next)return -100;
    free(*pointer);*pointer=next;*capacity=bytes;return 0;
}
static void tiled_copy(void*destination,const void*source,size_t bytes){
    for(size_t offset=0;offset<bytes;offset+=128){
        if(!(offset&2047)&&offset+4096<bytes)Q6_l2fetch_AP((void*)((const uint8_t*)source+offset+4096),Q6_P_combine_RR(128,Q6_R_combine_RlRl(128,16)));
        *(HVX_Vector*)((uint8_t*)destination+offset)=*(const HVX_UVector*)((const uint8_t*)source+offset);
    }
}
static __attribute__((noinline)) void tiled_pv_accumulate(HVX_Vector*restrict memory,const float*restrict values,const float*restrict scores,
                                                        const float*restrict inverse,unsigned stride,unsigned count){
    HVX_Vector accum[4][4];
    #pragma unroll
    for(unsigned h=0;h<4;h++){
        #pragma unroll
        for(unsigned j=0;j<4;j++)accum[h][j]=memory[h*4+j];
    }
    for(unsigned i=0;i<count;i++){
        float p0=scores[(size_t)0*stride+i]*inverse[0],p1=scores[(size_t)1*stride+i]*inverse[1];
        float p2=scores[(size_t)2*stride+i]*inverse[2],p3=scores[(size_t)3*stride+i]*inverse[3];
        HVX_Vector value[4],prob[4]={q6_splat(p0),q6_splat(p1),q6_splat(p2),q6_splat(p3)};
        #pragma unroll
        for(unsigned j=0;j<4;j++)value[j]=*(const HVX_Vector*)(values+(size_t)i*128+j*32);
        #pragma unroll
        for(unsigned h=0;h<4;h++){
            #pragma unroll
            for(unsigned j=0;j<4;j++)accum[h][j]=Q6_Vqf32_vadd_Vqf32Vqf32(accum[h][j],Q6_Vqf32_vmpy_VsfVsf(prob[h],value[j]));
        }
    }
    #pragma unroll
    for(unsigned h=0;h<4;h++){
        #pragma unroll
        for(unsigned j=0;j<4;j++)memory[h*4+j]=accum[h][j];
    }
}
/* Experimental math path: only exp/subtraction change. Quantization, KV,
 * serial SF normalization sum and chronological PV order remain fixed.
 * Per-row32-element padding protects the last unaligned vector store. */
#include "q6-softmax-fast-math.inc"
static void tiled_softmax_vector(q6_hvx*c,float*scores,unsigned stride,unsigned batch,unsigned past,unsigned cap,unsigned base,
                                  const float*maximum,float*inverse){
    for(unsigned index=0;index<batch*4;index++){
        unsigned n=index/4,last=past+n+1,first=last>cap?last-cap:0,count=last-first;
        float*s=scores+(size_t)index*stride+first-base;HVX_Vector m=q6_splat(maximum[index]);
        for(unsigned i=0;i<count;i+=32){
            HVX_Vector x=softmax_ieee_sub(*(const HVX_UVector*)(s+i),m);
            *(HVX_UVector*)(s+i)=softmax_exp(x);
        }
    }
    q6_softmax_causal_sum(c->scalar_pool,scores,stride,batch,past,cap,base,inverse);
}
static __attribute__((noinline)) void mirror_copy_block_to_f32(float*dst4096,const void*mirror_head,unsigned block,unsigned is_hf){
    if(!is_hf){
        tiled_copy(dst4096,(const float*)mirror_head+(size_t)block*4096,4096*4);
        return;
    }
    const HVX_Vector*kv=(const HVX_Vector*)((const uint16_t*)mirror_head+(size_t)block*4096);
    const HVX_Vector v_ffff=Q6_V_vsplat_R(0xffff);
    HVX_Vector*dv=(HVX_Vector*)dst4096;
    #pragma nounroll
    for(unsigned dim=0;dim<32u;dim++){
        HVX_Vector v01=kv[2u*dim],v23=kv[2u*dim+1u];
        dv[dim]=q6_unpack_u16_f32(Q6_V_vand_VV(v01,v_ffff));
        dv[dim+32u]=q6_unpack_u16_f32(Q6_Vuw_vlsr_VuwR(v01,16));
        dv[dim+64u]=q6_unpack_u16_f32(Q6_V_vand_VV(v23,v_ffff));
        dv[dim+96u]=q6_unpack_u16_f32(Q6_Vuw_vlsr_VuwR(v23,16));
    }
}
static __attribute__((noinline)) void mirror_store_lanes_from_f32(void*mirror_head,unsigned block,const float*src4096,unsigned from,unsigned to,unsigned is_hf){
    if(!is_hf){
        float*destination=(float*)mirror_head+(size_t)block*4096;
        if(!from&&to==32)tiled_copy(destination,src4096,4096*4);
        else for(unsigned d=0;d<128;d++)for(unsigned lane=from;lane<to;lane++)destination[d*32+lane]=src4096[d*32+lane];
        return;
    }
    uint16_t*dst_hf=(uint16_t*)mirror_head+(size_t)block*4096;
    HVX_Vector*kv=(HVX_Vector*)dst_hf;
    const HVX_Vector*sv=(const HVX_Vector*)src4096;
    if(!from&&to==32){
        #pragma nounroll
        for(unsigned dim=0;dim<32u;dim++){
            kv[2u*dim]=q6_pack_f32_pair_u16_exact(sv[dim],sv[dim+32u]);
            kv[2u*dim+1u]=q6_pack_f32_pair_u16_exact(sv[dim+64u],sv[dim+96u]);
        }
    }else{
        #pragma nounroll
        for(unsigned dim=0;dim<32u;dim++){
            uint32_t t01[32] __attribute__((aligned(128))),t23[32] __attribute__((aligned(128)));
            *(HVX_Vector*)t01=q6_pack_f32_pair_u16_exact(sv[dim],sv[dim+32u]);
            *(HVX_Vector*)t23=q6_pack_f32_pair_u16_exact(sv[dim+64u],sv[dim+96u]);
            uint32_t*d32=(uint32_t*)(dst_hf+(size_t)dim*128u);
            for(unsigned lane=from;lane<to;lane++){
                d32[lane]=t01[lane];d32[32u+lane]=t23[lane];
            }
        }
    }
}
typedef struct {
    q6_hvx*c;worker_synctoken_t*sync;float*out;const float*qkv,*keys,*values,*gates,*new_keys,*new_values;const void*mirror;uint8_t*exp_vtcm;
    size_t os,qs,gs,workspace;unsigned batch,past,cap,first,last,main,tile,stride,base,span,overlay_first,overlay_span,mirror_is_hf;int error;
    uint64_t qk_us,softmax_us,pv_us,key_bytes,value_bytes;
} tiled_attention_job;
static void tiled_attention_worker(void*argument){
    tiled_attention_job*j=argument;q6_hvx*c=j->c;
    if(!j->main&&!c->worker_locked){j->error=qurt_hvx_lock(QURT_HVX_MODE_128B);if(j->error){if(j->sync)worker_pool_synctoken_jobdone(j->sync);return;}c->worker_locked=1;}
    const unsigned stride=j->stride,batch=j->batch,end=j->past+batch;
    const unsigned worker=j->first/2;
    float*tile=(float*)(c->scratch+worker*j->workspace);
    HVX_Vector*acc=(HVX_Vector*)(tile+(size_t)j->tile*128);
    float*scores=c->tiled_scores+(size_t)worker*batch*4*stride;
    float*maximum=c->tiled_norm+(size_t)worker*batch*4;
    float*inverse=c->tiled_norm+(size_t)(2+worker)*batch*4;
    for(unsigned kv=j->first;kv<j->last;kv++){
        uint64_t stamp=HAP_perf_get_time_us();
        for(unsigned i=0;i<batch*4;i++)maximum[i]=-INFINITY;
        for(unsigned start=0;start<j->span;start+=j->tile){
            unsigned count=j->span-start<j->tile?j->span-start:j->tile;
            for(unsigned block=0;block<count;block+=32){
                unsigned position=j->base+start+block;
                if(position<j->overlay_first){
                    const void*mirror_head=j->mirror_is_hf?(const void*)((const uint16_t*)j->mirror+(size_t)kv*c->mirror_padded*128):(const void*)((const float*)j->mirror+(size_t)kv*c->mirror_padded*128);
                    mirror_copy_block_to_f32(tile+(size_t)(block/32)*4096,mirror_head,(position%j->cap)/32,j->mirror_is_hf);
                }else{
                    const float*source=c->tiled_new_keys+(size_t)kv*j->overlay_span*128+(size_t)((position-j->overlay_first)/32)*4096;
                    tiled_copy(tile+(size_t)(block/32)*4096,source,4096*4);
                }
            }
            j->key_bytes+=(size_t)count*512;
            for(unsigned n=0;n<batch;n++){
                unsigned last=j->past+n+1,first=last>j->cap?last-j->cap:0,block_first=j->base+start;
                unsigned from=first>block_first?first:block_first,to=last<block_first+count?last:block_first+count;if(from>=to)continue;
                const float*q=j->qkv+(size_t)n*j->qs+kv*512;
                attention_qk_transposed_core(scores+(size_t)n*4*stride+from-j->base,q,tile,maximum+n*4,from-block_first,to-from,count,stride,count,c->attention_prefetch);
            }
        }
        j->qk_us+=HAP_perf_get_time_us()-stamp;stamp=HAP_perf_get_time_us();
        if(c->fast_softmax)tiled_softmax_vector(c,scores,stride,batch,j->past,j->cap,j->base,maximum,inverse);
        else if(j->exp_vtcm){
            for(unsigned index=0;index<batch*4;index++){
                unsigned n=index/4,last=j->past+n+1,first=last>j->cap?last-j->cap:0,count=last-first;
                float*s=scores+(size_t)index*stride+first-j->base;
                inverse[index]=1.0f/q6_exp_exact_row_sum(j->exp_vtcm,worker,s,count,maximum[index]);
            }
        }else q6_softmax_causal_batch(c->scalar_pool,scores,stride,batch,j->past,j->cap,j->base,maximum,inverse);
        j->softmax_us+=HAP_perf_get_time_us()-stamp;stamp=HAP_perf_get_time_us();
        memset(acc,0,(size_t)batch*16*128);
        for(unsigned start=0;start<end-j->base;start+=j->tile){
            unsigned position=j->base+start,count=end-position<j->tile?end-position:j->tile,old=position<j->past?j->past-position:0;if(old>count)old=count;
            for(unsigned copied=0;copied<old;){
                unsigned physical=(position+copied)%j->cap,take=j->cap-physical;if(take>old-copied)take=old-copied;
                tiled_copy(tile+(size_t)copied*128,j->values+((size_t)kv*j->cap+physical)*128,(size_t)take*512);copied+=take;
            }
            if(old<count)tiled_copy(tile+(size_t)old*128,j->new_values+((size_t)kv*batch+position+old-j->past)*128,(size_t)(count-old)*512);
            j->value_bytes+=(size_t)count*512;
            for(unsigned n=0;n<batch;n++){
                unsigned last=j->past+n+1,first=last>j->cap?last-j->cap:0;
                unsigned from=first>position?first:position,to=last<position+count?last:position+count;if(from>=to)continue;
                tiled_pv_accumulate(acc+(size_t)n*16,tile+(size_t)(from-position)*128,scores+(size_t)n*4*stride+from-j->base,inverse+n*4,stride,to-from);
            }
        }
        for(unsigned n=0;n<batch;n++)for(unsigned h=0;h<4;h++){
            float*destination=j->out+(size_t)n*j->os+(kv*4+h)*128;
            for(unsigned v=0;v<4;v++)*(HVX_Vector*)(destination+v*32)=Q6_Vsf_equals_Vqf32(acc[(size_t)n*16+h*4+v]);
            float gate=1/(1+expf(-j->gates[(size_t)n*j->gs+kv*4+h]));
            for(unsigned v=0;v<128;v++)destination[v]*=gate;
        }
        j->pv_us+=HAP_perf_get_time_us()-stamp;
    }
    if(!j->main&&!c->retain_hvx&&!c->spin_active){qurt_hvx_unlock();c->worker_locked=0;}
    if(j->sync)worker_pool_synctoken_jobdone(j->sync);
}
static __attribute__((noinline)) int attention_batch_tiled(void*context,float*out,size_t os,float*qkv,size_t qs,float*keys,float*values,const float*gates,size_t gs,
                                unsigned H,unsigned D,unsigned heads,unsigned kv_heads,unsigned past,unsigned batch,unsigned cap){
    q6_hvx*c=context;
    /* Global32-key blocks retain the original lane reduction even across a
     * ring wrap when the physical capacity is a multiple of32. Partial
     * queries/prefixes are masked by ranges, never by zero-probability adds. */
    if(H!=2048||D!=128||heads!=16||kv_heads!=4||batch<32||batch>256||!cap||past>~0u-batch-31||
       ((cap&31)&&past+batch>cap)||!c->qk_transpose||
       (((uintptr_t)out|(uintptr_t)qkv|(uintptr_t)keys|(uintptr_t)values)&127))return -100;
    const unsigned end=past+batch,first=past+1>cap?past+1-cap:0,base=first&~31u;
    const unsigned span=((end+31)&~31u)-base,overlay_first=past&~31u,overlay_span=((end+31)&~31u)-overlay_first,stride=span+32;
    uint8_t*exp_vtcm=(c->vtcm&&c->vtcm_bytes>=8192)?(uint8_t*)(((uintptr_t)c->vtcm+c->vtcm_bytes-8192)&~(uintptr_t)4095):NULL;
    if(exp_vtcm)q6_exp_exact_prepare(exp_vtcm);
    size_t usable_scratch=(exp_vtcm&&exp_vtcm>=c->scratch)?(size_t)(exp_vtcm-c->scratch):c->scratch_bytes;
    size_t per_worker=(usable_scratch/2)&~(size_t)127,acc_bytes=(size_t)batch*16*128;
    if(per_worker<acc_bytes+16384+128)return -100;unsigned tile=((per_worker-acc_bytes-128)/512)/32*32;if(!tile)return -100;
    size_t score_bytes=(size_t)2*batch*4*stride*4,new_bytes=(size_t)overlay_span*4*128*4,norm_bytes=(size_t)4*batch*4*4;
    if(tiled_reserve(&c->tiled_scores,&c->tiled_scores_bytes,score_bytes)||tiled_reserve(&c->tiled_new_keys,&c->tiled_new_bytes,new_bytes)||
       tiled_reserve(&c->tiled_norm,&c->tiled_norm_bytes,norm_bytes))return -100;
    size_t kv_bytes=(size_t)batch*512*2*4;if(tiled_reserve(&c->batch_kv,&c->batch_kv_bytes,kv_bytes))return -100;
    float*new_keys=c->batch_kv,*new_values=new_keys+(size_t)batch*512;
    c->active_mirror=NULL;c->mirror_source=keys;c->mirror_is_hf=0;
    const unsigned want_hf=!!c->kv_f16;
    if(past&&c->key_mirrors)for(unsigned i=0;i<Q6_MAX_LAYERS;i++){
        q6_key_mirror*e=c->key_mirrors+i;if(e->source==keys&&e->cap==cap&&e->heads==4&&e->last_position==past-1&&e->data&&e->is_hf==want_hf){c->active_mirror=e->data;c->mirror_padded=e->padded;c->mirror_is_hf=e->is_hf;break;}
    }
    if(!c->active_mirror){unsigned count=past<cap?past:cap;c->active_mirror=prepare_key_mirror(c,keys,4,past-count,count,cap);}
    if(!c->active_mirror)return -100;
    uint64_t begin=HAP_perf_get_time_us();
    for(unsigned h=0;h<4;h++){
        const void*mirror_head=c->mirror_is_hf?(const void*)((const uint16_t*)c->active_mirror+(size_t)h*c->mirror_padded*128):(const void*)((const float*)c->active_mirror+(size_t)h*c->mirror_padded*128);
        for(unsigned offset=0;offset<overlay_span;offset+=32){
            unsigned physical=(overlay_first+offset)%cap;
            mirror_copy_block_to_f32(c->tiled_new_keys+(size_t)h*overlay_span*128+(size_t)(offset/32)*4096,mirror_head,physical/32,c->mirror_is_hf);
        }
    }
    for(unsigned n=0;n<batch;n++)for(unsigned h=0;h<4;h++){
        const float*k=qkv+(size_t)n*qs+H+h*128;
        kv_store(c,new_keys+((size_t)h*batch+n)*128,k,128);kv_store(c,new_values+((size_t)h*batch+n)*128,k+512,128);
        const float*source=new_keys+((size_t)h*batch+n)*128;unsigned position=past+n-overlay_first;
        float*destination=c->tiled_new_keys+(size_t)h*overlay_span*128+(size_t)(position/32)*4096+position%32;
        for(unsigned j=0;j<128;j++)destination[j*32]=source[j];
    }
    size_t footprint=(c->scratch-c->vtcm)+2*per_worker;if(footprint>c->high_water)c->high_water=footprint;
    unsigned active=end-first<tile?end-first:tile;size_t useful=2*((size_t)active*512+acc_bytes);
    if(useful>c->tiled_active_bytes)c->tiled_active_bytes=useful;if(tile>c->tiled_positions)c->tiled_positions=tile;
    tiled_attention_job jobs[2]={0};
    for(unsigned i=0;i<2;i++){
        tiled_attention_job*j=jobs+i;j->c=c;j->sync=NULL;j->out=out;j->qkv=qkv;j->keys=keys;j->values=values;j->gates=gates;j->new_keys=new_keys;j->new_values=new_values;
        j->mirror=c->active_mirror;j->exp_vtcm=exp_vtcm;j->os=os;j->qs=qs;j->gs=gs;j->workspace=per_worker;j->batch=batch;j->past=past;j->cap=cap;j->first=i*2;j->last=i*2+2;j->main=i==1;j->tile=tile;
        j->stride=stride;j->base=base;j->span=span;j->overlay_first=overlay_first;j->overlay_span=overlay_span;j->mirror_is_hf=c->mirror_is_hf;
    }
    q6_dispatch2(c,tiled_attention_worker,jobs,jobs+1,&jobs[0].main);
    c->attention_us+=HAP_perf_get_time_us()-begin;
    c->attention_qk_us+=jobs[0].qk_us>jobs[1].qk_us?jobs[0].qk_us:jobs[1].qk_us;
    c->attention_softmax_us+=jobs[0].softmax_us>jobs[1].softmax_us?jobs[0].softmax_us:jobs[1].softmax_us;
    c->attention_pv_us+=jobs[0].pv_us>jobs[1].pv_us?jobs[0].pv_us:jobs[1].pv_us;
    c->tiled_key_bytes+=jobs[0].key_bytes+jobs[1].key_bytes;c->tiled_value_bytes+=jobs[0].value_bytes+jobs[1].value_bytes;
    if(jobs[0].error||jobs[1].error)return jobs[0].error?jobs[0].error:jobs[1].error;
    for(unsigned h=0;h<4;h++)for(unsigned n=0;n<batch;n++){
        unsigned position=(past+n)%cap;
        tiled_copy(keys+((size_t)h*cap+position)*128,new_keys+((size_t)h*batch+n)*128,512);
        tiled_copy(values+((size_t)h*cap+position)*128,new_values+((size_t)h*batch+n)*128,512);
    }
    /* Only actual new positions may replace the mirror. At a partial ring
     * block, padded lanes still contain live history (also when batch>cap). */
    for(unsigned h=0;h<4;h++){
        void*mirror_head=c->mirror_is_hf?(void*)((uint16_t*)c->active_mirror+(size_t)h*c->mirror_padded*128):(void*)((float*)c->active_mirror+(size_t)h*c->mirror_padded*128);
        for(unsigned offset=0;offset<overlay_span;offset+=32){
            unsigned absolute=overlay_first+offset,physical=absolute%cap,from=past>absolute?past-absolute:0,to=end-absolute;if(to>32)to=32;
            const float*source=c->tiled_new_keys+(size_t)h*overlay_span*128+(size_t)(offset/32)*4096;
            mirror_store_lanes_from_f32(mirror_head,physical/32,source,from,to,c->mirror_is_hf);
        }
    }
    for(unsigned i=0;i<Q6_MAX_LAYERS;i++)if(c->key_mirrors[i].source==keys){c->key_mirrors[i].last_position=past+batch-1;break;}
    c->quant_valid=c->hmx_a_valid=0;c->tiled_attention_calls++;if(c->fast_softmax)c->fast_softmax_calls+=4;return 0;
}
static int attention_batch(void*context,float*out,size_t os,float*qkv,size_t qs,float*keys,float*values,const float*gates,size_t gs,
                           unsigned H,unsigned D,unsigned heads,unsigned kv_heads,unsigned past,unsigned batch,unsigned cap){
    q6_hvx*c=context;
    {int error=q6_attention_batch_hmx(c,out,os,qkv,qs,keys,values,gates,gs,H,D,heads,kv_heads,past,batch,cap);if(error!=-100)return error;}
    if(c->tiled_attention){int error=attention_batch_tiled(context,out,os,qkv,qs,keys,values,gates,gs,H,D,heads,kv_heads,past,batch,cap);if(error!=-100)return error;c->tiled_attention_fallbacks++;}
    return attention_batch_legacy(context,out,os,qkv,qs,keys,values,gates,gs,H,D,heads,kv_heads,past,batch,cap);
}
