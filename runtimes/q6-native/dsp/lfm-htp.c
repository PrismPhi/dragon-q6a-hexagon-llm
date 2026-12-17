#include "lfm_htp.h"
#include "q6-hvx.h"
#include "q6-mailbox.h"
#include <AEEStdErr.h>
#include <HAP_power.h>
#include <HAP_perf.h>
#include <HAP_vtcm_mgr.h>
#include <HAP_mem.h>
#include <qurt.h>
#include <qurt_hmx.h>
#include <qurt_timer.h>
#include <stdlib.h>
#include <string.h>

typedef struct{q6_hvx kernel;q6_engine engine;unsigned configured,total_vtcm,flags;uint32_t bytes;uint8_t*metadata;void*maps[32];unsigned map_bytes[32],map_count;} session;
static void counters(q6_hvx*c){c->g32_scale_panel_calls=0;c->g32_scale_panel_bytes=0;c->fast_softmax_calls=0;c->a16_panel_bytes_peak=c->a16_raw_reserved_bytes=c->a16_stage_write_bytes=0;c->a16_parallel_calls=0;c->a16_calls=c->a16_fallbacks=c->a16_quant_values=0;c->a16_last_input=NULL;c->g32_pipeline_calls=0;c->g32_raw_bytes=0;c->g32_producer_wait_us=c->g32_consumer_wait_us=0;c->tiled_attention_calls=c->tiled_attention_fallbacks=c->tiled_positions=0;c->tiled_key_bytes=c->tiled_value_bytes=c->tiled_active_bytes=0;c->fullk_raw_stores=0;c->inputs_us=0;c->fullk_reference_max_abs=c->fullk_reference_relative_l2=c->fullk_first_expected=c->fullk_first_actual=0;c->fullk_wide_tiles=c->fullk_mixed_rows=c->fullk_peak_a_precision=0;c->fullk_calls=c->fullk_fallbacks=c->fullk_packs=c->fullk_bad=c->fullk_bad_tensor=0;c->hvx_dots=c->hmx_tiles=c->matmul_us=c->quant_us=c->attention_us=c->aux_us=0;c->hmx_packa_us=c->hmx_packw_us=c->hmx_core_us=c->hmx_scale_us=0;c->attention_qk_us=c->attention_softmax_us=c->attention_pv_us=0;c->head_pack_us=c->key_mirror_us=0;c->quant_valid=0;c->hmx_a_valid=0;}
AEEResult lfm_htp_open(const char*uri,remote_handle64*handle){
    (void)uri;session*s=calloc(1,sizeof(*s));if(!s)return AEE_ENOMEMORY;s->kernel.power_client=s;
    int err=worker_pool_init(&s->kernel.pool,1);if(err){free(s);return err;}
    err=worker_pool_init(&s->kernel.scalar_pool,4);if(err){worker_pool_deinit(&s->kernel.pool);free(s);return err;}
    HAP_power_request_t p;memset(&p,0,sizeof(p));p.type=HAP_power_set_HVX;p.hvx.power_up=TRUE;err=HAP_power_set(s,&p);
    if(!err){memset(&p,0,sizeof(p));p.type=HAP_power_set_DCVS_v3;p.dcvs_v3.set_dcvs_enable=TRUE;p.dcvs_v3.dcvs_enable=FALSE;p.dcvs_v3.set_core_params=TRUE;p.dcvs_v3.core_params.min_corner=HAP_DCVS_VCORNER_MAX;p.dcvs_v3.core_params.max_corner=HAP_DCVS_VCORNER_MAX;p.dcvs_v3.core_params.target_corner=HAP_DCVS_VCORNER_MAX;err=HAP_power_set(s,&p);}
    if(!err){memset(&p,0,sizeof(p));p.type=HAP_power_set_apptype;p.apptype=HAP_POWER_COMPUTE_CLIENT_CLASS;err=HAP_power_set(s,&p);}
    if(err){worker_pool_deinit(&s->kernel.scalar_pool);worker_pool_deinit(&s->kernel.pool);HAP_power_destroy_client(s);free(s);return err;}*handle=(remote_handle64)(uintptr_t)s;return 0;
}
AEEResult lfm_htp_close(remote_handle64 handle){session*s=(session*)(uintptr_t)handle;if(!s)return AEE_EBADPARM;q6_spin_end(&s->kernel);q6_hvx_release_worker(&s->kernel);q6_hmx_release(&s->kernel);q6_engine_free(&s->engine);q6_fullk_clear(&s->kernel);q6_fullk16_clear(&s->kernel);q6_key_mirrors_clear(&s->kernel);q6_tiled_attention_clear(&s->kernel);q6_hmx_attn_clear(&s->kernel);for(unsigned i=0;i<s->map_count;i++)HAP_munmap(s->maps[i],s->map_bytes[i]);free(s->metadata);free(s->kernel.spin);free(s->kernel.scores);free(s->kernel.quant);free(s->kernel.scales);free(s->kernel.scales_t);free(s->kernel.scales_t_hf);free(s->kernel.input_sums);free(s->kernel.head_cache);free(s->kernel.batch_scores);free(s->kernel.batch_kv);if(s->kernel.vtcm)HAP_release_VTCM(s->kernel.vtcm);worker_pool_deinit(&s->kernel.scalar_pool);worker_pool_deinit(&s->kernel.pool);HAP_power_destroy_client(s);free(s);return 0;}
AEEResult lfm_htp_configure(remote_handle64 handle,const uint8*weights,int len,uint32 context,uint32 batch,uint32 flags){
    session*s=(session*)(uintptr_t)handle;if(!s||s->configured||len<512||flags>2147483647)return AEE_EBADPARM;s->kernel.kv_f16=flags&2;s->kernel.ggml_activations=flags&4;s->kernel.retain_hvx=flags&8;s->kernel.cross_prefetch=flags&16;s->kernel.gqa_shared=flags&32;s->kernel.hmx_legacy=flags&64;s->kernel.attention_prefetch=flags&128;s->kernel.parallel_softmax=flags&256;s->kernel.parallel_quant=flags&512;s->kernel.head_prefetch16=flags&1024;s->kernel.parallel_pack=flags&4096;s->kernel.split_dot=flags&8192;s->kernel.specialize_gemv=flags&16384;s->kernel.unsigned_head=flags&32768;s->kernel.chunked_softmax=flags&65536;s->kernel.paired_silu=flags&131072;s->kernel.pipeline_attention=flags&262144;s->kernel.resident_w=flags&1048576;s->kernel.cache_head=flags&8388608;s->kernel.split_q6=flags&16777216;s->kernel.packed_int16=flags&33554432;s->kernel.cache_dense=flags&67108864;s->kernel.cache_alignment=(flags>>27)&3;s->kernel.head_interleave=flags&536870912;s->kernel.hmx_query_plan=flags&1073741824;s->kernel.hmx_scale_block=!!(flags&2048)+2*!!(flags&2097152);s->kernel.qk_transpose=!!(flags&524288);s->kernel.batch_attention=!!(flags&4194304);
    const q6_header*h=(const q6_header*)weights;
    if(h->tensor_count>2048||512ull+128ull*h->tensor_count!=(unsigned)len||q6_validate(weights,h->file_bytes))return AEE_EBADPARM;
    s->metadata=q6_alloc(len);if(!s->metadata)return AEE_ENOMEMORY;memcpy(s->metadata,weights,len);
    unsigned page=0,count=0;int err=HAP_query_total_VTCM(&page,&count);if(err)return err;s->total_vtcm=page*count;
    if((uint64_t)page*count<2*1024*1024)return AEE_ENOMEMORY;
    s->kernel.vtcm=HAP_request_VTCM(2*1024*1024,1);if(!s->kernel.vtcm)return AEE_ENOMEMORY;s->kernel.vtcm_bytes=2*1024*1024;
    err=q6_engine_init(&s->engine,s->metadata,h->file_bytes,context,batch,q6_hvx_backend(&s->kernel),NULL,0);if(err)return AEE_EBADPARM;
    unsigned K=h->hidden>h->ffn?h->hidden:h->ffn;
    s->kernel.quant_capacity=K*batch;
    /* Scalar loads from VTCM stall. Keep scalar-broadcast inputs and conv_arena
     * in cached DSP memory; reserve full VTCM for vector scratch and matrix tiles. */
    s->kernel.quant=q6_alloc(K*batch+128);s->kernel.scales=q6_alloc((K/32)*batch*4);s->kernel.scales_t=q6_alloc((K/32)*((batch+31)&~31u)*4);s->kernel.scales_t_hf=q6_alloc((K/32)*(((batch+31)/32)*16)*4);s->kernel.input_sums=q6_alloc((K/16)*batch*2);
    if(!s->kernel.quant||!s->kernel.scales||!s->kernel.scales_t||!s->kernel.scales_t_hf||!s->kernel.input_sums)return AEE_ENOMEMORY;
    if(s->kernel.vtcm_bytes<=32768)return AEE_ENOMEMORY;s->kernel.scratch=s->kernel.vtcm;s->kernel.scratch_bytes=s->kernel.vtcm_bytes;s->kernel.high_water=0;
    s->kernel.scores=q6_alloc(16*(context+32)*4);if(!s->kernel.scores)return AEE_ENOMEMORY;s->kernel.score_capacity=context;
    s->kernel.disable_hmx=flags&1;s->flags=flags;s->bytes=h->file_bytes;s->configured=1;return 0;
}
AEEResult lfm_htp_map_weights(remote_handle64 handle,int32 fd,uint32 file_offset,uint32 bytes){session*s=(session*)(uintptr_t)handle;if(!s||!s->configured||!bytes||(uint64_t)file_offset+bytes>s->bytes||s->map_count>=32)return AEE_EBADPARM;
    void*map=HAP_mmap(NULL,bytes,HAP_PROT_READ|HAP_PROT_WRITE,0,fd,0);if(map==(void*)-1)return AEE_EFAILED;
    s->maps[s->map_count]=map;s->map_bytes[s->map_count++]=bytes;uint64_t address=(uintptr_t)map;
    q6_tensor*t=(q6_tensor*)(s->metadata+512);
    for(unsigned i=0;i<s->engine.config->tensor_count;i++){
        if(t[i].offset>=file_offset&&(uint64_t)t[i].offset+t[i].data_bytes<=(uint64_t)file_offset+bytes){uint64_t p=address+t[i].offset-file_offset;t[i].reserved[0]=p;t[i].reserved[1]=p>>32;}
        if(t[i].scale_offset>=file_offset&&t[i].scale_bytes&&(uint64_t)t[i].scale_offset+t[i].scale_bytes<=(uint64_t)file_offset+bytes){uint64_t p=address+t[i].scale_offset-file_offset;t[i].reserved[2]=p;t[i].reserved[3]=p>>32;}
    }
    return 0;
}
static int bound(session*s){
    const q6_tensor*t=q6_tensors(s->metadata);
    for(unsigned i=0;i<s->engine.config->tensor_count;i++){
        if(!t[i].reserved[0]||(t[i].scale_bytes&&!t[i].reserved[2]))return 0;
        if(q6_q4_flush_pending(t+i)&&q6_restore_q4(s->metadata,t+i))return 0;
    }
    return 1;
}
static AEEResult mark_compact_q4(remote_handle64 handle,const uint32 *ids,int count,unsigned format){
    session *s=(session*)(uintptr_t)handle;
    if(!s||!s->configured||s->engine.position||count<=0||count>(int)s->engine.config->tensor_count)return AEE_EBADPARM;
    q6_tensor *ts=(q6_tensor*)(s->metadata+512);
    for(int i=0;i<count;i++){
        if(ids[i]>=s->engine.config->tensor_count||(i&&ids[i]<=ids[i-1]))return AEE_EBADPARM;
        const q6_tensor *t=ts+ids[i];
        if(!t->reserved[0]||t->reserved[7]||!t->reserved[4]||t->type!=4||
           t->group!=32||t->cols%64||t->data_bytes%1280)return AEE_EBADPARM;
    }
    for(int i=0;i<count;i++){
        q6_tensor *t=ts+ids[i];t->data_bytes=t->data_bytes/640u*576u;t->reserved[7]=format;
    }
    return 0;
}
AEEResult lfm_htp_mark_compact_q4(remote_handle64 handle,const uint32 *ids,int count){
    return mark_compact_q4(handle,ids,count,Q6_COMPACT_Q4_MARK);
}
AEEResult lfm_htp_mark_compact_q4_normal(remote_handle64 handle,const uint32 *ids,int count){
    return mark_compact_q4(handle,ids,count,Q6_COMPACT_Q4_NORMAL_MARK);
}

/* A failed flush leaves the canonical bytes in cached DSP memory. Keep
 * the marker until a retry publishes those same bytes to DMA readers. */
static int flush_restored_q4(const void *model,q6_tensor *t){
    if(qurt_mem_cache_clean((qurt_addr_t)q6_data(model,t),t->data_bytes,
                            QURT_MEM_CACHE_FLUSH,QURT_MEM_DCACHE))return -132;
    t->reserved[7]=0;
    return 0;
}
/* Rare modes consume the original layout. Restore a bound tensor in its
 * existing private DMA shard before any worker or DMA descriptor uses it. */
int q6_restore_q4(const void *model,const q6_tensor *t){
    if(q6_q4_flush_pending(t))return flush_restored_q4(model,(q6_tensor*)t);
    if(!q6_is_compact_q4(t))return 0;
    if(t->reserved[5]||t->reserved[6]||!t->reserved[0]||t->data_bytes%1152u)return -131;
    uint8_t *data=(uint8_t*)q6_data(model,t);
    size_t pairs=t->data_bytes/1152u;
    for(size_t i=pairs;i-- > 0;){
        const uint8_t *src=data+i*1152u;
        uint8_t *dst=data+i*1280u;
        uint16_t half[64];
        memcpy(half,src+1024,sizeof(half));
        memmove(dst+640,src+512,512);
        memmove(dst,src,512);
        for(unsigned j=0;j<64;j++){
            uint32_t raw=q6_scale_f32_bits(half[j]);
            memcpy(dst+(j<32?512u:1152u)+(j%32)*4,&raw,4);
        }
    }
    q6_tensor *original=(q6_tensor*)t;
    original->data_bytes=(uint32_t)(pairs*1280u);original->reserved[7]=Q6_Q4_FLUSH_PENDING;
    return flush_restored_q4(model,original);
}
AEEResult lfm_htp_compact_q4_info(remote_handle64 handle,uint32 *stats,int count){
    session *s=(session*)(uintptr_t)handle;
    if(!s||!s->configured||count!=4)return AEE_EBADPARM;
    memset(stats,0,4*sizeof(*stats));
    const q6_tensor *ts=q6_tensors(s->metadata);
    for(unsigned i=0;i<s->engine.config->tensor_count;i++)if(q6_is_compact_q4(&ts[i])){
        stats[0]++;stats[1]+=ts[i].data_bytes;
    }
    stats[2]=s->kernel.compact_gemv_calls;stats[3]=s->kernel.compact_hmx_calls;
    return 0;
}
static void fill_stats(session*s,uint32*out,int length,uint64_t elapsed,unsigned next){q6_hvx*c=&s->kernel;memset(out,0,32*4);out[0]=68;out[1]=next;out[2]=s->engine.position;out[3]=c->vtcm_bytes;out[4]=(uint32_t)elapsed;out[5]=elapsed>>32;out[6]=c->hvx_dots;out[7]=c->hvx_dots>>32;out[8]=c->hmx_tiles;out[9]=c->hmx_tiles>>32;out[10]=c->matmul_us;out[11]=c->quant_us;out[12]=c->attention_us;out[13]=c->high_water;out[14]=s->engine.conv_arena_used;out[15]=s->total_vtcm;
    HAP_power_response_t r;memset(&r,0,sizeof(r));r.type=HAP_power_get_clk_Freq;if(!HAP_power_get(s,&r))out[16]=r.clkFreqHz/1000000;
    out[24]=c->hmx_packa_us;out[25]=c->hmx_packw_us;out[26]=c->hmx_core_us;out[27]=c->hmx_scale_us;
    if(length>=36){out[32]=c->key_mirror_bytes;out[33]=c->key_mirror_us;out[34]=!!c->active_mirror;out[35]=c->batch_scores_bytes;}if(length>=40){out[36]=c->batch_kv_bytes;out[37]=out[38]=out[39]=0;}
    if(length>=48){out[40]=c->fullk_calls;out[41]=c->fullk_fallbacks;out[42]=c->fullk_bytes;out[43]=c->fullk_cache_peak;out[44]=c->fullk_packs;out[45]=c->fullk_bad_tensor;memcpy(out+46,&c->fullk_reference_max_abs,4);out[47]=c->fullk_bad;}
    if(length>=52){out[48]=c->fullk_wide_tiles;out[49]=c->fullk_mixed_rows;out[50]=c->fullk_peak_a_precision;out[51]=c->inputs_us;}if(length>=83){out[80]=c->g32_scale_panel;out[81]=c->g32_scale_panel_calls;out[82]=c->g32_scale_panel_bytes;}if(length>=80){out[78]=c->fast_softmax;out[79]=c->fast_softmax_calls;}if(length>=78)out[77]=c->a16_fast_rne;if(length>=77)out[76]=c->a16_plane_gap_bytes;if(length>=76){out[72]=c->a16_radix256;out[73]=c->a16_panel_bytes_peak;out[74]=c->a16_raw_reserved_bytes;out[75]=c->a16_stage_write_bytes;}if(length>=72)out[71]=c->a16_parallel_calls;if(length>=71){out[69]=c->a16_group_size;out[70]=c->a16_group_size?8:0;}if(length>=69){out[64]=c->a16_calls;out[65]=c->a16_fallbacks;out[66]=c->a16_quant_values;out[67]=c->a16_calls?c->a16_min_exponent:0;out[68]=c->a16_calls?c->a16_max_exponent:0;}if(length>=64){out[60]=c->g32_pipeline_calls;out[61]=c->g32_raw_bytes;out[62]=c->g32_producer_wait_us;out[63]=c->g32_consumer_wait_us;}if(length>=53)out[52]=c->fullk_raw_stores;if(length>=60){out[53]=c->tiled_attention_calls;out[54]=c->tiled_attention_fallbacks;out[55]=c->tiled_scores_bytes;out[56]=c->tiled_positions;out[57]=c->tiled_key_bytes;out[58]=c->tiled_value_bytes;out[59]=c->tiled_active_bytes;}
    out[17]=c->head_verified_codes;out[20]=c->head_verified_scales;out[18]=c->head_cache_state;out[19]=c->head_cache_bytes;out[23]=c->head_pack_us;
    out[28]=c->attention_qk_us;out[29]=c->attention_softmax_us;out[30]=c->attention_pv_us;out[31]=c->aux_us;
}
AEEResult lfm_htp_run(remote_handle64 handle,const uint32*tokens,int tokensLen,uint32 logits,uint32*stats,int statsLen){
    session*s=(session*)(uintptr_t)handle;if(!s||s->engine.prefill_plan||!s->configured||!bound(s)||statsLen<32||tokensLen<=0||logits>1)return AEE_EBADPARM;
    if(tokensLen<16&&s->kernel.hmx_powered)q6_hmx_release(&s->kernel);
    int err=qurt_hvx_lock(QURT_HVX_MODE_128B);if(err)return err;counters(&s->kernel);uint64_t start=HAP_perf_get_time_us();unsigned next=0;
    q6_spin_begin(&s->kernel);
    err=q6_forward(&s->engine,tokens,tokensLen,logits,&next);
    q6_spin_end(&s->kernel);
    fill_stats(s,stats,statsLen,HAP_perf_get_time_us()-start,next);
    if(s->kernel.hmx_locked){qurt_hmx_unlock();s->kernel.hmx_locked=0;}int release=q6_hvx_release_worker(&s->kernel);qurt_hvx_unlock();return err||release?AEE_EFAILED:0;
}
AEEResult lfm_htp_reset(remote_handle64 handle){session*s=(session*)(uintptr_t)handle;if(!s||!s->configured)return AEE_EBADPARM;q6_engine_reset(&s->engine);q6_hmx_attn_reset(&s->kernel);q6_key_mirrors_reset(&s->kernel);s->kernel.quant_valid=0;return 0;}
AEEResult lfm_htp_generate(remote_handle64 handle,uint32 first,uint32 limit,uint32*tokens,int tokensLen,uint32*stats,int statsLen){
    session*s=(session*)(uintptr_t)handle;
    if(!s||s->engine.prefill_plan||!s->configured||!bound(s)||!limit||limit>32||tokensLen!=(int)limit||statsLen<32||first>=s->engine.config->vocab)return AEE_EBADPARM;
    if(s->kernel.hmx_powered)q6_hmx_release(&s->kernel);
    memset(tokens,0,tokensLen*4);int err=qurt_hvx_lock(QURT_HVX_MODE_128B);if(err)return err;
    counters(&s->kernel);uint64_t start=HAP_perf_get_time_us();unsigned next=first,count=0;
    q6_spin_begin(&s->kernel);
    while(count<limit&&next!=s->engine.config->eos&&s->engine.position<s->engine.context){
        uint32_t token=next;err=q6_forward(&s->engine,&token,1,1,&next);if(err)break;tokens[count++]=token;
    }
    q6_spin_end(&s->kernel);
    fill_stats(s,stats,statsLen,HAP_perf_get_time_us()-start,next);stats[20]=count;stats[21]=next==s->engine.config->eos;stats[22]=s->engine.position==s->engine.context;
    if(s->kernel.hmx_locked){qurt_hmx_unlock();s->kernel.hmx_locked=0;}int release=q6_hvx_release_worker(&s->kernel);qurt_hvx_unlock();return err||release?AEE_EFAILED:0;
}
AEEResult lfm_htp_tune(remote_handle64 handle,uint32 flags){session*s=(session*)(uintptr_t)handle;if(!s||s->engine.prefill_plan||!s->configured||flags>2147483647||s->kernel.worker_locked||(s->engine.position&&((flags^s->flags)&6)))return AEE_EBADPARM;s->kernel.disable_hmx=flags&1;s->kernel.kv_f16=flags&2;s->kernel.ggml_activations=flags&4;s->kernel.retain_hvx=flags&8;s->kernel.cross_prefetch=flags&16;s->kernel.gqa_shared=flags&32;s->kernel.hmx_legacy=flags&64;s->kernel.attention_prefetch=flags&128;s->kernel.parallel_softmax=flags&256;s->kernel.parallel_quant=flags&512;s->kernel.head_prefetch16=flags&1024;s->kernel.parallel_pack=flags&4096;s->kernel.split_dot=flags&8192;s->kernel.specialize_gemv=flags&16384;s->kernel.unsigned_head=flags&32768;s->kernel.chunked_softmax=flags&65536;s->kernel.paired_silu=flags&131072;s->kernel.pipeline_attention=flags&262144;s->kernel.resident_w=flags&1048576;s->kernel.cache_head=flags&8388608;s->kernel.split_q6=flags&16777216;s->kernel.packed_int16=flags&33554432;s->kernel.cache_dense=flags&67108864;s->kernel.cache_alignment=(flags>>27)&3;s->kernel.head_interleave=flags&536870912;s->kernel.hmx_query_plan=flags&1073741824;s->kernel.hmx_scale_block=!!(flags&2048)+2*!!(flags&2097152);s->kernel.qk_transpose=!!(flags&524288);s->kernel.batch_attention=!!(flags&4194304);s->engine.backend=q6_hvx_backend(&s->kernel);s->flags=flags;s->kernel.quant_valid=0;s->kernel.hmx_a_valid=0;return 0;}
AEEResult lfm_htp_snapshot(remote_handle64 handle,float*hidden,int hiddenLen,float*layers,int layersLen,float*logits,int logitsLen){session*s=(session*)(uintptr_t)handle;if(!s||s->engine.prefill_plan||!s->configured)return AEE_EBADPARM;const q6_header*h=s->engine.config;if(hiddenLen!=h->hidden||layersLen!=h->layers*h->hidden||(logitsLen!=0&&logitsLen!=h->vocab))return AEE_EBADPARM;memcpy(hidden,s->engine.norm,hiddenLen*4);memcpy(layers,s->engine.layer_outputs,layersLen*4);if(logitsLen)memcpy(logits,s->engine.logits,logitsLen*4);return 0;}
AEEResult lfm_htp_info(remote_handle64 handle,uint32*stats,int statsLen){session*s=(session*)(uintptr_t)handle;if(!s||!s->configured||statsLen<32)return AEE_EBADPARM;fill_stats(s,stats,statsLen,0,0);return 0;}
AEEResult lfm_htp_set_sampler(remote_handle64 handle,float temperature,uint32 top_k,float top_p,float min_p,uint64 seed){
    session*s=(session*)(uintptr_t)handle;
    if(!s||!s->configured||s->engine.prefill_plan)return AEE_EBADPARM;
    return q6_engine_set_sampler(&s->engine,temperature,top_k,top_p,min_p,seed)?AEE_EBADPARM:0;
}
AEEResult lfm_htp_matmul(remote_handle64 handle,uint32 id,const float*input,int inputLen,float*output,int outputLen,uint32 batch,uint32 mode,uint32*stats,int statsLen){
    session*s=(session*)(uintptr_t)handle;if(!s||s->engine.prefill_plan||!s->configured||!bound(s)||statsLen<32||id>=s->engine.config->tensor_count||!batch||batch>s->engine.batch_max||(mode>29||mode==8))return AEE_EBADPARM;const q6_tensor*t=q6_tensors(s->engine.model)+id;
    if(inputLen!=batch*t->cols||outputLen!=batch*t->rows||t->type==0)return AEE_EBADPARM;if(batch<16&&s->kernel.hmx_powered)q6_hmx_release(&s->kernel);int err=qurt_hvx_lock(QURT_HVX_MODE_128B);if(err)return err;
    counters(&s->kernel);int save=s->kernel.disable_hmx;s->kernel.disable_hmx=mode==1;unsigned fast_save=s->kernel.fast_scale32,round_save=s->kernel.fast_roundbits;if(mode==10||mode==12)s->kernel.fast_scale32=1;if(mode==11)s->kernel.fast_scale32=s->kernel.fast_roundbits=0;if(mode==13||mode==14||mode==15||mode==16||mode==17||mode==18||mode==19||mode==20||mode==21||mode==22||mode==23||mode==24||mode==25||mode==26||mode==27||mode==28||mode==29){s->kernel.fast_scale32=s->kernel.fast_roundbits=1;}s->kernel.fullk_probe=(mode>=2&&mode<=9)||mode==12||(mode>=14&&mode<=29)?mode-1:0;q6_spin_begin(&s->kernel);uint64_t start=HAP_perf_get_time_us();err=q6_hvx_matmul(&s->kernel,s->engine.model,t,input,t->cols,output,t->rows,batch);q6_spin_end(&s->kernel);s->kernel.disable_hmx=save;s->kernel.fullk_probe=0;s->kernel.fast_scale32=fast_save;s->kernel.fast_roundbits=round_save;fill_stats(s,stats,statsLen,HAP_perf_get_time_us()-start,0);
    if(statsLen>=40){stats[32]=s->kernel.fullk_w16_rows;stats[33]=s->kernel.fullk_a22_rows;stats[34]=s->kernel.fullk_w13_rows;stats[35]=!q6_q4_flush_pending(t)&&((mode>=2&&mode<=9)||mode==12||(mode>=14&&mode<=29)||s->kernel.a16_calls)?q6_fullk_reference(&s->kernel,s->engine.model,t,output,batch):0;stats[36]=s->kernel.fullk_a24_rows;stats[37]=s->kernel.fullk_bytes;stats[38]=s->kernel.fullk_verified_a;stats[39]=s->kernel.fullk_verified_w;}
    if(statsLen>=48){memcpy(stats+45,&s->kernel.fullk_reference_relative_l2,4);memcpy(stats+46,&s->kernel.fullk_reference_max_abs,4);stats[47]=stats[35];}
    if(s->kernel.a16_calls||(s->kernel.hmx_tiles&&!s->kernel.quant_valid)){stats[17]=stats[18]=0;}else{stats[17]=stats[18]=2166136261u;for(unsigned i=0;i<batch*t->cols;i++)stats[17]=(stats[17]^((uint8_t*)s->kernel.quant)[i])*16777619u;for(unsigned i=0;i<batch*t->cols/32*4;i++)stats[18]=(stats[18]^((uint8_t*)s->kernel.scales)[i])*16777619u;}
    if(s->kernel.hmx_locked){qurt_hmx_unlock();s->kernel.hmx_locked=0;}int release=q6_hvx_release_worker(&s->kernel);qurt_hvx_unlock();if(mode>=2&&err)return 0x7f000000u+(unsigned)(-err);return err||release?AEE_EFAILED:0;
}

AEEResult lfm_htp_backend_options(remote_handle64 handle,uint32 flags) {
    session*s=(session*)(uintptr_t)handle;
    if(!s||s->engine.prefill_plan||!s->configured||flags>2147483647u||((flags&268435456)&&(flags&(1048576|2097152)))||((flags&268435456)&&!(flags&(262144|524288)))||((flags&536870912)&&!(flags&131072))||((flags&65536)&&!s->kernel.kv_f16)||((flags&384)&&((flags&3)!=3))||s->kernel.worker_locked)return AEE_EBADPARM;
    s->kernel.s1_scale=!!(flags&1073741824u);
    if(s->engine.position&&(s->kernel.a16_runtime!=!!(flags&(4194304|8388608))||s->kernel.a16_group_size!=((flags&8388608)?32u:0u)))return AEE_EBADPARM;s->kernel.a16_runtime=!!(flags&(4194304|8388608));s->kernel.a16_group_size=(flags&8388608)?32:0;s->kernel.a16_parallel_pack=!!(flags&16777216);s->kernel.a16_radix256=!!(flags&33554432);s->kernel.a16_plane_gap_bytes=(flags&67108864)?128:0;s->kernel.a16_fast_rne=!!(flags&134217728);s->kernel.fast_softmax=!!(flags&536870912);s->kernel.g32_scale_panel=!!(flags&268435456);s->kernel.g32_scale_wide=(flags&2097152)?8:(flags&1048576)?4:0;s->kernel.g32_pipeline=(flags&524288)?2:!!(flags&262144);s->kernel.tiled_attention=!!(flags&131072);if(s->kernel.packed_mirrors!=!!(flags&65536))q6_key_mirrors_clear(&s->kernel);s->kernel.packed_mirrors=!!(flags&65536);s->kernel.fullk_prefix_runtime=flags&16384;s->kernel.fullk_parallel_w_runtime=flags&32768;s->kernel.fullk_ring_runtime=(flags&8192)?32:(flags&4096)?16:(flags&2048)?8:0;s->kernel.fullk_pipeline_runtime=flags&1024;s->kernel.fullk_long_runtime=flags&512;s->kernel.parallel_inputs=flags&32;s->kernel.fullk_wide_runtime=flags&16;s->kernel.fullk_verify=flags&8;s->kernel.fullk_runtime=flags&(4|4194304|8388608);s->kernel.fast_scale32=(flags&1)?((flags&256)?4:((flags&128)?3:((flags&64)?2:1))):0;s->kernel.fast_roundbits=flags&2;s->engine.backend=q6_hvx_backend(&s->kernel);s->kernel.quant_valid=0;s->kernel.hmx_a_valid=0;return 0;
}

AEEResult lfm_htp_prefill_begin(remote_handle64 handle,const uint32*tokens,int tokensLen,uint32 logits,uint32*stats,int statsLen){
    session*s=(session*)(uintptr_t)handle;
    if(!s||!s->configured||!bound(s)||statsLen<40||tokensLen<=0||logits>1||s->engine.prefill_plan)return AEE_EBADPARM;
    counters(&s->kernel);uint64_t start=HAP_perf_get_time_us();
    int err=q6_prefill_start(&s->engine,tokens,tokensLen,logits);
    fill_stats(s,stats,statsLen,HAP_perf_get_time_us()-start,0);return err?AEE_EFAILED:0;
}
AEEResult lfm_htp_prefill_next(remote_handle64 handle,uint32*progress,int progressLen,uint32*stats,int statsLen){
    session*s=(session*)(uintptr_t)handle;
    if(!s||!s->configured||!s->engine.prefill_plan||progressLen!=4||statsLen<40)return AEE_EBADPARM;
    int err=qurt_hvx_lock(QURT_HVX_MODE_128B);if(err)return err;
    counters(&s->kernel);uint64_t start=HAP_perf_get_time_us();unsigned next=0,local_progress[4]={0};
    q6_spin_begin(&s->kernel);
    err=q6_prefill_step(&s->engine,&next,local_progress);
    q6_spin_end(&s->kernel);
    for(unsigned i=0;i<4;i++)progress[i]=local_progress[i];
    if(err){q6_engine_reset(&s->engine);q6_key_mirrors_clear(&s->kernel);}
    fill_stats(s,stats,statsLen,HAP_perf_get_time_us()-start,next);
    if(s->kernel.hmx_locked){qurt_hmx_unlock();s->kernel.hmx_locked=0;}
    int release=q6_hvx_release_worker(&s->kernel);qurt_hvx_unlock();return err||release?AEE_EFAILED:0;
}

AEEResult lfm_htp_prefill_score(remote_handle64 handle,uint32 offset,float*logits,int logitsLen,uint32*stats,int statsLen){
    session*s=(session*)(uintptr_t)handle;
    if(!s||!s->configured||!s->engine.prefill_plan||logitsLen!=s->engine.config->vocab||statsLen<52)return AEE_EBADPARM;
    int err=qurt_hvx_lock(QURT_HVX_MODE_128B);if(err)return err;
    counters(&s->kernel);uint64_t start=HAP_perf_get_time_us();unsigned next=0;
    err=q6_prefill_score(&s->engine,offset,&next);
    if(!err)memcpy(logits,s->engine.logits,(size_t)logitsLen*4);
    fill_stats(s,stats,statsLen,HAP_perf_get_time_us()-start,next);
    if(s->kernel.hmx_locked){qurt_hmx_unlock();s->kernel.hmx_locked=0;}
    int release=q6_hvx_release_worker(&s->kernel);qurt_hvx_unlock();return err||release?AEE_EFAILED:0;
}

AEEResult lfm_htp_decode_mailbox(remote_handle64 handle,uint8*memory,int memoryLen){
    session*s=(session*)(uintptr_t)handle;
    if(!s||!s->configured||!bound(s)||s->engine.prefill_plan||!memory||memoryLen<(int)sizeof(struct q6_mailbox)||(((uintptr_t)memory)&127))return AEE_EBADPARM;
    struct q6_mailbox*mb=(struct q6_mailbox*)memory;
    qurt_mem_cache_clean((qurt_addr_t)memory,sizeof(*mb),QURT_MEM_CACHE_INVALIDATE,QURT_MEM_DCACHE);
    if(mb->magic!=Q6_MAILBOX_MAGIC)return AEE_EBADPARM;
    if(s->kernel.hmx_powered)q6_hmx_release(&s->kernel);
    int err=qurt_hvx_lock(QURT_HVX_MODE_128B);if(err)return err;
    q6_spin_begin(&s->kernel);
    int spin_on=1;
    mb->running=1;mb->started_seq=0;mb->complete_seq=0;mb->api_status=0;
    qurt_mem_cache_clean((qurt_addr_t)&mb->running,128,QURT_MEM_CACHE_FLUSH,QURT_MEM_DCACHE);
    uint32_t last_seq=0;
    unsigned idle_polls=0,sleep_cycles=0,recheck_weights=0;
    for(;;){
        qurt_mem_cache_clean((qurt_addr_t)mb,128,QURT_MEM_CACHE_INVALIDATE,QURT_MEM_DCACHE);
        uint32_t req=__atomic_load_n(&mb->request_seq,__ATOMIC_ACQUIRE);
        if(req!=last_seq){
            last_seq=req;idle_polls=0;sleep_cycles=0;
            uint32_t cmd=mb->command;
            if(cmd==Q6_MAILBOX_CMD_STOP)break;
            if(cmd==Q6_MAILBOX_CMD_STEP){
                if(!spin_on){q6_spin_begin(&s->kernel);spin_on=1;}
                mb->started_seq=req;
                qurt_mem_cache_clean((qurt_addr_t)&mb->running,128,QURT_MEM_CACHE_FLUSH,QURT_MEM_DCACHE);
                uint32_t tok=mb->token,wl=mb->want_logits;
                if(wl>1||tok>=s->engine.config->vocab){
                    mb->api_status=AEE_EBADPARM;
                }else if(recheck_weights&&!bound(s)){
                    mb->api_status=AEE_EFAILED;
                }else{
                    counters(&s->kernel);
                    uint64_t start=HAP_perf_get_time_us();
                    unsigned next=0;
                    int rc=q6_forward(&s->engine,&tok,1,wl,&next);
                    fill_stats(s,mb->stats,84,HAP_perf_get_time_us()-start,next);
                    mb->api_status=rc?AEE_EFAILED:0;
                    recheck_weights=(rc!=0);
                }
                qurt_mem_cache_clean((qurt_addr_t)mb->stats,sizeof(mb->stats)+sizeof(mb->pad2),QURT_MEM_CACHE_FLUSH,QURT_MEM_DCACHE);
                __atomic_store_n(&mb->complete_seq,req,__ATOMIC_RELEASE);
                qurt_mem_cache_clean((qurt_addr_t)&mb->running,128,QURT_MEM_CACHE_FLUSH,QURT_MEM_DCACHE);
            }
        }else{
            if(idle_polls<4000u){idle_polls++;asm volatile("nop");}
            else{
                if(spin_on){q6_spin_end(&s->kernel);spin_on=0;}
                if(++sleep_cycles>25000u)break;
                qurt_timer_sleep(200);
            }
        }
    }
    mb->running=0;
    qurt_mem_cache_clean((qurt_addr_t)&mb->running,128,QURT_MEM_CACHE_FLUSH,QURT_MEM_DCACHE);
    if(spin_on)q6_spin_end(&s->kernel);
    if(s->kernel.hmx_locked){qurt_hmx_unlock();s->kernel.hmx_locked=0;}
    int release=q6_hvx_release_worker(&s->kernel);
    qurt_hvx_unlock();
    return release?AEE_EFAILED:0;
}
