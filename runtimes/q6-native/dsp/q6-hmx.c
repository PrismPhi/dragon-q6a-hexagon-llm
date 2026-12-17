/* Custom Hexagon v68 integer HMX prefill; block scales are retained for every
 * 32 input columns.
 * W4 signed range [-8,7] times A8 [-127,127] over K32 is within int16.
 * No truncation, saturation, or output requantization is applied. */
#include "q6-hvx.h"
#include "q6-vector.h"
#include "q6-g32-pipe.h"
#include <qurt_hmx.h>
#include <HAP_power.h>
#include <HAP_perf.h>
#include <qurt.h>
#include <string.h>
#include <stdlib.h>
#include "hmx_v68_inline.h"
static int begin(q6_hvx*c){if(c->hmx_locked)return 0;if(!c->hmx_powered){HAP_power_request_t p;memset(&p,0,sizeof(p));p.type=HAP_power_set_HMX;p.hmx.power_up=TRUE;int e=HAP_power_set(c->power_client,&p);if(e)return e;c->hmx_powered=1;}int e=qurt_hmx_try_lock();if(!e)c->hmx_locked=1;return e;}
void q6_hmx_release(q6_hvx*c){if(c->hmx_locked){qurt_hmx_unlock();c->hmx_locked=0;}if(c->hmx_powered){HAP_power_request_t p;memset(&p,0,sizeof(p));p.type=HAP_power_set_HMX;p.hmx.power_up=FALSE;HAP_power_set(c->power_client,&p);c->hmx_powered=0;}}

int q6_hmx_acquire(q6_hvx*c){return begin(c);}
typedef q6_pack_job pack_job;
typedef q6_scale_job scale_job;
static void pack_worker(void*arg){
    pack_job*j=arg;q6_hvx*c=j->c;
    if(!j->main&&!c->worker_locked){j->error=qurt_hvx_lock(QURT_HVX_MODE_128B);if(j->error){if(j->sync)worker_pool_synctoken_jobdone(j->sync);return;}c->worker_locked=1;}
    const uint8_t*restrict codes=j->codes;uint8_t*restrict w=j->w;
    const unsigned tile=j->tile,groups=j->groups,start=j->start,parts=j->parts,stride=j->stride,last=j->last;
    const HVX_Vector mask=Q6_Vb_vsplat_R(15),shift=Q6_Vb_vsplat_R(8);
    unsigned n=j->first/parts,b=j->first%parts;
    for(;n*parts<last;n++,b=0){
        unsigned end=parts;if((n+1)*parts>last)end=last-n*parts;
        for(;b<end;b++){
            const uint8_t*src=codes+((size_t)(tile+n)*groups+start+b)*stride;uint8_t*dest=w+((size_t)n*parts+b)*1024;
            if(!(b%4)&&b+8<parts)Q6_l2fetch_AP((void*)(src+8*stride),Q6_P_combine_RR(128,Q6_R_combine_RlRl(128,4*stride/128)));
            #pragma unroll
            for(unsigned k=0;k<4;k++){HVX_Vector q=*(const HVX_Vector*)(src+k*128);*(HVX_Vector*)(dest+k*128)=Q6_Vb_vsub_VbVb(Q6_V_vand_VV(q,mask),shift);*(HVX_Vector*)(dest+(k+4)*128)=Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(q,4),shift);}
        }
    }
    if(!j->main&&!c->retain_hvx&&!c->spin_active){qurt_hvx_unlock();c->worker_locked=0;}
    if(j->sync)worker_pool_synctoken_jobdone(j->sync);
}
static inline __attribute__((always_inline)) void scale_tiles(scale_job*j,unsigned batch,unsigned packed){
    /* Hoist descriptor values before writing acc. The descriptor and scale
     * arrays cannot alias VTCM output; avoid reloading them per token pair. */
    HVX_Vector*restrict acc=j->acc;const uint8_t*restrict raw=j->raw;
    const uint8_t*restrict codes=j->codes;const float*restrict scales=j->scales;
    const float*restrict input_scales=j->c->scales+(size_t)j->token_base*j->groups;
    const unsigned groups=j->groups,stride=j->stride,interleaved=j->interleaved;
    const unsigned tile=j->tile,start=j->start,parts=j->parts,first=j->first,last=j->last;
    for(unsigned n=first;n<last;n++){
        const uint8_t*p=codes+((size_t)(tile+n)*groups+start)*stride+512;
        const float*s=scales+((size_t)(tile+n)*groups+start)*32;
        for(unsigned b=0;b<parts;b++){
            HVX_Vector ws=*(const HVX_Vector*)(interleaved?(const float*)(p+b*stride):s+b*32);
            const float*xs=input_scales+start+b;
            const HVX_Vector*r=(const HVX_Vector*)(raw+((size_t)n*parts+b)*2048);
            #pragma unroll 2
            for(unsigned pair=0;pair<(batch+1)/2;pair++){
                unsigned idx=n*32+pair*2;HVX_Vector x=acc[idx],z=acc[idx+1];
                HVX_Vector v=Q6_Vh_vdeal_Vh(r[pair]);HVX_VectorPair sums=packed?q6_int16_qfloat_pair(v):Q6_Ww_vunpack_Vh(v);
                x=Q6_Vqf32_vadd_Vqf32Vqf32(x,(packed?q6_dot_scaled_qf(Q6_V_lo_W(sums),ws,xs[pair*2*groups]):q6_dot_scaled(Q6_V_lo_W(sums),ws,xs[pair*2*groups])));
                if(pair*2+1<batch)z=Q6_Vqf32_vadd_Vqf32Vqf32(z,(packed?q6_dot_scaled_qf(Q6_V_hi_W(sums),ws,xs[(pair*2+1)*groups]):q6_dot_scaled(Q6_V_hi_W(sums),ws,xs[(pair*2+1)*groups])));
                acc[idx]=x;acc[idx+1]=z;
            }
        }
    }
}
static inline __attribute__((always_inline)) void scale_registers(scale_job*j,unsigned batch,unsigned block){
    /* Retain a small query group across K32 terms. Every output observes
     * the original scale and addition order; only independent queries move.
     * Keep at most eight accumulators live to avoid vector spills. */
    HVX_Vector*restrict acc=j->acc;const uint8_t*restrict raw=j->raw;
    const uint8_t*restrict codes=j->codes;const float*restrict scales=j->scales;
    const float*restrict input=j->c->scales+(size_t)j->token_base*j->groups;
    const unsigned groups=j->groups,parts=j->parts,stride=j->stride,start=j->start;
    const unsigned pairs=(batch+1)/2;
    for(unsigned n=j->first;n<j->last;n++){
        const uint8_t*p=codes+((size_t)(j->tile+n)*groups+start)*stride+512;
        const float*s=scales+((size_t)(j->tile+n)*groups+start)*32;
        for(unsigned base=0;base<pairs;base+=block){
            HVX_Vector hold[8];
            #pragma unroll
            for(unsigned q=0;q<block;q++)if(base+q<pairs){hold[2*q]=acc[n*32+(base+q)*2];hold[2*q+1]=acc[n*32+(base+q)*2+1];}
            for(unsigned b=0;b<parts;b++){
                HVX_Vector ws=*(const HVX_Vector*)(j->interleaved?(const float*)(p+b*stride):s+b*32);
                const HVX_Vector*r=(const HVX_Vector*)(raw+((size_t)n*parts+b)*2048)+(base);
                const float*xs=input+start+b+(size_t)base*2*groups;
                #pragma unroll
                for(unsigned q=0;q<block;q++)if(base+q<pairs){
                    HVX_VectorPair sums=q6_int16_qfloat_pair(Q6_Vh_vdeal_Vh(r[q]));
                    hold[2*q]=Q6_Vqf32_vadd_Vqf32Vqf32(hold[2*q],q6_dot_scaled_qf(Q6_V_lo_W(sums),ws,xs[(size_t)q*2*groups]));
                    if((base+q)*2+1<batch)hold[2*q+1]=Q6_Vqf32_vadd_Vqf32Vqf32(hold[2*q+1],q6_dot_scaled_qf(Q6_V_hi_W(sums),ws,xs[((size_t)q*2+1)*groups]));
                }
            }
            #pragma unroll
            for(unsigned q=0;q<block;q++)if(base+q<pairs){acc[n*32+(base+q)*2]=hold[2*q];acc[n*32+(base+q)*2+1]=hold[2*q+1];}
        }
    }
}
#include "q6-g32-scale-wide.inc"
static void scale_worker(void*arg){
    scale_job*j=arg;q6_hvx*c=j->c;
    if(!j->main&&!c->worker_locked){j->error=qurt_hvx_lock(QURT_HVX_MODE_128B);if(j->error){if(j->sync)worker_pool_synctoken_jobdone(j->sync);return;}c->worker_locked=1;}
    if(c->packed_int16&&c->g32_scale_wide&&j->batch==32){if(c->g32_scale_wide==8)scale_wide_eight(j);else scale_wide_four(j);}
    else if(c->packed_int16&&c->hmx_scale_block){
        if(c->hmx_scale_block==1){if(j->batch==32)scale_registers(j,32,1);else if(j->batch==16)scale_registers(j,16,1);else scale_registers(j,j->batch,1);}
        else if(c->hmx_scale_block==2){if(j->batch==32)scale_registers(j,32,2);else if(j->batch==16)scale_registers(j,16,1);else if(j->batch<16)scale_registers(j,j->batch,1);else scale_registers(j,j->batch,2);}
        else{if(j->batch==32)scale_registers(j,32,4);else if(j->batch==16)scale_registers(j,16,4);else scale_registers(j,j->batch,4);}
    }else if(c->packed_int16){if(j->batch==32)scale_tiles(j,32,1);else if(j->batch==16)scale_tiles(j,16,1);else scale_tiles(j,j->batch,1);}else{if(j->batch==32)scale_tiles(j,32,0);else if(j->batch==16)scale_tiles(j,16,0);else scale_tiles(j,j->batch,0);}
    if(!j->main&&!c->retain_hvx&&!c->spin_active){qurt_hvx_unlock();c->worker_locked=0;}
    if(j->sync)worker_pool_synctoken_jobdone(j->sync);
}

static int matmul_legacy(q6_hvx*c,const void*model,const q6_tensor*t,float*y,size_t ys,unsigned batch){
    const unsigned fixed=16384+256;
    if(c->scratch_bytes<fixed+448*32)return -100;
    unsigned chunk=(c->scratch_bytes-fixed)/448/32*32;if(chunk>t->cols)chunk=t->cols;
    int status=begin(c);if(status)return status;
    uint8_t*a=c->scratch,*w=a+chunk*64,*raw=w+chunk*128;HVX_Vector*acc=(HVX_Vector*)(raw+chunk*256);uint32_t*bias=(uint32_t*)(acc+128);
    size_t used=(uint8_t*)bias+256-c->vtcm;if(used>c->high_water)c->high_water=used;
    memset(bias,0,256);for(unsigned i=0;i<32;i++)bias[i]=0x2000;
    HEX_HMX_BIAS(bias);
    const uint8_t*weights=q6_data(model,t);const float*scales=q6_scales(model,t);
    const unsigned groups=t->cols/32;HVX_Vector mask=Q6_Vb_vsplat_R(15),shift=Q6_Vb_vsplat_R(8);
    for(unsigned row=0;row<t->rows;row+=128){
        unsigned tiles=(t->rows-row)/32;if(tiles>4)tiles=4;memset(acc,0,16384);
        for(unsigned start=0;start<t->cols;start+=chunk){
            unsigned count=t->cols-start;if(count>chunk)count=chunk;unsigned parts=count/32;
            for(unsigned b=0;b<parts;b++)for(unsigned pair=0;pair<16;pair++){
                unsigned token=pair*2;HVX_Vector x=token<batch?*(const HVX_UVector*)(c->quant+token*t->cols+start+b*32):Q6_V_vzero();
                HVX_Vector z=token+1<batch?*(const HVX_UVector*)(c->quant+(token+1)*t->cols+start+b*32):Q6_V_vzero();
                x=Q6_V_lo_W(Q6_Wh_vunpack_Vb(x));z=Q6_V_lo_W(Q6_Wh_vunpack_Vb(z));*(HVX_Vector*)(a+b*2048+pair*128)=Q6_V_lo_W(Q6_W_vshuff_VVR(z,x,-2));
            }
            for(unsigned n=0;n<tiles;n++)for(unsigned b=0;b<parts;b++){
                const uint8_t*src=q6_code_block(model,t,row/32+n,start/32+b);uint8_t*dest=w+((size_t)n*parts+b)*1024;
                if(b+8<parts&&b%4==0){unsigned stride=q6_block_stride(t);Q6_l2fetch_AP((void*)(src+8*stride),Q6_P_combine_RR(128,Q6_R_combine_RlRl(128,4*stride/128)));}
                for(unsigned k=0;k<4;k++){HVX_Vector q=*(const HVX_Vector*)(src+k*128);*(HVX_Vector*)(dest+k*128)=Q6_Vb_vsub_VbVb(Q6_V_vand_VV(q,mask),shift);*(HVX_Vector*)(dest+(k+4)*128)=Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(q,4),shift);}
            }
            for(unsigned n=0;n<tiles;n++)for(unsigned b=0;b<parts;b++){
                const void*ap=a+b*2048;const void*wp=w+((size_t)n*parts+b)*1024;void*rp=raw+((size_t)n*parts+b)*2048;
                HEX_HMX_CLRACC();HEX_HMX_MPY_UB_B(ap,wp,2047);HEX_HMX_SHL16();HEX_HMX_STORE_UH(rp,0);c->hmx_tiles++;
            }
            for(unsigned n=0;n<tiles;n++)for(unsigned b=0;b<parts;b++){
                HVX_Vector ws=*(const HVX_Vector*)q6_scale_block(model,t,row/32+n,start/32+b);
                for(unsigned pair=0;pair<(batch+1)/2;pair++){
                    unsigned idx=n*32+pair*2;HVX_Vector x=acc[idx],z=acc[idx+1];
                    HVX_Vector p=Q6_Vh_vdeal_Vh(*(const HVX_Vector*)(raw+((size_t)n*parts+b)*2048+pair*128));HVX_VectorPair sums=Q6_Ww_vunpack_Vh(p);
                    x=Q6_Vqf32_vadd_Vqf32Vqf32(x,q6_dot_scaled(Q6_V_lo_W(sums),ws,c->scales[pair*2*groups+start/32+b]));
                    if(pair*2+1<batch)z=Q6_Vqf32_vadd_Vqf32Vqf32(z,q6_dot_scaled(Q6_V_hi_W(sums),ws,c->scales[(pair*2+1)*groups+start/32+b]));
                    acc[idx]=x;acc[idx+1]=z;
                }
            }
        }
        for(unsigned n=0;n<tiles;n++)for(unsigned token=0;token<batch;token++)*(HVX_UVector*)(y+token*ys+row+n*32)=Q6_Vsf_equals_Vqf32(acc[n*32+token]);
}return 0;
}

/* Resident VTCM weight-panel schedule with per-32-column scales:
 * unpack W once per output/K panel and reuse it over all query tiles.
 * Keep complete A and every token's QFloat accumulator in VTCM, applying
 * K32 terms in their original order. If the full query group does not
 * fit, the dispatcher retains the original 32-query VTCM schedule. */
static int matmul_pipeline_g32(q6_hvx*,const void*,const q6_tensor*,float*,size_t,unsigned);
static int matmul_pipeline_sf_g32(q6_hvx*,const void*,const q6_tensor*,float*,size_t,unsigned);
static int matmul_resident_w(q6_hvx*c,const void*model,const q6_tensor*t,float*y,size_t ys,unsigned batch){
    if(c->g32_pipeline){int error=matmul_pipeline_g32(c,model,t,y,ys,batch);if(error!=-100)return error;}
    const unsigned query_tiles=(batch+31)/32;
    const size_t acc_bytes=(size_t)query_tiles*16384,fixed=acc_bytes+256;
    const size_t all_a=(size_t)query_tiles*t->cols*64;
    unsigned resident_a=c->scratch_bytes>fixed+all_a+384*32;
    if(!resident_a)return -100;
    unsigned chunk=(c->scratch_bytes-fixed-all_a)/384/32*32;if(chunk>t->cols)chunk=t->cols;
    int status=begin(c);if(status)return status;
    uint8_t*a=c->scratch,*w=a+all_a,*raw=w+chunk*128;
    HVX_Vector*acc=(HVX_Vector*)(raw+chunk*256);uint32_t*bias=(uint32_t*)((uint8_t*)acc+acc_bytes);
    size_t used=(uint8_t*)bias+256-c->vtcm;if(used>c->high_water)c->high_water=used;
    memset(bias,0,256);for(unsigned i=0;i<32;i++)bias[i]=0x2000;
    HEX_HMX_BIAS(bias);
    const unsigned groups=t->cols/32,stride=q6_block_stride(t);
    const uint8_t*codes=q6_data(model,t);const float*scales=q6_scales(model,t);
    const size_t packed_stride=(size_t)t->cols*64;
    if(!c->hmx_a_valid){uint64_t stamp=HAP_perf_get_time_us();
        for(unsigned tile=0;tile<query_tiles;tile++)for(unsigned b=0;b<groups;b++)for(unsigned pair=0;pair<16;pair++){
            unsigned token=tile*32+pair*2;
            HVX_Vector x=token<batch?*(const HVX_UVector*)(c->quant+(size_t)token*t->cols+b*32):Q6_V_vzero();
            HVX_Vector z=token+1<batch?*(const HVX_UVector*)(c->quant+(size_t)(token+1)*t->cols+b*32):Q6_V_vzero();
            x=Q6_V_lo_W(Q6_Wh_vunpack_Vb(x));z=Q6_V_lo_W(Q6_Wh_vunpack_Vb(z));
            *(HVX_Vector*)(a+tile*packed_stride+(size_t)b*2048+pair*128)=Q6_V_lo_W(Q6_W_vshuff_VVR(z,x,-2));
        }
        c->hmx_packa_us+=HAP_perf_get_time_us()-stamp;c->hmx_a_valid=1;
    }
    for(unsigned row=0;row<t->rows;row+=128){
        unsigned tiles=(t->rows-row)/32;if(tiles>4)tiles=4;memset(acc,0,acc_bytes);
        for(unsigned start=0;start<t->cols;start+=chunk){
            unsigned count=t->cols-start;if(count>chunk)count=chunk;unsigned parts=count/32;
            uint64_t stamp=HAP_perf_get_time_us();
            pack_job pack_jobs[2];
            for(unsigned i=0;i<2;i++)pack_jobs[i]=(pack_job){c,NULL,codes,w,row/32,groups,start/32,parts,stride,tiles*parts*i/2,tiles*parts*(i+1)/2,i==1,0};
            q6_dispatch2(c,pack_worker,pack_jobs,pack_jobs+1,&pack_jobs[0].main);
            if(pack_jobs[0].error||pack_jobs[1].error)return pack_jobs[0].error?pack_jobs[0].error:pack_jobs[1].error;
            c->hmx_packw_us+=HAP_perf_get_time_us()-stamp;
            for(unsigned query=0;query<query_tiles;query++){
                stamp=HAP_perf_get_time_us();
                c->hmx_packa_us+=HAP_perf_get_time_us()-stamp;stamp=HAP_perf_get_time_us();
                for(unsigned n=0;n<tiles;n++)for(unsigned b=0;b<parts;b++){
                    const void*ap=a+query*packed_stride+(size_t)(start/32+b)*2048;const void*wp=w+((size_t)n*parts+b)*1024;void*rp=raw+((size_t)n*parts+b)*2048;
                    HEX_HMX_CLRACC();HEX_HMX_MPY_UB_B(ap,wp,2047);HEX_HMX_SHL16();HEX_HMX_STORE_UH(rp,0);c->hmx_tiles++;
                }
                c->hmx_core_us+=HAP_perf_get_time_us()-stamp;stamp=HAP_perf_get_time_us();
                unsigned actual=batch-query*32;if(actual>32)actual=32;
                scale_job jobs[2];
                for(unsigned i=0;i<2;i++)jobs[i]=(scale_job){c,NULL,codes,scales,raw,acc+query*128,groups,stride,t->reserved[4],row/32,start/32,parts,actual,tiles*i/2,tiles*(i+1)/2,i==1,0,query*32};
                q6_dispatch2(c,scale_worker,jobs,jobs+1,&jobs[0].main);
                if(jobs[0].error||jobs[1].error)return jobs[0].error?jobs[0].error:jobs[1].error;
                c->hmx_scale_us+=HAP_perf_get_time_us()-stamp;
            }
        }
        for(unsigned token=0;token<batch;token++)for(unsigned n=0;n<tiles;n++)
            *(HVX_UVector*)(y+(size_t)token*ys+row+n*32)=Q6_Vsf_equals_Vqf32(acc[(token/32)*128+n*32+token%32]);
    }
    return 0;
}

#include "q6-g32-scale-panel.inc"
#include "q6-g32-pipeline.inc"
int q6_hmx_matmul(q6_hvx*c,const void*model,const q6_tensor*t,float*y,size_t ys,unsigned batch){
    if(q6_q4_flush_pending(t)){int rc=q6_restore_q4(model,t);if(rc)return rc;}
    if(c->g32_pipeline&&c->g32_scale_panel&&!c->hmx_legacy){int status=matmul_pipeline_sf_g32(c,model,t,y,ys,batch);if(status!=-100)return status;}
    /* The modern G32 panel path accepts the paired scale table for every
     * batch it supports. Other layouts and fallback kernels read the
     * original F32 interleave. No producer or pack worker survives the
     * preceding call or reads these bytes while the in-place restore runs. */
    if (q6_is_compact_q4(t)) {
        int rc = q6_restore_q4(model, t);
        if (rc) return rc;
    }
    if(batch>32){
        if(c->hmx_query_plan&&c->resident_w&&!c->hmx_legacy){
            /* Retain full K for up to four query tiles when possible.
             * Otherwise retain two query tiles and a useful K>=1024 panel.
             * Prefer reusing W over64 queries to repeatedly packing32. */
            size_t one_a=(size_t)t->cols*64;unsigned target=32,k=t->cols<1024?t->cols:1024;
            if(4*one_a+4*16384+(size_t)t->cols*384+256<=c->scratch_bytes)target=128;
            else if(2*one_a+2*16384+(size_t)k*384+256<=c->scratch_bytes)target=64;
            if(batch>target){
                int8_t*quant=c->quant;float*scales=c->scales;int status=0;
                for(unsigned first=0;first<batch&&!status;first+=target){
                    unsigned actual=batch-first;if(actual>target)actual=target;
                    c->quant=quant+(size_t)first*t->cols;c->scales=scales+(size_t)first*(t->cols/32);c->hmx_a_valid=0;
                    status=q6_hmx_matmul(c,model,t,y+(size_t)first*ys,ys,actual);
                }
                c->quant=quant;c->scales=scales;c->hmx_a_valid=0;return status;
            }
        }
        if(c->resident_w&&!c->hmx_legacy){int status=matmul_resident_w(c,model,t,y,ys,batch);if(status!=-100)return status;}
        /* Diagnostic control: use the old 32-query schedule for large
         * batches, retaining precisely the same quantized tensor. */
        int8_t*quant=c->quant;float*scales=c->scales;int status=0;
        for(unsigned first=0;first<batch&&!status;first+=32){
            unsigned actual=batch-first;if(actual>32)actual=32;
            c->quant=quant+(size_t)first*t->cols;c->scales=scales+(size_t)first*(t->cols/32);c->hmx_a_valid=0;
            status=q6_hmx_matmul(c,model,t,y+(size_t)first*ys,ys,actual);
        }
        c->quant=quant;c->scales=scales;c->hmx_a_valid=0;return status;
    }
    if(c->hmx_legacy){c->hmx_a_valid=0;return matmul_legacy(c,model,t,y,ys,batch);}
    if(c->g32_pipeline){int error=matmul_pipeline_g32(c,model,t,y,ys,batch);if(error!=-100)return error;}
    const unsigned fixed=16384+256;size_t abytes=(size_t)t->cols*64;
    if(c->scratch_bytes<abytes+fixed+384*32)return -100;
    unsigned chunk=(c->scratch_bytes-abytes-fixed)/384/32*32;if(chunk>t->cols)chunk=t->cols;
    int status=begin(c);if(status)return status;
    uint8_t*a=c->scratch,*w=a+abytes,*raw=w+chunk*128;HVX_Vector*acc=(HVX_Vector*)(raw+chunk*256);uint32_t*bias=(uint32_t*)(acc+128);
    size_t used=(uint8_t*)bias+256-c->vtcm;if(used>c->high_water)c->high_water=used;
    memset(bias,0,256);for(unsigned i=0;i<32;i++)bias[i]=0x2000;
    HEX_HMX_BIAS(bias);
    const unsigned groups=t->cols/32,stride=q6_block_stride(t);const uint8_t*codes=q6_data(model,t);const float*scales=q6_scales(model,t);
    HVX_Vector mask=Q6_Vb_vsplat_R(15),shift=Q6_Vb_vsplat_R(8);
    /* Pack the complete input once, including reuse by q/k/v or gate/up.
     * Quantization invalidates this cache before any input value changes. */
    if(!c->hmx_a_valid){uint64_t stamp=HAP_perf_get_time_us();
        for(unsigned b=0;b<groups;b++)for(unsigned pair=0;pair<16;pair++){
            unsigned token=pair*2;HVX_Vector x=token<batch?*(const HVX_UVector*)(c->quant+token*t->cols+b*32):Q6_V_vzero();
            HVX_Vector z=token+1<batch?*(const HVX_UVector*)(c->quant+(token+1)*t->cols+b*32):Q6_V_vzero();
            x=Q6_V_lo_W(Q6_Wh_vunpack_Vb(x));z=Q6_V_lo_W(Q6_Wh_vunpack_Vb(z));*(HVX_Vector*)(a+b*2048+pair*128)=Q6_V_lo_W(Q6_W_vshuff_VVR(z,x,-2));
        }
        c->hmx_packa_us+=HAP_perf_get_time_us()-stamp;c->hmx_a_valid=1;
    }
    for(unsigned row=0;row<t->rows;row+=128){
        unsigned tiles=(t->rows-row)/32;if(tiles>4)tiles=4;memset(acc,0,16384);
        for(unsigned start=0;start<t->cols;start+=chunk){
            unsigned count=t->cols-start;if(count>chunk)count=chunk;unsigned parts=count/32;uint64_t stamp=HAP_perf_get_time_us();
            if(c->parallel_pack){
                pack_job jobs[2];
                for(unsigned i=0;i<2;i++)jobs[i]=(pack_job){c,NULL,codes,w,row/32,groups,start/32,parts,stride,tiles*parts*i/2,tiles*parts*(i+1)/2,i==1,0};
                q6_dispatch2(c,pack_worker,jobs,jobs+1,&jobs[0].main);
                if(jobs[0].error||jobs[1].error)return jobs[0].error?jobs[0].error:jobs[1].error;
            }else for(unsigned n=0;n<tiles;n++)for(unsigned b=0;b<parts;b++){
                const uint8_t*src=q6_code_block(model,t,row/32+n,start/32+b);uint8_t*dest=w+((size_t)n*parts+b)*1024;
                if(b+8<parts&&b%4==0){unsigned stride=q6_block_stride(t);Q6_l2fetch_AP((void*)(src+8*stride),Q6_P_combine_RR(128,Q6_R_combine_RlRl(128,4*stride/128)));}
                for(unsigned k=0;k<4;k++){HVX_Vector q=*(const HVX_Vector*)(src+k*128);*(HVX_Vector*)(dest+k*128)=Q6_Vb_vsub_VbVb(Q6_V_vand_VV(q,mask),shift);*(HVX_Vector*)(dest+(k+4)*128)=Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(q,4),shift);}
            }
            c->hmx_packw_us+=HAP_perf_get_time_us()-stamp;stamp=HAP_perf_get_time_us();
            for(unsigned n=0;n<tiles;n++)for(unsigned b=0;b<parts;b++){
                const void*ap=a+(start/32+b)*2048;const void*wp=w+((size_t)n*parts+b)*1024;void*rp=raw+((size_t)n*parts+b)*2048;
                HEX_HMX_CLRACC();HEX_HMX_MPY_UB_B(ap,wp,2047);HEX_HMX_SHL16();HEX_HMX_STORE_UH(rp,0);c->hmx_tiles++;
            }
            c->hmx_core_us+=HAP_perf_get_time_us()-stamp;stamp=HAP_perf_get_time_us();
            /* Independent output tiles share HMX results, then rescale on
             * both HVX contexts. Contiguous pair traversal keeps VTCM fast. */
            scale_job jobs[2];
            for(unsigned i=0;i<2;i++)jobs[i]=(scale_job){c,NULL,codes,scales,raw,acc,groups,stride,t->reserved[4],row/32,start/32,parts,batch,tiles*i/2,tiles*(i+1)/2,i==1,0};
            q6_dispatch2(c,scale_worker,jobs,jobs+1,&jobs[0].main);
            if(jobs[0].error||jobs[1].error)return jobs[0].error?jobs[0].error:jobs[1].error;
            c->hmx_scale_us+=HAP_perf_get_time_us()-stamp;
        }
        for(unsigned n=0;n<tiles;n++)for(unsigned token=0;token<batch;token++)*(HVX_UVector*)(y+token*ys+row+n*32)=Q6_Vsf_equals_Vqf32(acc[n*32+token]);
    }
    return 0;
}
