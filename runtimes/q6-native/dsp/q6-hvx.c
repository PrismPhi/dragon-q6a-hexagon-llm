#include "q6-hvx.h"
#include "q6-vector.h"
#include "q6-softmax.h"
#include "q6-review-max.inc"
#include <qurt.h>
#include <HAP_perf.h>
#include <math.h>
#include <stdlib.h>

static void quantize_hvx_coalesced(q6_hvx*c,const float*x,unsigned K,unsigned n,unsigned first,unsigned last,int want_sums){
    const HVX_Vector zero=Q6_V_vzero(),abs_mask=Q6_V_vsplat_R(0x7fffffff);
    for(unsigned base=first;base<last;base+=128){
        HVX_Vector code[4],risk=zero,group_risk[4];float inverses[4];
        for(unsigned p=0;p<4;p++){
            HVX_Vector input=*(const HVX_UVector*)(x+base+p*32),a=Q6_V_vand_VV(input,abs_mask),maximum=a;
            for(unsigned sh=4;sh<128;sh*=2)maximum=Q6_Vw_vmax_VwVw(maximum,Q6_V_vror_VR(maximum,sh));
            int bits=Q6_R_vextract_VR(maximum,0);float m;memcpy(&m,&bits,4);float d=m/127.f,inv=c->ggml_activations?(m?127.f/m:0):(d?1/d:0);inverses[p]=inv;
            c->scales[n*(K/32)+base/32+p]=c->ggml_activations?q6_half_round(d):d;
            HVX_Vector normalized=q6_mul(input,q6_splat(inv)),sign=Q6_Vw_vasr_VwR(normalized,31),mag=Q6_V_vand_VV(normalized,abs_mask),rounded=q6_float_int(q6_add(mag,q6_splat(.5f)));
            rounded=Q6_Vw_vmin_VwVw(rounded,Q6_V_vsplat_R(127));code[p]=Q6_Vw_vsub_VwVw(Q6_V_vxor_VV(rounded,sign),sign);
            HVX_Vector dist=Q6_V_vand_VV(q6_sub(Q6_V_vand_VV(q6_sub(mag,q6_int_float(rounded)),abs_mask),q6_splat(.5f)),abs_mask);
            group_risk[p]=Q6_V_vand_QR(Q6_Q_vcmp_gt_VsfVsf(q6_splat(.0001f),dist),-1);risk=Q6_V_vor_VV(risk,group_risk[p]);
        }
        /* One predicate reduction covers four independent groups. Preserve
         * the same exact Scalar DSP tie path if any lane is at risk. */
        for(unsigned sh=4;sh<128;sh*=2)risk=Q6_V_vor_VV(risk,Q6_V_vror_VR(risk,sh));
        if(Q6_R_vextract_VR(risk,0))for(unsigned p=0;p<4;p++){
            HVX_Vector r=group_risk[p];for(unsigned sh=4;sh<128;sh*=2)r=Q6_V_vor_VV(r,Q6_V_vror_VR(r,sh));if(!Q6_R_vextract_VR(r,0))continue;
            int32_t exact[32] __attribute__((aligned(128))),mask[32] __attribute__((aligned(128)));
            *(HVX_Vector*)exact=code[p];*(HVX_Vector*)mask=group_risk[p];float inv=inverses[p];
            for(unsigned j=0;j<32;j++){if(!mask[j])continue;int v;if(c->ggml_activations){volatile float product=x[base+p*32+j]*inv;float biased=product+12582912.f;memcpy(&v,&biased,4);v-=0x4b400000;}else v=(int)roundf(x[base+p*32+j]*inv);exact[j]=v>127?127:v< -127?-127:v;}
            code[p]=*(HVX_Vector*)exact;
        }
        HVX_Vector lo=Q6_Vh_vpack_VwVw_sat(code[1],code[0]),hi=Q6_Vh_vpack_VwVw_sat(code[3],code[2]),packed=Q6_Vb_vpack_VhVh_sat(hi,lo);
        *(HVX_Vector*)(c->quant+n*K+base)=packed;
        if(want_sums){
            /* RMPY first sums four adjacent A8 bytes. Three ordered integer
             * reductions then produce all four exact G32 sums together. */
            HVX_Vector sum=Q6_Vw_vrmpy_VbVb(packed,Q6_Vb_vsplat_R(1));
            for(unsigned sh=4;sh<32;sh*=2)sum=Q6_Vw_vadd_VwVw(sum,Q6_V_vror_VR(sum,sh));
            for(unsigned p=0;p<4;p++)c->input_sums[n*(K/32)+base/32+p]=Q6_R_vextract_VR(sum,p*32);
        }
    }
}
static void quantize_hvx32(q6_hvx*c,const float*restrict x,unsigned K,unsigned n,unsigned first,unsigned last,int want_sums){
    /* Engine input, quantized codes, scales and sums have separate owners.
     * State this so char stores cannot alias inputs or kernel settings. */
    int8_t*restrict quant_out=c->quant+(size_t)n*K;
    float*restrict scale_out=c->scales+(size_t)n*(K/32);
    int16_t*restrict sum_out=c->input_sums+(size_t)n*(K/32);
    const unsigned scale32=c->fast_scale32,round_bits=c->fast_roundbits||scale32>=3;
    const HVX_Vector zero=Q6_V_vzero(),abs_mask=Q6_V_vsplat_R(0x7fffffff);
    for(unsigned chunk=first;chunk<last;chunk+=1024) {
        if(chunk+1024<last){unsigned rem=(last-(chunk+1024))*4;if(rem>4096)rem=4096;Q6_l2fetch_AP((void*)(x+chunk+1024),Q6_P_combine_RR(128,Q6_R_combine_RlRl(128,(rem+127)/128)));}
        unsigned stop=last-chunk<1024?last:chunk+1024,groups=(stop-chunk)/32;
        float maxima[32] __attribute__((aligned(128)))={0},scales[32] __attribute__((aligned(128))),inverses32[32] __attribute__((aligned(128)));
        uint32_t seeds[32] __attribute__((aligned(128)));if(scale32==4)*(HVX_Vector*)seeds=Q6_V_vsplat_R(32752);
        if(scale32==4){
            for(unsigned g=0;g<groups;++g) {
                HVX_Vector m=Q6_V_vand_VV(*(const HVX_UVector*)(x+chunk+g*32),abs_mask);
                for(unsigned sh=4;sh<128;sh<<=1)m=Q6_Vw_vmax_VwVw(m,Q6_V_vror_VR(m,sh));
                uint32_t bits=Q6_R_vextract_VR(m,0);memcpy(maxima+g,&bits,4);seeds[g]=q6_inverse_lut1024[(bits>>13)&1023];
            }
        }else{
            review_maxima(x+chunk,groups,maxima);
        }
        if(scale32==4)q6_ggml_scale32_guarded_fast(maxima,scales,inverses32,seeds);else if(scale32==3)q6_ggml_scale32_guarded_seed(maxima,scales,inverses32);else if(scale32==2)q6_ggml_scale32_fold(maxima,scales,inverses32);else if(scale32)q6_ggml_scale32(maxima,scales,inverses32);
        else for(unsigned g=0;g<groups;++g){float m=maxima[g],d=m/127.f;scales[g]=q6_half_round(d);inverses32[g]=m?127.f/m:0;}

        for(unsigned base=chunk;base<stop;base+=128) {
        HVX_Vector code[4],risk=zero,group_risk[4];float inverses[4];
        if(round_bits) {
            #pragma unroll
            for(unsigned p=0;p<4;p++){
                HVX_Vector input=*(const HVX_UVector*)(x+base+p*32);
                unsigned g=(base-chunk)/32+p;float inv=inverses32[g];inverses[p]=inv;scale_out[base/32+p]=scales[g];
                HVX_Vector normalized=q6_mul(input,q6_splat(inv)),sign=Q6_Vw_vasr_VwR(normalized,31),mag=Q6_V_vand_VV(normalized,abs_mask);
                HVX_Vector one=Q6_V_vsplat_R(1),e=Q6_Vuw_vlsr_VuwR(mag,23);
                HVX_Vector shift=Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(150),e),one),Q6_V_vsplat_R(31));
                HVX_Vector mantissa=Q6_V_vor_VV(Q6_V_vand_VV(mag,Q6_V_vsplat_R(0x7fffff)),Q6_V_vsplat_R(0x800000));
                HVX_Vector whole=Q6_Vw_vasr_VwVw(mantissa,shift),half=Q6_Vw_vasl_VwVw(one,Q6_Vw_vsub_VwVw(shift,one));
                HVX_Vector remainder=Q6_V_vand_VV(mantissa,Q6_Vw_vsub_VwVw(Q6_Vw_vasl_VwVw(one,shift),one));
                HVX_Vector increment=Q6_V_vand_QR(Q6_Q_vcmp_gt_VwVw(remainder,half),1);
                increment=Q6_V_vor_VV(increment,Q6_V_vand_VV(Q6_V_vand_QR(Q6_Q_vcmp_eq_VwVw(remainder,half),-1),Q6_V_vand_VV(whole,one)));
                HVX_Vector rounded=Q6_Vw_vmin_VwVw(Q6_Vw_vadd_VwVw(whole,increment),Q6_V_vsplat_R(127));
                code[p]=Q6_Vw_vsub_VwVw(Q6_V_vxor_VV(rounded,sign),sign);
                HVX_Vector distance=Q6_Vw_vabs_Vw(Q6_Vw_vsub_VwVw(remainder,half));
                HVX_Vector threshold=Q6_Vw_vasl_VwVw(one,Q6_Vw_vmax_VwVw(Q6_Vw_vsub_VwVw(shift,Q6_V_vsplat_R(12)),Q6_V_vzero()));
                group_risk[p]=Q6_V_vand_QR(Q6_Q_not_Q(Q6_Q_vcmp_gt_VwVw(distance,threshold)),-1);
                risk=Q6_V_vor_VV(risk,group_risk[p]);
            }
        }else{
            for(unsigned p=0;p<4;p++){
                HVX_Vector input=*(const HVX_UVector*)(x+base+p*32);
                unsigned g=(base-chunk)/32+p;float inv=inverses32[g];inverses[p]=inv;scale_out[base/32+p]=scales[g];
                HVX_Vector normalized=q6_mul(input,q6_splat(inv)),sign=Q6_Vw_vasr_VwR(normalized,31),mag=Q6_V_vand_VV(normalized,abs_mask);
                HVX_Vector rounded=q6_float_int(q6_add(mag,q6_splat(.5f)));
                rounded=Q6_Vw_vmin_VwVw(rounded,Q6_V_vsplat_R(127));code[p]=Q6_Vw_vsub_VwVw(Q6_V_vxor_VV(rounded,sign),sign);
                HVX_Vector dist=Q6_V_vand_VV(q6_sub(Q6_V_vand_VV(q6_sub(mag,q6_int_float(rounded)),abs_mask),q6_splat(.5f)),abs_mask);
                group_risk[p]=Q6_V_vand_QR(Q6_Q_vcmp_gt_VsfVsf(q6_splat(.0001f),dist),-1);
                risk=Q6_V_vor_VV(risk,group_risk[p]);
            }
        }
        for(unsigned sh=4;sh<128;sh*=2)risk=Q6_V_vor_VV(risk,Q6_V_vror_VR(risk,sh));
        if(Q6_R_vextract_VR(risk,0))for(unsigned p=0;p<4;p++){
            HVX_Vector r=group_risk[p];for(unsigned sh=4;sh<128;sh*=2)r=Q6_V_vor_VV(r,Q6_V_vror_VR(r,sh));if(!Q6_R_vextract_VR(r,0))continue;
            int32_t exact[32] __attribute__((aligned(128))),mask[32] __attribute__((aligned(128)));
            *(HVX_Vector*)exact=code[p];*(HVX_Vector*)mask=group_risk[p];float inv=inverses[p];
            if(scale32>=3){float m=maxima[(base-chunk)/32+p];inv=m?127.f/m:0;}
            for(unsigned j=0;j<32;j++){if(!mask[j])continue;volatile float product=x[base+p*32+j]*inv;float biased=product+12582912.f;int v;memcpy(&v,&biased,4);v-=0x4b400000;exact[j]=v>127?127:v< -127?-127:v;}
            code[p]=*(HVX_Vector*)exact;
        }
        HVX_Vector lo=Q6_Vh_vpack_VwVw_sat(code[1],code[0]),hi=Q6_Vh_vpack_VwVw_sat(code[3],code[2]),packed=Q6_Vb_vpack_VhVh_sat(hi,lo);
        *(HVX_Vector*)(quant_out+base)=packed;
        if(want_sums){
            HVX_Vector sum=Q6_Vw_vrmpy_VbVb(packed,Q6_Vb_vsplat_R(1));
            for(unsigned sh=4;sh<32;sh*=2)sum=Q6_Vw_vadd_VwVw(sum,Q6_V_vror_VR(sum,sh));
            for(unsigned p=0;p<4;p++)sum_out[base/32+p]=Q6_R_vextract_VR(sum,p*32);
        }
    }
    }
}
static void quantize_hvx(q6_hvx*c,const float*x,unsigned K,unsigned n,unsigned first,unsigned last,int want_sums) {
    if(c->quant_batch>1&&(c->fast_scale32||c->fast_roundbits)&&c->ggml_activations)quantize_hvx32(c,x,K,n,first,last,want_sums);
    else quantize_hvx_coalesced(c,x,K,n,first,last,want_sums);
}
static void sums16(q6_hvx*c,unsigned K,unsigned n,unsigned first,unsigned last){
    const int8_t*x=c->quant+n*K;int16_t*s=c->input_sums+n*(K/16);
    for(unsigned b=first;b<last;b+=16){int sum=0;for(unsigned i=0;i<16;i++)sum+=x[b+i];s[b/16]=sum;}
}
typedef struct {q6_hvx*c;worker_synctoken_t*sync;const float*x;size_t xs;unsigned K,group,first,last,main;int error,want_sums;} quant_job;
static void quant_worker(void*arg){
    quant_job*j=arg;q6_hvx*c=j->c;
    if(!j->main&&!c->worker_locked){j->error=qurt_hvx_lock(QURT_HVX_MODE_128B);if(j->error){if(j->sync)worker_pool_synctoken_jobdone(j->sync);return;}c->worker_locked=1;}
    unsigned unit=c->ggml_activations&&j->group==16?256:128,blocks=j->K/unit;
    for(unsigned first=j->first;first<j->last;){
        unsigned n=first/blocks,base=(first%blocks)*unit,end=(n+1)*blocks;
        if(end>j->last)end=j->last;unsigned last=(end-n*blocks)*unit;
        if(c->ggml_activations&&j->group==16)q6_quantize_ggml(j->x+n*j->xs+base,c->quant+n*j->K+base,c->scales+n*(j->K/32)+base/32,last-base,16);
        else quantize_hvx(c,j->x+n*j->xs,j->K,n,base,last,j->want_sums);
        if((c->unsigned_head||c->split_q6)&&j->group==16)sums16(c,j->K,n,base,last);
        first=end;
    }
    if(!j->main&&!c->retain_hvx&&!c->spin_active){qurt_hvx_unlock();c->worker_locked=0;}
    if(j->sync)worker_pool_synctoken_jobdone(j->sync);
}


typedef struct {q6_hvx*ctx;worker_synctoken_t*sync;} unlock_job;
static void unlock_worker(void*arg){unlock_job*j=arg;if(j->ctx->worker_locked){qurt_hvx_unlock();j->ctx->worker_locked=0;}worker_pool_synctoken_jobdone(j->sync);}
static void q6_spin_loop(void*arg){
    q6_hvx*c=(q6_hvx*)arg;q6_spin_state*s=c->spin;
    int err=qurt_hvx_lock(QURT_HVX_MODE_128B);
    s->lock_error=err;
    if(!err)c->worker_locked=1;
    __atomic_store_n(&s->ready,1,__ATOMIC_RELEASE);
    if(err){worker_pool_synctoken_jobdone(&s->joined);return;}
    uint32_t gen=0;
    for(;;){
        while(__atomic_load_n(&s->epoch,__ATOMIC_ACQUIRE)==gen&&!__atomic_load_n(&s->stop,__ATOMIC_ACQUIRE))asm volatile("pause(#64)");
        if(__atomic_load_n(&s->stop,__ATOMIC_ACQUIRE))break;
        gen=__atomic_load_n(&s->epoch,__ATOMIC_ACQUIRE);
        s->function(s->argument);
        __atomic_store_n(&s->done,gen,__ATOMIC_RELEASE);
    }
    qurt_hvx_unlock();c->worker_locked=0;worker_pool_synctoken_jobdone(&s->joined);
}
void q6_spin_begin(q6_hvx*c){
    if(!c||c->spin_active)return;
    if(c->worker_locked)q6_hvx_release_worker(c);
    if(!c->spin){c->spin=calloc(1,sizeof(*c->spin));if(!c->spin)return;}
    q6_spin_state*s=c->spin;memset(s,0,sizeof(*s));
    worker_pool_synctoken_init(&s->joined,1);
    worker_pool_job_t job={q6_spin_loop,c};
    if(!worker_pool_submit(c->pool,job)){
        while(!__atomic_load_n(&s->ready,__ATOMIC_ACQUIRE))asm volatile("pause(#16)");
        if(s->lock_error)worker_pool_synctoken_wait(&s->joined);
        else c->spin_active=1;
    }
}
void q6_spin_end(q6_hvx*c){
    if(!c||!c->spin_active||!c->spin)return;
    q6_spin_state*s=c->spin;__atomic_store_n(&s->stop,1,__ATOMIC_RELEASE);
    worker_pool_synctoken_wait(&s->joined);c->spin_active=0;
}
typedef struct {void(*fn)(void*);void*arg;worker_synctoken_t*sync;} q6_sync_wrap;
static void q6_sync_trampoline(void*p){q6_sync_wrap*w=(q6_sync_wrap*)p;w->fn(w->arg);worker_pool_synctoken_jobdone(w->sync);}
void q6_dispatch2(q6_hvx*c,void(*fn)(void*),void*arg0,void*arg1,unsigned*arg0_main){
    if(c&&c->spin_active&&c->spin&&!c->spin->lock_error){
        q6_spin_state*s=c->spin;s->function=fn;s->argument=arg0;
        uint32_t next=s->epoch+1;__atomic_store_n(&s->epoch,next,__ATOMIC_RELEASE);
        fn(arg1);
        while(__atomic_load_n(&s->done,__ATOMIC_ACQUIRE)!=next)asm volatile("nop");
        return;
    }
    worker_synctoken_t sync;worker_pool_synctoken_init(&sync,2);
    q6_sync_wrap w0={fn,arg0,&sync};
    worker_pool_job_t job={q6_sync_trampoline,&w0};
    if(worker_pool_submit(c->pool,job)){if(arg0_main)*arg0_main=1;fn(arg0);worker_pool_synctoken_jobdone(&sync);}
    fn(arg1);worker_pool_synctoken_jobdone(&sync);worker_pool_synctoken_wait(&sync);
}
int q6_hvx_release_worker(q6_hvx*c){
    if(c->spin_active)q6_spin_end(c);
    if(!c->worker_locked)return 0;worker_synctoken_t sync;worker_pool_synctoken_init(&sync,1);unlock_job data={c,&sync};worker_pool_job_t job={unlock_worker,&data};int e=worker_pool_submit(c->pool,job);if(e)return e;worker_pool_synctoken_wait(&sync);return 0;
}
typedef struct {
    q6_hvx*c;worker_synctoken_t*sync;const uint8_t*source;uint8_t*dest;
    unsigned first,last,main;uint32_t bad;int error;unsigned dense;
} head_pack_job;
static void head_pack_worker(void*arg){
    head_pack_job*j=arg;q6_hvx*c=j->c;
    if(!j->main&&!c->worker_locked){j->error=qurt_hvx_lock(QURT_HVX_MODE_128B);if(j->error){if(j->sync)worker_pool_synctoken_jobdone(j->sync);return;}c->worker_locked=1;}
    HVX_Vector bad=Q6_V_vzero(),mask=Q6_Vb_vsplat_R(15),two=Q6_Vb_vsplat_R(3);
    for(unsigned block=j->first;block<j->last;block++){
        const HVX_Vector*p=(const HVX_Vector*)(j->source+(size_t)block*640);HVX_Vector*dest=(HVX_Vector*)(j->dest+(size_t)block*(j->dense?640:512));HVX_Vector u[4];
        if(!(block%8)&&block+16<j->last)Q6_l2fetch_AP((void*)(p+16*5),Q6_P_combine_RR(128,Q6_R_combine_RlRl(128,40)));
        if(j->dense){
            #pragma unroll
            for(unsigned k=0;k<5;k++){dest[k]=p[k];asm volatile("":::"memory");bad=Q6_V_vor_VV(bad,Q6_V_vxor_VV(dest[k],p[k]));}
            continue;
        }
        #pragma unroll
        for(unsigned k=0;k<4;k++){u[k]=Q6_Vb_vadd_VbVb(p[k],Q6_Vb_vsplat_R(32));bad=Q6_V_vor_VV(bad,Q6_V_vand_VV(u[k],Q6_Vb_vsplat_R(192)));}
        dest[0]=Q6_V_vor_VV(Q6_V_vand_VV(u[0],mask),Q6_Vh_vasl_VhR(Q6_V_vand_VV(u[2],mask),4));
        dest[1]=Q6_V_vor_VV(Q6_V_vand_VV(u[1],mask),Q6_Vh_vasl_VhR(Q6_V_vand_VV(u[3],mask),4));
        HVX_Vector high=Q6_V_vor_VV(Q6_Vub_vlsr_VubR(u[0],4),Q6_Vh_vasl_VhR(Q6_Vub_vlsr_VubR(u[1],4),2));
        high=Q6_V_vor_VV(high,Q6_Vh_vasl_VhR(Q6_Vub_vlsr_VubR(u[2],4),4));high=Q6_V_vor_VV(high,Q6_Vh_vasl_VhR(Q6_Vub_vlsr_VubR(u[3],4),6));
        dest[2]=high;dest[3]=p[4];asm volatile("":::"memory");
        HVX_Vector lo0=dest[0],lo1=dest[1],hi=dest[2];
        #pragma unroll
        for(unsigned k=0;k<4;k++){
            HVX_Vector low=k&1?lo1:lo0;if(k>=2)low=Q6_Vub_vlsr_VubR(low,4);low=Q6_V_vand_VV(low,mask);
            HVX_Vector upper=Q6_Vh_vasl_VhR(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(hi,2*k),two),4);
            bad=Q6_V_vor_VV(bad,Q6_V_vxor_VV(Q6_V_vor_VV(low,upper),u[k]));
        }
        bad=Q6_V_vor_VV(bad,Q6_V_vxor_VV(dest[3],p[4]));
    }
    for(unsigned sh=4;sh<128;sh*=2)bad=Q6_V_vor_VV(bad,Q6_V_vror_VR(bad,sh));j->bad=Q6_R_vextract_VR(bad,0);
    if(!j->main&&!c->retain_hvx&&!c->spin_active){qurt_hvx_unlock();c->worker_locked=0;}
    if(j->sync)worker_pool_synctoken_jobdone(j->sync);
}
static const q6_tensor*prepare_head_cache(q6_hvx*c,const void*m,const q6_tensor*t,size_t limit){
    if(t->type!=8||t->group!=16||!t->reserved[4]||t->rows%32||t->cols%16||
       (strcmp(t->name,"token_embd.weight")&&strcmp(t->name,"output.weight")))return NULL;
    unsigned alignment=c->cache_alignment==1?2048:c->cache_alignment==2?65536:c->cache_alignment==3?2097152:128;
    if(c->head_source){
        if(c->head_source!=t)return NULL;
        if(c->head_cached_dense==!!c->cache_dense&&c->head_cached_alignment==alignment)return c->head_cache_state==1?&c->head_tensor:NULL;
        free(c->head_cache);c->head_cache=NULL;c->head_cache_bytes=0;c->head_cache_state=0;c->head_verified_codes=c->head_verified_scales=0;
    }
    c->head_source=t;c->head_cached_dense=!!c->cache_dense;c->head_cached_alignment=alignment;uint64_t start=HAP_perf_get_time_us();unsigned blocks=(t->rows/32)*(t->cols/16);size_t bytes=(size_t)blocks*(c->cache_dense?640:512);
    if(bytes>limit){c->head_cache_state=2;return NULL;}
    uint8_t*cache=memalign(alignment,bytes+128);if(!cache){c->head_cache_state=2;return NULL;}memset(cache+bytes,0,128);
    head_pack_job jobs[2];
    for(unsigned i=0;i<2;i++)jobs[i]=(head_pack_job){c,NULL,q6_data(m,t),cache,blocks*i/2,blocks*(i+1)/2,i==1,0,0,!!c->cache_dense};
    q6_dispatch2(c,head_pack_worker,jobs,jobs+1,&jobs[0].main);c->head_pack_us+=HAP_perf_get_time_us()-start;
    if(jobs[0].bad||jobs[1].bad||jobs[0].error||jobs[1].error){free(cache);c->head_cache_state=3;return NULL;}
    qurt_mem_cache_clean((qurt_addr_t)cache,bytes,QURT_MEM_CACHE_FLUSH,QURT_MEM_DCACHE);
    c->head_cache=cache;c->head_cache_bytes=bytes;c->head_tensor=*t;c->head_tensor.type=c->cache_dense?8:6;c->head_tensor.data_bytes=bytes;
    uint64_t address=(uintptr_t)cache;c->head_tensor.reserved[0]=address;c->head_tensor.reserved[1]=address>>32;
    c->head_verified_codes=t->rows*t->cols;c->head_verified_scales=t->rows*(t->cols/16);c->head_cache_state=1;
    return &c->head_tensor;
}
void q6_key_mirrors_reset(q6_hvx*c){
    if(!c)return;
    if(c->key_mirrors)for(unsigned i=0;i<Q6_MAX_LAYERS;i++)c->key_mirrors[i].last_position=~0u;
    c->active_mirror=c->mirror_source=NULL;
}
static void ensure_sums32(q6_hvx*c,unsigned K,unsigned batch){
    const HVX_Vector ones=Q6_Vb_vsplat_R(1);
    for(unsigned n=0;n<batch;n++){
        const int8_t*q=c->quant+(size_t)n*K;int16_t*s=c->input_sums+(size_t)n*(K/32);
        for(unsigned b=0;b<K;b+=128){
            HVX_Vector sum=Q6_Vw_vrmpy_VbVb(*(const HVX_Vector*)(q+b),ones);
            for(unsigned sh=4;sh<32;sh*=2)sum=Q6_Vw_vadd_VwVw(sum,Q6_V_vror_VR(sum,sh));
            for(unsigned p=0;p<4;p++)s[b/32+p]=Q6_R_vextract_VR(sum,p*32);
        }
    }
    c->g32_sums_valid=1;
}
static inline uint16_t float_to_hf_exact_shifted(uint32_t bits,unsigned exp_add){
    uint32_t mag=bits&0x7fffffffu;
    if(!mag)return 0u;
    uint32_t e=(mag>>23)+exp_add;
    return (uint16_t)(((bits>>16)&0x8000u)|((e-112u)<<10)|((bits>>13)&0x3ffu));
}
typedef struct {q6_hvx*c;unsigned groups,stride_t,batch,first,last,main;} scales_t_job;
static void scales_t_worker(void*arg){
    scales_t_job*j=(scales_t_job*)arg;
    const float*restrict src=j->c->scales;float*restrict dst=j->c->scales_t;
    const unsigned groups=j->groups,stride=j->stride_t,batch=j->batch;
    const unsigned use_hf=j->c->scales_t_hf_valid;
    const unsigned exp_add=(unsigned)j->c->scales_t_hf_shift;
    uint32_t*restrict hf_dst=j->c->scales_t_hf;
    const unsigned queries=(batch+31u)/32u;
    for(unsigned g=j->first;g<j->last;g++){
        float*d=dst+(size_t)g*stride;
        for(unsigned tok=0;tok<batch;tok++)d[tok]=src[(size_t)tok*groups+g];
        if(use_hf){
            for(unsigned q=0;q<queries;q++){
                unsigned base_tok=q*32u;
                for(unsigned blk=0;blk<4u;blk++){
                    unsigned t0=base_tok+blk*8u;
                    if(t0>=batch)break;
                    uint32_t*hd=hf_dst+(((size_t)(q*4u+blk)*groups+g)*4u);
                    for(unsigned Q=0;Q<4u;Q++){
                        unsigned idx0=t0+Q*2u,idx1=idx0+1u;
                        uint32_t b0=0u,b1=0u;
                        if(idx0<batch)memcpy(&b0,d+idx0,4);
                        if(idx1<batch)memcpy(&b1,d+idx1,4);
                        uint16_t h0=idx0<batch?float_to_hf_exact_shifted(b0,exp_add):0u;
                        uint16_t h1=idx1<batch?float_to_hf_exact_shifted(b1,exp_add):0u;
                        hd[Q]=((uint32_t)h1<<16)|(uint32_t)h0;
                    }
                }
            }
        }
    }
}
static void ensure_scales_t(q6_hvx*c,unsigned K,unsigned batch){
    if(!c->scales_t)return;
    if(c->scales_t_input==c->previous_input&&c->scales_t_cols==K&&c->scales_t_batch==batch)return;
    const unsigned groups=K/32,stride=(batch+31)&~31u;
    c->scales_t_stride=stride;
    c->scales_t_hf_valid=0;c->scales_t_hf_shift=0;
    if(c->ggml_activations&&c->scales_t_hf&&batch<=256u){
        const uint32_t*restrict sb=(const uint32_t*)c->scales;
        const size_t total=(size_t)batch*groups;
        const HVX_Vector v_zero=Q6_V_vzero(),v_absm=Q6_V_vsplat_R(0x7fffffff),v_mlow=Q6_V_vsplat_R(0x1fff);
        HVX_Vector v_nh=v_zero,v_min=v_absm,v_max=v_zero;
        size_t i=0;
        for(;i+32u<=total;i+=32u){
            HVX_Vector v=*(const HVX_UVector*)(sb+i);
            v_nh=Q6_V_vor_VV(v_nh,Q6_V_vand_VV(v,v_mlow));
            HVX_Vector mag=Q6_V_vand_VV(v,v_absm);
            v_max=Q6_Vw_vmax_VwVw(v_max,mag);
            v_min=Q6_Vw_vmin_VwVw(v_min,Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(mag,v_zero),v_absm,mag));
        }
        for(unsigned sh=4;sh<128;sh<<=1){
            v_nh=Q6_V_vor_VV(v_nh,Q6_V_vror_VR(v_nh,sh));
            v_max=Q6_Vw_vmax_VwVw(v_max,Q6_V_vror_VR(v_max,sh));
            v_min=Q6_Vw_vmin_VwVw(v_min,Q6_V_vror_VR(v_min,sh));
        }
        uint32_t nonhalf=(uint32_t)Q6_R_vextract_VR(v_nh,0);
        uint32_t min_mag=(uint32_t)Q6_R_vextract_VR(v_min,0);
        uint32_t max_mag=(uint32_t)Q6_R_vextract_VR(v_max,0);
        for(;i<total;i++){
            uint32_t u=sb[i];nonhalf|=(u&0x1fffu);
            uint32_t mag=u&0x7fffffffu;
            if(mag){if(mag<min_mag)min_mag=mag;if(mag>max_mag)max_mag=mag;}
        }
        if(!nonhalf){
            if(!max_mag){c->scales_t_hf_valid=1;c->scales_t_hf_shift=0;}
            else{
                int min_e=(int)(min_mag>>23)-127,max_e=(int)(max_mag>>23)-127;
                int shift=min_e<-14?(-14-min_e):0;
                if(shift<=10&&min_e+shift>=-14&&max_e+shift<=15){
                    c->scales_t_hf_valid=1;c->scales_t_hf_shift=shift;
                }
            }
        }
    }
    scales_t_job jobs[2]={
        {c,groups,stride,batch,0,groups/2,0},
        {c,groups,stride,batch,groups/2,groups,1}
    };
    q6_dispatch2(c,scales_t_worker,jobs,jobs+1,&jobs[0].main);
    c->scales_t_input=c->previous_input;c->scales_t_cols=K;c->scales_t_batch=batch;
}
int q6_hvx_matmul(void*context,const void*m,const q6_tensor*t,const float*x,size_t xs,float*y,size_t ys,unsigned batch){
    q6_hvx*c=context;if(t->type==0)return -20;
    if(q6_q4_flush_pending(t)||(q6_is_compact_q4(t)&&(c->fullk_probe||c->fullk_runtime||c->a16_runtime))){
        int restore=q6_restore_q4(m,t);if(restore)return restore;
    }
    c->quant_batch=batch;
    uint64_t start=HAP_perf_get_time_us();
    c->a16_last_input=NULL;
    if(c->a16_runtime&&!c->disable_hmx&&batch>=16&&t->type==4&&t->group==32&&(t->rows>=7680||t->cols>=7680)){
        unsigned saved_active=c->prefill_active;c->prefill_active=1;c->a16_input=x;c->a16_input_stride=xs;c->fullk_probe=28;
        int status=q6_fullk16_matmul(c,m,t,y,ys,batch);c->fullk_probe=0;c->a16_input=NULL;c->prefill_active=saved_active;
        c->quant_valid=c->hmx_a_valid=0;
        if(!status){c->a16_calls++;c->a16_last_input=x;c->a16_last_stride=xs;c->matmul_us+=HAP_perf_get_time_us()-start;return 0;}
        if(status!=-100&&status!=-104&&status!=-105&&status!=-106)return status;c->a16_fallbacks++;
    }
    const int g32_row_ok=t->rows>=128||(t->rows==16&&t->group==32&&t->cols%32==0&&t->data_bytes==(size_t)(t->cols/32)*q6_block_stride(t));
    const int use_hmx=!c->disable_hmx&&batch>=16&&t->type==4&&g32_row_ok&&((!c->hmx_legacy&&c->scratch&&t->reserved[4]&&t->group==32&&t->cols%32==0&&(t->rows%32==0||t->rows==16))||c->hmx_legacy);
    const int want_sums=t->type==4&&!use_hmx&&!c->fullk_probe&&!(c->fullk_runtime&&c->prefill_active&&batch>=16);
    if(!c->quant_valid||c->previous_input!=x||c->previous_cols!=t->cols||c->previous_batch!=batch||c->previous_stride!=xs||c->previous_group!=t->group){
        c->hmx_a_valid=0;
        if(batch*t->cols>c->quant_capacity)return -21;
        uint64_t qstart=HAP_perf_get_time_us();
        if(c->parallel_quant&&batch*t->cols>=2048&&t->cols%256==0){
            unsigned unit=c->ggml_activations&&t->group==16?256:128,blocks=batch*(t->cols/unit);
            quant_job jobs[2];
            for(unsigned i=0;i<2;i++)jobs[i]=(quant_job){c,NULL,x,xs,t->cols,t->group,blocks*i/2,blocks*(i+1)/2,i==1,0,want_sums};
            q6_dispatch2(c,quant_worker,jobs,jobs+1,&jobs[0].main);
            if(jobs[0].error||jobs[1].error)return jobs[0].error?jobs[0].error:jobs[1].error;
        }else for(unsigned n=0;n<batch;n++){if(c->ggml_activations&&t->group==16)q6_quantize_ggml(x+n*xs,c->quant+n*t->cols,c->scales+n*(t->cols/32),t->cols,16);else quantize_hvx(c,x+n*xs,t->cols,n,0,t->cols,want_sums);if((c->unsigned_head||c->split_q6)&&t->group==16)sums16(c,t->cols,n,0,t->cols);}
        c->quant_us+=HAP_perf_get_time_us()-qstart;
        c->previous_input=x;c->previous_cols=t->cols;c->previous_batch=batch;c->previous_stride=xs;c->previous_group=t->group;c->quant_valid=1;c->g32_sums_valid=want_sums;c->scales_t_input=NULL;
    }
    if(c->fullk_probe){int status=c->fullk_probe>=3?q6_fullk16_matmul(c,m,t,y,ys,batch):q6_fullk_matmul(c,m,t,y,ys,batch);if(status!=-100){c->matmul_us+=HAP_perf_get_time_us()-start;return status;}}
    /* Only the three large FFN projections share this bounded cache.
     * Decode and other projections retain the established kernel path. */
    if(!c->a16_runtime&&c->fullk_runtime&&c->prefill_active&&batch>=16&&t->type==4&&t->group==32&&(t->rows>=7680||t->cols>=7680)){
        c->fullk_probe=c->fullk_parallel_w_runtime?28:c->fullk_prefix_runtime?27:c->fullk_ring_runtime==32?26:c->fullk_ring_runtime==16?25:c->fullk_ring_runtime==8?24:c->fullk_pipeline_runtime?23:c->fullk_long_runtime?22:c->fullk_wide_runtime?21:13;int status=q6_fullk16_matmul(c,m,t,y,ys,batch);c->fullk_probe=0;
        if(!status){
            c->fullk_calls++;
            if(c->fullk_verify){
                c->fullk_bad=q6_fullk_reference(c,m,t,y,batch);c->fullk_bad_tensor=t-q6_tensors(m);
                if(c->fullk_bad&&(!c->fullk_wide_runtime||c->fullk_reference_relative_l2>3e-6f||c->fullk_reference_max_abs>.001f))return -122;
            }
            c->matmul_us+=HAP_perf_get_time_us()-start;return 0;
        }
        /* These are pre-execution format/precision/allocation refusals;
         * the exact source tensor and output have not been modified. */
        if(status!=-100&&status!=-104&&status!=-105&&status!=-106)return status;
        c->fullk_fallbacks++;
    }
    if(!c->disable_hmx&&batch>=16&&t->type==4&&g32_row_ok){
        if(c->g32_scale_panel&&t->group==32&&t->cols%32==0&&(t->rows%32==0||t->rows==16)&&!c->hmx_legacy)ensure_scales_t(c,t->cols,batch);
        if(c->last_hmx_x!=x||c->last_hmx_batch!=batch||c->last_hmx_cols!=t->cols||c->last_hmx_type!=t->type)c->hmx_a_valid=0;
        int status=q6_hmx_matmul(c,m,t,y,ys,batch);if(status==0){if(q6_is_compact_q4(t))c->compact_hmx_calls++;c->last_hmx_x=x;c->last_hmx_batch=batch;c->last_hmx_cols=t->cols;c->last_hmx_type=t->type;c->matmul_us+=HAP_perf_get_time_us()-start;return 0;}if(status!=-100)return status;
    }
    if(t->type==4&&!c->g32_sums_valid)ensure_sums32(c,t->cols,batch);
    const q6_tensor*effective=t;
    if(c->cache_head){const q6_tensor*packed=prepare_head_cache(c,m,t,SIZE_MAX);if(packed)effective=packed;}
    q6_dot_job jobs[2];unsigned nt=(t->rows+31)/32;
    unsigned interleave_tiles=c->head_interleave&&c->split_q6&&effective->type==6&&effective->reserved[4]&&effective->rows>=128;
    for(unsigned i=0;i<2;i++)jobs[i]=(q6_dot_job){c,NULL,m,effective,y,ys,batch,interleave_tiles?i:nt*i/2,interleave_tiles?nt:nt*(i+1)/2,i==1,0};
    q6_dispatch2(c,q6_dot_worker,jobs,jobs+1,&jobs[0].main);
    if(q6_is_compact_q4(effective)&&!jobs[0].error&&!jobs[1].error)c->compact_gemv_calls++;
    c->hvx_dots+=(uint64_t)batch*t->rows*t->cols/4;c->matmul_us+=HAP_perf_get_time_us()-start;return jobs[0].error?jobs[0].error:jobs[1].error;
}
static void rms(void*context,float*y,const float*x,const float*w,unsigned n,float eps){
    q6_hvx*c=context;c->quant_valid=0;HVX_Vector sum=Q6_Vqf32_vadd_VsfVsf(Q6_V_vzero(),Q6_V_vzero());
    for(unsigned i=0;i<n;i+=32){HVX_Vector v=*(const HVX_UVector*)(x+i);sum=Q6_Vqf32_vadd_Vqf32Vqf32(sum,Q6_Vqf32_vmpy_VsfVsf(v,v));}
    HVX_Vector factor=q6_splat(1/sqrtf(q6_reduce(sum)/n+eps));for(unsigned i=0;i<n;i+=32)*(HVX_UVector*)(y+i)=q6_mul(q6_mul(*(const HVX_UVector*)(x+i),factor),*(const HVX_UVector*)(w+i));
}
typedef struct {q6_hvx*c;worker_synctoken_t*sync;float*y;const float*a,*b;unsigned first,last,main;int error;} silu_job;
/* Interleave independent FFN elements to cover the latency of each rounded
 * reciprocal iteration. Keep the same exponent and the original 16 steps. */
static inline void silu_four_vectors(float *y, const float *a, const float *b) {
    const HVX_Vector one = q6_splat(1.0f), two_thirds = q6_splat(2.0f / 3);
    HVX_Vector x[4], exponential[4], ratio[4], inverse[4];
    #pragma unroll
    for (unsigned v = 0; v < 4; v++) {
        x[v] = *(const HVX_Vector *)(a + 32 * v);
        HVX_Vector negative = Q6_V_vor_VV(x[v], Q6_V_vsplat_R(0x80000000u));
        exponential[v] = q6_exp_negative(negative);
        ratio[v] = q6_mul(q6_sub(q6_splat(.5f), exponential[v]), two_thirds);
        inverse[v] = one;
    }
    for (unsigned step = 0; step < 16; step++) {
        #pragma unroll
        for (unsigned v = 0; v < 4; v++)
            inverse[v] = q6_add(one, q6_mul(ratio[v], inverse[v]));
    }
    #pragma unroll
    for (unsigned v = 0; v < 4; v++) {
        HVX_Vector positive = q6_mul(two_thirds, inverse[v]);
        HVX_Vector sigmoid = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(Q6_V_vzero(), x[v]),
                                            q6_mul(exponential[v], positive), positive);
        *(HVX_Vector *)(y + 32 * v) = q6_mul(q6_mul(x[v], sigmoid),
                                               *(const HVX_Vector *)(b + 32 * v));
    }
}
static void silu_range(silu_job*j){
    unsigned i=j->first;
    for(;i+128<=j->last;i+=128){
        if(!((i-j->first)&511u)&&i+256u<j->last){
            Q6_l2fetch_AP((void*)(j->a+i+256u),Q6_P_combine_RR(128,Q6_R_combine_RlRl(128,8)));
            Q6_l2fetch_AP((void*)(j->b+i+256u),Q6_P_combine_RR(128,Q6_R_combine_RlRl(128,8)));
        }
        silu_four_vectors(j->y+i, j->a+i, j->b+i);
    }
    if(i<j->last){
        HVX_Vector x=*(const HVX_Vector*)(j->a+i),z=*(const HVX_Vector*)(j->a+i+32);
        HVX_Vector sx=q6_sigmoid(x),sz=q6_sigmoid(z);
        *(HVX_Vector*)(j->y+i)=q6_mul(q6_mul(x,sx),*(const HVX_Vector*)(j->b+i));
        *(HVX_Vector*)(j->y+i+32)=q6_mul(q6_mul(z,sz),*(const HVX_Vector*)(j->b+i+32));
    }
}
static void silu_worker(void*arg){
    silu_job*j=arg;q6_hvx*c=j->c;
    if(!j->main&&!c->worker_locked){j->error=qurt_hvx_lock(QURT_HVX_MODE_128B);if(j->error){if(j->sync)worker_pool_synctoken_jobdone(j->sync);return;}c->worker_locked=1;}
    silu_range(j);
    if(!j->main&&!c->retain_hvx&&!c->spin_active){qurt_hvx_unlock();c->worker_locked=0;}
    if(j->sync)worker_pool_synctoken_jobdone(j->sync);
}
static void binary(void*context,float*y,const float*a,const float*b,unsigned n,unsigned op){
    uint64_t stamp=HAP_perf_get_time_us();
    q6_hvx*c=context;c->quant_valid=0;
    if(c->paired_silu&&op==2&&n>=128&&n%64==0&&!(((uintptr_t)y|(uintptr_t)a|(uintptr_t)b)&127)){
        silu_job jobs[2];unsigned pairs=n/64;
        for(unsigned i=0;i<2;i++)jobs[i]=(silu_job){c,NULL,y,a,b,pairs*i/2*64,pairs*(i+1)/2*64,i==1,0};
        q6_dispatch2(c,silu_worker,jobs,jobs+1,&jobs[0].main);
        if(jobs[0].error)silu_range(jobs); /* Same DSP, main HVX already locked. */
    }else for(unsigned i=0;i<n;i+=32){HVX_Vector x=*(const HVX_UVector*)(a+i),z=*(const HVX_UVector*)(b+i);*(HVX_UVector*)(y+i)=op==0?q6_add(x,z):op==1?q6_mul(x,z):q6_mul(q6_mul(x,q6_sigmoid(x)),z);}
    ((q6_hvx*)context)->aux_us+=HAP_perf_get_time_us()-stamp;
}
static void conv(void*context,float*y,float*s,const float*w,const float*x,unsigned H,unsigned L){
    ((q6_hvx*)context)->quant_valid=0;
    for(unsigned j=0;j<H;j+=32){HVX_Vector bx=q6_mul(*(const HVX_UVector*)(x+j),*(const HVX_UVector*)(x+2*H+j)),sum=Q6_V_vzero();
        for(unsigned k=0;k<L-1;k++)sum=q6_add(sum,q6_mul(*(const HVX_Vector*)(s+k*H+j),*(const HVX_UVector*)(w+k*H+j)));
        sum=q6_add(sum,q6_mul(bx,*(const HVX_UVector*)(w+(L-1)*H+j)));*(HVX_UVector*)(y+j)=q6_mul(sum,*(const HVX_UVector*)(x+H+j));
        for(unsigned k=0;k<L-2;k++)*(HVX_Vector*)(s+k*H+j)=*(const HVX_Vector*)(s+(k+1)*H+j);*(HVX_Vector*)(s+(L-2)*H+j)=bx;
    }
}
static void attention(void*context,float*out,const float*q,const float*k,const float*v,unsigned D,unsigned first,unsigned count,unsigned cap){
    q6_hvx*c=context;uint64_t start=HAP_perf_get_time_us();float*s=c->scores;float maximum=-INFINITY,scale=1/sqrtf((float)D);first%=cap;
    for(unsigned i=0;i<count;i++){unsigned p=first+i;if(p>=cap)p-=cap;HVX_Vector dot=Q6_V_vzero();
        for(unsigned j=0;j<D;j+=32)dot=Q6_Vqf32_vadd_Vqf32Vqf32(dot,Q6_Vqf32_vmpy_VsfVsf(*(const HVX_UVector*)(q+j),*(const HVX_UVector*)(k+p*D+j)));
        s[i]=q6_reduce(dot)*scale;if(s[i]>maximum)maximum=s[i];}
    float sum=0;for(unsigned i=0;i<count;i++){s[i]=expf(s[i]-maximum);sum+=s[i];}float inverse=1/sum;
    for(unsigned j=0;j<D;j+=32){HVX_Vector val=Q6_V_vzero();for(unsigned i=0;i<count;i++){float prob=s[i]*inverse;if(prob<1e-10f)continue;unsigned p=first+i;if(p>=cap)p-=cap;val=Q6_Vqf32_vadd_Vqf32Vqf32(val,Q6_Vqf32_vmpy_VsfVsf(q6_splat(prob),*(const HVX_UVector*)(v+p*D+j)));}*(HVX_UVector*)(out+j)=Q6_Vsf_equals_Vqf32(val);}
    c->attention_us+=HAP_perf_get_time_us()-start;
}
static unsigned argmax(void*context,const float*x,unsigned n){
    (void)context;int32_t ids[32] __attribute__((aligned(128)));for(unsigned i=0;i<32;i++)ids[i]=i;
    HVX_Vector lanes=*(HVX_Vector*)ids,index=lanes,val=*(const HVX_UVector*)x;
    for(unsigned i=32;i<n;i+=32){HVX_Vector next=*(const HVX_UVector*)(x+i);HVX_VectorPred p=Q6_Q_vcmp_gt_VsfVsf(next,val);val=Q6_V_vmux_QVV(p,next,val);index=Q6_V_vmux_QVV(p,Q6_Vw_vadd_VwVw(lanes,Q6_V_vsplat_R(i)),index);}
    for(unsigned s=4;s<128;s*=2){HVX_Vector other=Q6_V_vror_VR(val,s),oi=Q6_V_vror_VR(index,s);HVX_VectorPred p=Q6_Q_vcmp_gt_VsfVsf(other,val),eq=Q6_Q_vcmp_eq_VwVw(other,val);index=Q6_V_vmux_QVV(p,oi,Q6_V_vmux_QVV(eq,Q6_Vw_vmin_VwVw(index,oi),index));val=Q6_V_vmux_QVV(p,other,val);}return Q6_R_vextract_VR(index,0);
}
static void rope_hvx(void*ctx,float*x,const float*cs,const float*sn,unsigned angles,unsigned D){
    ((q6_hvx*)ctx)->quant_valid=0;for(unsigned j=0;j<angles;j+=32){HVX_Vector a=*(HVX_UVector*)(x+j),b=*(HVX_UVector*)(x+j+D/2),c=*(const HVX_UVector*)(cs+j),s=*(const HVX_UVector*)(sn+j);
        *(HVX_UVector*)(x+j)=q6_sub(q6_mul(a,c),q6_mul(b,s));*(HVX_UVector*)(x+j+D/2)=q6_add(q6_mul(a,s),q6_mul(b,c));}
}
static void kv_store(void*ctx,float*y,const float*x,unsigned n){
    if(!((q6_hvx*)ctx)->kv_f16){memcpy(y,x,n*4);return;}
    unsigned i=0;
    for(;i+32<=n;i+=32){
        HVX_Vector v=*(const HVX_UVector*)(x+i),a=Q6_V_vand_VV(v,Q6_V_vsplat_R(0x7fffffff));
        HVX_Vector odd=Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(v,13),Q6_V_vsplat_R(1));
        HVX_Vector r=Q6_V_vand_VV(Q6_Vw_vadd_VwVw(v,Q6_Vw_vadd_VwVw(Q6_V_vsplat_R(4095),odd)),Q6_V_vsplat_R(0xffffe000u));
        HVX_Vector risk=Q6_V_vor_VV(Q6_V_vand_QR(Q6_Q_vcmp_gt_VuwVuw(Q6_V_vsplat_R(0x38800000),a),-1),Q6_V_vand_QR(Q6_Q_vcmp_gt_VuwVuw(a,Q6_V_vsplat_R(0x477fefff)),-1));
        for(unsigned sh=4;sh<128;sh*=2)risk=Q6_V_vor_VV(risk,Q6_V_vror_VR(risk,sh));
        if(Q6_R_vextract_VR(risk,0)){for(unsigned j=0;j<32;j++)y[i+j]=q6_half_round(x[i+j]);}
        else *(HVX_UVector*)(y+i)=r;
    }
    for(;i<n;i++)y[i]=q6_half_round(x[i]);
}
typedef struct {q6_hvx*ctx;worker_synctoken_t*sync;float*out;const float*q,*k,*v,*gates;unsigned D,heads,kv_heads,first,count,cap,start,end,main;int error;uint64_t qk_us,softmax_us,pv_us;} attention_job;
typedef struct {HVX_Vector a,b,c,d;} qk_four_vectors;
static inline __attribute__((always_inline)) qk_four_vectors qk_leaf32(const float*q,const float*keys,unsigned dim){
    qk_four_vectors x={Q6_V_vzero(),Q6_V_vzero(),Q6_V_vzero(),Q6_V_vzero()};
    #pragma unroll
    for(unsigned part=0;part<4;part++){
        unsigned j=dim+part*32;HVX_Vector k=*(const HVX_Vector*)(keys+j*32);
        x.a=Q6_Vqf32_vadd_Vqf32Vqf32(x.a,Q6_Vqf32_vmpy_VsfVsf(q6_splat(q[j]),k));
        x.b=Q6_Vqf32_vadd_Vqf32Vqf32(x.b,Q6_Vqf32_vmpy_VsfVsf(q6_splat(q[128+j]),k));
        x.c=Q6_Vqf32_vadd_Vqf32Vqf32(x.c,Q6_Vqf32_vmpy_VsfVsf(q6_splat(q[256+j]),k));
        x.d=Q6_Vqf32_vadd_Vqf32Vqf32(x.d,Q6_Vqf32_vmpy_VsfVsf(q6_splat(q[384+j]),k));
    }
    return x;
}
static inline __attribute__((always_inline)) qk_four_vectors qk_leaf32_hf(const float*q,const uint16_t*keys_hf,unsigned dim){
    qk_four_vectors x={Q6_V_vzero(),Q6_V_vzero(),Q6_V_vzero(),Q6_V_vzero()};
    const HVX_Vector*kv=(const HVX_Vector*)(keys_hf+(size_t)dim*128u);
    const HVX_Vector v_ffff=Q6_V_vsplat_R(0xffff);
    HVX_Vector v01=kv[0],v23=kv[1];
    HVX_Vector kvec[4]={
        q6_unpack_u16_f32(Q6_V_vand_VV(v01,v_ffff)),
        q6_unpack_u16_f32(Q6_Vuw_vlsr_VuwR(v01,16)),
        q6_unpack_u16_f32(Q6_V_vand_VV(v23,v_ffff)),
        q6_unpack_u16_f32(Q6_Vuw_vlsr_VuwR(v23,16))
    };
    #pragma unroll
    for(unsigned part=0;part<4;part++){
        unsigned j=dim+part*32u;HVX_Vector k=kvec[part];
        x.a=Q6_Vqf32_vadd_Vqf32Vqf32(x.a,Q6_Vqf32_vmpy_VsfVsf(q6_splat(q[j]),k));
        x.b=Q6_Vqf32_vadd_Vqf32Vqf32(x.b,Q6_Vqf32_vmpy_VsfVsf(q6_splat(q[128+j]),k));
        x.c=Q6_Vqf32_vadd_Vqf32Vqf32(x.c,Q6_Vqf32_vmpy_VsfVsf(q6_splat(q[256+j]),k));
        x.d=Q6_Vqf32_vadd_Vqf32Vqf32(x.d,Q6_Vqf32_vmpy_VsfVsf(q6_splat(q[384+j]),k));
    }
    return x;
}
static inline __attribute__((always_inline)) qk_four_vectors qk_merge(qk_four_vectors a,qk_four_vectors b){
    qk_four_vectors x={Q6_Vqf32_vadd_Vqf32Vqf32(a.a,b.a),Q6_Vqf32_vadd_Vqf32Vqf32(a.b,b.b),Q6_Vqf32_vadd_Vqf32Vqf32(a.c,b.c),Q6_Vqf32_vadd_Vqf32Vqf32(a.d,b.d)};return x;
}
#define QK_REDUCER(N,HALF) static inline __attribute__((always_inline)) qk_four_vectors qk_tree##N(const float*q,const float*k,unsigned d){qk_four_vectors a=qk_tree##HALF(q,k,d),b=qk_tree##HALF(q,k,d+HALF);return qk_merge(a,b);}
#define qk_tree1 qk_leaf32
QK_REDUCER(2,1) QK_REDUCER(4,2)
#undef QK_REDUCER
#undef qk_tree1
static __attribute__((noinline)) qk_four_vectors qk_tree8(const float*q,const float*k,unsigned d){qk_four_vectors a=qk_tree4(q,k,d),b=qk_tree4(q,k,d+4);return qk_merge(a,b);}
static inline __attribute__((always_inline)) qk_four_vectors qk_tree32(const float*q,const float*k,unsigned d){qk_four_vectors a=qk_tree8(q,k,d),b=qk_tree8(q,k,d+8),c=qk_tree8(q,k,d+16),e=qk_tree8(q,k,d+24);return qk_merge(qk_merge(a,b),qk_merge(c,e));}
#define QK_REDUCER_HF(N,HALF) static inline __attribute__((always_inline)) qk_four_vectors qk_tree_hf##N(const float*q,const uint16_t*k,unsigned d){qk_four_vectors a=qk_tree_hf##HALF(q,k,d),b=qk_tree_hf##HALF(q,k,d+HALF);return qk_merge(a,b);}
#define qk_tree_hf1 qk_leaf32_hf
QK_REDUCER_HF(2,1) QK_REDUCER_HF(4,2)
#undef QK_REDUCER_HF
#undef qk_tree_hf1
static __attribute__((noinline)) qk_four_vectors qk_tree_hf8(const float*q,const uint16_t*k,unsigned d){qk_four_vectors a=qk_tree_hf4(q,k,d),b=qk_tree_hf4(q,k,d+4);return qk_merge(a,b);}
static inline __attribute__((always_inline)) qk_four_vectors qk_tree_hf32(const float*q,const uint16_t*k,unsigned d){qk_four_vectors a=qk_tree_hf8(q,k,d),b=qk_tree_hf8(q,k,d+8),c=qk_tree_hf8(q,k,d+16),e=qk_tree_hf8(q,k,d+24);return qk_merge(qk_merge(a,b),qk_merge(c,e));}
static __attribute__((noinline)) void attention_qk_transposed_core(float*scores,const float*q,const float*mirror,float*maximum,unsigned first,unsigned count,unsigned cap,unsigned stride,unsigned padded,unsigned prefetch){
    /* Vector lanes are positions. The four partials for each dimension and
     * the exact32-dimension reduction tree match q6_reduce bit-for-bit. */
    const float scale=1/sqrtf(128.0f);
    unsigned done=0,pos=first%cap;
    while(done<count){
        unsigned lane=pos%32,block=pos/32,take=32-lane;if(take>count-done)take=count-done;if(take>cap-pos)take=cap-pos;
        const float*keys=mirror+(size_t)block*4096;
        if(prefetch&&(block+2)*32<padded)Q6_l2fetch_AP((void*)(keys+8192),Q6_P_combine_RR(128,Q6_R_combine_RlRl(128,128)));
        qk_four_vectors x=qk_tree32(q,keys,0);
        float values[4][32] __attribute__((aligned(128)));
        *(HVX_Vector*)values[0]=Q6_Vsf_equals_Vqf32(x.a);*(HVX_Vector*)values[1]=Q6_Vsf_equals_Vqf32(x.b);
        *(HVX_Vector*)values[2]=Q6_Vsf_equals_Vqf32(x.c);*(HVX_Vector*)values[3]=Q6_Vsf_equals_Vqf32(x.d);
        for(unsigned i=0;i<take;i++)for(unsigned h=0;h<4;h++){float z=values[h][lane+i]*scale;scores[h*stride+done+i]=z;if(z>maximum[h])maximum[h]=z;}
        done+=take;pos+=take;if(pos==cap)pos=0;
    }
}
/* Every output row is disjoint from the caller's four scalar maxima.
 * Retain each maximum across this tile's ordered scalar IEEE operations. */
static inline __attribute__((always_inline)) void qk_post_hf_scores(
    float *scores,unsigned stride,float *maximum,const float values[4][32],
    unsigned lane,unsigned take,float scale){
    float max0=maximum[0],max1=maximum[1],max2=maximum[2],max3=maximum[3];
    float *row0=scores,*row1=scores+stride,*row2=row1+stride,*row3=row2+stride;
    for(unsigned i=0;i<take;i++){
        float z0=values[0][lane+i]*scale,z1=values[1][lane+i]*scale;
        float z2=values[2][lane+i]*scale,z3=values[3][lane+i]*scale;
        row0[i]=z0;row1[i]=z1;row2[i]=z2;row3[i]=z3;
        if(z0>max0)max0=z0;
        if(z1>max1)max1=z1;
        if(z2>max2)max2=z2;
        if(z3>max3)max3=z3;
    }
    maximum[0]=max0;maximum[1]=max1;maximum[2]=max2;maximum[3]=max3;
}

static __attribute__((noinline)) void attention_qk_transposed_core_hf(float*scores,const float*q,const uint16_t*mirror,float*maximum,unsigned first,unsigned count,unsigned cap,unsigned stride,unsigned padded,unsigned prefetch){
    const float scale=1/sqrtf(128.0f);
    unsigned done=0,pos=first%cap;
    while(done<count){
        unsigned lane=pos%32,block=pos/32,take=32-lane;if(take>count-done)take=count-done;if(take>cap-pos)take=cap-pos;
        const uint16_t*keys=mirror+(size_t)block*4096;
        if(prefetch&&(block+2)*32<padded)Q6_l2fetch_AP((void*)(keys+8192),Q6_P_combine_RR(128,Q6_R_combine_RlRl(128,64)));
        qk_four_vectors x=qk_tree_hf32(q,keys,0);
        float values[4][32] __attribute__((aligned(128)));
        *(HVX_Vector*)values[0]=Q6_Vsf_equals_Vqf32(x.a);*(HVX_Vector*)values[1]=Q6_Vsf_equals_Vqf32(x.b);
        *(HVX_Vector*)values[2]=Q6_Vsf_equals_Vqf32(x.c);*(HVX_Vector*)values[3]=Q6_Vsf_equals_Vqf32(x.d);
        qk_post_hf_scores(scores+done,stride,maximum,values,lane,take,scale);
        done+=take;pos+=take;if(pos==cap)pos=0;
    }
}
static __attribute__((noinline)) void attention_qk_transposed(q6_hvx*c,float*scores,const float*q,const void*mirror,float*maximum,unsigned first,unsigned count,unsigned cap){
    if(c->mirror_is_hf)attention_qk_transposed_core_hf(scores,q,(const uint16_t*)mirror,maximum,first,count,cap,c->score_capacity+32,c->mirror_padded,c->attention_prefetch);
    else attention_qk_transposed_core(scores,q,(const float*)mirror,maximum,first,count,cap,c->score_capacity+32,c->mirror_padded,c->attention_prefetch);
}
void q6_key_mirrors_clear(q6_hvx*c){if(c->key_mirrors){for(unsigned i=0;i<Q6_MAX_LAYERS;i++)free(c->key_mirrors[i].data);free(c->key_mirrors);c->key_mirrors=NULL;}c->key_mirror_bytes=0;c->active_mirror=c->mirror_source=NULL;c->mirror_padded=0;c->mirror_is_hf=0;}
static const void*prepare_key_mirror(q6_hvx*c,const float*k,unsigned kv_heads,unsigned first,unsigned count,unsigned cap){
    if(!c->key_mirrors)c->key_mirrors=q6_alloc(Q6_MAX_LAYERS*sizeof(q6_key_mirror));
    if(!c->key_mirrors)return NULL;
    unsigned want_hf=!!c->kv_f16;
    if(want_hf&&count>0){
        const uint32_t*kb=(const uint32_t*)(k+((size_t)(first%cap))*128u);
        for(unsigned j=0;j<32u;j++)if(kb[j]&0x1fffu){want_hf=0;break;}
    }
    q6_key_mirror*entry=NULL;
    for(unsigned i=0;i<Q6_MAX_LAYERS;i++)if(c->key_mirrors[i].source==k){entry=c->key_mirrors+i;break;}
    if(!entry)for(unsigned i=0;i<Q6_MAX_LAYERS;i++)if(!c->key_mirrors[i].source){entry=c->key_mirrors+i;break;}
    if(!entry)return NULL;
    unsigned fresh=!entry->source||entry->cap!=cap||entry->heads!=kv_heads||entry->is_hf!=want_hf;
    if(fresh){
        if(entry->data)c->key_mirror_bytes-=(size_t)entry->padded*128*entry->heads*(entry->is_hf?2u:4u);
        free(entry->data);memset(entry,0,sizeof(*entry));entry->source=k;entry->cap=cap;entry->heads=kv_heads;entry->padded=(cap+31)&~31u;entry->is_hf=want_hf;
        size_t elem=want_hf?2u:4u;
        entry->data=q6_alloc((size_t)entry->padded*128*kv_heads*elem);entry->last_position=~0u;
        if(entry->data)c->key_mirror_bytes+=(size_t)entry->padded*128*kv_heads*elem;
    }
    if(!entry->data)return NULL;
    if(!count){entry->last_position=~0u;c->mirror_padded=entry->padded;c->mirror_is_hf=entry->is_hf;return entry->data;}
    unsigned position=first+count-1,begin=entry->last_position+1==position&&!fresh?count-1:0;
    for(unsigned i=begin;i<count;i++){
        unsigned p=(first+i)%cap,lane=p%32,block=p/32;
        for(unsigned h=0;h<kv_heads;h++){
            const float*src=k+((size_t)h*cap+p)*128;
            if(want_hf){
                uint16_t*dest=(uint16_t*)entry->data+(size_t)h*entry->padded*128+(size_t)block*4096;
                q6_pack_key128_hf(dest,lane,src);
            }else{
                float*dest=(float*)entry->data+(size_t)h*entry->padded*128+(size_t)block*4096+lane;
                for(unsigned j=0;j<128;j++)dest[j*32]=src[j];
            }
        }
    }
    entry->last_position=position;c->mirror_padded=entry->padded;c->mirror_is_hf=entry->is_hf;return entry->data;
}
void*q6_key_mirror_reserve(q6_hvx*c,const float*k,unsigned kv_heads,unsigned past,unsigned batch,unsigned cap,unsigned*padded_out,unsigned*sync_from_out,unsigned*is_hf_out){
    if(!c->qk_transpose||cap<32)return NULL;
    if(!c->key_mirrors)c->key_mirrors=q6_alloc(Q6_MAX_LAYERS*sizeof(q6_key_mirror));
    if(!c->key_mirrors)return NULL;
    const unsigned want_hf=!!c->kv_f16;
    q6_key_mirror*entry=NULL;
    for(unsigned i=0;i<Q6_MAX_LAYERS;i++){
        if(c->key_mirrors[i].source==k&&c->key_mirrors[i].cap==cap&&c->key_mirrors[i].heads==kv_heads&&c->key_mirrors[i].is_hf==want_hf){entry=c->key_mirrors+i;break;}
        if(!c->key_mirrors[i].data&&!entry)entry=c->key_mirrors+i;
    }
    if(!entry)entry=c->key_mirrors;
    unsigned padded=(cap+31u)&~31u;
    size_t elem=want_hf?2u:4u;
    size_t bytes=(size_t)kv_heads*padded*128u*elem;
    if(!entry->data||entry->cap!=cap||entry->heads!=kv_heads||entry->is_hf!=want_hf){
        if(entry->data)c->key_mirror_bytes-=(size_t)entry->padded*128*entry->heads*(entry->is_hf?2u:4u);
        free(entry->data);
        entry->data=q6_alloc(bytes);
        if(!entry->data){memset(entry,0,sizeof(*entry));return NULL;}
        c->key_mirror_bytes+=bytes;
        entry->source=k;entry->cap=cap;entry->padded=padded;entry->heads=kv_heads;entry->is_hf=want_hf;
        entry->last_position=~0u;
    }
    unsigned sync_from=(past>0&&entry->last_position==past-1u)?past:0u;
    entry->last_position=past+batch-1u;
    *padded_out=padded;
    *sync_from_out=sync_from;
    if(is_hf_out)*is_hf_out=want_hf;
    c->mirror_is_hf=want_hf;
    return entry->data;
}
static __attribute__((noinline)) void attention_qk_four(q6_hvx*c,float*scores,const float*q,const float*k,float*maximum,unsigned first,unsigned count,unsigned cap){
    if(c->qk_transpose&&c->active_mirror){
        unsigned head=(unsigned)((k-c->mirror_source)/((size_t)cap*128));
        const void*mirror_head=c->mirror_is_hf?(const void*)((const uint16_t*)c->active_mirror+(size_t)head*c->mirror_padded*128):(const void*)((const float*)c->active_mirror+(size_t)head*c->mirror_padded*128);
        attention_qk_transposed(c,scores,q,mirror_head,maximum,first,count,cap);return;
    }
    HVX_Vector queries[4][4];
    #pragma unroll
    for(unsigned h=0;h<4;h++){
        #pragma unroll
        for(unsigned j=0;j<4;j++)queries[h][j]=*(const HVX_Vector*)(q+h*128+j*32);
    }
    float*score[4];
    for(unsigned h=0;h<4;h++)score[h]=scores+h*(c->score_capacity+32);
    float scale=1/sqrtf(128.0f);first%=cap;
    for(unsigned i=0;i<count;i++){
        unsigned p=first+i;if(p>=cap)p-=cap;
        if(c->attention_prefetch&&!(i%8)&&i+16<count){unsigned ahead=first+i+16;if(ahead>=cap)ahead-=cap;unsigned rows=count-i-16;if(rows>8)rows=8;if(rows>cap-ahead)rows=cap-ahead;
            Q6_l2fetch_AP((void*)(k+(size_t)ahead*128),Q6_P_combine_RR(512,Q6_R_combine_RlRl(512,rows)));}
        HVX_Vector dots[4]={Q6_V_vzero(),Q6_V_vzero(),Q6_V_vzero(),Q6_V_vzero()};
        #pragma unroll
        for(unsigned j=0;j<4;j++){
            HVX_Vector key=*(const HVX_Vector*)(k+p*128+j*32);
            #pragma unroll
            for(unsigned h=0;h<4;h++)dots[h]=Q6_Vqf32_vadd_Vqf32Vqf32(dots[h],Q6_Vqf32_vmpy_VsfVsf(queries[h][j],key));
        }
        #pragma unroll
        for(unsigned h=0;h<4;h++){float z=q6_reduce(dots[h])*scale;score[h][i]=z;if(z>maximum[h])maximum[h]=z;}
    }
}
static __attribute__((noinline)) void attention_pv_four(q6_hvx*c,float*out,const float*v,const float*scores,const float*inverse,const float*gates,unsigned first,unsigned count,unsigned cap){
    const float*score[4];for(unsigned h=0;h<4;h++)score[h]=scores+h*(c->score_capacity+32);first%=cap;
    /* All 128 channels fit in sixteen accumulators. Visit V once and
     * broadcast each active head probability, preserving every sum's order. */
    HVX_Vector accum[4][4];
    #pragma unroll
    for(unsigned h=0;h<4;h++){
        #pragma unroll
        for(unsigned j=0;j<4;j++)accum[h][j]=Q6_V_vzero();
    }
    for(unsigned i=0;i<count;i++){
        float pr[4];
        #pragma unroll
        for(unsigned h=0;h<4;h++)pr[h]=score[h][i]*inverse[h];
        unsigned p=first+i;if(p>=cap)p-=cap;HVX_Vector value[4];
        if(c->attention_prefetch&&!(i%16)&&i+32<count){unsigned ahead=first+i+32;if(ahead>=cap)ahead-=cap;unsigned rows=count-i-32;if(rows>16)rows=16;if(rows>cap-ahead)rows=cap-ahead;
            Q6_l2fetch_AP((void*)(v+(size_t)ahead*128),Q6_P_combine_RR(512,Q6_R_combine_RlRl(512,rows)));}
        if(!(pr[0]!=0.0f||pr[1]!=0.0f||pr[2]!=0.0f||pr[3]!=0.0f))continue;
        #pragma unroll
        for(unsigned j=0;j<4;j++)value[j]=*(const HVX_Vector*)(v+p*128+j*32);
        #pragma unroll
        for(unsigned h=0;h<4;h++){
            HVX_Vector probability=q6_splat(pr[h]);
            #pragma unroll
            for(unsigned j=0;j<4;j++)accum[h][j]=Q6_Vqf32_vadd_Vqf32Vqf32(accum[h][j],Q6_Vqf32_vmpy_VsfVsf(probability,value[j]));
        }
    }
    #pragma unroll
    for(unsigned h=0;h<4;h++){
        #pragma unroll
        for(unsigned j=0;j<4;j++)*(HVX_Vector*)(out+h*128+j*32)=Q6_Vsf_equals_Vqf32(accum[h][j]);
    }
    for(unsigned h=0;h<4;h++){float gate=1/(1+expf(-gates[h]));for(unsigned i=0;i<128;i++)out[h*128+i]*=gate;}
}
static __attribute__((noinline)) void attention_group8_pipeline(q6_hvx*c,float*out,const float*q,const float*k,const float*v,const float*gates,unsigned first,unsigned count,unsigned cap){
    /* Preserve four-head K/V sharing. When exp_vtcm is available, use fused
     * exact HVX exp + row sum without scalar_pool contention; otherwise keep
     * scalar softmax overlapped with the second group's QK. */
    const unsigned stride=c->score_capacity+32;float maximum[8],inverse[8];for(unsigned h=0;h<8;h++)maximum[h]=-INFINITY;
    const float*k1=k+(size_t)cap*128,*v1=v+(size_t)cap*128;
    if(c->exp_vtcm){
        uint64_t stamp=HAP_perf_get_time_us();
        attention_qk_four(c,c->scores,q,k,maximum,first,count,cap);c->attention_qk_us+=HAP_perf_get_time_us()-stamp;stamp=HAP_perf_get_time_us();
        for(unsigned h=0;h<4;h++)inverse[h]=1.0f/q6_exp_exact_row_sum(c->exp_vtcm,c->hvx_worker,c->scores+h*stride,count,maximum[h]);
        c->attention_softmax_us+=HAP_perf_get_time_us()-stamp;stamp=HAP_perf_get_time_us();
        attention_pv_four(c,out,v,c->scores,inverse,gates,first,count,cap);c->attention_pv_us+=HAP_perf_get_time_us()-stamp;stamp=HAP_perf_get_time_us();
        attention_qk_four(c,c->scores+4*stride,q+512,k1,maximum+4,first,count,cap);c->attention_qk_us+=HAP_perf_get_time_us()-stamp;stamp=HAP_perf_get_time_us();
        for(unsigned h=4;h<8;h++)inverse[h]=1.0f/q6_exp_exact_row_sum(c->exp_vtcm,c->hvx_worker,c->scores+h*stride,count,maximum[h]);
        c->attention_softmax_us+=HAP_perf_get_time_us()-stamp;stamp=HAP_perf_get_time_us();
        attention_pv_four(c,out+512,v1,c->scores+4*stride,inverse+4,gates+4,first,count,cap);c->attention_pv_us+=HAP_perf_get_time_us()-stamp;return;
    }
    q6_softmax_pair tasks[4];uint64_t stamp=HAP_perf_get_time_us();
    attention_qk_four(c,c->scores,q,k,maximum,first,count,cap);c->attention_qk_us+=HAP_perf_get_time_us()-stamp;stamp=HAP_perf_get_time_us();
    q6_softmax_pair_submit(c->scalar_pool,c->scores,stride,count,maximum,inverse,0,tasks);
    q6_softmax_pair_submit(c->scalar_pool,c->scores,stride,count,maximum,inverse,2,tasks+1);c->attention_softmax_us+=HAP_perf_get_time_us()-stamp;stamp=HAP_perf_get_time_us();
    attention_qk_four(c,c->scores+4*stride,q+512,k1,maximum+4,first,count,cap);c->attention_qk_us+=HAP_perf_get_time_us()-stamp;stamp=HAP_perf_get_time_us();
    q6_softmax_pair_submit(c->scalar_pool,c->scores,stride,count,maximum,inverse,4,tasks+2);
    q6_softmax_pair_submit(c->scalar_pool,c->scores,stride,count,maximum,inverse,6,tasks+3);
    q6_softmax_pair_wait(tasks);q6_softmax_pair_wait(tasks+1);c->attention_softmax_us+=HAP_perf_get_time_us()-stamp;stamp=HAP_perf_get_time_us();
    attention_pv_four(c,out,v,c->scores,inverse,gates,first,count,cap);c->attention_pv_us+=HAP_perf_get_time_us()-stamp;stamp=HAP_perf_get_time_us();
    q6_softmax_pair_wait(tasks+2);q6_softmax_pair_wait(tasks+3);c->attention_softmax_us+=HAP_perf_get_time_us()-stamp;stamp=HAP_perf_get_time_us();
    attention_pv_four(c,out+512,v1,c->scores+4*stride,inverse+4,gates+4,first,count,cap);c->attention_pv_us+=HAP_perf_get_time_us()-stamp;
}
/* GQA group: retain each head's exact accumulation/reduction order, while
 * sharing K/V vector loads between four query heads. */
static __attribute__((noinline)) void attention_group4(q6_hvx*c,float*out,const float*q,const float*k,const float*v,const float*gates,unsigned first,unsigned count,unsigned cap){
    uint64_t stamp=HAP_perf_get_time_us();
    if(c->qk_transpose&&c->active_mirror){
        float maximum[4]={-INFINITY,-INFINITY,-INFINITY,-INFINITY},inverse[4];
        attention_qk_four(c,c->scores,q,k,maximum,first,count,cap);c->attention_qk_us+=HAP_perf_get_time_us()-stamp;stamp=HAP_perf_get_time_us();
        if(c->exp_vtcm)for(unsigned h=0;h<4;h++)inverse[h]=1.0f/q6_exp_exact_row_sum(c->exp_vtcm,c->hvx_worker,c->scores+h*(c->score_capacity+32),count,maximum[h]);
        else if(c->parallel_softmax&&count>=512)q6_softmax_four(c->scalar_pool,c->scores,c->score_capacity+32,count,maximum,inverse,c->chunked_softmax);
        else for(unsigned h=0;h<4;h++){float*score=c->scores+h*(c->score_capacity+32);float sum=0;for(unsigned i=0;i<count;i++){score[i]=expf(score[i]-maximum[h]);sum+=score[i];}inverse[h]=1/sum;}
        c->attention_softmax_us+=HAP_perf_get_time_us()-stamp;stamp=HAP_perf_get_time_us();attention_pv_four(c,out,v,c->scores,inverse,gates,first,count,cap);c->attention_pv_us+=HAP_perf_get_time_us()-stamp;return;
    }
    HVX_Vector queries[4][4];
    #pragma unroll
    for(unsigned h=0;h<4;h++){
        #pragma unroll
        for(unsigned j=0;j<4;j++)queries[h][j]=*(const HVX_Vector*)(q+h*128+j*32);
    }
    float*score[4];float maximum[4]={-INFINITY,-INFINITY,-INFINITY,-INFINITY},inverse[4];
    for(unsigned h=0;h<4;h++)score[h]=c->scores+h*(c->score_capacity+32);
    float scale=1/sqrtf(128.0f);first%=cap;
    for(unsigned i=0;i<count;i++){
        unsigned p=first+i;if(p>=cap)p-=cap;
        if(c->attention_prefetch&&!(i%8)&&i+16<count){unsigned ahead=first+i+16;if(ahead>=cap)ahead-=cap;unsigned rows=count-i-16;if(rows>8)rows=8;if(rows>cap-ahead)rows=cap-ahead;
            Q6_l2fetch_AP((void*)(k+(size_t)ahead*128),Q6_P_combine_RR(512,Q6_R_combine_RlRl(512,rows)));}
        HVX_Vector dots[4]={Q6_V_vzero(),Q6_V_vzero(),Q6_V_vzero(),Q6_V_vzero()};
        #pragma unroll
        for(unsigned j=0;j<4;j++){
            HVX_Vector key=*(const HVX_Vector*)(k+p*128+j*32);
            #pragma unroll
            for(unsigned h=0;h<4;h++)dots[h]=Q6_Vqf32_vadd_Vqf32Vqf32(dots[h],Q6_Vqf32_vmpy_VsfVsf(queries[h][j],key));
        }
        #pragma unroll
        for(unsigned h=0;h<4;h++){float z=q6_reduce(dots[h])*scale;score[h][i]=z;if(z>maximum[h])maximum[h]=z;}
    }
    c->attention_qk_us+=HAP_perf_get_time_us()-stamp;stamp=HAP_perf_get_time_us();
    if(c->exp_vtcm)for(unsigned h=0;h<4;h++)inverse[h]=1.0f/q6_exp_exact_row_sum(c->exp_vtcm,c->hvx_worker,score[h],count,maximum[h]);
    else if(c->parallel_softmax&&count>=512)q6_softmax_four(c->scalar_pool,score[0],c->score_capacity+32,count,maximum,inverse,c->chunked_softmax);
    else for(unsigned h=0;h<4;h++){
        float sum=0;for(unsigned i=0;i<count;i++){score[h][i]=expf(score[h][i]-maximum[h]);sum+=score[h][i];}
        inverse[h]=1/sum;
    }
    c->attention_softmax_us+=HAP_perf_get_time_us()-stamp;stamp=HAP_perf_get_time_us();
    /* All 128 channels fit in sixteen accumulators. Visit V once and
     * broadcast each active head probability, preserving every sum's order. */
    HVX_Vector accum[4][4];
    #pragma unroll
    for(unsigned h=0;h<4;h++){
        #pragma unroll
        for(unsigned j=0;j<4;j++)accum[h][j]=Q6_V_vzero();
    }
    for(unsigned i=0;i<count;i++){
        float pr[4];
        #pragma unroll
        for(unsigned h=0;h<4;h++)pr[h]=score[h][i]*inverse[h];
        unsigned p=first+i;if(p>=cap)p-=cap;HVX_Vector value[4];
        if(c->attention_prefetch&&!(i%16)&&i+32<count){unsigned ahead=first+i+32;if(ahead>=cap)ahead-=cap;unsigned rows=count-i-32;if(rows>16)rows=16;if(rows>cap-ahead)rows=cap-ahead;
            Q6_l2fetch_AP((void*)(v+(size_t)ahead*128),Q6_P_combine_RR(512,Q6_R_combine_RlRl(512,rows)));}
        if(!(pr[0]!=0.0f||pr[1]!=0.0f||pr[2]!=0.0f||pr[3]!=0.0f))continue;
        #pragma unroll
        for(unsigned j=0;j<4;j++)value[j]=*(const HVX_Vector*)(v+p*128+j*32);
        #pragma unroll
        for(unsigned h=0;h<4;h++){
            HVX_Vector probability=q6_splat(pr[h]);
            #pragma unroll
            for(unsigned j=0;j<4;j++)accum[h][j]=Q6_Vqf32_vadd_Vqf32Vqf32(accum[h][j],Q6_Vqf32_vmpy_VsfVsf(probability,value[j]));
        }
    }
    #pragma unroll
    for(unsigned h=0;h<4;h++){
        #pragma unroll
        for(unsigned j=0;j<4;j++)*(HVX_Vector*)(out+h*128+j*32)=Q6_Vsf_equals_Vqf32(accum[h][j]);
    }
    for(unsigned h=0;h<4;h++){float gate=1/(1+expf(-gates[h]));for(unsigned i=0;i<128;i++)out[h*128+i]*=gate;}
    c->attention_pv_us+=HAP_perf_get_time_us()-stamp;
}
static void attention_worker(void*arg){
    attention_job*j=arg;q6_hvx*c=j->ctx;if(!j->main&&!c->worker_locked){j->error=qurt_hvx_lock(QURT_HVX_MODE_128B);if(j->error){if(j->sync)worker_pool_synctoken_jobdone(j->sync);return;}c->worker_locked=1;}
    q6_hvx local={0};local.kv_f16=c->kv_f16;local.score_capacity=c->score_capacity;local.scores=c->scores+(j->main?0:8*(c->score_capacity+32));local.attention_prefetch=c->attention_prefetch;local.parallel_softmax=c->parallel_softmax;local.chunked_softmax=c->chunked_softmax;local.scalar_pool=c->scalar_pool;local.pipeline_attention=c->pipeline_attention;
    local.qk_transpose=c->qk_transpose;local.mirror_is_hf=c->mirror_is_hf;local.active_mirror=c->active_mirror;local.mirror_source=c->mirror_source;local.mirror_padded=c->mirror_padded;local.exp_vtcm=c->exp_vtcm;local.hvx_worker=j->main?1u:0u;
    if(c->gqa_shared&&j->D==128&&j->heads==4*j->kv_heads&&j->start%4==0&&j->end%4==0&&!(((uintptr_t)j->out|(uintptr_t)j->q|(uintptr_t)j->k|(uintptr_t)j->v)&127)){
        if(c->pipeline_attention&&j->count>=512&&j->end-j->start==8){
            unsigned head=j->start,kv=head/4;
            attention_group8_pipeline(&local,j->out+head*128,j->q+head*128,j->k+kv*j->cap*128,j->v+kv*j->cap*128,j->gates+head,j->first,j->count,j->cap);
        }else for(unsigned head=j->start;head<j->end;head+=4){unsigned kv=head/4;
            attention_group4(&local,j->out+head*128,j->q+head*128,j->k+kv*j->cap*128,j->v+kv*j->cap*128,j->gates+head,j->first,j->count,j->cap);
        }
    }else for(unsigned head=j->start;head<j->end;head++){unsigned kv=head/(j->heads/j->kv_heads);float*y=j->out+head*j->D;
        attention(&local,y,j->q+head*j->D,j->k+kv*j->cap*j->D,j->v+kv*j->cap*j->D,j->D,j->first,j->count,j->cap);
        float gate=1/(1+expf(-j->gates[head]));for(unsigned i=0;i<j->D;i++)y[i]*=gate;
    }
    j->qk_us=local.attention_qk_us;j->softmax_us=local.attention_softmax_us;j->pv_us=local.attention_pv_us;
    if(!j->main&&!c->retain_hvx&&!c->spin_active){qurt_hvx_unlock();c->worker_locked=0;}if(j->sync)worker_pool_synctoken_jobdone(j->sync);
}
static int attention_heads(void*ctx,float*out,const float*q,const float*k,const float*v,const float*gates,unsigned D,unsigned heads,unsigned kv_heads,unsigned first,unsigned count,unsigned cap){
    q6_hvx*c=ctx;uint64_t start=HAP_perf_get_time_us();c->active_mirror=NULL;c->mirror_source=k;c->mirror_is_hf=0;
    c->exp_vtcm=(count<2560u&&c->vtcm&&c->vtcm_bytes>=8192)?(uint8_t*)(((uintptr_t)c->vtcm+c->vtcm_bytes-8192)&~(uintptr_t)4095):NULL;
    if(c->exp_vtcm)q6_exp_exact_prepare(c->exp_vtcm);
    if(c->qk_transpose&&D==128&&heads==16&&kv_heads==4&&count){uint64_t stamp=HAP_perf_get_time_us();c->active_mirror=prepare_key_mirror(c,k,kv_heads,first,count,cap);c->key_mirror_us+=HAP_perf_get_time_us()-stamp;}
    attention_job jobs[2];
    for(unsigned i=0;i<2;i++)jobs[i]=(attention_job){c,NULL,out,q,k,v,gates,D,heads,kv_heads,first,count,cap,heads*i/2,heads*(i+1)/2,i==1,0};
    q6_dispatch2(c,attention_worker,jobs,jobs+1,&jobs[0].main);c->attention_us+=HAP_perf_get_time_us()-start;
    c->attention_qk_us+=jobs[0].qk_us>jobs[1].qk_us?jobs[0].qk_us:jobs[1].qk_us;
    c->attention_softmax_us+=jobs[0].softmax_us>jobs[1].softmax_us?jobs[0].softmax_us:jobs[1].softmax_us;
    c->attention_pv_us+=jobs[0].pv_us>jobs[1].pv_us?jobs[0].pv_us:jobs[1].pv_us;
    return jobs[0].error?jobs[0].error:jobs[1].error;
}
typedef struct {
    q6_hvx*c;worker_synctoken_t*sync;float*out,*scores,*maximum;const float*inverse,*qkv,*keys,*values,*gates,*new_keys,*new_values;
    size_t os,qs,gs;unsigned H,past,token,cap,first,count,head_first,head_last,phase,main,batch;int error;uint64_t elapsed;
} batch_attention_job;
static __attribute__((noinline)) void qk_overlay_four(batch_attention_job*j,unsigned kv,unsigned head){
    q6_hvx*c=j->c;const float*q=j->qkv+(size_t)j->token*j->qs+head*128;unsigned stride=c->score_capacity+32;
    float*scores=j->scores+head*stride,*maximum=j->maximum+head;
    if(c->active_mirror){
        const void*mirror_head=c->mirror_is_hf?(const void*)((const uint16_t*)c->active_mirror+(size_t)kv*c->mirror_padded*128):(const void*)((const float*)c->active_mirror+(size_t)kv*c->mirror_padded*128);
        attention_qk_transposed(c,scores,q,mirror_head,maximum,j->first,j->count,j->cap);return;
    }
    HVX_Vector queries[4][4];
    #pragma unroll
    for(unsigned h=0;h<4;h++){
        #pragma unroll
        for(unsigned x=0;x<4;x++)queries[h][x]=*(const HVX_Vector*)(q+h*128+x*32);
    }
    const float scale=1/sqrtf(128.f);
    for(unsigned i=0;i<j->count;i++){
        unsigned p=j->first+i;const float*k=p>=j->past?j->new_keys+((size_t)kv*j->batch+p-j->past)*128:j->keys+((size_t)kv*j->cap+p%j->cap)*128;
        HVX_Vector dots[4]={Q6_V_vzero(),Q6_V_vzero(),Q6_V_vzero(),Q6_V_vzero()};
        #pragma unroll
        for(unsigned x=0;x<4;x++){
            HVX_Vector key=*(const HVX_Vector*)(k+x*32);
            #pragma unroll
            for(unsigned h=0;h<4;h++)dots[h]=Q6_Vqf32_vadd_Vqf32Vqf32(dots[h],Q6_Vqf32_vmpy_VsfVsf(queries[h][x],key));
        }
        #pragma unroll
        for(unsigned h=0;h<4;h++){float z=q6_reduce(dots[h])*scale;scores[h*stride+i]=z;if(z>maximum[h])maximum[h]=z;}
    }
}
static __attribute__((noinline)) void pv_overlay_four(batch_attention_job*j,unsigned kv,unsigned head){
    unsigned stride=j->c->score_capacity+32;HVX_Vector accum[4][4];
    #pragma unroll
    for(unsigned h=0;h<4;h++){
        #pragma unroll
        for(unsigned x=0;x<4;x++)accum[h][x]=Q6_V_vzero();
    }
    unsigned old=j->first<j->past?j->past-j->first:0;if(old>j->count)old=j->count;
    const float*segments[3];unsigned sizes[3],num=0,used=0;
    if(old){unsigned p=j->first%j->cap,take=old;if(take>j->cap-p)take=j->cap-p;segments[num]=j->values+((size_t)kv*j->cap+p)*128;sizes[num++]=take;
        if(take<old){segments[num]=j->values+(size_t)kv*j->cap*128;sizes[num++]=old-take;}}
    if(old<j->count){segments[num]=j->new_values+((size_t)kv*j->batch+j->first+old-j->past)*128;sizes[num++]=j->count-old;}
    for(unsigned segment=0;segment<num;segment++){
        const float*values=segments[segment];unsigned count=sizes[segment];
        for(unsigned i=0;i<count;i++){
            float pr[4];
            #pragma unroll
            for(unsigned h=0;h<4;h++)pr[h]=j->scores[(head+h)*stride+used+i]*j->inverse[head+h];
            const float*v=values+(size_t)i*128;HVX_Vector value[4];
            if(j->c->attention_prefetch&&!(i%8)&&i+16<count){unsigned rows=count-i-16;if(rows>8)rows=8;Q6_l2fetch_AP((void*)(v+(size_t)16*128),Q6_P_combine_RR(512,Q6_R_combine_RlRl(512,rows)));}
            #pragma unroll
            for(unsigned x=0;x<4;x++)value[x]=*(const HVX_Vector*)(v+x*32);
            #pragma unroll
            for(unsigned h=0;h<4;h++){
                HVX_Vector probability=q6_splat(pr[h]);
                #pragma unroll
                for(unsigned x=0;x<4;x++)accum[h][x]=Q6_Vqf32_vadd_Vqf32Vqf32(accum[h][x],Q6_Vqf32_vmpy_VsfVsf(probability,value[x]));
            }
        }
        used+=count;
    }
    float*out=j->out+(size_t)j->token*j->os+head*128;
    #pragma unroll
    for(unsigned h=0;h<4;h++){
        #pragma unroll
        for(unsigned x=0;x<4;x++)*(HVX_Vector*)(out+h*128+x*32)=Q6_Vsf_equals_Vqf32(accum[h][x]);
    }
    for(unsigned h=0;h<4;h++){float gate=1/(1+expf(-j->gates[(size_t)j->token*j->gs+head+h]));for(unsigned i=0;i<128;i++)out[h*128+i]*=gate;}
}
static void batch_attention_worker(void*arg){
    batch_attention_job*j=arg;q6_hvx*c=j->c;
    if(!j->main&&!c->worker_locked){j->error=qurt_hvx_lock(QURT_HVX_MODE_128B);if(j->error){if(j->sync)worker_pool_synctoken_jobdone(j->sync);return;}c->worker_locked=1;}
    uint64_t stamp=HAP_perf_get_time_us();
    for(unsigned head=j->head_first;head<j->head_last;head+=4){if(j->phase)pv_overlay_four(j,head/4,head);else qk_overlay_four(j,head/4,head);}
    j->elapsed=HAP_perf_get_time_us()-stamp;
    if(!j->main&&!c->retain_hvx&&!c->spin_active){qurt_hvx_unlock();c->worker_locked=0;}if(j->sync)worker_pool_synctoken_jobdone(j->sync);
}
static int batch_attention_phase(batch_attention_job*base,unsigned token,unsigned phase){
    q6_hvx*c=base->c;batch_attention_job jobs[2];
    for(unsigned i=0;i<2;i++){jobs[i]=*base;jobs[i].sync=NULL;jobs[i].token=token;jobs[i].phase=phase;jobs[i].main=i==1;jobs[i].head_first=8*i;jobs[i].head_last=8*(i+1);jobs[i].error=0;jobs[i].elapsed=0;}
    q6_dispatch2(c,batch_attention_worker,jobs,jobs+1,&jobs[0].main);
    uint64_t elapsed=jobs[0].elapsed>jobs[1].elapsed?jobs[0].elapsed:jobs[1].elapsed;
    if(phase)c->attention_pv_us+=elapsed;else c->attention_qk_us+=elapsed;
    return jobs[0].error?jobs[0].error:jobs[1].error;
}
static int attention_batch_legacy(void*ctx,float*out,size_t os,float*qkv,size_t qs,float*keys,float*values,const float*gates,size_t gs,unsigned H,unsigned D,unsigned heads,unsigned kv_heads,unsigned past,unsigned batch,unsigned cap){
    q6_hvx*c=ctx;if(H!=2048||D!=128||heads!=16||kv_heads!=4||batch<2||batch>256||!cap||!c->batch_attention)return -100;
    if(((uintptr_t)out|(uintptr_t)qkv|(uintptr_t)keys|(uintptr_t)values)&127)return -100;
    unsigned stride=c->score_capacity+32;size_t bytes=(size_t)2*16*stride*4;
    if(c->batch_scores_bytes<bytes){float*p=q6_alloc(bytes);if(!p)return -100;free(c->batch_scores);c->batch_scores=p;c->batch_scores_bytes=bytes;}
    size_t kv_bytes=(size_t)batch*512*2*4;if(c->batch_kv_bytes<kv_bytes){float*p=q6_alloc(kv_bytes);if(!p)return -100;free(c->batch_kv);c->batch_kv=p;c->batch_kv_bytes=kv_bytes;}
    float*new_keys=c->batch_kv,*new_values=new_keys+(size_t)batch*512;
    /* Round exactly once before use. Keep the original ring unchanged until
     * every query's PV finishes: later SWA tokens would evict earlier V. */
    for(unsigned n=0;n<batch;n++)for(unsigned h=0;h<4;h++){const float*k=qkv+(size_t)n*qs+H+h*128;kv_store(c,new_keys+((size_t)h*batch+n)*128,k,128);kv_store(c,new_values+((size_t)h*batch+n)*128,k+512,128);}
    uint64_t begin=HAP_perf_get_time_us();c->active_mirror=NULL;c->mirror_source=keys;c->mirror_is_hf=0;
    if(c->qk_transpose){
        uint64_t stamp=HAP_perf_get_time_us();
        const unsigned want_hf=!!c->kv_f16;
        if(past&&c->key_mirrors)for(unsigned i=0;i<Q6_MAX_LAYERS;i++){q6_key_mirror*e=c->key_mirrors+i;if(e->source==keys&&e->cap==cap&&e->heads==4&&e->last_position==past-1&&e->data&&e->is_hf==want_hf){c->active_mirror=e->data;c->mirror_padded=e->padded;c->mirror_is_hf=e->is_hf;break;}}
        if(!c->active_mirror){unsigned count=past<cap?past:cap;c->active_mirror=prepare_key_mirror(c,keys,4,past-count,count,cap);}
        c->key_mirror_us+=HAP_perf_get_time_us()-stamp;
    }
    uint8_t*exp_vtcm=(c->vtcm&&c->vtcm_bytes>=8192)?(uint8_t*)(((uintptr_t)c->vtcm+c->vtcm_bytes-8192)&~(uintptr_t)4095):NULL;
    if(exp_vtcm)q6_exp_exact_prepare(exp_vtcm);
    float maxima[2][16],inverses[2][16];q6_softmax_pair tasks[2][8];unsigned pending[2]={0,0};int rc=0;
    batch_attention_job base={0};base.c=c;base.out=out;base.qkv=qkv;base.keys=keys;base.values=values;base.gates=gates;base.os=os;base.qs=qs;base.gs=gs;base.H=H;base.past=past;base.cap=cap;base.new_keys=new_keys;base.new_values=new_values;base.batch=batch;
    unsigned retain=c->retain_hvx;c->retain_hvx=1;
    for(unsigned n=0;n<batch&&!rc;n++){
        unsigned slot=n%2,pos=past+n,count=pos+1<cap?pos+1:cap;
        if(c->active_mirror){
            uint64_t stamp=HAP_perf_get_time_us();unsigned p=pos%cap;
            for(unsigned h=0;h<4;h++){
                const float*src=new_keys+((size_t)h*batch+n)*128;
                if(c->mirror_is_hf){
                    uint16_t*dest=(uint16_t*)c->active_mirror+(size_t)h*c->mirror_padded*128+(size_t)(p/32)*4096;
                    q6_pack_key128_hf(dest,p%32,src);
                }else{
                    float*dest=(float*)c->active_mirror+(size_t)h*c->mirror_padded*128+(size_t)(p/32)*4096+p%32;
                    for(unsigned j=0;j<128;j++)dest[j*32]=src[j];
                }
            }
            for(unsigned i=0;i<Q6_MAX_LAYERS;i++)if(c->key_mirrors[i].source==keys){c->key_mirrors[i].last_position=pos;break;}
            c->key_mirror_us+=HAP_perf_get_time_us()-stamp;
        }
        for(unsigned h=0;h<16;h++)maxima[slot][h]=-INFINITY;
        base.scores=c->batch_scores+(size_t)slot*16*stride;base.maximum=maxima[slot];base.inverse=inverses[slot];base.first=pos+1-count;base.count=count;
        rc=batch_attention_phase(&base,n,0);if(rc)break;
        if(exp_vtcm){
            uint64_t stamp=HAP_perf_get_time_us();
            for(unsigned h=0;h<16;h++)inverses[slot][h]=1.0f/q6_exp_exact_row_sum(exp_vtcm,0,base.scores+(size_t)h*stride,count,maxima[slot][h]);
            c->attention_softmax_us+=HAP_perf_get_time_us()-stamp;
            rc=batch_attention_phase(&base,n,1);
        }else{
            for(unsigned h=0;h<8;h++)q6_softmax_pair_submit(c->scalar_pool,base.scores,stride,count,maxima[slot],inverses[slot],h*2,tasks[slot]+h);pending[slot]=1;
            if(n){unsigned prev=(n-1)%2;uint64_t stamp=HAP_perf_get_time_us();for(unsigned h=0;h<8;h++)q6_softmax_pair_wait(tasks[prev]+h);pending[prev]=0;c->attention_softmax_us+=HAP_perf_get_time_us()-stamp;
                unsigned oldpos=past+n-1,oldcount=oldpos+1<cap?oldpos+1:cap;
                base.scores=c->batch_scores+(size_t)prev*16*stride;base.maximum=maxima[prev];base.inverse=inverses[prev];base.first=oldpos+1-oldcount;base.count=oldcount;
                rc=batch_attention_phase(&base,n-1,1);
            }
        }
    }
    for(unsigned slot=0;slot<2;slot++)if(pending[slot]){uint64_t stamp=HAP_perf_get_time_us();for(unsigned h=0;h<8;h++)q6_softmax_pair_wait(tasks[slot]+h);c->attention_softmax_us+=HAP_perf_get_time_us()-stamp;}
    if(!exp_vtcm&&!rc){unsigned n=batch-1,slot=n%2,pos=past+n,count=pos+1<cap?pos+1:cap;
        base.scores=c->batch_scores+(size_t)slot*16*stride;base.maximum=maxima[slot];base.inverse=inverses[slot];base.first=pos+1-count;base.count=count;rc=batch_attention_phase(&base,n,1);
    }
    c->retain_hvx=retain;if(!retain){int release=q6_hvx_release_worker(c);if(!rc)rc=release;}
    c->attention_us+=HAP_perf_get_time_us()-begin;if(rc)return rc;
    for(unsigned n=0;n<batch;n++)for(unsigned h=0;h<4;h++){
        const float*k=new_keys+((size_t)h*batch+n)*128,*v=new_values+((size_t)h*batch+n)*128;unsigned slot=(past+n)%cap;
        float*destk=keys+((size_t)h*cap+slot)*128,*destv=values+((size_t)h*cap+slot)*128;
        for(unsigned j=0;j<128;j+=32){*(HVX_Vector*)(destk+j)=*(const HVX_Vector*)(k+j);*(HVX_Vector*)(destv+j)=*(const HVX_Vector*)(v+j);}
    }
    return 0;
}
#include "q6-attention-tiled.inc"
#include "q6-inputs.inc"
static void begin_region(void*context,unsigned region){
    q6_hvx*c=context;q6_fullk16_clear(c);c->prefill_active=region!=(unsigned)-1;c->quant_valid=0;c->hmx_a_valid=0;
}

/* Parallel Prefill RMSNorm, fused RMSAdd+RMSNorm, Causal Conv1D (preserving exact QFloat tail),
 * and QK Norm+RoPE across the 2 HVX hardware contexts via q6_dispatch2. */
typedef struct {
    q6_hvx *c;
    float *y, *x, *norm, *state, *bx;
    const float *in, *w, *kw, *angles;
    unsigned H, L, D, heads, kv, layer_type, first, last, main, kind, phase;
    float eps;
    int error;
} hvx_batch_job;

static void hvx_batch_range(hvx_batch_job *j) {
    const unsigned H = j->H;
    const float eps = j->eps;
    q6_hvx local = {0};
    if (j->kind == 0) {
        for (unsigned tok = j->first; tok < j->last; tok++)
            rms(&local, j->y + (size_t)tok * H, j->in + (size_t)tok * H, j->w, H, eps);
        return;
    }
    if (j->kind == 1) {
        for (unsigned tok = j->first; tok < j->last; tok++) {
            float *op = j->y + (size_t)tok * H;
            float *xp = j->x + (size_t)tok * H;
            rms(&local, op, op, j->w, H, eps);
            for (unsigned i = 0; i < H; i += 32)
                *(HVX_UVector *)(xp + i) = q6_add(*(const HVX_UVector *)(xp + i), *(const HVX_UVector *)(op + i));
            if (j->kw) rms(&local, j->norm + (size_t)tok * H, xp, j->kw, H, eps);
        }
        return;
    }
    if (j->kind == 2) {
        if (j->D == 128) {
            q6_prepare_qk_range128(j->y, j->w, j->kw, j->angles, H, j->heads, j->kv, j->layer_type, j->first, j->last, eps);
            return;
        }
        const unsigned D = j->D, qs = 3 * H, index = (j->layer_type == 2), angles = index ? (D / 2) : (D / 4);
        for (unsigned tok = j->first; tok < j->last; tok++) {
            float *q = j->y + (size_t)tok * qs, *k = q + H;
            const float *cs = j->angles + (size_t)tok * 256 + index * 128, *sn = cs + 64;
            for (unsigned h = 0; h < j->heads; h++) {
                rms(&local, q + h * D, q + h * D, j->w, D, eps);
                rope_hvx(&local, q + h * D, cs, sn, angles, D);
            }
            for (unsigned h = 0; h < j->kv; h++) {
                rms(&local, k + h * D, k + h * D, j->kw, D, eps);
                rope_hvx(&local, k + h * D, cs, sn, angles, D);
            }
        }
        return;
    }
    if (j->kind == 4) {
        q6_conv_channel_range(j->y, j->state, j->w, j->in, H, j->L, j->first, j->last);
        return;
    }
    const unsigned L = j->L, preserve = L >= 2;
    for (unsigned t = j->first; t < j->last; t++) {
        const float *x = j->in + (size_t)t * 3 * H;
        for (unsigned ch = 0; ch < H; ch += 32) {
            if (!j->phase) {
                *(HVX_Vector *)(j->bx + (size_t)t * H + ch) = q6_mul(*(const HVX_UVector *)(x + ch), *(const HVX_UVector *)(x + 2 * H + ch));
                continue;
            }
            HVX_Vector sum = Q6_V_vzero();
            unsigned stored_taps = L - 1 - preserve;
            for (unsigned tap = 0; tap < stored_taps; tap++) {
                const float *val = t + tap >= L - 1 ? j->bx + (size_t)(t + tap - (L - 1)) * H : j->state + (size_t)(t + tap) * H;
                sum = q6_add(sum, q6_mul(*(const HVX_UVector *)(val + ch), *(const HVX_UVector *)(j->w + tap * H + ch)));
            }
            if (preserve) {
                unsigned tap = L - 2;
                const float *val = t + tap >= L - 1 ? j->bx + (size_t)(t + tap - (L - 1)) * H : j->state + (size_t)(t + tap) * H;
                HVX_Vector previous = q6_mul(*(const HVX_UVector *)(val + ch), *(const HVX_UVector *)(j->w + tap * H + ch));
                HVX_Vector prior = Q6_Vqf32_vadd_VsfVsf(sum, previous);
                HVX_Vector current = *(const HVX_Vector *)(j->bx + (size_t)t * H + ch);
                HVX_Vector now = Q6_Vqf32_vmpy_VsfVsf(current, *(const HVX_UVector *)(j->w + (L - 1) * H + ch));
                sum = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(prior, now));
            } else {
                HVX_Vector current = *(const HVX_Vector *)(j->bx + (size_t)t * H + ch);
                sum = q6_add(sum, q6_mul(current, *(const HVX_UVector *)(j->w + (L - 1) * H + ch)));
            }
            *(HVX_UVector *)(j->y + (size_t)t * H + ch) = q6_mul(sum, *(const HVX_UVector *)(x + H + ch));
        }
    }
}

static void hvx_batch_worker(void *arg) {
    hvx_batch_job *j = (hvx_batch_job *)arg;
    q6_hvx *c = j->c;
    if (!j->main && !c->worker_locked) {
        j->error = qurt_hvx_lock(QURT_HVX_MODE_128B);
        if (j->error) return;
        c->worker_locked = 1;
    }
    hvx_batch_range(j);
    if (!j->main && !c->retain_hvx && !c->spin_active) {
        qurt_hvx_unlock();
        c->worker_locked = 0;
    }
}

static void hvx_batch_pair(q6_hvx *c, hvx_batch_job base, unsigned batch) {
    hvx_batch_job jobs[2] = { base, base };
    for (unsigned i = 0; i < 2; i++) {
        jobs[i].first = batch * i / 2;
        jobs[i].last = batch * (i + 1) / 2;
        jobs[i].main = i == 1;
        jobs[i].error = 0;
    }
    q6_dispatch2(c, hvx_batch_worker, jobs, jobs + 1, &jobs[0].main);
    if (jobs[0].error) hvx_batch_range(jobs);
}

static void rms_batch(void *context, float *y, const float *x, const float *w, unsigned n, float eps, unsigned batch) {
    q6_hvx *c = context; c->quant_valid = 0; c->hmx_a_valid = 0;
    if (batch < 2) { for (unsigned t = 0; t < batch; t++) rms(c, y + (size_t)t * n, x + (size_t)t * n, w, n, eps); return; }
    uint64_t stamp = HAP_perf_get_time_us();
    hvx_batch_job base = { .c = c, .y = y, .in = x, .w = w, .H = n, .eps = eps, .kind = 0 };
    hvx_batch_pair(c, base, batch);
    c->aux_us += HAP_perf_get_time_us() - stamp;
}

static void rms_add_batch(void *context, float *norm_out, float *x, float *out, const float *w_post, const float *w_ff, unsigned n, float eps, unsigned batch) {
    q6_hvx *c = context; c->quant_valid = 0; c->hmx_a_valid = 0;
    if (batch < 2 || (n & 63)) {
        for (unsigned t = 0; t < batch; t++) {
            rms(c, out + (size_t)t * n, out + (size_t)t * n, w_post, n, eps);
            binary(c, x + (size_t)t * n, x + (size_t)t * n, out + (size_t)t * n, n, 0);
            rms(c, norm_out + (size_t)t * n, x + (size_t)t * n, w_ff, n, eps);
        }
        return;
    }
    uint64_t stamp = HAP_perf_get_time_us();
    hvx_batch_job base = { .c = c, .y = out, .x = x, .norm = norm_out, .w = w_post, .kw = w_ff, .H = n, .eps = eps, .kind = 1 };
    hvx_batch_pair(c, base, batch);
    c->aux_us += HAP_perf_get_time_us() - stamp;
}

static void conv_batch(void *context, float *y, float *state, const float *w, const float *x, unsigned H, unsigned L, unsigned batch, float *bx) {
    q6_hvx *c = context; c->quant_valid = 0; c->hmx_a_valid = 0;
    if (batch < 2) { for (unsigned t = 0; t < batch; t++) conv(c, y + (size_t)t * H, state, w, x + (size_t)t * 3 * H, H, L); return; }
    uint64_t stamp = HAP_perf_get_time_us();
    if (L == 7 && (H & 63u) == 0) {
        hvx_batch_job jobs[2];
        for (unsigned i = 0; i < 2; i++) {
            jobs[i] = (hvx_batch_job){ .c = c, .y = y, .state = state, .in = x, .w = w, .H = H, .L = batch, .first = H * i / 2, .last = H * (i + 1) / 2, .main = i == 1, .kind = 4 };
        }
        q6_dispatch2(c, hvx_batch_worker, jobs, jobs + 1, &jobs[0].main);
        if (jobs[0].error) hvx_batch_range(jobs);
        c->aux_us += HAP_perf_get_time_us() - stamp;
        return;
    }
    hvx_batch_job base = { .c = c, .y = y, .state = state, .bx = bx, .in = x, .w = w, .H = H, .L = L, .kind = 3, .phase = 0 };
    hvx_batch_pair(c, base, batch);
    base.phase = 1;
    hvx_batch_pair(c, base, batch);
    if (batch >= L - 1) memcpy(state, bx + (size_t)(batch - (L - 1)) * H, (size_t)(L - 1) * H * 4);
    else { memmove(state, state + (size_t)batch * H, (size_t)(L - 1 - batch) * H * 4); memcpy(state + (size_t)(L - 1 - batch) * H, bx, (size_t)batch * H * 4); }
    c->aux_us += HAP_perf_get_time_us() - stamp;
}

static void prepare_qk_batch(void *context, float *qkv, const float *qnorm, const float *knorm, const float *angles, unsigned batch, unsigned layer_type, unsigned H, unsigned D, unsigned heads, unsigned kv, float eps) {
    q6_hvx *c = context; c->quant_valid = 0; c->hmx_a_valid = 0;
    uint64_t stamp = HAP_perf_get_time_us();
    hvx_batch_job base = { .c = c, .y = qkv, .w = qnorm, .kw = knorm, .angles = angles, .H = H, .D = D, .heads = heads, .kv = kv, .layer_type = layer_type, .eps = eps, .kind = 2 };
    if (batch < 2) hvx_batch_range(&(hvx_batch_job){ .c = c, .y = qkv, .w = qnorm, .kw = knorm, .angles = angles, .H = H, .D = D, .heads = heads, .kv = kv, .layer_type = layer_type, .first = 0, .last = batch, .main = 1, .eps = eps, .kind = 2 });
    else hvx_batch_pair(c, base, batch);
    c->aux_us += HAP_perf_get_time_us() - stamp;
}

q6_backend q6_hvx_backend(q6_hvx*c){q6_backend b={c,q6_hvx_matmul,rms,binary,conv,attention,argmax,rope_hvx,kv_store,attention_heads,c->batch_attention?attention_batch:NULL,begin_region,c->parallel_inputs?prepare_inputs:NULL,conv_batch,rms_batch,rms_add_batch,prepare_qk_batch};return b;}
