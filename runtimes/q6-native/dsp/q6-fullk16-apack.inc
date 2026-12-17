/* Direct lossless integer construction from original A8/F16 scales. A common
 * binary LSB is found from scale metadata, not by repeatedly converting and
 * scanning dense F32 activation matrices. */
static int a_metadata(const float*restrict scales,unsigned source_stride,unsigned row,unsigned k,int*exponent,unsigned*precision,unsigned maximum_precision) {
    unsigned groups=k/32,maxbits=0;int minimum=INT32_MAX;
    for(unsigned g=0;g<groups;++g) {
        uint32_t b;memcpy(&b,scales+(size_t)row*source_stride+g,4);if(!b)continue;
        if((b&0x80000000u)||b<0x33800000u||b>0x477fe000u)return -104;
        unsigned e=b>>23,m24=(b&0x7fffff)|0x800000,drop=e<113?126-e:13;
        if(m24&((1u<<drop)-1))return -104;
        unsigned mantissa=m24>>13;int lsb=(int)e-137+__builtin_ctz(mantissa);
        if(lsb<minimum)minimum=lsb;if(b>maxbits)maxbits=b;
    }
    if(!maxbits){*exponent=0;*precision=8;return 0;}
    *exponent=-minimum;unsigned m=((maxbits&0x7fffff)>>13)|1024;int shift=(int)(maxbits>>23)-137+*exponent;
    uint64_t peak=127u*m;
    if(shift>=0){if(shift>31)return -106;peak<<=shift;}else peak>>=-shift;
    if(peak>=(1ull<<maximum_precision)||(maximum_precision>23&&peak>=0x7fff8000ull))return -106;
    unsigned p=64-__builtin_clzll(peak);if(p<8)p=8;*precision=p;return 0;
}
static HVX_Vector a_integer(const float*restrict scales,HVX_Vector codes,unsigned row,unsigned group,unsigned source_stride,int exponent) {
    uint32_t bits;memcpy(&bits,scales+(size_t)row*source_stride+group,4);if(!bits)return Q6_V_vzero();
    unsigned m=((bits&0x7fffff)>>13)|1024;int shift=(int)(bits>>23)-137+exponent;
    HVX_Vector p=Q6_Vw_vmpyie_VwVuh(codes,Q6_V_vsplat_R(m));
    return shift>=0?Q6_Vw_vasl_VwR(p,shift):Q6_Vw_vasr_VwR(p,-shift);
}
#include "q6-a16-radix-pack.inc"
static int prepare_a_direct_region(q6_hvx*restrict c,const q6_tensor*restrict t,unsigned batch,uint16_t*restrict packed,int*restrict exps,unsigned*restrict biases,int64_t*restrict sums,unsigned first_tile,unsigned last_tile) {
    if(batch>256||!c->ggml_activations)return -100;
    if(c->a16_input&&c->a16_fast_rne&&c->a16_radix256&&t->cols<=8192)
        return prepare_a16_radix_region(c,t,batch,packed,exps,biases,sums,first_tile,last_tile);
    unsigned chosen[256],k=t->cols,groups=k/32,mt=(batch+31)/32;
    const int8_t*restrict quant=c->quant;const float*restrict scales=c->scales;const unsigned quant_stride=c->quant_stride?c->quant_stride:k,scale_stride=quant_stride/32;
    c->fullk_a22_rows=c->fullk_a24_rows=0;
    for(unsigned row=first_tile*32;row<batch&&row<last_tile*32;++row) {
        int e=c->a16_input?a16_metadata(c,row,k,exps+row,chosen+row):a_metadata(scales,scale_stride,row,k,exps+row,chosen+row,c->fullk_probe>=20?31:23);if(e)return e;
        if(chosen[row]>c->fullk_peak_a_precision)c->fullk_peak_a_precision=chosen[row];
        c->fullk_a22_rows+=chosen[row]<=21;c->fullk_a24_rows+=chosen[row]<=23;
    }
    for(unsigned tile=first_tile;tile<last_tile;++tile) {
        unsigned rows=batch-tile*32<32?batch-tile*32:32,p=8;
        for(unsigned r=0;r<rows;++r)if(chosen[tile*32+r]>p)p=chosen[tile*32+r];
        unsigned hb,lb,ashift;if(c->a16_input&&c->a16_radix256){hb=1u<<(p-8);lb=0;ashift=8;}else if(p<=21){hb=1u<<(p-7);lb=hb+64;ashift=7;}else if(p<=23){hb=1u<<(p-8);lb=0;ashift=8;}else{hb=1u<<(p-16);lb=32768;ashift=16;}
        c->fullk_a_shift[tile]=ashift;biases[tile]=hb|(lb<<16);size_t plane=(size_t)groups*1024+(c->a16_input?c->a16_plane_gap_bytes/2:0);uint16_t*dest=packed+(size_t)tile*plane*2;
        for(unsigned pair=0;pair<32;pair+=2) {
            unsigned r0=tile*32+pair,r1=r0+1;int e0=pair<rows?exps[r0]:0,e1=pair+1<rows?exps[r1]:0;HVX_Vector sum0=Q6_V_vzero(),sum1=sum0,upper0=sum0,upper1=sum0;
            for(unsigned base=0;base<k;base+=128) {
                HVX_VectorPair h0,l0,u0,h1,l1,u1;
                if(!c->a16_input&&pair<rows){h0=Q6_Wh_vunpack_Vb(*(const HVX_Vector*)(quant+(size_t)r0*quant_stride+base));l0=Q6_Ww_vunpack_Vh(Q6_V_lo_W(h0));u0=Q6_Ww_vunpack_Vh(Q6_V_hi_W(h0));}
                if(!c->a16_input&&pair+1<rows){h1=Q6_Wh_vunpack_Vb(*(const HVX_Vector*)(quant+(size_t)r1*quant_stride+base));l1=Q6_Ww_vunpack_Vh(Q6_V_lo_W(h1));u1=Q6_Ww_vunpack_Vh(Q6_V_hi_W(h1));}
                HVX_Vector zero=Q6_V_vzero();
                HVX_Vector q0[4],q1[4];
                if(!c->a16_input){
                    q0[0]=pair<rows?Q6_V_lo_W(l0):zero;q0[1]=pair<rows?Q6_V_hi_W(l0):zero;q0[2]=pair<rows?Q6_V_lo_W(u0):zero;q0[3]=pair<rows?Q6_V_hi_W(u0):zero;
                    q1[0]=pair+1<rows?Q6_V_lo_W(l1):zero;q1[1]=pair+1<rows?Q6_V_hi_W(l1):zero;q1[2]=pair+1<rows?Q6_V_lo_W(u1):zero;q1[3]=pair+1<rows?Q6_V_hi_W(u1):zero;
                }
                for(unsigned g=0;g<4;++g) {
                    unsigned group=base/32+g;HVX_Vector i0=pair<rows?(c->a16_input?a16_group_integer(c,r0,group,groups,e0):a_integer(scales,q0[g],r0,group,scale_stride,e0)):zero;
                    HVX_Vector i1=pair+1<rows?(c->a16_input?a16_group_integer(c,r1,group,groups,e1):a_integer(scales,q1[g],r1,group,scale_stride,e1)):zero;HVX_VectorPred carry0=Q6_Q_vsetq_R(0),carry1=Q6_Q_vsetq_R(0);
                    sum0=Q6_Vw_vadd_VwVwQ_carry(sum0,i0,&carry0);upper0=Q6_Vw_vadd_VwVwQ_carry(upper0,Q6_Vw_vasr_VwR(i0,31),&carry0);
                    sum1=Q6_Vw_vadd_VwVwQ_carry(sum1,i1,&carry1);upper1=Q6_Vw_vadd_VwVwQ_carry(upper1,Q6_Vw_vasr_VwR(i1,31),&carry1);
                    HVX_Vector hi0,hi1,lo0,lo1;
                    if(ashift==16){
                        hi0=Q6_Vw_vasr_VwR(Q6_Vw_vadd_VwVw(i0,Q6_V_vsplat_R(32768)),16);hi1=Q6_Vw_vasr_VwR(Q6_Vw_vadd_VwVw(i1,Q6_V_vsplat_R(32768)),16);
                        lo0=Q6_Vw_vsub_VwVw(i0,Q6_Vw_vasl_VwR(hi0,16));lo1=Q6_Vw_vsub_VwVw(i1,Q6_Vw_vasl_VwR(hi1,16));
                    }else if(ashift==7) {
                        hi0=Q6_Vw_vasr_VwR(Q6_Vw_vadd_VwVw(i0,Q6_V_vsplat_R(64)),7);hi1=Q6_Vw_vasr_VwR(Q6_Vw_vadd_VwVw(i1,Q6_V_vsplat_R(64)),7);
                        lo0=Q6_Vw_vsub_VwVw(Q6_Vw_vsub_VwVw(i0,Q6_Vw_vasl_VwR(hi0,7)),hi0);lo1=Q6_Vw_vsub_VwVw(Q6_Vw_vsub_VwVw(i1,Q6_Vw_vasl_VwR(hi1,7)),hi1);
                    }else {hi0=Q6_Vw_vasr_VwR(i0,8);hi1=Q6_Vw_vasr_VwR(i1,8);lo0=Q6_V_vand_VV(i0,Q6_V_vsplat_R(255));lo1=Q6_V_vand_VV(i1,Q6_V_vsplat_R(255));}
                    hi0=Q6_Vw_vadd_VwVw(hi0,Q6_V_vsplat_R(hb));hi1=Q6_Vw_vadd_VwVw(hi1,Q6_V_vsplat_R(hb));lo0=Q6_Vw_vadd_VwVw(lo0,Q6_V_vsplat_R(lb));lo1=Q6_Vw_vadd_VwVw(lo1,Q6_V_vsplat_R(lb));
                    uint16_t*at=dest+(size_t)group*1024+pair*32;
                    *(HVX_Vector*)at=Q6_Vh_vshuff_Vh(Q6_Vuh_vpack_VwVw_sat(hi1,hi0));*(HVX_Vector*)(at+plane)=Q6_Vh_vshuff_Vh(Q6_Vuh_vpack_VwVw_sat(lo1,lo0));
                }
            }
            uint32_t a[32] __attribute__((aligned(128))),b[32] __attribute__((aligned(128)));int32_t ah[32] __attribute__((aligned(128))),bh[32] __attribute__((aligned(128)));
            *(HVX_Vector*)a=sum0;*(HVX_Vector*)b=sum1;*(HVX_Vector*)ah=upper0;*(HVX_Vector*)bh=upper1;int64_t sa=0,sb=0;
            for(unsigned q=0;q<32;++q){sa+=(int64_t)ah[q]*4294967296ll+a[q];sb+=(int64_t)bh[q]*4294967296ll+b[q];}if(pair<rows)sums[r0]=sa;if(pair+1<rows)sums[r1]=sb;
        }
    }
    c->fullk_verified_a=batch*k;return 0;
}

typedef struct {
    q6_hvx*owner; q6_hvx local;const q6_tensor*t;unsigned batch,first,last,main;int error;
    uint16_t*packed;int*exponents;unsigned*biases;int64_t*sums;worker_synctoken_t*sync;
} a16_pack_job;
static void a16_pack_worker(void*argument){
    a16_pack_job*j=argument;q6_hvx*c=j->owner;
    if(!j->main&&!c->worker_locked){j->error=qurt_hvx_lock(QURT_HVX_MODE_128B);if(j->error){worker_pool_synctoken_jobdone(j->sync);return;}c->worker_locked=1;}
    j->error=prepare_a_direct_region(&j->local,j->t,j->batch,j->packed,j->exponents,j->biases,j->sums,j->first,j->last);
    if(!j->main&&!c->retain_hvx){qurt_hvx_unlock();c->worker_locked=0;}
    worker_pool_synctoken_jobdone(j->sync);
}
static int prepare_a_direct(q6_hvx*c,const q6_tensor*t,unsigned batch,uint16_t*packed,int*exponents,unsigned*biases,int64_t*sums){
    unsigned tiles=(batch+31)/32;
    if(!c->a16_input||!c->a16_parallel_pack||tiles<2)return prepare_a_direct_region(c,t,batch,packed,exponents,biases,sums,0,tiles);
    /* Context copies contain metadata only. Keep them off the graph stack;
     * each HVX owns disjoint complete query tiles and exponent-map rows. */
    a16_pack_job*jobs=calloc(2,sizeof(*jobs));if(!jobs)return -100;
    worker_synctoken_t sync;worker_pool_synctoken_init(&sync,2);
    for(unsigned i=0;i<2;i++){
        a16_pack_job*j=jobs+i;j->owner=c;j->local=*c;j->local.a16_quant_values=0;j->local.fullk_peak_a_precision=0;
        j->t=t;j->batch=batch;j->first=tiles*i/2;j->last=tiles*(i+1)/2;j->main=i==1;j->packed=packed;j->exponents=exponents;j->biases=biases;j->sums=sums;j->sync=&sync;
    }
    worker_pool_job_t task={a16_pack_worker,jobs};if(worker_pool_submit(c->pool,task)){jobs[0].main=1;a16_pack_worker(jobs);}
    a16_pack_worker(jobs+1);worker_pool_synctoken_wait(&sync);
    int error=jobs[0].error?jobs[0].error:jobs[1].error;
    if(!error){
        c->fullk_a22_rows=c->fullk_a24_rows=0;
        for(unsigned i=0;i<2;i++){
            q6_hvx*local=&jobs[i].local;c->fullk_a22_rows+=local->fullk_a22_rows;c->fullk_a24_rows+=local->fullk_a24_rows;
            if(local->fullk_peak_a_precision>c->fullk_peak_a_precision)c->fullk_peak_a_precision=local->fullk_peak_a_precision;
            if(!c->a16_quant_values||local->a16_min_exponent<c->a16_min_exponent)c->a16_min_exponent=local->a16_min_exponent;
            if(!c->a16_quant_values||local->a16_max_exponent>c->a16_max_exponent)c->a16_max_exponent=local->a16_max_exponent;
            c->a16_quant_values+=local->a16_quant_values;
            for(unsigned q=jobs[i].first;q<jobs[i].last;q++)c->fullk_a_shift[q]=local->fullk_a_shift[q];
        }
        c->fullk_verified_a=batch*t->cols;c->a16_parallel_calls++;
    }
    free(jobs);return error;
}
