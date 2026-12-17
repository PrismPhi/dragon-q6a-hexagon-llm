/* Research-only exact radix256 HMX GEMM. No change to learned/activation
 * quantization: original A8/F16 and W4/F16 values are integer dyadics.
 * Each output row chooses a lossless binary exponent. Almost all tested W
 * rows fit two signed-byte digits; exceptional rows get three, with no loss.
 * Exact signed64 sums round once to F32. Normal forward is not enabled. */
#include "q6-hvx.h"
#include "q6-vector.h"
#include "q6-fullk-fixed96.h"
#include "q6-integer64.h"
#include "hmx_v68_inline.h"

#include <HAP_perf.h>
#include <qurt.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef struct fullk16_cache {
    const void *model;const q6_tensor *tensor;
    unsigned tiles,good_tiles,bad_rows,rows,padded,k;
    uint8_t *codes;size_t bytes;int *exponents;unsigned *row_map;
    size_t *offsets;HVX_Vector *columns;
    unsigned implementation;uint8_t *digits,*kara;
    struct fullk16_cache **children; q6_tensor *views;unsigned count,accumulate,accum_batch;
} fullk16_cache;
static void copy128(void*d,const void*s,size_t bytes) {
    for(size_t o=0;o<bytes;o+=128) {
        if(!(o&2047)&&o+4096<bytes)Q6_l2fetch_AP((void*)((const uint8_t*)s+o+4096),Q6_P_combine_RR(128,Q6_R_combine_RlRl(128,16)));
        *(HVX_Vector*)((uint8_t*)d+o)=*(const HVX_UVector*)((const uint8_t*)s+o);
    }
}
#include "q6-a16-apack.inc"
static unsigned horizontal_or(HVX_Vector x) {
    for(unsigned s=4;s<128;s<<=1)x=Q6_V_vor_VV(x,Q6_V_vror_VR(x,s));
    return Q6_R_vextract_VR(x,0);
}
static uint32_t maximum_bits(const float*x,unsigned k) {
    HVX_Vector m=Q6_V_vzero();
    for(unsigned c=0;c<k;c+=32)m=Q6_Vw_vmax_VwVw(m,Q6_V_vand_VV(*(const HVX_Vector*)(x+c),Q6_V_vsplat_R(0x7fffffff)));
    for(unsigned s=4;s<128;s<<=1)m=Q6_Vw_vmax_VwVw(m,Q6_V_vror_VR(m,s));
    return Q6_R_vextract_VR(m,0);
}
/* Returns an exponent ONLY if every exact original float is integral after
 * scaling and below 2^precision. No rounding of a value is permitted. */
static int choose_exponent(const float*x,unsigned k,unsigned precision,int *exponent) {
    uint32_t maximum=maximum_bits(x,k);int maxe=maximum>>23;
    if(maxe==255)return -1;
    *exponent=(int)precision+126-maxe;
    HVX_Vector bad=Q6_V_vzero(),zero=bad;
    for(unsigned c=0;c<k;c+=32) {
        HVX_Vector bits=Q6_V_vand_VV(*(const HVX_Vector*)(x+c),Q6_V_vsplat_R(0x7fffffff));
        HVX_Vector e=Q6_Vuw_vlsr_VuwR(bits,23),m=Q6_V_vor_VV(Q6_V_vand_VV(bits,Q6_V_vsplat_R(0x7fffff)),Q6_V_vsplat_R(0x800000));
        HVX_Vector s=Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(maxe+24-(int)precision),e),zero),Q6_V_vsplat_R(31));
        HVX_Vector mask=Q6_Vw_vsub_VwVw(Q6_Vw_vasl_VwVw(Q6_V_vsplat_R(1),s),Q6_V_vsplat_R(1));
        bad=Q6_V_vor_VV(bad,Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(bits,zero),zero,Q6_V_vand_VV(m,mask)));
    }
    return horizontal_or(bad)?-1:0;
}
static HVX_Vector scaled_integer(HVX_Vector f,int exponent) {
    HVX_Vector z=Q6_V_vzero(),b=Q6_V_vand_VV(f,Q6_V_vsplat_R(0x7fffffff)),s=Q6_Vw_vasr_VwR(f,31);
    HVX_Vector e=Q6_Vw_vadd_VwVw(Q6_Vuw_vlsr_VuwR(b,23),Q6_V_vsplat_R(exponent-150));
    HVX_Vector m=Q6_V_vor_VV(Q6_V_vand_VV(b,Q6_V_vsplat_R(0x7fffff)),Q6_V_vsplat_R(0x800000));
    HVX_Vector i=Q6_Vw_vasl_VwVw(m,e);i=Q6_Vw_vsub_VwVw(Q6_V_vxor_VV(i,s),s);
    return Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(b,z),z,i);
}
static size_t cache_size(const fullk16_cache*p){
    if(!p)return 0;
    if(p->implementation==4){size_t bytes=sizeof(*p)+(size_t)p->count*(sizeof(q6_tensor)+sizeof(void*));for(unsigned i=0;i<p->count;i++)bytes+=cache_size(p->children[i]);return bytes;}
    unsigned chunks=p->implementation>=3?p->k/32+1:(p->k+255)/256;
    return sizeof(*p)+p->bytes+(size_t)p->padded*8+(size_t)p->tiles*(sizeof(size_t)+2+3*chunks*128);
}
static void cache_account(q6_hvx*c){
    c->fullk_bytes=cache_size(c->fullk16_cache);
    for(unsigned i=0;i<2;i++)c->fullk_bytes+=cache_size(c->fullk16_parked[i]);
    if(c->fullk_bytes>c->fullk_cache_peak)c->fullk_cache_peak=c->fullk_bytes;
}
static void free_cache(fullk16_cache*p){
    if(!p)return;
    if(p->children)for(unsigned i=0;i<p->count;i++)free_cache(p->children[i]);free(p->children);free(p->views);
    free(p->codes);free(p->exponents);free(p->row_map);free(p->offsets);free(p->columns);free(p->digits);free(p->kara);free(p);
}
static void clear_current(q6_hvx*c){free_cache(c->fullk16_cache);c->fullk16_cache=NULL;cache_account(c);}
void q6_fullk16_clear(q6_hvx*c){
    clear_current(c);
    for(unsigned i=0;i<2;i++){c->fullk16_cache=c->fullk16_parked[i];c->fullk16_parked[i]=NULL;clear_current(c);}
    c->fullk16_victim=0;cache_account(c);
}
static fullk16_cache*select_cache(q6_hvx*c,const void*model,const q6_tensor*t,unsigned implementation){
    fullk16_cache*p=c->fullk16_cache;
    if(p&&p->model==model&&p->tensor==t&&p->implementation==implementation)return p;
    if(c->fullk_runtime&&c->prefill_active){
        for(unsigned i=0;i<2;i++){
            fullk16_cache*q=c->fullk16_parked[i];
            if(q&&q->model==model&&q->tensor==t&&q->implementation==implementation){c->fullk16_parked[i]=p;c->fullk16_cache=q;return q;}
        }
        if(p){
            unsigned slot=2;for(unsigned i=0;i<2;i++)if(!c->fullk16_parked[i]){slot=i;break;}
            if(slot==2){slot=c->fullk16_victim++%2;fullk16_cache*old=c->fullk16_parked[slot];c->fullk16_parked[slot]=NULL;c->fullk16_cache=old;clear_current(c);}
            c->fullk16_parked[slot]=p;c->fullk16_cache=NULL;
        }
    }
    return NULL;
}
static int prepare_w(q6_hvx*c,const void*model,const q6_tensor*t) {
    fullk16_cache*p=c->fullk16_cache;if(p&&p->implementation==0&&p->model==model&&p->tensor==t)return 0;
    clear_current(c);p=calloc(1,sizeof(*p));float*b=memalign(128,(size_t)t->rows*t->cols*4);
    int*exp=malloc(t->rows*sizeof(int));unsigned*good=malloc(t->rows*4),*bad=malloc(t->rows*4);
    if(!p||!b||!exp||!good||!bad){free(p);free(b);free(exp);free(good);free(bad);return -100;}
    unsigned ng=0,nb=0;int error=0;
    for(unsigned row=0;row<t->rows;++row) {
        float*x=b+(size_t)row*t->cols;q6_row(model,t,row,x);
        if(!choose_exponent(x,t->cols,15,exp+row))good[ng++]=row;
        else if(!choose_exponent(x,t->cols,23,exp+row))bad[nb++]=row;
        else {error=-105;break;}
    }
    if(error){free(p);free(b);free(exp);free(good);free(bad);return error;}
    p->model=model;p->tensor=t;p->k=t->cols;p->rows=t->rows;p->bad_rows=nb;p->good_tiles=(ng+31)/32;
    p->tiles=p->good_tiles+(nb+31)/32;p->padded=p->tiles*32;
    p->bytes=((size_t)p->good_tiles*2+(p->tiles-p->good_tiles)*3)*t->cols*32;
    p->codes=memalign(128,p->bytes);p->exponents=memalign(128,p->padded*4);p->row_map=malloc(p->padded*4);p->offsets=malloc(p->tiles*sizeof(size_t));
    unsigned chunks=(t->cols+255)/256;p->columns=memalign(128,(size_t)p->tiles*3*chunks*128);
    if(!p->codes||!p->exponents||!p->row_map||!p->offsets||!p->columns){c->fullk16_cache=p;clear_current(c);free(b);free(exp);free(good);free(bad);return -100;}
    memset(p->codes,0,p->bytes);memset(p->exponents,0,p->padded*4);memset(p->columns,0,(size_t)p->tiles*3*chunks*128);
    size_t offset=0;unsigned kt=t->cols/32;
    static const int32_t offsets_data[32] __attribute__((aligned(128)))={0,128,256,384,512,640,768,896};
    HVX_Vector offsets=*(const HVX_Vector*)offsets_data;HVX_VectorPred eight=Q6_Q_vsetq_R(32);uint8_t*scatter=c->vtcm;
    for(unsigned tile=0;tile<p->tiles;++tile) {
        unsigned digits=tile<p->good_tiles?2:3;p->offsets[tile]=offset;size_t plane=(size_t)kt*1024;
        for(unsigned col=0;col<32;++col) {
            unsigned index=tile<p->good_tiles?tile*32+col:(tile-p->good_tiles)*32+col;
            unsigned row=index<(tile<p->good_tiles?ng:nb)?(tile<p->good_tiles?good[index]:bad[index]):UINT32_MAX;
            p->row_map[tile*32+col]=row;p->exponents[tile*32+col]=row!=UINT32_MAX?exp[row]:0;
        }
        for(unsigned block=0;block<kt;++block) {
            for(unsigned col=0;col<32;++col) {
                unsigned row=p->row_map[tile*32+col];HVX_Vector value=row==UINT32_MAX?Q6_V_vzero():scaled_integer(*(const HVX_Vector*)(b+(size_t)row*t->cols+block*32),exp[row]);
                for(unsigned digit=0;digit<digits;++digit) {
                    HVX_Vector code=Q6_Vw_vasr_VwR(value,digit*8);
                    if(digit+1<digits)code=Q6_Vw_vsub_VwVw(Q6_V_vand_VV(code,Q6_V_vsplat_R(255)),Q6_V_vsplat_R(128));
                    HVX_Vector half=Q6_Vh_vpack_VwVw_sat(code,code),bytes=Q6_Vb_vpack_VhVh_sat(half,half);
                    Q6_vscatter_QRMVwV(eight,(int)(uintptr_t)(scatter+digit*1024),1023,Q6_Vw_vadd_VwVw(offsets,Q6_V_vsplat_R(col*4)),bytes);
                }
            }
            void*marker=c->vtcm+14*1024;asm volatile("vmem(%0+#0):scatter_release"::"r"(marker):"memory");*(const volatile HVX_Vector*)marker;
            for(unsigned digit=0;digit<digits;++digit)copy128(p->codes+offset+digit*plane+(size_t)block*1024,scatter+digit*1024,1024);
        }
        for(unsigned digit=0;digit<digits;++digit)for(unsigned chunk=0;chunk<chunks;++chunk) {
            HVX_Vector sum=Q6_V_vzero();unsigned first=chunk*8,last=first+8;if(last>kt)last=kt;
            for(unsigned block=first;block<last;++block)for(unsigned v=0;v<8;++v)sum=Q6_Vw_vadd_VwVw(sum,Q6_Vw_vrmpy_VbVb(*(const HVX_Vector*)(p->codes+offset+digit*plane+(size_t)block*1024+v*128),Q6_Vb_vsplat_R(1)));
            p->columns[((size_t)tile*3+digit)*chunks+chunk]=sum;
        }
        offset+=digits*plane;
    }
    c->fullk16_cache=p;c->fullk_w16_rows=ng;cache_account(c);c->fullk_verified_w=t->rows*t->cols;
    free(b);free(exp);free(good);free(bad);return 0;
}
#include "q6-fullk16-wpack.inc"
static int prepare_a(q6_hvx*c,const q6_tensor*t,unsigned batch,uint16_t*packed,int*exps,unsigned*biases,int64_t*sums) {
    unsigned k=t->cols,mt=(batch+31)/32,kt=k/32;
    float*a=memalign(128,(size_t)batch*k*4);if(!a)return -100;
    unsigned nonhalf=0;
    for(unsigned r=0;r<batch;++r)for(unsigned col=0;col<k;col+=128) {
        HVX_VectorPair h=Q6_Wh_vunpack_Vb(*(const HVX_Vector*)(c->quant+(size_t)r*k+col));
        HVX_VectorPair l=Q6_Ww_vunpack_Vh(Q6_V_lo_W(h)),u=Q6_Ww_vunpack_Vh(Q6_V_hi_W(h));HVX_Vector v[4]={Q6_V_lo_W(l),Q6_V_hi_W(l),Q6_V_lo_W(u),Q6_V_hi_W(u)};
        for(unsigned g=0;g<4;++g) {
            uint32_t bits;memcpy(&bits,c->scales+(size_t)r*(k/32)+col/32+g,4);unsigned mag=bits&0x7fffffff,e=mag>>23,m=((mag&0x7fffff)>>13)|1024;nonhalf|=mag&8191;
            HVX_Vector i=Q6_Vw_vmpyie_VwVuh(v[g],Q6_V_vsplat_R(m));HVX_Vector f=q6_int_float(i),ab=Q6_V_vand_VV(f,Q6_V_vsplat_R(0x7fffffff));
            f=Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(ab,Q6_V_vzero()),f,Q6_Vw_vadd_VwVw(f,Q6_V_vsplat_R((e-137u)*8388608u)));
            *(HVX_Vector*)(a+(size_t)r*k+col+g*32)=mag?f:Q6_V_vzero();
        }
    }
    if(nonhalf){free(a);return -104;}
    c->fullk_a22_rows=c->fullk_a24_rows=0;
    unsigned chosen[256];if(batch>256){free(a);return -100;}
    for(unsigned r=0;r<batch;++r) {
        chosen[r]=21;
        if(c->fullk_probe>=6) {
            for(chosen[r]=16;chosen[r]<=23;++chosen[r])if(!choose_exponent(a+(size_t)r*k,k,chosen[r],exps+r))break;
            if(chosen[r]>23){free(a);return -106;}
        }else if(choose_exponent(a+(size_t)r*k,k,21,exps+r)) {
            chosen[r]=23;if(choose_exponent(a+(size_t)r*k,k,23,exps+r)){free(a);return -106;}
        }
        if(chosen[r]<=21)c->fullk_a22_rows++;
        c->fullk_a24_rows++;
    }
    for(unsigned tile=0;tile<mt;++tile) {
        unsigned rows=batch-tile*32<32?batch-tile*32:32,bias=0;
        for(unsigned r=0;r<rows;++r){unsigned need=1u<<(chosen[tile*32+r]-8);if(need>bias)bias=need;}
        if(c->fullk_probe>=11&&bias<=8192)bias=(bias*2)|((bias*2+64)<<16);
        biases[tile]=bias;unsigned hb=bias&65535,lb=bias>>16;size_t plane=(size_t)kt*1024;uint16_t*base=packed+(size_t)tile*plane*2;
        for(unsigned r=0;r<rows;++r) {
            HVX_Vector sum=Q6_V_vzero();for(unsigned col=0;col<k;col+=32)sum=Q6_Vw_vadd_VwVw(sum,scaled_integer(*(const HVX_Vector*)(a+(size_t)(tile*32+r)*k+col),exps[tile*32+r]));
            int32_t lanes[32] __attribute__((aligned(128)));*(HVX_Vector*)lanes=sum;int64_t total=0;for(unsigned q=0;q<32;++q)total+=lanes[q];sums[tile*32+r]=total;
        }
        for(unsigned block=0;block<kt;++block)for(unsigned r=0;r<32;r+=2) {
            HVX_Vector i[2];for(unsigned q=0;q<2;++q)i[q]=r+q<rows?scaled_integer(*(const HVX_Vector*)(a+(size_t)(tile*32+r+q)*k+block*32),exps[tile*32+r+q]):Q6_V_vzero();
            HVX_Vector hi[2],low[2];
            for(unsigned q=0;q<2;++q) {
                if(lb){hi[q]=Q6_Vw_vasr_VwR(Q6_Vw_vadd_VwVw(i[q],Q6_V_vsplat_R(64)),7);low[q]=Q6_Vw_vsub_VwVw(Q6_Vw_vsub_VwVw(i[q],Q6_Vw_vasl_VwR(hi[q],7)),hi[q]);}
                else {hi[q]=Q6_Vw_vasr_VwR(i[q],8);low[q]=Q6_V_vand_VV(i[q],Q6_V_vsplat_R(255));}
                hi[q]=Q6_Vw_vadd_VwVw(hi[q],Q6_V_vsplat_R(hb));low[q]=Q6_Vw_vadd_VwVw(low[q],Q6_V_vsplat_R(lb));
            }
            uint16_t*dest=base+(size_t)block*1024+r*32;
            /* bias32768 can reach65535: unsigned packing is required. */
            *(HVX_Vector*)dest=Q6_Vh_vshuff_Vh(Q6_Vuh_vpack_VwVw_sat(hi[1],hi[0]));
            *(HVX_Vector*)(dest+plane)=Q6_Vh_vshuff_Vh(Q6_Vuh_vpack_VwVw_sat(low[1],low[0]));
        }
    }
    c->fullk_verified_a=batch*k;free(a);return 0;
}
#include "q6-fullk16-apack.inc"
static inline void add32_shift(HVX_Vector*lo,HVX_Vector*hi,HVX_Vector value,unsigned shift) {
    HVX_Vector dl=Q6_Vw_vasl_VwR(value,shift),dh=shift?Q6_Vw_vasr_VwR(value,32-shift):Q6_Vw_vasr_VwR(value,31);
    HVX_Vector next=Q6_Vw_vadd_VwVw(*lo,dl),carry=Q6_V_vand_QR(Q6_Q_vcmp_gt_VuwVuw(*lo,next),1);
    *hi=Q6_Vw_vadd_VwVw(Q6_Vw_vadd_VwVw(*hi,dh),carry);*lo=next;
}
static __attribute__((noinline)) void finish_tile(fullk16_cache*restrict p,HVX_Vector*restrict acc,unsigned tile,unsigned tr,unsigned rows,const int*restrict ae,float*restrict out,size_t ys){
    const unsigned mode=p->accumulate,batch=p->accum_batch;
    const unsigned*restrict map=p->row_map+tile*32;
    const unsigned first=map[0],contiguous=first!=UINT32_MAX&&map[31]==first+31;
    const HVX_Vector we=*(const HVX_Vector*)(p->exponents+tile*32);
    float*restrict base=out+(mode>=2?((size_t)tile*batch+tr)*32:(size_t)tr*ys);
    const unsigned step=mode>=2?32:ys;
    for(unsigned r=0;r<rows;r++){
        float*dest=base+(size_t)r*step;
        HVX_Vector exponent=Q6_Vw_vadd_VwVw(we,Q6_V_vsplat_R(ae[tr+r]));
        if(mode==3){
            HVX_Vector value=q6_int64_qfloat(acc[r],acc[32+r],exponent);
            *(HVX_UVector*)dest=Q6_Vqf32_vadd_Vqf32Vqf32(*(const HVX_UVector*)dest,value);continue;
        }
        HVX_Vector f=gq_fixed96_float(acc[r],acc[32+r],Q6_Vw_vasr_VwR(acc[32+r],31),0);
        HVX_Vector ab=Q6_V_vand_VV(f,Q6_V_vsplat_R(0x7fffffff));
        HVX_Vector value=Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(ab,Q6_V_vzero()),f,Q6_Vw_vsub_VwVw(f,Q6_Vw_vasl_VwR(exponent,23)));
        if(mode>=2){*(HVX_UVector*)dest=Q6_Vqf32_vadd_Vqf32Vsf(*(const HVX_UVector*)dest,value);}
        else if(contiguous){if(mode)value=Q6_Vqf32_vadd_Vqf32Vsf(*(const HVX_UVector*)(dest+first),value);*(HVX_UVector*)(dest+first)=value;}
        else{float temporary[32] __attribute__((aligned(128)));*(HVX_Vector*)temporary=value;for(unsigned col=0;col<32;col++)if(map[col]!=UINT32_MAX)dest[map[col]]=temporary[col];}
    }
}
/* HMX's two 16-bit stores can be joined directly with a halfword
 * shuffle. This preserves all 32 bits without sign unpack/shift/or pairs. */
static inline __attribute__((always_inline)) HVX_VectorPair raw_pair(const uint16_t*upper,const uint16_t*lower,unsigned pair){
    return Q6_W_vshuff_VVR(Q6_Vh_vdeal_Vh(((const HVX_Vector*)upper)[pair]),Q6_Vh_vdeal_Vh(((const HVX_Vector*)lower)[pair]),-2);
}
static inline __attribute__((always_inline)) void add_signed32(HVX_Vector*lo,HVX_Vector*hi,HVX_Vector value){
    HVX_VectorPred carry=Q6_Q_vsetq_R(0);
    *lo=Q6_Vw_vadd_VwVwQ_carry(*lo,value,&carry);
    *hi=Q6_Vw_vadd_VwVwQ_carry(*hi,Q6_Vw_vasr_VwR(value,31),&carry);
}
static void consume64(HVX_Vector*restrict lo,HVX_Vector*restrict hi,const uint16_t*restrict upper,const uint16_t*restrict lower,HVX_Vector column,unsigned rows){
    for(unsigned pair=0;pair<rows/2;pair++){
        HVX_VectorPair raw=raw_pair(upper,lower,pair);
        HVX_Vector a=lo[pair*2],b=hi[pair*2],c=lo[pair*2+1],d=hi[pair*2+1];
        add_signed32(&a,&b,Q6_Vw_vsub_VwVw(Q6_V_lo_W(raw),column));
        add_signed32(&c,&d,Q6_Vw_vsub_VwVw(Q6_V_hi_W(raw),column));
        lo[pair*2]=a;hi[pair*2]=b;lo[pair*2+1]=c;hi[pair*2+1]=d;
    }
    if(rows&1){unsigned r=rows-1;HVX_Vector a=lo[r],b=hi[r];add_signed32(&a,&b,Q6_Vw_vsub_VwVw(Q6_V_lo_W(raw_pair(upper,lower,r/2)),column));lo[r]=a;hi[r]=b;}
}
static void consume32(HVX_Vector*restrict sums,const uint16_t*restrict upper,const uint16_t*restrict lower,HVX_Vector column,unsigned rows){
    for(unsigned pair=0;pair<rows/2;pair++){
        HVX_VectorPair raw=raw_pair(upper,lower,pair);
        sums[pair*2]=Q6_Vw_vadd_VwVw(sums[pair*2],Q6_Vw_vsub_VwVw(Q6_V_lo_W(raw),column));
        sums[pair*2+1]=Q6_Vw_vadd_VwVw(sums[pair*2+1],Q6_Vw_vsub_VwVw(Q6_V_hi_W(raw),column));
    }
    if(rows&1){unsigned r=rows-1;sums[r]=Q6_Vw_vadd_VwVw(sums[r],Q6_Vw_vsub_VwVw(Q6_V_lo_W(raw_pair(upper,lower,r/2)),column));}
}
static void consume_special(HVX_Vector*acc,const uint16_t*upper,const uint16_t*lower,HVX_Vector column,unsigned kind,unsigned rows){
    if(kind==0)consume64(acc,acc+32,upper,lower,column,rows);
    else if(kind==1)consume64(acc+64,acc+96,upper,lower,column,rows);
    else consume32(acc+128,upper,lower,column,rows);
}
static inline __attribute__((always_inline)) void post_add(HVX_Vector*lo,HVX_Vector*hi,HVX_Vector value,unsigned shift){
    HVX_Vector dl=Q6_Vw_vasl_VwR(value,shift),dh=shift?Q6_Vw_vasr_VwR(value,32-shift):Q6_Vw_vasr_VwR(value,31);
    HVX_VectorPred carry=Q6_Q_vsetq_R(0);*lo=Q6_Vw_vadd_VwVwQ_carry(*lo,dl,&carry);*hi=Q6_Vw_vadd_VwVwQ_carry(*hi,dh,&carry);
}
static inline __attribute__((always_inline)) void post_code(HVX_Vector*lo,HVX_Vector*hi,HVX_Vector value,unsigned code){
    if(code&0x80000000u)value=Q6_Vw_vsub_VwVw(Q6_V_vzero(),value);
    post_add(lo,hi,value,code&31);if((code>>5)&31)post_add(lo,hi,value,((code>>5)&31)-1);
}
#define DEFINE_POST(NAME,CODE) \
static void NAME(HVX_Vector*restrict acc,const uint16_t*restrict upper,const uint16_t*restrict lower,HVX_Vector column,unsigned rows){ \
    for(unsigned pair=0;pair<rows/2;pair++){ \
        HVX_VectorPair raw=raw_pair(upper,lower,pair);HVX_Vector al=acc[2*pair],ah=acc[32+2*pair],bl=acc[2*pair+1],bh=acc[32+2*pair+1]; \
        post_code(&al,&ah,Q6_Vw_vsub_VwVw(Q6_V_lo_W(raw),column),CODE);post_code(&bl,&bh,Q6_Vw_vsub_VwVw(Q6_V_hi_W(raw),column),CODE); \
        acc[2*pair]=al;acc[32+2*pair]=ah;acc[2*pair+1]=bl;acc[32+2*pair+1]=bh; \
    } \
    if(rows&1){unsigned r=rows-1;HVX_Vector lo=acc[r],hi=acc[32+r];post_code(&lo,&hi,Q6_Vw_vsub_VwVw(Q6_V_lo_W(raw_pair(upper,lower,r/2)),column),CODE);acc[r]=lo;acc[32+r]=hi;} \
}
DEFINE_POST(post_s0,0)
DEFINE_POST(post_s8,8)
DEFINE_POST(post_s16,16)
DEFINE_POST(post_s24,24)
DEFINE_POST(post_129,256)
DEFINE_POST(post_33024,520)
DEFINE_POST(post_8454144,784)
DEFINE_POST(post_16512,270)
DEFINE_POST(post_negative128,0x80000007u)
DEFINE_POST(post_129sum,39)
#undef DEFINE_POST
static void consume_chunk(HVX_Vector*,const uint16_t*,const uint16_t*,HVX_Vector,unsigned,unsigned);
static void consume_direct(HVX_Vector*acc,const uint16_t*upper,const uint16_t*lower,HVX_Vector column,unsigned code,unsigned rows){
    switch(code){
        case 0:post_s0(acc,upper,lower,column,rows);break;
        case 8:post_s8(acc,upper,lower,column,rows);break;
        case 16:post_s16(acc,upper,lower,column,rows);break;
        case 24:post_s24(acc,upper,lower,column,rows);break;
        case 256:post_129(acc,upper,lower,column,rows);break;
        case 520:post_33024(acc,upper,lower,column,rows);break;
        case 784:post_8454144(acc,upper,lower,column,rows);break;
        case 270:post_16512(acc,upper,lower,column,rows);break;
        case 0x80000007u:post_negative128(acc,upper,lower,column,rows);break;
        case 39:post_129sum(acc,upper,lower,column,rows);break;
        default:consume_chunk(acc,upper,lower,column,code,rows);break;
    }
}
static void consume_chunk(HVX_Vector*acc,const uint16_t*upper,const uint16_t*lower,HVX_Vector column,unsigned shift,unsigned rows) {
    for(unsigned pair=0;pair<(rows+1)/2;++pair) {
        HVX_VectorPair h=Q6_Ww_vunpack_Vh(Q6_Vh_vdeal_Vh(((const HVX_Vector*)upper)[pair]));
        HVX_VectorPair l=Q6_Wuw_vunpack_Vuh(Q6_Vh_vdeal_Vh(((const HVX_Vector*)lower)[pair]));
        for(unsigned q=0;q<2&&pair*2+q<rows;++q) {
            HVX_Vector high=q?Q6_V_hi_W(h):Q6_V_lo_W(h),low=q?Q6_V_hi_W(l):Q6_V_lo_W(l);
            HVX_Vector exact=Q6_Vw_vsub_VwVw(Q6_V_vor_VV(Q6_Vw_vasl_VwR(high,16),low),column);unsigned r=pair*2+q;
            if(shift&0x40000000u) {
                unsigned kind=(shift>>16)&3;
                if(kind==0)add32_shift(acc+r,acc+32+r,exact,0);
                else if(kind==1)add32_shift(acc+64+r,acc+96+r,exact,0);
                else acc[128+r]=Q6_Vw_vadd_VwVw(acc[128+r],exact);
                continue;
            }
            if(shift&0x80000000u)exact=Q6_Vw_vsub_VwVw(Q6_V_vzero(),exact);
            add32_shift(acc+r,acc+32+r,exact,shift&31);
            if((shift>>5)&31)add32_shift(acc+r,acc+32+r,exact,((shift>>5)&31)-1);
        }
    }
}
/* H and L are exact signed64, S exact signed32: |S|<=64*128*8192.
 * Form the radix129 result once per K panel rather than shifting every
 * chunk: P=(H<<14)+((H+S-L)<<7)+S. */
static void combine_hls(fullk16_cache*p,HVX_Vector*acc,unsigned tile,unsigned tr,unsigned rows,const uint32_t*oldlo,const uint32_t*oldhi,int first) {
    for(unsigned r=0;r<rows;++r) {
        HVX_Vector hl=acc[r],hh=acc[32+r],ll=acc[64+r],lh=acc[96+r],sv=acc[128+r];
        HVX_Vector borrow=Q6_V_vand_QR(Q6_Q_vcmp_gt_VuwVuw(ll,hl),1);
        HVX_Vector tl=Q6_Vw_vsub_VwVw(hl,ll),th=Q6_Vw_vsub_VwVw(Q6_Vw_vsub_VwVw(hh,lh),borrow);add32_shift(&tl,&th,sv,0);
        HVX_Vector pl=Q6_Vw_vasl_VwR(hl,14),ph=Q6_V_vor_VV(Q6_Vw_vasl_VwR(hh,14),Q6_Vuw_vlsr_VuwR(hl,18));
        HVX_Vector dl=Q6_Vw_vasl_VwR(tl,7),dh=Q6_V_vor_VV(Q6_Vw_vasl_VwR(th,7),Q6_Vuw_vlsr_VuwR(tl,25));
        HVX_Vector next=Q6_Vw_vadd_VwVw(pl,dl),carry=Q6_V_vand_QR(Q6_Q_vcmp_gt_VuwVuw(pl,next),1);
        pl=next;ph=Q6_Vw_vadd_VwVw(Q6_Vw_vadd_VwVw(ph,dh),carry);add32_shift(&pl,&ph,sv,0);
        if(!first){size_t i=(size_t)(tr+r)*p->padded+tile*32;HVX_Vector a=*(const HVX_Vector*)(oldlo+i),b=*(const HVX_Vector*)(oldhi+i);next=Q6_Vw_vadd_VwVw(pl,a);carry=Q6_V_vand_QR(Q6_Q_vcmp_gt_VuwVuw(pl,next),1);pl=next;ph=Q6_Vw_vadd_VwVw(Q6_Vw_vadd_VwVw(ph,b),carry);}
        acc[r]=pl;acc[32+r]=ph;
    }
}
static void start_tile(fullk16_cache*p,HVX_Vector*acc,unsigned tile,unsigned tr,unsigned rows,unsigned digits,const int64_t*sums,const uint32_t*lo,const uint32_t*hi,int first,int special) {
    for(unsigned r=0;r<rows;++r) {
        if(special){acc[r]=acc[32+r]=acc[64+r]=acc[96+r]=acc[128+r]=Q6_V_vzero();continue;}
        if(first){int64_t v=sums[tr+r]*((p->kara&&p->kara[tile])?0:digits==2?128:32896);acc[r]=Q6_V_vsplat_R((uint32_t)v);acc[32+r]=Q6_V_vsplat_R((uint64_t)v>>32);}
        else {size_t index=(size_t)(tr+r)*p->padded+tile*32;acc[r]=*(const HVX_Vector*)(lo+index);acc[32+r]=*(const HVX_Vector*)(hi+index);}
    }
}
static void end_tile(fullk16_cache*p,HVX_Vector*acc,unsigned tile,unsigned tr,unsigned rows,const int*ae,float*out,size_t ys,uint32_t*lo,uint32_t*hi,int last,int first,int special) {
    if(special)combine_hls(p,acc,tile,tr,rows,lo,hi,first);
    if(last)finish_tile(p,acc,tile,tr,rows,ae,out,ys);
    else for(unsigned r=0;r<rows;++r){size_t index=(size_t)(tr+r)*p->padded+tile*32;*(HVX_Vector*)(lo+index)=acc[r];*(HVX_Vector*)(hi+index)=acc[32+r];}
}
typedef struct {
    HVX_Vector column;
    unsigned type,rows,shift,tile,tr,digits,first,last,special,row_first;
} fullk16_work;
typedef struct {
    q6_hvx*c;fullk16_cache*p;HVX_Vector*acc;const int64_t*sums;const int*ae;float*out;size_t ys;uint32_t *partial_lo,*partial_hi;
    fullk16_work*slots;unsigned mask;volatile uint32_t head,tail,stop;int error;uint64_t work_us;
    worker_synctoken_t sync;
} fullk16_pipe;
static unsigned reserve(fullk16_pipe*p) {
    unsigned ticket=__atomic_load_n(&p->head,__ATOMIC_RELAXED),spins=0;
    while(ticket-__atomic_load_n(&p->tail,__ATOMIC_ACQUIRE)>p->mask)if(!(++spins&255))asm volatile("nop");
    return ticket;
}
static void submit(fullk16_pipe*p,unsigned ticket) {__atomic_store_n(&p->head,ticket+1,__ATOMIC_RELEASE);}
static void drain(fullk16_pipe*p) {
    unsigned head=__atomic_load_n(&p->head,__ATOMIC_ACQUIRE),spins=0;
    while(__atomic_load_n(&p->tail,__ATOMIC_ACQUIRE)!=head)if(!(++spins&255))asm volatile("nop");
    if(p->error)for(unsigned i=0;i<=p->mask;++i)*(const volatile HVX_Vector*)(p->c->vtcm+i*4096);
}
static void fullk16_worker(void*argument) {
    fullk16_pipe*p=argument;q6_hvx*c=p->c;
    if(!c->worker_locked){p->error=qurt_hvx_lock(QURT_HVX_MODE_128B);if(!p->error)c->worker_locked=1;}
    unsigned tail=0,spins=0;
    for(;;) {
        unsigned head=__atomic_load_n(&p->head,__ATOMIC_ACQUIRE);
        if(tail==head){if(__atomic_load_n(&p->stop,__ATOMIC_ACQUIRE))break;if(!(++spins&255))asm volatile("nop");continue;}
        fullk16_work*w=p->slots+(tail&p->mask);uint64_t start=HAP_perf_get_time_us();
        if(!p->error) {
            if(w->type==0)start_tile(p->p,p->acc+w->row_first,w->tile,w->tr,w->rows,w->digits,p->sums,p->partial_lo,p->partial_hi,w->first,w->special);
            else if(w->type==1){
                const uint16_t*upper=(const uint16_t*)(c->vtcm+(tail&p->mask)*4096+w->row_first/2*128),*lower=upper+1024;
                if(c->fullk_probe>=21)consume_direct(p->acc+w->row_first,upper,lower,w->column,w->shift,w->rows);
                else if(c->fullk_probe>=15&&(w->shift&0x40000000u))consume_special(p->acc+w->row_first,upper,lower,w->column,(w->shift>>16)&3,w->rows);
                else consume_chunk(p->acc+w->row_first,upper,lower,w->column,w->shift,w->rows);
            }
            else end_tile(p->p,p->acc+w->row_first,w->tile,w->tr,w->rows,p->ae,p->out,p->ys,p->partial_lo,p->partial_hi,w->last,w->first,w->special);
        }
        p->work_us+=HAP_perf_get_time_us()-start;__atomic_store_n(&p->tail,++tail,__ATOMIC_RELEASE);
    }
    if(c->worker_locked&&!c->retain_hvx){qurt_hvx_unlock();c->worker_locked=0;}
    worker_pool_synctoken_jobdone(&p->sync);
}
static int panel_matmul(q6_hvx*,const void*,const q6_tensor*,float*,size_t,unsigned);
int q6_fullk16_matmul(q6_hvx*c,const void*model,const q6_tensor*t,float*out,size_t ys,unsigned batch) {
    if(c->fullk_probe==17||c->fullk_probe==18||c->fullk_probe==19)return panel_matmul(c,model,t,out,ys,batch);
    if(t->type!=4||t->group!=32||t->cols%128||t->rows%32||ys!=t->rows||t->cols>8192)return -100;
    unsigned mt=(batch+31)/32,kt=t->cols/32,chunks=(t->cols+255)/256;
    unsigned prefix_only=c->fullk_probe>=27;size_t saved_bytes=c->fullk_nosave?0:c->vtcm_bytes;
    if(prefix_only&&!c->fullk_nosave){
        uintptr_t base=(uintptr_t)c->vtcm,first=(uintptr_t)c->scratch;
        if(first<base||first-base>c->vtcm_bytes)return -100;saved_bytes=first-base;
    }
    size_t plane_a_words=(size_t)kt*1024+(c->a16_input?c->a16_plane_gap_bytes/2:0);
    void*saved=saved_bytes?memalign(128,saved_bytes):NULL;uint16_t*a=memalign(128,(size_t)mt*plane_a_words*4);
    fullk16_pipe pipe={0};int parallel=0;uint32_t *partial_lo=NULL,*partial_hi=NULL;
    int*ae=malloc(batch*4);unsigned*biases=malloc(mt*4);int64_t*sums=malloc(batch*8);
    int*group_exponents=c->a16_input&&c->a16_group_size==32?malloc((size_t)batch*kt*4):NULL;
    if((saved_bytes&&!saved)||!a||!ae||!biases||!sums||(c->a16_input&&c->a16_group_size==32&&!group_exponents)){free(saved);free(a);free(ae);free(biases);free(sums);free(group_exponents);return -100;}
    unsigned wide_any=0,any_kara_a=0;for(unsigned q=0;q<mt;q++)c->fullk_a_shift[q]=0;
    int hmx_a_saved=c->hmx_a_valid;int error=0,vtcm_saved=0;uint64_t stamp=HAP_perf_get_time_us();
    c->a16_group_exponents=group_exponents;
    error=c->fullk_probe>=13?prepare_a_direct(c,t,batch,a,ae,biases,sums):prepare_a(c,t,batch,a,ae,biases,sums);
    c->a16_group_exponents=NULL;free(group_exponents);group_exponents=NULL;
    {uint64_t elapsed=HAP_perf_get_time_us()-stamp;c->hmx_packa_us+=elapsed;if(c->a16_input)c->quant_us+=elapsed;}if(error)goto done;
    for(unsigned q=0;q<mt;q++){
        if(!c->fullk_a_shift[q])c->fullk_a_shift[q]=(biases[q]>>16)?7:8;
        any_kara_a|=c->fullk_a_shift[q]==7;
        if(c->fullk_a_shift[q]==16){wide_any=1;c->fullk_wide_tiles++;}
    }
    stamp=HAP_perf_get_time_us();if(saved)copy128(saved,c->vtcm,saved_bytes);vtcm_saved=1;
    error=c->fullk_probe>=8?prepare_w_fast(c,model,t):prepare_w(c,model,t);c->hmx_packw_us+=HAP_perf_get_time_us()-stamp;if(error)goto done;
    error=q6_hmx_acquire(c);if(error)goto done;
    fullk16_cache*p=c->fullk16_cache;
    unsigned slots=c->fullk_probe>=26?32:c->fullk_probe>=25?16:c->fullk_probe>=24?8:4;
    size_t acc_offset=slots==4?16384:(size_t)slots*4096,bias_offset=slots<=8?40960:acc_offset+8192;
    pipe.mask=slots-1;
    uint16_t*upper=(uint16_t*)c->vtcm,*lower=upper+1024;HVX_Vector*acc=(HVX_Vector*)(c->vtcm+acc_offset);
    uint32_t*bias=(uint32_t*)(c->vtcm+bias_offset);memset(bias,0,256);for(unsigned i=0;i<32;++i)bias[i]=0x2000;HEX_HMX_BIAS(bias);
    size_t start_a=slots<=8?49152:bias_offset+8192,guard=c->fullk_probe>=6?65536:32768;unsigned span=kt,capacity=mt,a_planes=c->fullk_probe>=11&&any_kara_a?3:2;
    if(c->fullk_probe>=5) {
        unsigned max_span=(c->vtcm_bytes-start_a-guard)/(mt*a_planes*2048+3072);if(p->implementation<3)max_span=max_span/8*8;
        if(!max_span){error=-100;goto done;}if(span>max_span)span=max_span;
        if(span<kt){partial_lo=memalign(128,(size_t)batch*p->padded*4);partial_hi=memalign(128,(size_t)batch*p->padded*4);if(!partial_lo||!partial_hi){error=-100;goto done;}}
    }
    size_t tile_a=(size_t)span*a_planes*2048,max_w=(size_t)span*3072;
    if(start_a+tile_a+max_w+guard>c->vtcm_bytes){error=-100;goto done;}
    if(c->fullk_probe<5){capacity=(c->vtcm_bytes-start_a-max_w-guard)/tile_a;if(capacity>mt)capacity=mt;}
    size_t working=start_a+capacity*tile_a+max_w+guard;if(working>c->high_water)c->high_water=working;
    if(c->fullk_probe>=4) {
        pipe.c=c;pipe.p=p;pipe.acc=acc;pipe.sums=sums;pipe.ae=ae;pipe.out=out;pipe.ys=ys;pipe.partial_lo=partial_lo;pipe.partial_hi=partial_hi;
        /* Descriptors contain128-byte vectors. Keep the scalable ring
         * off the FastRPC call stack, which also contains the graph frames. */
        pipe.slots=memalign(128,(pipe.mask+1)*sizeof(*pipe.slots));
        if(pipe.slots){worker_pool_synctoken_init(&pipe.sync,1);worker_pool_job_t job={fullk16_worker,&pipe};parallel=worker_pool_submit(c->pool,job)==0;}
    }
    /* In probe23+, only the FIFO worker touches the accumulator arena.
     * Its jobs carry copied column corrections and do not read A/W panels.
     * Stage the next panels while prior raw-result jobs finish; reserve()
     * still protects every raw slot, and FIFO ordering protects partials. */
    for(unsigned kfirst=0;kfirst<kt;kfirst+=span) {
    unsigned actual=kt-kfirst<span?kt-kfirst:span;tile_a=(size_t)actual*a_planes*2048;
    for(unsigned first=0;first<mt;first+=capacity) {
        unsigned count=mt-first<capacity?mt-first:capacity;uint8_t*av=c->vtcm+start_a,*wv=av+count*tile_a;
        if(parallel&&c->fullk_probe<23)drain(&pipe);
        stamp=HAP_perf_get_time_us();
        for(unsigned q=0;q<count;++q)for(unsigned ad=0;ad<2;++ad)copy128(av+(size_t)q*tile_a+(size_t)ad*actual*2048,a+(size_t)(first+q)*plane_a_words*2+(size_t)ad*plane_a_words+(size_t)kfirst*1024,(size_t)actual*2048);
        unsigned karatsuba_queries=0;for(unsigned q=0;q<count;q++)karatsuba_queries+=c->fullk_a_shift[first+q]==7;
        size_t staged_a=(size_t)(count*2+karatsuba_queries)*actual*2048;
        if(c->a16_input)c->a16_stage_write_bytes+=staged_a;
        if(a_planes==3)for(unsigned q=0;q<count;++q) {
            unsigned hb=biases[first+q]&65535,lb=biases[first+q]>>16;
            if(c->fullk_a_shift[first+q]==7)for(size_t off=0;off<(size_t)actual*2048;off+=128) {
                uint8_t*base=av+(size_t)q*tile_a;HVX_Vector h=*(const HVX_Vector*)(base+off),l=*(const HVX_Vector*)(base+(size_t)actual*2048+off);
                *(HVX_Vector*)(base+(size_t)actual*4096+off)=Q6_Vh_vsub_VhVh(Q6_Vh_vadd_VhVh(h,l),Q6_Vh_vsplat_R(hb+lb-64));
            }
        }
        c->hmx_packa_us+=HAP_perf_get_time_us()-stamp;
        for(unsigned tile=0;tile<p->tiles;++tile) {
            unsigned digits=p->digits?p->digits[tile]:(tile<p->good_tiles?2:3);if(wide_any&&digits==3)continue;size_t wp=(size_t)actual*1024;
            if(parallel&&c->fullk_probe<23)drain(&pipe);
            unsigned staged_sum=p->kara&&p->kara[tile]&&karatsuba_queries;
            stamp=HAP_perf_get_time_us();for(unsigned d=0;d<digits;++d)copy128(wv+d*wp,p->codes+p->offsets[tile]+(size_t)d*kt*1024+(size_t)kfirst*1024,wp);if(staged_sum)for(size_t off=0;off<wp;off+=128)*(HVX_Vector*)(wv+2*wp+off)=Q6_Vb_vadd_VbVb(*(const HVX_Vector*)(wv+off),*(const HVX_Vector*)(wv+wp+off));
            if(c->a16_input){
                size_t staged_w=(size_t)(digits+staged_sum)*wp,live=staged_a+staged_w+(size_t)(batch<32?batch:32)*256+256;
                if(live>c->a16_panel_bytes_peak)c->a16_panel_bytes_peak=live;c->a16_stage_write_bytes+=staged_w;
                if((size_t)slots*4096>c->a16_raw_reserved_bytes)c->a16_raw_reserved_bytes=(size_t)slots*4096;
            }
            c->hmx_packw_us+=HAP_perf_get_time_us()-stamp;
            for(unsigned tr=first;tr<first+count;++tr) {
                unsigned rows=batch-tr*32<32?batch-tr*32:32;
                unsigned ak=c->fullk_a_shift[tr]==7,ashift=c->fullk_a_shift[tr]==16?16:8,wk=p->kara&&p->kara[tile],products=ak&&wk?3:2*digits;
                unsigned special=c->fullk_probe>=14&&c->fullk_probe<=16&&ak&&wk;
                unsigned main_rows=parallel&&c->fullk_probe==16?(rows/4)*2:0,worker_rows=rows-main_rows;
                if(parallel){unsigned ticket=reserve(&pipe);fullk16_work*w=pipe.slots+(ticket&pipe.mask);w->type=0;w->rows=worker_rows;w->tr=tr*32+main_rows;w->row_first=main_rows;w->tile=tile;w->digits=digits;w->first=kfirst==0;w->special=special;submit(&pipe,ticket);}
                if(!parallel||main_rows)start_tile(p,acc,tile,tr*32,parallel?main_rows:rows,digits,sums,partial_lo,partial_hi,kfirst==0,special);
                for(unsigned product=0;product<products;++product) {
                    unsigned ad,digit,coefficient;
                    if(ak&&wk) {
                        const unsigned aa[3]={0,1,2},ww[3]={1,0,2},cc[3]={14|(8<<5),0x80000000u|7,7|(1<<5)};
                        ad=aa[product];digit=ww[product];coefficient=special?0x40000000u|(product<<16):cc[product];
                    }else {
                        ad=product/digits;digit=product%digits;
                        if(ak){unsigned base=digit*8;coefficient=ad?base:base|((base+8)<<5);}
                        else if(wk){unsigned base=ad?0:ashift;coefficient=digit?base|((base+8)<<5):base;}
                        else coefficient=(ad?0:ashift)+digit*8;
                    }
                    unsigned cap=c->fullk_probe==7?128:c->fullk_probe>=6?64:32;
                    unsigned ab=ad==0?(biases[tr]&65535):ad==1?(biases[tr]>>16):64;
                    unsigned limit=ab?0x80000000u/((c->fullk_probe>=20?1:2)*ab*128*32):cap;if(limit>cap)limit=cap;if(p->implementation<3)limit=limit/8*8;
                    /* Extend only when the UNSIGNED raw dot also fits
                     * signed32. Physical deep commands remain <=64 K32
                     * blocks; multiple commands share the accumulator. */
                    if(c->fullk_probe>=22){
                        unsigned raw_a=ab?2*ab:255;
                        unsigned combined=0x7fffffffu/(raw_a*128*32);
                        /* A16 bias can reach32768: its unsigned activation
                         * can approach65535. Respect this bound also when
                         * fewer than64 groups fit the signed32 raw result. */
                        if(c->a16_input||combined>64)limit=combined;
                    }
                    for(unsigned block=0;block<actual;block+=limit) {
                        unsigned n=actual-block<limit?actual-block:limit;
                        const uint16_t*ap=(const uint16_t*)(av+(size_t)(tr-first)*tile_a+ad*(size_t)actual*2048+block*2048);
                        const int8_t*bp=(const int8_t*)(wv+digit*wp+block*1024);
                        unsigned ticket=0;
                        if(parallel){ticket=reserve(&pipe);upper=(uint16_t*)(c->vtcm+(ticket&pipe.mask)*4096);lower=upper+1024;}
                        stamp=HAP_perf_get_time_us();HEX_HMX_CLRACC();
                        if(c->fullk_probe>=22)for(unsigned offset=0;offset<n;offset+=64){
                            unsigned physical=n-offset<64?n-offset:64;
                            HEX_HMX_MPY_UB_B_DEEP(ap+(size_t)offset*1024,bp+(size_t)offset*1024,physical*2048-1);
                        }else HEX_HMX_MPY_UB_B_DEEP(ap,bp,n*2048-1);
                        HEX_HMX_RETAIN_UH(upper,0);HEX_HMX_SHL16();HEX_HMX_STORE_UH(lower,0);
                        c->fullk_raw_stores++;c->hmx_core_us+=HAP_perf_get_time_us()-stamp;c->hmx_tiles+=n;stamp=HAP_perf_get_time_us();
                        HVX_Vector column=Q6_V_vzero();if(ab) {
                            if(p->implementation>=3) {
                                unsigned w=wk&&digit==2?0:digit;size_t index=((size_t)tile*3+w)*(kt+1);
                                column=Q6_Vw_vsub_VwVw(p->columns[index+kfirst+block+n],p->columns[index+kfirst+block]);
                                if(wk&&digit==2){index=((size_t)tile*3+1)*(kt+1);column=Q6_Vw_vadd_VwVw(column,Q6_Vw_vsub_VwVw(p->columns[index+kfirst+block+n],p->columns[index+kfirst+block]));}
                            }else {
                            for(unsigned b=(kfirst+block)/8;b<(kfirst+block+n+7)/8;++b) {
                                HVX_Vector v=p->columns[((size_t)tile*3+(wk&&digit==2?0:digit))*chunks+b];
                                if(wk&&digit==2)v=Q6_Vw_vadd_VwVw(v,p->columns[((size_t)tile*3+1)*chunks+b]);
                                column=Q6_Vw_vadd_VwVw(column,v);
                            }
                            }
                            column=Q6_Vw_vmpyie_VwVuh(column,Q6_V_vsplat_R(ab));
                        }
                        if(parallel){fullk16_work*w=pipe.slots+(ticket&pipe.mask);w->type=1;w->rows=worker_rows;w->row_first=main_rows;w->shift=coefficient;w->column=column;submit(&pipe,ticket);}
                        if(!parallel)consume_chunk(acc,upper,lower,column,coefficient,rows);
                        else if(main_rows){if(coefficient&0x40000000u)consume_special(acc,upper,lower,column,(coefficient>>16)&3,main_rows);else consume_chunk(acc,upper,lower,column,coefficient,main_rows);}
                        c->hmx_scale_us+=HAP_perf_get_time_us()-stamp;
                    }
                }
                stamp=HAP_perf_get_time_us();
                if(parallel){unsigned ticket=reserve(&pipe);fullk16_work*w=pipe.slots+(ticket&pipe.mask);w->type=2;w->rows=worker_rows;w->row_first=main_rows;w->tile=tile;w->tr=tr*32+main_rows;w->last=kfirst+actual==kt;w->first=kfirst==0;w->special=special;submit(&pipe,ticket);}
                if(!parallel||main_rows)end_tile(p,acc,tile,tr*32,parallel?main_rows:rows,ae,out,ys,partial_lo,partial_hi,kfirst+actual==kt,kfirst==0,special);
                c->hmx_scale_us+=HAP_perf_get_time_us()-stamp;
            }
        }
    }
    }
done:
    if(parallel){__atomic_store_n(&pipe.stop,1,__ATOMIC_RELEASE);worker_pool_synctoken_wait(&pipe.sync);c->hmx_scale_us+=pipe.work_us;if(pipe.error)error=pipe.error;}
    /* Rare W23 rows combined with wide A could exceed signed64.
     * Compute those rows with the established G32 HMX kernel, on DSP,
     * after the exact kernel no longer needs its resident activation tiles. */
    if(!error&&wide_any){
        for(unsigned tile=0;tile<p->tiles;tile++)if(p->digits[tile]==3){
            q6_tensor view=*t;view.rows=32;uint64_t address=(uintptr_t)q6_code_block(model,t,tile,0);
            view.reserved[0]=address;view.reserved[1]=address>>32;
            if(!view.reserved[4]){address=(uintptr_t)q6_scale_block(model,t,tile,0);view.reserved[2]=address;view.reserved[3]=address>>32;}
            c->hmx_a_valid=0;error=q6_hmx_matmul(c,model,&view,out+tile*32,ys,batch);if(error)break;c->fullk_mixed_rows+=32;
        }
    }
    c->hmx_a_valid=prefix_only&&vtcm_saved?0:hmx_a_saved;
    if(vtcm_saved&&saved)copy128(c->vtcm,saved,saved_bytes);free(pipe.slots);free(saved);free(a);free(ae);free(biases);free(sums);free(partial_lo);free(partial_hi);return error;
}

#include "q6-fullk16-panel.inc"
