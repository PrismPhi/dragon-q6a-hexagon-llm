#include "q6-hvx.h"
#include "q6-vector.h"
#include <qurt.h>
#include <AEEStdErr.h>
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>

#include "q6-fullk-ieee-normal.h"
#include "q6-fullk-fixed96.h"
#include "hmx_v68_inline.h"
#include <HAP_perf.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
typedef struct {
    q6_hvx *owner; void *vtcm,*activation_vtcm_base;
    unsigned activation_vtcm_bytes,tuning;
    uint64_t activation_pack_us,activation_sum_us,activation_compute_us,hmx_calls;
} q6_fullk_context;
static void copy_hvx(void *destination,const void *source,size_t bytes) {
    uint8_t *d=destination;const uint8_t *a=source;
    for(size_t offset=0;offset<bytes;offset+=128) {
        if(!(offset&2047)&&offset+4096<bytes)Q6_l2fetch_AP((void *)(a+offset+4096),Q6_P_combine_RR(128,Q6_R_combine_RlRl(128,16)));
        *(HVX_Vector *)(d+offset)=*(const HVX_UVector *)(a+offset);
    }
}
#define GQ_ACTIVATION_K_TILES 20u
#define GQ_ACTIVATION_PACK_START (30u*1024u)
/* Signed-byte weight tiles contain1KiB per K tile; the shared MXMEM range
 * uses2KiB per K tile for the unsigned16 activations. Keep the largest
 * advertised range inside the workspace, including deep loads at2MiB.
 * The packed region begins after the bias and fixed-accumulator scratch. */
#define GQ_ACTIVATION_READ_GUARD (GQ_ACTIVATION_K_TILES*1024u)
/* Every A digit is in [-16384,16384], encoded with unsigned bias32768.
 * Every B digit is in [-64,64]. Thus 640 products have absolute raw sum
 * <= 49152*64*640 = 2013265920, safely inside signed int32. */

/* Integer HMX int32 extraction uses an upper-half retaining store followed
 * by a shifted lower-half store. Unsigned16 activation bias is corrected
 * exactly by the integer weight-column sum. This primitive is for F32
 * ACTIVATION matrices; learned F32 weights use separate HVX projections. */
static int exponent_for(float maximum,int precision) {
    if(maximum==0)return 0;
    int exponent;frexpf(maximum,&exponent);return precision-exponent;
}
static int rounded(float x) {
    float shifted=x+12582912.f;int bits;memcpy(&bits,&shifted,4);return bits-0x4b400000;
}
/* Exact int32 -> IEEE F32, including nearest-even ties and INT32_MIN.
 * v68 has no native IEEE vector int32 conversion. Normalize once and round
 * the eight discarded bits, rather than converting each lane in scalar C. */
static HVX_Vector integer_float(HVX_Vector x) {
    HVX_Vector absolute=Q6_Vw_vabs_Vw(x),zeros=Q6_Vuw_vcl0_Vuw(absolute);
    HVX_Vector normalized=Q6_Vw_vasl_VwVw(absolute,zeros),mantissa=Q6_Vuw_vlsr_VuwR(normalized,8);
    HVX_Vector tail=Q6_V_vand_VV(normalized,Q6_V_vsplat_R(255));
    HVX_Vector increment=Q6_V_vand_QR(Q6_Q_vcmp_gt_VwVw(tail,Q6_V_vsplat_R(128)),1);
    increment=Q6_V_vor_VV(increment,Q6_V_vand_VV(Q6_V_vand_QR(Q6_Q_vcmp_eq_VwVw(tail,Q6_V_vsplat_R(128)),-1),Q6_V_vand_VV(mantissa,Q6_V_vsplat_R(1))));
    HVX_Vector result=Q6_Vw_vadd_VwVw(Q6_Vw_vadd_VwVw(mantissa,increment),Q6_Vw_vasl_VwR(Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(157),zeros),23));
    result=Q6_V_vor_VV(result,Q6_V_vand_VV(x,Q6_V_vsplat_R(0x80000000)));
    return Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(absolute,Q6_V_vzero()),Q6_V_vzero(),result);
}
static HVX_Vector scale_power(HVX_Vector x,int exponent) {
    HVX_Vector absolute=Q6_V_vand_VV(x,Q6_V_vsplat_R(0x7fffffff));
    return Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(absolute,Q6_V_vzero()),x,Q6_Vw_vsub_VwVw(x,Q6_V_vsplat_R((uint32_t)exponent*8388608u)));
}
static HVX_Vector round_vector(HVX_Vector x) {
    HVX_Vector one=Q6_V_vsplat_R(1),sign=Q6_Vw_vasr_VwR(x,31),absolute=Q6_V_vand_VV(x,Q6_V_vsplat_R(0x7fffffff));
    HVX_Vector shift=Q6_Vw_vmin_VwVw(Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(150),Q6_Vuw_vlsr_VuwR(absolute,23)),Q6_V_vsplat_R(31));
    HVX_Vector mantissa=Q6_V_vor_VV(Q6_V_vand_VV(absolute,Q6_V_vsplat_R(0x7fffff)),Q6_V_vsplat_R(0x800000));
    HVX_Vector whole=Q6_Vw_vasr_VwVw(mantissa,shift),half=Q6_Vw_vasl_VwVw(one,Q6_Vw_vsub_VwVw(shift,one));
    HVX_Vector offset=Q6_Vw_vadd_VwVw(Q6_Vw_vsub_VwVw(half,one),Q6_V_vand_VV(whole,one));
    HVX_Vector code=Q6_Vw_vasr_VwVw(Q6_Vw_vadd_VwVw(mantissa,offset),shift);
    return Q6_Vw_vsub_VwVw(Q6_V_vxor_VV(code,sign),sign);
}
static HVX_Vector scaled_vector(HVX_Vector x,int exponent) {
    /* Inputs below this threshold round to zero in every retained digit.
     * Mask before changing exponent bits, including subnormal inputs. */
    float minimum=ldexpf(1.f,-30-exponent);uint32_t minimum_bits;memcpy(&minimum_bits,&minimum,4);
    HVX_Vector absolute=Q6_V_vand_VV(x,Q6_V_vsplat_R(0x7fffffff));
    HVX_Vector result=Q6_Vw_vadd_VwVw(x,Q6_V_vsplat_R((uint32_t)exponent*8388608u));
    return Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(absolute,Q6_V_vsplat_R(minimum_bits)),result,Q6_V_vzero());
}
static HVX_Vector residual_vector(HVX_Vector x,HVX_Vector code,unsigned shift) {
    HVX_Vector zero=Q6_V_vzero(),absolute=Q6_V_vand_VV(x,Q6_V_vsplat_R(0x7fffffff));
    HVX_Vector fractional=Q6_Vw_vmin_VwVw(Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(150),Q6_Vuw_vlsr_VuwR(absolute,23)),Q6_V_vsplat_R(31));
    HVX_Vector mantissa=Q6_V_vor_VV(Q6_V_vand_VV(absolute,Q6_V_vsplat_R(0x7fffff)),Q6_V_vsplat_R(0x800000));
    HVX_Vector remainder=Q6_Vw_vsub_VwVw(mantissa,Q6_Vw_vasl_VwVw(Q6_Vw_vabs_Vw(code),fractional));
    /* The exact integer remainder has at most 24 significant bits. Build
     * its IEEE encoding directly, then change the power-of-two exponent. */
    HVX_Vector magnitude=Q6_Vw_vabs_Vw(remainder),zeros=Q6_Vuw_vcl0_Vuw(magnitude);
    HVX_Vector top=Q6_Vuw_vlsr_VuwR(Q6_Vw_vasl_VwVw(magnitude,zeros),8);
    HVX_Vector exponent=Q6_Vw_vsub_VwVw(Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(157+(int)shift),zeros),fractional);
    HVX_Vector bits=Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwR(exponent,23),top);
    bits=Q6_V_vor_VV(bits,Q6_V_vand_VV(Q6_V_vxor_VV(remainder,x),Q6_V_vsplat_R(0x80000000)));
    bits=Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(magnitude,zero),zero,bits);
    return Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(code,zero),scale_power(x,-(int)shift),bits);
}
static float maximum_rows(const float *data,unsigned rows,unsigned columns,unsigned stride) {
    HVX_Vector maximum=Q6_V_vzero();float tail=0;
    for(unsigned row=0;row<rows;++row) {
        unsigned c=0;for(;c+32<=columns;c+=32)maximum=Q6_Vw_vmax_VwVw(maximum,Q6_V_vand_VV(*(const HVX_UVector *)(data+(size_t)row*stride+c),Q6_V_vsplat_R(0x7fffffff)));
        for(;c<columns;++c)tail=fmaxf(tail,fabsf(data[(size_t)row*stride+c]));
    }
    for(unsigned shift=4;shift<128;shift<<=1)maximum=Q6_Vw_vmax_VwVw(maximum,Q6_V_vror_VR(maximum,shift));
    uint32_t bits=Q6_R_vextract_VR(maximum,0);float value;memcpy(&value,&bits,4);return fmaxf(tail,value);
}
static unsigned integer_rows(const float *data,unsigned rows,unsigned columns,unsigned precision) {
    unsigned count=0;
    for(unsigned r=0;r<rows;++r) {
        float maximum=maximum_rows(data+(size_t)r*columns,1,columns,columns);uint32_t mb;memcpy(&mb,&maximum,4);
        HVX_Vector bad=Q6_V_vzero();int maxe=mb>>23;
        for(unsigned k=0;k<columns;k+=32) {
            HVX_Vector bits=Q6_V_vand_VV(*(const HVX_Vector *)(data+(size_t)r*columns+k),Q6_V_vsplat_R(0x7fffffff));
            HVX_Vector exponent=Q6_Vuw_vlsr_VuwR(bits,23),mantissa=Q6_V_vor_VV(Q6_V_vand_VV(bits,Q6_V_vsplat_R(0x7fffff)),Q6_V_vsplat_R(0x800000));
            HVX_Vector shift=Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(maxe+24-(int)precision),exponent),Q6_V_vzero()),Q6_V_vsplat_R(31));
            HVX_Vector mask=Q6_Vw_vsub_VwVw(Q6_Vw_vasl_VwVw(Q6_V_vsplat_R(1),shift),Q6_V_vsplat_R(1));
            bad=Q6_V_vor_VV(bad,Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(bits,Q6_V_vzero()),Q6_V_vzero(),Q6_V_vand_VV(mantissa,mask)));
        }
        for(unsigned shift=4;shift<128;shift<<=1)bad=Q6_V_vor_VV(bad,Q6_V_vror_VR(bad,shift));
        count+=Q6_R_vextract_VR(bad,0)==0;
    }
    return count;
}
static unsigned pack_a(uint16_t *aq,size_t plane,const float *a,unsigned m,unsigned k,unsigned mt,unsigned kt,int *exps) {
    HVX_Vector residual=Q6_V_vzero();
    for(unsigned tile=0;tile<mt;++tile) {
        unsigned rows=m-tile*32<32?m-tile*32:32;
        exps[tile]=exponent_for(maximum_rows(a+(size_t)tile*32*k,rows,k,k),14);
        float scale=ldexpf(1.f,exps[tile]);
        for(unsigned block=0;block<kt;++block)for(unsigned r=0;r<32;r+=2) {
            uint16_t *dest=aq+((size_t)tile*kt+block)*1024+r*32;
            if(r+1<rows&&block*32+32<=k) {
                HVX_Vector x0=scaled_vector(*(const HVX_UVector *)(a+(size_t)(tile*32+r)*k+block*32),exps[tile]);
                HVX_Vector x1=scaled_vector(*(const HVX_UVector *)(a+(size_t)(tile*32+r+1)*k+block*32),exps[tile]);
                HVX_Vector h0=round_vector(x0),h1=round_vector(x1);
                HVX_Vector l0=round_vector(residual_vector(x0,h0,15)),l1=round_vector(residual_vector(x1,h1,15));
                residual=Q6_V_vor_VV(residual,residual_vector(residual_vector(x0,h0,15),l0,15));
                residual=Q6_V_vor_VV(residual,residual_vector(residual_vector(x1,h1,15),l1,15));
                *(HVX_Vector *)dest=Q6_V_vxor_VV(Q6_Vh_vshuff_Vh(Q6_Vh_vpack_VwVw_sat(h1,h0)),Q6_Vh_vsplat_R(0x8000));
                *(HVX_Vector *)(dest+plane)=Q6_V_vxor_VV(Q6_Vh_vshuff_Vh(Q6_Vh_vpack_VwVw_sat(l1,l0)),Q6_Vh_vsplat_R(0x8000));
            } else for(unsigned c=0;c<32;++c)for(unsigned row=0;row<2;++row) {
                float x=r+row<rows&&block*32+c<k?a[(size_t)(tile*32+r+row)*k+block*32+c]*scale:0;
                int high=rounded(x),low=rounded((x-high)*32768.f);dest[c*2+row]=(uint16_t)(high+32768);dest[plane+c*2+row]=(uint16_t)(low+32768);if((x-high)*32768.f-low!=0.f)residual=Q6_V_vsplat_R(1);
            }
        }
    }
    residual=Q6_V_vand_VV(residual,Q6_V_vsplat_R(0x7fffffff));
    for(unsigned shift=4;shift<128;shift<<=1)residual=Q6_V_vor_VV(residual,Q6_V_vror_VR(residual,shift));
    if(!Q6_R_vextract_VR(residual,0))return 0;
    /* Diagnose a residual-check disagreement independently on Scalar DSP.
     * Also verify what actually went into both integer operand planes. */
    for(unsigned tile=0;tile<mt;++tile)for(unsigned r=0;r<32;++r)for(unsigned col=0;col<k;++col) {
        unsigned row=tile*32+r;float x=row<m?ldexpf(a[(size_t)row*k+col],exps[tile]):0;
        int high=rounded(x),low=rounded((x-high)*32768.f);
        if((x-high)*32768.f!=(float)low)return 1;
        size_t index=((size_t)tile*kt+col/32)*1024+(r/2)*64+(col%32)*2+r%2;
        if(aq[index]!=(uint16_t)(high+32768))return 2;
        if(aq[index+plane]!=(uint16_t)(low+32768))return 3;
    }
    return 0;
}
static unsigned pack_b(int8_t *bq,size_t plane,const float *b,unsigned n,unsigned k,unsigned nt,unsigned kt,int transpose,int *exps,void *vtcm) {
    HVX_Vector residual=Q6_V_vzero();
    static const int32_t word_offsets[32] __attribute__((aligned(128)))={0,128,256,384,512,640,768,896};
    HVX_Vector offsets=*(const HVX_Vector *)word_offsets;
    HVX_VectorPred first_eight_words=Q6_Q_vsetq_R(32);
    uint8_t *scatter=vtcm;
    for(unsigned tile=0;tile<nt;++tile) {
        unsigned cols=n-tile*32<32?n-tile*32:32;
        float maximum=transpose?maximum_rows(b+(size_t)tile*32*k,cols,k,k):maximum_rows(b+tile*32,k,cols,n);
        exps[tile]=exponent_for(maximum,6);float scale=ldexpf(1.f,exps[tile]);
        for(unsigned block=0;block<kt;++block) {
            int8_t *dest=bq+((size_t)tile*kt+block)*1024;
            if(transpose&&block*32+32<=k) {
                if(cols<32)memset(scatter,0,4096);
                for(unsigned c=0;c<cols;++c) {
                    HVX_Vector x=scaled_vector(*(const HVX_UVector *)(b+(size_t)(tile*32+c)*k+block*32),exps[tile]);
                    for(unsigned digit=0;digit<3;++digit) {
                        HVX_Vector code=round_vector(x),half=Q6_Vh_vpack_VwVw_sat(code,code),bytes=Q6_Vb_vpack_VhVh_sat(half,half);
                        Q6_vscatter_QRMVwV(first_eight_words,(int)(uintptr_t)(scatter+digit*1024),1023,
                            Q6_Vw_vadd_VwVw(offsets,Q6_V_vsplat_R(c*4)),bytes);
                        x=residual_vector(x,code,7);
                    }
                    residual=Q6_V_vor_VV(residual,x);
                }
                /* Scatter writes are asynchronous. Release to a separate
                 * VTCM marker, then consume that marker before reading the
                 * tile (V68 HVX manual, scatter/gather ordering). Scratch
                 *0..4KiB and the marker at14KiB avoid the concurrent exp
                 * worker's8..12.5KiB and HMX's fixed96 area at16KiB. */
                void *marker=(uint8_t *)vtcm+14*1024;
                asm volatile("vmem(%0+#0):scatter_release"::"r"(marker):"memory");
                *(const volatile HVX_Vector *)marker;
                for(unsigned digit=0;digit<3;++digit)for(unsigned vector=0;vector<8;++vector)
                    *(HVX_Vector *)(dest+digit*plane+vector*128)=*(const HVX_Vector *)(scatter+digit*1024+vector*128);
            } else if(!transpose&&cols==32&&block*32+32<=k) {
                for(unsigned r=0;r<32;r+=4) {
                    HVX_Vector x[4];for(unsigned row=0;row<4;++row)x[row]=scaled_vector(*(const HVX_UVector *)(b+(size_t)(block*32+r+row)*n+tile*32),exps[tile]);
                    for(unsigned digit=0;digit<3;++digit) {
                        HVX_Vector code[4];for(unsigned row=0;row<4;++row){code[row]=round_vector(x[row]);x[row]=residual_vector(x[row],code[row],7);}
                        HVX_Vector bytes=Q6_Vb_vpack_VhVh_sat(Q6_Vh_vpack_VwVw_sat(code[3],code[2]),Q6_Vh_vpack_VwVw_sat(code[1],code[0]));
                        *(HVX_Vector *)(dest+digit*plane+(r/4)*128)=Q6_Vb_vshuff_Vb(Q6_Vb_vshuff_Vb(bytes));
                    }
                }
            } else for(unsigned r=0;r<32;++r)for(unsigned c=0;c<32;++c) {
                unsigned row=block*32+r,col=tile*32+c;float x=row<k&&col<n?(transpose?b[(size_t)col*k+row]:b[(size_t)row*n+col])*scale:0;
                size_t offset=(r/4)*128+c*4+r%4;
                for(unsigned digit=0;digit<3;++digit){int value=rounded(x);dest[digit*plane+offset]=(int8_t)value;x=(x-value)*128.f;}if(x!=0.f)residual=Q6_V_vsplat_R(1);
            }
        }
    }
    residual=Q6_V_vand_VV(residual,Q6_V_vsplat_R(0x7fffffff));
    for(unsigned shift=4;shift<128;shift<<=1)residual=Q6_V_vor_VV(residual,Q6_V_vror_VR(residual,shift));
    return Q6_R_vextract_VR(residual,0)!=0;
}
static inline __attribute__((always_inline)) void accumulate_tile(HVX_Vector *fixed,unsigned rows,const uint16_t *hi,const uint16_t *lo,HVX_Vector column,unsigned shift,unsigned compact) {
    for(unsigned pair=0;pair<(rows+1)/2;++pair) {
        HVX_VectorPair h=Q6_Ww_vunpack_Vh(Q6_Vh_vdeal_Vh(((const HVX_Vector *)hi)[pair]));
        HVX_VectorPair l=Q6_Wuw_vunpack_Vuh(Q6_Vh_vdeal_Vh(((const HVX_Vector *)lo)[pair]));
        for(unsigned row=0;row<2&&pair*2+row<rows;++row) {
            HVX_Vector high=row?Q6_V_hi_W(h):Q6_V_lo_W(h),low=row?Q6_V_hi_W(l):Q6_V_lo_W(l);
            HVX_Vector exact=Q6_Vw_vsub_VwVw(Q6_V_vor_VV(Q6_Vw_vasl_VwR(high,16),low),column);
            unsigned index=pair*2+row;
            if(compact)gq_compact64_add(fixed+index,fixed+32+index,fixed+64+index,exact,shift);
            else gq_fixed96_add(fixed+index,fixed+32+index,fixed+64+index,exact,shift);
        }
    }
}
typedef struct {const int8_t *codes;const int *exponents;HVX_Vector *columns;} prepared_b;
static int activation_gemm(q6_fullk_context *ctx,const float *a,const float *b,float *out,
                    unsigned m,unsigned n,unsigned k,int transpose_b,const prepared_b *prepared) {
#pragma clang fp contract(off)
    
    uint64_t pack_start=HAP_perf_get_time_us();
    if(!ctx||!ctx->vtcm||!m||!n||!k)return AEE_EBADPARM;
    unsigned mt=(m+31)/32,nt=(n+31)/32,kt=(k+31)/32;
    size_t na=(size_t)mt*kt*1024,nb=(size_t)nt*kt*1024;
    if(na>SIZE_MAX/4||nb>(SIZE_MAX-na*4)/4)return AEE_EBADPARM;
    size_t packed_bytes=na*4+nb*3;
    void *vtcm=ctx->activation_vtcm_base?ctx->activation_vtcm_base:ctx->vtcm;
    unsigned scratch_bytes=ctx->activation_vtcm_bytes?ctx->activation_vtcm_bytes:512*1024;
    int resident=0;
    void *allocation=resident?(uint8_t *)vtcm+GQ_ACTIVATION_PACK_START:memalign(128,na*4);int *exps=malloc((mt+nt)*sizeof(int));
    if(!allocation||!exps){if(!resident)free(allocation);free(exps);return AEE_ENOMEMORY;}
    uint16_t *aq=allocation;const int8_t *bq=prepared->codes;
    int locked=1; /* RPC owns HVX128. */
    int pack_error=pack_a(aq,na,a,m,k,mt,kt,exps);if(pack_error) {free(allocation);free(exps);return -100-pack_error;}
    memcpy(exps+mt,prepared->exponents,nt*sizeof(int));
    ctx->activation_pack_us+=HAP_perf_get_time_us()-pack_start;
    uint64_t sum_start=HAP_perf_get_time_us();
    int err=q6_hmx_acquire(ctx->owner);if(err){if(!locked)qurt_hvx_unlock();if(!resident)free(allocation);free(exps);return err;}
    unsigned chunks=(kt+GQ_ACTIVATION_K_TILES-1)/GQ_ACTIVATION_K_TILES;
    HVX_Vector *column_sums=prepared->columns;
    uint16_t *va=vtcm;int8_t *vb=(int8_t *)(va+1024);uint16_t *hi=(uint16_t *)(vb+2048),*lo=hi+1024;
    ctx->activation_sum_us+=HAP_perf_get_time_us()-sum_start;
    uint64_t compute_start=HAP_perf_get_time_us();
    uint32_t *bias=(uint32_t *)((uint8_t *)vtcm+28672);
    memset(bias,0,256);for(unsigned i=0;i<32;++i)bias[i]=0x2000;
    HEX_HMX_BIAS(bias);
    HVX_Vector *fixed=(HVX_Vector *)((uint8_t *)vtcm+16384);
    /* Large normal tensor packs live in DDR, but HMX always consumes real
     * VTCM. Keep a complete B panel resident across ALL query tiles, and
     * stage both digits of one complete A tile once per panel. This avoids
     * copying the same 1/2 KiB fragments before every matrix instruction. */
    size_t staged_a_bytes=(size_t)kt*4096,staged_b_tile_bytes=(size_t)kt*3072;
    unsigned panel=resident?nt:0;
    if(!resident&&staged_a_bytes+staged_b_tile_bytes+GQ_ACTIVATION_PACK_START+GQ_ACTIVATION_READ_GUARD<=scratch_bytes)
        panel=(scratch_bytes-GQ_ACTIVATION_PACK_START-GQ_ACTIVATION_READ_GUARD-staged_a_bytes)/staged_b_tile_bytes;
    if(panel>nt)panel=nt;
    size_t used=panel?GQ_ACTIVATION_PACK_START+GQ_ACTIVATION_READ_GUARD+staged_a_bytes+panel*staged_b_tile_bytes:GQ_ACTIVATION_PACK_START;
    if(used>ctx->owner->high_water)ctx->owner->high_water=used;
    unsigned step=panel?panel:nt;
    uint8_t *staged_a=(uint8_t *)vtcm+GQ_ACTIVATION_PACK_START,*staged_b=staged_a+staged_a_bytes;
    for(unsigned first_tc=0;first_tc<nt;first_tc+=step) {
    unsigned panel_tiles=nt-first_tc<step?nt-first_tc:step;
    if(panel&&!resident)for(unsigned bd=0;bd<3;++bd)
        copy_hvx(staged_b+(size_t)bd*panel_tiles*kt*1024,
               bq+bd*nb+(size_t)first_tc*kt*1024,(size_t)panel_tiles*kt*1024);
    for(unsigned tr=0;tr<mt;++tr) {
    if(panel&&!resident)for(unsigned ad=0;ad<2;++ad)
        copy_hvx(staged_a+(size_t)ad*kt*2048,aq+ad*na+(size_t)tr*kt*1024,(size_t)kt*2048);
    for(unsigned tc=first_tc;tc<first_tc+panel_tiles;++tc) {
        memset(fixed,0,96*128);
        for(unsigned ad=0;ad<2;++ad)for(unsigned bd=0;bd<3;++bd)for(unsigned start=0;start<kt;start+=GQ_ACTIVATION_K_TILES) {
            unsigned stop=kt-start<GQ_ACTIVATION_K_TILES?kt:start+GQ_ACTIVATION_K_TILES;
            uint64_t core_start=HAP_perf_get_time_us();
            HEX_HMX_CLRACC();
            if(resident||panel) {
                const uint16_t *activation=aq+ad*na+((size_t)tr*kt+start)*1024;
                const int8_t *weight=bq+bd*nb+((size_t)tc*kt+start)*1024;
                if(!resident) {
                    activation=(const uint16_t *)(staged_a+((size_t)ad*kt+start)*2048);
                    weight=(const int8_t *)(staged_b+(((size_t)bd*panel_tiles+tc-first_tc)*kt+start)*1024);
                }
                HEX_HMX_MPY_UB_B_DEEP(activation,weight,(stop-start)*2048-1);
                ctx->hmx_calls+=stop-start;
            } else for(unsigned block=start;block<stop;++block) {
                const uint16_t *activation=aq+ad*na+((size_t)tr*kt+block)*1024;
                const int8_t *weight=bq+bd*nb+((size_t)tc*kt+block)*1024;
                copy_hvx(va,activation,2048);copy_hvx(vb,weight,1024);activation=va;weight=vb;
                HEX_HMX_MPY_UB_B(activation,weight,2047);ctx->hmx_calls++;
            }
            HEX_HMX_RETAIN_UH(hi,0);HEX_HMX_SHL16();HEX_HMX_STORE_UH(lo,0);
            ctx->owner->hmx_core_us+=HAP_perf_get_time_us()-core_start;
            uint64_t scale_start=HAP_perf_get_time_us();
            unsigned rows=m-tr*32<32?m-tr*32:32;
            HVX_Vector column=column_sums[((size_t)bd*nt+tc)*chunks+start/GQ_ACTIVATION_K_TILES];
            if(k<=16384)accumulate_tile(fixed,rows,hi,lo,column,36-15*ad-7*bd,1);
            else accumulate_tile(fixed,rows,hi,lo,column,36-15*ad-7*bd,0);
            ctx->owner->hmx_scale_us+=HAP_perf_get_time_us()-scale_start;
        }
        unsigned rows=m-tr*32<32?m-tr*32:32,cols=n-tc*32<32?n-tc*32:32;
        int exponent=exps[tr]+exps[mt+tc]+36;
        for(unsigned row=0;row<rows;++row) {
            HVX_Vector low=fixed[row],middle=fixed[32+row],high=fixed[64+row];
            if(k<=16384)gq_compact64_expand(low,middle,high,&low,&middle,&high);
            HVX_Vector value=gq_fixed96_float(low,middle,high,exponent);
            float *dest=out+(size_t)(tr*32+row)*n+tc*32;
            if(cols==32)*(HVX_UVector *)dest=value;
            else {float temp[32] __attribute__((aligned(128)));*(HVX_Vector *)temp=value;memcpy(dest,temp,cols*4);}
        }
    }
    }
    }
    ctx->activation_compute_us+=HAP_perf_get_time_us()-compute_start;
    if(!locked)qurt_hvx_unlock();if(!resident)free(allocation);free(exps);return AEE_SUCCESS;
}

/* Experimental raw-matrix entry only. Preserves every VTCM byte on return,
 * including conv state and any legacy packed-A cache. Never host arithmetic. */
typedef struct {const void *model;const q6_tensor *tensor;int8_t *codes;int *exps;size_t bytes;HVX_Vector *columns;unsigned w16rows;} fullk_cache;
/* Independent Scalar DSP double reference, sampled AFTER the timed matrix.
 * Host never evaluates a model dot product. Products use original values. */
unsigned q6_fullk_reference(q6_hvx*c,const void*model,const q6_tensor*t,const float*out,unsigned batch) {
    unsigned bad=0;double error2=0,reference2=0;c->fullk_reference_max_abs=0;c->fullk_first_expected=c->fullk_first_actual=0;
    for(unsigned sample=0;sample<64;++sample) {
        unsigned row=sample*17%batch,col=sample*97%t->rows;double sum=0;
        if(c->a16_last_input){
            const float*x=c->a16_last_input+(size_t)row*c->a16_last_stride;uint32_t maximum=0;
            for(unsigned k=0;k<t->cols;k++){uint32_t b;memcpy(&b,x+k,4);b&=0x7fffffff;if(b>maximum)maximum=b;}
            int e=maximum>>23,exponent=!maximum?0:e?141-e:163-(31-__builtin_clz(maximum)),group_exponents[256];
            if(c->a16_group_size==32){
                int minimum=INT32_MAX,maximum_e=INT32_MIN;unsigned groups=t->cols/32;
                for(unsigned g=0;g<groups;g++){
                    uint32_t m=0;for(unsigned i=0;i<32;i++){uint32_t b;memcpy(&b,x+g*32+i,4);b&=0x7fffffff;if(b>m)m=b;}
                    int ge=m>>23;group_exponents[g]=!m?INT32_MIN:ge?141-ge:163-(31-__builtin_clz(m));
                    if(m){if(group_exponents[g]<minimum)minimum=group_exponents[g];if(group_exponents[g]>maximum_e)maximum_e=group_exponents[g];}
                }
                int common=minimum==INT32_MAX?0:maximum_e<minimum+8?maximum_e:minimum+8;
                for(unsigned g=0;g<groups;g++)if(group_exponents[g]==INT32_MIN||group_exponents[g]>common)group_exponents[g]=common;
            }
            for(unsigned k=0;k<t->cols;k++){
                int ae=c->a16_group_size==32?group_exponents[k/32]:exponent;
                double code=nearbyint(ldexp((double)x[k],ae));if(code>32767)code=32767;if(code< -32767)code=-32767;
                sum+=ldexp(code,-ae)*(double)q6_weight(model,t,col,k);
            }
        }else for(unsigned k=0;k<t->cols;++k)sum+=(double)c->quant[(size_t)row*t->cols+k]*(double)c->scales[(size_t)row*(t->cols/32)+k/32]*(double)q6_weight(model,t,col,k);
        float expected=(float)sum,actual=out[(size_t)row*t->rows+col];double delta=(double)expected-actual;error2+=delta*delta;reference2+=(double)expected*expected;uint32_t a,b;memcpy(&a,&expected,4);memcpy(&b,&actual,4);if(a!=b){if(!bad){c->fullk_first_expected=expected;c->fullk_first_actual=actual;}bad++;}c->fullk_reference_max_abs=fmaxf(c->fullk_reference_max_abs,fabsf(expected-actual));
    }
    c->fullk_reference_relative_l2=sqrt(error2/fmax(reference2,1e-30));return bad;
}
void q6_fullk_clear(q6_hvx *c) {
    fullk_cache *p=c->fullk_cache;if(p){free(p->codes);free(p->exps);free(p->columns);free(p);}c->fullk_cache=NULL;
}
int q6_fullk_matmul(q6_hvx *c,const void *model,const q6_tensor *t,float *out,size_t stride,unsigned batch) {
    if(t->type!=4||t->group!=32||t->cols%32||t->rows%32||stride!=t->rows)return -100;
    unsigned mt=(batch+31)/32,nt=t->rows/32,kt=t->cols/32;size_t plane=(size_t)nt*kt*1024;
    void *saved=memalign(128,c->vtcm_bytes);float *a=memalign(128,(size_t)batch*t->cols*4);
    if(!saved||!a){free(saved);free(a);return -100;}
    uint64_t stamp=HAP_perf_get_time_us();copy_hvx(saved,c->vtcm,c->vtcm_bytes);
    c->fullk_verified_a=c->fullk_verified_w=0;
    fullk_cache *p=c->fullk_cache;
    if(c->fullk_probe==1||!p||p->model!=model||p->tensor!=t) {
        q6_fullk_clear(c);p=calloc(1,sizeof(*p));float *b=memalign(128,(size_t)t->rows*t->cols*4);
        if(!p||!b){free(p);free(b);copy_hvx(c->vtcm,saved,c->vtcm_bytes);free(saved);free(a);return -100;}
        p->codes=memalign(128,plane*3);p->exps=malloc(nt*sizeof(int));p->bytes=plane*3;
        if(!p->codes||!p->exps){free(p->codes);free(p->exps);free(p->columns);free(p);free(b);copy_hvx(c->vtcm,saved,c->vtcm_bytes);free(saved);free(a);return -100;}
        for(unsigned row=0;row<t->rows;++row)q6_row(model,t,row,b+(size_t)row*t->cols);
        p->w16rows=integer_rows(b,t->rows,t->cols,15);
        int bad=pack_b(p->codes,plane,b,t->rows,t->cols,nt,kt,1,p->exps,c->vtcm);free(b);
        if(bad){free(p->codes);free(p->exps);free(p->columns);free(p);copy_hvx(c->vtcm,saved,c->vtcm_bytes);free(saved);free(a);return -102;}
        unsigned chunks=(kt+GQ_ACTIVATION_K_TILES-1)/GQ_ACTIVATION_K_TILES;
        p->columns=memalign(128,(size_t)nt*chunks*3*128);
        if(!p->columns){free(p->codes);free(p->exps);free(p);copy_hvx(c->vtcm,saved,c->vtcm_bytes);free(saved);free(a);return -100;}
        HVX_Vector *column_sums=p->columns;const int8_t *bq=p->codes;size_t nb=plane;
    for(unsigned bd=0;bd<3;++bd)for(unsigned tc=0;tc<nt;++tc)for(unsigned chunk=0;chunk<chunks;++chunk) {
        unsigned start=chunk*GQ_ACTIVATION_K_TILES;
        HVX_Vector total=Q6_V_vzero();unsigned stop=kt-start<GQ_ACTIVATION_K_TILES?kt:start+GQ_ACTIVATION_K_TILES;
        for(unsigned block=start;block<stop;++block) {
            const HVX_Vector *weight=(const HVX_Vector *)(bq+bd*nb+((size_t)tc*kt+block)*1024);
            for(unsigned vec=0;vec<8;++vec)total=Q6_Vw_vadd_VwVw(total,Q6_Vw_vrmpy_VbVb(weight[vec],Q6_Vb_vsplat_R(1)));
        }
        column_sums[((size_t)bd*nt+tc)*chunks+chunk]=Q6_Vw_vasl_VwR(total,15);
    }
        p->model=model;p->tensor=t;c->fullk_cache=p;
    }
    c->hmx_packw_us+=HAP_perf_get_time_us()-stamp;c->fullk_verified_w=t->rows*t->cols;c->fullk_bytes=p->bytes;c->fullk_w16_rows=p->w16rows;
    stamp=HAP_perf_get_time_us();
    for(unsigned row=0;row<batch;++row)for(unsigned base=0;base<t->cols;base+=128) {
        HVX_VectorPair h=Q6_Wh_vunpack_Vb(*(const HVX_Vector *)(c->quant+(size_t)row*t->cols+base));
        HVX_VectorPair l=Q6_Ww_vunpack_Vh(Q6_V_lo_W(h)),u=Q6_Ww_vunpack_Vh(Q6_V_hi_W(h));
        HVX_Vector v[4]={Q6_V_lo_W(l),Q6_V_hi_W(l),Q6_V_lo_W(u),Q6_V_hi_W(u)};
        for(unsigned g=0;g<4;++g) {
            uint32_t bits;memcpy(&bits,c->scales+(size_t)row*(t->cols/32)+base/32+g,4);
            unsigned magnitude=bits&0x7fffffff,exponent=magnitude>>23,mantissa=((magnitude&0x7fffff)>>13)|1024;
            HVX_Vector product=Q6_Vw_vmpyie_VwVuh(v[g],Q6_V_vsplat_R(mantissa));
            HVX_Vector value=scale_power(integer_float(product),137-(int)exponent);
            if(!magnitude)value=Q6_V_vzero();
            *(HVX_Vector *)(a+(size_t)row*t->cols+base+g*32)=value;
        }
    }
    c->fullk_a22_rows=integer_rows(a,batch,t->cols,21);c->fullk_a24_rows=integer_rows(a,batch,t->cols,23);
    c->hmx_packa_us+=HAP_perf_get_time_us()-stamp;
    q6_fullk_context ctx={0};ctx.owner=c;ctx.vtcm=ctx.activation_vtcm_base=c->vtcm;ctx.activation_vtcm_bytes=c->vtcm_bytes;
    prepared_b prepared={p->codes,p->exps,p->columns};int err=activation_gemm(&ctx,a,NULL,out,batch,t->rows,t->cols,1,&prepared);
    c->hmx_packa_us+=ctx.activation_pack_us;c->hmx_packw_us+=ctx.activation_sum_us;c->hmx_tiles+=ctx.hmx_calls;
    if(!err)c->fullk_verified_a=batch*t->cols;
    copy_hvx(c->vtcm,saved,c->vtcm_bytes);free(saved);free(a);return err;
}
