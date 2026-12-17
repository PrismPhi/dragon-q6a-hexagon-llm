/* Exact IEEE32 GGML scale construction,32 independent G32 groups at once.
 * Integer long division computes the correctly rounded quotient. All model
 * arithmetic and independent reference checks here run on Scalar/HVX DSP. */
#include "q6-hvx.h"
#include "q6-vector.h"
#include <HAP_perf.h>
#include <math.h>
#include <string.h>

static HVX_Vector round_quotient(HVX_Vector q,HVX_Vector r,HVX_Vector divisor) {
    HVX_Vector twice=Q6_Vw_vasl_VwR(r,1),one=Q6_V_vsplat_R(1);
    HVX_Vector increment=Q6_V_vand_QR(Q6_Q_vcmp_gt_VwVw(twice,divisor),1);
    increment=Q6_V_vor_VV(increment,Q6_V_vand_VV(Q6_V_vand_QR(Q6_Q_vcmp_eq_VwVw(twice,divisor),-1),Q6_V_vand_VV(q,one)));
    return Q6_Vw_vadd_VwVw(q,increment);
}
static void q6_ggml_scale32_long(const float*restrict maximum,float*restrict scale,float*restrict inverse) {
    HVX_Vector original=*(const HVX_Vector*)maximum,zero=Q6_V_vzero(),one=Q6_V_vsplat_R(1);
    HVX_Vector ef=Q6_Vuw_vlsr_VuwR(original,23);
    HVX_VectorPred regular=Q6_Q_and_QQ(Q6_Q_vcmp_gt_VwVw(ef,Q6_V_vsplat_R(7)),Q6_Q_vcmp_gt_VwVw(Q6_V_vsplat_R(255),ef));
    HVX_Vector bits=Q6_V_vmux_QVV(regular,original,Q6_V_vsplat_R(0x3f800000));
    HVX_Vector e=Q6_Vuw_vlsr_VuwR(bits,23),m=Q6_V_vor_VV(Q6_V_vand_VV(bits,Q6_V_vsplat_R(0x7fffff)),Q6_V_vsplat_R(0x800000));
    HVX_Vector threshold=Q6_V_vsplat_R(127<<17),divisor=Q6_V_vsplat_R(127);
    HVX_VectorPred ih=Q6_Q_vcmp_gt_VwVw(m,threshold),dh=Q6_Q_not_Q(Q6_Q_vcmp_gt_VwVw(threshold,m));
    HVX_Vector ir=Q6_V_vmux_QVV(ih,Q6_V_vsplat_R(127<<17),Q6_V_vsplat_R(127<<16)),iq=zero;
    HVX_Vector dn=Q6_V_vmux_QVV(dh,Q6_Vw_vasl_VwR(m,6),Q6_Vw_vasl_VwR(m,7));
    HVX_Vector dr=Q6_Vuw_vlsr_VuwR(dn,24),dq=zero;
    for(unsigned step=0;step<24;++step) {
        ir=Q6_Vw_vasl_VwR(ir,1);HVX_VectorPred ig=Q6_Q_not_Q(Q6_Q_vcmp_gt_VwVw(m,ir));
        ir=Q6_Vw_vsub_VwVw(ir,Q6_V_vmux_QVV(ig,m,zero));iq=Q6_V_vor_VV(Q6_Vw_vasl_VwR(iq,1),Q6_V_vand_QR(ig,1));
        dr=Q6_V_vor_VV(Q6_Vw_vasl_VwR(dr,1),Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(dn,23),one));dn=Q6_Vw_vasl_VwR(dn,1);
        HVX_VectorPred dg=Q6_Q_not_Q(Q6_Q_vcmp_gt_VwVw(divisor,dr));
        dr=Q6_Vw_vsub_VwVw(dr,Q6_V_vmux_QVV(dg,divisor,zero));dq=Q6_V_vor_VV(Q6_Vw_vasl_VwR(dq,1),Q6_V_vand_QR(dg,1));
    }
    iq=round_quotient(iq,ir,m);dq=round_quotient(dq,dr,divisor);
    HVX_Vector ie=Q6_Vw_vsub_VwVw(Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(259),e),Q6_V_vand_QR(ih,1));
    HVX_Vector de=Q6_Vw_vadd_VwVw(Q6_Vw_vsub_VwVw(e,Q6_V_vsplat_R(8)),Q6_V_vand_QR(dh,1));
    HVX_Vector inv=Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwR(ie,23),iq);
    HVX_Vector d=Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwR(de,23),dq);
    HVX_Vector half=Q6_V_vand_VV(Q6_Vw_vadd_VwVw(d,Q6_Vw_vadd_VwVw(Q6_V_vsplat_R(4095),Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(d,13),one))),Q6_V_vsplat_R(0xffffe000));
    *(HVX_Vector*)scale=half;*(HVX_Vector*)inverse=inv;
    uint32_t dbits[32] __attribute__((aligned(128)));*(HVX_Vector*)dbits=d;
    for(unsigned i=0;i<32;++i) {
        uint32_t mb;memcpy(&mb,maximum+i,4);unsigned me=mb>>23;
        if(!mb){scale[i]=inverse[i]=0;continue;}
        if(me<8||me>=255||dbits[i]<0x38800000u||dbits[i]>0x477fe000u) {
            float m0=maximum[i],d0=m0/127.f;scale[i]=q6_half_round(d0);inverse[i]=m0?127.f/m0:0;
        }
    }
}
/* Exact floor(n/127), n<2^31. The geometric sum underestimates by at
 * most four; one coarse and one final remainder correction are sufficient. */
static HVX_Vector divide127(HVX_Vector n,HVX_Vector*remainder){
    HVX_Vector q=Q6_Vw_vadd_VwVw(Q6_Vuw_vlsr_VuwR(n,7),Q6_Vuw_vlsr_VuwR(n,14));
    q=Q6_Vw_vadd_VwVw(q,Q6_Vw_vadd_VwVw(Q6_Vuw_vlsr_VuwR(n,21),Q6_Vuw_vlsr_VuwR(n,28)));
    HVX_Vector r=Q6_Vw_vsub_VwVw(n,Q6_Vw_vsub_VwVw(Q6_Vw_vasl_VwR(q,7),q));
    HVX_Vector extra=Q6_Vuw_vlsr_VuwR(r,7);q=Q6_Vw_vadd_VwVw(q,extra);
    r=Q6_Vw_vsub_VwVw(r,Q6_Vw_vsub_VwVw(Q6_Vw_vasl_VwR(extra,7),extra));
    HVX_VectorPred ge=Q6_Q_not_Q(Q6_Q_vcmp_gt_VwVw(Q6_V_vsplat_R(127),r));
    q=Q6_Vw_vadd_VwVw(q,Q6_V_vand_QR(ge,1));*remainder=Q6_Vw_vsub_VwVw(r,Q6_V_vand_QR(ge,127));return q;
}
/* Both arguments are at most25 bits. All16-bit component products and the
 * cross sum are exact; lo/hi reconstruct the unsigned full product. */
static HVX_Vector product25(HVX_Vector a,HVX_Vector b,HVX_Vector*hi){
    HVX_Vector al=Q6_V_vand_VV(a,Q6_V_vsplat_R(65535)),ah=Q6_Vuw_vlsr_VuwR(a,16);
    HVX_Vector bl=Q6_V_vand_VV(b,Q6_V_vsplat_R(65535)),bh=Q6_Vuw_vlsr_VuwR(b,16);
    HVX_Vector low=Q6_Vw_vmpyie_VwVuh(al,bl),cross=Q6_Vw_vadd_VwVw(Q6_Vw_vmpyie_VwVuh(al,bh),Q6_Vw_vmpyie_VwVuh(ah,bl));
    HVX_Vector next=Q6_Vw_vadd_VwVw(low,Q6_Vw_vasl_VwR(cross,16));
    HVX_Vector carry=Q6_V_vand_QR(Q6_Q_vcmp_gt_VuwVuw(low,next),1);
    *hi=Q6_Vw_vadd_VwVw(Q6_Vw_vadd_VwVw(Q6_Vw_vmpyie_VwVuh(ah,bh),Q6_Vuw_vlsr_VuwR(cross,16)),carry);return next;
}
void q6_ggml_scale32(const float*restrict maximum,float*restrict scale,float*restrict inverse){
    const HVX_Vector zero=Q6_V_vzero(),one=Q6_V_vsplat_R(1);
    HVX_Vector original=*(const HVX_Vector*)maximum,ef=Q6_Vuw_vlsr_VuwR(original,23);
    HVX_VectorPred regular=Q6_Q_and_QQ(Q6_Q_vcmp_gt_VwVw(ef,Q6_V_vsplat_R(7)),Q6_Q_vcmp_gt_VwVw(Q6_V_vsplat_R(255),ef));
    HVX_Vector bits=Q6_V_vmux_QVV(regular,original,Q6_V_vsplat_R(0x3f800000));
    HVX_Vector e=Q6_Vuw_vlsr_VuwR(bits,23),m=Q6_V_vor_VV(Q6_V_vand_VV(bits,Q6_V_vsplat_R(0x7fffff)),Q6_V_vsplat_R(0x800000));
    HVX_Vector threshold=Q6_V_vsplat_R(127<<17);HVX_VectorPred ih=Q6_Q_vcmp_gt_VwVw(m,threshold),dh=Q6_Q_not_Q(Q6_Q_vcmp_gt_VwVw(threshold,m));
    HVX_Vector dn=Q6_V_vmux_QVV(dh,Q6_Vw_vasl_VwR(m,6),Q6_Vw_vasl_VwR(m,7)),dr;
    HVX_Vector dq=divide127(dn,&dr);dq=round_quotient(dq,dr,Q6_V_vsplat_R(127));
    /* A rough floating reciprocal is ONLY a quotient seed. Exact integer
     * residual checks below decide every final bit, including halfway ties. */
    HVX_Vector normalized=Q6_V_vor_VV(Q6_V_vand_VV(m,Q6_V_vsplat_R(0x7fffff)),Q6_V_vsplat_R(0x3f800000));
    HVX_Vector reciprocal=Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(0x7f000000),normalized);
    for(unsigned j=0;j<3;j++)reciprocal=q6_mul(reciprocal,q6_sub(q6_splat(2),q6_mul(normalized,reciprocal)));
    HVX_Vector qf=q6_mul(reciprocal,Q6_V_vmux_QVV(ih,q6_splat(127.f*262144.f),q6_splat(127.f*131072.f)));
    HVX_Vector mantissa=Q6_V_vor_VV(Q6_V_vand_VV(qf,Q6_V_vsplat_R(0x7fffff)),Q6_V_vsplat_R(0x800000));
    HVX_Vector iq=Q6_Vw_vasl_VwVw(mantissa,Q6_Vw_vsub_VwVw(Q6_Vuw_vlsr_VuwR(qf,23),Q6_V_vsplat_R(150)));
    HVX_Vector product_hi,product_lo=product25(m,iq,&product_hi),ir=Q6_Vw_vsub_VwVw(zero,product_lo);
    HVX_Vector numerator_hi=Q6_V_vmux_QVV(ih,Q6_V_vsplat_R(127<<9),Q6_V_vsplat_R(127<<8));
    HVX_Vector borrow=Q6_V_vand_QR(Q6_Q_not_Q(Q6_Q_vcmp_eq_VwVw(product_lo,zero)),1);
    HVX_Vector residual_hi=Q6_Vw_vsub_VwVw(Q6_Vw_vsub_VwVw(numerator_hi,product_hi),borrow);
    HVX_VectorPred bad=Q6_Q_not_Q(Q6_Q_vcmp_eq_VwVw(residual_hi,Q6_Vw_vasr_VwR(ir,31)));
    HVX_VectorPred negative=Q6_Q_vcmp_gt_VwVw(zero,ir);iq=Q6_Vw_vsub_VwVw(iq,Q6_V_vand_QR(negative,16));
    ir=Q6_Vw_vadd_VwVw(ir,Q6_V_vmux_QVV(negative,Q6_Vw_vasl_VwR(m,4),zero));
    bad=Q6_Q_or_QQ(bad,Q6_Q_or_QQ(Q6_Q_vcmp_gt_VwVw(zero,ir),Q6_Q_not_Q(Q6_Q_vcmp_gt_VwVw(Q6_Vw_vasl_VwR(m,5),ir))));
    ir=Q6_V_vmux_QVV(bad,zero,ir);
    #pragma unroll
    for(int shift=4;shift>=0;shift--){
        HVX_Vector divisor=Q6_Vw_vasl_VwR(m,shift);HVX_VectorPred ge=Q6_Q_not_Q(Q6_Q_vcmp_gt_VwVw(divisor,ir));
        ir=Q6_Vw_vsub_VwVw(ir,Q6_V_vmux_QVV(ge,divisor,zero));iq=Q6_Vw_vadd_VwVw(iq,Q6_V_vand_QR(ge,1u<<shift));
    }
    iq=round_quotient(iq,ir,m);
    HVX_Vector ie=Q6_Vw_vsub_VwVw(Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(259),e),Q6_V_vand_QR(ih,1));
    HVX_Vector de=Q6_Vw_vadd_VwVw(Q6_Vw_vsub_VwVw(e,Q6_V_vsplat_R(8)),Q6_V_vand_QR(dh,1));
    HVX_Vector inv=Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwR(ie,23),iq),d=Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwR(de,23),dq);
    HVX_Vector half=Q6_V_vand_VV(Q6_Vw_vadd_VwVw(d,Q6_Vw_vadd_VwVw(Q6_V_vsplat_R(4095),Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(d,13),one))),Q6_V_vsplat_R(0xffffe000));
    *(HVX_Vector*)scale=half;*(HVX_Vector*)inverse=inv;
    uint32_t dbits[32] __attribute__((aligned(128))),risk[32] __attribute__((aligned(128)));*(HVX_Vector*)dbits=d;*(HVX_Vector*)risk=Q6_V_vand_QR(bad,-1);
    for(unsigned i=0;i<32;i++){
        uint32_t mb;memcpy(&mb,maximum+i,4);unsigned me=mb>>23;
        if(!mb){scale[i]=inverse[i]=0;continue;}
        if(risk[i]||me<8||me>=255||dbits[i]<0x38800000u||dbits[i]>0x477fe000u){float m0=maximum[i],d0=m0/127.f;scale[i]=q6_half_round(d0);inverse[i]=m0?127.f/m0:0;}
    }
}
void q6_ggml_scale32_fold(const float*restrict maximum,float*restrict scale,float*restrict inverse) {
    HVX_Vector original=*(const HVX_Vector*)maximum,zero=Q6_V_vzero(),one=Q6_V_vsplat_R(1);
    HVX_Vector ef=Q6_Vuw_vlsr_VuwR(original,23);
    HVX_VectorPred regular=Q6_Q_and_QQ(Q6_Q_vcmp_gt_VwVw(ef,Q6_V_vsplat_R(7)),Q6_Q_vcmp_gt_VwVw(Q6_V_vsplat_R(255),ef));
    HVX_Vector bits=Q6_V_vmux_QVV(regular,original,Q6_V_vsplat_R(0x3f800000));
    HVX_Vector e=Q6_Vuw_vlsr_VuwR(bits,23),m=Q6_V_vor_VV(Q6_V_vand_VV(bits,Q6_V_vsplat_R(0x7fffff)),Q6_V_vsplat_R(0x800000));
    HVX_Vector threshold=Q6_V_vsplat_R(127<<17),divisor=Q6_V_vsplat_R(127);
    HVX_VectorPred ih=Q6_Q_vcmp_gt_VwVw(m,threshold),dh=Q6_Q_not_Q(Q6_Q_vcmp_gt_VwVw(threshold,m));
    HVX_Vector ir=Q6_V_vmux_QVV(ih,Q6_V_vsplat_R(127<<17),Q6_V_vsplat_R(127<<16)),iq=zero;
    HVX_Vector dn=Q6_V_vmux_QVV(dh,Q6_Vw_vasl_VwR(m,6),Q6_Vw_vasl_VwR(m,7));
    HVX_Vector dr,dq=divide127(dn,&dr);
    for(unsigned step=0;step<24;++step) {
        ir=Q6_Vw_vasl_VwR(ir,1);HVX_VectorPred ig=Q6_Q_not_Q(Q6_Q_vcmp_gt_VwVw(m,ir));
        ir=Q6_Vw_vsub_VwVw(ir,Q6_V_vmux_QVV(ig,m,zero));iq=Q6_V_vor_VV(Q6_Vw_vasl_VwR(iq,1),Q6_V_vand_QR(ig,1));

    }
    iq=round_quotient(iq,ir,m);dq=round_quotient(dq,dr,divisor);
    HVX_Vector ie=Q6_Vw_vsub_VwVw(Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(259),e),Q6_V_vand_QR(ih,1));
    HVX_Vector de=Q6_Vw_vadd_VwVw(Q6_Vw_vsub_VwVw(e,Q6_V_vsplat_R(8)),Q6_V_vand_QR(dh,1));
    HVX_Vector inv=Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwR(ie,23),iq);
    HVX_Vector d=Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwR(de,23),dq);
    HVX_Vector half=Q6_V_vand_VV(Q6_Vw_vadd_VwVw(d,Q6_Vw_vadd_VwVw(Q6_V_vsplat_R(4095),Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(d,13),one))),Q6_V_vsplat_R(0xffffe000));
    *(HVX_Vector*)scale=half;*(HVX_Vector*)inverse=inv;
    uint32_t dbits[32] __attribute__((aligned(128)));*(HVX_Vector*)dbits=d;
    for(unsigned i=0;i<32;++i) {
        uint32_t mb;memcpy(&mb,maximum+i,4);unsigned me=mb>>23;
        if(!mb){scale[i]=inverse[i]=0;continue;}
        if(me<8||me>=255||dbits[i]<0x38800000u||dbits[i]>0x477fe000u) {
            float m0=maximum[i],d0=m0/127.f;scale[i]=q6_half_round(d0);inverse[i]=m0?127.f/m0:0;
        }
    }
}
#include "q6-divide-guarded.inc"
