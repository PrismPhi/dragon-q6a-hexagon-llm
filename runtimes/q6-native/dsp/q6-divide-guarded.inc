/* Internal inverse seed only. The caller must use the 2^-12 integer-code
 * boundary guard and recompute the original Scalar IEEE inverse at a risky
 * group. Scale values and final quantized codes remain the original GGML
 * values. Do not expose this helper as an exact floating divide. */
void q6_ggml_scale32_guarded_seed(const float*restrict maximum,float*restrict scale,float*restrict inverse){
    const HVX_Vector zero=Q6_V_vzero(),one=Q6_V_vsplat_R(1);
    HVX_Vector original=*(const HVX_Vector*)maximum,ef=Q6_Vuw_vlsr_VuwR(original,23);
    HVX_VectorPred regular=Q6_Q_and_QQ(Q6_Q_vcmp_gt_VwVw(ef,Q6_V_vsplat_R(7)),Q6_Q_vcmp_gt_VwVw(Q6_V_vsplat_R(255),ef));
    HVX_Vector bits=Q6_V_vmux_QVV(regular,original,Q6_V_vsplat_R(0x3f800000));
    HVX_Vector e=Q6_Vuw_vlsr_VuwR(bits,23),m=Q6_V_vor_VV(Q6_V_vand_VV(bits,Q6_V_vsplat_R(0x7fffff)),Q6_V_vsplat_R(0x800000));
    HVX_Vector threshold=Q6_V_vsplat_R(127<<17);
    HVX_VectorPred ih=Q6_Q_vcmp_gt_VwVw(m,threshold),dh=Q6_Q_not_Q(Q6_Q_vcmp_gt_VwVw(threshold,m));
    HVX_Vector dn=Q6_V_vmux_QVV(dh,Q6_Vw_vasl_VwR(m,6),Q6_Vw_vasl_VwR(m,7)),dr;
    HVX_Vector dq=divide127(dn,&dr);dq=round_quotient(dq,dr,Q6_V_vsplat_R(127));
    HVX_Vector normalized=Q6_V_vor_VV(Q6_V_vand_VV(m,Q6_V_vsplat_R(0x7fffff)),Q6_V_vsplat_R(0x3f800000));
    HVX_Vector reciprocal=Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(0x7f000000),normalized);
    for(unsigned j=0;j<3;j++)reciprocal=q6_mul(reciprocal,q6_sub(q6_splat(2),q6_mul(normalized,reciprocal)));
    HVX_Vector normalized_inverse=q6_mul(reciprocal,q6_splat(127));
    HVX_Vector qf=Q6_Vw_vadd_VwVw(normalized_inverse,Q6_Vw_vasl_VwR(Q6_V_vmux_QVV(ih,Q6_V_vsplat_R(18),Q6_V_vsplat_R(17)),23));
    HVX_Vector qe=Q6_Vuw_vlsr_VuwR(qf,23);
    HVX_VectorPred qrange=Q6_Q_and_QQ(Q6_Q_vcmp_gt_VwVw(qe,Q6_V_vsplat_R(148)),Q6_Q_vcmp_gt_VwVw(Q6_V_vsplat_R(152),qe));
    HVX_Vector mantissa=Q6_V_vor_VV(Q6_V_vand_VV(qf,Q6_V_vsplat_R(0x7fffff)),Q6_V_vsplat_R(0x800000));
    HVX_Vector iq=Q6_Vw_vasl_VwVw(mantissa,Q6_Vw_vsub_VwVw(qe,Q6_V_vsplat_R(150)));
    iq=Q6_V_vmux_QVV(qrange,iq,Q6_V_vsplat_R(0x800000));
    HVX_Vector hi,lo=product25(m,iq,&hi),residual=Q6_Vw_vsub_VwVw(zero,lo);
    HVX_Vector numerator_hi=Q6_V_vmux_QVV(ih,Q6_V_vsplat_R(127<<9),Q6_V_vsplat_R(127<<8));
    HVX_Vector borrow=Q6_V_vand_QR(Q6_Q_not_Q(Q6_Q_vcmp_eq_VwVw(lo,zero)),1);
    HVX_Vector residual_hi=Q6_Vw_vsub_VwVw(Q6_Vw_vsub_VwVw(numerator_hi,hi),borrow);
    HVX_VectorPred bad=Q6_Q_or_QQ(Q6_Q_not_Q(qrange),Q6_Q_not_Q(Q6_Q_vcmp_eq_VwVw(residual_hi,Q6_Vw_vasr_VwR(residual,31))));
    /* Exact full-product certificate: floor(seed * 2^s) differs from the
     * exact quotient by at most eight. Include <1 discarded seed bit and
     * the final IEEE half-ULP: relative inverse error <9.5/2^23.
     * At |code|<=127, including native multiply rounding, this is below
     * 2^-12. Outside that boundary interval the RNE integer cannot change. */
    bad=Q6_Q_or_QQ(bad,Q6_Q_vcmp_gt_VuwVuw(Q6_Vw_vabs_Vw(residual),Q6_Vw_vasl_VwR(m,3)));
    HVX_Vector inv=Q6_Vw_vadd_VwVw(normalized_inverse,Q6_Vw_vasl_VwR(Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(127),e),23));
    HVX_Vector de=Q6_Vw_vadd_VwVw(Q6_Vw_vsub_VwVw(e,Q6_V_vsplat_R(8)),Q6_V_vand_QR(dh,1));
    HVX_Vector d=Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwR(de,23),dq);
    HVX_Vector half=Q6_V_vand_VV(Q6_Vw_vadd_VwVw(d,Q6_Vw_vadd_VwVw(Q6_V_vsplat_R(4095),Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(d,13),one))),Q6_V_vsplat_R(0xffffe000));
    *(HVX_Vector*)scale=half;*(HVX_Vector*)inverse=inv;
    uint32_t dbits[32] __attribute__((aligned(128))),risk[32] __attribute__((aligned(128)));*(HVX_Vector*)dbits=d;*(HVX_Vector*)risk=Q6_V_vand_QR(bad,-1);
    for(unsigned i=0;i<32;i++){
        uint32_t mb;memcpy(&mb,maximum+i,4);unsigned me=mb>>23;
        if(!mb){scale[i]=inverse[i]=0;continue;}
        if(risk[i]||me<8||me>=255||dbits[i]<0x38800000u||dbits[i]>0x477fe000u){float m0=maximum[i],d0=m0/127.f;scale[i]=q6_half_round(d0);inverse[i]=m0?127.f/m0:0;}
    }
}

/* Q15 seed at a1024-bin midpoint, then one integer Newton correction.
 * The seed's relative error is <0.00052, hence |2^38-m*seed|<2^28.
 * Low32 subtraction therefore recovers the complete signed residual.
 * vmpyo.s1 computes (residual*seed)>>15 without saturation in this range.
 * No approximate floating multiply or cancellation occurs in the inverse.
 * All2^23 normalized mantissas must pass the <=8-ULP selftest before use;
 * final quantized codes still use the original exact Scalar tie path. */
#include "q6-inverse-lut.inc"
void q6_ggml_scale32_guarded_fast(const float*restrict maximum,float*restrict scale,float*restrict inverse,const uint32_t*restrict seeds){
    const HVX_Vector zero=Q6_V_vzero(),one=Q6_V_vsplat_R(1);
    HVX_Vector original=*(const HVX_Vector*)maximum,ef=Q6_Vuw_vlsr_VuwR(original,23);
    HVX_VectorPred regular=Q6_Q_and_QQ(Q6_Q_vcmp_gt_VwVw(ef,Q6_V_vsplat_R(7)),Q6_Q_vcmp_gt_VwVw(Q6_V_vsplat_R(255),ef));
    HVX_Vector bits=Q6_V_vmux_QVV(regular,original,Q6_V_vsplat_R(0x3f800000));
    HVX_Vector e=Q6_Vuw_vlsr_VuwR(bits,23),m=Q6_V_vor_VV(Q6_V_vand_VV(bits,Q6_V_vsplat_R(0x7fffff)),Q6_V_vsplat_R(0x800000));
    HVX_Vector r=*(const HVX_Vector*)seeds;
    HVX_Vector residual=Q6_Vw_vsub_VwVw(zero,Q6_Vw_vmpyie_VwVuh(m,r));
    HVX_Vector low=Q6_Vw_vmpyie_VwVuh(residual,r);
    HVX_Vector high=Q6_Vw_vmpyo_VwVh_s1_sat(residual,Q6_Vw_vasl_VwR(r,16));
    HVX_Vector quotient=Q6_Vw_vasr_VwR(high,14),remainder=Q6_V_vand_VV(low,Q6_V_vsplat_R(0x1fffffff));
    HVX_Vector correction=round_quotient(quotient,remainder,Q6_V_vsplat_R(0x20000000));
    HVX_Vector refined=Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwR(r,9),correction);
    HVX_Vector product=Q6_Vw_vsub_VwVw(Q6_Vw_vasl_VwR(refined,7),refined),leading=Q6_Vuw_vcl0_Vuw(product);
    HVX_Vector shift=Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(8),leading),divisor=Q6_Vw_vasl_VwVw(one,shift);
    HVX_Vector iq=Q6_Vw_vasr_VwVw(product,shift);
    iq=round_quotient(iq,Q6_V_vand_VV(product,Q6_Vw_vsub_VwVw(divisor,one)),divisor);
    HVX_Vector ie=Q6_Vw_vsub_VwVw(Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(260),e),leading);
    *(HVX_Vector*)inverse=Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwR(ie,23),iq);
    HVX_Vector threshold=Q6_V_vsplat_R(127<<17);HVX_VectorPred dh=Q6_Q_not_Q(Q6_Q_vcmp_gt_VwVw(threshold,m));
    HVX_Vector dn=Q6_V_vmux_QVV(dh,Q6_Vw_vasl_VwR(m,6),Q6_Vw_vasl_VwR(m,7)),dr;
    HVX_Vector dq=divide127(dn,&dr);dq=round_quotient(dq,dr,Q6_V_vsplat_R(127));
    HVX_Vector de=Q6_Vw_vadd_VwVw(Q6_Vw_vsub_VwVw(e,Q6_V_vsplat_R(8)),Q6_V_vand_QR(dh,1));
    HVX_Vector d=Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwR(de,23),dq);
    HVX_Vector half=Q6_V_vand_VV(Q6_Vw_vadd_VwVw(d,Q6_Vw_vadd_VwVw(Q6_V_vsplat_R(4095),Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(d,13),one))),Q6_V_vsplat_R(0xffffe000));
    *(HVX_Vector*)scale=half;
    uint32_t dbits[32] __attribute__((aligned(128)));*(HVX_Vector*)dbits=d;
    for(unsigned i=0;i<32;i++){
        uint32_t mb;memcpy(&mb,maximum+i,4);unsigned me=mb>>23;
        if(!mb){scale[i]=inverse[i]=0;continue;}
        if(me<8||me>=255||dbits[i]<0x38800000u||dbits[i]>0x477fe000u){float m0=maximum[i],d0=m0/127.f;scale[i]=q6_half_round(d0);inverse[i]=m0?127.f/m0:0;}
    }
}
