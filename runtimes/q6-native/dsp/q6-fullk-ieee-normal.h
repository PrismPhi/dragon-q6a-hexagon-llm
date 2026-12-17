#ifndef QAT_IEEE_NORMAL_H
#define QAT_IEEE_NORMAL_H
/* Exact 24x24 product, split at bit16. The middle word is floor(product/2^16):
 * ma*mb_hi + ma_hi*mb_lo + floor(ma_lo*mb_lo/2^16), and cannot overflow.
 * No QFloat candidate or exponent-boundary repair is required. The caller
 * checks finite normal inputs and normal-range products, or exact zeros. */
static inline __attribute__((always_inline)) HVX_Vector q6a_ieee_multiply_normal(HVX_Vector a,HVX_Vector b) {
    HVX_Vector one=Q6_V_vsplat_R(1),zero=Q6_V_vzero(),mask=Q6_V_vsplat_R(0x7fffff);
    HVX_Vector ma=Q6_V_vor_VV(Q6_V_vand_VV(a,mask),Q6_V_vsplat_R(0x800000));
    HVX_Vector mb=Q6_V_vor_VV(Q6_V_vand_VV(b,mask),Q6_V_vsplat_R(0x800000));
    HVX_Vector p00=Q6_Vw_vmpyie_VwVuh(Q6_V_vand_VV(ma,Q6_V_vsplat_R(65535)),mb);
    HVX_Vector middle=Q6_Vw_vadd_VwVw(Q6_Vw_vmpyio_VwVh(ma,mb),Q6_Vw_vmpyie_VwVuh(Q6_Vuw_vlsr_VuwR(ma,16),mb));
    middle=Q6_Vw_vadd_VwVw(middle,Q6_Vuw_vlsr_VuwR(p00,16));
    HVX_Vector low=Q6_V_vor_VV(Q6_Vw_vasl_VwR(middle,16),Q6_V_vand_VV(p00,Q6_V_vsplat_R(65535)));
    HVX_Vector normalized=Q6_Vuw_vlsr_VuwR(middle,31),shift=Q6_Vw_vadd_VwVw(normalized,Q6_V_vsplat_R(23));
    HVX_Vector mantissa=Q6_Vw_vasl_VwVw(middle,Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(16),shift));
    mantissa=Q6_V_vand_VV(mantissa,Q6_V_vsplat_R(0xffffff));
    HVX_Vector half=Q6_Vw_vasl_VwVw(one,Q6_Vw_vsub_VwVw(shift,one));
    HVX_Vector tail=Q6_V_vand_VV(low,Q6_Vw_vsub_VwVw(Q6_Vw_vasl_VwR(half,1),one));
    HVX_Vector increment=Q6_V_vand_QR(Q6_Q_vcmp_gt_VwVw(tail,half),1);
    increment=Q6_V_vor_VV(increment,Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(tail,half),Q6_V_vand_VV(mantissa,one),zero));
    HVX_Vector ea=Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(a,23),Q6_V_vsplat_R(255));
    HVX_Vector eb=Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(b,23),Q6_V_vsplat_R(255));
    HVX_Vector exponent=Q6_Vw_vadd_VwVw(Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(ea,eb),Q6_V_vsplat_R(127)),normalized);
    HVX_Vector result=Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwR(Q6_Vw_vsub_VwVw(exponent,one),23),Q6_Vw_vadd_VwVw(mantissa,increment));
    HVX_Vector sign=Q6_V_vand_VV(Q6_V_vxor_VV(a,b),Q6_V_vsplat_R(0x80000000));
    HVX_VectorPred iszero=Q6_Q_or_QQ(Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(a,Q6_V_vsplat_R(0x7fffffff)),zero),Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(b,Q6_V_vsplat_R(0x7fffffff)),zero));
    return Q6_V_vmux_QVV(iszero,sign,Q6_V_vor_VV(result,sign));
}
static inline __attribute__((always_inline)) HVX_Vector q6a_ieee_add_normal(HVX_Vector a,HVX_Vector b) {
    HVX_Vector zero=Q6_V_vzero(),one=Q6_V_vsplat_R(1),abs_mask=Q6_V_vsplat_R(0x7fffffff);
    HVX_Vector aa=Q6_V_vand_VV(a,abs_mask),ab=Q6_V_vand_VV(b,abs_mask);
    HVX_VectorPred swap=Q6_Q_vcmp_gt_VwVw(ab,aa);
    HVX_Vector large=Q6_V_vmux_QVV(swap,b,a),small=Q6_V_vmux_QVV(swap,a,b);
    HVX_Vector el=Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(large,23),Q6_V_vsplat_R(255));
    HVX_Vector es=Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(small,23),Q6_V_vsplat_R(255));
    HVX_Vector ml=Q6_Vw_vasl_VwR(Q6_V_vor_VV(Q6_V_vand_VV(large,Q6_V_vsplat_R(0x7fffff)),Q6_V_vsplat_R(0x800000)),3);
    HVX_Vector ms=Q6_Vw_vasl_VwR(Q6_V_vor_VV(Q6_V_vand_VV(small,Q6_V_vsplat_R(0x7fffff)),Q6_V_vsplat_R(0x800000)),3);
    HVX_Vector distance=Q6_Vw_vmin_VwVw(Q6_Vw_vsub_VwVw(el,es),Q6_V_vsplat_R(31));
    HVX_Vector aligned=Q6_Vw_vasl_VwVw(ms,Q6_Vw_vsub_VwVw(zero,distance));
    HVX_Vector lost=Q6_Vw_vsub_VwVw(ms,Q6_Vw_vasl_VwVw(aligned,distance));
    aligned=Q6_V_vor_VV(aligned,Q6_V_vand_QR(Q6_Q_not_Q(Q6_Q_vcmp_eq_VwVw(lost,zero)),1));
    HVX_VectorPred same=Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(Q6_V_vxor_VV(a,b),Q6_V_vsplat_R(0x80000000)),zero);
    HVX_Vector sum=Q6_V_vmux_QVV(same,Q6_Vw_vadd_VwVw(ml,aligned),Q6_Vw_vsub_VwVw(ml,aligned));
    HVX_Vector shift=Q6_Vw_vsub_VwVw(Q6_Vuw_vcl0_Vuw(sum),Q6_V_vsplat_R(5));
    HVX_Vector carry=Q6_V_vand_QR(Q6_Q_vcmp_gt_VwVw(zero,shift),1);
    shift=Q6_Vw_vmax_VwVw(shift,zero);
    HVX_Vector normalized=Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(carry,zero),Q6_Vw_vasl_VwVw(sum,shift),
        Q6_V_vor_VV(Q6_Vuw_vlsr_VuwR(sum,1),Q6_V_vand_VV(sum,one)));
    HVX_Vector exponent=Q6_Vw_vadd_VwVw(Q6_Vw_vsub_VwVw(el,shift),carry);
    HVX_Vector mantissa=Q6_Vuw_vlsr_VuwR(normalized,3),tail=Q6_V_vand_VV(normalized,Q6_V_vsplat_R(7));
    HVX_Vector increment=Q6_V_vand_QR(Q6_Q_vcmp_gt_VwVw(tail,Q6_V_vsplat_R(4)),1);
    increment=Q6_V_vor_VV(increment,Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(tail,Q6_V_vsplat_R(4)),Q6_V_vand_VV(mantissa,one),zero));
    HVX_Vector result=Q6_V_vor_VV(Q6_V_vand_VV(large,Q6_V_vsplat_R(0x80000000)),
        Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwR(Q6_Vw_vsub_VwVw(exponent,one),23),Q6_Vw_vadd_VwVw(mantissa,increment)));
    result=Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(sum,zero),zero,result);
    HVX_VectorPred az=Q6_Q_vcmp_eq_VwVw(aa,zero),bz=Q6_Q_vcmp_eq_VwVw(ab,zero);
    result=Q6_V_vmux_QVV(az,b,Q6_V_vmux_QVV(bz,a,result));
    result=Q6_V_vmux_QVV(Q6_Q_and_QQ(az,bz),Q6_V_vand_VV(Q6_V_vand_VV(a,b),Q6_V_vsplat_R(0x80000000)),result);
    return result;
}
#endif
