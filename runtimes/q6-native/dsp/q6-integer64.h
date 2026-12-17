#ifndef Q6_INTEGER64_H
#define Q6_INTEGER64_H
/* Normalize a signed64 dyadic directly to the native signed QFloat format.
 * Low mantissa bits are supplied by the native implicit odd rounding. This
 * retains native QFloat precision; it is not an IEEE F32 bitexact conversion.
 * Input value is (hi:lo)*2^-exponent, finite/normal in the supported F16 path. */
static inline HVX_Vector q6_int64_qfloat(HVX_Vector lo,HVX_Vector hi,HVX_Vector exponent){
    HVX_Vector zero=Q6_V_vzero();
    HVX_VectorPred fits=Q6_Q_vcmp_eq_VwVw(hi,Q6_Vw_vasr_VwR(lo,31));
    HVX_Vector nl=Q6_Vw_vnormamt_Vw(lo),nh=Q6_Vw_vnormamt_Vw(hi);
    HVX_Vector lower=Q6_Vw_vlsr_VwVw(lo,Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(32),nh));
    lower=Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(nh,zero),zero,lower);
    HVX_Vector high=Q6_V_vor_VV(Q6_Vw_vasl_VwVw(hi,nh),lower);
    HVX_Vector top=Q6_V_vmux_QVV(fits,Q6_Vw_vasl_VwVw(lo,nl),high);
    /* Do not add an explicit rounding increment: the hardware supplies the
     * implicit low mantissa bit. Adding one here rounds the value twice. */
    HVX_Vector fraction=Q6_V_vand_VV(top,Q6_V_vsplat_R(-256));
    HVX_Vector e=Q6_V_vmux_QVV(fits,Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(157),nl),Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(189),nh));
    e=Q6_V_vand_VV(Q6_Vw_vsub_VwVw(e,exponent),Q6_V_vsplat_R(255));
    HVX_Vector value=Q6_V_vor_VV(fraction,e);
    return Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(Q6_V_vor_VV(lo,hi),zero),zero,value);
}
#endif
