/* IEEE finite F32 subtraction with guard/round/sticky bits. Native QFloat
 * subtraction can lose low bits before range-reduction cancellation.
 * This is integer HVX arithmetic; no input or parameter is requantized. */
static __attribute__((noinline)) HVX_Vector softmax_ieee_sub(HVX_Vector left,HVX_Vector right){
    HVX_Vector zero=Q6_V_vzero(),one=Q6_V_vsplat_R(1),signbit=Q6_V_vsplat_R(0x80000000u);
    HVX_Vector a=Q6_V_vand_VV(left,Q6_V_vsplat_R(0x7fffffff)),b=Q6_V_vand_VV(right,Q6_V_vsplat_R(0x7fffffff));
    HVX_VectorPred swap=Q6_Q_vcmp_gt_VuwVuw(b,a),same=Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(Q6_V_vxor_VV(left,right),signbit),zero);
    HVX_Vector big=Q6_V_vmux_QVV(swap,b,a),small=Q6_V_vmux_QVV(swap,a,b);
    HVX_Vector eb=Q6_Vuw_vlsr_VuwR(big,23),es=Q6_Vuw_vlsr_VuwR(small,23);
    HVX_Vector mb=Q6_V_vor_VV(Q6_V_vand_VV(big,Q6_V_vsplat_R(0x7fffff)),Q6_V_vand_QR(Q6_Q_not_Q(Q6_Q_vcmp_eq_VwVw(eb,zero)),0x800000));
    HVX_Vector ms=Q6_V_vor_VV(Q6_V_vand_VV(small,Q6_V_vsplat_R(0x7fffff)),Q6_V_vand_QR(Q6_Q_not_Q(Q6_Q_vcmp_eq_VwVw(es,zero)),0x800000));
    eb=Q6_Vw_vmax_VwVw(eb,one);es=Q6_Vw_vmax_VwVw(es,one);
    HVX_Vector distance=Q6_Vw_vmin_VwVw(Q6_Vw_vsub_VwVw(eb,es),Q6_V_vsplat_R(31));
    mb=Q6_Vw_vasl_VwR(mb,3);ms=Q6_Vw_vasl_VwR(ms,3);
    HVX_Vector discarded=Q6_V_vand_VV(ms,Q6_Vw_vsub_VwVw(Q6_Vw_vasl_VwVw(one,distance),one));
    ms=Q6_V_vor_VV(Q6_Vw_vasr_VwVw(ms,distance),Q6_V_vand_QR(Q6_Q_not_Q(Q6_Q_vcmp_eq_VwVw(discarded,zero)),1));
    HVX_Vector magnitude=Q6_V_vmux_QVV(same,Q6_Vw_vsub_VwVw(mb,ms),Q6_Vw_vadd_VwVw(mb,ms));
    HVX_Vector leading=Q6_Vuw_vcl0_Vuw(magnitude),shift=Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(8),leading),positive=Q6_Vw_vmax_VwVw(shift,one);
    HVX_Vector whole=Q6_Vw_vasr_VwVw(magnitude,positive),half=Q6_Vw_vasl_VwVw(one,Q6_Vw_vsub_VwVw(positive,one));
    HVX_Vector bias=Q6_Vw_vadd_VwVw(Q6_Vw_vsub_VwVw(half,one),Q6_V_vand_VV(whole,one));
    HVX_Vector rounded=Q6_Vw_vasr_VwVw(Q6_Vw_vadd_VwVw(magnitude,bias),positive);
    HVX_Vector exact=Q6_Vw_vasl_VwVw(magnitude,Q6_Vw_vmax_VwVw(Q6_Vw_vsub_VwVw(zero,shift),zero));
    HVX_Vector mantissa=Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(shift,zero),rounded,exact);
    HVX_VectorPred carry=Q6_Q_vcmp_gt_VuwVuw(mantissa,Q6_V_vsplat_R(0xffffff));
    mantissa=Q6_V_vmux_QVV(carry,Q6_Vuw_vlsr_VuwR(mantissa,1),mantissa);
    HVX_Vector exponent=Q6_Vw_vadd_VwVw(Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(eb,Q6_V_vsplat_R(5)),leading),Q6_V_vand_QR(carry,1));
    HVX_Vector packed=Q6_V_vor_VV(Q6_Vw_vasl_VwR(exponent,23),Q6_V_vand_VV(mantissa,Q6_V_vsplat_R(0x7fffff)));
    HVX_Vector sub_shift=Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(Q6_Vw_vsub_VwVw(one,exponent),zero),Q6_V_vsplat_R(31));
    packed=Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(one,exponent),Q6_Vw_vasr_VwVw(mantissa,sub_shift),packed);
    packed=Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(exponent,Q6_V_vsplat_R(254)),Q6_V_vsplat_R(0x7f800000),packed);
    HVX_Vector left_sign=Q6_V_vand_VV(left,signbit),right_sign=Q6_V_vand_VV(right,signbit);
    HVX_Vector sign=Q6_V_vmux_QVV(same,Q6_V_vmux_QVV(swap,Q6_V_vxor_VV(right_sign,signbit),left_sign),left_sign);
    sign=Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(magnitude,zero),Q6_V_vmux_QVV(same,zero,left_sign),sign);
    packed=Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(magnitude,zero),zero,packed);
    return Q6_V_vor_VV(packed,sign);
}
/* Range reduction has x<=0 and hi=n*ln2_high, n near x/ln2. For nonzero
 * n their exponents differ by at most one, and their exact difference
 * fits24 integer magnitude bits. Zero n simply retains x. */
static inline HVX_Vector softmax_near_sub(HVX_Vector x,HVX_Vector hi,HVX_Vector n){
    HVX_Vector zero=Q6_V_vzero(),one=Q6_V_vsplat_R(1),mask=Q6_V_vsplat_R(0x7fffff);
    HVX_Vector ax=Q6_V_vand_VV(x,Q6_V_vsplat_R(0x7fffffff)),ah=Q6_V_vand_VV(hi,Q6_V_vsplat_R(0x7fffffff));
    HVX_Vector ex=Q6_Vuw_vlsr_VuwR(ax,23),eh=Q6_Vuw_vlsr_VuwR(ah,23),common=Q6_Vw_vmin_VwVw(ex,eh);
    HVX_Vector mx=Q6_V_vor_VV(Q6_V_vand_VV(ax,mask),Q6_V_vsplat_R(0x800000)),mh=Q6_V_vor_VV(Q6_V_vand_VV(ah,mask),Q6_V_vsplat_R(0x800000));
    mx=Q6_Vw_vasl_VwVw(mx,Q6_Vw_vmin_VwVw(Q6_Vw_vsub_VwVw(ex,common),one));
    mh=Q6_Vw_vasl_VwVw(mh,Q6_Vw_vmin_VwVw(Q6_Vw_vsub_VwVw(eh,common),one));
    HVX_VectorPred no_n=Q6_Q_vcmp_eq_VwVw(n,zero);
    HVX_Vector difference=Q6_V_vmux_QVV(no_n,zero,Q6_Vw_vsub_VwVw(mh,mx)),f=q6_int_float(difference);
    HVX_Vector offset=Q6_Vw_vasl_VwR(Q6_Vw_vsub_VwVw(common,Q6_V_vsplat_R(150)),23);
    f=Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(difference,zero),zero,Q6_Vw_vadd_VwVw(f,offset));
    return Q6_V_vmux_QVV(no_n,x,f);
}
static inline HVX_Vector softmax_high(HVX_Vector ni){
    HVX_Vector zero=Q6_V_vzero(),integer=Q6_Vw_vmpyie_VwVuh(ni,Q6_V_vsplat_R(22713)),hi=q6_int_float(integer);
    return Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(integer,zero),zero,Q6_Vw_vsub_VwVw(hi,Q6_V_vsplat_R(15*8388608)));
}
static inline HVX_Vector softmax_exp(HVX_Vector x){
    HVX_Vector minimum=q6_splat(-80),zero=Q6_V_vzero();HVX_VectorPred under=Q6_Q_vcmp_gt_VsfVsf(minimum,x);
    x=Q6_V_vmux_QVV(under,minimum,x);x=Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(x,zero),zero,x);
    HVX_Vector ni=q6_float_int(q6_add(q6_mul(x,q6_splat(1.4426950408889634f)),q6_splat(-.5f))),nf=q6_int_float(ni);
    /* ln2_high=22713*2^-15. Construct its integer multiple exactly;
     * native QFloat multiplication's odd rounding otherwise perturbs the
     * large term before cancellation by about one F32 ULP. */
    HVX_Vector hi=softmax_high(ni);
    HVX_Vector r=q6_sub(softmax_near_sub(x,hi,ni),q6_mul(nf,q6_splat(1.428606765330187e-6f)));
    HVX_Vector p=q6_splat(1.0f/5040);p=q6_add(q6_splat(1.0f/720),q6_mul(r,p));p=q6_add(q6_splat(1.0f/120),q6_mul(r,p));
    p=q6_add(q6_splat(1.0f/24),q6_mul(r,p));p=q6_add(q6_splat(1.0f/6),q6_mul(r,p));p=q6_add(q6_splat(.5f),q6_mul(r,p));
    p=q6_add(q6_splat(1),q6_mul(r,p));p=q6_add(q6_splat(1),q6_mul(r,p));p=Q6_Vw_vadd_VwVw(p,Q6_Vw_vasl_VwR(ni,23));
    return Q6_V_vmux_QVV(under,zero,p);
}
