#ifndef GQ_FIXED96_H
#define GQ_FIXED96_H
/* Exact signed 96-bit accumulators, one independent value per HVX lane.
 * Activation digit GEMMs need at most 70 bits for K <= 8192. Combining
 * integer digits before ONE IEEE rounding avoids intermediate FP error. */
static inline void gq_fixed96_add(HVX_Vector *low,HVX_Vector *middle,HVX_Vector *high,HVX_Vector value,unsigned shift) {
    HVX_Vector zero=Q6_V_vzero(),sign=Q6_Vw_vasr_VwR(value,31),a,b,c;
    if(shift<32){a=Q6_Vw_vasl_VwR(value,shift);b=shift?Q6_Vw_vasr_VwR(value,32-shift):sign;c=sign;}
    else {a=zero;b=Q6_Vw_vasl_VwR(value,shift-32);c=shift==32?sign:Q6_Vw_vasr_VwR(value,64-shift);}
    HVX_Vector lo=Q6_Vw_vadd_VwVw(*low,a),carry=Q6_V_vand_QR(Q6_Q_vcmp_gt_VuwVuw(*low,lo),1);
    HVX_Vector mid=Q6_Vw_vadd_VwVw(*middle,b),carry1=Q6_V_vand_QR(Q6_Q_vcmp_gt_VuwVuw(*middle,mid),1);
    HVX_Vector next=Q6_Vw_vadd_VwVw(mid,carry),carry2=Q6_V_vand_QR(Q6_Q_vcmp_gt_VuwVuw(mid,next),1);
    *low=lo;*middle=next;*high=Q6_Vw_vadd_VwVw(Q6_Vw_vadd_VwVw(*high,c),Q6_Vw_vadd_VwVw(carry1,carry2));
}
/* Exact compact representation S=256*H+R. H is signed64; R collects the
 * nonnegative low8 remainders only for digit shifts below8. Six of the
 * eight digit products therefore update two words instead of three.
 * K<=16384 and the signed14x6 digit bounds keep every partial H in int64.
 * The original96-bit representation remains available for larger K. */
static inline __attribute__((always_inline)) void gq_compact64_add(HVX_Vector *low,HVX_Vector *high,HVX_Vector *remainder,HVX_Vector value,unsigned shift) {
    HVX_Vector a,b;
    if(shift>=8) {
        unsigned bits=shift-8;
        a=Q6_Vw_vasl_VwR(value,bits);
        b=bits?Q6_Vw_vasr_VwR(value,32-bits):Q6_Vw_vasr_VwR(value,31);
    } else {
        a=Q6_Vw_vasr_VwR(value,8-shift);b=Q6_Vw_vasr_VwR(a,31);
        HVX_Vector tail=Q6_Vw_vasl_VwR(Q6_V_vand_VV(value,Q6_V_vsplat_R((1u<<(8-shift))-1)),shift);
        *remainder=Q6_Vw_vadd_VwVw(*remainder,tail);
    }
    HVX_VectorPred carry=Q6_Q_vsetq_R(0);
    *low=Q6_Vw_vadd_VwVwQ_carry(*low,a,&carry);
    *high=Q6_Vw_vadd_VwVwQ_carry(*high,b,&carry);
}
static inline __attribute__((always_inline)) void gq_compact64_expand(HVX_Vector low,HVX_Vector high,HVX_Vector remainder,
        HVX_Vector *lo96,HVX_Vector *mid96,HVX_Vector *hi96) {
    HVX_VectorPred carry=Q6_Q_vsetq_R(0);
    HVX_Vector next=Q6_Vw_vadd_VwVwQ_carry(low,Q6_Vuw_vlsr_VuwR(remainder,8),&carry);
    high=Q6_Vw_vadd_VwVwQ_carry(high,Q6_V_vzero(),&carry);
    *lo96=Q6_V_vor_VV(Q6_Vw_vasl_VwR(next,8),Q6_V_vand_VV(remainder,Q6_V_vsplat_R(255)));
    *mid96=Q6_V_vor_VV(Q6_Vw_vasl_VwR(high,8),Q6_Vuw_vlsr_VuwR(next,24));
    *hi96=Q6_Vw_vasr_VwR(high,24);
}
static inline HVX_Vector gq_normalized_word(HVX_Vector high,HVX_Vector next,HVX_Vector zeros) {
    HVX_Vector lower=Q6_Vw_vlsr_VwVw(next,Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(32),zeros));
    lower=Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(zeros,Q6_V_vzero()),Q6_V_vzero(),lower);
    return Q6_V_vor_VV(Q6_Vw_vasl_VwVw(high,zeros),lower);
}
static inline HVX_Vector gq_fixed96_float(HVX_Vector lo,HVX_Vector mid,HVX_Vector hi,int exponent) {
    HVX_Vector zero=Q6_V_vzero(),one=Q6_V_vsplat_R(1),all=Q6_V_vsplat_R(-1),sign=Q6_V_vand_VV(hi,Q6_V_vsplat_R(0x80000000));
    HVX_VectorPred negative=Q6_Q_vcmp_gt_VwVw(zero,hi),lz=Q6_Q_vcmp_eq_VwVw(lo,zero),mz=Q6_Q_vcmp_eq_VwVw(mid,zero);
    HVX_Vector alo=Q6_V_vmux_QVV(negative,Q6_Vw_vsub_VwVw(zero,lo),lo);
    HVX_Vector amid=Q6_V_vmux_QVV(negative,Q6_Vw_vadd_VwVw(Q6_V_vxor_VV(mid,all),Q6_V_vand_QR(lz,1)),mid);
    HVX_Vector ahi=Q6_V_vmux_QVV(negative,Q6_Vw_vadd_VwVw(Q6_V_vxor_VV(hi,all),Q6_V_vand_QR(Q6_Q_and_QQ(lz,mz),1)),hi);
    HVX_Vector zh=Q6_Vuw_vcl0_Vuw(ahi),zm=Q6_Vuw_vcl0_Vuw(amid),zl=Q6_Vuw_vcl0_Vuw(alo);
    HVX_VectorPred has_hi=Q6_Q_not_Q(Q6_Q_vcmp_eq_VwVw(ahi,zero)),has_mid=Q6_Q_not_Q(Q6_Q_vcmp_eq_VwVw(amid,zero));
    HVX_Vector top=Q6_V_vmux_QVV(has_hi,gq_normalized_word(ahi,amid,zh),Q6_V_vmux_QVV(has_mid,gq_normalized_word(amid,alo,zm),Q6_Vw_vasl_VwVw(alo,zl)));
    HVX_Vector lost_hi=Q6_V_vor_VV(Q6_Vw_vasl_VwVw(amid,zh),alo),lost_mid=Q6_Vw_vasl_VwVw(alo,zm);
    HVX_Vector lost=Q6_V_vmux_QVV(has_hi,lost_hi,Q6_V_vmux_QVV(has_mid,lost_mid,zero));
    HVX_Vector length=Q6_V_vmux_QVV(has_hi,Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(96),zh),Q6_V_vmux_QVV(has_mid,Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(64),zm),Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(32),zl)));
    HVX_Vector mantissa=Q6_Vuw_vlsr_VuwR(top,8),tail=Q6_V_vand_VV(top,Q6_V_vsplat_R(255));
    HVX_Vector increment=Q6_V_vand_QR(Q6_Q_vcmp_gt_VwVw(tail,Q6_V_vsplat_R(128)),1);
    HVX_Vector odd_or_sticky=Q6_V_vor_VV(Q6_V_vand_VV(mantissa,one),Q6_V_vand_QR(Q6_Q_not_Q(Q6_Q_vcmp_eq_VwVw(lost,zero)),1));
    increment=Q6_V_vor_VV(increment,Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(tail,Q6_V_vsplat_R(128)),odd_or_sticky,zero));
    HVX_Vector exp=Q6_Vw_vadd_VwVw(length,Q6_V_vsplat_R(125-exponent));
    HVX_Vector bits=Q6_V_vor_VV(sign,Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwR(exp,23),Q6_Vw_vadd_VwVw(mantissa,increment)));
    return Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(length,zero),zero,bits);
}
#endif
