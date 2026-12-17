#pragma once

// Paired signed INT16-to-QFloat normalization retaining exact F32 rounding.
static inline __attribute__((always_inline)) HVX_VectorPair bonsai_int16_qf32_pair(HVX_Vector x) {
    const HVX_Vector n=Q6_Vh_vnormamt_Vh(x),fraction=Q6_Vh_vasl_VhVh(x,n);
    HVX_Vector exponent=Q6_Vh_vsub_VhVh(Q6_Vh_vsplat_R(141),n);
    exponent=Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VhVh(x,Q6_V_vzero()),Q6_V_vzero(),exponent);
    return Q6_W_vshuff_VVR(fraction,exponent,-2);
}

static inline __attribute__((always_inline)) HVX_VectorPair bonsai_int16_float_pair(HVX_Vector x) {
    const HVX_VectorPair codes=bonsai_int16_qf32_pair(x);
    const HVX_Vector mask=Q6_V_vsplat_R(-2);
    return Q6_W_vcombine_VV(Q6_V_vand_VV(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(codes)),mask),
                           Q6_V_vand_VV(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(codes)),mask));
}
