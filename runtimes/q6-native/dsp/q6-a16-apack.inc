/* User-authorized experimental activation policy: signed16, per-row exact
 * power-of-two scale, RNE codes in[-32767,32767]. Learned weights and KV are
 * unchanged. Integer bit operations also cover zero/subnormal F32 inputs. */
static int a16_exponent_bits(uint32_t bits){unsigned e=bits>>23;return !bits?0:e?141-(int)e:163-(31-__builtin_clz(bits));}
static int a16_metadata(q6_hvx*c,unsigned row,unsigned k,int*exponent,unsigned*precision){
    const float*x=c->a16_input+(size_t)row*c->a16_input_stride;HVX_Vector maximum=Q6_V_vzero();
    if(c->a16_group_size==32){
        int minimum=INT32_MAX,maximum_exponent=INT32_MIN;unsigned groups=k/32;
        int*map=c->a16_group_exponents+(size_t)row*groups;
        for(unsigned g=0;g<groups;g++){
            HVX_Vector m=Q6_V_vand_VV(*(const HVX_UVector*)(x+g*32),Q6_V_vsplat_R(0x7fffffff));
            for(unsigned shift=4;shift<128;shift*=2)m=Q6_Vw_vmax_VwVw(m,Q6_V_vror_VR(m,shift));
            uint32_t bits=Q6_R_vextract_VR(m,0);if((bits>>23)==255)return -104;
            map[g]=bits?a16_exponent_bits(bits):INT32_MIN;
            if(bits){if(map[g]<minimum)minimum=map[g];if(map[g]>maximum_exponent)maximum_exponent=map[g];}
        }
        int common=minimum==INT32_MAX?0:maximum_exponent<minimum+8?maximum_exponent:minimum+8;unsigned p=8;
        for(unsigned g=0;g<groups;g++){
            if(map[g]==INT32_MIN)map[g]=common;
            else{if(map[g]>common)map[g]=common;unsigned bits=15+common-map[g];if(bits>p)p=bits;}
        }
        *exponent=common;*precision=p;goto record;
    }
    for(unsigned i=0;i<k;i+=32)maximum=Q6_Vw_vmax_VwVw(maximum,Q6_V_vand_VV(*(const HVX_UVector*)(x+i),Q6_V_vsplat_R(0x7fffffff)));
    for(unsigned shift=4;shift<128;shift*=2)maximum=Q6_Vw_vmax_VwVw(maximum,Q6_V_vror_VR(maximum,shift));
    uint32_t bits=Q6_R_vextract_VR(maximum,0),e=bits>>23;if(e==255)return -104;
    *exponent=a16_exponent_bits(bits);*precision=bits?15:8;
record:
    if(!c->a16_quant_values||*exponent<c->a16_min_exponent)c->a16_min_exponent=*exponent;
    if(!c->a16_quant_values||*exponent>c->a16_max_exponent)c->a16_max_exponent=*exponent;
    c->a16_quant_values+=k;return 0;
}
static inline HVX_Vector a16_integer(HVX_Vector input,int exponent){
    HVX_Vector one=Q6_V_vsplat_R(1),zero=Q6_V_vzero(),magnitude=Q6_V_vand_VV(input,Q6_V_vsplat_R(0x7fffffff));
    HVX_Vector e=Q6_Vuw_vlsr_VuwR(magnitude,23),mantissa=Q6_V_vand_VV(magnitude,Q6_V_vsplat_R(0x7fffff));
    mantissa=Q6_V_vor_VV(mantissa,Q6_V_vand_QR(Q6_Q_not_Q(Q6_Q_vcmp_eq_VwVw(e,zero)),0x800000));
    HVX_Vector signed_shift=Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(150-exponent),Q6_Vw_vmax_VwVw(e,one));
    HVX_Vector shift=Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(signed_shift,one),Q6_V_vsplat_R(31));
    HVX_Vector whole=Q6_Vw_vasr_VwVw(mantissa,shift),half=Q6_Vw_vasl_VwVw(one,Q6_Vw_vsub_VwVw(shift,one));
    HVX_Vector remainder=Q6_V_vand_VV(mantissa,Q6_Vw_vsub_VwVw(Q6_Vw_vasl_VwVw(one,shift),one));
    HVX_Vector increment=Q6_V_vor_VV(Q6_V_vand_QR(Q6_Q_vcmp_gt_VwVw(remainder,half),1),
        Q6_V_vand_VV(Q6_V_vand_QR(Q6_Q_vcmp_eq_VwVw(remainder,half),-1),Q6_V_vand_VV(whole,one)));
    HVX_Vector left=Q6_Vw_vasl_VwVw(mantissa,Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(Q6_Vw_vsub_VwVw(zero,signed_shift),zero),Q6_V_vsplat_R(31)));
    HVX_Vector rounded=Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(one,signed_shift),left,Q6_Vw_vadd_VwVw(whole,increment));
    rounded=Q6_Vw_vmin_VwVw(rounded,Q6_V_vsplat_R(32767));HVX_Vector sign=Q6_Vw_vasr_VwR(input,31);
    return Q6_Vw_vsub_VwVw(Q6_V_vxor_VV(rounded,sign),sign);
}
/* Metadata bounds every finite magnitude before this helper is called.
 * For exponent<=148 even a subnormal needs a right shift of at least one.
 * RNE(x/2^s)=(x+2^(s-1)-1+((x>>s)&1))>>s. The biased 24-bit mantissa
 * remains below INT32_MAX, including the clamped s=31 zero-result case.
 * Extremely small subnormals retain the general left/right implementation. */
static inline HVX_Vector a16_integer_fast(HVX_Vector input,int exponent){
    if(exponent>148)return a16_integer(input,exponent);
    HVX_Vector one=Q6_V_vsplat_R(1),zero=Q6_V_vzero();
    HVX_Vector magnitude=Q6_V_vand_VV(input,Q6_V_vsplat_R(0x7fffffff));
    HVX_Vector e=Q6_Vuw_vlsr_VuwR(magnitude,23);
    HVX_Vector mantissa=Q6_V_vor_VV(Q6_V_vand_VV(magnitude,Q6_V_vsplat_R(0x7fffff)),
        Q6_V_vand_QR(Q6_Q_not_Q(Q6_Q_vcmp_eq_VwVw(e,zero)),0x800000));
    HVX_Vector shift=Q6_Vw_vmin_VwVw(Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(150-exponent),Q6_Vw_vmax_VwVw(e,one)),Q6_V_vsplat_R(31));
    HVX_Vector whole=Q6_Vw_vasr_VwVw(mantissa,shift);
    HVX_Vector half=Q6_Vw_vasl_VwVw(one,Q6_Vw_vsub_VwVw(shift,one));
    HVX_Vector bias=Q6_Vw_vadd_VwVw(Q6_Vw_vsub_VwVw(half,one),Q6_V_vand_VV(whole,one));
    HVX_Vector rounded=Q6_Vw_vmin_VwVw(Q6_Vw_vasr_VwVw(Q6_Vw_vadd_VwVw(mantissa,bias),shift),Q6_V_vsplat_R(32767));
    HVX_Vector sign=Q6_Vw_vasr_VwR(input,31);
    return Q6_Vw_vsub_VwVw(Q6_V_vxor_VV(rounded,sign),sign);
}
static inline HVX_Vector a16_group_integer(q6_hvx*c,unsigned row,unsigned group,unsigned groups,int common){
    int exponent=c->a16_group_size==32?c->a16_group_exponents[(size_t)row*groups+group]:common;
    HVX_Vector input=*(const HVX_UVector*)(c->a16_input+(size_t)row*c->a16_input_stride+group*32);
    HVX_Vector value=c->a16_fast_rne?a16_integer_fast(input,exponent):a16_integer(input,exponent);
    return Q6_Vw_vasl_VwR(value,common-exponent);
}
