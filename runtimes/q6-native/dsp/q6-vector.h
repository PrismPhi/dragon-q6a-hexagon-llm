#ifndef Q6_VECTOR_H
#define Q6_VECTOR_H
#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <hvx_hexagon_protos.h>
#include <string.h>
static inline HVX_Vector q6_splat(float x){int bits;memcpy(&bits,&x,4);return Q6_V_vsplat_R(bits);}
static inline HVX_Vector q6_mul(HVX_Vector a,HVX_Vector b){return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(a,b));}
static inline HVX_Vector q6_add(HVX_Vector a,HVX_Vector b){return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(a,b));}
static inline HVX_Vector q6_sub(HVX_Vector a,HVX_Vector b){return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(a,b));}
/* Normalized signed QFloat directly from integer dot sums. The native
 * implicit odd rounding contributes <1.2e-7 relative error; no large-bias
 * subtraction or IEEE repacking is needed in the matrix inner loop. */
static inline HVX_Vector q6_int_qfloat(HVX_Vector x){
    HVX_Vector n=Q6_Vw_vnormamt_Vw(x),fraction=Q6_Vw_vasl_VwVw(x,n);
    HVX_Vector value=Q6_V_vor_VV(fraction,Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(157),n));
    return Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(x,Q6_V_vzero()),Q6_V_vzero(),value);
}
static inline HVX_Vector q6_dot_scaled_qf(HVX_Vector normalized,HVX_Vector weight_scale,float input_scale){
    HVX_Vector scale=Q6_Vqf32_vmpy_VsfVsf(weight_scale,q6_splat(input_scale));
    scale=Q6_Vqf32_vadd_Vqf32Vqf32(scale,Q6_V_vzero());
    return Q6_Vqf32_vmpy_Vqf32Vqf32(normalized,scale);
}
static inline HVX_Vector q6_dot_scaled(HVX_Vector dot,HVX_Vector weight_scale,float input_scale){
    return q6_dot_scaled_qf(q6_int_qfloat(dot),weight_scale,input_scale);
}
/* Canonical normalized codes for two tokens' exact signed16 HMX sums.
 * normamt_w(sign_extend(h)) == normamt_h(h)+16, including -1 and INT16_MIN.
 * Interleave exponent and normalized fraction halves into the original
 * 32-bit QFloat code; zero is explicitly preserved. No FP approximation. */
static inline HVX_VectorPair q6_int16_qfloat_pair(HVX_Vector x){
    HVX_Vector n=Q6_Vh_vnormamt_Vh(x),fraction=Q6_Vh_vasl_VhVh(x,n);
    HVX_Vector exponent=Q6_Vh_vsub_VhVh(Q6_Vh_vsplat_R(141),n);
    exponent=Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VhVh(x,Q6_V_vzero()),Q6_V_vzero(),exponent);
    return Q6_W_vshuff_VVR(fraction,exponent,-2);
}
static inline HVX_Vector q6_int_float(HVX_Vector x){
    /* Exact IEEE encoding for |x| < 2^23. Avoid subtracting large magic floats:
     * v68 QFloat cancellation in that conversion loses small integer bits. */
    HVX_Vector a=Q6_Vw_vabs_Vw(x),leading=Q6_Vuw_vcl0_Vuw(a);
    HVX_Vector mantissa=Q6_V_vand_VV(Q6_Vw_vasl_VwVw(a,Q6_Vw_vsub_VwVw(leading,Q6_V_vsplat_R(8))),Q6_V_vsplat_R(0x7fffff));
    HVX_Vector exponent=Q6_Vw_vasl_VwR(Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(158),leading),23);
    HVX_Vector result=Q6_V_vor_VV(Q6_V_vor_VV(mantissa,exponent),Q6_V_vand_VV(x,Q6_V_vsplat_R(0x80000000u)));
    return Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(a,Q6_V_vzero()),Q6_V_vzero(),result);
}
static inline float q6_reduce(HVX_Vector x){for(unsigned s=4;s<128;s*=2)x=Q6_Vqf32_vadd_Vqf32Vqf32(x,Q6_V_vror_VR(x,s));int bits=Q6_R_vextract_VR(Q6_Vsf_equals_Vqf32(x),0);float f;memcpy(&f,&bits,4);return f;}
static inline HVX_Vector q6_float_int(HVX_Vector x){
    HVX_Vector sign=Q6_Vw_vasr_VwR(x,31),a=Q6_V_vand_VV(x,Q6_V_vsplat_R(0x7fffffff));
    HVX_Vector shift=Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(150),Q6_Vuw_vlsr_VuwR(a,23)),Q6_V_vzero()),Q6_V_vsplat_R(31));
    HVX_Vector mantissa=Q6_V_vor_VV(Q6_V_vand_VV(a,Q6_V_vsplat_R(0x7fffff)),Q6_V_vsplat_R(0x800000));
    HVX_Vector v=Q6_Vw_vasr_VwVw(mantissa,shift);return Q6_Vw_vsub_VwVw(Q6_V_vxor_VV(v,sign),sign);
}
/* Range-reduced exp on [-80,0]. Degree-7 polynomial evaluated cleanly in Vqf32. */
static inline HVX_Vector q6_exp_negative(HVX_Vector x){
    HVX_Vector minimum=q6_splat(-80),zero=Q6_V_vzero();HVX_VectorPred under=Q6_Q_vcmp_gt_VsfVsf(minimum,x);
    x=Q6_V_vmux_QVV(under,minimum,x);x=Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(x,zero),zero,x);
    HVX_Vector ni=q6_float_int(q6_add(q6_mul(x,q6_splat(1.4426950408889634f)),q6_splat(-.5f))),nf=q6_int_float(ni);
    HVX_Vector r=q6_sub(q6_sub(x,q6_mul(nf,q6_splat(.693145751953125f))),q6_mul(nf,q6_splat(1.428606765330187e-6f)));
    HVX_Vector rq=Q6_Vqf32_vadd_VsfVsf(r,zero);
    HVX_Vector pq=Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(r,q6_splat(1.0f/5040)),q6_splat(1.0f/720));
    pq=Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(rq,pq),q6_splat(1.0f/120));
    pq=Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(rq,pq),q6_splat(1.0f/24));
    pq=Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(rq,pq),q6_splat(1.0f/6));
    pq=Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(rq,pq),q6_splat(.5f));
    pq=Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(rq,pq),q6_splat(1));
    pq=Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(rq,pq),q6_splat(1));
    HVX_Vector p=Q6_Vsf_equals_Vqf32(pq);
    p=Q6_Vw_vadd_VwVw(p,Q6_Vw_vasl_VwR(ni,23));return Q6_V_vmux_QVV(under,zero,p);
}
static inline HVX_Vector q6_sigmoid(HVX_Vector x){
    HVX_Vector zero=Q6_V_vzero(),negative=Q6_V_vor_VV(x,Q6_V_vsplat_R(0x80000000u)),ex=q6_exp_negative(negative);
    HVX_Vector t=q6_mul(q6_sub(q6_splat(.5f),ex),q6_splat(2.0f/3)),inv=q6_splat(1);
    for(unsigned i=0;i<16;i++)inv=q6_add(q6_splat(1),q6_mul(t,inv));
    inv=q6_mul(q6_splat(2.0f/3),inv);
    return Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(zero,x),q6_mul(ex,inv),inv);
}
#ifdef __HVX__
static inline __attribute__((always_inline)) HVX_Vector q6_unpack_u16_f32(HVX_Vector u){
    const HVX_Vector v_zero=Q6_V_vzero(),v_7fff=Q6_V_vsplat_R(0x7fff),v_3ff=Q6_V_vsplat_R(0x03ff);
    const HVX_Vector v_exp112=Q6_V_vsplat_R(0x38000000),v_sign=Q6_V_vsplat_R(0x80000000u),v_132=Q6_V_vsplat_R(132);
    HVX_Vector mag16=Q6_V_vand_VV(u,v_7fff);
    HVX_Vector norm=Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwR(mag16,13),v_exp112);
    HVX_Vector n=Q6_Vw_vnormamt_Vw(mag16);
    HVX_Vector frac=Q6_Vuw_vlsr_VuwR(Q6_Vw_vasl_VwVw(mag16,n),7);
    HVX_Vector sub_nz=Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwR(Q6_Vw_vsub_VwVw(v_132,n),23),frac);
    HVX_Vector sub=Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(mag16,v_zero),v_zero,sub_nz);
    HVX_Vector body=Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(mag16,v_3ff),norm,sub);
    return Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vw_vasl_VwR(u,16),v_sign),body);
}
static inline __attribute__((always_inline)) HVX_Vector q6_compact_scale_vector(const uint8_t *data,size_t block){
    HVX_Vector half=*(const HVX_Vector *)(data+(block/2)*1152+1024);
    HVX_VectorPair extended=Q6_Wuw_vunpack_Vuh(half);
    return q6_unpack_u16_f32((block&1)?Q6_V_hi_W(extended):Q6_V_lo_W(extended));
}
static inline __attribute__((always_inline)) HVX_Vector q6_pack_f32_pair_u16_exact(HVX_Vector lo,HVX_Vector hi){
    const HVX_Vector v_zero=Q6_V_vzero(),v_absm=Q6_V_vsplat_R(0x7fffffff),v_min_norm=Q6_V_vsplat_R(0x38800000);
    const HVX_Vector v_exp112=Q6_V_vsplat_R(0x38000000),v_8000=Q6_V_vsplat_R(0x8000);
    HVX_Vector mag0=Q6_V_vand_VV(lo,v_absm),mag1=Q6_V_vand_VV(hi,v_absm);
    HVX_Vector risk=Q6_V_vor_VV(
        Q6_V_vand_VV(Q6_V_vand_QR(Q6_Q_vcmp_gt_VwVw(v_min_norm,mag0),-1),Q6_V_vand_QR(Q6_Q_vcmp_gt_VwVw(mag0,v_zero),-1)),
        Q6_V_vand_VV(Q6_V_vand_QR(Q6_Q_vcmp_gt_VwVw(v_min_norm,mag1),-1),Q6_V_vand_QR(Q6_Q_vcmp_gt_VwVw(mag1,v_zero),-1)));
    for(unsigned sh=4;sh<128;sh<<=1)risk=Q6_V_vor_VV(risk,Q6_V_vror_VR(risk,sh));
    if(Q6_R_vextract_VR(risk,0)){
        float fl[32] __attribute__((aligned(128))),fh[32] __attribute__((aligned(128)));
        uint32_t out[32] __attribute__((aligned(128)));
        *(HVX_Vector*)fl=lo;*(HVX_Vector*)fh=hi;
        for(unsigned j=0;j<32u;j++){
            uint32_t ul,uh;memcpy(&ul,fl+j,4);memcpy(&uh,fh+j,4);
            uint32_t hl=(ul>>16)&0x8000u,al=ul&0x7fffffffu;
            if(al>=0x38800000u)hl|=(al-0x38000000u)>>13;
            else if(al){unsigned e=al>>23;if(e>=102u)hl|=(((al&0x7fffffu)|0x800000u)>>(126u-e));}
            uint32_t hh=(uh>>16)&0x8000u,ah=uh&0x7fffffffu;
            if(ah>=0x38800000u)hh|=(ah-0x38000000u)>>13;
            else if(ah){unsigned e=ah>>23;if(e>=102u)hh|=(((ah&0x7fffffu)|0x800000u)>>(126u-e));}
            out[j]=(hh<<16)|hl;
        }
        return *(HVX_Vector*)out;
    }
    HVX_Vector n0=Q6_Vuw_vlsr_VuwR(Q6_Vw_vsub_VwVw(mag0,v_exp112),13);
    HVX_Vector n1=Q6_Vuw_vlsr_VuwR(Q6_Vw_vsub_VwVw(mag1,v_exp112),13);
    HVX_Vector h0=Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(lo,16),v_8000),Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(mag0,v_zero),v_zero,n0));
    HVX_Vector h1=Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(hi,16),v_8000),Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(mag1,v_zero),v_zero,n1));
    return Q6_V_vor_VV(h0,Q6_Vw_vasl_VwR(h1,16));
}
static inline void q6_pack_key128_hf(uint16_t*dst_block,unsigned lane,const float*src){
    uint32_t p01[32] __attribute__((aligned(128))),p23[32] __attribute__((aligned(128)));
    *(HVX_Vector*)p01=q6_pack_f32_pair_u16_exact(*(const HVX_UVector*)src,*(const HVX_UVector*)(src+32));
    *(HVX_Vector*)p23=q6_pack_f32_pair_u16_exact(*(const HVX_UVector*)(src+64),*(const HVX_UVector*)(src+96));
    uint32_t*d32=(uint32_t*)dst_block+lane;
    #pragma nounroll
    for(unsigned dim=0;dim<32u;dim++){d32[0]=p01[dim];d32[32]=p23[dim];d32+=64u;}
}
#endif
#endif
