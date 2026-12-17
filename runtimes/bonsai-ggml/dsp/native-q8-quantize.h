#pragma once
static int nearest_integer(float f) {
    float rounded = f+12582912.0f;
    int bits; memcpy(&bits,&rounded,4);
    return (bits&0x007fffff)-0x00400000;
}

static inline HVX_Vector q8k_round_to_i32_vec(HVX_Vector bits,HVX_Vector *risk_out) {
    const HVX_Vector one=Q6_V_vsplat_R(1),abs_mask=Q6_V_vsplat_R(0x7fffffff);
    const HVX_Vector a=Q6_V_vand_VV(bits,abs_mask);
    const HVX_Vector exponent=Q6_Vuw_vlsr_VuwR(a,23);
    const HVX_Vector shift=Q6_Vw_vmin_VwVw(Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(150),exponent),Q6_V_vsplat_R(31));
    const HVX_Vector mant=Q6_V_vor_VV(Q6_V_vand_VV(a,Q6_V_vsplat_R(0x7fffff)),Q6_V_vsplat_R(0x800000));
    const HVX_Vector whole=Q6_Vw_vasr_VwVw(mant,shift);
    const HVX_Vector half=Q6_Vw_vasl_VwVw(one,Q6_Vw_vsub_VwVw(shift,one));
    const HVX_Vector offset=Q6_Vw_vadd_VwVw(Q6_Vw_vsub_VwVw(half,one),Q6_V_vand_VV(whole,one));
    const HVX_Vector rounded=Q6_Vw_vasr_VwVw(Q6_Vw_vadd_VwVw(mant,offset),shift);
    const HVX_Vector sign=Q6_Vw_vasr_VwR(bits,31);
    const HVX_Vector remainder=Q6_V_vand_VV(mant,Q6_Vw_vsub_VwVw(Q6_Vw_vasl_VwR(half,1),one));
    const HVX_Vector distance=Q6_Vw_vabs_Vw(Q6_Vw_vsub_VwVw(remainder,half));
    *risk_out=Q6_V_vand_QR(Q6_Q_vcmp_gt_VwVw(Q6_V_vsplat_R(5),distance),-1);
    return Q6_Vw_vmin_VwVw(Q6_Vw_vsub_VwVw(Q6_V_vxor_VV(rounded,sign),sign),Q6_V_vsplat_R(127));
}

static inline void quantize_q8k_256_vecs(const float *input,HVX_Vector *q_lo_out,HVX_Vector *q_hi_out,float *scale_out) {
    static const int32_t lane_ids[32] __attribute__((aligned(128)))={
        0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31};
    const HVX_Vector ids=*(const HVX_Vector *)lane_ids;
    const HVX_Vector zero=Q6_V_vzero(),abs_mask=Q6_V_vsplat_R(0x7fffffff);
    HVX_Vector maxv=zero,maxid=Q6_V_vsplat_R(256);
    for(unsigned j=0;j<8u;++j) {
        const HVX_Vector a=Q6_V_vand_VV(*(const HVX_UVector *)(input+j*32u),abs_mask);
        const HVX_VectorPred update=Q6_Q_vcmp_gt_VuwVuw(a,maxv);
        maxv=Q6_Vw_vmax_VwVw(a,maxv);
        maxid=Q6_V_vmux_QVV(update,Q6_Vw_vadd_VwVw(ids,Q6_V_vsplat_R((int)(j*32u))),maxid);
    }
    HVX_Vector global=maxv;
    for(unsigned shift=4u;shift<128u;shift<<=1) global=Q6_Vw_vmax_VwVw(global,Q6_V_vror_VR(global,shift));
    const uint32_t amax=Q6_R_vextract_VR(global,0);
    if(!amax) {
        *q_lo_out=zero; *q_hi_out=zero; *scale_out=0.0f;
        return;
    }
    maxid=Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(global,maxv),maxid,Q6_V_vsplat_R(256));
    for(unsigned shift=4u;shift<128u;shift<<=1) maxid=Q6_Vw_vmin_VwVw(maxid,Q6_V_vror_VR(maxid,shift));
    const unsigned index=Q6_R_vextract_VR(maxid,0);
    const float iscale=-127.0f/input[index];
    *scale_out=input[index]*(-1.0f/127.0f);
    const HVX_Vector scale=splat_float(iscale);
    HVX_Vector risks=zero;
    HVX_Vector i0,i1,i2,i3;
    {
        HVX_Vector rj;
        i0=q8k_round_to_i32_vec(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(*(const HVX_UVector *)(input+0u),scale)),&rj);
        risks=Q6_V_vor_VV(risks,rj);
        i1=q8k_round_to_i32_vec(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(*(const HVX_UVector *)(input+32u),scale)),&rj);
        risks=Q6_V_vor_VV(risks,rj);
        i2=q8k_round_to_i32_vec(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(*(const HVX_UVector *)(input+64u),scale)),&rj);
        risks=Q6_V_vor_VV(risks,rj);
        i3=q8k_round_to_i32_vec(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(*(const HVX_UVector *)(input+96u),scale)),&rj);
        risks=Q6_V_vor_VV(risks,rj);
    }
    const HVX_Vector h0=Q6_Vh_vpack_VwVw_sat(i1,i0);
    const HVX_Vector h1=Q6_Vh_vpack_VwVw_sat(i3,i2);
    HVX_Vector q0=Q6_Vb_vpack_VhVh_sat(h1,h0);
    {
        HVX_Vector rj;
        i0=q8k_round_to_i32_vec(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(*(const HVX_UVector *)(input+128u),scale)),&rj);
        risks=Q6_V_vor_VV(risks,rj);
        i1=q8k_round_to_i32_vec(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(*(const HVX_UVector *)(input+160u),scale)),&rj);
        risks=Q6_V_vor_VV(risks,rj);
        i2=q8k_round_to_i32_vec(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(*(const HVX_UVector *)(input+192u),scale)),&rj);
        risks=Q6_V_vor_VV(risks,rj);
        i3=q8k_round_to_i32_vec(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(*(const HVX_UVector *)(input+224u),scale)),&rj);
        risks=Q6_V_vor_VV(risks,rj);
    }
    const HVX_Vector h2=Q6_Vh_vpack_VwVw_sat(i1,i0);
    const HVX_Vector h3=Q6_Vh_vpack_VwVw_sat(i3,i2);
    HVX_Vector q1=Q6_Vb_vpack_VhVh_sat(h3,h2);
    for(unsigned shift=4u;shift<128u;shift<<=1) risks=Q6_V_vor_VV(risks,Q6_V_vror_VR(risks,shift));
    if(__builtin_expect(Q6_R_vextract_VR(risks,0)!=0,0)) {
        int8_t qb[256] __attribute__((aligned(128)));
        for(unsigned i=0;i<256u;++i) {
            const int v=nearest_integer(input[i]*iscale);
            qb[i]=(int8_t)(v<127 ? v : 127);
        }
        q0=((const HVX_Vector *)qb)[0];
        q1=((const HVX_Vector *)qb)[1];
    }
    *q_lo_out=q0;
    *q_hi_out=q1;
}

static inline __attribute__((always_inline)) void quantize_q8k_impl(const float *x,int8_t *q,float *scales,unsigned cols,bool selective) {
    static const int32_t lane_ids[32] __attribute__((aligned(128)))={
        0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31};
    const HVX_Vector ids=*(const HVX_Vector *)lane_ids;
    const HVX_Vector zero=Q6_V_vzero(),abs_mask=Q6_V_vsplat_R(0x7fffffff);
    for (unsigned b=0;b<cols/256;++b) {
        if((b&3u)==0 && b+4<cols/256) {
            const unsigned rem=cols/256-b-4;
            Q6_l2fetch_AP((void *)(x+(b+4)*256),Q6_P_combine_RR(128,Q6_R_combine_RlRl(128,(rem<4?rem:4)*8)));
        }
        const float *input=x+b*256;
        HVX_Vector maxv=zero,maxid=Q6_V_vsplat_R(256);
        for(unsigned j=0;j<8;++j) {
            HVX_Vector a=Q6_V_vand_VV(*(const HVX_UVector *)(input+j*32),abs_mask);
            HVX_VectorPred update=Q6_Q_vcmp_gt_VuwVuw(a,maxv);
            maxv=Q6_Vw_vmax_VwVw(a,maxv);
            maxid=Q6_V_vmux_QVV(update,Q6_Vw_vadd_VwVw(ids,Q6_V_vsplat_R(j*32)),maxid);
        }
        HVX_Vector global=maxv;
        for(unsigned shift=4;shift<128;shift<<=1) global=Q6_Vw_vmax_VwVw(global,Q6_V_vror_VR(global,shift));
        const uint32_t amax=Q6_R_vextract_VR(global,0);
        if(!amax) {memset(q+b*256,0,256);scales[b*2]=scales[b*2+1]=0;continue;}
        maxid=Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(global,maxv),maxid,Q6_V_vsplat_R(256));
        for(unsigned shift=4;shift<128;shift<<=1) maxid=Q6_Vw_vmin_VwVw(maxid,Q6_V_vror_VR(maxid,shift));
        const unsigned index=Q6_R_vextract_VR(maxid,0);
        const float iscale=-127.0f/input[index];
        scales[b*2]=scales[b*2+1]=input[index]*(-1.0f/127.0f);
        const HVX_Vector scale=splat_float(iscale);
        HVX_Vector ints[4],risks=zero;
        for(unsigned g=0;g<2u;++g) {
            for(unsigned j=0;j<4u;++j) {
                const HVX_Vector bits=Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(*(const HVX_UVector *)(input+(g*4u+j)*32u),scale));
                HVX_Vector risk;
                ints[j]=q8k_round_to_i32_vec(bits,&risk);
                risks=Q6_V_vor_VV(risks,risk);
            }
            const HVX_Vector h0=Q6_Vh_vpack_VwVw_sat(ints[1],ints[0]);
            const HVX_Vector h1=Q6_Vh_vpack_VwVw_sat(ints[3],ints[2]);
            *(HVX_Vector *)(q+b*256+g*128)=Q6_Vb_vpack_VhVh_sat(h1,h0);
        }
        for(unsigned shift=4;shift<128;shift<<=1) risks=Q6_V_vor_VV(risks,Q6_V_vror_VR(risks,shift));
        if(__builtin_expect(Q6_R_vextract_VR(risks,0)!=0,0)) {
            if(!selective) {
                // Preserve scalar rounding when a product lies beside a half-integer.
                for(unsigned i=0;i<256;++i) {int v=nearest_integer(input[i]*iscale);q[b*256+i]=v<127 ? v : 127;}
            } else {
                for(unsigned i=0;i<256;++i) {
                    const float bits_f=input[i]*iscale;
                    uint32_t b32; memcpy(&b32,&bits_f,4);
                    const uint32_t ab=b32&0x7fffffffu;
                    const int exp=(int)(ab>>23u);
                    const int sh=(150-exp)<31 ? (150-exp) : 31;
                    const uint32_t mant=(ab&0x7fffffu)|0x800000u;
                    const uint32_t half=(sh>0) ? (1u<<(sh-1)) : 0u;
                    const uint32_t rem=mant&((half<<1u)-1u);
                    const int32_t dist=(int32_t)rem-(int32_t)half;
                    if((dist<0 ? -dist : dist)<5) {
                        int v=nearest_integer(bits_f);q[b*256+i]=v<127 ? v : 127;
                    }
                }
            }
        }
    }
}

static void quantize_q8k(const float *x,int8_t *q,float *scales,unsigned cols,bool selective) {
    if(selective)quantize_q8k_impl(x,q,scales,cols,true);
    else quantize_q8k_impl(x,q,scales,cols,false);
}

