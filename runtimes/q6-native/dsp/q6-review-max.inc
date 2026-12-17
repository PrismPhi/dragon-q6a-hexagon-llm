/* Reduce eight independent G32 rows without eight Scalar extracts.
 * Each shuffle interleaves the group axis and halves the reduction axis.
 * The result contains the same eight positive IEEE maxima four times. */
static inline HVX_Vector review_max_merge(HVX_Vector a,HVX_Vector b,int bytes){
    HVX_VectorPair p=Q6_W_vshuff_VVR(b,a,-bytes);
    return Q6_Vw_vmax_VwVw(Q6_V_lo_W(p),Q6_V_hi_W(p));
}
static inline HVX_Vector review_max8(const float*x){
    HVX_Vector mask=Q6_V_vsplat_R(0x7fffffff);
    HVX_Vector a=Q6_V_vand_VV(*(const HVX_UVector*)(x+0*32),mask),b=Q6_V_vand_VV(*(const HVX_UVector*)(x+1*32),mask);
    HVX_Vector c=Q6_V_vand_VV(*(const HVX_UVector*)(x+2*32),mask),d=Q6_V_vand_VV(*(const HVX_UVector*)(x+3*32),mask);
    HVX_Vector e=Q6_V_vand_VV(*(const HVX_UVector*)(x+4*32),mask),f=Q6_V_vand_VV(*(const HVX_UVector*)(x+5*32),mask);
    HVX_Vector g=Q6_V_vand_VV(*(const HVX_UVector*)(x+6*32),mask),h=Q6_V_vand_VV(*(const HVX_UVector*)(x+7*32),mask);
    a=review_max_merge(a,b,4);c=review_max_merge(c,d,4);e=review_max_merge(e,f,4);g=review_max_merge(g,h,4);
    a=review_max_merge(a,c,8);e=review_max_merge(e,g,8);a=review_max_merge(a,e,16);
    a=Q6_Vw_vmax_VwVw(a,Q6_V_vror_VR(a,32));return Q6_Vw_vmax_VwVw(a,Q6_V_vror_VR(a,64));
}
static inline void review_maxima(const float*x,unsigned groups,float*out){
    HVX_Vector r[4];
    #pragma unroll
    for(unsigned b=0;b<4;b++)r[b]=groups>=8*(b+1)?review_max8(x+b*256):Q6_V_vzero();
    HVX_Vector lo=Q6_V_lo_W(Q6_W_vshuff_VVR(r[1],r[0],-32)),hi=Q6_V_lo_W(Q6_W_vshuff_VVR(r[3],r[2],-32));
    *(HVX_Vector*)out=Q6_V_lo_W(Q6_W_vshuff_VVR(hi,lo,-64));
    for(unsigned g=groups/8*8;g<groups;g++){
        HVX_Vector m=Q6_V_vand_VV(*(const HVX_UVector*)(x+g*32),Q6_V_vsplat_R(0x7fffffff));
        for(unsigned s=4;s<128;s*=2)m=Q6_Vw_vmax_VwVw(m,Q6_V_vror_VR(m,s));
        unsigned bits=Q6_R_vextract_VR(m,0);memcpy(out+g,&bits,4);
    }
}
