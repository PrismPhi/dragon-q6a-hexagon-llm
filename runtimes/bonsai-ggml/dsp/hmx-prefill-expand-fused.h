#pragma once

struct hmx_trit_columns { HVX_Vector v0,v1,v2,v3,v4; };

static inline __attribute__((always_inline)) struct hmx_trit_columns hmx_expand_columns(
        const uint8_t *packed,unsigned g,HVX_Vector factor,HVX_Vector t0,HVX_Vector t1,HVX_Vector t2) {
    const HVX_Vector code=Q6_Vb_vdeal_Vb(__builtin_nontemporal_load((const HVX_Vector *)(packed+g*128)));
    const HVX_VectorPair product=Q6_Wuh_vmpy_VubVub(code,factor);
    const HVX_Vector hi=Q6_Vub_vlsr_VubR(Q6_Vb_vshuffo_VbVb(Q6_V_hi_W(product),Q6_V_lo_W(product)),1);
    const HVX_Vector lo=Q6_Vb_vsub_VbVb(code,Q6_Vb_vadd_VbVb(hi,Q6_Vh_vasl_VhR(hi,3)));
    return (struct hmx_trit_columns){Q6_Vb_vlut32_VbVbI(lo,t0,0),
        Q6_Vb_vlut32_VbVbI(lo,t1,0),Q6_Vb_vlut32_VbVbI(hi,t0,0),
        Q6_Vb_vlut32_VbVbI(hi,t1,0),Q6_Vb_vlut32_VbVbI(hi,t2,0)};
}

static inline __attribute__((always_inline)) void hmx_store_columns_nocs(
        uint8_t *weight,unsigned group,HVX_Vector a,HVX_Vector b,HVX_Vector c,HVX_Vector d) {
    const HVX_VectorPair ab=Q6_W_vshuff_VVR(b,a,-1),cd=Q6_W_vshuff_VVR(d,c,-1);
    const HVX_VectorPair low=Q6_W_vshuff_VVR(Q6_V_lo_W(cd),Q6_V_lo_W(ab),-2);
    const HVX_VectorPair high=Q6_W_vshuff_VVR(Q6_V_hi_W(cd),Q6_V_hi_W(ab),-2);
    const unsigned offset=(group/8)*1024+(group%8)*128;
    *(HVX_Vector *)(weight+offset)=Q6_V_lo_W(low);
    *(HVX_Vector *)(weight+4096+offset)=Q6_V_hi_W(low);
    *(HVX_Vector *)(weight+8192+offset)=Q6_V_lo_W(high);
    *(HVX_Vector *)(weight+12288+offset)=Q6_V_hi_W(high);
}

static inline __attribute__((always_inline)) void hmx_store_columns_with_cs(
        uint8_t *weight,unsigned group,HVX_Vector a,HVX_Vector b,HVX_Vector c,HVX_Vector d,
        HVX_Vector *cs0,HVX_Vector *cs1,HVX_Vector *cs2,HVX_Vector *cs3,HVX_Vector ones) {
    const HVX_VectorPair ab=Q6_W_vshuff_VVR(b,a,-1),cd=Q6_W_vshuff_VVR(d,c,-1);
    const HVX_VectorPair low=Q6_W_vshuff_VVR(Q6_V_lo_W(cd),Q6_V_lo_W(ab),-2);
    const HVX_VectorPair high=Q6_W_vshuff_VVR(Q6_V_hi_W(cd),Q6_V_hi_W(ab),-2);
    const unsigned offset=(group/8)*1024+(group%8)*128;
    const HVX_Vector w0=Q6_V_lo_W(low),w1=Q6_V_hi_W(low),w2=Q6_V_lo_W(high),w3=Q6_V_hi_W(high);
    *(HVX_Vector *)(weight+offset)=w0;
    *(HVX_Vector *)(weight+4096+offset)=w1;
    *(HVX_Vector *)(weight+8192+offset)=w2;
    *(HVX_Vector *)(weight+12288+offset)=w3;
    *cs0=Q6_Vw_vrmpyacc_VwVbVb(*cs0,w0,ones);
    *cs1=Q6_Vw_vrmpyacc_VwVbVb(*cs1,w1,ones);
    *cs2=Q6_Vw_vrmpyacc_VwVbVb(*cs2,w2,ones);
    *cs3=Q6_Vw_vrmpyacc_VwVbVb(*cs3,w3,ones);
}

static inline __attribute__((always_inline)) void hmx_store_columns(uint8_t *weight,unsigned group,
        HVX_Vector a,HVX_Vector b,HVX_Vector c,HVX_Vector d) {
    hmx_store_columns_nocs(weight,group,a,b,c,d);
}

static __attribute__((noinline)) void hmx_expand_b5_fused_corr(const uint8_t *packed,uint8_t *weight,HVX_Vector *corr_vh) {
    const HVX_Vector factor=Q6_Vb_vsplat_R(57),ones=Q6_Vb_vsplat_R(1);
    const HVX_Vector t0=*(const HVX_Vector *)hmx_prefill_trits[0];
    const HVX_Vector t1=*(const HVX_Vector *)hmx_prefill_trits[1];
    const HVX_Vector t2=*(const HVX_Vector *)hmx_prefill_trits[2];
    HVX_Vector cs0=Q6_V_vzero(),cs1=Q6_V_vzero(),cs2=Q6_V_vzero(),cs3=Q6_V_vzero();
    for(unsigned i=0;i<6;++i) {
        const struct hmx_trit_columns a=hmx_expand_columns(packed,i*4,factor,t0,t1,t2);
        hmx_store_columns_with_cs(weight,i*5,a.v0,a.v1,a.v2,a.v3,&cs0,&cs1,&cs2,&cs3,ones);
        const struct hmx_trit_columns b=hmx_expand_columns(packed,i*4+1,factor,t0,t1,t2);
        hmx_store_columns_with_cs(weight,i*5+1,a.v4,b.v0,b.v1,b.v2,&cs0,&cs1,&cs2,&cs3,ones);
        const struct hmx_trit_columns c=hmx_expand_columns(packed,i*4+2,factor,t0,t1,t2);
        hmx_store_columns_with_cs(weight,i*5+2,b.v3,b.v4,c.v0,c.v1,&cs0,&cs1,&cs2,&cs3,ones);
        const struct hmx_trit_columns d=hmx_expand_columns(packed,i*4+3,factor,t0,t1,t2);
        hmx_store_columns_with_cs(weight,i*5+3,c.v2,c.v3,c.v4,d.v0,&cs0,&cs1,&cs2,&cs3,ones);
        hmx_store_columns_with_cs(weight,i*5+4,d.v1,d.v2,d.v3,d.v4,&cs0,&cs1,&cs2,&cs3,ones);
    }
    const struct hmx_trit_columns a=hmx_expand_columns(packed,24,factor,t0,t1,t2);
    const struct hmx_trit_columns b=hmx_expand_columns(packed,25,factor,t0,t1,t2);
    hmx_store_columns_with_cs(weight,30,a.v0,a.v1,a.v2,a.v3,&cs0,&cs1,&cs2,&cs3,ones);
    hmx_store_columns_with_cs(weight,31,a.v4,b.v0,b.v1,b.v2,&cs0,&cs1,&cs2,&cs3,ones);
    corr_vh[0]=Q6_Vh_vasl_VhR(Q6_Vh_vpack_VwVw_sat(cs0,cs0),7);
    corr_vh[1]=Q6_Vh_vasl_VhR(Q6_Vh_vpack_VwVw_sat(cs1,cs1),7);
    corr_vh[2]=Q6_Vh_vasl_VhR(Q6_Vh_vpack_VwVw_sat(cs2,cs2),7);
    corr_vh[3]=Q6_Vh_vasl_VhR(Q6_Vh_vpack_VwVw_sat(cs3,cs3),7);
}

static __attribute__((noinline)) void hmx_expand_b5_fused(const uint8_t *packed,uint8_t *weight) {
    const HVX_Vector factor=Q6_Vb_vsplat_R(57);
    const HVX_Vector t0=*(const HVX_Vector *)hmx_prefill_trits[0];
    const HVX_Vector t1=*(const HVX_Vector *)hmx_prefill_trits[1];
    const HVX_Vector t2=*(const HVX_Vector *)hmx_prefill_trits[2];
    for(unsigned i=0;i<6;++i) {
        const struct hmx_trit_columns a=hmx_expand_columns(packed,i*4,factor,t0,t1,t2);
        hmx_store_columns_nocs(weight,i*5,a.v0,a.v1,a.v2,a.v3);
        const struct hmx_trit_columns b=hmx_expand_columns(packed,i*4+1,factor,t0,t1,t2);
        hmx_store_columns_nocs(weight,i*5+1,a.v4,b.v0,b.v1,b.v2);
        const struct hmx_trit_columns c=hmx_expand_columns(packed,i*4+2,factor,t0,t1,t2);
        hmx_store_columns_nocs(weight,i*5+2,b.v3,b.v4,c.v0,c.v1);
        const struct hmx_trit_columns d=hmx_expand_columns(packed,i*4+3,factor,t0,t1,t2);
        hmx_store_columns_nocs(weight,i*5+3,c.v2,c.v3,c.v4,d.v0);
        hmx_store_columns_nocs(weight,i*5+4,d.v1,d.v2,d.v3,d.v4);
    }
    const struct hmx_trit_columns a=hmx_expand_columns(packed,24,factor,t0,t1,t2);
    const struct hmx_trit_columns b=hmx_expand_columns(packed,25,factor,t0,t1,t2);
    hmx_store_columns_nocs(weight,30,a.v0,a.v1,a.v2,a.v3);
    hmx_store_columns_nocs(weight,31,a.v4,b.v0,b.v1,b.v2);
}

static __attribute__((noinline)) void hmx_expand_tl2_fused_corr(const uint8_t *packed,uint8_t *weight,HVX_Vector *corr_vh) {
    const HVX_Vector mask=Q6_Vb_vsplat_R(3),oneb=Q6_Vb_vsplat_R(1);
    HVX_Vector cs0=Q6_V_vzero(),cs1=Q6_V_vzero(),cs2=Q6_V_vzero(),cs3=Q6_V_vzero();
    for(unsigned g=0;g<32;++g) {
        const HVX_Vector code=Q6_Vb_vdeal_Vb(__builtin_nontemporal_load((const HVX_Vector *)(packed+g*128)));
        const HVX_Vector v0=Q6_Vb_vsub_VbVb(Q6_V_vand_VV(code,mask),oneb);
        const HVX_Vector v1=Q6_Vb_vsub_VbVb(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(code,2),mask),oneb);
        const HVX_Vector v2=Q6_Vb_vsub_VbVb(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(code,4),mask),oneb);
        const HVX_Vector v3=Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(code,6),oneb);
        hmx_store_columns_with_cs(weight,g,v0,v1,v2,v3,&cs0,&cs1,&cs2,&cs3,oneb);
    }
    corr_vh[0]=Q6_Vh_vasl_VhR(Q6_Vh_vpack_VwVw_sat(cs0,cs0),7);
    corr_vh[1]=Q6_Vh_vasl_VhR(Q6_Vh_vpack_VwVw_sat(cs1,cs1),7);
    corr_vh[2]=Q6_Vh_vasl_VhR(Q6_Vh_vpack_VwVw_sat(cs2,cs2),7);
    corr_vh[3]=Q6_Vh_vasl_VhR(Q6_Vh_vpack_VwVw_sat(cs3,cs3),7);
}

static __attribute__((noinline)) void hmx_expand_tl2_fused_nocs(const uint8_t *packed,uint8_t *weight) {
    const HVX_Vector mask=Q6_Vb_vsplat_R(3),oneb=Q6_Vb_vsplat_R(1);
    for(unsigned g=0;g<32;++g) {
        const HVX_Vector code=Q6_Vb_vdeal_Vb(__builtin_nontemporal_load((const HVX_Vector *)(packed+g*128)));
        const HVX_Vector v0=Q6_Vb_vsub_VbVb(Q6_V_vand_VV(code,mask),oneb);
        const HVX_Vector v1=Q6_Vb_vsub_VbVb(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(code,2),mask),oneb);
        const HVX_Vector v2=Q6_Vb_vsub_VbVb(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(code,4),mask),oneb);
        const HVX_Vector v3=Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(code,6),oneb);
        hmx_store_columns_nocs(weight,g,v0,v1,v2,v3);
    }
}

static inline void hmx_expand_b5_fused_impl(const uint8_t *packed,uint8_t *weight,HVX_Vector *corr_vh) {
    if(corr_vh) hmx_expand_b5_fused_corr(packed,weight,corr_vh);
    else hmx_expand_b5_fused(packed,weight);
}

static inline void hmx_expand_tl2_fused_impl(const uint8_t *packed,uint8_t *weight,HVX_Vector *corr_vh) {
    if(corr_vh) hmx_expand_tl2_fused_corr(packed,weight,corr_vh);
    else hmx_expand_tl2_fused_nocs(packed,weight);
}
