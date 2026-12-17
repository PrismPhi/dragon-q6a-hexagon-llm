#pragma once
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#include "hmx-prefill-trits.h"
static void hmx_expand_b5(const uint8_t *packed,uint8_t *linear,uint8_t *weight) {
    const HVX_Vector factor=Q6_Vb_vsplat_R(57);
    const HVX_Vector trit0=*(const HVX_Vector *)hmx_prefill_trits[0];
    const HVX_Vector trit1=*(const HVX_Vector *)hmx_prefill_trits[1];
    const HVX_Vector trit2=*(const HVX_Vector *)hmx_prefill_trits[2];
    for(unsigned g=0;g<26;++g) {
        const HVX_Vector code=__builtin_nontemporal_load((const HVX_Vector *)(packed+g*128));
        const HVX_VectorPair product=Q6_Wuh_vmpy_VubVub(code,factor);
        const HVX_Vector hi=Q6_Vub_vlsr_VubR(Q6_Vb_vshuffo_VbVb(Q6_V_hi_W(product),Q6_V_lo_W(product)),1);
        const HVX_Vector lo=Q6_Vb_vsub_VbVb(code,Q6_Vb_vadd_VbVb(hi,Q6_Vh_vasl_VhR(hi,3)));
        HVX_Vector *dst=(HVX_Vector *)(linear+g*640);
        dst[0]=Q6_Vb_vdeal_Vb(Q6_Vb_vlut32_VbVbI(lo,trit0,0));
        dst[1]=Q6_Vb_vdeal_Vb(Q6_Vb_vlut32_VbVbI(lo,trit1,0));
        dst[2]=Q6_Vb_vdeal_Vb(Q6_Vb_vlut32_VbVbI(hi,trit0,0));
        if(g<25) {
            dst[3]=Q6_Vb_vdeal_Vb(Q6_Vb_vlut32_VbVbI(hi,trit1,0));
            dst[4]=Q6_Vb_vdeal_Vb(Q6_Vb_vlut32_VbVbI(hi,trit2,0));
        }
    }
    for(unsigned group=0;group<32;++group) {
        const HVX_Vector *v=(const HVX_Vector *)(linear+group*512);
        const HVX_VectorPair ab=Q6_W_vshuff_VVR(v[1],v[0],-1),cd=Q6_W_vshuff_VVR(v[3],v[2],-1);
        const HVX_VectorPair low=Q6_W_vshuff_VVR(Q6_V_lo_W(cd),Q6_V_lo_W(ab),-2);
        const HVX_VectorPair high=Q6_W_vshuff_VVR(Q6_V_hi_W(cd),Q6_V_hi_W(ab),-2);
        const unsigned offset=(group/8)*1024+(group%8)*128;
        *(HVX_Vector *)(weight+offset)=Q6_V_lo_W(low);
        *(HVX_Vector *)(weight+4096+offset)=Q6_V_hi_W(low);
        *(HVX_Vector *)(weight+8192+offset)=Q6_V_lo_W(high);
        *(HVX_Vector *)(weight+12288+offset)=Q6_V_hi_W(high);
    }
}

