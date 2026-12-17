static void __attribute__((aligned(128))) B5_PAIR_COMPUTE_NAME(const struct b5_pair_job *p) {
    const struct tl2_job *j=&p->base;
    const HVX_Vector zero=Q6_V_vzero(),one=Q6_Vh_vsplat_R(0x3c00),factor=Q6_Vb_vsplat_R(57);
    if(j->first<j->last) {
        const unsigned remaining=(j->last-j->first)*j->blocks,count=remaining>4?4:remaining;
        Q6_l2fetch_AP((void *)(j->weights+(size_t)j->first*j->blocks*BONSAI_B5_TILE),Q6_P_combine_RR(128,Q6_R_combine_RlRl(128,count*28)));
    }
    for(unsigned tile=j->first;tile<j->last;++tile) {
        HVX_Vector total0[4],total1[4];
        for(unsigned q=0;q<4;++q) total0[q]=total1[q]=Q6_Vqf32_vadd_VsfVsf(zero,zero);
        for(unsigned b=0;b<j->blocks;++b) {
            const uint8_t *weights=j->weights+((size_t)tile*j->blocks+b)*BONSAI_B5_TILE;
            const unsigned remaining=(j->last-tile)*j->blocks-b;
            if(remaining>4 && !(b%4)) {
                const unsigned count=remaining>7?4:remaining-4;
                Q6_l2fetch_AP((void *)(weights+4*BONSAI_B5_TILE),Q6_P_combine_RR(128,Q6_R_combine_RlRl(128,count*28)));
            }
            HVX_Vector sum00=zero,sum01=zero,sum10=zero,sum11=zero;
            #pragma clang loop unroll(disable)
            for(unsigned g=0;g<26;++g) {
                const HVX_Vector code=B5_PAIR_LOAD(weights+g*128);
                const HVX_VectorPair product=Q6_Wuh_vmpy_VubVub(code,factor);
                const HVX_Vector hi=Q6_Vub_vlsr_VubR(Q6_Vb_vshuffo_VbVb(Q6_V_hi_W(product),Q6_V_lo_W(product)),1);
                const HVX_Vector lo=Q6_Vb_vsub_VbVb(code,Q6_Vb_vadd_VbVb(hi,Q6_Vh_vasl_VhR(hi,3)));
                const HVX_Vector table0=j->tables[b*26+g];
                const HVX_VectorPair a0=Q6_Wh_vlut16_VbVhR_nomatch(lo,table0,2);
                HVX_VectorPair c0=Q6_Wh_vlut16_VbVhR(hi,table0,0);
                c0=Q6_Wh_vlut16or_WhVbVhR(c0,hi,table0,1);
                sum00=Q6_Vh_vadd_VhVh(sum00,Q6_Vh_vadd_VhVh(Q6_V_lo_W(a0),Q6_V_lo_W(c0)));
                sum01=Q6_Vh_vadd_VhVh(sum01,Q6_Vh_vadd_VhVh(Q6_V_hi_W(a0),Q6_V_hi_W(c0)));
                const HVX_Vector table1=p->tables1[b*26+g];
                const HVX_VectorPair a1=Q6_Wh_vlut16_VbVhR_nomatch(lo,table1,2);
                HVX_VectorPair c1=Q6_Wh_vlut16_VbVhR(hi,table1,0);
                c1=Q6_Wh_vlut16or_WhVbVhR(c1,hi,table1,1);
                sum10=Q6_Vh_vadd_VhVh(sum10,Q6_Vh_vadd_VhVh(Q6_V_lo_W(a1),Q6_V_lo_W(c1)));
                sum11=Q6_Vh_vadd_VhVh(sum11,Q6_Vh_vadd_VhVh(Q6_V_hi_W(a1),Q6_V_hi_W(c1)));
            }
            HVX_Vector values0[4],values1[4];
            if(j->packed_int16) {
                const HVX_VectorPair f00=bonsai_int16_float_pair(sum00),f01=bonsai_int16_float_pair(sum01);
                const HVX_VectorPair f10=bonsai_int16_float_pair(sum10),f11=bonsai_int16_float_pair(sum11);
                values0[0]=Q6_V_lo_W(f00);values0[1]=Q6_V_hi_W(f00);values0[2]=Q6_V_lo_W(f01);values0[3]=Q6_V_hi_W(f01);
                values1[0]=Q6_V_lo_W(f10);values1[1]=Q6_V_hi_W(f10);values1[2]=Q6_V_lo_W(f11);values1[3]=Q6_V_hi_W(f11);
            } else {
                const HVX_VectorPair i00=Q6_Ww_vunpack_Vh(sum00),i01=Q6_Ww_vunpack_Vh(sum01);
                const HVX_VectorPair i10=Q6_Ww_vunpack_Vh(sum10),i11=Q6_Ww_vunpack_Vh(sum11);
                values0[0]=int_to_float(Q6_V_lo_W(i00));values0[1]=int_to_float(Q6_V_hi_W(i00));
                values0[2]=int_to_float(Q6_V_lo_W(i01));values0[3]=int_to_float(Q6_V_hi_W(i01));
                values1[0]=int_to_float(Q6_V_lo_W(i10));values1[1]=int_to_float(Q6_V_hi_W(i10));
                values1[2]=int_to_float(Q6_V_lo_W(i11));values1[3]=int_to_float(Q6_V_hi_W(i11));
            }
            const HVX_VectorPair s0=Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(B5_PAIR_LOAD(weights+BONSAI_B5_CODES)),one);
            const HVX_VectorPair s1=Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(B5_PAIR_LOAD(weights+BONSAI_B5_CODES+128)),one);
            const HVX_Vector scales[4]={Q6_V_lo_W(s0),Q6_V_hi_W(s0),Q6_V_lo_W(s1),Q6_V_hi_W(s1)};
            const HVX_Vector activation0=splat_float(j->scales[b]),activation1=splat_float(p->scales1[b]);
            #pragma unroll
            for(unsigned q=0;q<4;++q) {
                const HVX_Vector scale=Q6_Vsf_equals_Vqf32(scales[q]);
                const HVX_Vector d0=Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(scale,activation0));
                const HVX_Vector d1=Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(scale,activation1));
                total0[q]=Q6_Vqf32_vadd_Vqf32Vqf32(total0[q],Q6_Vqf32_vmpy_VsfVsf(values0[q],d0));
                total1[q]=Q6_Vqf32_vadd_Vqf32Vqf32(total1[q],Q6_Vqf32_vmpy_VsfVsf(values1[q],d1));
            }
        }
        for(unsigned q=0;q<4;++q) {
            const unsigned row=tile*128+q*32;
            if(row>=j->rows) break;
            const HVX_Vector v0=Q6_Vsf_equals_Vqf32(total0[q]),v1=Q6_Vsf_equals_Vqf32(total1[q]);
            if(row+32<=j->rows) {
                *(HVX_UVector *)(j->out+row)=v0;
                *(HVX_UVector *)(p->out1+row)=v1;
            } else {
                float tail[32] __attribute__((aligned(128)));
                *(HVX_Vector *)tail=v0;memcpy(j->out+row,tail,(j->rows-row)*4);
                *(HVX_Vector *)tail=v1;memcpy(p->out1+row,tail,(j->rows-row)*4);
            }
        }
    }
}


#undef B5_PAIR_COMPUTE_NAME
#undef B5_PAIR_LOAD
