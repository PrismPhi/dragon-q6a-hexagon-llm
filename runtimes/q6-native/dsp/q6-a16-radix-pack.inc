/* A16/radix256 specialization. Keep A8, Karatsuba and wide-A branches out
 * of this loop. Group32's exponent span<=8 bounds the common integer to
 * 23 magnitude bits. K<=8192 therefore bounds each lane's K32 sum strictly
 * below 2^31; the final horizontal reduction still uses signed64. */
static __attribute__((noinline)) int prepare_a16_radix_region(q6_hvx*restrict c,const q6_tensor*restrict t,unsigned batch,
        uint16_t*restrict packed,int*restrict exps,unsigned*restrict biases,int64_t*restrict sums,unsigned first,unsigned last){
    const unsigned k=t->cols,groups=k/32;unsigned chosen[256];
    const float*restrict source=c->a16_input;const size_t stride=c->a16_input_stride;
    const unsigned grouped=c->a16_group_size==32;
    c->fullk_a22_rows=c->fullk_a24_rows=0;
    for(unsigned row=first*32;row<batch&&row<last*32;row++){
        int e=a16_metadata(c,row,k,exps+row,chosen+row);if(e)return e;
        if(chosen[row]>23)return -100;
        if(chosen[row]>c->fullk_peak_a_precision)c->fullk_peak_a_precision=chosen[row];
        c->fullk_a22_rows+=chosen[row]<=21;c->fullk_a24_rows++;
    }
    const size_t plane=(size_t)groups*1024+c->a16_plane_gap_bytes/2;
    const HVX_Vector zero=Q6_V_vzero(),mask=Q6_V_vsplat_R(255);
    for(unsigned tile=first;tile<last;tile++){
        const int*restrict map=c->a16_group_exponents;
        unsigned rows=batch-tile*32<32?batch-tile*32:32,p=8;
        for(unsigned r=0;r<rows;r++)if(chosen[tile*32+r]>p)p=chosen[tile*32+r];
        const unsigned hb=1u<<(p-8);const HVX_Vector bias=Q6_V_vsplat_R(hb);
        biases[tile]=hb;c->fullk_a_shift[tile]=8;
        uint16_t*restrict dest=packed+(size_t)tile*plane*2;
        for(unsigned pair=0;pair<32;pair+=2){
            unsigned r0=tile*32+pair,r1=r0+1;
            const float*x0=pair<rows?source+(size_t)r0*stride:NULL,*x1=pair+1<rows?source+(size_t)r1*stride:NULL;
            const int*m0=grouped&&x0?map+(size_t)r0*groups:NULL,*m1=grouped&&x1?map+(size_t)r1*groups:NULL;
            int common0=x0?exps[r0]:0,common1=x1?exps[r1]:0;
            HVX_Vector sum0=zero,sum1=zero;
            for(unsigned g=0;g<groups;g++){
                int e0=m0?m0[g]:common0,e1=m1?m1[g]:common1;
                HVX_Vector i0=x0?Q6_Vw_vasl_VwR(a16_integer_fast(*(const HVX_UVector*)(x0+g*32),e0),common0-e0):zero;
                HVX_Vector i1=x1?Q6_Vw_vasl_VwR(a16_integer_fast(*(const HVX_UVector*)(x1+g*32),e1),common1-e1):zero;
                sum0=Q6_Vw_vadd_VwVw(sum0,i0);sum1=Q6_Vw_vadd_VwVw(sum1,i1);
                HVX_Vector hi0=Q6_Vw_vadd_VwVw(Q6_Vw_vasr_VwR(i0,8),bias),hi1=Q6_Vw_vadd_VwVw(Q6_Vw_vasr_VwR(i1,8),bias);
                HVX_Vector lo0=Q6_V_vand_VV(i0,mask),lo1=Q6_V_vand_VV(i1,mask);
                uint16_t*at=dest+(size_t)g*1024+pair*32;
                *(HVX_Vector*)at=Q6_Vh_vshuff_Vh(Q6_Vuh_vpack_VwVw_sat(hi1,hi0));
                *(HVX_Vector*)(at+plane)=Q6_Vh_vshuff_Vh(Q6_Vuh_vpack_VwVw_sat(lo1,lo0));
            }
            int32_t a[32] __attribute__((aligned(128))),b[32] __attribute__((aligned(128)));
            *(HVX_Vector*)a=sum0;*(HVX_Vector*)b=sum1;int64_t sa=0,sb=0;
            for(unsigned q=0;q<32;q++){sa+=a[q];sb+=b[q];}
            if(x0)sums[r0]=sa;if(x1)sums[r1]=sb;
        }
    }
    c->fullk_verified_a=batch*k;return 0;
}
