/* Keep more independent query pairs in registers. Compiler memory barriers
 * bound temporary lifetimes to two pairs; they emit no DSP instructions.
 * Each output retains the exact original scale/round/add order across K32. */
static inline __attribute__((always_inline)) void scale_wide_body(scale_job*j,unsigned block){
    HVX_Vector*restrict acc=j->acc;const uint8_t*restrict raw=j->raw;
    const uint8_t*restrict codes=j->codes;const float*restrict scales=j->scales;
    const float*restrict input=j->c->scales+(size_t)j->token_base*j->groups;
    const unsigned groups=j->groups,parts=j->parts,stride=j->stride,start=j->start,interleaved=j->interleaved;
    const unsigned tile=j->tile,first=j->first,last=j->last;
    for(unsigned n=first;n<last;n++){
        const uint8_t*p=codes+((size_t)(tile+n)*groups+start)*stride+512;
        const float*s=scales+((size_t)(tile+n)*groups+start)*32;
        for(unsigned base=0;base<16;base+=block){
            HVX_Vector h0=acc[n*32+base*2],h1=acc[n*32+base*2+1],h2=acc[n*32+base*2+2],h3=acc[n*32+base*2+3];
            HVX_Vector h4=acc[n*32+base*2+4],h5=acc[n*32+base*2+5],h6=acc[n*32+base*2+6],h7=acc[n*32+base*2+7];
            HVX_Vector h8,h9,h10,h11,h12,h13,h14,h15;
            if(block==8){h8=acc[n*32+base*2+8];h9=acc[n*32+base*2+9];h10=acc[n*32+base*2+10];h11=acc[n*32+base*2+11];
                h12=acc[n*32+base*2+12];h13=acc[n*32+base*2+13];h14=acc[n*32+base*2+14];h15=acc[n*32+base*2+15];}
            for(unsigned b=0;b<parts;b++){
                HVX_Vector ws=*(const HVX_Vector*)(interleaved?(const float*)(p+b*stride):s+b*32);
                const HVX_Vector*r=(const HVX_Vector*)(raw+((size_t)n*parts+b)*2048)+base;
                const float*xs=input+start+b+(size_t)base*2*groups;
                #define SCALE_WIDE_PAIR(Q,L,R) do { \
                    HVX_VectorPair v=q6_int16_qfloat_pair(Q6_Vh_vdeal_Vh(r[Q])); \
                    L=Q6_Vqf32_vadd_Vqf32Vqf32(L,q6_dot_scaled_qf(Q6_V_lo_W(v),ws,xs[(size_t)(Q)*2*groups])); \
                    R=Q6_Vqf32_vadd_Vqf32Vqf32(R,q6_dot_scaled_qf(Q6_V_hi_W(v),ws,xs[((size_t)(Q)*2+1)*groups])); \
                } while(0)
                asm volatile("":::"memory");SCALE_WIDE_PAIR(0,h0,h1);SCALE_WIDE_PAIR(1,h2,h3);
                asm volatile("":::"memory");SCALE_WIDE_PAIR(2,h4,h5);SCALE_WIDE_PAIR(3,h6,h7);
                if(block==8){
                    asm volatile("":::"memory");SCALE_WIDE_PAIR(4,h8,h9);SCALE_WIDE_PAIR(5,h10,h11);
                    asm volatile("":::"memory");SCALE_WIDE_PAIR(6,h12,h13);SCALE_WIDE_PAIR(7,h14,h15);
                }
                #undef SCALE_WIDE_PAIR
            }
            acc[n*32+base*2]=h0;acc[n*32+base*2+1]=h1;acc[n*32+base*2+2]=h2;acc[n*32+base*2+3]=h3;
            acc[n*32+base*2+4]=h4;acc[n*32+base*2+5]=h5;acc[n*32+base*2+6]=h6;acc[n*32+base*2+7]=h7;
            if(block==8){acc[n*32+base*2+8]=h8;acc[n*32+base*2+9]=h9;acc[n*32+base*2+10]=h10;acc[n*32+base*2+11]=h11;
                acc[n*32+base*2+12]=h12;acc[n*32+base*2+13]=h13;acc[n*32+base*2+14]=h14;acc[n*32+base*2+15]=h15;}

        }
    }
}
static __attribute__((noinline)) void scale_wide_four(scale_job*j){scale_wide_body(j,4);}
static __attribute__((noinline)) void scale_wide_eight(scale_job*j){scale_wide_body(j,8);}
