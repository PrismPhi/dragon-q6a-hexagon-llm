#ifndef B5_PREFETCH_BLOCKS
#define B5_PREFETCH_BLOCKS 4
#endif
#ifndef B5_TILE_STEP
#define B5_TILE_STEP 1
#endif
#ifndef B5_JOIN
#define B5_JOIN2(a, b) a##b
#define B5_JOIN(a, b) B5_JOIN2(a, b)
#endif
#ifndef B5_STORE_TAIL_HELPER
#define B5_STORE_TAIL_HELPER 1
static __attribute__((noinline)) void b5_store_tail_vec(float *out, unsigned rem, HVX_Vector value) {
    float tail[32] __attribute__((aligned(128)));
    *(HVX_Vector *)tail = value;
    memcpy(out, tail, (size_t)rem * 4u);
}
#endif

// Instantiate with distinct load expressions; a runtime select can lose the NT hint.
static __attribute__((noinline, aligned(128))) void B5_JOIN(B5_COMPUTE_NAME, _tile)(
    const uint8_t *tile_weights,
    const uint8_t *next_tile_weights,
    const HVX_Vector *tables,
    const float *scales,
    float *out,
    unsigned rows,
    unsigned tile,
    unsigned blocks,
    unsigned tiles_rem,
    unsigned is_first_tile,
    unsigned packed_int16
) {
    const HVX_Vector zero=Q6_V_vzero(),one=Q6_Vh_vsplat_R(0x3c00),factor=Q6_Vb_vsplat_R(57);
    const HVX_Vector qzero=Q6_Vqf32_vadd_VsfVsf(zero,zero);
    HVX_Vector t0=qzero,t1=qzero,t2=qzero,t3=qzero;
    const unsigned half_pf=(unsigned)B5_PREFETCH_BLOCKS/2u;
    const unsigned pf_b=(blocks>half_pf) ? half_pf : (blocks>1u ? (blocks-1u) : 0u);
    for(unsigned b=0;b<blocks;++b) {
        const uint8_t *weights=tile_weights+(size_t)b*BONSAI_B5_TILE;
        const unsigned trigger=(is_first_tile && b<(unsigned)B5_PREFETCH_BLOCKS)
            ? (b==pf_b)
            : ((b%B5_PREFETCH_BLOCKS)==0u);
        if(trigger) {
            const unsigned lead=(is_first_tile && b==pf_b)
                ? ((unsigned)B5_PREFETCH_BLOCKS-pf_b)
                : (unsigned)B5_PREFETCH_BLOCKS;
            #if B5_TILE_STEP > 1
            (void)tiles_rem;
            if(b+lead<blocks) {
                const unsigned remaining=blocks-b-lead,count=remaining<B5_PREFETCH_BLOCKS ? remaining : B5_PREFETCH_BLOCKS;
                Q6_l2fetch_AP((void *)(weights+(size_t)lead*BONSAI_B5_TILE),Q6_P_combine_RR(128,Q6_R_combine_RlRl(128,count*28)));
            } else if(next_tile_weights) {
                const unsigned count=blocks<B5_PREFETCH_BLOCKS ? blocks : B5_PREFETCH_BLOCKS;
                Q6_l2fetch_AP((void *)next_tile_weights,Q6_P_combine_RR(128,Q6_R_combine_RlRl(128,count*28)));
            }
            #else
            (void)next_tile_weights;
            const unsigned remaining=tiles_rem*blocks-b;
            if(remaining>lead) {
                const unsigned rem_after=remaining-lead;
                const unsigned count=rem_after>B5_PREFETCH_BLOCKS ? B5_PREFETCH_BLOCKS : rem_after;
                Q6_l2fetch_AP((void *)(weights+(size_t)lead*BONSAI_B5_TILE),Q6_P_combine_RR(128,Q6_R_combine_RlRl(128,count*28)));
            }
            #endif
        }
        HVX_Vector sum0a=zero,sum0b=zero,sum1a=zero,sum1b=zero;
        #pragma clang loop unroll(disable)
        for(unsigned g=0;g<26;g+=2) {
            const HVX_Vector code0=B5_CODE_LOAD(weights+g*128);
            const HVX_Vector code1=B5_CODE_LOAD(weights+(g+1)*128);
            const HVX_Vector table0=tables[b*26+g];
            const HVX_Vector table1=tables[b*26+g+1];

            const HVX_VectorPair p0=Q6_Wuh_vmpy_VubVub(code0,factor);
            const HVX_Vector hi0=Q6_Vub_vlsr_VubR(Q6_Vb_vshuffo_VbVb(Q6_V_hi_W(p0),Q6_V_lo_W(p0)),1);
            const HVX_Vector lo0=Q6_Vb_vsub_VbVb(code0,Q6_Vb_vadd_VbVb(hi0,Q6_Vh_vasl_VhR(hi0,3)));
            const HVX_VectorPair a0=Q6_Wh_vlut16_VbVhR_nomatch(lo0,table0,2);
            HVX_VectorPair c0=Q6_Wh_vlut16_VbVhR(hi0,table0,0);
            c0=Q6_Wh_vlut16or_WhVbVhR(c0,hi0,table0,1);
            sum0a=Q6_Vh_vadd_VhVh(sum0a,Q6_Vh_vadd_VhVh(Q6_V_lo_W(a0),Q6_V_lo_W(c0)));
            sum1a=Q6_Vh_vadd_VhVh(sum1a,Q6_Vh_vadd_VhVh(Q6_V_hi_W(a0),Q6_V_hi_W(c0)));

            const HVX_VectorPair p1=Q6_Wuh_vmpy_VubVub(code1,factor);
            const HVX_Vector hi1=Q6_Vub_vlsr_VubR(Q6_Vb_vshuffo_VbVb(Q6_V_hi_W(p1),Q6_V_lo_W(p1)),1);
            const HVX_Vector lo1=Q6_Vb_vsub_VbVb(code1,Q6_Vb_vadd_VbVb(hi1,Q6_Vh_vasl_VhR(hi1,3)));
            const HVX_VectorPair a1=Q6_Wh_vlut16_VbVhR_nomatch(lo1,table1,2);
            HVX_VectorPair c1=Q6_Wh_vlut16_VbVhR(hi1,table1,0);
            c1=Q6_Wh_vlut16or_WhVbVhR(c1,hi1,table1,1);
            sum0b=Q6_Vh_vadd_VhVh(sum0b,Q6_Vh_vadd_VhVh(Q6_V_lo_W(a1),Q6_V_lo_W(c1)));
            sum1b=Q6_Vh_vadd_VhVh(sum1b,Q6_Vh_vadd_VhVh(Q6_V_hi_W(a1),Q6_V_hi_W(c1)));
        }
        const HVX_Vector sum0=Q6_Vh_vadd_VhVh(sum0a,sum0b);
        const HVX_Vector sum1=Q6_Vh_vadd_VhVh(sum1a,sum1b);
        const HVX_VectorPair s0=Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(B5_SCALE_LOAD(weights+BONSAI_B5_CODES)),one);
        const HVX_VectorPair s1=Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(B5_SCALE_LOAD(weights+BONSAI_B5_CODES+128)),one);
        const HVX_Vector ws0=Q6_V_lo_W(s0),ws1=Q6_V_hi_W(s0),ws2=Q6_V_lo_W(s1),ws3=Q6_V_hi_W(s1);
        const HVX_Vector activation_scale=splat_float(scales[b]);
        const HVX_Vector d0=Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(ws0),activation_scale));
        const HVX_Vector d1=Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(ws1),activation_scale));
        const HVX_Vector d2=Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(ws2),activation_scale));
        const HVX_Vector d3=Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(ws3),activation_scale));
        if(packed_int16) {
            const HVX_VectorPair f0=bonsai_int16_float_pair(sum0),f1=bonsai_int16_float_pair(sum1);
            t0=Q6_Vqf32_vadd_Vqf32Vqf32(t0,Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(f0),d0));
            t1=Q6_Vqf32_vadd_Vqf32Vqf32(t1,Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(f0),d1));
            t2=Q6_Vqf32_vadd_Vqf32Vqf32(t2,Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(f1),d2));
            t3=Q6_Vqf32_vadd_Vqf32Vqf32(t3,Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(f1),d3));
        } else {
            const HVX_VectorPair i0=Q6_Ww_vunpack_Vh(sum0),i1=Q6_Ww_vunpack_Vh(sum1);
            t0=Q6_Vqf32_vadd_Vqf32Vqf32(t0,Q6_Vqf32_vmpy_VsfVsf(int_to_float(Q6_V_lo_W(i0)),d0));
            t1=Q6_Vqf32_vadd_Vqf32Vqf32(t1,Q6_Vqf32_vmpy_VsfVsf(int_to_float(Q6_V_hi_W(i0)),d1));
            t2=Q6_Vqf32_vadd_Vqf32Vqf32(t2,Q6_Vqf32_vmpy_VsfVsf(int_to_float(Q6_V_lo_W(i1)),d2));
            t3=Q6_Vqf32_vadd_Vqf32Vqf32(t3,Q6_Vqf32_vmpy_VsfVsf(int_to_float(Q6_V_hi_W(i1)),d3));
        }
    }
    const HVX_Vector totals[4]={t0,t1,t2,t3};
    for(unsigned q=0;q<4;++q) {
        const unsigned row=tile*128+q*32;
        if(row>=rows) break;
        const HVX_Vector value=Q6_Vsf_equals_Vqf32(totals[q]);
        if(row+32<=rows) *(HVX_UVector *)(out+row)=value;
        else b5_store_tail_vec(out+row,rows-row,value);
    }
}

static void __attribute__((aligned(128))) B5_COMPUTE_NAME(void *data) {
    const struct tl2_job *j=data;
    if(j->first<j->last) {
        const unsigned remaining=(B5_TILE_STEP>1 ? 1 : j->last-j->first)*j->blocks,count=remaining>B5_PREFETCH_BLOCKS?B5_PREFETCH_BLOCKS:remaining;
        Q6_l2fetch_AP((void *)(j->weights+(size_t)j->first*j->blocks*BONSAI_B5_TILE),Q6_P_combine_RR(128,Q6_R_combine_RlRl(128,count*28)));
    }
    for(unsigned tile=j->first;tile<j->last;tile+=B5_TILE_STEP) {
        const uint8_t *tile_weights=j->weights+(size_t)tile*j->blocks*BONSAI_B5_TILE;
        const uint8_t *next_weights=(tile+B5_TILE_STEP<j->last)
            ? (j->weights+(size_t)(tile+B5_TILE_STEP)*j->blocks*BONSAI_B5_TILE) : NULL;
        B5_JOIN(B5_COMPUTE_NAME, _tile)(
            tile_weights,next_weights,j->tables,j->scales,j->out,j->rows,tile,j->blocks,j->last-tile,tile==j->first,j->packed_int16);
    }
}

#undef B5_COMPUTE_NAME
#undef B5_CODE_LOAD
#undef B5_SCALE_LOAD

#undef B5_PREFETCH_BLOCKS
#undef B5_TILE_STEP
