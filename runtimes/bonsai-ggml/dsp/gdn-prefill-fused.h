// Keep four gated state rows in registers and accumulate dots in Vqf32 until reduction.
static void gdn_prefill_fused_128(float * restrict state, const float * restrict q,
        const float * restrict k, const float * restrict v, float gate, float beta,
        float scale, float * restrict attn) {
    const HVX_Vector vg=hvx_vec_splat_f32(gate);
    const HVX_Vector vb=hvx_vec_splat_f32(beta);
    const HVX_Vector vs=hvx_vec_splat_f32(scale);
    for(unsigned row=0;row<128;row+=4) {
        HVX_Vector gated[4][4];
        HVX_Vector_x4 sums;
        #pragma unroll
        for(unsigned r=0;r<4;++r) sums.v[r]=Q6_V_vzero();
        #pragma unroll
        for(unsigned j=0;j<4;++j) {
            const HVX_Vector key=hvx_vmem(k+j*32);
            #pragma unroll
            for(unsigned r=0;r<4;++r) {
                gated[r][j]=Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_vmem(state+(row+r)*128+j*32),vg));
                sums.v[r]=Q6_Vqf32_vadd_Vqf32Vqf32(sums.v[r],Q6_Vqf32_vmpy_VsfVsf(gated[r][j],key));
            }
        }
        #pragma unroll
        for(unsigned r=0;r<4;++r) sums.v[r]=Q6_Vsf_equals_Vqf32(sums.v[r]);
        const HVX_Vector values=Q6_V_vror_VR(hvx_vmemu(v+(row&~31u)),(row&31u)*4);
        float delta[32] __attribute__((aligned(128)));
        hvx_vmem(delta)=Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
            Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(values,hvx_vec_reduce_sum_f32x4(sums))),vb));
        #pragma unroll
        for(unsigned r=0;r<4;++r) sums.v[r]=Q6_V_vzero();
        #pragma unroll
        for(unsigned j=0;j<4;++j) {
            const HVX_Vector key=hvx_vmem(k+j*32),query=hvx_vmem(q+j*32);
            #pragma unroll
            for(unsigned r=0;r<4;++r) {
                const HVX_Vector updated=Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                    Q6_Vqf32_vmpy_VsfVsf(key,hvx_vec_splat_f32(delta[r])),gated[r][j]));
                hvx_vmem(state+(row+r)*128+j*32)=updated;
                sums.v[r]=Q6_Vqf32_vadd_Vqf32Vqf32(sums.v[r],Q6_Vqf32_vmpy_VsfVsf(updated,query));
            }
        }
        #pragma unroll
        for(unsigned r=0;r<4;++r) sums.v[r]=Q6_Vsf_equals_Vqf32(sums.v[r]);
        hvx_vec_store_u(attn+row,4*sizeof(float),Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hvx_vec_reduce_sum_f32x4(sums),vs)));
    }
}
