static void PREFILL_FA_WORKER(unsigned nth,unsigned ith,void *data) {
    struct htp_ops_context *o=data;
    const struct htp_tensor *q=o->src[0],*k=o->src[1],*mask=o->src[3];
    const unsigned heads=q->ne[2],tokens=q->ne[1],pairs=(tokens+1)/2,length=k->ne[1],repeat=heads/k->ne[2];
    float scale;memcpy(&scale,o->op_params,4);
    float scores[2][4096] __attribute__((aligned(128)));
    for(unsigned task=ith;task<heads*pairs;task+=nth) {
        const unsigned head=task/pairs,token=(task%pairs)*2,live=tokens-token<2 ? 1 : 2;
        HVX_Vector query[2][8];
        for(unsigned h=0;h<2;++h) for(unsigned j=0;j<8;++j)
            query[h][j]=h<live ? *(const HVX_UVector *)((uintptr_t)q->data+head*q->nb[2]+(token+h)*q->nb[1]+j*128) : Q6_V_vzero();
#if PREFILL_FA_CACHED
        const uintptr_t keys=(uintptr_t)o->ctx->vtcm_base+(size_t)(head/repeat)*length*1024;
        const uintptr_t values=(uintptr_t)o->ctx->vtcm_base+(size_t)(k->ne[2]+head/repeat)*length*1024;
        const unsigned k_stride=1024,v_stride=1024,chunk_stride=256;
#else
        const struct htp_tensor *v=o->src[2];
        const uintptr_t keys=(uintptr_t)k->data+(head/repeat)*k->nb[2];
        const uintptr_t values=(uintptr_t)v->data+(head/repeat)*v->nb[2];
        const unsigned k_stride=k->nb[1],v_stride=v->nb[1],chunk_stride=128;
#endif
        const __fp16 *m[2];
        for(unsigned h=0;h<2;++h) m[h]=mask ? (const __fp16 *)((uintptr_t)mask->data+(token+h)*mask->nb[1]+(head%mask->ne[2])*mask->nb[2]) : NULL;
        float maximum[2]={-INFINITY,-INFINITY};
        for(unsigned i=0;i<length;++i) {
            const float bias0=m[0] ? (float)m[0][i] : 0,bias1=live<2 ? -INFINITY : m[1] ? (float)m[1][i] : 0;
            if(bias0==-INFINITY && bias1==-INFINITY) {scores[0][i]=scores[1][i]=-INFINITY;continue;}
            if((i%8)==0 && i+16<=length && k_stride>=512 && k_stride<=65535)
                Q6_l2fetch_AP((void *)(keys+(i+8)*k_stride),Q6_P_combine_RR(k_stride,Q6_R_combine_RlRl(PREFILL_FA_ROW_BYTES,8)));
            HVX_Vector dot0=Q6_V_vzero(),dot1=Q6_V_vzero();
            #pragma unroll
            for(unsigned j=0;j<4;++j) {
                const HVX_VectorPair key=PREFILL_FA_LOAD((const void *)(keys+i*k_stride+j*chunk_stride));
                const HVX_Vector lo=PREFILL_FA_LO(key),hi=PREFILL_FA_HI(key);
                dot0=Q6_Vqf32_vadd_Vqf32Vqf32(dot0,Q6_Vqf32_vmpy_VsfVsf(query[0][j*2],lo));
                dot0=Q6_Vqf32_vadd_Vqf32Vqf32(dot0,Q6_Vqf32_vmpy_VsfVsf(query[0][j*2+1],hi));
                dot1=Q6_Vqf32_vadd_Vqf32Vqf32(dot1,Q6_Vqf32_vmpy_VsfVsf(query[1][j*2],lo));
                dot1=Q6_Vqf32_vadd_Vqf32Vqf32(dot1,Q6_Vqf32_vmpy_VsfVsf(query[1][j*2+1],hi));
            }
            scores[0][i]=reduce(dot0)*scale+bias0;scores[1][i]=reduce(dot1)*scale+bias1;
            for(unsigned h=0;h<2;++h) if(scores[h][i]>maximum[h]) maximum[h]=scores[h][i];
        }
        float sum[2];for(unsigned h=0;h<2;++h) sum[h]=softmax_exp(scores[h],length,maximum[h]);
        HVX_Vector accum[2][8];
        for(unsigned h=0;h<2;++h) for(unsigned j=0;j<8;++j) accum[h][j]=Q6_V_vzero();
        for(unsigned i=0;i<length;++i) {
            if(scores[0][i]==0 && scores[1][i]==0) continue;
            if((i%8)==0 && i+16<=length && v_stride>=512 && v_stride<=65535)
                Q6_l2fetch_AP((void *)(values+(i+8)*v_stride),Q6_P_combine_RR(v_stride,Q6_R_combine_RlRl(PREFILL_FA_ROW_BYTES,8)));
            const HVX_Vector p0=splat(scores[0][i]),p1=splat(scores[1][i]);
            #pragma unroll
            for(unsigned j=0;j<4;++j) {
                const HVX_VectorPair value=PREFILL_FA_LOAD((const void *)(values+i*v_stride+j*chunk_stride));
                const HVX_Vector lo=PREFILL_FA_LO(value),hi=PREFILL_FA_HI(value);
                accum[0][j*2]=Q6_Vqf32_vadd_Vqf32Vqf32(accum[0][j*2],Q6_Vqf32_vmpy_VsfVsf(p0,lo));
                accum[0][j*2+1]=Q6_Vqf32_vadd_Vqf32Vqf32(accum[0][j*2+1],Q6_Vqf32_vmpy_VsfVsf(p0,hi));
                accum[1][j*2]=Q6_Vqf32_vadd_Vqf32Vqf32(accum[1][j*2],Q6_Vqf32_vmpy_VsfVsf(p1,lo));
                accum[1][j*2+1]=Q6_Vqf32_vadd_Vqf32Vqf32(accum[1][j*2+1],Q6_Vqf32_vmpy_VsfVsf(p1,hi));
            }
        }
        for(unsigned h=0;h<live;++h) {
            const HVX_Vector inverse=splat(sum[h]>0 ? 1.0f/sum[h] : 0);
            for(unsigned j=0;j<8;++j) *(HVX_UVector *)((uintptr_t)o->dst->data+head*o->dst->nb[1]+(token+h)*o->dst->nb[2]+j*128)=
                Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(accum[h][j]),inverse));
        }
    }
}

#undef PREFILL_FA_WORKER
#undef PREFILL_FA_CACHED
#undef PREFILL_FA_LOAD
#undef PREFILL_FA_LO
#undef PREFILL_FA_HI
#undef PREFILL_FA_ROW_BYTES
