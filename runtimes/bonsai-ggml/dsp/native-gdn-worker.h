static void GDN_WORKER(unsigned nth,unsigned ith,void *data) {
    struct htp_ops_context *o=data;
    const struct htp_tensor *q=o->src[0],*k=o->src[1],*v=o->src[2],*g=o->src[3],*beta=o->src[4],*state=o->src[5];
    const unsigned heads=v->ne[1],seqs=v->ne[3],rq=seqs/q->ne[3],rk=seqs/k->ne[3];
    float *attn=(float *)(uintptr_t)o->dst->data;
    float *next=o->dsts[1] ? (float *)(uintptr_t)o->dsts[1]->data : attn+128*heads*seqs;
    const float scale_f=1.0f/sqrtf(128.0f);
    for(unsigned h=ith;h<heads*seqs;h+=nth) {
        const unsigned seq=h/heads,head=h%heads;
        const size_t offset=o->src[6] ? (size_t)((const int32_t *)(uintptr_t)o->src[6]->data)[seq]*state->nb[1] : (size_t)seq*state->nb[3];
        const float *old=(const float *)((uintptr_t)state->data+offset)+head*128*128;
        const float *qt=(const float *)((uintptr_t)q->data+(seq/rq)*q->nb[3]+(head%q->ne[1])*q->nb[1]);
        const float *kt=(const float *)((uintptr_t)k->data+(seq/rk)*k->nb[3]+(head%k->ne[1])*k->nb[1]);
        const float *vt=(const float *)((uintptr_t)v->data+seq*v->nb[3]+head*v->nb[1]);
        float gate_arg=*(const float *)((uintptr_t)g->data+seq*g->nb[3]+head*g->nb[1]);
        float b=*(const float *)((uintptr_t)beta->data+seq*beta->nb[3]+head*beta->nb[1]);
        if(o->op_params[1]) {
            const float *dt=(const float *)(uintptr_t)o->src[7]->data;
            const float *a=(const float *)(uintptr_t)o->src[8]->data;
            // Match F32 sigmoid saturation without a scalar exp overflow.
            b=b<=-88.722839f ? 0.0f : 1.0f/(1.0f+expf(-b));
            const float x=gate_arg+dt[head];
            gate_arg=a[head]*(x>20.0f ? x : logf(1.0f+expf(x)));
        }
        const float gate=expf(gate_arg);
        const HVX_Vector vg=splat(gate);
        HVX_Vector qv[4],kv[4];
        HVX_Vector kq_acc=Q6_V_vzero();
        for(unsigned j=0;j<4u;++j) {
            qv[j]=*(const HVX_UVector *)(qt+j*32u);
            kv[j]=*(const HVX_UVector *)(kt+j*32u);
            kq_acc=Q6_Vqf32_vadd_Vqf32Vqf32(kq_acc,Q6_Vqf32_vmpy_VsfVsf(kv[j],qv[j]));
        }
        const float kq_dot=hvx_vec_get_f32(reduce_qf(kq_acc));
        float attn_buf[128] __attribute__((aligned(128)));
        float dk_arr[32] __attribute__((aligned(128))),dq_arr[32] __attribute__((aligned(128)));
        Q6_l2fetch_AP((void *)old,Q6_P_combine_RR(512,Q6_R_combine_RlRl(512,8)));
        for(unsigned r=0;r<128u;r+=4u) {
            if((r&7u)==4u && r+4u<128u) {
                Q6_l2fetch_AP((void *)(old+(r+4u)*128u),Q6_P_combine_RR(512,Q6_R_combine_RlRl(512,8)));
            }
            HVX_Vector_x4 acc_k,acc_q;
            #pragma unroll
            for(unsigned m=0;m<4u;++m) {
                const float *row_old=old+(r+m)*128u;
                HVX_Vector dk=Q6_V_vzero(),dq=Q6_V_vzero();
                #pragma unroll
                for(unsigned j=0;j<4u;++j) {
                    const HVX_Vector ov=GDN_LOAD(row_old+j*32u);
                    dk=Q6_Vqf32_vadd_Vqf32Vqf32(dk,Q6_Vqf32_vmpy_VsfVsf(ov,kv[j]));
                    dq=Q6_Vqf32_vadd_Vqf32Vqf32(dq,Q6_Vqf32_vmpy_VsfVsf(ov,qv[j]));
                }
                acc_k.v[m]=Q6_Vsf_equals_Vqf32(dk);
                acc_q.v[m]=Q6_Vsf_equals_Vqf32(dq);
            }
            *(HVX_Vector *)dk_arr=hvx_vec_reduce_sum_f32x4(acc_k);
            *(HVX_Vector *)dq_arr=hvx_vec_reduce_sum_f32x4(acc_q);
            #pragma unroll
            for(unsigned m=0;m<4u;++m) {
                const float delta=b*(vt[r+m]-gate*dk_arr[m]);
                attn_buf[r+m]=scale_f*(gate*dq_arr[m]+delta*kq_dot);
                const HVX_Vector vd=splat(delta);
                const float *row_old=old+(r+m)*128u;
                float *row_next=next+h*128u*128u+(r+m)*128u;
                #pragma unroll
                for(unsigned j=0;j<4u;++j) {
                    const HVX_Vector updated=Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
                        Q6_Vqf32_vmpy_VsfVsf(GDN_LOAD(row_old+j*32u),vg),
                        Q6_Vqf32_vmpy_VsfVsf(kv[j],vd)));
                    GDN_STORE(row_next+j*32u,updated);
                }
            }
        }
        #pragma unroll
        for(unsigned j=0;j<4u;++j) {
            *(HVX_UVector *)(attn+h*128u+j*32u)=*(const HVX_Vector *)(attn_buf+j*32u);
        }
    }
}

#undef GDN_WORKER
#undef GDN_LOAD
#undef GDN_STORE
