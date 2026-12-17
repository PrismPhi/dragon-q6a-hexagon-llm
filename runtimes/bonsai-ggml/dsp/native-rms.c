/* Direct-DDR RMS using the identical arithmetic helpers as unary-ops.c.
 * Eligible rows contain full, aligned HVX vectors. All other layouts use
 * the original VTCM path, including overlapping input/output allocations.
 * Included by unary-ops.c on v68; no new DSP context or VTCM state.
 */
static size_t rms_ddr_row(const struct htp_tensor *t,unsigned row) {
    return (size_t)(row%t->ne[1])*t->nb[1]+
        (size_t)((row/t->ne[1])%t->ne[2])*t->nb[2]+
        (size_t)(row/(t->ne[1]*t->ne[2]))*t->nb[3];
}

static bool rms_ddr_layout(const struct htp_tensor *t) {
    if(t->type!=HTP_TYPE_F32 || t->nb[0]!=4 || (t->data&127)) return false;
    for(unsigned d=1;d<4;++d) if(t->ne[d]>1 && (t->nb[d]&127)) return false;
    return true;
}

static bool rms_ddr_overlap(const struct htp_tensor *a,const struct htp_tensor *b) {
    size_t as=(size_t)a->ne[0]*4,bs=(size_t)b->ne[0]*4;
    for(unsigned d=1;d<4;++d) {as+=(a->ne[d]-1)*(size_t)a->nb[d];bs+=(b->ne[d]-1)*(size_t)b->nb[d];}
    return a->data<b->data+bs && b->data<a->data+as;
}

static bool rms_ddr_exact_inplace(const struct htp_tensor *a,const struct htp_tensor *b) {
    if(a->data!=b->data) return false;
    for(unsigned d=0;d<4;++d) if(a->ne[d]!=b->ne[d] || a->nb[d]!=b->nb[d]) return false;
    return true;
}

static bool rms_ddr_supported(const struct htp_ops_context *o) {
    const struct htp_unary_kernel_params *p=(const void *)o->kernel_params;
    if(!(o->ctx->tuning_flags&BONSAI_RMS_DIRECT) || (o->op!=HTP_OP_RMS_NORM && o->op!=HTP_OP_RMS_NORM_MUL)) return false;
    const struct htp_tensor *s=o->src[0],*d=o->dst;
    if(!s->ne[0] || s->ne[0]>6144 || s->ne[0]%32 || !rms_ddr_layout(s) || !rms_ddr_layout(d)) return false;
    if(rms_ddr_overlap(s,d) && !rms_ddr_exact_inplace(s,d)) return false;
    for(unsigned dim=0;dim<4;++dim) if(s->ne[dim]!=d->ne[dim]) return false;
    if(o->op==HTP_OP_RMS_NORM_MUL) {
        const struct htp_tensor *w=o->src[1];
        if(!w || !rms_ddr_layout(w) || w->ne[0]!=s->ne[0] || rms_ddr_overlap(w,d)) return false;
        for(unsigned dim=1;dim<4;++dim) if(w->ne[dim]!=(p->broadcast_weight ? 1 : s->ne[dim])) return false;
    }
    return p->n_threads>0;
}

static void rms_ddr_worker(unsigned nth,unsigned ith,void *data) {
    struct htp_ops_context *o=data;
    const struct htp_unary_kernel_params *p=(const void *)o->kernel_params;
    const struct htp_tensor *s=o->src[0],*d=o->dst;
    const unsigned rows=s->ne[1]*s->ne[2]*s->ne[3];
    const unsigned r_first=rows*ith/nth,r_last=rows*(ith+1u)/nth;
    if(r_first>=r_last) return;
    const unsigned lines=(s->ne[0]/32u)<255u ? (s->ne[0]/32u) : 255u;
    const bool fetch_w=(o->op==HTP_OP_RMS_NORM_MUL && !p->broadcast_weight);
    float epsilon;memcpy(&epsilon,o->op_params,sizeof(epsilon));
    const bool use_nt=!rms_ddr_overlap(s,d) && rows>=32u;
    const HVX_Vector denom_v=hvx_vec_inverse_f32(hvx_vec_splat_f32((float)s->ne[0]));
    const HVX_Vector epsilon_v=hvx_vec_splat_f32(epsilon);
    const bool s_contig=(s->nb[2]==(size_t)s->ne[1]*s->nb[1] && s->nb[3]==(size_t)s->ne[2]*s->nb[2]);
    const bool d_contig=(d->nb[2]==(size_t)d->ne[1]*d->nb[1] && d->nb[3]==(size_t)d->ne[2]*d->nb[2]);
    const struct htp_tensor *w=fetch_w ? o->src[1] : NULL;
    const bool w_contig=(w!=NULL && w->nb[2]==(size_t)w->ne[1]*w->nb[1] && w->nb[3]==(size_t)w->ne[2]*w->nb[2]);

    if(o->op==HTP_OP_RMS_NORM_MUL && p->broadcast_weight && s_contig && d_contig && s->ne[0]==128u) {
        const HVX_Vector * const vw=(const HVX_Vector *)(uintptr_t)o->src[1]->data;
        const HVX_Vector w0=vw[0],w1=vw[1],w2=vw[2],w3=vw[3];
        if(s->nb[1]<=65535u) {
            const unsigned init=(r_last-r_first<8u) ? (r_last-r_first) : 8u;
            Q6_l2fetch_AP((void *)((uintptr_t)s->data+(size_t)r_first*s->nb[1]),
                          Q6_P_combine_RR((uint32_t)s->nb[1],Q6_R_combine_RlRl(512u,init)));
        }
        unsigned row=r_first;
        for(;row+4u<=r_last;row+=4u) {
            if(((row-r_first)&3u)==0u && row+8u<r_last && s->nb[1]<=65535u) {
                const unsigned rem=r_last-(row+8u);
                Q6_l2fetch_AP((void *)((uintptr_t)s->data+(size_t)(row+8u)*s->nb[1]),
                              Q6_P_combine_RR((uint32_t)s->nb[1],Q6_R_combine_RlRl(512u,rem<8u?rem:8u)));
            }
            HVX_Vector_x4 acc;
            #pragma unroll
            for(unsigned m=0u;m<4u;++m) {
                const HVX_Vector * restrict vx=(const HVX_Vector *)((uintptr_t)s->data+(size_t)(row+m)*s->nb[1]);
                const HVX_Vector v0=vx[0],v1=vx[1],v2=vx[2],v3=vx[3];
                const HVX_Vector sv=Q6_Vqf32_vadd_Vqf32Vqf32(
                    Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(v0,v0),Q6_Vqf32_vmpy_VsfVsf(v1,v1)),
                    Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(v2,v2),Q6_Vqf32_vmpy_VsfVsf(v3,v3)));
                acc.v[m]=Q6_Vsf_equals_Vqf32(sv);
            }
            const HVX_Vector sum4=hvx_vec_reduce_sum_f32x4(acc);
            const HVX_Vector mean_eps=Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(sum4,denom_v),epsilon_v);
            const HVX_Vector scale4=hvx_vec_rsqrt_f32(Q6_Vsf_equals_Vqf32(mean_eps));
            #pragma unroll
            for(unsigned m=0u;m<4u;++m) {
                const HVX_Vector * restrict vx=(const HVX_Vector *)((uintptr_t)s->data+(size_t)(row+m)*s->nb[1]);
                HVX_Vector * restrict vy=(HVX_Vector *)((uintptr_t)d->data+(size_t)(row+m)*d->nb[1]);
                const HVX_Vector sc=Q6_V_vsplat_R(Q6_R_vextract_VR(scale4,m*4u));
                const HVX_Vector o0=Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vx[0],sc)),w0));
                const HVX_Vector o1=Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vx[1],sc)),w1));
                const HVX_Vector o2=Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vx[2],sc)),w2));
                const HVX_Vector o3=Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vx[3],sc)),w3));
                if(use_nt) {
                    __builtin_nontemporal_store(o0,&vy[0]);
                    __builtin_nontemporal_store(o1,&vy[1]);
                    __builtin_nontemporal_store(o2,&vy[2]);
                    __builtin_nontemporal_store(o3,&vy[3]);
                } else {
                    vy[0]=o0; vy[1]=o1; vy[2]=o2; vy[3]=o3;
                }
            }
        }
        for(;row<r_last;++row) {
            const uint8_t *x=(const uint8_t *)(uintptr_t)s->data+(size_t)row*s->nb[1];
            uint8_t *y=(uint8_t *)(uintptr_t)d->data+(size_t)row*d->nb[1];
            if(use_nt) hvx_fast_rms_norm_mul_f32_inv_nt(x,(const uint8_t *)vw,y,s->ne[0],denom_v,epsilon_v);
            else hvx_fast_rms_norm_mul_f32_inv(x,(const uint8_t *)vw,y,s->ne[0],denom_v,epsilon_v);
        }
        return;
    }

    if(lines>0u) {
        Q6_l2fetch_AP((void *)((uintptr_t)s->data+(s_contig ? (size_t)r_first*s->nb[1] : rms_ddr_row(s,r_first))),Q6_P_combine_RR(128,Q6_R_combine_RlRl(128,lines)));
    }
    for(unsigned row=r_first;row<r_last;++row) {
        if(row+1u<r_last && lines>0u) {
            if(fetch_w && (row&1u)) {
                Q6_l2fetch_AP((void *)((uintptr_t)w->data+(w_contig ? (size_t)(row+1u)*w->nb[1] : rms_ddr_row(w,row+1u))),Q6_P_combine_RR(128,Q6_R_combine_RlRl(128,lines)));
            } else {
                Q6_l2fetch_AP((void *)((uintptr_t)s->data+(s_contig ? (size_t)(row+1u)*s->nb[1] : rms_ddr_row(s,row+1u))),Q6_P_combine_RR(128,Q6_R_combine_RlRl(128,lines)));
            }
        }
        const uint8_t *x=(const uint8_t *)(uintptr_t)s->data+(s_contig ? (size_t)row*s->nb[1] : rms_ddr_row(s,row));
        uint8_t *y=(uint8_t *)(uintptr_t)d->data+(d_contig ? (size_t)row*d->nb[1] : rms_ddr_row(d,row));
        if(o->op==HTP_OP_RMS_NORM_MUL) {
            const struct htp_tensor *wm=o->src[1];
            const uint8_t *weight=(const uint8_t *)(uintptr_t)wm->data+(p->broadcast_weight ? 0 : (w_contig ? (size_t)row*wm->nb[1] : rms_ddr_row(wm,row)));
            if(use_nt) hvx_fast_rms_norm_mul_f32_inv_nt(x,weight,y,s->ne[0],denom_v,epsilon_v);
            else hvx_fast_rms_norm_mul_f32_inv(x,weight,y,s->ne[0],denom_v,epsilon_v);
        } else {
            if(use_nt) hvx_fast_rms_norm_f32_inv_nt(x,y,s->ne[0],denom_v,epsilon_v);
            else hvx_fast_rms_norm_f32_inv(x,y,s->ne[0],denom_v,epsilon_v);
        }
    }
}

static int rms_ddr_execute(struct htp_ops_context *o) {
    if(o->flags&HTP_OPFLAGS_SKIP_COMPUTE) return HTP_STATUS_OK;
    if(o->ctx->profiler==HTP_PROF_BASIC) o->kernel_params[28]=1;
    o->ctx->tl2_op_preserves_vtcm=true;
    const struct htp_unary_kernel_params *p=(const void *)o->kernel_params;
    work_queue_run(o->ctx->work_queue,rms_ddr_worker,o,p->n_threads);
    return HTP_STATUS_OK;
}
