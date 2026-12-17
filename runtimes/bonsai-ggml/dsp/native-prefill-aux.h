#pragma once

static void prefill_transpose(HVX_Vector *m,HVX_Vector *scratch) {
    HVX_Vector *src=m,*dst=scratch;
    for(unsigned stage=0;stage<5;++stage) {
        const unsigned distance=1u<<stage;
        for(unsigned base=0;base<32;base+=2*distance) for(unsigned j=0;j<distance;++j) {
            const HVX_VectorPair pair=Q6_W_vshuff_VVR(src[base+distance+j],src[base+j],-(int)(4*distance));
            dst[base+2*j]=Q6_V_lo_W(pair);dst[base+2*j+1]=Q6_V_hi_W(pair);
        }
        HVX_Vector *swap=src;src=dst;dst=swap;
    }
    if(src!=m) for(unsigned j=0;j<32;++j) m[j]=src[j];
}

static void prefill_concat(unsigned nth,unsigned ith,void *data) {
    struct htp_ops_context *o=data;
    const struct htp_tensor *a=o->src[0],*b=o->src[1],*d=o->dst;
    const unsigned channels=d->ne[1],tokens=b->ne[0],tiles=channels/32;
    HVX_Vector *m=(HVX_Vector *)o->ctx->vtcm_base+ith*64,*scratch=m+32;
    const HVX_Vector zero=Q6_V_vzero();
    for(unsigned tile=tiles*ith/nth;tile<tiles*(ith+1)/nth;++tile) {
        const uint8_t *old=(const uint8_t *)(uintptr_t)a->data+tile*384;
        for(unsigned r=0;r<32;++r) {
            const uint32_t *orow=(const uint32_t *)(old+r*12);
            uint32_t *dst=(uint32_t *)((uintptr_t)d->data+(tile*32+r)*d->nb[1]);
            dst[0]=orow[0];dst[1]=orow[1];dst[2]=orow[2];
        }
        for(unsigned t0=0;t0<tokens;t0+=32) {
            const unsigned cur=tokens-t0<32 ? tokens-t0 : 32;
            for(unsigned t=0;t<cur;++t) m[t]=*(const HVX_UVector *)((uintptr_t)b->data+(t0+t)*b->nb[0]+tile*128);
            for(unsigned t=cur;t<32;++t) m[t]=zero;
            prefill_transpose(m,scratch);
            for(unsigned r=0;r<32;++r) {
                uint8_t *dst=(uint8_t *)((uintptr_t)d->data+(tile*32+r)*d->nb[1])+(3+t0)*4;
                hvx_vec_store_u(dst,cur*4,m[r]);
            }
        }
    }
}

int op_bonsai_prefill_concat(struct htp_ops_context *o) {
    const struct htp_tensor *a=o->src[0],*b=o->src[1],*d=o->dst;
    const unsigned channels=d->ne[1],tokens=b->ne[0];
    if(!(o->ctx->tuning_flags&BONSAI_PREFILL_AUX) || o->op_params[0]!=0 ||
       a->type!=HTP_TYPE_F32 || b->type!=HTP_TYPE_F32 || d->type!=HTP_TYPE_F32 ||
       !channels || channels%32 || tokens<2 || a->ne[0]!=3 ||
       a->ne[1]!=channels || b->ne[1]!=channels || d->ne[0]!=tokens+3 ||
       a->ne[2]!=1 || b->ne[2]!=1 || d->ne[2]!=1 || a->ne[3]!=1 || b->ne[3]!=1 || d->ne[3]!=1 ||
       a->nb[0]!=4 || a->nb[1]!=12 || b->nb[1]!=4 || b->nb[0]!=channels*4 ||
       d->nb[0]!=4 || d->nb[1]!=(tokens+3)*4 || o->ctx->vtcm_size<o->n_threads*8192) return HTP_STATUS_NO_SUPPORT;
    if(!(o->flags&HTP_OPFLAGS_SKIP_COMPUTE)) {
        o->ctx->tl2_input=0;
        work_queue_run(o->ctx->work_queue,prefill_concat,o,o->n_threads);
    }
    return HTP_STATUS_OK;
}

static void prefill_conv4(unsigned nth,unsigned ith,void *data) {
    struct htp_ops_context *o=data;
    const struct htp_tensor *x=o->src[0],*w=o->src[1],*d=o->dst;
    const unsigned channels=d->ne[0],tokens=d->ne[1],tiles=channels/32;
    HVX_Vector *m=(HVX_Vector *)o->ctx->vtcm_base+ith*64,*scratch=m+32;
    const HVX_Vector zero=Q6_V_vzero();
    uint8_t row_buf[160] __attribute__((aligned(128)));
    for(unsigned tile=tiles*ith/nth;tile<tiles*(ith+1)/nth;++tile) {
        for(unsigned t0=0;t0<tokens;t0+=32) {
            const unsigned cur=tokens-t0<32 ? tokens-t0 : 32;
            const unsigned slice_bytes=(cur+3)*4;
            for(unsigned r=0;r<32;++r) {
                const void *src=(const void *)((uintptr_t)x->data+(tile*32+r)*x->nb[1]+t0*4);
                memcpy(row_buf,src,slice_bytes);
                if(slice_bytes<144) memset(row_buf+slice_bytes,0,144-slice_bytes);
                const uint32_t *weights=(const uint32_t *)((uintptr_t)w->data+(tile*32+r)*16);
                HVX_Vector sum=zero;
                #pragma unroll
                for(unsigned j=0;j<4;++j) sum=Q6_Vqf32_vadd_Vqf32Vqf32(sum,
                    Q6_Vqf32_vmpy_VsfVsf(*(const HVX_UVector *)(row_buf+j*4),Q6_V_vsplat_R(weights[j])));
                m[r]=Q6_Vsf_equals_Vqf32(sum);
            }
            prefill_transpose(m,scratch);
            for(unsigned t=0;t<cur;++t) *(HVX_UVector *)((uintptr_t)d->data+(t0+t)*d->nb[1]+tile*128)=m[t];
        }
    }
}

int op_bonsai_prefill_conv4(struct htp_ops_context *o) {
    const struct htp_tensor *x=o->src[0],*w=o->src[1],*d=o->dst;
    const unsigned channels=d->ne[0],tokens=d->ne[1];
    if(!(o->ctx->tuning_flags&BONSAI_PREFILL_AUX) || x->type!=HTP_TYPE_F32 || w->type!=HTP_TYPE_F32 || d->type!=HTP_TYPE_F32 ||
       !channels || channels%32 || tokens<2 || x->ne[0]!=tokens+3 || x->ne[1]!=channels || w->ne[0]!=4 || w->ne[1]!=channels ||
       x->ne[2]!=1 || w->ne[2]!=1 || d->ne[2]!=1 || x->ne[3]!=1 || w->ne[3]!=1 || d->ne[3]!=1 ||
       x->nb[0]!=4 || x->nb[1]!=(tokens+3)*4 || w->nb[0]!=4 || w->nb[1]!=16 ||
       d->nb[0]!=4 || d->nb[1]!=channels*4 || o->ctx->vtcm_size<o->n_threads*8192) return HTP_STATUS_NO_SUPPORT;
    if(!(o->flags&HTP_OPFLAGS_SKIP_COMPUTE)) {
        o->ctx->tl2_input=0;
        work_queue_run(o->ctx->work_queue,prefill_conv4,o,o->n_threads);
    }
    return HTP_STATUS_OK;
}

static void prefill_zero_scale(unsigned nth,unsigned ith,void *data) {
    struct htp_ops_context *o=data;
    const unsigned vectors=o->dst->ne[0]/32;
    const float *src=(const float *)(uintptr_t)o->src[0]->data;
    float *dst=(float *)(uintptr_t)o->dst->data;
    const HVX_Vector zero=Q6_V_vzero();
    for(unsigned j=vectors*ith/nth;j<vectors*(ith+1)/nth;++j) {
        const HVX_Vector value=*(const HVX_UVector *)(src+j*32);
        const HVX_Vector exponent=Q6_V_vand_VV(value,Q6_V_vsplat_R(0x7f800000));
        const HVX_VectorPred special=Q6_Q_vcmp_eq_VwVw(exponent,Q6_V_vsplat_R(0x7f800000));
        // Finite x * +0 + +0 is +0. Infinities and NaNs produce quiet NaNs.
        *(HVX_UVector *)(dst+j*32)=Q6_V_vmux_QVV(special,Q6_V_vor_VV(value,Q6_V_vsplat_R(0x00400000)),zero);
    }
}

int op_bonsai_prefill_zero_scale(struct htp_ops_context *o) {
    const struct htp_tensor *s=o->src[0],*d=o->dst;
    if(!(o->ctx->tuning_flags&BONSAI_PREFILL_AUX) || o->op_params[0]!=0 || o->op_params[1]!=0 ||
       s->type!=HTP_TYPE_F32 || d->type!=HTP_TYPE_F32 || d->ne[0]<32768 || d->ne[0]%32 || s->ne[0]!=d->ne[0] ||
       s->ne[1]!=1 || s->ne[2]!=1 || s->ne[3]!=1 || d->ne[1]!=1 || d->ne[2]!=1 || d->ne[3]!=1 || s->nb[0]!=4 || d->nb[0]!=4) return HTP_STATUS_NO_SUPPORT;
    if(!(o->flags&HTP_OPFLAGS_SKIP_COMPUTE)) {
        o->ctx->tl2_op_preserves_vtcm=true;
        work_queue_run(o->ctx->work_queue,prefill_zero_scale,o,o->n_threads);
    }
    return HTP_STATUS_OK;
}
