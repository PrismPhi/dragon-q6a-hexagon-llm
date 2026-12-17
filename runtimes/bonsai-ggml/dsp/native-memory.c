#include <stdint.h>
#include <string.h>
#include "htp-ctx.h"
#include "work-queue.h"
#include "hvx-base.h"
#include "native-permute.h"
#include "hvx-sigmoid.h"
#include "../include/bonsai-layout.h"

static void concat_rows(unsigned nth,unsigned ith,void *data) {
    struct htp_ops_context *o=data;
    const struct htp_tensor *a=o->src[0],*b=o->src[1],*d=o->dst;
    const unsigned rows=d->ne[1]*d->ne[2]*d->ne[3];
    const unsigned first=rows*ith/nth,last=rows*(ith+1)/nth;
    if(d->ne[2]==1 && d->ne[3]==1 && a->ne[0]==3 && b->ne[0]==1) {
        unsigned r=first;
        if(a->nb[1]==12 && b->nb[1]==4 && d->nb[1]==16) {
            unsigned lines=(last-first)*12/128;
            if(lines>24) lines=24;
            if(lines) Q6_l2fetch_AP((void *)((uintptr_t)a->data+first*12),Q6_P_combine_RR(128,Q6_R_combine_RlRl(128,lines)));
            const HVX_Vector ca=*(const HVX_Vector *)concat_a_control,cb=*(const HVX_Vector *)concat_b_control;
            static const uint32_t select_b[32] __attribute__((aligned(128)))={
                0,0,0,-1,0,0,0,-1,0,0,0,-1,0,0,0,-1,0,0,0,-1,0,0,0,-1,0,0,0,-1,0,0,0,-1};
            const HVX_VectorPred use_b=Q6_Q_vcmp_eq_VwVw(*(const HVX_Vector *)select_b,Q6_V_vsplat_R(-1));
            for(;r+8<=last && r+32<=rows;r+=8) {
                if(((r-first)%128)==0 && r+512<last)
                    Q6_l2fetch_AP((void *)((uintptr_t)a->data+(r+256)*12),Q6_P_combine_RR(128,Q6_R_combine_RlRl(128,24)));
                HVX_Vector x=*(const HVX_UVector *)((uintptr_t)a->data+r*12);
                HVX_Vector z=*(const HVX_UVector *)((uintptr_t)b->data+r*4);
                *(HVX_UVector *)((uintptr_t)d->data+r*16)=Q6_V_vmux_QVV(use_b,Q6_V_vdelta_VV(z,cb),Q6_V_vdelta_VV(x,ca));
            }
        }
        for(;r<last;++r) {
            const uint32_t *x=(const uint32_t *)((uintptr_t)a->data+r*a->nb[1]);
            const uint32_t *z=(const uint32_t *)((uintptr_t)b->data+r*b->nb[1]);
            uint32_t *y=(uint32_t *)((uintptr_t)d->data+r*d->nb[1]);
            y[0]=x[0];y[1]=x[1];y[2]=x[2];y[3]=z[0];
        }
        return;
    }
    for(unsigned r=first;r<last;++r) {
        const unsigned i1=r%d->ne[1],i2=(r/d->ne[1])%d->ne[2],i3=r/(d->ne[1]*d->ne[2]);
        const float *x=(const float *)((uintptr_t)a->data+i1*a->nb[1]+i2*a->nb[2]+i3*a->nb[3]);
        const float *z=(const float *)((uintptr_t)b->data+i1*b->nb[1]+i2*b->nb[2]+i3*b->nb[3]);
        float *y=(float *)((uintptr_t)d->data+i1*d->nb[1]+i2*d->nb[2]+i3*d->nb[3]);
        for(unsigned j=0;j<a->ne[0];++j) y[j]=x[j];
        for(unsigned j=0;j<b->ne[0];++j) y[a->ne[0]+j]=z[j];
    }
}
int op_bonsai_concat_rows(struct htp_ops_context *o) {
    if(o->flags&HTP_OPFLAGS_SKIP_COMPUTE) return HTP_STATUS_OK;
    work_queue_run(o->ctx->work_queue,concat_rows,o,o->n_threads);
    return HTP_STATUS_OK;
}

static void getrows_mark(struct htp_ops_context *o,unsigned slot,uint32_t value) {
    if(o->ctx->direct_response && (o->ctx->tuning_flags&BONSAI_PROGRESS_MARKERS)) {
        o->ctx->direct_response->n_traces[slot]=value;
        Q6_dccleaninva_A((void *)((uintptr_t)&o->ctx->direct_response->n_traces[slot] & ~(uintptr_t)127));
    }
}
static const int8_t b5_trit_lut[243][5] = {
    {-1,-1,-1,-1,-1}, { 0,-1,-1,-1,-1}, { 1,-1,-1,-1,-1}, {-1, 0,-1,-1,-1}, { 0, 0,-1,-1,-1}, { 1, 0,-1,-1,-1}, {-1, 1,-1,-1,-1}, { 0, 1,-1,-1,-1},
    { 1, 1,-1,-1,-1}, {-1,-1, 0,-1,-1}, { 0,-1, 0,-1,-1}, { 1,-1, 0,-1,-1}, {-1, 0, 0,-1,-1}, { 0, 0, 0,-1,-1}, { 1, 0, 0,-1,-1}, {-1, 1, 0,-1,-1},
    { 0, 1, 0,-1,-1}, { 1, 1, 0,-1,-1}, {-1,-1, 1,-1,-1}, { 0,-1, 1,-1,-1}, { 1,-1, 1,-1,-1}, {-1, 0, 1,-1,-1}, { 0, 0, 1,-1,-1}, { 1, 0, 1,-1,-1},
    {-1, 1, 1,-1,-1}, { 0, 1, 1,-1,-1}, { 1, 1, 1,-1,-1}, {-1,-1,-1, 0,-1}, { 0,-1,-1, 0,-1}, { 1,-1,-1, 0,-1}, {-1, 0,-1, 0,-1}, { 0, 0,-1, 0,-1},
    { 1, 0,-1, 0,-1}, {-1, 1,-1, 0,-1}, { 0, 1,-1, 0,-1}, { 1, 1,-1, 0,-1}, {-1,-1, 0, 0,-1}, { 0,-1, 0, 0,-1}, { 1,-1, 0, 0,-1}, {-1, 0, 0, 0,-1},
    { 0, 0, 0, 0,-1}, { 1, 0, 0, 0,-1}, {-1, 1, 0, 0,-1}, { 0, 1, 0, 0,-1}, { 1, 1, 0, 0,-1}, {-1,-1, 1, 0,-1}, { 0,-1, 1, 0,-1}, { 1,-1, 1, 0,-1},
    {-1, 0, 1, 0,-1}, { 0, 0, 1, 0,-1}, { 1, 0, 1, 0,-1}, {-1, 1, 1, 0,-1}, { 0, 1, 1, 0,-1}, { 1, 1, 1, 0,-1}, {-1,-1,-1, 1,-1}, { 0,-1,-1, 1,-1},
    { 1,-1,-1, 1,-1}, {-1, 0,-1, 1,-1}, { 0, 0,-1, 1,-1}, { 1, 0,-1, 1,-1}, {-1, 1,-1, 1,-1}, { 0, 1,-1, 1,-1}, { 1, 1,-1, 1,-1}, {-1,-1, 0, 1,-1},
    { 0,-1, 0, 1,-1}, { 1,-1, 0, 1,-1}, {-1, 0, 0, 1,-1}, { 0, 0, 0, 1,-1}, { 1, 0, 0, 1,-1}, {-1, 1, 0, 1,-1}, { 0, 1, 0, 1,-1}, { 1, 1, 0, 1,-1},
    {-1,-1, 1, 1,-1}, { 0,-1, 1, 1,-1}, { 1,-1, 1, 1,-1}, {-1, 0, 1, 1,-1}, { 0, 0, 1, 1,-1}, { 1, 0, 1, 1,-1}, {-1, 1, 1, 1,-1}, { 0, 1, 1, 1,-1},
    { 1, 1, 1, 1,-1}, {-1,-1,-1,-1, 0}, { 0,-1,-1,-1, 0}, { 1,-1,-1,-1, 0}, {-1, 0,-1,-1, 0}, { 0, 0,-1,-1, 0}, { 1, 0,-1,-1, 0}, {-1, 1,-1,-1, 0},
    { 0, 1,-1,-1, 0}, { 1, 1,-1,-1, 0}, {-1,-1, 0,-1, 0}, { 0,-1, 0,-1, 0}, { 1,-1, 0,-1, 0}, {-1, 0, 0,-1, 0}, { 0, 0, 0,-1, 0}, { 1, 0, 0,-1, 0},
    {-1, 1, 0,-1, 0}, { 0, 1, 0,-1, 0}, { 1, 1, 0,-1, 0}, {-1,-1, 1,-1, 0}, { 0,-1, 1,-1, 0}, { 1,-1, 1,-1, 0}, {-1, 0, 1,-1, 0}, { 0, 0, 1,-1, 0},
    { 1, 0, 1,-1, 0}, {-1, 1, 1,-1, 0}, { 0, 1, 1,-1, 0}, { 1, 1, 1,-1, 0}, {-1,-1,-1, 0, 0}, { 0,-1,-1, 0, 0}, { 1,-1,-1, 0, 0}, {-1, 0,-1, 0, 0},
    { 0, 0,-1, 0, 0}, { 1, 0,-1, 0, 0}, {-1, 1,-1, 0, 0}, { 0, 1,-1, 0, 0}, { 1, 1,-1, 0, 0}, {-1,-1, 0, 0, 0}, { 0,-1, 0, 0, 0}, { 1,-1, 0, 0, 0},
    {-1, 0, 0, 0, 0}, { 0, 0, 0, 0, 0}, { 1, 0, 0, 0, 0}, {-1, 1, 0, 0, 0}, { 0, 1, 0, 0, 0}, { 1, 1, 0, 0, 0}, {-1,-1, 1, 0, 0}, { 0,-1, 1, 0, 0},
    { 1,-1, 1, 0, 0}, {-1, 0, 1, 0, 0}, { 0, 0, 1, 0, 0}, { 1, 0, 1, 0, 0}, {-1, 1, 1, 0, 0}, { 0, 1, 1, 0, 0}, { 1, 1, 1, 0, 0}, {-1,-1,-1, 1, 0},
    { 0,-1,-1, 1, 0}, { 1,-1,-1, 1, 0}, {-1, 0,-1, 1, 0}, { 0, 0,-1, 1, 0}, { 1, 0,-1, 1, 0}, {-1, 1,-1, 1, 0}, { 0, 1,-1, 1, 0}, { 1, 1,-1, 1, 0},
    {-1,-1, 0, 1, 0}, { 0,-1, 0, 1, 0}, { 1,-1, 0, 1, 0}, {-1, 0, 0, 1, 0}, { 0, 0, 0, 1, 0}, { 1, 0, 0, 1, 0}, {-1, 1, 0, 1, 0}, { 0, 1, 0, 1, 0},
    { 1, 1, 0, 1, 0}, {-1,-1, 1, 1, 0}, { 0,-1, 1, 1, 0}, { 1,-1, 1, 1, 0}, {-1, 0, 1, 1, 0}, { 0, 0, 1, 1, 0}, { 1, 0, 1, 1, 0}, {-1, 1, 1, 1, 0},
    { 0, 1, 1, 1, 0}, { 1, 1, 1, 1, 0}, {-1,-1,-1,-1, 1}, { 0,-1,-1,-1, 1}, { 1,-1,-1,-1, 1}, {-1, 0,-1,-1, 1}, { 0, 0,-1,-1, 1}, { 1, 0,-1,-1, 1},
    {-1, 1,-1,-1, 1}, { 0, 1,-1,-1, 1}, { 1, 1,-1,-1, 1}, {-1,-1, 0,-1, 1}, { 0,-1, 0,-1, 1}, { 1,-1, 0,-1, 1}, {-1, 0, 0,-1, 1}, { 0, 0, 0,-1, 1},
    { 1, 0, 0,-1, 1}, {-1, 1, 0,-1, 1}, { 0, 1, 0,-1, 1}, { 1, 1, 0,-1, 1}, {-1,-1, 1,-1, 1}, { 0,-1, 1,-1, 1}, { 1,-1, 1,-1, 1}, {-1, 0, 1,-1, 1},
    { 0, 0, 1,-1, 1}, { 1, 0, 1,-1, 1}, {-1, 1, 1,-1, 1}, { 0, 1, 1,-1, 1}, { 1, 1, 1,-1, 1}, {-1,-1,-1, 0, 1}, { 0,-1,-1, 0, 1}, { 1,-1,-1, 0, 1},
    {-1, 0,-1, 0, 1}, { 0, 0,-1, 0, 1}, { 1, 0,-1, 0, 1}, {-1, 1,-1, 0, 1}, { 0, 1,-1, 0, 1}, { 1, 1,-1, 0, 1}, {-1,-1, 0, 0, 1}, { 0,-1, 0, 0, 1},
    { 1,-1, 0, 0, 1}, {-1, 0, 0, 0, 1}, { 0, 0, 0, 0, 1}, { 1, 0, 0, 0, 1}, {-1, 1, 0, 0, 1}, { 0, 1, 0, 0, 1}, { 1, 1, 0, 0, 1}, {-1,-1, 1, 0, 1},
    { 0,-1, 1, 0, 1}, { 1,-1, 1, 0, 1}, {-1, 0, 1, 0, 1}, { 0, 0, 1, 0, 1}, { 1, 0, 1, 0, 1}, {-1, 1, 1, 0, 1}, { 0, 1, 1, 0, 1}, { 1, 1, 1, 0, 1},
    {-1,-1,-1, 1, 1}, { 0,-1,-1, 1, 1}, { 1,-1,-1, 1, 1}, {-1, 0,-1, 1, 1}, { 0, 0,-1, 1, 1}, { 1, 0,-1, 1, 1}, {-1, 1,-1, 1, 1}, { 0, 1,-1, 1, 1},
    { 1, 1,-1, 1, 1}, {-1,-1, 0, 1, 1}, { 0,-1, 0, 1, 1}, { 1,-1, 0, 1, 1}, {-1, 0, 0, 1, 1}, { 0, 0, 0, 1, 1}, { 1, 0, 0, 1, 1}, {-1, 1, 0, 1, 1},
    { 0, 1, 0, 1, 1}, { 1, 1, 0, 1, 1}, {-1,-1, 1, 1, 1}, { 0,-1, 1, 1, 1}, { 1,-1, 1, 1, 1}, {-1, 0, 1, 1, 1}, { 0, 0, 1, 1, 1}, { 1, 0, 1, 1, 1},
    {-1, 1, 1, 1, 1}, { 0, 1, 1, 1, 1}, { 1, 1, 1, 1, 1}
};

static void ternary_rows(unsigned nth,unsigned ith,void *data) {
    struct htp_ops_context *o=data;
    const struct htp_tensor *w=o->src[0],*ids=o->src[1],*out=o->dst;
    const unsigned n=ids->ne[0]*ids->ne[1]*ids->ne[2],blocks=w->ne[0]/128;
    const uint8_t *base=(const uint8_t *)(uintptr_t)w->data;
    const bool parallel_blocks=n==1 && blocks && (o->ctx->tuning_flags&BONSAI_EMBED_BLOCKS);
    const unsigned tasks=parallel_blocks ? n*blocks : n;
    getrows_mark(o,ith,1);
    for(unsigned task=ith;task<tasks;task+=nth) {
        const unsigned i=parallel_blocks ? task/blocks : task;
        const unsigned i0=i%ids->ne[0],i1=(i/ids->ne[0])%ids->ne[1],i2=i/(ids->ne[0]*ids->ne[1]);
        const uint8_t *idp=(const uint8_t *)(uintptr_t)ids->data+i0*ids->nb[0]+i1*ids->nb[1]+i2*ids->nb[2];
        const unsigned row=ids->type==HTP_TYPE_I32 ? *(const int32_t *)idp : *(const int64_t *)idp;
        getrows_mark(o,ith,10+i);
        float *y=(float *)((uintptr_t)out->data+i0*out->nb[1]+i1*out->nb[2]+i2*out->nb[3]);
        const unsigned tile=row/128,lane=row%128;
        const unsigned first=parallel_blocks ? task%blocks : 0,last=parallel_blocks ? first+1 : blocks;
        for(unsigned b=first;b<last;++b) {
            getrows_mark(o,ith,100+b);
            if(bonsai_use_b5(w->ne[1])) {
                const uint8_t *p=base+((size_t)tile*blocks+b)*BONSAI_B5_TILE;
                __fp16 h;memcpy(&h,p+BONSAI_B5_CODES+lane*2,2);const float scale=(float)h;
                for(unsigned g=0;g<26;++g) {
                    unsigned code=p[g*128+(lane%64)*2+lane/64];
                    if(code>242u) code=242u;
                    const int8_t *trits=b5_trit_lut[code];
                    for(unsigned j=0;j<5 && g*5+j<128;++j) {
                        y[b*128+g*5+j]=trits[j]*scale;
                    }
                }
                continue;
            }
            const uint8_t *p=base+((size_t)tile*blocks+b)*4352;
            __fp16 h; memcpy(&h,p+4096+lane*2,2); const float scale=(float)h;
            for(unsigned g=0;g<32;++g) {
                const unsigned packed=p[g*128+(lane%64)*2+lane/64];
                for(unsigned j=0;j<4;++j) y[b*128+g*4+j]=((int)((packed>>(j*2))&3)-1)*scale;
            }
        }
    }
    getrows_mark(o,ith,0xffff0000u);
}
int op_bonsai_get_rows(struct htp_ops_context *o) {
    const struct htp_tensor *ids=o->src[1];
    getrows_mark(o,2,o->src[0]->data);
    getrows_mark(o,3,ids->data);
    getrows_mark(o,4,o->dst->data);
    getrows_mark(o,5,o->src[0]->ne[0]);
    getrows_mark(o,6,o->src[0]->ne[1]);
    getrows_mark(o,7,ids->ne[0]*ids->ne[1]*ids->ne[2]);
    getrows_mark(o,8,*(const int32_t *)(uintptr_t)ids->data);
    getrows_mark(o,9,1);
    for(unsigned k=0;k<ids->ne[2];++k) for(unsigned j=0;j<ids->ne[1];++j) for(unsigned i=0;i<ids->ne[0];++i) {
        const uint8_t *p=(const uint8_t *)(uintptr_t)ids->data+i*ids->nb[0]+j*ids->nb[1]+k*ids->nb[2];
        const int64_t id=ids->type==HTP_TYPE_I32 ? *(const int32_t *)p : *(const int64_t *)p;
        if(id<0 || (uint64_t)id>=o->src[0]->ne[1]) return HTP_STATUS_INVAL_PARAMS;
    }
    if(o->flags&HTP_OPFLAGS_SKIP_COMPUTE) return HTP_STATUS_OK;
    getrows_mark(o,9,2);
    work_queue_run(o->ctx->work_queue,ternary_rows,o,o->n_threads);
    getrows_mark(o,9,3);
    return HTP_STATUS_OK;
}

static void flat_copy(unsigned nth,unsigned ith,void *data) {
    struct htp_ops_context *o=data;
    const struct htp_tensor *s=o->src[0],*d=o->dst;
    const size_t bytes=(size_t)s->ne[0]*s->ne[1]*s->ne[2]*s->ne[3]*(s->type==HTP_TYPE_F32 ? 4 : 2);
    const size_t blocks=bytes/128,first=blocks*ith/nth,last=blocks*(ith+1)/nth;
    const uintptr_t s_addr=(uintptr_t)s->data,d_addr=(uintptr_t)d->data;
    const bool aligned=((((s_addr|d_addr))&127u)==0u);
    const bool disjoint=(d_addr+bytes<=s_addr) || (s_addr+bytes<=d_addr);
    if(aligned && disjoint && last>first) {
        const HVX_Vector * restrict sv=(const HVX_Vector *)(s_addr+first*128u);
        HVX_Vector * restrict dv=(HVX_Vector *)(d_addr+first*128u);
        const size_t cnt=last-first;
        const size_t init=cnt<32u ? cnt : 32u;
        Q6_l2fetch_AP((void *)sv,Q6_P_combine_RR(128,Q6_R_combine_RlRl(128,init)));
        size_t j=0;
        for(;j+4u<=cnt;j+=4u) {
            if((j&15u)==0u && j+16u<cnt) {
                const size_t rem=cnt-(j+16u);
                Q6_l2fetch_AP((void *)(sv+j+16u),Q6_P_combine_RR(128,Q6_R_combine_RlRl(128,rem<16u ? rem : 16u)));
            }
            const HVX_Vector v0=sv[j+0u],v1=sv[j+1u],v2=sv[j+2u],v3=sv[j+3u];
            __builtin_nontemporal_store(v0,&dv[j+0u]);
            __builtin_nontemporal_store(v1,&dv[j+1u]);
            __builtin_nontemporal_store(v2,&dv[j+2u]);
            __builtin_nontemporal_store(v3,&dv[j+3u]);
        }
        for(;j<cnt;++j) {
            __builtin_nontemporal_store(sv[j],&dv[j]);
        }
    } else {
#if __HVX_ARCH__ < 73 && !defined(BONSAI_HARDWARE_DMA)
        bonsai_hvx_copy((uint8_t *)d_addr+first*128,(const uint8_t *)s_addr+first*128,(last-first)*128);
#else
        memcpy((uint8_t *)d_addr+first*128,(const uint8_t *)s_addr+first*128,(last-first)*128);
#endif
    }
    if(ith+1==nth && bytes%128) memcpy((uint8_t *)d_addr+blocks*128,(const uint8_t *)s_addr+blocks*128,bytes%128);
}
int op_bonsai_flat_copy(struct htp_ops_context *o) {
    if(o->flags&HTP_OPFLAGS_SKIP_COMPUTE) return HTP_STATUS_OK;
    o->ctx->tl2_op_preserves_vtcm=true;
    work_queue_run(o->ctx->work_queue,flat_copy,o,o->n_threads);
    return HTP_STATUS_OK;
}

static void conv4_decode(unsigned nth,unsigned ith,void *data) {
    struct htp_ops_context *o=data;
    const struct htp_tensor *x=o->src[0],*w=o->src[1],*d=o->dst;
    const unsigned tiles=d->ne[0]/32;
    const HVX_Vector control=*(const HVX_Vector *)conv4_control;
    for(unsigned seq=0;seq<d->ne[2];++seq) for(unsigned tile=tiles*ith/nth;tile<tiles*(ith+1)/nth;++tile) {
        if((tile%8)==0 && tile+16<tiles*(ith+1)/nth)
            Q6_l2fetch_AP((void *)((uintptr_t)w->data+(tile+8)*512),Q6_P_combine_RR(128,Q6_R_combine_RlRl(128,32)));
        HVX_Vector sums[4];
        #pragma unroll
        for(unsigned j=0;j<4;++j) {
            const HVX_Vector a=*(const HVX_UVector *)((uintptr_t)x->data+seq*x->nb[2]+(tile*4+j)*128);
            const HVX_Vector b=*(const HVX_UVector *)((uintptr_t)w->data+(tile*4+j)*128);
            HVX_Vector v=Q6_Vqf32_vmpy_VsfVsf(a,b);
            v=Q6_Vqf32_vadd_Vqf32Vqf32(v,Q6_V_vror_VR(v,4));
            v=Q6_Vqf32_vadd_Vqf32Vqf32(v,Q6_V_vror_VR(v,8));
            sums[j]=Q6_Vsf_equals_Vqf32(v);
        }
        HVX_Vector lo=Q6_V_lo_W(Q6_W_vdeal_VVR(sums[1],sums[0],-4));
        HVX_Vector hi=Q6_V_lo_W(Q6_W_vdeal_VVR(sums[3],sums[2],-4));
        *(HVX_UVector *)((uintptr_t)d->data+seq*d->nb[2]+tile*128)=Q6_V_lo_W(Q6_W_vdeal_VVR(hi,lo,-4));
    }
    if(ith+1==nth) for(unsigned seq=0;seq<d->ne[2];++seq) for(unsigned row=tiles*32;row<d->ne[0];row+=8) {
        const HVX_Vector a=*(const HVX_UVector *)((uintptr_t)x->data+seq*x->nb[2]+row*16);
        const HVX_Vector b=*(const HVX_UVector *)((uintptr_t)w->data+row*16);
        HVX_Vector v=Q6_Vqf32_vmpy_VsfVsf(a,b);
        v=Q6_Vqf32_vadd_Vqf32Vqf32(v,Q6_V_vror_VR(v,4));
        v=Q6_Vqf32_vadd_Vqf32Vqf32(v,Q6_V_vror_VR(v,8));
        hvx_vec_store_u((void *)((uintptr_t)d->data+seq*d->nb[2]+row*4),32,Q6_V_vrdelta_VV(Q6_Vsf_equals_Vqf32(v),control));
    }
}
int op_bonsai_conv4(struct htp_ops_context *o) {
    if(o->flags&HTP_OPFLAGS_SKIP_COMPUTE) return HTP_STATUS_OK;
    o->ctx->tl2_op_preserves_vtcm=true;
    work_queue_run(o->ctx->work_queue,conv4_decode,o,o->n_threads);
    return HTP_STATUS_OK;
}

static void conv4_state_silu(unsigned nth,unsigned ith,void *data) {
    struct htp_ops_context *o=data;
    const struct htp_tensor *cache=o->src[0],*x=o->src[1],*w=o->src[2];
    const unsigned row=*(const int32_t *)(uintptr_t)o->src[3]->data;
    const uint8_t *old=(const uint8_t *)(uintptr_t)cache->data+(size_t)row*cache->nb[1];
    const uint8_t *input=(const uint8_t *)(uintptr_t)x->data,*weights=(const uint8_t *)(uintptr_t)w->data;
    uint8_t *next=(uint8_t *)(uintptr_t)o->dsts[1]->data,*output=(uint8_t *)(uintptr_t)o->dst->data;
    const unsigned tiles=o->dst->ne[0]/32,first=tiles*ith/nth,last=tiles*(ith+1)/nth;
    const HVX_Vector ca=*(const HVX_Vector *)concat_a_control,cb=*(const HVX_Vector *)concat_b_control;
    const HVX_Vector compact=*(const HVX_Vector *)copy3_control,zero=Q6_V_vzero();
    static const uint32_t select_b[32] __attribute__((aligned(128)))={
        0,0,0,-1,0,0,0,-1,0,0,0,-1,0,0,0,-1,0,0,0,-1,0,0,0,-1,0,0,0,-1,0,0,0,-1};
    const HVX_VectorPred use_b=Q6_Q_vcmp_eq_VwVw(*(const HVX_Vector *)select_b,Q6_V_vsplat_R(-1));
    const HVX_Vector one=hvx_vec_splat_f32(1.f),high=hvx_vec_splat_f32(87.f),low=hvx_vec_splat_f32(-87.f);
    if(first<last) {
        const unsigned init_tiles=(last-first<8u) ? (last-first) : 8u;
        Q6_l2fetch_AP((void *)(weights+first*512),Q6_P_combine_RR(128,Q6_R_combine_RlRl(128,init_tiles*4u)));
    }
    for(unsigned tile=first;tile<last;++tile) {
        const unsigned rel=tile-first;
        if((rel&7u)==2u && tile+6u<last) {
            const unsigned rem=last-(tile+6u),c=rem<8u?rem:8u;
            Q6_l2fetch_AP((void *)(old+(tile+6u)*384),Q6_P_combine_RR(128,Q6_R_combine_RlRl(128,c*3u)));
        } else if((rel&7u)==6u && tile+2u<last) {
            const unsigned rem=last-(tile+2u),c=rem<8u?rem:8u;
            Q6_l2fetch_AP((void *)(weights+(tile+2u)*512),Q6_P_combine_RR(128,Q6_R_combine_RlRl(128,c*4u)));
        }
        const HVX_Vector a0=*(const HVX_UVector *)(old+tile*384),a1=*(const HVX_UVector *)(old+tile*384+128),a2=*(const HVX_UVector *)(old+tile*384+256);
        const HVX_Vector current=*(const HVX_UVector *)(input+tile*128);
        HVX_Vector samples[4]={a0,Q6_V_valign_VVR(a1,a0,96),Q6_V_valign_VVR(a2,a1,64),Q6_V_valign_VVR(zero,a2,32)};
        HVX_Vector sums[4];
        #pragma unroll
        for(unsigned j=0;j<4;++j) {
            const HVX_Vector values=Q6_V_vmux_QVV(use_b,Q6_V_vdelta_VV(Q6_V_vror_VR(current,j*32),cb),Q6_V_vdelta_VV(samples[j],ca));
            HVX_Vector sum=Q6_Vqf32_vmpy_VsfVsf(values,*(const HVX_UVector *)(weights+tile*512+j*128));
            sum=Q6_Vqf32_vadd_Vqf32Vqf32(sum,Q6_V_vror_VR(sum,4));
            sum=Q6_Vqf32_vadd_Vqf32Vqf32(sum,Q6_V_vror_VR(sum,8));
            sums[j]=Q6_Vsf_equals_Vqf32(sum);
            hvx_vec_store_u(next+tile*384+j*96,96,Q6_V_vrdelta_VV(Q6_V_vror_VR(values,4),compact));
        }
        const HVX_Vector lo=Q6_V_lo_W(Q6_W_vdeal_VVR(sums[1],sums[0],-4)),hi=Q6_V_lo_W(Q6_W_vdeal_VVR(sums[3],sums[2],-4));
        const HVX_Vector result=Q6_V_lo_W(Q6_W_vdeal_VVR(hi,lo,-4));
        const HVX_Vector sigmoid=hvx_vec_fast_sigmoid_f32_guard(result,one,high,low);
        *(HVX_UVector *)(output+tile*128)=Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(result,sigmoid));
    }
}

static void conv4_state_silu_prefill(unsigned nth,unsigned ith,void *data) {
    struct htp_ops_context *o=data;
    const struct htp_tensor *cache=o->src[0],*x=o->src[1],*w=o->src[2];
    const unsigned row=*(const int32_t *)(uintptr_t)o->src[3]->data;
    const uint8_t *old=(const uint8_t *)(uintptr_t)cache->data+(size_t)row*cache->nb[1];
    const uint8_t *input=(const uint8_t *)(uintptr_t)x->data,*weights=(const uint8_t *)(uintptr_t)w->data;
    uint8_t *next=(uint8_t *)(uintptr_t)o->dsts[1]->data,*output=(uint8_t *)(uintptr_t)o->dst->data;
    const unsigned channels=o->dst->ne[0],tokens=x->ne[0],tiles=channels/32;
    const unsigned first=tiles*ith/nth,last=tiles*(ith+1)/nth;
    const HVX_Vector ca=*(const HVX_Vector *)concat_a_control,compact=*(const HVX_Vector *)copy3_control,zero=Q6_V_vzero();
    const HVX_Vector one=hvx_vec_splat_f32(1.f),high=hvx_vec_splat_f32(87.f),low=hvx_vec_splat_f32(-87.f);
    if(first<last) {
        const unsigned init_tiles=(last-first<8u) ? (last-first) : 8u;
        Q6_l2fetch_AP((void *)(weights+first*512),Q6_P_combine_RR(128,Q6_R_combine_RlRl(128,init_tiles*4u)));
    }
    for(unsigned tile=first;tile<last;++tile) {
        const unsigned rel=tile-first;
        if((rel&7u)==2u && tile+6u<last) {
            const unsigned rem=last-(tile+6u),c=rem<8u?rem:8u;
            Q6_l2fetch_AP((void *)(old+(tile+6u)*384),Q6_P_combine_RR(128,Q6_R_combine_RlRl(128,c*3u)));
        } else if((rel&7u)==6u && tile+2u<last) {
            const unsigned rem=last-(tile+2u),c=rem<8u?rem:8u;
            Q6_l2fetch_AP((void *)(weights+(tile+2u)*512),Q6_P_combine_RR(128,Q6_R_combine_RlRl(128,c*4u)));
        }
        const HVX_Vector a0=*(const HVX_UVector *)(old+tile*384),a1=*(const HVX_UVector *)(old+tile*384+128),a2=*(const HVX_UVector *)(old+tile*384+256);
        const HVX_Vector d0=Q6_V_vdelta_VV(a0,ca),d1=Q6_V_vdelta_VV(Q6_V_valign_VVR(a1,a0,96),ca);
        const HVX_Vector d2=Q6_V_vdelta_VV(Q6_V_valign_VVR(a2,a1,64),ca),d3=Q6_V_vdelta_VV(Q6_V_valign_VVR(zero,a2,32),ca);
        const HVX_VectorPair sp0=Q6_W_vdeal_VVR(d1,d0,-4),sp1=Q6_W_vdeal_VVR(d3,d2,-4);
        const HVX_VectorPair sp02=Q6_W_vdeal_VVR(Q6_V_lo_W(sp1),Q6_V_lo_W(sp0),-4);
        HVX_Vector s0=Q6_V_lo_W(sp02),s2=Q6_V_hi_W(sp02);
        HVX_Vector s1=Q6_V_lo_W(Q6_W_vdeal_VVR(Q6_V_hi_W(sp1),Q6_V_hi_W(sp0),-4));

        const HVX_Vector u0=*(const HVX_UVector *)(weights+tile*512),u1=*(const HVX_UVector *)(weights+tile*512+128);
        const HVX_Vector u2=*(const HVX_UVector *)(weights+tile*512+256),u3=*(const HVX_UVector *)(weights+tile*512+384);
        const HVX_VectorPair wp0=Q6_W_vdeal_VVR(u1,u0,-4),wp1=Q6_W_vdeal_VVR(u3,u2,-4);
        const HVX_VectorPair wp02=Q6_W_vdeal_VVR(Q6_V_lo_W(wp1),Q6_V_lo_W(wp0),-4);
        const HVX_VectorPair wp13=Q6_W_vdeal_VVR(Q6_V_hi_W(wp1),Q6_V_hi_W(wp0),-4);
        const HVX_Vector w0=Q6_V_lo_W(wp02),w2=Q6_V_hi_W(wp02),w1=Q6_V_lo_W(wp13),w3=Q6_V_hi_W(wp13);

        if(x->nb[0]<=65535u) {
            const unsigned init_rows=tokens<8u ? tokens : 8u;
            Q6_l2fetch_AP((void *)(input+tile*128),Q6_P_combine_RR(x->nb[0],Q6_R_combine_RlRl(128,init_rows)));
        }
        for(unsigned t=0;t<tokens;++t) {
            if((t&7u)==0 && t+8u<tokens && x->nb[0]<=65535u) {
                const unsigned rem=tokens-(t+8u);
                const unsigned rows=rem<8 ? rem : 8;
                Q6_l2fetch_AP((void *)(input+(size_t)(t+8u)*x->nb[0]+tile*128),Q6_P_combine_RR(x->nb[0],Q6_R_combine_RlRl(128,rows)));
            }
            const HVX_Vector s3=*(const HVX_UVector *)(input+(size_t)t*x->nb[0]+tile*128);
            HVX_Vector sum=Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(s0,w0),Q6_Vqf32_vmpy_VsfVsf(s1,w1)),
                Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(s2,w2),Q6_Vqf32_vmpy_VsfVsf(s3,w3)));
            const HVX_Vector result=Q6_Vsf_equals_Vqf32(sum);
            const HVX_Vector sigmoid=hvx_vec_fast_sigmoid_f32_guard(result,one,high,low);
            *(HVX_UVector *)(output+(size_t)t*o->dst->nb[1]+tile*128)=Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(result,sigmoid));
            s0=s1;s1=s2;s2=s3;
        }
        const HVX_VectorPair np02=Q6_W_vshuff_VVR(s2,s0,-4),np13=Q6_W_vshuff_VVR(zero,s1,-4);
        const HVX_VectorPair n01=Q6_W_vshuff_VVR(Q6_V_lo_W(np13),Q6_V_lo_W(np02),-4);
        const HVX_VectorPair n23=Q6_W_vshuff_VVR(Q6_V_hi_W(np13),Q6_V_hi_W(np02),-4);
        hvx_vec_store_u(next+tile*384+0,96,Q6_V_vrdelta_VV(Q6_V_lo_W(n01),compact));
        hvx_vec_store_u(next+tile*384+96,96,Q6_V_vrdelta_VV(Q6_V_hi_W(n01),compact));
        hvx_vec_store_u(next+tile*384+192,96,Q6_V_vrdelta_VV(Q6_V_lo_W(n23),compact));
        hvx_vec_store_u(next+tile*384+288,96,Q6_V_vrdelta_VV(Q6_V_hi_W(n23),compact));
    }
}

static void conv4_prefill_prep(unsigned nth,unsigned ith,void *data) {
    struct htp_ops_context *o=data;
    const struct htp_tensor *cache=o->src[0],*x=o->src[1],*w=o->src[2];
    const unsigned row=*(const int32_t *)(uintptr_t)o->src[3]->data;
    const uint8_t *old=(const uint8_t *)(uintptr_t)cache->data+(size_t)row*cache->nb[1];
    const uint8_t *input=(const uint8_t *)(uintptr_t)x->data,*weights=(const uint8_t *)(uintptr_t)w->data;
    uint8_t *next=(uint8_t *)(uintptr_t)o->dsts[1]->data;
    const unsigned channels=o->dst->ne[0],tokens=x->ne[0],tiles=channels/32u;
    const unsigned first=tiles*ith/nth,last=tiles*(ith+1u)/nth;
    HVX_Vector *st_vtcm=(HVX_Vector *)(uintptr_t)o->ctx->vtcm_base;
    HVX_Vector *w_vtcm=st_vtcm+3u*tiles;
    const HVX_Vector ca=*(const HVX_Vector *)concat_a_control,compact=*(const HVX_Vector *)copy3_control,zero=Q6_V_vzero();
    if(first<last) {
        const unsigned init_tiles=(last-first<8u) ? (last-first) : 8u;
        Q6_l2fetch_AP((void *)(weights+first*512u),Q6_P_combine_RR(128,Q6_R_combine_RlRl(128,init_tiles*4u)));
    }
    for(unsigned tile=first;tile<last;++tile) {
        const unsigned rel=tile-first;
        if((rel&7u)==2u && tile+6u<last) {
            const unsigned rem=last-(tile+6u),c=rem<8u?rem:8u;
            Q6_l2fetch_AP((void *)(old+(tile+6u)*384u),Q6_P_combine_RR(128,Q6_R_combine_RlRl(128,c*3u)));
        } else if((rel&7u)==6u && tile+2u<last) {
            const unsigned rem=last-(tile+2u),c=rem<8u?rem:8u;
            Q6_l2fetch_AP((void *)(weights+(tile+2u)*512u),Q6_P_combine_RR(128,Q6_R_combine_RlRl(128,c*4u)));
        }
        const HVX_Vector a0=*(const HVX_UVector *)(old+tile*384u),a1=*(const HVX_UVector *)(old+tile*384u+128u),a2=*(const HVX_UVector *)(old+tile*384u+256u);
        const HVX_Vector d0=Q6_V_vdelta_VV(a0,ca),d1=Q6_V_vdelta_VV(Q6_V_valign_VVR(a1,a0,96),ca);
        const HVX_Vector d2=Q6_V_vdelta_VV(Q6_V_valign_VVR(a2,a1,64),ca),d3=Q6_V_vdelta_VV(Q6_V_valign_VVR(zero,a2,32),ca);
        const HVX_VectorPair sp0=Q6_W_vdeal_VVR(d1,d0,-4),sp1=Q6_W_vdeal_VVR(d3,d2,-4);
        const HVX_VectorPair sp02=Q6_W_vdeal_VVR(Q6_V_lo_W(sp1),Q6_V_lo_W(sp0),-4);
        st_vtcm[tile*3u+0u]=Q6_V_lo_W(sp02);
        st_vtcm[tile*3u+1u]=Q6_V_lo_W(Q6_W_vdeal_VVR(Q6_V_hi_W(sp1),Q6_V_hi_W(sp0),-4));
        st_vtcm[tile*3u+2u]=Q6_V_hi_W(sp02);

        const HVX_Vector u0=*(const HVX_UVector *)(weights+tile*512u),u1=*(const HVX_UVector *)(weights+tile*512u+128u);
        const HVX_Vector u2=*(const HVX_UVector *)(weights+tile*512u+256u),u3=*(const HVX_UVector *)(weights+tile*512u+384u);
        const HVX_VectorPair wp0=Q6_W_vdeal_VVR(u1,u0,-4),wp1=Q6_W_vdeal_VVR(u3,u2,-4);
        const HVX_VectorPair wp02=Q6_W_vdeal_VVR(Q6_V_lo_W(wp1),Q6_V_lo_W(wp0),-4);
        const HVX_VectorPair wp13=Q6_W_vdeal_VVR(Q6_V_hi_W(wp1),Q6_V_hi_W(wp0),-4);
        w_vtcm[tile*4u+0u]=Q6_V_lo_W(wp02);
        w_vtcm[tile*4u+1u]=Q6_V_lo_W(wp13);
        w_vtcm[tile*4u+2u]=Q6_V_hi_W(wp02);
        w_vtcm[tile*4u+3u]=Q6_V_hi_W(wp13);

        const HVX_Vector e0=*(const HVX_UVector *)(input+(size_t)(tokens-3u)*x->nb[0]+tile*128u);
        const HVX_Vector e1=*(const HVX_UVector *)(input+(size_t)(tokens-2u)*x->nb[0]+tile*128u);
        const HVX_Vector e2=*(const HVX_UVector *)(input+(size_t)(tokens-1u)*x->nb[0]+tile*128u);
        const HVX_VectorPair np02=Q6_W_vshuff_VVR(e2,e0,-4),np13=Q6_W_vshuff_VVR(zero,e1,-4);
        const HVX_VectorPair n01=Q6_W_vshuff_VVR(Q6_V_lo_W(np13),Q6_V_lo_W(np02),-4);
        const HVX_VectorPair n23=Q6_W_vshuff_VVR(Q6_V_hi_W(np13),Q6_V_hi_W(np02),-4);
        hvx_vec_store_u(next+tile*384u+0u,96,Q6_V_vrdelta_VV(Q6_V_lo_W(n01),compact));
        hvx_vec_store_u(next+tile*384u+96u,96,Q6_V_vrdelta_VV(Q6_V_hi_W(n01),compact));
        hvx_vec_store_u(next+tile*384u+192u,96,Q6_V_vrdelta_VV(Q6_V_lo_W(n23),compact));
        hvx_vec_store_u(next+tile*384u+288u,96,Q6_V_vrdelta_VV(Q6_V_hi_W(n23),compact));

        HVX_Vector * const ring_base=st_vtcm+7u*tiles;
        const HVX_Vector st0=st_vtcm[tile*3u+0u];
        const HVX_Vector st1=st_vtcm[tile*3u+1u];
        const HVX_Vector st2=st_vtcm[tile*3u+2u];
        for(unsigned ti=0u;ti<nth;++ti) {
            const unsigned t_first_i=tokens*ti/nth;
            const unsigned t_last_i=tokens*(ti+1u)/nth;
            if(t_first_i>=t_last_i) continue;
            HVX_Vector * const rbase=ring_base+(size_t)ti*6u*tiles;
            for(unsigned k=0u;k<3u;++k) {
                const int src_t=(int)t_first_i-3+(int)k;
                if(src_t<0) {
                    const int st_idx=3+src_t;
                    rbase[(size_t)k*tiles+tile]=(st_idx==0) ? st0 : (st_idx==1 ? st1 : st2);
                } else {
                    rbase[(size_t)k*tiles+tile]=*(const HVX_UVector *)(input+(size_t)src_t*x->nb[0]+tile*128u);
                }
            }
        }
    }
}

static __attribute__((noinline)) void conv4_pass1_aligned(
    const uint8_t * restrict in_t,
    const HVX_Vector * restrict rp0,
    const HVX_Vector * restrict rp1,
    const HVX_Vector * restrict rp2,
    HVX_Vector * restrict rp3,
    const HVX_Vector * restrict w_vtcm,
    HVX_Vector * restrict tmp_res,
    unsigned tiles
) {
    #pragma clang loop unroll(disable)
    for(unsigned tile=0u;tile<tiles;++tile) {
        const HVX_Vector s3=*(const HVX_Vector *)(in_t+(size_t)tile*128u);
        rp3[tile]=s3;
        const HVX_Vector *wp=w_vtcm+tile*4u;
        const HVX_Vector sum=Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(rp0[tile],wp[0]),Q6_Vqf32_vmpy_VsfVsf(rp1[tile],wp[1])),
            Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(rp2[tile],wp[2]),Q6_Vqf32_vmpy_VsfVsf(s3,wp[3])));
        tmp_res[tile]=Q6_Vsf_equals_Vqf32(sum);
    }
}

static __attribute__((noinline)) void conv4_pass2_exp(
    const HVX_Vector * restrict tmp_res,
    HVX_Vector * restrict tmp_e,
    unsigned tiles
) {
    #pragma clang loop unroll(disable)
    for(unsigned tile=0u;tile<tiles;++tile) {
        tmp_e[tile]=hvx_vec_exp_neg_abs_f32(tmp_res[tile]);
    }
}

static __attribute__((noinline)) void conv4_pass3_silu_nt(
    const HVX_Vector * restrict tmp_res,
    const HVX_Vector * restrict tmp_e,
    uint8_t * restrict out_t,
    unsigned tiles
) {
    const HVX_Vector one=hvx_vec_splat_f32(1.0f),zero=Q6_V_vzero();
    HVX_Vector * restrict vd=(HVX_Vector *)out_t;
    unsigned tile=0u;
    #pragma clang loop unroll(disable)
    for(;tile+2u<=tiles;tile+=2u) {
        const HVX_Vector ra=tmp_res[tile+0u],rb=tmp_res[tile+1u];
        const HVX_Vector ea=tmp_e[tile+0u],  eb=tmp_e[tile+1u];
        const HVX_Vector da=Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(one,ea));
        const HVX_Vector db=Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(one,eb));
        const HVX_Vector pa=hvx_sigmoid_inverse_one_plus_e(ea,da);
        const HVX_Vector pb=hvx_sigmoid_inverse_one_plus_e(eb,db);
        const HVX_Vector siga=Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(zero,ra),
                                            Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(ea,pa)),pa);
        const HVX_Vector sigb=Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(zero,rb),
                                            Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(eb,pb)),pb);
        __builtin_nontemporal_store(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(ra,siga)),&vd[tile+0u]);
        __builtin_nontemporal_store(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(rb,sigb)),&vd[tile+1u]);
    }
    if(tile<tiles) {
        const HVX_Vector r=tmp_res[tile],e=tmp_e[tile];
        const HVX_Vector d=Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(one,e));
        const HVX_Vector p=hvx_sigmoid_inverse_one_plus_e(e,d);
        const HVX_Vector sig=Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(zero,r),
                                           Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(e,p)),p);
        __builtin_nontemporal_store(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(r,sig)),&vd[tile]);
    }
}

static __attribute__((noinline)) void conv4_tokens_aligned(
    const uint8_t * restrict input,
    size_t in_nb0,
    uint8_t * restrict output,
    size_t out_nb1,
    const HVX_Vector * restrict w_vtcm,
    HVX_Vector * restrict ring_base,
    unsigned tiles,
    unsigned t_first,
    unsigned t_last
) {
    HVX_Vector * restrict tmp_res=ring_base+4u*tiles;
    HVX_Vector * restrict tmp_e=tmp_res+tiles;
    if(t_first<t_last && tiles>0u) {
        const unsigned init_c=tiles<16u ? tiles : 16u;
        Q6_l2fetch_AP((void *)(input+(size_t)t_first*in_nb0),Q6_P_combine_RR(128,Q6_R_combine_RlRl(128,init_c)));
    }
    for(unsigned t=t_first;t<t_last;++t) {
        const uint8_t * restrict in_t=input+(size_t)t*in_nb0;
        uint8_t * restrict out_t=output+(size_t)t*out_nb1;
        const unsigned dt=t-t_first;
        const HVX_Vector * restrict rp0=ring_base+((dt+0u)&3u)*tiles;
        const HVX_Vector * restrict rp1=ring_base+((dt+1u)&3u)*tiles;
        const HVX_Vector * restrict rp2=ring_base+((dt+2u)&3u)*tiles;
        HVX_Vector * restrict rp3=ring_base+((dt+3u)&3u)*tiles;
        for(unsigned base=0u;base<tiles;base+=16u) {
            const unsigned c=(tiles-base<16u) ? (tiles-base) : 16u;
            conv4_pass1_aligned(in_t+(size_t)base*128u,rp0+base,rp1+base,rp2+base,rp3+base,w_vtcm+base*4u,tmp_res,c);
            if(base+16u<tiles) {
                const unsigned rem=tiles-(base+16u);
                Q6_l2fetch_AP((void *)(in_t+(size_t)(base+16u)*128u),Q6_P_combine_RR(128,Q6_R_combine_RlRl(128,rem<16u?rem:16u)));
            } else if(t+1u<t_last) {
                const unsigned init_c=tiles<16u ? tiles : 16u;
                Q6_l2fetch_AP((void *)(input+(size_t)(t+1u)*in_nb0),Q6_P_combine_RR(128,Q6_R_combine_RlRl(128,init_c)));
            }
            conv4_pass2_exp(tmp_res,tmp_e,c);
            conv4_pass3_silu_nt(tmp_res,tmp_e,out_t+(size_t)base*128u,c);
        }
    }
}

static __attribute__((noinline)) void conv4_tokens_unaligned(
    const uint8_t * restrict input,
    size_t in_nb0,
    uint8_t * restrict output,
    size_t out_nb1,
    const HVX_Vector * restrict w_vtcm,
    HVX_Vector * restrict ring_base,
    unsigned tiles,
    unsigned t_first,
    unsigned t_last
) {
    const HVX_Vector one=hvx_vec_splat_f32(1.f),high=hvx_vec_splat_f32(87.f),low=hvx_vec_splat_f32(-87.f);
    for(unsigned t=t_first;t<t_last;++t) {
        const uint8_t * restrict in_t=input+(size_t)t*in_nb0;
        uint8_t * restrict out_t=output+(size_t)t*out_nb1;
        const unsigned dt=t-t_first;
        const HVX_Vector * restrict rp0=ring_base+((dt+0u)&3u)*tiles;
        const HVX_Vector * restrict rp1=ring_base+((dt+1u)&3u)*tiles;
        const HVX_Vector * restrict rp2=ring_base+((dt+2u)&3u)*tiles;
        HVX_Vector * restrict rp3=ring_base+((dt+3u)&3u)*tiles;
        const unsigned init_l=tiles<16u ? tiles : 16u;
        Q6_l2fetch_AP((void *)in_t,Q6_P_combine_RR(128,Q6_R_combine_RlRl(128,init_l)));
        for(unsigned tile=0u;tile<tiles;++tile) {
            if((tile&15u)==0u && tile+16u<tiles) {
                const unsigned rem=tiles-(tile+16u);
                Q6_l2fetch_AP((void *)(in_t+(tile+16u)*128u),Q6_P_combine_RR(128,Q6_R_combine_RlRl(128,rem<16u?rem:16u)));
            }
            const size_t off=(size_t)tile*128u;
            const HVX_Vector s3=*(const HVX_UVector *)(in_t+off);
            rp3[tile]=s3;
            const HVX_Vector *wp=w_vtcm+tile*4u;
            const HVX_Vector sum=Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(rp0[tile],wp[0]),Q6_Vqf32_vmpy_VsfVsf(rp1[tile],wp[1])),
                Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(rp2[tile],wp[2]),Q6_Vqf32_vmpy_VsfVsf(s3,wp[3])));
            const HVX_Vector result=Q6_Vsf_equals_Vqf32(sum);
            const HVX_Vector sigmoid=hvx_vec_fast_sigmoid_f32_guard(result,one,high,low);
            *(HVX_UVector *)(out_t+off)=Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(result,sigmoid));
        }
    }
}

static void conv4_prefill_tokens(unsigned nth,unsigned ith,void *data) {
    struct htp_ops_context *o=data;
    const struct htp_tensor *x=o->src[1];
    const uint8_t *input=(const uint8_t *)(uintptr_t)x->data;
    uint8_t *output=(uint8_t *)(uintptr_t)o->dst->data;
    const unsigned channels=o->dst->ne[0],tokens=x->ne[0],tiles=channels/32u;
    const unsigned t_first=tokens*ith/nth,t_last=tokens*(ith+1u)/nth;
    if(t_first>=t_last) return;
    HVX_Vector * const st_vtcm=(HVX_Vector *)(uintptr_t)o->ctx->vtcm_base;
    const HVX_Vector * const w_vtcm=st_vtcm+3u*tiles;
    HVX_Vector * const ring_base=st_vtcm+7u*tiles+(size_t)ith*6u*tiles;
    const bool in_al=((((uintptr_t)input)|x->nb[0])&127u)==0u;
    const bool out_al=((((uintptr_t)output)|o->dst->nb[1])&127u)==0u;
    if(in_al && out_al) {
        conv4_tokens_aligned(input,x->nb[0],output,o->dst->nb[1],w_vtcm,ring_base,tiles,t_first,t_last);
    } else {
        conv4_tokens_unaligned(input,x->nb[0],output,o->dst->nb[1],w_vtcm,ring_base,tiles,t_first,t_last);
    }
}

int op_bonsai_conv4_state_silu(struct htp_ops_context *o) {
    const struct htp_tensor *cache=o->src[0],*x=o->src[1],*w=o->src[2],*ids=o->src[3],*out=o->dst,*next=o->dsts[1];
    if(!cache || !x || !w || !ids || !next || out->type!=HTP_TYPE_F32) return HTP_STATUS_NO_SUPPORT;
    const uint32_t channels=out->ne[0],tokens=x->ne[0];
    if(!channels || channels%32 || !tokens || out->ne[1]!=tokens || out->ne[2]!=1 || out->ne[3]!=1 ||
       cache->type!=HTP_TYPE_F32 || cache->ne[0]!=channels*3 || cache->ne[2]!=1 || cache->ne[3]!=1 || cache->nb[0]!=4 || cache->nb[1]!=channels*12 ||
       x->type!=HTP_TYPE_F32 || x->ne[1]!=channels || x->ne[2]!=1 || x->ne[3]!=1 || x->nb[1]!=4 ||
       (tokens==1 ? x->size<(uint64_t)channels*4 : (x->nb[0]!=(uint64_t)channels*4 || x->size<(uint64_t)(tokens-1)*x->nb[0]+(uint64_t)channels*4)) ||
       w->type!=HTP_TYPE_F32 || w->ne[0]!=4 || w->ne[1]!=channels || w->ne[2]!=1 || w->ne[3]!=1 || w->nb[0]!=4 || w->nb[1]!=16 || w->size<(uint64_t)channels*16 ||
       ids->type!=HTP_TYPE_I32 || ids->ne[0]!=1 || ids->ne[1]!=1 || ids->ne[2]!=1 || ids->ne[3]!=1 || ids->size<4 ||
       next->type!=HTP_TYPE_F32 || (uint64_t)next->ne[0]*next->ne[1]*next->ne[2]*next->ne[3]!=(uint64_t)channels*3 || next->size<(uint64_t)channels*12 ||
       out->nb[0]!=4 || out->nb[1]!=channels*4 || next->nb[0]!=4 || next->nb[1]!=next->ne[0]*4) return HTP_STATUS_NO_SUPPORT;
    const int32_t row=*(const int32_t *)(uintptr_t)ids->data;
    if(row<0 || (unsigned)row>=cache->ne[1]) return HTP_STATUS_INVAL_PARAMS;
    if(o->flags&HTP_OPFLAGS_SKIP_COMPUTE) return HTP_STATUS_OK;
    if(tokens>=4u && o->ctx->vtcm_size>=(size_t)channels*(28u+24u*o->n_threads)+256u) {
        const uintptr_t in_b=(uintptr_t)x->data,in_e=in_b+(size_t)(tokens-1u)*x->nb[0]+(size_t)channels*4u;
        const uintptr_t out_b=(uintptr_t)out->data,out_e=out_b+(size_t)(tokens-1u)*out->nb[1]+(size_t)channels*4u;
        const uintptr_t nx_b=(uintptr_t)next->data,nx_e=nx_b+(size_t)channels*12u;
        const bool ok_inout=(in_e<=out_b || out_e<=in_b) || (in_b==out_b && x->nb[0]==out->nb[1]);
        if(ok_inout && (nx_e<=in_b || in_e<=nx_b) && (nx_e<=out_b || out_e<=nx_b)) {
            o->ctx->tl2_input=0;
            o->ctx->tl2_op_preserves_vtcm=false;
            work_queue_run(o->ctx->work_queue,conv4_prefill_prep,o,o->n_threads);
            work_queue_run(o->ctx->work_queue,conv4_prefill_tokens,o,o->n_threads);
            return HTP_STATUS_OK;
        }
    }
    o->ctx->tl2_op_preserves_vtcm=true;
    work_queue_run(o->ctx->work_queue,tokens==1 ? conv4_state_silu : conv4_state_silu_prefill,o,o->n_threads);
    return HTP_STATUS_OK;
}

static void copy_rows3(unsigned nth,unsigned ith,void *data) {
    struct htp_ops_context *o=data;
    const struct htp_tensor *s=o->src[0],*d=o->dst;
    const unsigned rows=s->ne[1],first=rows*ith/nth,last=rows*(ith+1)/nth;
    const HVX_Vector control=*(const HVX_Vector *)copy3_control;
    unsigned r=first;
    for(;r+8<=last && r+16<=rows;r+=8) {
        const HVX_Vector v=*(const HVX_UVector *)((uintptr_t)s->data+r*16);
        hvx_vec_store_u((void *)((uintptr_t)d->data+r*12),96,Q6_V_vrdelta_VV(v,control));
    }
    for(;r<last;++r) memcpy((void *)((uintptr_t)d->data+r*12),(const void *)((uintptr_t)s->data+r*16),12);
}

int op_bonsai_copy_rows3(struct htp_ops_context *o) {
    if(o->flags&HTP_OPFLAGS_SKIP_COMPUTE) return HTP_STATUS_OK;
    o->ctx->tl2_op_preserves_vtcm=true;
    work_queue_run(o->ctx->work_queue,copy_rows3,o,o->n_threads);
    return HTP_STATUS_OK;
}

#define BIN_OP_ADD(a,b) Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf((a),(b)))
#define BIN_OP_SUB(a,b) Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf((a),(b)))
#define BIN_OP_MUL(a,b) Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf((a),(b)))

#define BIN_DEFINE_FLAT_AL(FN, OP_MACRO, USE_NT)                                                  \
static __attribute__((noinline)) void FN(                                                          \
    const float * restrict x, const float * restrict y, float * restrict out,                      \
    size_t b0, size_t b1                                                                           \
) {                                                                                                \
    const HVX_Vector * restrict vx=(const HVX_Vector *)x;                                          \
    const HVX_Vector * restrict vy=(const HVX_Vector *)y;                                          \
    HVX_Vector * restrict vout=(HVX_Vector *)out;                                                  \
    if((b1-b0)>32u) {                                                                              \
        const size_t init=(b1-b0)<32u ? (b1-b0) : 32u;                                             \
        Q6_l2fetch_AP((void *)(vx+b0),Q6_P_combine_RR(128,Q6_R_combine_RlRl(128,init)));           \
    }                                                                                              \
    size_t j=b0;                                                                                   \
    for(;j+4u<=b1;j+=4u) {                                                                         \
        const size_t rel=j-b0;                                                                     \
        if((rel&63u)==16u && j+16u<b1) {                                                           \
            const size_t rem=b1-(j+16u);                                                           \
            Q6_l2fetch_AP((void *)(vy+j+16u),Q6_P_combine_RR(128,Q6_R_combine_RlRl(128,rem<64u?rem:64u))); \
        } else if(rel>0u && (rel&63u)==32u && j+32u<b1) {                                          \
            const size_t rem=b1-(j+32u);                                                           \
            Q6_l2fetch_AP((void *)(vx+j+32u),Q6_P_combine_RR(128,Q6_R_combine_RlRl(128,rem<64u?rem:64u))); \
        }                                                                                          \
        const HVX_Vector r0=OP_MACRO(vx[j+0u],vy[j+0u]);                                          \
        const HVX_Vector r1=OP_MACRO(vx[j+1u],vy[j+1u]);                                          \
        const HVX_Vector r2=OP_MACRO(vx[j+2u],vy[j+2u]);                                          \
        const HVX_Vector r3=OP_MACRO(vx[j+3u],vy[j+3u]);                                          \
        if(USE_NT) {                                                                               \
            __builtin_nontemporal_store(r0,&vout[j+0u]);                                           \
            __builtin_nontemporal_store(r1,&vout[j+1u]);                                           \
            __builtin_nontemporal_store(r2,&vout[j+2u]);                                           \
            __builtin_nontemporal_store(r3,&vout[j+3u]);                                           \
        } else {                                                                                   \
            vout[j+0u]=r0; vout[j+1u]=r1; vout[j+2u]=r2; vout[j+3u]=r3;                            \
        }                                                                                          \
    }                                                                                              \
    for(;j<b1;++j) {                                                                               \
        const HVX_Vector r0=OP_MACRO(vx[j],vy[j]);                                                 \
        if(USE_NT) __builtin_nontemporal_store(r0,&vout[j]);                                       \
        else vout[j]=r0;                                                                           \
    }                                                                                              \
}

BIN_DEFINE_FLAT_AL(bin_flat_add_al_nt, BIN_OP_ADD, 1)
BIN_DEFINE_FLAT_AL(bin_flat_sub_al_nt, BIN_OP_SUB, 1)
BIN_DEFINE_FLAT_AL(bin_flat_mul_al_nt, BIN_OP_MUL, 1)
BIN_DEFINE_FLAT_AL(bin_flat_add_al,    BIN_OP_ADD, 0)
BIN_DEFINE_FLAT_AL(bin_flat_sub_al,    BIN_OP_SUB, 0)
BIN_DEFINE_FLAT_AL(bin_flat_mul_al,    BIN_OP_MUL, 0)

#define BIN_DEFINE_FLAT_UA(FN, OP_MACRO)                                                           \
static __attribute__((noinline)) void FN(                                                          \
    const float * restrict x, const float * restrict y, float * restrict out,                      \
    size_t b0, size_t b1                                                                           \
) {                                                                                                \
    if((b1-b0)>32u) {                                                                              \
        const size_t init=(b1-b0)<32u ? (b1-b0) : 32u;                                             \
        Q6_l2fetch_AP((void *)(x+b0*32u),Q6_P_combine_RR(128,Q6_R_combine_RlRl(128,init)));        \
    }                                                                                              \
    size_t j=b0;                                                                                   \
    for(;j+4u<=b1;j+=4u) {                                                                         \
        const size_t rel=j-b0;                                                                     \
        if((rel&63u)==16u && j+16u<b1) {                                                           \
            const size_t rem=b1-(j+16u);                                                           \
            Q6_l2fetch_AP((void *)(y+(j+16u)*32u),Q6_P_combine_RR(128,Q6_R_combine_RlRl(128,rem<64u?rem:64u))); \
        } else if(rel>0u && (rel&63u)==32u && j+32u<b1) {                                          \
            const size_t rem=b1-(j+32u);                                                           \
            Q6_l2fetch_AP((void *)(x+(j+32u)*32u),Q6_P_combine_RR(128,Q6_R_combine_RlRl(128,rem<64u?rem:64u))); \
        }                                                                                          \
        *(HVX_UVector *)(out+(j+0u)*32u)=OP_MACRO(*(const HVX_UVector *)(x+(j+0u)*32u),*(const HVX_UVector *)(y+(j+0u)*32u)); \
        *(HVX_UVector *)(out+(j+1u)*32u)=OP_MACRO(*(const HVX_UVector *)(x+(j+1u)*32u),*(const HVX_UVector *)(y+(j+1u)*32u)); \
        *(HVX_UVector *)(out+(j+2u)*32u)=OP_MACRO(*(const HVX_UVector *)(x+(j+2u)*32u),*(const HVX_UVector *)(y+(j+2u)*32u)); \
        *(HVX_UVector *)(out+(j+3u)*32u)=OP_MACRO(*(const HVX_UVector *)(x+(j+3u)*32u),*(const HVX_UVector *)(y+(j+3u)*32u)); \
    }                                                                                              \
    for(;j<b1;++j) {                                                                               \
        *(HVX_UVector *)(out+j*32u)=OP_MACRO(*(const HVX_UVector *)(x+j*32u),*(const HVX_UVector *)(y+j*32u)); \
    }                                                                                              \
}

BIN_DEFINE_FLAT_UA(bin_flat_add_ua, BIN_OP_ADD)
BIN_DEFINE_FLAT_UA(bin_flat_sub_ua, BIN_OP_SUB)
BIN_DEFINE_FLAT_UA(bin_flat_mul_ua, BIN_OP_MUL)

#define BIN_BCAST_ROW_LOOP(OP_MACRO, USE_NT) do {                                                  \
    for(size_t r=r_first;r<r_last;++r) {                                                           \
        const float * restrict xr=x+r*cols;                                                        \
        float * restrict orow=out+r*cols;                                                          \
        if(r+1u<r_last && cblocks>0u) {                                                            \
            Q6_l2fetch_AP((void *)(x+(r+1u)*cols),Q6_P_combine_RR(128,Q6_R_combine_RlRl(128,cblocks<64u?cblocks:64u))); \
        }                                                                                          \
        if(row_aligned) {                                                                          \
            const HVX_Vector * restrict vxr=(const HVX_Vector *)xr;                                \
            const HVX_Vector * restrict vy=(const HVX_Vector *)y;                                  \
            HVX_Vector * restrict vor=(HVX_Vector *)orow;                                          \
            size_t j=0;                                                                            \
            for(;j+2u<=cblocks;j+=2u) {                                                            \
                const HVX_Vector r0=OP_MACRO(vxr[j],vy[j]);                                        \
                const HVX_Vector r1=OP_MACRO(vxr[j+1u],vy[j+1u]);                                  \
                if(USE_NT) {                                                                       \
                    __builtin_nontemporal_store(r0,&vor[j]);                                       \
                    __builtin_nontemporal_store(r1,&vor[j+1u]);                                    \
                } else {                                                                           \
                    vor[j]=r0; vor[j+1u]=r1;                                                       \
                }                                                                                  \
            }                                                                                      \
            if(j<cblocks) {                                                                        \
                const HVX_Vector r0=OP_MACRO(vxr[j],vy[j]);                                        \
                if(USE_NT) __builtin_nontemporal_store(r0,&vor[j]);                                \
                else vor[j]=r0;                                                                    \
            }                                                                                      \
        } else {                                                                                   \
            for(size_t j=0;j<cblocks;++j) {                                                        \
                *(HVX_UVector *)(orow+j*32u)=OP_MACRO(*(const HVX_UVector *)(xr+j*32u),*(const HVX_UVector *)(y+j*32u)); \
            }                                                                                      \
        }                                                                                          \
        if(tail) {                                                                                 \
            float ax[32] __attribute__((aligned(128)))={0},bx[32] __attribute__((aligned(128)))={0}; \
            memcpy(ax,xr+cblocks*32u,tail*4u); memcpy(bx,y+cblocks*32u,tail*4u);                   \
            *(HVX_Vector *)ax=OP_MACRO(*(const HVX_Vector *)ax,*(const HVX_Vector *)bx);           \
            memcpy(orow+cblocks*32u,ax,tail*4u);                                                   \
        }                                                                                          \
    }                                                                                              \
} while(0)

static HVX_Vector binary_value(HVX_Vector a,HVX_Vector b,unsigned op) {
    HVX_Vector result;
    if(op==HTP_OP_ADD) result=Q6_Vqf32_vadd_VsfVsf(a,b);
    else if(op==HTP_OP_SUB) result=Q6_Vqf32_vsub_VsfVsf(a,b);
    else result=Q6_Vqf32_vmpy_VsfVsf(a,b);
    return Q6_Vsf_equals_Vqf32(result);
}

static void binary_flat(unsigned nth,unsigned ith,void *data) {
    struct htp_ops_context *o=data;
    const struct htp_tensor *a=o->src[0],*b=o->src[1],*d=o->dst;
    const size_t n=(size_t)d->ne[0]*d->ne[1]*d->ne[2]*d->ne[3];
    const float *x=(const float *)(uintptr_t)a->data,*y=(const float *)(uintptr_t)b->data;
    float *out=(float *)(uintptr_t)d->data;
    const unsigned op=o->op;
    const bool row_bcast=(b->ne[0]==d->ne[0] && b->ne[1]==1 && b->ne[2]==1 && b->ne[3]==1 && d->ne[1]*d->ne[2]*d->ne[3]>1);
    if(row_bcast) {
        const size_t cols=d->ne[0],rows=(size_t)d->ne[1]*d->ne[2]*d->ne[3];
        const size_t r_first=rows*ith/nth,r_last=rows*(ith+1u)/nth;
        if(r_first>=r_last) return;
        if(cols<32u) {
            if(op==HTP_OP_ADD) {
                for(size_t r=r_first;r<r_last;++r) {
                    const float * restrict xr=x+r*cols;
                    float * restrict orow=out+r*cols;
                    for(size_t j=0;j<cols;++j) orow[j]=xr[j]+y[j];
                }
            } else if(op==HTP_OP_SUB) {
                for(size_t r=r_first;r<r_last;++r) {
                    const float * restrict xr=x+r*cols;
                    float * restrict orow=out+r*cols;
                    for(size_t j=0;j<cols;++j) orow[j]=xr[j]-y[j];
                }
            } else {
                for(size_t r=r_first;r<r_last;++r) {
                    const float * restrict xr=x+r*cols;
                    float * restrict orow=out+r*cols;
                    for(size_t j=0;j<cols;++j) orow[j]=xr[j]*y[j];
                }
            }
            return;
        }
        const size_t cblocks=cols/32u,tail=cols%32u;
        const bool row_aligned=(((((uintptr_t)x|(uintptr_t)y|(uintptr_t)out))|(cols*4u))&127u)==0u;
        const bool disjoint=((uintptr_t)out+n*4u<=(uintptr_t)x || (uintptr_t)x+n*4u<=(uintptr_t)out) &&
                            ((uintptr_t)out+n*4u<=(uintptr_t)y || (uintptr_t)y+cols*4u<=(uintptr_t)out);
        if(cblocks>0u) {
            Q6_l2fetch_AP((void *)(x+r_first*cols),Q6_P_combine_RR(128,Q6_R_combine_RlRl(128,cblocks<64u?cblocks:64u)));
        }
        if(disjoint && row_aligned && n>=4096u) {
            if(op==HTP_OP_ADD) BIN_BCAST_ROW_LOOP(BIN_OP_ADD,1);
            else if(op==HTP_OP_SUB) BIN_BCAST_ROW_LOOP(BIN_OP_SUB,1);
            else BIN_BCAST_ROW_LOOP(BIN_OP_MUL,1);
        } else {
            if(op==HTP_OP_ADD) BIN_BCAST_ROW_LOOP(BIN_OP_ADD,0);
            else if(op==HTP_OP_SUB) BIN_BCAST_ROW_LOOP(BIN_OP_SUB,0);
            else BIN_BCAST_ROW_LOOP(BIN_OP_MUL,0);
        }
        return;
    }
    const size_t blocks=n/32u;
    const size_t b0=blocks*ith/nth,b1=blocks*(ith+1u)/nth;
    const bool aligned_xyz=(((uintptr_t)x|(uintptr_t)y|(uintptr_t)out)&127u)==0u;
    const bool disjoint=((uintptr_t)out+n*4u<=(uintptr_t)x || (uintptr_t)x+n*4u<=(uintptr_t)out) &&
                        ((uintptr_t)out+n*4u<=(uintptr_t)y || (uintptr_t)y+n*4u<=(uintptr_t)out);
    if(aligned_xyz) {
        if(disjoint && n>=4096u) {
            if(op==HTP_OP_ADD) bin_flat_add_al_nt(x,y,out,b0,b1);
            else if(op==HTP_OP_SUB) bin_flat_sub_al_nt(x,y,out,b0,b1);
            else bin_flat_mul_al_nt(x,y,out,b0,b1);
        } else {
            if(op==HTP_OP_ADD) bin_flat_add_al(x,y,out,b0,b1);
            else if(op==HTP_OP_SUB) bin_flat_sub_al(x,y,out,b0,b1);
            else bin_flat_mul_al(x,y,out,b0,b1);
        }
    } else {
        if(op==HTP_OP_ADD) bin_flat_add_ua(x,y,out,b0,b1);
        else if(op==HTP_OP_SUB) bin_flat_sub_ua(x,y,out,b0,b1);
        else bin_flat_mul_ua(x,y,out,b0,b1);
    }
    if(ith+1u==nth && (n%32u)) {
        float ax[32] __attribute__((aligned(128)))={0},bx[32] __attribute__((aligned(128)))={0};
        memcpy(ax,x+blocks*32u,(n%32u)*4u);memcpy(bx,y+blocks*32u,(n%32u)*4u);
        *(HVX_Vector *)ax=binary_value(*(const HVX_Vector *)ax,*(const HVX_Vector *)bx,op);
        memcpy(out+blocks*32u,ax,(n%32u)*4u);
    }
}

#undef BIN_BCAST_ROW_LOOP
#undef BIN_DEFINE_FLAT_UA
#undef BIN_DEFINE_FLAT_AL
#undef BIN_OP_MUL
#undef BIN_OP_SUB
#undef BIN_OP_ADD
int op_bonsai_binary_flat(struct htp_ops_context *o) {
    if(o->flags&HTP_OPFLAGS_SKIP_COMPUTE) return HTP_STATUS_OK;
    o->ctx->tl2_op_preserves_vtcm=true;
    work_queue_run(o->ctx->work_queue,binary_flat,o,o->n_threads);
    return HTP_STATUS_OK;
}
