#include <math.h>
#include <stdint.h>
#include <string.h>
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#include "htp-ctx.h"
#include "work-queue.h"

struct argmax_job {
    const float *x;
    const float *bias;
    unsigned count;
    uint32_t best[HTP_MAX_NTHREADS],index[HTP_MAX_NTHREADS];
};

static HVX_Vector add_values(HVX_Vector a,HVX_Vector b) {
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(a,b));
}

static float scalar_value(const struct argmax_job *j,unsigned i) {
    if(!j->bias) return j->x[i];
    uint32_t a,b;memcpy(&a,j->x+i,4);memcpy(&b,j->bias+i,4);
    const uint32_t bits=Q6_R_vextract_VR(add_values(Q6_V_vsplat_R(a),Q6_V_vsplat_R(b)),0);
    float value;memcpy(&value,&bits,4);return value;
}

static uint32_t ordered_float(float f) {
    uint32_t bits;memcpy(&bits,&f,4);
    if((bits&0x7fffffff)>0x7f800000) return 0;
    if((bits&0x7fffffff)==0) bits=0;
    return bits&0x80000000 ? ~bits : bits|0x80000000;
}

static void prefetch_values(const float *x,unsigned first,unsigned last) {
    if(first>=last) return;
    unsigned lines=(last-first)/32;
    if(lines>32) lines=32;
    if(lines) Q6_l2fetch_AP((void *)(x+first),Q6_P_combine_RR(128,Q6_R_combine_RlRl(128,lines)));
}

static void argmax_worker(unsigned nth,unsigned ith,void *data) {
    struct argmax_job *j=data;
    static const uint32_t lane[32] __attribute__((aligned(128)))={
        0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31};
    const unsigned tiles=(j->count+31)/32,first=tiles*ith/nth*32,last=tiles*(ith+1)/nth*32;
    const HVX_Vector zero=Q6_V_vzero(),sign=Q6_V_vsplat_R(0x80000000),abs_mask=Q6_V_vsplat_R(0x7fffffff);
    HVX_Vector best=zero,ids=Q6_V_vsplat_R(-1);
    const unsigned end=last<j->count ? last : j->count;
    prefetch_values(j->x,first,end);
    unsigned i=first;
    for(;i+32<=last && i+32<=j->count;i+=32) {
        if(((i-first)&1023)==512) prefetch_values(j->x,i+512,end);
        if(j->bias && i>first && ((i-first)&1023)==0) prefetch_values(j->bias,i+512,end);
        HVX_Vector bits=*(const HVX_UVector *)(j->x+i);
        if(j->bias) bits=add_values(bits,*(const HVX_UVector *)(j->bias+i));
        HVX_Vector a=Q6_V_vand_VV(bits,abs_mask);
        bits=Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(a,zero),zero,bits);
        HVX_Vector order=Q6_V_vxor_VV(bits,Q6_V_vor_VV(Q6_Vw_vasr_VwR(bits,31),sign));
        order=Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VuwVuw(a,Q6_V_vsplat_R(0x7f800000)),zero,order);
        HVX_VectorPred update=Q6_Q_vcmp_gt_VuwVuw(order,best);
        best=Q6_V_vmux_QVV(update,order,best);
        ids=Q6_V_vmux_QVV(update,Q6_Vw_vadd_VwVw(*(const HVX_Vector *)lane,Q6_V_vsplat_R(i)),ids);
    }
    HVX_Vector global=best;
    for(unsigned s=4;s<128;s<<=1) {
        HVX_Vector other=Q6_V_vror_VR(global,s);
        global=Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VuwVuw(other,global),other,global);
    }
    ids=Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(best,global),ids,Q6_V_vsplat_R(-1));
    // Indices are nonnegative; use count as the reduction sentinel.
    ids=Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(ids,Q6_V_vsplat_R(-1)),Q6_V_vsplat_R(j->count),ids);
    for(unsigned s=4;s<128;s<<=1) ids=Q6_Vw_vmin_VwVw(ids,Q6_V_vror_VR(ids,s));
    uint32_t value=Q6_R_vextract_VR(global,0),index=Q6_R_vextract_VR(ids,0);
    for(;i<last && i<j->count;++i) {
        const uint32_t v=ordered_float(scalar_value(j,i));
        if(v>value || (v==value && i<index)) {value=v;index=i;}
    }
    if(!value && first<j->count) index=first;
    j->best[ith]=value;j->index[ith]=index;
}

int op_bonsai_argmax(struct htp_ops_context *o) {
    if(o->flags&HTP_OPFLAGS_SKIP_COMPUTE) return HTP_STATUS_OK;
    if(o->op==HTP_OP_ARGMAX_ADD && o->src[0]->type==HTP_TYPE_PQ2_0) {
        extern int op_bonsai_b5_argmax_add(struct htp_ops_context *);
        return op_bonsai_b5_argmax_add(o);
    }
    const struct htp_tensor *x=o->src[0];
    for(unsigned row=0;row<x->ne[1];++row) {
        struct argmax_job job={0};job.x=(const float *)((uintptr_t)x->data+row*x->nb[1]);job.count=x->ne[0];
        if(o->op==HTP_OP_ARGMAX_ADD) job.bias=(const float *)((uintptr_t)o->src[1]->data+row*o->src[1]->nb[1]);
        work_queue_run(o->ctx->work_queue,argmax_worker,&job,o->n_threads);
        uint32_t value=0,index=job.count;
        for(unsigned i=0;i<o->n_threads;++i) if(job.best[i]>value || (job.best[i]==value && job.index[i]<index)) {
            value=job.best[i];index=job.index[i];
        }
        if(index>=job.count) index=0;
        ((int32_t *)(uintptr_t)o->dst->data)[row]=index;
        if(o->op==HTP_OP_ARGMAX_ADD) ((float *)(uintptr_t)o->dsts[1]->data)[row]=scalar_value(&job,index);
    }
    return HTP_STATUS_OK;
}
