#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#include "htp-ctx.h"
#include "hvx-utils.h"
#include "work-queue.h"

static inline HVX_Vector splat(float f) {
    uint32_t bits; memcpy(&bits,&f,4); return Q6_V_vsplat_R(bits);
}

static HVX_Vector reduce_qf(HVX_Vector v) {
    for(unsigned shift=4;shift<128;shift<<=1)
        v=Q6_Vqf32_vadd_Vqf32Vqf32(v,Q6_V_vror_VR(v,shift));
    return Q6_Vsf_equals_Vqf32(v);
}

#define GDN_WORKER decode_gdn
#define GDN_LOAD(ptr) (*(const HVX_UVector *)(ptr))
#define GDN_STORE(ptr,value) (*(HVX_UVector *)(ptr)=(value))
#include "native-gdn-worker.h"

#define GDN_WORKER decode_gdn_nt_store
#define GDN_LOAD(ptr) (*(const HVX_UVector *)(ptr))
#define GDN_STORE(ptr,value) __builtin_nontemporal_store((value),(HVX_Vector *)(ptr))
#include "native-gdn-worker.h"
#include "gdn-prefill-fused.h"
#include "gdn-prefill-chunk.h"

int op_bonsai_gdn_decode(struct htp_ops_context *o) {
    o->ctx->tl2_op_preserves_vtcm=true;
    unsigned mode=(o->ctx->tuning_flags&BONSAI_GDN_NT_STORE) ? 1 : 0;
    const struct htp_tensor *state=o->src[5];
    const uintptr_t next=o->dsts[1] ? o->dsts[1]->data : o->dst->data+(size_t)128*o->src[2]->ne[1]*o->src[2]->ne[3]*4;
    if((state->data|state->nb[1]|state->nb[3]|next)&127) mode=0;
    static const work_queue_func_t workers[]={decode_gdn,decode_gdn_nt_store};
    work_queue_run(o->ctx->work_queue,workers[mode],o,o->n_threads);
    return HTP_STATUS_OK;
}

int op_bonsai_gdn_prefill(struct htp_ops_context *o) {
    if(o->ctx->vtcm_size<(size_t)o->n_threads*GDN_CHUNK_VTCM_BYTES) return HTP_STATUS_NO_SUPPORT;
    const size_t need_l1=(size_t)o->n_threads*GDN_CHUNK_L1_STRIDE;
    if(o->ctx->gdn_prefill_scratch_bytes<need_l1) {
        void *p=memalign(128u,need_l1);
        if(!p) return HTP_STATUS_NO_SUPPORT;
        free(o->ctx->gdn_prefill_scratch);
        o->ctx->gdn_prefill_scratch=p;
        o->ctx->gdn_prefill_scratch_bytes=need_l1;
    }
    o->ctx->tl2_input=0;
    work_queue_run(o->ctx->work_queue,gdn_prefill_chunk_worker,o,o->n_threads);
    return HTP_STATUS_OK;
}
