#include "bonsai-mailbox.h"

static void mailbox_clean(void *address,unsigned size,int operation) {
    atomic_thread_fence(memory_order_seq_cst);
    qurt_mem_cache_clean((qurt_addr_t)address,size,operation,QURT_MEM_DCACHE);
    atomic_thread_fence(memory_order_seq_cst);
}

AEEResult htp_iface_replay_mailbox(remote_handle64 handle,uint32_t tag,uint8_t *memory,int memoryLen) {
    struct htp_handle *h=(struct htp_handle *)handle;
    if(!h || !h->ctx || !memory || memoryLen<BONSAI_MAILBOX_BYTES || ((uintptr_t)memory&127)) return AEE_EBADPARM;
    struct htp_context *ctx=h->ctx;
    struct bonsai_mailbox *box=(struct bonsai_mailbox *)memory;
    if(!tag || tag!=ctx->cached_req.cache_tag || !ctx->cached_memory || ctx->profiler || box->magic!=BONSAI_MAILBOX_MAGIC) return AEE_EBADPARM;
    struct dspqueue_buffer buf={0};buf.ptr=ctx->cached_memory;buf.size=ctx->cached_size;
    if(qurt_hvx_lock(QURT_HVX_MODE_128B)) return AEE_EFAILED;
    vtcm_acquire(ctx);
    ctx->direct_response=&box->response;
    box->running=1;box->api_status=0;
    mailbox_clean((void *)&box->running,128,QURT_MEM_CACHE_FLUSH);
    uint32_t previous=0;
    uint64_t idle_start=HAP_perf_get_time_us();
    ctx->mailbox_active=true;
    bool wq_awake=false;
    while(!atomic_load(&ctx->killed)) {
        mailbox_clean(box,128,QURT_MEM_CACHE_INVALIDATE);
        const uint32_t seq=box->request_seq,command=box->command;
        if(seq==previous) {
            const uint64_t idle_us=HAP_perf_get_time_us()-idle_start;
            if(wq_awake && idle_us>5000u) {work_queue_suspend(ctx->work_queue);wq_awake=false;}
            if(idle_us>100000u) break;
            continue;
        }
        if(command==BONSAI_MAILBOX_STOP) break;
        if(command!=BONSAI_MAILBOX_RUN || tag!=ctx->cached_req.cache_tag) {box->api_status=AEE_EBADPARM;break;}
        box->started_seq=seq;
        mailbox_clean((void *)&box->running,128,QURT_MEM_CACHE_FLUSH);
        memset(&box->response,0,sizeof(box->response));box->response.status=HTP_STATUS_INVAL_PARAMS;
        wq_awake=true;
        process_opbatch(ctx,&ctx->cached_req,&buf,true);
        mailbox_clean(&box->response,sizeof(box->response),QURT_MEM_CACHE_FLUSH);
        box->complete_seq=seq;
        mailbox_clean((void *)&box->running,128,QURT_MEM_CACHE_FLUSH);
        previous=seq;idle_start=HAP_perf_get_time_us();
        if(box->response.status!=HTP_STATUS_OK) break;
    }
    ctx->mailbox_active=false;
    work_queue_suspend(ctx->work_queue);
    ctx->direct_response=NULL;
    vtcm_release(ctx);qurt_hvx_unlock();
    box->running=0;
    mailbox_clean((void *)&box->running,128,QURT_MEM_CACHE_FLUSH);
    return AEE_SUCCESS;
}
