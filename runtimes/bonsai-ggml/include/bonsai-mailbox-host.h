// CPU and DSP own separate cache lines; rpcmem's Linux allocator stays cached.
static void bonsai_mailbox_cache(void *address,size_t size,bool invalidate) {
#if defined(__aarch64__)
    const uintptr_t first=(uintptr_t)address&~uintptr_t(63);
    for(uintptr_t p=first;p<(uintptr_t)address+size;p+=64) {
        if(invalidate) __asm__ volatile("dc civac, %0" :: "r"(p) : "memory");
        else __asm__ volatile("dc cvac, %0" :: "r"(p) : "memory");
    }
    __asm__ volatile("dsb sy" ::: "memory");
#else
    (void)address;(void)size;(void)invalidate;
#endif
}

void ggml_hexagon_session::mailbox_worker_start() {
    if(mailbox_thread.joinable()) return;
    mailbox_thread=std::thread([this] {
        unsigned jobs=0;
        for(;;) {
            std::unique_lock<std::mutex> lock(mailbox_mutex);
            mailbox_condition.wait(lock,[this] {return mailbox_work_requested || mailbox_worker_exit;});
            if(mailbox_worker_exit) break;
            mailbox_work_requested=false;
            const uint32_t tag=mailbox_tag;
            auto *memory=mailbox;
            lock.unlock();
            const int result=htp_iface_replay_mailbox(handle,tag,(uint8_t *)memory,BONSAI_MAILBOX_BYTES);
            ++jobs;
            mailbox_result.store(result,std::memory_order_relaxed);
            mailbox_finished.store(true,std::memory_order_release);
        }
        if(getenv("BONSAI_LIFETIME_TRACE")) fprintf(stderr,"Bonsai mailbox worker stopped: threads=1 rpc_jobs=%u\n",jobs);
    });
}

void ggml_hexagon_session::mailbox_worker_join() {
    if(!mailbox_thread.joinable()) return;
    {
        std::lock_guard<std::mutex> lock(mailbox_mutex);
        mailbox_worker_exit=true;
    }
    mailbox_condition.notify_one();
    mailbox_thread.join();
}

void ggml_hexagon_session::mailbox_stop() {
    if(!mailbox_rpc_active) return;
    if(!mailbox_finished.load(std::memory_order_acquire)) {
        mailbox->command=BONSAI_MAILBOX_STOP;
        bonsai_mailbox_cache(mailbox,128,false);
        __atomic_store_n(&mailbox->request_seq,++mailbox_seq,__ATOMIC_RELEASE);
        bonsai_mailbox_cache(mailbox,128,false);
        const int64_t deadline=ggml_time_us()+5000000;
        while(!mailbox_finished.load(std::memory_order_acquire)) {
            if(ggml_time_us()>deadline) GGML_ABORT("Bonsai mailbox stop timeout; cached graph must not be reused");
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
    }
    mailbox_rpc_active=false;
    fprintf(stderr,"Bonsai mailbox stop: tag=%u requests=%u rpc=%d\n",mailbox_tag,mailbox_requests,mailbox_result.load());
    mailbox_tag=0;mailbox_requests=0;
}

bool ggml_hexagon_session::mailbox_replay(htp_opbatch_rsp &rsp) {
#if defined(__aarch64__)
    if(!(tuning_flags&BONSAI_REPLAY_MAILBOX) || opt_profile) return false;
    if(mailbox_eligible_tag!=cached_graph.direct_tag) {
        mailbox_eligible_tag=cached_graph.direct_tag;mailbox_eligible=false;
        for(const auto &op:cached_graph.htp_nodes) {
            const auto *node=op.node;
            if(node->op!=GGML_OP_MUL_MAT || node->src[0]->type!=GGML_TYPE_PQ2_0) continue;
            if(node->src[1]->ne[1]!=1) {mailbox_eligible=false;return false;}
            mailbox_eligible=true;
        }
    }
    if(!mailbox_eligible) return false;
    if(mailbox_rpc_active && (mailbox_tag!=cached_graph.direct_tag || mailbox_finished.load(std::memory_order_acquire))) mailbox_stop();
    if(!mailbox_rpc_active) {
        if(!mailbox) {
            uint64_t ctr;__asm__ volatile("mrs %0, ctr_el0" : "=r"(ctr));
            if((4u<<((ctr>>16)&15))!=64) return false;
            mailbox=static_cast<bonsai_mailbox *>(rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM,RPCMEM_DEFAULT_FLAGS,BONSAI_MAILBOX_BYTES));
            if(!mailbox) return false;
        }
        memset(mailbox,0,BONSAI_MAILBOX_BYTES);mailbox->magic=BONSAI_MAILBOX_MAGIC;
        mailbox->command=BONSAI_MAILBOX_RUN;
        bonsai_mailbox_cache(mailbox,BONSAI_MAILBOX_BYTES,false);
        mailbox_tag=cached_graph.direct_tag;mailbox_seq=0;mailbox_requests=0;
        mailbox_finished.store(false,std::memory_order_release);mailbox_result.store(0);
        mailbox_worker_start();
        {
            std::lock_guard<std::mutex> lock(mailbox_mutex);
            mailbox_work_requested=true;
            mailbox_rpc_active=true;
        }
        mailbox_condition.notify_one();
        const int64_t deadline=ggml_time_us()+2000000;
        for(;;) {
            bonsai_mailbox_cache((void *)&mailbox->running,128,true);
            if(mailbox->running) break;
            if(mailbox_finished.load(std::memory_order_acquire)) {mailbox_stop();return false;}
            if(ggml_time_us()>deadline) {mailbox_stop();return false;}
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
    }
    const uint32_t seq=++mailbox_seq;
    mailbox->command=BONSAI_MAILBOX_RUN;
    __atomic_store_n(&mailbox->request_seq,seq,__ATOMIC_RELEASE);
    bonsai_mailbox_cache(mailbox,128,false);
    const int64_t deadline=ggml_time_us()+30000000;
    for(;;) {
        bonsai_mailbox_cache((void *)&mailbox->running,128,true);
        if(mailbox->complete_seq==seq) break;
        if(mailbox_finished.load(std::memory_order_acquire)) {
            bonsai_mailbox_cache((void *)&mailbox->running,128,true);
            if(mailbox->complete_seq==seq) break;
            // Retry only a request which was never claimed by the DSP.
            if(mailbox->started_seq!=seq) {mailbox_stop();return false;}
            GGML_ABORT("Bonsai mailbox ended after claiming request %u; refusing duplicate recurrent update",seq);
        }
        if(ggml_time_us()>deadline) GGML_ABORT("Bonsai mailbox request %u timed out; refusing duplicate recurrent update",seq);
        // Release the CPU while the DSP computes the graph.
        std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
    bonsai_mailbox_cache(&mailbox->response,sizeof(mailbox->response),true);
    memcpy(&rsp,&mailbox->response,sizeof(rsp));++mailbox_requests;
    using timing_file_ptr=std::unique_ptr<FILE,decltype(&fclose)>;
    static timing_file_ptr timing_file([] {
        const char *path=getenv("BONSAI_MAILBOX_TIMING_CSV");
        FILE *file=path ? fopen(path,"w") : nullptr;
        if(file) fputs("graph,request,dsp_us,dsp_cycles\n",file);
        return file;
    }(),&fclose);
    if(timing_file) {
        fprintf(timing_file.get(),"%u,%u,%u,%llu\n",mailbox_tag,mailbox_requests,rsp.usecs,
            (unsigned long long)(rsp.cycles_stop-rsp.cycles_start));
        fflush(timing_file.get());
    }
    return true;
#else
    (void)rsp;return false;
#endif
}
