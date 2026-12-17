#include "q6-engine.h"
#include "q6-runtime-profile.h"
#ifndef Q6_CPU_ONLY
#include "lfm_htp.h"
#include "q6-mailbox.h"
#include <remote.h>
#include <rpcmem.h>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#endif
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/resource.h>
#include <unistd.h>
static void check(int error,const char*what){if(error){char b[256];snprintf(b,sizeof(b),"%s failed: 0x%x",what,error);throw std::runtime_error(b);}}
#ifndef Q6_CPU_ONLY
/* Extract an already-representable half pattern while loading immutable
 * weight bytes. Reject a shard if any original scale cannot round-trip. */
static bool pack_scale_bits(uint32_t raw,uint16_t &half){
    unsigned magnitude=raw&0x7fffffffu, exponent=magnitude>>23, mantissa=magnitude&0x7fffffu;
    unsigned sign=(raw>>16)&0x8000u;
    if(!magnitude)half=(uint16_t)sign;
    else if(exponent>=113 && exponent<=142)
        half=(uint16_t)(sign|((exponent-112u)<<10)|(mantissa>>13));
    else if(exponent>=103 && exponent<113)
        half=(uint16_t)(sign|((mantissa|0x800000u)>>(126u-exponent)));
    else return false;
    return q6_scale_f32_bits(half)==raw;
}

enum class q4_pack_result { packed, original, invalid };
static q4_pack_result pack_q4_tensor(uint8_t *dst,const uint8_t *source,const q6_tensor &t){
    const size_t blocks=(size_t)((t.rows+31u)/32u)*(t.cols/32u);
    if(blocks%2 || blocks*640!=t.data_bytes)return q4_pack_result::invalid;
    for(size_t block=0;block<blocks;block++){
        const uint8_t *src=source+block*640;
        uint8_t *codes=const_cast<uint8_t *>(q6_compact_codes(dst,block));
        uint16_t *half=const_cast<uint16_t *>(q6_compact_scale_bits(dst,block));
        memcpy(codes,src,512);
        for(unsigned lane=0;lane<32;lane++){
            uint32_t original;memcpy(&original,src+512+4*lane,4);
            if(!pack_scale_bits(original,half[lane]))return q4_pack_result::invalid;
            // The fast panel shifts a normal binary16 exponent by 10. Preserve
            // the source tensor layout if the shift needs normalization or overflows.
            unsigned magnitude=half[lane]&0x7fffu;
            if(magnitude && (magnitude<0x0400u || magnitude>0x53ffu))
                return q4_pack_result::original;
        }
    }
    /* Verify the final stored representation against the read-only mmap.
     * This also catches a layout alias between neighboring groups. */
    for(size_t block=0;block<blocks;block++){
        const uint8_t *src=source+block*640;
        if(memcmp(q6_compact_codes(dst,block),src,512))return q4_pack_result::invalid;
        const uint16_t *half=q6_compact_scale_bits(dst,block);
        for(unsigned lane=0;lane<32;lane++){
            uint32_t original;memcpy(&original,src+512+4*lane,4);
            if(q6_scale_f32_bits(half[lane])!=original)return q4_pack_result::invalid;
        }
    }
    memset(dst+blocks*576,0,blocks*64);
    return q4_pack_result::packed;
}

struct weight_span {size_t begin,end;};

static std::vector<weight_span> model_weight_spans(const q6_header &h,const q6_tensor *ts){
    std::vector<weight_span> spans;
    spans.reserve(1u+2u*h.tensor_count);
    spans.push_back({0,512u+(size_t)h.tensor_count*sizeof(q6_tensor)});
    for(unsigned i=0;i<h.tensor_count;i++){
        const q6_tensor &t=ts[i];
        spans.push_back({t.offset,(size_t)t.offset+t.data_bytes});
        if(t.scale_bytes)spans.push_back({t.scale_offset,(size_t)t.scale_offset+t.scale_bytes});
    }
    std::sort(spans.begin(),spans.end(),[](weight_span a,weight_span b){return a.begin<b.begin;});
    return spans;
}

static bool shard_has_overlap(const std::vector<weight_span> &spans,size_t begin,size_t end){
    size_t covered=begin;
    for(const weight_span &span:spans){
        if(span.begin>=end)break;
        if(span.end<=begin)continue;
        if(std::max(begin,span.begin)<covered)return true;
        covered=std::min(end,span.end);
    }
    return false;
}

/* Only successfully verified spans have already been initialized. Copy
 * everything between them byte-for-byte, including partially packed tensors
 * returned as original, metadata, scales, and padding between tensors. */
static void copy_unpacked_bytes(uint8_t *dst,const uint8_t *model,size_t begin,size_t end,
                                const q6_tensor *ts,const std::vector<uint32_t> &packed_ids){
    std::vector<uint32_t> physical_order=packed_ids;
    std::sort(physical_order.begin(),physical_order.end(),
              [ts](uint32_t a,uint32_t b){return ts[a].offset<ts[b].offset;});
    size_t cursor=begin;
    for(uint32_t id:physical_order){
        const q6_tensor &t=ts[id];
        if(cursor<t.offset)memcpy(dst+(cursor-begin),model+cursor,t.offset-cursor);
        cursor=(size_t)t.offset+t.data_bytes;
    }
    if(cursor<end)memcpy(dst+(cursor-begin),model+cursor,end-cursor);
}
#endif
struct runtime{
    int fd=-1;void*mapped=MAP_FAILED;size_t bytes=0;const uint8_t*model=nullptr;bool npu=true;unsigned batch=128;
    unsigned compact_tensors=0,compact_fallback_shards=0;
    uint64_t compact_codes=0,compact_scale_lanes=0,compact_pack_us=0;
    q6_engine engine{};bool engine_ready=false,ggml=false;unsigned tuning=0,backend_flags=0,plan_tokens=0;uint32_t stats[84]{};
#ifndef Q6_CPU_ONLY
    remote_handle64 handle=0;
    struct shard{uint8_t*weights=nullptr;uint64_t address=0;size_t bytes=0;bool legacy=false;};
    std::vector<shard>shards;
    q6_mailbox*rpc_mailbox=nullptr;
    std::thread mailbox_thread;
    std::mutex mailbox_mutex;
    std::condition_variable mailbox_cv;
    bool mailbox_work_requested=false,mailbox_worker_exit=false,mailbox_rpc_active=false,mailbox_enabled=true;
    std::atomic<bool> mailbox_finished{false};
    std::atomic<int> mailbox_result{0};
    uint32_t mailbox_seq=0;
    static void mailbox_cache(void*address,size_t size,bool invalidate){
#if defined(__aarch64__)
        const uintptr_t first=(uintptr_t)address&~uintptr_t(63);
        for(uintptr_t p=first;p<(uintptr_t)address+size;p+=64){
            if(invalidate)__asm__ volatile("dc civac, %0"::"r"(p):"memory");
            else __asm__ volatile("dc cvac, %0"::"r"(p):"memory");
        }
        __asm__ volatile("dsb sy":::"memory");
#else
        (void)address;(void)size;(void)invalidate;
#endif
    }
    void mailbox_worker_start(){
        if(mailbox_thread.joinable())return;
        mailbox_thread=std::thread([this]{
            for(;;){
                std::unique_lock<std::mutex> lock(mailbox_mutex);
                mailbox_cv.wait(lock,[this]{return mailbox_work_requested||mailbox_worker_exit;});
                if(mailbox_worker_exit)break;
                mailbox_work_requested=false;
                q6_mailbox*memory=rpc_mailbox;
                lock.unlock();
                int result=lfm_htp_decode_mailbox(handle,(uint8_t*)memory,Q6_MAILBOX_BYTES);
                mailbox_result.store(result,std::memory_order_relaxed);
                mailbox_finished.store(true,std::memory_order_release);
            }
        });
    }
    void mailbox_worker_join(){
        if(!mailbox_thread.joinable())return;
        {std::lock_guard<std::mutex> lock(mailbox_mutex);mailbox_worker_exit=true;}
        mailbox_cv.notify_one();
        mailbox_thread.join();
    }
    void mailbox_stop(){
        if(!mailbox_rpc_active)return;
        if(!mailbox_finished.load(std::memory_order_acquire)){
            rpc_mailbox->command=Q6_MAILBOX_CMD_STOP;
            mailbox_cache(rpc_mailbox,128,false);
            __atomic_store_n(&rpc_mailbox->request_seq,++mailbox_seq,__ATOMIC_RELEASE);
            mailbox_cache(rpc_mailbox,128,false);
            auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(5);
            while(!mailbox_finished.load(std::memory_order_acquire)){
                if(std::chrono::steady_clock::now()>deadline)throw std::runtime_error("decode_mailbox stop timeout");
                std::this_thread::sleep_for(std::chrono::microseconds(50));
            }
        }
        mailbox_rpc_active=false;
    }
    bool mailbox_step(uint32_t id,bool want_logits){
#if defined(__aarch64__)
        if(!mailbox_enabled||!npu||plan_tokens)return false;
        if(mailbox_rpc_active&&mailbox_finished.load(std::memory_order_acquire))mailbox_stop();
        if(!mailbox_rpc_active){
            if(!rpc_mailbox){
                uint64_t ctr=0;__asm__ volatile("mrs %0, ctr_el0":"=r"(ctr));
                if((4u<<((ctr>>16)&15))!=64){mailbox_enabled=false;return false;}
                rpc_mailbox=(q6_mailbox*)rpcmem_alloc(25,1,Q6_MAILBOX_BYTES);
                if(!rpc_mailbox){mailbox_enabled=false;return false;}
            }
            memset(rpc_mailbox,0,Q6_MAILBOX_BYTES);
            rpc_mailbox->magic=Q6_MAILBOX_MAGIC;rpc_mailbox->command=Q6_MAILBOX_CMD_NONE;
            mailbox_cache(rpc_mailbox,Q6_MAILBOX_BYTES,false);
            mailbox_seq=0;mailbox_finished.store(false,std::memory_order_release);mailbox_result.store(0,std::memory_order_relaxed);
            mailbox_worker_start();
            {std::lock_guard<std::mutex> lock(mailbox_mutex);mailbox_work_requested=true;mailbox_rpc_active=true;}
            mailbox_cv.notify_one();
            auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(2);
            for(;;){
                mailbox_cache(&rpc_mailbox->running,128,true);
                if(rpc_mailbox->running)break;
                if(mailbox_finished.load(std::memory_order_acquire)){mailbox_stop();return false;}
                if(std::chrono::steady_clock::now()>deadline){mailbox_stop();return false;}
                std::this_thread::sleep_for(std::chrono::microseconds(50));
            }
        }
        const uint32_t seq=++mailbox_seq;
        rpc_mailbox->command=Q6_MAILBOX_CMD_STEP;rpc_mailbox->token=id;rpc_mailbox->want_logits=want_logits?1u:0u;
        __atomic_store_n(&rpc_mailbox->request_seq,seq,__ATOMIC_RELEASE);
        mailbox_cache(rpc_mailbox,128,false);
        auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(30);
        for(;;){
            mailbox_cache(&rpc_mailbox->running,128,true);
            if(rpc_mailbox->complete_seq==seq)break;
            if(mailbox_finished.load(std::memory_order_acquire)){
                mailbox_cache(&rpc_mailbox->running,128,true);
                if(rpc_mailbox->complete_seq==seq)break;
                if(rpc_mailbox->started_seq!=seq){mailbox_stop();return false;}
                throw std::runtime_error("decode_mailbox exited after claiming token");
            }
            if(std::chrono::steady_clock::now()>deadline)throw std::runtime_error("decode_mailbox request timeout");
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
        if(rpc_mailbox->api_status)check(rpc_mailbox->api_status,"decode_mailbox step");
        mailbox_cache(rpc_mailbox->stats,sizeof(rpc_mailbox->stats),true);
        memcpy(stats,rpc_mailbox->stats,sizeof(stats));
        return true;
#else
        (void)id;(void)want_logits;return false;
#endif
    }
#else
    void mailbox_stop(){}
#endif
    void init(const std::string&path,unsigned context,unsigned max_batch,bool use_npu,bool quant,bool hmx,bool kv_f16,bool use_ggml){
        auto load_start=std::chrono::steady_clock::now();
        ggml=use_ggml;tuning=Q6_RUNTIME_TUNING_BASE|(hmx?0:1)|(kv_f16?2:0)|(ggml?4:0);
#ifndef Q6_CPU_ONLY
        if(const char*mv=std::getenv("Q6_MAILBOX"))if(std::string(mv)=="0")mailbox_enabled=false;
#endif
        npu=use_npu;batch=max_batch;fd=open(path.c_str(),O_RDONLY);if(fd<0)throw std::runtime_error("open model");struct stat st{};if(fstat(fd,&st)||st.st_size<512||st.st_size>INT32_MAX)throw std::runtime_error("model size");bytes=st.st_size;
        mapped=mmap(nullptr,bytes,PROT_READ,MAP_PRIVATE,fd,0);if(mapped==MAP_FAILED)throw std::runtime_error("model mmap");model=(const uint8_t*)mapped;check(q6_validate(model,bytes),"model validation");
        if(npu){
#ifndef Q6_CPU_ONLY
            remote_rpc_control_unsigned_module uns={3,1};check(remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE,&uns,sizeof(uns)),"unsigned CDSP");
            int open_rc=0;
            for(int attempt=0;attempt<4;++attempt){
                open_rc=lfm_htp_open(lfm_htp_URI "&_dom=cdsp",&handle);
                if(open_rc==0)break;
                if((unsigned)open_rc==0xffffffffu && attempt<3){
                    std::this_thread::sleep_for(std::chrono::milliseconds(600*(attempt+1)));
                    continue;
                }
                break;
            }
            if(open_rc){
                if((unsigned)open_rc==0xffffffffu){
                    fprintf(stderr,"Hint: cDSP FastRPC session open returned 0xffffffff (GLINK channel timeout or busy PD). Run './bonsai --reset-cdsp' to hot-restart the cDSP without rebooting.\n");
                }
                check(open_rc,"open CDSP");
            }
            const auto*h=(const q6_header*)model;const auto*ts=q6_tensors(model);
            check(lfm_htp_configure(handle,model,512+h->tensor_count*128,context,batch,tuning),"configure DSP");
            std::vector<size_t>cuts{0};const size_t limit=256u*1024*1024,hard_limit=512u*1024*1024;
            for(unsigned i=0;i<h->tensor_count;i++){size_t end=ts[i].scale_bytes?ts[i].scale_offset+ts[i].scale_bytes:ts[i].offset+ts[i].data_bytes;if(end-cuts.back()>limit){if(ts[i].offset>cuts.back())cuts.push_back(ts[i].offset);if(end-cuts.back()>hard_limit)throw std::runtime_error("tensor exceeds mapping limit");}}
            cuts.push_back(bytes);shards.reserve(cuts.size()-1);
            const auto spans=model_weight_spans(*h,ts);
            for(size_t i=0;i+1<cuts.size();i++){
                shards.emplace_back();auto&s=shards.back();s.bytes=cuts[i+1]-cuts[i];s.weights=(uint8_t*)rpcmem_alloc(25,1,s.bytes);if(!s.weights)throw std::runtime_error("DMA shard allocation");
                std::vector<uint32_t> compact_ids;
                const bool overlap=shard_has_overlap(spans,cuts[i],cuts[i+1]);
                auto pack_start=std::chrono::steady_clock::now();
                for(unsigned id=0;id<h->tensor_count;id++){
                    const q6_tensor &t=ts[id];
                    /* Above 4K context, restrict compact Q4 pairing to the 24 large 2048x7680
                     * FFN-down projections so the 32-bit cDSP user PD preserves contiguous virtual
                     * address headroom for long-context KV mirrors and the 250 MiB 6-bit LM-head cache. */
                    if(context>4096u && !(t.rows==2048u && t.cols==7680u))continue;
                    if(t.type!=4 || t.group!=32 || !t.reserved[4] || t.cols%64 ||
                       t.offset<cuts[i] || (uint64_t)t.offset+t.data_bytes>cuts[i+1])continue;
                    if(overlap){compact_fallback_shards++;break;}
                    uint8_t *dst=s.weights+(t.offset-cuts[i]);
                    q4_pack_result packed=pack_q4_tensor(dst,model+t.offset,t);
                    if(packed==q4_pack_result::original)continue;
                    if(packed==q4_pack_result::invalid){
                        // An empty list recreates the full unpublished shard from the read-only map.
                        compact_ids.clear();compact_fallback_shards++;break;
                    }
                    compact_ids.push_back(id);
                }
                compact_pack_us+=std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now()-pack_start).count();
                copy_unpacked_bytes(s.weights,model,cuts[i],cuts[i+1],ts,compact_ids);
                check(fastrpc_mmap(3,rpcmem_to_fd(s.weights),s.weights,0,s.bytes,FASTRPC_MAP_FD),"map weight FD");s.address=1;
                check(lfm_htp_map_weights(handle,rpcmem_to_fd(s.weights),cuts[i],s.bytes),"DSP map weight shard");
                if(!compact_ids.empty()){
                    check(lfm_htp_mark_compact_q4_normal(handle,compact_ids.data(),(int)compact_ids.size()),"DSP bounded compact Q4 metadata");
                    compact_tensors+=(unsigned)compact_ids.size();
                    for(unsigned id:compact_ids){
                        compact_codes+=(uint64_t)ts[id].rows*ts[id].cols;
                        compact_scale_lanes+=(uint64_t)ts[id].data_bytes/640u*32u;
                    }
                }
                fprintf(stderr,"Weight shard %zu: %zu bytes mapped\n",i,s.bytes);
            }
            madvise(mapped,bytes,MADV_DONTNEED);backend_flags=Q6_RUNTIME_BACKEND_DEFAULT;check(lfm_htp_backend_options(handle,backend_flags),"default backend profile");check(lfm_htp_info(handle,stats,84),"DSP info");
#else
            throw std::runtime_error("CPU reference build requires --backend cpu");
#endif
        }else{check(q6_engine_init(&engine,model,bytes,context,batch,q6_reference_backend((quant?1:0)|(kv_f16?2:0)|(ggml?4:0)),nullptr,0),"reference init");engine_ready=true;}
        const auto*h=(const q6_header*)model;
        printf("{\"ready\":true,\"runtime_version\":\"%s\",\"backend_options\":%u,\"backend\":\"%s\",\"format\":\"Q6M1\",\"context\":%u,\"batch\":%u,\"vocab\":%u,\"eos\":%u,\"vtcm_bytes\":%u,\"vtcm_working_bytes\":%u,\"weight_bytes\":%zu,\"numerics\":\"%s\",\"kv_precision\":\"%s\",\"kv_storage\":\"f32\",\"tuning\":%u,\"decode_batch_max\":%u,\"prefill_max_batch\":%u,\"compact_q4_tensors\":%u,\"compact_fallback_shards\":%u,\"compact_verified_codes\":%llu,\"compact_verified_scale_lanes\":%llu,\"compact_original_bytes\":%llu,\"compact_payload_bytes\":%llu,\"compact_pack_verify_us\":%llu,\"load_ready_us\":%lld}\n",Q6_RUNTIME_VERSION,backend_flags,npu?"hexagon":"cpu-reference",context,batch,h->vocab,h->eos,stats[3],stats[13],bytes,ggml?"ggml":"native",kv_f16?"f16":"f32",tuning,npu?32:0,batch,compact_tensors,compact_fallback_shards,(unsigned long long)compact_codes,(unsigned long long)compact_scale_lanes,(unsigned long long)(compact_scale_lanes*20),(unsigned long long)(compact_scale_lanes*18),(unsigned long long)compact_pack_us,(long long)std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now()-load_start).count());fflush(stdout);
    }
    ~runtime(){
#ifndef Q6_CPU_ONLY
        mailbox_stop();mailbox_worker_join();
        if(rpc_mailbox){rpcmem_free(rpc_mailbox);rpc_mailbox=nullptr;}
        if(handle)lfm_htp_close(handle);
        for(auto&s:shards){if(s.address)fastrpc_munmap(3,rpcmem_to_fd(s.weights),s.weights,s.bytes);if(s.weights)rpcmem_free(s.weights);}
#endif
        if(engine_ready)q6_engine_free(&engine);if(mapped!=MAP_FAILED)munmap(mapped,bytes);if(fd>=0)close(fd);
    }
    void reset(){
#ifndef Q6_CPU_ONLY
        if(npu){mailbox_stop();check(lfm_htp_reset(handle),"reset");}else
#endif
        q6_engine_reset(&engine);
        plan_tokens=0;puts("{\"reset\":true}");fflush(stdout);
    }
    void emit_record(size_t count,long long us,long long cpu_us,const char*extra=""){
        printf("{\"next_token\":%u,\"position\":%u,\"input_tokens\":%zu,\"wall_us\":%lld,\"host_cpu_us\":%lld,\"compute_us\":%llu,\"hvx_dots\":%llu,\"hmx_tiles\":%llu,\"matmul_us\":%u,\"quant_us\":%u,\"attention_us\":%u,\"hmx_packa_us\":%u,\"hmx_packw_us\":%u,\"hmx_core_us\":%u,\"hmx_scale_us\":%u,\"attention_qk_us\":%u,\"attention_softmax_us\":%u,\"attention_pv_us\":%u,\"pointwise_us\":%u,\"head_cache_bytes\":%u,\"head_cache_pack_us\":%u,\"key_mirror_bytes\":%u,\"key_mirror_pack_us\":%u,\"batch_scores_bytes\":%u,\"batch_kv_bytes\":%u,\"vtcm_working_bytes\":%u,\"clock_mhz\":%u,\"fullk_calls\":%u,\"fullk_fallbacks\":%u,\"fullk_cache_bytes\":%u,\"fullk_cache_peak_bytes\":%u,\"fullk_packs\":%u,\"fullk_wide_tiles\":%u,\"fullk_mixed_rows\":%u,\"fullk_peak_a_precision\":%u,\"input_prepare_us\":%u,\"fullk_raw_stores\":%u,\"tiled_attention_calls\":%u,\"tiled_attention_fallbacks\":%u,\"tiled_scores_bytes\":%u,\"tiled_key_positions\":%u,\"tiled_key_bytes\":%u,\"tiled_value_bytes\":%u,\"tiled_active_bytes\":%u,\"g32_pipeline_calls\":%u,\"g32_raw_bytes\":%u,\"g32_producer_wait_us\":%u,\"g32_consumer_wait_us\":%u,\"a16_calls\":%u,\"a16_fallbacks\":%u,\"a16_quant_values\":%u,\"a16_min_exponent\":%d,\"a16_max_exponent\":%d,\"a16_group_size\":%u,\"a16_group_exponent_span\":%u,\"a16_parallel_pack_calls\":%u,\"a16_radix256\":%u,\"a16_live_panels_bytes_peak\":%u,\"a16_raw_fifo_reserved_bytes\":%u,\"a16_stage_write_bytes\":%u,\"a16_plane_gap_bytes\":%u,\"a16_fast_rne\":%u,\"fast_softmax\":%u,\"fast_softmax_calls\":%u,\"g32_scale_panel\":%u,\"g32_scale_panel_calls\":%u,\"g32_scale_vtcm_bytes_peak\":%u,\"backend\":\"%s\"%s}\n",stats[1],stats[2],count,(long long)us,cpu_us,(unsigned long long)stats[4]+((uint64_t)stats[5]<<32),(unsigned long long)stats[6]+((uint64_t)stats[7]<<32),(unsigned long long)stats[8]+((uint64_t)stats[9]<<32),stats[10],stats[11],stats[12],stats[24],stats[25],stats[26],stats[27],stats[28],stats[29],stats[30],stats[31],stats[19],stats[23],stats[32],stats[33],stats[35],stats[36],stats[13],stats[16],stats[40],stats[41],stats[42],stats[43],stats[44],stats[48],stats[49],stats[50],stats[51],stats[52],stats[53],stats[54],stats[55],stats[56],stats[57],stats[58],stats[59],stats[60],stats[61],stats[62],stats[63],stats[64],stats[65],stats[66],(int)stats[67],(int)stats[68],stats[69],stats[70],stats[71],stats[72],stats[73],stats[74],stats[75],stats[76],stats[77],stats[78],stats[79],stats[80],stats[81],stats[82],npu?"hexagon":"cpu-reference",extra);fflush(stdout);
    }
    void step(const std::vector<uint32_t>&ids,bool logits){
        if(ids.empty()||ids.size()>batch)throw std::runtime_error("batch size");auto start=std::chrono::steady_clock::now();unsigned next=0;struct rusage before{},after{};getrusage(RUSAGE_SELF,&before);
        if(npu){
#ifndef Q6_CPU_ONLY
            if(ids.size()!=1||!mailbox_step(ids[0],logits)){
                mailbox_stop();
                check(lfm_htp_run(handle,ids.data(),ids.size(),logits,stats,84),"DSP forward");
            }
            if(stats[0]!=68||(!stats[6]&&!stats[7]&&!stats[8]&&!stats[9]))throw std::runtime_error("no v68 kernel evidence");next=stats[1];
#endif
        }else{check(q6_forward(&engine,ids.data(),ids.size(),logits,&next),"CPU reference");stats[2]=engine.position;}
        auto us=std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now()-start).count();getrusage(RUSAGE_SELF,&after);
        long long cpu_us=(after.ru_utime.tv_sec-before.ru_utime.tv_sec+after.ru_stime.tv_sec-before.ru_stime.tv_sec)*1000000ll+after.ru_utime.tv_usec-before.ru_utime.tv_usec+after.ru_stime.tv_usec-before.ru_stime.tv_usec;
        stats[1]=next;emit_record(ids.size(),us,cpu_us);
    }
    void plan_begin(const std::vector<uint32_t>&ids,bool logits){
#ifndef Q6_CPU_ONLY
        if(!npu||plan_tokens||ids.empty())throw std::runtime_error("Prefill plan arguments");
        mailbox_stop();
        auto start=std::chrono::steady_clock::now();struct rusage before{},after{};getrusage(RUSAGE_SELF,&before);
        check(lfm_htp_prefill_begin(handle,ids.data(),ids.size(),logits,stats,84),"DSP Prefill begin");plan_tokens=ids.size();
        auto us=std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now()-start).count();getrusage(RUSAGE_SELF,&after);
        long long cpu_us=(after.ru_utime.tv_sec-before.ru_utime.tv_sec+after.ru_stime.tv_sec-before.ru_stime.tv_sec)*1000000ll+after.ru_utime.tv_usec-before.ru_utime.tv_usec+after.ru_stime.tv_usec-before.ru_stime.tv_usec;
        emit_record(0,us,cpu_us,",\"plan_started\":true,\"plan_done\":false");
#else
        throw std::runtime_error("Prefill plan requires Hexagon");
#endif
    }
    void plan_next(){
#ifndef Q6_CPU_ONLY
        if(!npu||!plan_tokens)throw std::runtime_error("No active Prefill plan");
        auto start=std::chrono::steady_clock::now();struct rusage before{},after{};getrusage(RUSAGE_SELF,&before);uint32_t progress[4]{};
        int rc=lfm_htp_prefill_next(handle,progress,4,stats,84);if(rc){float max_abs;memcpy(&max_abs,stats+46,4);fprintf(stderr,"DSP Prefill diagnostic: tensor %u, bad %u, max abs %.9g\n",stats[45],stats[47],max_abs);}check(rc,"DSP Prefill chunk");
        auto us=std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now()-start).count();getrusage(RUSAGE_SELF,&after);
        long long cpu_us=(after.ru_utime.tv_sec-before.ru_utime.tv_sec+after.ru_stime.tv_sec-before.ru_stime.tv_sec)*1000000ll+after.ru_utime.tv_usec-before.ru_utime.tv_usec+after.ru_stime.tv_usec-before.ru_stime.tv_usec;
        char extra[200];snprintf(extra,sizeof(extra),",\"plan_done\":%s,\"plan_phase\":%u,\"plan_layer\":%u,\"plan_offset\":%u",progress[0]?"true":"false",progress[1],progress[2],progress[3]);
        emit_record(progress[0]?plan_tokens:0,us,cpu_us,extra);if(progress[0])plan_tokens=0;
#else
        throw std::runtime_error("Prefill plan requires Hexagon");
#endif
    }
    void plan_score(unsigned offset,const std::string&prefix){
#ifndef Q6_CPU_ONLY
        if(!npu||!plan_tokens)throw std::runtime_error("No completed Prefill plan");
        const auto*h=(const q6_header*)model;std::vector<float>logits(h->vocab);
        auto start=std::chrono::steady_clock::now();struct rusage before{},after{};getrusage(RUSAGE_SELF,&before);
        check(lfm_htp_prefill_score(handle,offset,logits.data(),logits.size(),stats,84),"DSP Prefill score");
        {std::ofstream f(prefix+".logits.f32",std::ios::binary);f.write((const char*)logits.data(),logits.size()*4);if(!f)throw std::runtime_error("score file write");}
        auto us=std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now()-start).count();getrusage(RUSAGE_SELF,&after);
        long long cpu_us=(after.ru_utime.tv_sec-before.ru_utime.tv_sec+after.ru_stime.tv_sec-before.ru_stime.tv_sec)*1000000ll+after.ru_utime.tv_usec-before.ru_utime.tv_usec+after.ru_stime.tv_usec-before.ru_stime.tv_usec;
        char extra[120];snprintf(extra,sizeof(extra),",\"plan_score_saved\":true,\"scored_token_offset\":%u",offset);emit_record(0,us,cpu_us,extra);
#else
        throw std::runtime_error("Prefill score requires Hexagon");
#endif
    }
    void generate(unsigned first,unsigned limit){
#ifndef Q6_CPU_ONLY
        if(!npu||!limit||limit>32)throw std::runtime_error("generate requires Hexagon and limit 1..32");
        mailbox_stop();
        std::vector<uint32_t>tokens(limit);struct rusage before{},after{};getrusage(RUSAGE_SELF,&before);auto start=std::chrono::steady_clock::now();
        check(lfm_htp_generate(handle,first,limit,tokens.data(),tokens.size(),stats,84),"DSP greedy generation");
        auto us=std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now()-start).count();getrusage(RUSAGE_SELF,&after);
        if(stats[0]!=68||stats[20]>limit||(stats[20]&&!stats[6]&&!stats[7]))throw std::runtime_error("invalid DSP generation evidence");
        long long cpu_us=(after.ru_utime.tv_sec-before.ru_utime.tv_sec+after.ru_stime.tv_sec-before.ru_stime.tv_sec)*1000000ll+after.ru_utime.tv_usec-before.ru_utime.tv_usec+after.ru_stime.tv_usec-before.ru_stime.tv_usec;
        printf("{\"next_token\":%u,\"position\":%u,\"input_tokens\":%u,\"generated_ids\":[",stats[1],stats[2],stats[20]);
        for(unsigned i=0;i<stats[20];i++)printf("%s%u",i?",":"",tokens[i]);
        printf("],\"eos\":%s,\"context_full\":%s,\"wall_us\":%lld,\"host_cpu_us\":%lld,\"compute_us\":%llu,\"hvx_dots\":%llu,\"hmx_tiles\":%llu,\"matmul_us\":%u,\"quant_us\":%u,\"attention_us\":%u,\"hmx_packa_us\":%u,\"hmx_packw_us\":%u,\"hmx_core_us\":%u,\"hmx_scale_us\":%u,\"attention_qk_us\":%u,\"attention_softmax_us\":%u,\"attention_pv_us\":%u,\"pointwise_us\":%u,\"head_cache_bytes\":%u,\"head_cache_pack_us\":%u,\"key_mirror_bytes\":%u,\"key_mirror_pack_us\":%u,\"batch_scores_bytes\":%u,\"batch_kv_bytes\":%u,\"vtcm_working_bytes\":%u,\"clock_mhz\":%u,\"backend\":\"hexagon\"}\n",stats[21]?"true":"false",stats[22]?"true":"false",(long long)us,cpu_us,(unsigned long long)stats[4]+((uint64_t)stats[5]<<32),(unsigned long long)stats[6]+((uint64_t)stats[7]<<32),(unsigned long long)stats[8]+((uint64_t)stats[9]<<32),stats[10],stats[11],stats[12],stats[24],stats[25],stats[26],stats[27],stats[28],stats[29],stats[30],stats[31],stats[19],stats[23],stats[32],stats[33],stats[35],stats[36],stats[13],stats[16]);fflush(stdout);
#else
        throw std::runtime_error("generate requires Hexagon");
#endif
    }
    void dump(const std::string&prefix){const auto*h=(const q6_header*)model;std::vector<float>hidden(h->hidden),layers(h->layers*h->hidden),logits(h->vocab);
#ifndef Q6_CPU_ONLY
        if(npu){mailbox_stop();check(lfm_htp_snapshot(handle,hidden.data(),hidden.size(),layers.data(),layers.size(),logits.data(),logits.size()),"snapshot");}else
#endif
        {memcpy(hidden.data(),engine.norm,hidden.size()*4);memcpy(layers.data(),engine.layer_outputs,layers.size()*4);memcpy(logits.data(),engine.logits,logits.size()*4);}
        auto save=[&](const char*s,const std::vector<float>&v){std::ofstream f(prefix+s,std::ios::binary);f.write((const char*)v.data(),v.size()*4);if(!f)throw std::runtime_error("snapshot file write");};save(".hidden.f32",hidden);save(".layers.f32",layers);save(".logits.f32",logits);puts("{\"saved\":true}");fflush(stdout);
    }
    void kernel(unsigned id,unsigned n,unsigned mode){
#ifndef Q6_CPU_ONLY
        const auto*h=(const q6_header*)model;if(!npu||id>=h->tensor_count||!n||n>batch)throw std::runtime_error("kernel test arguments");const auto*t=q6_tensors(model)+id;if(t->type==0)throw std::runtime_error("matrix required");
        mailbox_stop();
        std::vector<float>x((size_t)n*t->cols),y((size_t)n*t->rows),sc((size_t)n*t->cols/32);std::vector<int8_t>q(x.size());
        for(unsigned token=0;token<n;token++){for(unsigned k=0;k<t->cols;k++)x[token*t->cols+k]=std::sin((k+token*13)*.071f)*(1+token*.03f);if(ggml)q6_quantize_ggml(x.data()+token*t->cols,q.data()+token*t->cols,sc.data()+token*t->cols/32,t->cols,t->group);else q6_quantize(x.data()+token*t->cols,q.data()+token*t->cols,sc.data()+token*t->cols/32,t->cols);}
        check(lfm_htp_matmul(handle,id,x.data(),x.size(),y.data(),y.size(),n,mode,stats,84),"kernel matmul");double max_abs=0,sum_err=0,sum_ref=0;unsigned count=0;
        auto hash=[](const void*p,size_t n){uint32_t h=2166136261u;for(size_t i=0;i<n;i++)h=(h^((const uint8_t*)p)[i])*16777619u;return h;};if((stats[17]||stats[18])&&(stats[17]!=hash(q.data(),q.size())||stats[18]!=hash(sc.data(),sc.size()*4)))fprintf(stderr,"Quant hashes: NPU %08x/%08x CPU %08x/%08x\n",stats[17],stats[18],hash(q.data(),q.size()),hash(sc.data(),sc.size()*4));
        for(unsigned token=0;token<n;token++)for(unsigned sample=0;sample<64;sample++){unsigned row=(uint64_t)sample*(t->rows-1)/63;double ref=0;
            for(unsigned k=0;k<t->cols;k+=t->group){int dot=0;for(unsigned j=0;j<t->group;j++)dot+=q6_code(model,t,row,k+j)*(int)q[token*t->cols+k+j];ref+=(double)dot*(q6_scale(model,t,row,k/t->group)*sc[token*t->cols/32+k/32]);}
            double err=y[token*t->rows+row]-ref;max_abs=std::max(max_abs,std::abs(err));sum_err+=err*err;sum_ref+=ref*ref;count++;
        }double rel=std::sqrt(sum_err/std::max(sum_ref,1e-30));bool pass=std::isfinite(rel)&&rel<.00003;
        printf("{\"kernel\":\"%s\",\"tensor_id\":%u,\"tokens\":%u,\"mode\":%u,\"samples\":%u,\"max_abs\":%.9g,\"relative_rms\":%.9g,\"pass\":%s,\"compute_us\":%u,\"hmx_tiles\":%u}\n",t->name,id,n,mode,count,max_abs,rel,pass?"true":"false",stats[4],stats[8]);fflush(stdout);if(!pass)throw std::runtime_error("kernel accuracy check failed");
#else
        throw std::runtime_error("kernel test requires Hexagon");
#endif
    }
    void bench(unsigned id,unsigned n,unsigned mode,unsigned passes,unsigned pattern=0){
#ifndef Q6_CPU_ONLY
        const auto*h=(const q6_header*)model;if(!npu||id>=h->tensor_count||!n||n>batch||mode>29||mode==8||pattern>1||!passes||passes>512)throw std::runtime_error("bench arguments");const auto*t=q6_tensors(model)+id;if(!t->type)throw std::runtime_error("matrix required");
        mailbox_stop();
        // Host creates test inputs only. All quantization and matrix work run
        // on DSP; this command never computes a CPU model reference.
        std::vector<float>x((size_t)n*t->cols),y((size_t)n*t->rows);uint64_t sums[32]{};unsigned cold_pack_us=0,cold_fullk_pack_us=0;
        for(size_t i=0;i<x.size();i++){float value=(int((i*13+7)%509)-254)/257.0f;x[i]=pattern?std::ldexp(value,int((i/32)%12)-6):value;}
        for(unsigned p=0;p<passes+1;p++){
            check(lfm_htp_matmul(handle,id,x.data(),x.size(),y.data(),y.size(),n,mode,stats,84),"bench matmul");
            if(!p){cold_pack_us=stats[23];cold_fullk_pack_us=stats[25];}
            if(p)for(unsigned k=0;k<32;k++)sums[k]+=stats[k];
        }
        uint32_t info[40]{};check(lfm_htp_info(handle,info,40),"bench cache info");
        uint64_t hash=14695981039346656037ull;for(size_t i=0;i<y.size()*4;i++)hash=(hash^((const uint8_t*)y.data())[i])*1099511628211ull;
        float diagnostic[2]{};memcpy(diagnostic,stats+45,8);
        printf("{\"bench\":true,\"tensor\":\"%s\",\"id\":%u,\"rows\":%u,\"cols\":%u,\"type\":%u,\"batch\":%u,\"mode\":%u,\"passes\":%u,\"tuning\":%u,\"output_fnv64\":\"%016llx\",\"compute_us\":%.3f,\"quant_us\":%.3f,\"hmx_packw_us\":%.3f,\"hmx_core_us\":%.3f,\"hmx_scale_us\":%.3f,\"clock_mhz\":%u,\"head_cache_bytes\":%u,\"head_cache_state\":%u,\"head_codes_verified\":%u,\"head_scales_verified\":%u,\"cold_pack_us\":%u,\"cold_fullk_pack_us\":%u,\"fullk_reference_bad\":%u,\"fullk_w13_rows\":%u,\"fullk_w16_rows\":%u,\"fullk_a22_rows\":%u,\"fullk_a24_rows\":%u,\"fullk_cache_bytes\":%u,\"fullk_verified_a\":%u,\"fullk_verified_w\":%u,\"hmx_packa_us\":%.3f,\"input_pattern\":%u,\"fullk_wide_tiles\":%u,\"fullk_mixed_rows\":%u,\"fullk_peak_a_precision\":%u,\"fullk_reference_relative_l2\":%.9g,\"fullk_reference_max_abs\":%.9g,\"fullk_raw_stores\":%u,\"g32_pipeline_calls\":%u,\"g32_raw_bytes\":%u,\"g32_producer_wait_us_last\":%u,\"g32_consumer_wait_us_last\":%u,\"a16_calls\":%u,\"a16_fallbacks\":%u,\"a16_quant_values\":%u,\"a16_min_exponent\":%d,\"a16_max_exponent\":%d,\"a16_group_size\":%u,\"a16_group_exponent_span\":%u,\"a16_parallel_pack_calls\":%u,\"a16_radix256\":%u,\"a16_live_panels_bytes_peak\":%u,\"a16_raw_fifo_reserved_bytes\":%u,\"a16_stage_write_bytes\":%u,\"a16_plane_gap_bytes\":%u,\"a16_fast_rne\":%u,\"fast_softmax\":%u,\"fast_softmax_calls\":%u,\"g32_scale_panel\":%u,\"g32_scale_panel_calls\":%u,\"g32_scale_vtcm_bytes_peak\":%u}\n",t->name,id,t->rows,t->cols,t->type,n,mode,passes,tuning,(unsigned long long)hash,double(sums[4])/passes,double(sums[11])/passes,double(sums[25])/passes,double(sums[26])/passes,double(sums[27])/passes,stats[16],info[19],info[18],info[17],info[20],cold_pack_us,cold_fullk_pack_us,stats[35],stats[34],stats[32],stats[33],stats[36],stats[37],stats[38],stats[39],double(sums[24])/passes,pattern,stats[48],stats[49],stats[50],diagnostic[0],diagnostic[1],stats[52],stats[60],stats[61],stats[62],stats[63],stats[64],stats[65],stats[66],(int)stats[67],(int)stats[68],stats[69],stats[70],stats[71],stats[72],stats[73],stats[74],stats[75],stats[76],stats[77],stats[78],stats[79],stats[80],stats[81],stats[82]);fflush(stdout);
#else
        throw std::runtime_error("bench requires Hexagon");
#endif
    }
    void options(unsigned flags){
#ifndef Q6_CPU_ONLY
        if(!npu)throw std::runtime_error("options requires Hexagon");
        mailbox_stop();check(lfm_htp_backend_options(handle,flags),"backend options");backend_flags=flags;
        printf("{\"backend_options\":%u}\n",flags);fflush(stdout);
#else
        throw std::runtime_error("options requires Hexagon");
#endif
    }
    void tune(unsigned flags){
#ifndef Q6_CPU_ONLY
        if(!npu)throw std::runtime_error("tune requires Hexagon");mailbox_stop();check(lfm_htp_tune(handle,flags),"tune");ggml=flags&4;tuning=flags;printf("{\"tuning\":%u}\n",flags);fflush(stdout);
#else
        throw std::runtime_error("tune requires Hexagon");
#endif
    }
    void compact_info(){
#ifndef Q6_CPU_ONLY
        if(!npu)throw std::runtime_error("compactinfo requires Hexagon");
        mailbox_stop();uint32_t out[4]{};
        check(lfm_htp_compact_q4_info(handle,out,4),"DSP compact Q4 info");
        printf("{\"compactinfo\":true,\"active_tensors\":%u,\"payload_bytes\":%u,\"restored_tensors\":%u,\"compact_gemv_calls\":%u,\"compact_hmx_calls\":%u}\n",
               out[0],out[1],compact_tensors-out[0],out[2],out[3]);fflush(stdout);
#else
        throw std::runtime_error("compactinfo requires Hexagon");
#endif
    }
    void set_sampler(float temperature,uint32_t top_k,float top_p,float min_p,uint64_t seed,bool quiet=false){
#ifndef Q6_CPU_ONLY
        if(npu){
            mailbox_stop();
            check(lfm_htp_set_sampler(handle,temperature,top_k,top_p,min_p,seed),"set DSP sampler");
        }else
#endif
        check(q6_engine_set_sampler(&engine,temperature,top_k,top_p,min_p,seed),"set CPU sampler");
        if(!quiet){
            printf("{\"sampler\":true,\"temperature\":%.6g,\"top_k\":%u,\"top_p\":%.6g,\"min_p\":%.6g,\"seed\":%llu}\n",
                   temperature,top_k,top_p,min_p,(unsigned long long)seed);
            fflush(stdout);
        }
    }
};
int main(int argc,char**argv){try{
    std::string model,backend="hexagon",kv_type="f16",numerics="ggml";unsigned context=2048,batch=128;bool quant=true,hmx=true;
    float temperature=0.0f,top_p=1.0f,min_p=0.0f;uint32_t top_k=0;uint64_t seed=42;bool has_sampler_arg=false;
    for(int i=1;i<argc;i++){std::string arg=argv[i];auto value=[&](){if(++i>=argc)throw std::runtime_error("missing argument");return std::string(argv[i]);};
        if(arg=="--model")model=value();else if(arg=="--backend")backend=value();else if(arg=="--kv-type")kv_type=value();else if(arg=="--numerics")numerics=value();else if(arg=="--context")context=std::stoul(value());else if(arg=="--batch")batch=std::stoul(value());else if(arg=="--temperature"){temperature=std::stof(value());has_sampler_arg=true;}else if(arg=="--top-k"){top_k=(uint32_t)std::stoul(value());has_sampler_arg=true;}else if(arg=="--top-p"){top_p=std::stof(value());has_sampler_arg=true;}else if(arg=="--min-p"){min_p=std::stof(value());has_sampler_arg=true;}else if(arg=="--seed"){seed=std::stoull(value());has_sampler_arg=true;}else if(arg=="--float-activations")quant=false;else if(arg=="--no-hmx")hmx=false;else if(arg=="--help"){puts("lfm-run --model FILE [--context 2048] [--batch 128] [--backend hexagon|cpu] [--kv-type f32|f16] [--numerics native|ggml] [--temperature 0.0] [--top-k 0] [--top-p 1.0] [--min-p 0.0] [--seed 42]\nJSON-lines protocol: step TOKEN WANT_LOGITS; prefill WANT_LOGITS TOKEN...; generate FIRST LIMIT; sampler TEMP TOP_K TOP_P MIN_P SEED; reset; dump PREFIX; check TENSOR_ID BATCH MODE(0=auto,1=HVX); quit");return 0;}else throw std::runtime_error("unknown argument "+arg);
    }if(model.empty()||(backend!="hexagon"&&backend!="cpu")||(kv_type!="f32"&&kv_type!="f16")||(numerics!="native"&&numerics!="ggml"))throw std::runtime_error("model/backend/KV/numerics required");if(!quant&&backend!="cpu")throw std::runtime_error("float activations are reference-only");
    runtime r;r.init(model,context,batch,backend=="hexagon",quant,hmx,kv_type=="f16",numerics=="ggml");
    if(has_sampler_arg)r.set_sampler(temperature,top_k,top_p,min_p,seed,true);
    std::string line;while(std::getline(std::cin,line)){std::istringstream s(line);std::string op;s>>op;
        if(op=="quit")break;
        if(op=="reset")r.reset();
        else if(op=="sampler"){float temp_v,top_p_v,min_p_v;uint32_t top_k_v;uint64_t seed_v;if(!(s>>temp_v>>top_k_v>>top_p_v>>min_p_v>>seed_v))throw std::runtime_error("sampler syntax");r.set_sampler(temp_v,top_k_v,top_p_v,min_p_v,seed_v);}
        else if(op=="compactinfo")r.compact_info();
        else if(op=="options"){unsigned flags;if(!(s>>flags))throw std::runtime_error("options syntax");r.options(flags);}
        else if(op=="tune"){unsigned flags;if(!(s>>flags))throw std::runtime_error("tune syntax");r.tune(flags);}
        else if(op=="bench"){unsigned id,n,mode,passes;if(!(s>>id>>n>>mode>>passes))throw std::runtime_error("bench syntax");unsigned pattern=0;s>>pattern;r.bench(id,n,mode,passes,pattern);}
        else if(op=="step"){uint32_t id,w;if(!(s>>id>>w)||w>1)throw std::runtime_error("step syntax");r.step({id},w);}
        else if(op=="generate"){unsigned first,limit;if(!(s>>first>>limit))throw std::runtime_error("generate syntax");r.generate(first,limit);}
        else if(op=="plan_begin"){uint32_t w,id;if(!(s>>w)||w>1)throw std::runtime_error("plan_begin syntax");std::vector<uint32_t>ids;while(s>>id)ids.push_back(id);r.plan_begin(ids,w);}
        else if(op=="plan_next")r.plan_next();
        else if(op=="plan_score"){unsigned offset;std::string path;if(!(s>>offset>>path))throw std::runtime_error("plan_score syntax");r.plan_score(offset,path);}
        else if(op=="prefill"){uint32_t w,id;if(!(s>>w)||w>1)throw std::runtime_error("prefill syntax");std::vector<uint32_t>ids;while(s>>id)ids.push_back(id);r.step(ids,w);}
        else if(op=="dump"){std::string prefix;if(!(s>>prefix))throw std::runtime_error("dump syntax");r.dump(prefix);}
        else if(op=="check"){unsigned id,n,mode;if(!(s>>id>>n>>mode))throw std::runtime_error("check syntax");r.kernel(id,n,mode);}
        else throw std::runtime_error("unknown protocol command");
    }
    return 0;
}catch(const std::exception&e){fprintf(stderr,"lfm-run: %s\n",e.what());return 1;}}
