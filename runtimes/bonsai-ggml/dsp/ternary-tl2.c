#include "tl2-prepare.h"
#include "bonsai-int16.h"

struct tl2_job {
#ifndef BONSAI_TL2_NATIVE
    worker_synctoken_t *sync;
#endif
    const uint8_t *weights;
    const HVX_Vector *tables;
    const float *scales;
    float *out;
    uint32_t first, last, rows, blocks;
    unsigned packed_int16;
};

static inline HVX_Vector int_to_float(HVX_Vector v) {
    // The signed 128-term dot product fits in 15 bits.
    HVX_Vector biased=Q6_Vsf_equals_Vqf32(Q6_V_vor_VV(Q6_Vw_vasl_VwR(v,15),Q6_V_vsplat_R(142)));
    return Q6_V_vand_VV(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(biased,splat_float(1.0f/256.0f))),Q6_V_vsplat_R(-2));
}

static void make_tl2(HVX_Vector *tables, const int8_t *input, uint32_t cols) {
    const HVX_Vector coeff=*(const HVX_Vector *)tl2_coefficients;
    const HVX_Vector control=*(const HVX_Vector *)tl2_broadcast;
    for(unsigned offset=0;offset<cols;offset+=128) {
        HVX_Vector input_block=*(const HVX_UVector *)(input+offset);
        for(unsigned p=0;p<16;++p) {
            const HVX_Vector pairs=Q6_V_vdelta_VV(input_block,control);
            const HVX_VectorPair extended=Q6_Wh_vunpack_Vb(pairs);
            const HVX_Vector lo=Q6_Vw_vdmpy_VhVh_sat(Q6_V_lo_W(extended),coeff);
            const HVX_Vector hi=Q6_Vw_vdmpy_VhVh_sat(Q6_V_hi_W(extended),coeff);
            tables[offset/8+p]=Q6_Vh_vpack_VwVw_sat(hi,lo);
            input_block=Q6_V_vror_VR(input_block,8);
        }
    }
}

static void __attribute__((aligned(128))) compute_tl2(void *data) {
    struct tl2_job *j = data;
#ifndef BONSAI_TL2_NATIVE
    qurt_hvx_lock(QURT_HVX_MODE_128B);
#endif
    const HVX_Vector zero = Q6_V_vzero();
    const HVX_Vector mask = Q6_Vb_vsplat_R(15);
    const HVX_Vector one = Q6_Vh_vsplat_R(0x3c00);
    if (j->first < j->last) {
        const unsigned remaining=(j->last-j->first)*j->blocks;
        const unsigned count = remaining>4 ? 4 : remaining;
        Q6_l2fetch_AP((void *)(j->weights+(size_t)j->first*j->blocks*4352),Q6_P_combine_RR(128,Q6_R_combine_RlRl(128,count*34)));
    }
    for (uint32_t tile = j->first; tile < j->last; ++tile) {
        HVX_Vector total[4] = {zero,zero,zero,zero};
        for (unsigned q = 0; q < 4; ++q) total[q] = Q6_Vqf32_vadd_VsfVsf(zero,zero);
        for (uint32_t b = 0; b < j->blocks; ++b) {
            const uint8_t *weights = j->weights+((size_t)tile*j->blocks+b)*4352;
            const unsigned remaining = (j->last-tile)*j->blocks-b;
            if (remaining > 4 && (b%4)==0) {
                const unsigned count = remaining > 7 ? 4 : remaining-4;
                Q6_l2fetch_AP((void *)(weights+4*4352),Q6_P_combine_RR(128,Q6_R_combine_RlRl(128,count*34)));
            }
            HVX_Vector sum0a = zero, sum0b = zero, sum1a = zero, sum1b = zero;
            #pragma clang loop unroll(disable)
            for (uint32_t g = 0; g < 32; g += 2) {
                const HVX_Vector table=j->tables[b*16+(g>>1)];
                const HVX_Vector code0 = __builtin_nontemporal_load((const HVX_Vector *)(weights+g*128));
                const HVX_Vector code1 = __builtin_nontemporal_load((const HVX_Vector *)(weights+(g+1)*128));
                const HVX_Vector lo0 = Q6_V_vand_VV(code0,mask);
                const HVX_Vector hi0 = Q6_Vub_vlsr_VubR(code0,4);
                const HVX_VectorPair a0 = Q6_Wh_vlut16_VbVhR_nomatch(lo0,table,0);
                const HVX_VectorPair c0 = Q6_Wh_vlut16_VbVhR_nomatch(hi0,table,2);
                sum0a = Q6_Vh_vadd_VhVh(sum0a,Q6_Vh_vadd_VhVh(Q6_V_lo_W(a0),Q6_V_lo_W(c0)));
                sum1a = Q6_Vh_vadd_VhVh(sum1a,Q6_Vh_vadd_VhVh(Q6_V_hi_W(a0),Q6_V_hi_W(c0)));

                const HVX_Vector lo1 = Q6_V_vand_VV(code1,mask);
                const HVX_Vector hi1 = Q6_Vub_vlsr_VubR(code1,4);
                const HVX_VectorPair a1 = Q6_Wh_vlut16_VbVhR_nomatch(lo1,table,1);
                const HVX_VectorPair c1 = Q6_Wh_vlut16_VbVhR_nomatch(hi1,table,3);
                sum0b = Q6_Vh_vadd_VhVh(sum0b,Q6_Vh_vadd_VhVh(Q6_V_lo_W(a1),Q6_V_lo_W(c1)));
                sum1b = Q6_Vh_vadd_VhVh(sum1b,Q6_Vh_vadd_VhVh(Q6_V_hi_W(a1),Q6_V_hi_W(c1)));
            }
            const HVX_Vector sum0 = Q6_Vh_vadd_VhVh(sum0a,sum0b);
            const HVX_Vector sum1 = Q6_Vh_vadd_VhVh(sum1a,sum1b);
            HVX_Vector ints[4];
            if (j->packed_int16) {
                const HVX_VectorPair f0 = bonsai_int16_float_pair(sum0), f1 = bonsai_int16_float_pair(sum1);
                ints[0] = Q6_V_lo_W(f0); ints[1] = Q6_V_hi_W(f0);
                ints[2] = Q6_V_lo_W(f1); ints[3] = Q6_V_hi_W(f1);
            } else {
                const HVX_VectorPair i0 = Q6_Ww_vunpack_Vh(sum0), i1 = Q6_Ww_vunpack_Vh(sum1);
                ints[0] = int_to_float(Q6_V_lo_W(i0)); ints[1] = int_to_float(Q6_V_hi_W(i0));
                ints[2] = int_to_float(Q6_V_lo_W(i1)); ints[3] = int_to_float(Q6_V_hi_W(i1));
            }
            HVX_VectorPair s0 = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(__builtin_nontemporal_load((const HVX_Vector *)(weights+4096))),one);
            HVX_VectorPair s1 = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(__builtin_nontemporal_load((const HVX_Vector *)(weights+4224))),one);
            HVX_Vector scales[4] = {Q6_V_lo_W(s0),Q6_V_hi_W(s0),Q6_V_lo_W(s1),Q6_V_hi_W(s1)};
            HVX_Vector activation_scale = splat_float(j->scales[b]);
            #pragma unroll
            for (unsigned q = 0; q < 4; ++q) {
                HVX_Vector d = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(scales[q]),activation_scale));
                HVX_Vector product = Q6_Vqf32_vmpy_VsfVsf(ints[q],d);
                total[q] = Q6_Vqf32_vadd_Vqf32Vqf32(total[q],product);
            }
        }
        for (unsigned q = 0; q < 4; ++q) {
            uint32_t r = tile*128+q*32;
            if (r >= j->rows) break;
            HVX_Vector v = Q6_Vsf_equals_Vqf32(total[q]);
            if (r+32 <= j->rows) *(HVX_UVector *)(j->out+r) = v;
            else {
                float tail[32] __attribute__((aligned(128)));
                *(HVX_Vector *)tail = v;
                memcpy(j->out+r,tail,(j->rows-r)*4);
            }
        }
    }
#ifndef BONSAI_TL2_NATIVE
    qurt_hvx_unlock();
    worker_pool_synctoken_jobdone(j->sync);
#endif
}

#ifndef BONSAI_TL2_NATIVE
AEEResult bonsai_htp_matmul_tl2(remote_handle64 handle,const uint8 *weights,int weightsLen,
    const int8 *input,int inputLen,const float *scales,int scalesLen,float *output,int outputLen,
    uint32 rows,uint32 cols,uint32 batch) {
    struct context *ctx = (struct context *)(uintptr_t)handle;
    const uint32_t tiles = (rows+127)/128, blocks = cols/128;
    if (!ctx || !rows || !cols || !batch || cols%128 || cols > 8192 ||
        (uint64_t)tiles*blocks*4352 > (uint32_t)weightsLen || (uint64_t)cols*batch > (uint32_t)inputLen ||
        (uint64_t)blocks*batch > (uint32_t)scalesLen || (uint64_t)rows*batch > (uint32_t)outputLen) return AEE_EBADPARM;
    const uint64_t start = HAP_perf_get_time_us();
    const uint64_t cycles = HAP_perf_get_pcycles();
    if (!ctx->vtcm) ctx->vtcm = HAP_request_VTCM(1024*1024,1);
    HVX_Vector *tables = ctx->vtcm;
    if (!tables) return AEE_ENOMEMORY;
    for (uint32_t t = 0; t < batch; ++t) {
        uint64_t prep = HAP_perf_get_time_us();
        qurt_hvx_lock(QURT_HVX_MODE_128B);
        make_tl2(tables,input+(size_t)t*cols,cols);
        qurt_hvx_unlock();
        uint64_t ready = HAP_perf_get_time_us();
        ctx->prepare_us += ready-prep;
        worker_synctoken_t sync;
        const unsigned threads = 2;
        worker_pool_synctoken_init(&sync,threads);
        struct tl2_job jobs[4];
        for (unsigned i = 0; i < threads; ++i) {
            jobs[i] = (struct tl2_job){&sync,weights,tables,scales+(size_t)t*blocks,output+(size_t)t*rows,tiles*i/threads,tiles*(i+1)/threads,rows,blocks};
            worker_pool_job_t job = {compute_tl2,&jobs[i]};
            if (worker_pool_submit(ctx->pool,job)) compute_tl2(&jobs[i]);
        }
        worker_pool_synctoken_wait(&sync);
        ctx->compute_us += HAP_perf_get_time_us()-ready;
    }
    ++ctx->calls; ctx->usecs += HAP_perf_get_time_us()-start;
    ctx->cycles += HAP_perf_get_pcycles()-cycles;
    return AEE_SUCCESS;
}
#endif
