#include <math.h>
#include <stdint.h>
#include <string.h>
#include <hexagon_protos.h>
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#include <HAP_perf.h>
#include "htp-ctx.h"
#include "work-queue.h"
#include "bonsai-scale-cache.h"
static inline HVX_Vector splat_float(float f) { int bits; memcpy(&bits,&f,4); return Q6_V_vsplat_R(bits); }
#define BONSAI_TL2_NATIVE 1
#include "ternary-tl2.c"
#include "ternary-b5.c"
#include "ternary-b5-pair.c"
#include "b5-dma.h"

static void native_tl2_worker(unsigned int n,unsigned int i,void *data) {
    struct tl2_job job = *(struct tl2_job *)data;
    const unsigned tiles = (job.rows+127)/128;
    job.first = tiles*i/n; job.last = tiles*(i+1)/n;
    compute_tl2(&job);
}

static void native_b5_worker(unsigned int n,unsigned int i,void *data) {
    struct tl2_job job=*(struct tl2_job *)data;
    const unsigned tiles=(job.rows+127)/128;
    job.first=tiles*i/n;job.last=tiles*(i+1)/n;
    compute_b5(&job);
}

static void native_b5_nontemporal_worker(unsigned int n,unsigned int i,void *data) {
    struct tl2_job job=*(struct tl2_job *)data;
    const unsigned tiles=(job.rows+127)/128;
    job.first=tiles*i/n;job.last=tiles*(i+1)/n;
    compute_b5_nontemporal(&job);
}

static void native_b5_stream_worker(unsigned int n,unsigned int i,void *data) {
    struct tl2_job job=*(struct tl2_job *)data;
    const unsigned tiles=(job.rows+127)/128;
    job.first=tiles*i/n;job.last=tiles*(i+1)/n;
    compute_b5_stream(&job);
}

static void native_b5_stream8_worker(unsigned int n,unsigned int i,void *data) {
    struct tl2_job job=*(struct tl2_job *)data;
    const unsigned tiles=(job.rows+127)/128;
    job.first=tiles*i/n;job.last=tiles*(i+1)/n;compute_b5_stream8(&job);
}

static void native_b5_striped_worker(unsigned int n,unsigned int i,void *data) {
    struct tl2_job job=*(struct tl2_job *)data;
    job.first=i;job.last=(job.rows+127)/128;
    compute_b5_striped_stream(&job);
    (void)n;
}

#include "native-q8-quantize.h"

struct tl2_prepare {
    const float *x;
    int8_t *q;
    float *scales;
    HVX_Vector *tables;
    unsigned cols;
    bool b5;
    bool selective;
};

static inline void b5_choose_dma_plan(
    size_t avail_vtcm, size_t tile_bytes, unsigned n_threads, unsigned rows,
    unsigned *out_slots, unsigned *out_tiles
) {
    *out_slots = 0u;
    *out_tiles = 0u;
    if (!tile_bytes || !n_threads || (tile_bytes & 127u)) return;
    const unsigned tiles = (rows + 127u) / 128u;
    const unsigned tiles_per_thr = (tiles + n_threads - 1u) / n_threads;
    if (tiles_per_thr < 4u) return;
    const unsigned target = (tile_bytes >= 114688u) ? 1u : (tiles_per_thr <= 4u ? 1u : 2u);
    const size_t max2 = avail_vtcm / ((size_t)2u * n_threads * tile_bytes);
    if (max2 >= 1u) {
        *out_slots = 2u;
        *out_tiles = (max2 < target) ? (unsigned)max2 : target;
    }
}

static void prepare_tl2(unsigned nth,unsigned ith,void *data) {
    struct tl2_prepare *p=data;
    const unsigned groups=p->cols/256,first=groups*ith/nth,last=groups*(ith+1)/nth;
    quantize_q8k(p->x+first*256,p->q+first*256,p->scales+first*2,(last-first)*256,p->selective);
    if(p->b5) make_b5(p->tables+first*52,p->q+first*256,(last-first)*256);
    else make_tl2(p->tables+first*32,p->q+first*256,(last-first)*256);
}

int op_bonsai_tl2(struct htp_ops_context *octx) {
    const struct htp_tensor *w=octx->src[0],*x=octx->src[1],*out=octx->dst;
    const unsigned cols=w->ne[0],rows=out->ne[0],batch=x->ne[1],blocks=cols/128;
    if(!rows || rows>w->ne[1]) return HTP_STATUS_NO_SUPPORT;
    const bool b5=bonsai_use_b5(rows);
    const size_t lut_bytes=(size_t)blocks*(b5?26:16)*128;
    const size_t need=lut_bytes+cols+128+blocks*4;
    if (octx->ctx->vtcm_size<need || cols%256) return HTP_STATUS_VTCM_TOO_SMALL;
    HVX_Vector *tables=(HVX_Vector *)octx->ctx->vtcm_base;
    int8_t *q=(int8_t *)tables+lut_bytes;
    float *scales=(float *)((uint8_t *)q+cols+128);
    const size_t scale_stride=(blocks+31u)&~(size_t)31;
    float *cached_scales=bonsai_cached_scales(octx->ctx,2*scale_stride);
    if(cached_scales) scales=cached_scales;
    const unsigned format=(unsigned)b5 | (cached_scales ? 256u : 0u);
    const bool reuse=batch==1 && octx->ctx->tl2_format==format && octx->ctx->tl2_input==(uintptr_t)x->data &&
        octx->ctx->tl2_cols==cols;
    unsigned prep_us=0,compute_us=0;
    const size_t stride=(need+127)&~(size_t)127;
    // Use paired columns only for aligned output rows/strides; tail layouts use
    // the original single-column path, avoiding padded-row overlap.
    const bool pair=b5 && batch>1 && octx->kernel_params[1] &&
        !(((uintptr_t)out->data|out->nb[1])&127) && 2*stride<=octx->ctx->vtcm_size;
    for (unsigned t=0;t<batch;) {
        const float *input=(const float *)((uintptr_t)x->data+(size_t)t*x->nb[1]);
        uint64_t start=octx->ctx->profiler ? HAP_perf_get_time_us() : 0;
        if (!reuse) {
            struct tl2_prepare prep={input,q,scales,tables,cols,b5,(octx->ctx->tuning_flags&BONSAI_Q8_LANE_REPAIR)!=0};
            worker_pool_run_func(octx->ctx->worker_pool,prepare_tl2,&prep,octx->n_threads);
        }
        uint64_t ready=octx->ctx->profiler ? HAP_perf_get_time_us() : 0;
        prep_us+=ready-start;
        struct tl2_job job={0};
        job.weights=(const uint8_t *)(uintptr_t)w->data; job.tables=tables; job.scales=scales;
        job.out=(float *)((uintptr_t)out->data+(size_t)t*out->nb[1]); job.rows=rows; job.blocks=blocks;
        job.packed_int16=(octx->ctx->tuning_flags&BONSAI_INT16_PACKED)!=0;
        if(pair && t+1<batch) {
            HVX_Vector *tables1=(HVX_Vector *)((uint8_t *)tables+stride);
            int8_t *q1=(int8_t *)tables1+lut_bytes;
            float *scales1=(float *)((uint8_t *)q1+cols+128);
            if(cached_scales) scales1=cached_scales+scale_stride;
            struct tl2_prepare prep1={(const float *)((uintptr_t)x->data+(size_t)(t+1)*x->nb[1]),q1,scales1,tables1,cols,true,(octx->ctx->tuning_flags&BONSAI_Q8_LANE_REPAIR)!=0};
            worker_pool_run_func(octx->ctx->worker_pool,prepare_tl2,&prep1,octx->n_threads);
            if(octx->ctx->profiler) {
                const uint64_t next_ready=HAP_perf_get_time_us();
                prep_us+=next_ready-ready;ready=next_ready;
            }
            struct b5_pair_job p={job,tables1,scales1,(float *)((uintptr_t)out->data+(size_t)(t+1)*out->nb[1])};
            worker_pool_run_func(octx->ctx->worker_pool,octx->kernel_params[2]==3?native_b5_pair_stream_worker:native_b5_pair_worker,&p,octx->n_threads);
            t+=2;
        } else {
            bool dma_done=false;
            if(b5 && batch==1 && (octx->ctx->tuning_flags&BONSAI_B5_DMA)) {
                const size_t dma_off=(need+127u)&~(size_t)127u;
                const size_t tile_bytes=(size_t)blocks*BONSAI_B5_TILE;
                const size_t avail_vtcm=octx->ctx->vtcm_size>dma_off ? (octx->ctx->vtcm_size-dma_off) : 0u;
                unsigned dma_slots=0u,dma_tiles=0u;
                b5_choose_dma_plan(avail_vtcm,tile_bytes,octx->n_threads,rows,&dma_slots,&dma_tiles);
                if(dma_slots>=2u && dma_tiles>=1u &&
                   (size_t)dma_tiles*tile_bytes<=(1u<<23) &&
                   !(((uintptr_t)w->data|((uintptr_t)octx->ctx->vtcm_base+dma_off))&127u)) {
                    struct b5_dma_job djob={0};
                    djob.weights=(const uint8_t *)(uintptr_t)w->data;
                    djob.tables=tables; djob.scales=scales;
                    djob.out=(float *)((uintptr_t)out->data+(size_t)t*out->nb[1]);
                    djob.vtcm_slots=octx->ctx->vtcm_base+dma_off;
                    djob.slot_bytes=(size_t)dma_tiles*tile_bytes;
                    djob.rows=rows; djob.blocks=blocks;
                    djob.dma_tiles=dma_tiles;
                    djob.n_slots=dma_slots;
                    djob.packed_int16=job.packed_int16;
                    worker_pool_run_func(octx->ctx->worker_pool,bonsai_b5_dma_worker,&djob,octx->n_threads);
                    if(!__atomic_load_n(&djob.error,__ATOMIC_ACQUIRE)) dma_done=true;
                }
            }
            if(!dma_done) {
                work_queue_func_t worker=b5?(octx->kernel_params[2]==3?((octx->ctx->tuning_flags&BONSAI_NT_PREFETCH8)?native_b5_stream8_worker:native_b5_stream_worker):octx->kernel_params[2]==1?native_b5_nontemporal_worker:native_b5_worker):native_tl2_worker;
                if(b5 && batch==1 && octx->n_threads==2 && octx->kernel_params[2]==3 && (octx->ctx->tuning_flags&BONSAI_B5_STRIPED)) worker=native_b5_striped_worker;
                worker_pool_run_func(octx->ctx->worker_pool,worker,&job,octx->n_threads);
            }
            ++t;
        }
        if(octx->ctx->profiler) compute_us+=HAP_perf_get_time_us()-ready;
    }
    octx->ctx->tl2_input=batch==1 ? (uintptr_t)x->data : 0;
    octx->ctx->tl2_bytes=batch==1 ? (size_t)cols*4u : 0u;
    octx->ctx->tl2_format=format;
    octx->ctx->tl2_cols=cols; octx->ctx->tl2_index=octx->ctx->debug_index;
    octx->ctx->tl2_op_preserves_vtcm=(batch==1);
    octx->kernel_params[30]=prep_us; octx->kernel_params[31]=compute_us;
    return HTP_STATUS_OK;
}

int op_bonsai_b5_argmax_add(struct htp_ops_context *octx) {
    if(octx->flags&HTP_OPFLAGS_SKIP_COMPUTE) return HTP_STATUS_OK;
    const struct htp_tensor *w=octx->src[0],*x=octx->src[1],*bias=octx->src[2];
    const unsigned cols=w->ne[0],rows=bias->ne[0],blocks=cols/128u;
    if(!rows || rows>w->ne[1] || !bonsai_use_b5(rows) || x->ne[1]!=1 || (cols%256u)) return HTP_STATUS_NO_SUPPORT;
    const size_t lut_bytes=(size_t)blocks*26u*128u;
    const size_t need=lut_bytes+cols+128u+blocks*4u;
    if(octx->ctx->vtcm_size<need) return HTP_STATUS_VTCM_TOO_SMALL;
    HVX_Vector *tables=(HVX_Vector *)octx->ctx->vtcm_base;
    int8_t *q=(int8_t *)tables+lut_bytes;
    float *scales=(float *)((uint8_t *)q+cols+128u);
    const size_t scale_stride=(blocks+31u)&~(size_t)31;
    float *cached_scales=bonsai_cached_scales(octx->ctx,2u*scale_stride);
    if(cached_scales) scales=cached_scales;
    const unsigned format=1u|(cached_scales ? 256u : 0u);
    const bool reuse=octx->ctx->tl2_format==format && octx->ctx->tl2_input==(uintptr_t)x->data &&
        octx->ctx->tl2_cols==cols;
    if(!reuse) {
        struct tl2_prepare prep={(const float *)(uintptr_t)x->data,q,scales,tables,cols,true,(octx->ctx->tuning_flags&BONSAI_Q8_LANE_REPAIR)!=0};
        worker_pool_run_func(octx->ctx->worker_pool,prepare_tl2,&prep,octx->n_threads);
    }
    octx->ctx->tl2_input=0;

    const size_t dma_off=(need+127u)&~(size_t)127u;
    const size_t tile_bytes=(size_t)blocks*BONSAI_B5_TILE;
    const size_t avail_per_slot=octx->ctx->vtcm_size>dma_off
        ? (((octx->ctx->vtcm_size-dma_off)/(2u*octx->n_threads))&~(size_t)127u) : 0u;
    const size_t max_tiles=tile_bytes ? (avail_per_slot/tile_bytes) : 0u;
    const unsigned dma_tiles=max_tiles>4u ? 4u : (unsigned)max_tiles;
    const bool use_dma=((octx->ctx->tuning_flags&BONSAI_B5_DMA) || rows>=32768u) && dma_tiles>=1u &&
        (size_t)dma_tiles*tile_bytes<=(1u<<23) && (tile_bytes&127u)==0 &&
        !(((uintptr_t)w->data|((uintptr_t)octx->ctx->vtcm_base+dma_off))&127u);

    struct b5_dma_job job={0};
    job.weights=(const uint8_t *)(uintptr_t)w->data;
    job.tables=tables; job.scales=scales;
    job.bias=(const float *)(uintptr_t)bias->data;
    job.vtcm_slots=octx->ctx->vtcm_base+dma_off;
    job.slot_bytes=use_dma ? ((size_t)dma_tiles*tile_bytes) : tile_bytes;
    job.rows=rows; job.blocks=blocks;
    job.dma_tiles=use_dma ? dma_tiles : 1u;
    job.n_slots=2u;
    job.packed_int16=(octx->ctx->tuning_flags&BONSAI_INT16_PACKED)!=0;

    bool done=false;
    if(use_dma) {
        worker_pool_run_func(octx->ctx->worker_pool,bonsai_b5_argmax_dma_worker,&job,octx->n_threads);
        if(!__atomic_load_n(&job.error,__ATOMIC_ACQUIRE)) done=true;
    }
    if(!done) {
        worker_pool_run_func(octx->ctx->worker_pool,bonsai_b5_argmax_stream_worker,&job,octx->n_threads);
    }

    uint32_t value=0u,index=rows;
    for(unsigned i=0;i<octx->n_threads;++i) {
        if(job.best[i]>value || (job.best[i]==value && job.index[i]<index)) {
            value=job.best[i]; index=job.index[i];
        }
    }
    if(index>=rows) index=0u;
    ((int32_t *)(uintptr_t)octx->dst->data)[0]=(int32_t)index;
    if(octx->dsts[1]) {
        uint32_t fbits=0x7fc00000u;
        if(value!=0u) fbits=(value&0x80000000u) ? (value&0x7fffffffu) : ~value;
        memcpy((void *)(uintptr_t)octx->dsts[1]->data,&fbits,4);
    }
    return HTP_STATUS_OK;
}
