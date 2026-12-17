#pragma once
#include <stdint.h>
#include <stddef.h>
#include <hexagon_types.h>
#include "htp-ctx.h"

struct b5_dma_job {
    const uint8_t *weights;
    const HVX_Vector *tables;
    const float *scales;
    float *out;
    const float *bias;
    uint8_t *vtcm_slots;
    size_t slot_bytes;
    uint32_t rows, blocks;
    unsigned dma_tiles;
    unsigned n_slots;
    unsigned packed_int16;
    volatile int error;
    uint32_t best[HTP_MAX_NTHREADS], index[HTP_MAX_NTHREADS];
};

void bonsai_b5_dma_worker(unsigned nth, unsigned ith, void *data);
void bonsai_b5_argmax_dma_worker(unsigned nth, unsigned ith, void *data);
void bonsai_b5_argmax_stream_worker(unsigned nth, unsigned ith, void *data);
