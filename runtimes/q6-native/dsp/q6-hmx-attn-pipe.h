#ifndef Q6_HMX_ATTN_PIPE_H
#define Q6_HMX_ATTN_PIPE_H

#include <stdint.h>
#include <stddef.h>
#include "q6-workers.h"

typedef struct {
    const uint8_t *a;
    const uint8_t *w;
    uint8_t *raw;
    const uint32_t *bias_b2;
    const uint32_t *bias_b3;
    const uint8_t *active_list;
    unsigned mode;            /* 1 = QK^T (MxD @ DxK), 2 = PV (MxK @ KxD) */
    unsigned n_active;
    unsigned n_kblk;
    unsigned d_blk;
    unsigned p_stride_blocks; /* 8 for BN=256 */
    size_t slot_bytes;
    volatile uint32_t panel_ready;
    volatile uint32_t panel_done;
    volatile uint32_t produced;
    volatile uint32_t consumed[2];
    volatile uint32_t stop;
    volatile uint32_t error;
    worker_synctoken_t producer_sync;
} q6_hmx_attn_pipe;

/* Compiled without -mhvx: runs on scalar_pool thread owning HMX lock. */
void q6_hmx_attn_producer(void *argument);

#endif
