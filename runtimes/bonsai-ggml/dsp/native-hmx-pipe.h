#pragma once

#include <stdint.h>
#include <qurt.h>
#include <qurt_futex.h>

struct htp_context;

struct bonsai_hmx_pipe {
    const uint8_t *a;
    const uint8_t *w;
    uint8_t *raw;
    const uint32_t *bias_b2;
    const uint32_t *bias_b3;
    unsigned blocks;
    unsigned queries;
    unsigned oc_count;
    unsigned mode_64;
    unsigned lock_op;
    unsigned fa_mode;
    const uint8_t *active_list;
    unsigned n_active;
    unsigned n_kblk;
    unsigned d_blk;
    unsigned p_stride_blocks;
    size_t ticket_bytes;
    int error;
    uint32_t stop;
    _Alignas(128) uint32_t panel_ready;
    _Alignas(128) uint32_t panel_done;
    _Alignas(128) uint32_t produced;
    _Alignas(128) uint32_t consumed[2];
    qurt_thread_t thread;
    void *stack;
};

int bonsai_hmx_pipe_ensure(struct htp_context *ctx);
void bonsai_hmx_pipe_free(struct htp_context *ctx);
