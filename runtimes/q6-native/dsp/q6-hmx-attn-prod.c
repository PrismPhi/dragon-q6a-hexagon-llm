#include "q6-hmx-attn-pipe.h"
#include <qurt_hmx.h>
#include <hexagon_protos.h>
#include "hmx_v68_inline.h"


static inline void q6_hmx_attn_dump64(uint8_t *slot, const uint32_t *bias_b2, const uint32_t *bias_b3) {
    HEX_HMX_BIAS(bias_b2);
    HEX_HMX_RETAIN_UB(slot + 0u, 0);
    HEX_HMX_BIAS(bias_b3);
    HEX_HMX_RETAIN_UB(slot + 2048u, 0);
    HEX_HMX_SHL16();
    HEX_HMX_BIAS(bias_b2);
    HEX_HMX_RETAIN_UB(slot + 4096u, 0);
    HEX_HMX_BIAS(bias_b3);
    HEX_HMX_RETAIN_UB(slot + 6144u, 0);
    (void)*(volatile uint8_t *)(slot + 8191u);
}

void q6_hmx_attn_producer(void *argument) {
    q6_hmx_attn_pipe *p = (q6_hmx_attn_pipe *)argument;
    int error = qurt_hmx_try_lock();
    if (error) {
        __atomic_store_n(&p->error, (uint32_t)error, __ATOMIC_RELEASE);
        worker_pool_synctoken_jobdone(&p->producer_sync);
        return;
    }
    const uint32_t *bias_b2 = p->bias_b2;
    const uint32_t *bias_b3 = p->bias_b3;
    unsigned generation = 0;
    for (;;) {
        while (__atomic_load_n(&p->panel_ready, __ATOMIC_ACQUIRE) == generation &&
               !__atomic_load_n(&p->stop, __ATOMIC_ACQUIRE)) {
            asm volatile("pause(#64)");
        }
        if (__atomic_load_n(&p->stop, __ATOMIC_ACQUIRE)) break;
        generation = __atomic_load_n(&p->panel_ready, __ATOMIC_ACQUIRE);

        const unsigned n_active = p->n_active;
        const unsigned n_kblk = p->n_kblk;
        const unsigned d_blk = p->d_blk;
        const unsigned p_stride = p->p_stride_blocks;
        const unsigned mode = p->mode;

        for (unsigned ticket = 0; ticket < n_active; ticket++) {
            for (;;) {
                unsigned a = __atomic_load_n(&p->consumed[0], __ATOMIC_ACQUIRE);
                unsigned b = __atomic_load_n(&p->consumed[1], __ATOMIC_ACQUIRE);
                if (ticket - (a < b ? a : b) < 2u ||
                    __atomic_load_n(&p->stop, __ATOMIC_ACQUIRE) ||
                    __atomic_load_n(&p->error, __ATOMIC_ACQUIRE)) {
                    break;
                }
                asm volatile("pause(#64)");
            }
            if (__atomic_load_n(&p->stop, __ATOMIC_ACQUIRE) ||
                __atomic_load_n(&p->error, __ATOMIC_ACQUIRE)) {
                break;
            }
            unsigned qt = p->active_list[ticket];
            uint8_t *slot = p->raw + (ticket & 1u) * p->slot_bytes;

            if (mode == 1u) {
                const uint8_t *ap = p->a + (size_t)qt * d_blk * 2048u;
                const unsigned kbytes = d_blk * 2048u - 1u;
                for (unsigned b = 0; b < n_kblk; b++) {
                    const uint8_t *wp = p->w + (size_t)b * d_blk * 1024u;
                    uint8_t *out = slot + (size_t)b * 8192u;
                    HEX_HMX_CLRACC();
                    HEX_HMX_MPY_UB_B_DEEP(ap, wp, kbytes);
                    q6_hmx_attn_dump64(out, bias_b2, bias_b3);
                }
            } else {
                const uint8_t *ap = p->a + (size_t)qt * p_stride * 2048u;
                const unsigned kbytes = n_kblk * 2048u - 1u;
                for (unsigned dt = 0; dt < d_blk; dt++) {
                    const uint8_t *wp = p->w + (size_t)dt * n_kblk * 1024u;
                    uint8_t *out = slot + (size_t)dt * 8192u;
                    HEX_HMX_CLRACC();
                    HEX_HMX_MPY_UB_B_DEEP(ap, wp, kbytes);
                    q6_hmx_attn_dump64(out, bias_b2, bias_b3);
                }
            }
            __atomic_store_n(&p->produced, ticket + 1u, __ATOMIC_RELEASE);
        }
        __atomic_store_n(&p->panel_done, generation, __ATOMIC_RELEASE);
    }
    qurt_hmx_unlock();
    worker_pool_synctoken_jobdone(&p->producer_sync);
}
