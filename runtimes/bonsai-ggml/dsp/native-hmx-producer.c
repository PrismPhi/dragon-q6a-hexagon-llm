/* Strictly scalar-only HMX producer (-mno-hvx -mhmx -O2 -fno-lto).
 * Must never touch HVX so the two HVX consumer threads suffer zero stalls.
 */
#include "native-hmx-pipe.h"
#include "htp-ctx.h"
#include <qurt_hmx.h>
#include <stdlib.h>
#include <string.h>
#include "hmx_v68_inline.h"

#define BONSAI_HMX_PROD_STACK 16384

static inline int wait_slot(struct bonsai_hmx_pipe *p, unsigned ticket) {
    for (;;) {
        const unsigned c0 = __atomic_load_n(&p->consumed[0], __ATOMIC_ACQUIRE);
        const unsigned c1 = __atomic_load_n(&p->consumed[1], __ATOMIC_ACQUIRE);
        const unsigned min_c = c0 < c1 ? c0 : c1;
        if (ticket - min_c < 2u) return 0;
        if (__atomic_load_n(&p->stop, __ATOMIC_ACQUIRE)) return 1;
        asm volatile("pause(#128)");
    }
}

static inline void mac128(const uint8_t *ap, const uint8_t *wp) {
    HEX_HMX_CLRACC();
    HEX_HMX_MPY_UB_B_DEEP(ap, wp, 8191u);
}

static inline void fa_dump64(uint8_t *slot, const uint32_t *bias_b2, const uint32_t *bias_b3) {
    HEX_HMX_BIAS(bias_b2);
    HEX_HMX_RETAIN_UB(slot + 0u, 0);
    HEX_HMX_BIAS(bias_b3);
    HEX_HMX_RETAIN_UB(slot + 2048u, 0);
    HEX_HMX_SHL16();
    HEX_HMX_BIAS(bias_b2);
    HEX_HMX_RETAIN_UB(slot + 4096u, 0);
    HEX_HMX_BIAS(bias_b3);
    HEX_HMX_RETAIN_UB(slot + 6144u, 0);
}

static void hmx_producer_thread(void *arg) {
    struct bonsai_hmx_pipe *p = (struct bonsai_hmx_pipe *)arg;
    unsigned gen = 0u;
    int locked = 0;
    for (;;) {
        unsigned cur = __atomic_load_n(&p->panel_ready, __ATOMIC_ACQUIRE);
        if (__atomic_load_n(&p->stop, __ATOMIC_ACQUIRE)) break;
        if (cur == gen) {
            qurt_futex_wait((void *)&p->panel_ready, gen);
            continue;
        }
        gen = cur;

        const unsigned fa_mode = p->fa_mode;
        const unsigned blocks = p->blocks;
        const unsigned queries = p->queries;
        const unsigned oc_count = p->oc_count;
        const unsigned mode_64 = p->mode_64;
        const size_t ticket_bytes = p->ticket_bytes;
        const uint8_t *a_base = p->a;
        const uint8_t *w_base = p->w;
        uint8_t *raw_base = p->raw;
        const uint32_t *bias_b2 = p->bias_b2;
        const uint32_t *bias_b3 = p->bias_b3;
        const unsigned total_tickets = fa_mode ? p->n_active : (oc_count * queries);

        if (total_tickets > 0u) {
            if (!locked) {
                const int err = qurt_hmx_try_lock();
                if (err) {
                    __atomic_store_n(&p->error, err, __ATOMIC_RELEASE);
                    __atomic_store_n(&p->panel_done, gen, __ATOMIC_RELEASE);
                    qurt_futex_wake((void *)&p->panel_done, 1);
                    continue;
                }
                locked = 1;
            }

            if (fa_mode) {
                const uint8_t *active_list = p->active_list;
                const unsigned n_kblk = p->n_kblk;
                const unsigned d_blk = p->d_blk;
                const unsigned p_stride = p->p_stride_blocks;
                for (unsigned ticket = 0; ticket < total_tickets; ++ticket) {
                    if (wait_slot(p, ticket)) break;
                    const unsigned qt = active_list[ticket];
                    uint8_t *slot_base = raw_base + (size_t)(ticket & 1u) * ticket_bytes;
                    if (fa_mode == 1u) {
                        const uint8_t *ap = a_base + (size_t)qt * d_blk * 2048u;
                        const unsigned kbytes = d_blk * 2048u - 1u;
                        for (unsigned b = 0; b < n_kblk; ++b) {
                            const uint8_t *wp = w_base + (size_t)b * d_blk * 1024u;
                            uint8_t *out = slot_base + (size_t)b * 8192u;
                            HEX_HMX_CLRACC();
                            HEX_HMX_MPY_UB_B_DEEP(ap, wp, kbytes);
                            fa_dump64(out, bias_b2, bias_b3);
                        }
                        if (n_kblk) (void)*(volatile uint8_t *)(slot_base + (size_t)n_kblk * 8192u - 1u);
                    } else {
                        const uint8_t *ap = a_base + (size_t)qt * p_stride * 2048u;
                        const unsigned kbytes = n_kblk * 2048u - 1u;
                        for (unsigned dt = 0; dt < d_blk; ++dt) {
                            const uint8_t *wp = w_base + (size_t)dt * n_kblk * 1024u;
                            uint8_t *out = slot_base + (size_t)dt * 8192u;
                            HEX_HMX_CLRACC();
                            HEX_HMX_MPY_UB_B_DEEP(ap, wp, kbytes);
                            fa_dump64(out, bias_b2, bias_b3);
                        }
                        if (d_blk) (void)*(volatile uint8_t *)(slot_base + (size_t)d_blk * 8192u - 1u);
                    }
                    __atomic_store_n(&p->produced, ticket + 1u, __ATOMIC_RELEASE);
                }
            } else {
                if (!mode_64) {
                    HEX_HMX_BIAS(bias_b2);
                }

                for (unsigned ticket = 0; ticket < total_tickets; ++ticket) {
                    if (wait_slot(p, ticket)) break;
                    const unsigned oc = ticket / queries;
                    const unsigned query = ticket % queries;
                    const unsigned tile_idx = oc >> 2u, sub_oc = oc & 3u;
                    uint8_t *slot_base = raw_base + (size_t)(ticket & 1u) * ticket_bytes;
                    const uint8_t *ap_q = a_base + (size_t)query * blocks * 8192u;
                    const uint8_t *wp_oc = w_base + (size_t)tile_idx * blocks * 16384u + (size_t)sub_oc * 4096u;

                    if (mode_64) {
                        uint8_t *last_byte = NULL;
                        for (unsigned b = 0; b < blocks; ++b) {
                            uint8_t *dst = slot_base + (size_t)b * 4096u;
                            mac128(ap_q + (size_t)b * 8192u, wp_oc + (size_t)b * 16384u);
                            HEX_HMX_SHL16();
                            HEX_HMX_BIAS(bias_b2);
                            HEX_HMX_RETAIN_UB(dst + 0u, 0);
                            HEX_HMX_BIAS(bias_b3);
                            HEX_HMX_RETAIN_UB(dst + 2048u, 0);
                            last_byte = dst + 4095u;
                        }
                        if (last_byte) (void)*(volatile uint8_t *)last_byte;
                    } else {
                        uint8_t *last_half = NULL;
                        for (unsigned b = 0; b < blocks; ++b) {
                            uint8_t *dst = slot_base + (size_t)b * 2048u;
                            mac128(ap_q + (size_t)b * 8192u, wp_oc + (size_t)b * 16384u);
                            HEX_HMX_SHL16();
                            HEX_HMX_STORE_UH(dst, 0);
                            last_half = dst + 2046u;
                        }
                        if (last_half) (void)*(volatile uint16_t *)last_half;
                    }
                    __atomic_store_n(&p->produced, ticket + 1u, __ATOMIC_RELEASE);
                }
            }
        }

        if ((p->lock_op & 2u) && locked) {
            qurt_hmx_unlock();
            locked = 0;
        }
        __atomic_store_n(&p->panel_done, gen, __ATOMIC_RELEASE);
        qurt_futex_wake((void *)&p->panel_done, 1);
    }
    if (locked) {
        qurt_hmx_unlock();
    }
}

int bonsai_hmx_pipe_ensure(struct htp_context *ctx) {
    if (ctx->hmx_pipe) return 0;
    struct bonsai_hmx_pipe *p = (struct bonsai_hmx_pipe *)memalign(128, sizeof(*p));
    if (!p) return -1;
    memset(p, 0, sizeof(*p));
    p->stack = memalign(128, BONSAI_HMX_PROD_STACK);
    if (!p->stack) {
        free(p);
        return -1;
    }
    int prio = qurt_thread_get_priority(qurt_thread_get_id());
    if (prio < 1) prio = 1;
    if (prio > 254) prio = 254;
    qurt_thread_attr_t attr = {
        .name = "bonsai-hmx",
        .stack_addr = p->stack,
        .stack_size = BONSAI_HMX_PROD_STACK,
        .priority = prio,
        .bus_priority = QURT_THREAD_ATTR_BUS_PRIO_DEFAULT,
        .timetest_id = (unsigned short)QURT_THREAD_ATTR_TIMETEST_ID_DEFAULT,
    };
    if (qurt_thread_create(&p->thread, &attr, hmx_producer_thread, p)) {
        free(p->stack);
        free(p);
        return -1;
    }
    ctx->hmx_pipe = p;
    return 0;
}

void bonsai_hmx_pipe_free(struct htp_context *ctx) {
    struct bonsai_hmx_pipe *p = ctx->hmx_pipe;
    if (!p) return;
    __atomic_store_n(&p->stop, 1u, __ATOMIC_RELEASE);
    __atomic_fetch_add(&p->panel_ready, 1u, __ATOMIC_RELEASE);
    qurt_futex_wake((void *)&p->panel_ready, 1);
    int status = 0;
    qurt_thread_join(p->thread, &status);
    free(p->stack);
    free(p);
    ctx->hmx_pipe = NULL;
}
