#include "q6-g32-pipe.h"
#include <qurt_hmx.h>
#include <HAP_perf.h>
#include "hmx_v68_inline.h"

void q6_g32_produce(void *argument) {
    q6_g32_pipe *p = argument;
    int error = qurt_hmx_try_lock();
    if (error) {
        __atomic_store_n(&p->error, error, __ATOMIC_RELEASE);
        worker_pool_synctoken_jobdone(&p->sync);
        return;
    }
    HEX_HMX_BIAS(p->bias);
    unsigned generation = 0;
    for (;;) {
        while (__atomic_load_n(&p->panel_ready, __ATOMIC_ACQUIRE) == generation &&
               !__atomic_load_n(&p->stop, __ATOMIC_ACQUIRE))
            asm volatile("pause(#128)");
        if (__atomic_load_n(&p->stop, __ATOMIC_ACQUIRE)) break;
        generation = __atomic_load_n(&p->panel_ready, __ATOMIC_ACQUIRE);
        const unsigned parts = p->parts, tiles = p->tiles, group = p->group, queries = p->queries;
        const size_t a_stride = p->a_stride;
        const unsigned total_tickets = ((tiles + group - 1) / group) * queries;
        for (unsigned ticket = 0; ticket < total_tickets; ticket++) {
            uint64_t stamp = HAP_perf_get_time_us();
            while (ticket - __atomic_load_n(&p->consumed, __ATOMIC_ACQUIRE) >= 2 &&
                   !__atomic_load_n(&p->stop, __ATOMIC_ACQUIRE))
                asm volatile("pause(#128)");
            p->wait_us += HAP_perf_get_time_us() - stamp;
            if (__atomic_load_n(&p->stop, __ATOMIC_ACQUIRE)) break;
            unsigned first = (ticket / queries) * group, query = ticket % queries;
            unsigned need_w = first + group < tiles ? first + group : tiles;
            while (__atomic_load_n(&p->w_ready, __ATOMIC_ACQUIRE) < need_w &&
                   !__atomic_load_n(&p->stop, __ATOMIC_ACQUIRE))
                asm volatile("pause(#64)");
            if (__atomic_load_n(&p->stop, __ATOMIC_ACQUIRE)) break;
            uint8_t *raw = p->raw + (ticket & 1) * p->slot_bytes;
            const uint8_t *a_base = p->a + (size_t)query * a_stride + (size_t)p->start * 2048;
            uint8_t *last_r = NULL;
            stamp = HAP_perf_get_time_us();
            for (unsigned n = first; n < first + group && n < tiles; n++) {
                const uint8_t *w_base = p->w + (size_t)n * parts * 1024;
                uint8_t *r_base = raw + (size_t)(n - first) * parts * 2048;
                unsigned b = 0;
                for (; b + 4 <= parts; b += 4) {
                    const void *a0 = a_base + (size_t)b * 2048, *w0 = w_base + (size_t)b * 1024; void *r0 = r_base + (size_t)b * 2048;
                    const void *a1 = a_base + (size_t)(b + 1) * 2048, *w1 = w_base + (size_t)(b + 1) * 1024; void *r1 = r_base + (size_t)(b + 1) * 2048;
                    const void *a2 = a_base + (size_t)(b + 2) * 2048, *w2 = w_base + (size_t)(b + 2) * 1024; void *r2 = r_base + (size_t)(b + 2) * 2048;
                    const void *a3 = a_base + (size_t)(b + 3) * 2048, *w3 = w_base + (size_t)(b + 3) * 1024; void *r3 = r_base + (size_t)(b + 3) * 2048;
                    HEX_HMX_CLRACC(); HEX_HMX_MPY_UB_B(a0, w0, 2047); HEX_HMX_SHL16(); HEX_HMX_STORE_UH(r0, 0);
                    HEX_HMX_CLRACC(); HEX_HMX_MPY_UB_B(a1, w1, 2047); HEX_HMX_SHL16(); HEX_HMX_STORE_UH(r1, 0);
                    HEX_HMX_CLRACC(); HEX_HMX_MPY_UB_B(a2, w2, 2047); HEX_HMX_SHL16(); HEX_HMX_STORE_UH(r2, 0);
                    HEX_HMX_CLRACC(); HEX_HMX_MPY_UB_B(a3, w3, 2047); HEX_HMX_SHL16(); HEX_HMX_STORE_UH(r3, 0);
                    last_r = (uint8_t *)r3;
                }
                for (; b < parts; b++) {
                    const void *a = a_base + (size_t)b * 2048;
                    const void *w = w_base + (size_t)b * 1024;
                    void *r = r_base + (size_t)b * 2048;
                    HEX_HMX_CLRACC(); HEX_HMX_MPY_UB_B(a, w, 2047); HEX_HMX_SHL16(); HEX_HMX_STORE_UH(r, 0);
                    last_r = (uint8_t *)r;
                }
                p->tiles_done += parts;
            }
            if (last_r) (void)*(volatile uint16_t *)(last_r + 2046);
            p->core_us += HAP_perf_get_time_us() - stamp;
            __atomic_store_n(&p->produced, ticket + 1, __ATOMIC_RELEASE);
        }
        __atomic_store_n(&p->panel_done, generation, __ATOMIC_RELEASE);
    }
    qurt_hmx_unlock();
    worker_pool_synctoken_jobdone(&p->sync);
}
