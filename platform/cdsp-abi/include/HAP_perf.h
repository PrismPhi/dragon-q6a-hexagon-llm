/* SPDX-License-Identifier: Apache-2.0 */
/* QCS6490 v68 architectural counters. The QTimer runs at 19.2 MHz. */
#ifndef HAP_PERF_H
#define HAP_PERF_H
#include <stdint.h>

static inline uint64_t q6_timer_ticks(void) {
    uint64_t ticks;
    __asm__ volatile("%0 = c31:30" : "=r"(ticks));
    return ticks;
}
static inline uint64_t q6_time_us(void) {
    return q6_timer_ticks() * UINT64_C(5) / UINT64_C(96);
}
static inline uint64_t q6_cycles(void) {
    uint64_t cycles;
    __asm__ volatile("%0 = c15:14" : "=r"(cycles));
    return cycles;
}
#define HAP_perf_get_time_us q6_time_us
#define HAP_perf_get_qtimer_count q6_timer_ticks
#define HAP_perf_get_pcycles q6_cycles
extern unsigned long long HAP_perf_qtimer_count_to_us(unsigned long long);
#endif
