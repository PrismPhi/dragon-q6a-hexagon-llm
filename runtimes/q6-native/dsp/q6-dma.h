#ifndef Q6_DMA_H
#define Q6_DMA_H
#include <stdint.h>

typedef struct {
    volatile uint32_t word[32];
} __attribute__((aligned(128))) q6_dma_desc;

static inline unsigned q6_dma_pause(void) {
    unsigned status;
    __asm__ volatile("%0 = dmpause" : "=r"(status) : : "memory");
    return status & 3;
}

static inline void q6_dma_start(q6_dma_desc *desc, void *dst, const void *src, unsigned size) {
    desc->word[0] = 0;
    /* bit 30: ordered 1D DMA; bit 29: bypass L2 allocation on immutable source. */
    desc->word[1] = size | (1u << 30) | (1u << 29);
    desc->word[2] = (uint32_t)(uintptr_t)src;
    desc->word[3] = (uint32_t)(uintptr_t)dst;
    __asm__ volatile("release(%0):at\n dmstart(%0)" : : "r"(desc) : "memory");
}

static inline unsigned q6_dma_wait(const q6_dma_desc *desc) {
    unsigned status;
    do {
        __asm__ volatile("%0 = dmpoll" : "=r"(status) : : "memory");
    } while ((status & 3) == 1);
    __asm__ volatile("barrier" : : : "memory");
    return (status & 3) || !(desc->word[1] & (1u << 31));
}

#endif
