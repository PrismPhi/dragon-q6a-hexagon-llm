#ifndef Q6_SPIN_H
#define Q6_SPIN_H
#include <stdint.h>
#include "q6-workers.h"

typedef struct q6_spin_state {
    void (*function)(void *);
    void *argument;
    volatile uint32_t epoch;
    volatile uint32_t done;
    volatile uint32_t stop;
    volatile uint32_t ready;
    worker_synctoken_t joined;
    int lock_error;
} q6_spin_state;

#endif
