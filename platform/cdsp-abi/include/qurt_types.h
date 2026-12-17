/* SPDX-License-Identifier: Apache-2.0 */
/* Clean-room QCS6490 / Hexagon v68 QuRT core types. */
#ifndef QURT_TYPES_H
#define QURT_TYPES_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef unsigned int qurt_addr_t;
typedef unsigned int qurt_size_t;
typedef unsigned int qurt_thread_t;

typedef union {
    uint64_t raw[2];
} qurt_mutex_t;

typedef union {
    uint64_t raw[2];
} qurt_cond_t;

typedef struct {
    unsigned int max_hthreads;
} qurt_sysenv_max_hthreads_t;

_Static_assert(sizeof(qurt_thread_t) == 4, "qurt_thread_t must be 4 bytes");
_Static_assert(sizeof(qurt_mutex_t) == 16, "qurt_mutex_t must be 16 bytes");
_Static_assert(sizeof(qurt_cond_t) == 16, "qurt_cond_t must be 16 bytes");
_Static_assert(sizeof(qurt_sysenv_max_hthreads_t) == 4, "qurt_sysenv_max_hthreads_t must be 4 bytes");

#ifdef __cplusplus
}
#endif

#endif /* QURT_TYPES_H */
