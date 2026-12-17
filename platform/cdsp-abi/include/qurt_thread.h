/* SPDX-License-Identifier: Apache-2.0 */
/* Clean-room QCS6490 / Hexagon v68 QuRT thread ABI declarations. */
#ifndef QURT_THREAD_H
#define QURT_THREAD_H

#include "qurt_types.h"
#include "qurt_consts.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct qurt_thread_attr {
    char           name[QURT_THREAD_ATTR_NAME_MAXLEN];
    uint8_t        tcb_partition;
    uint8_t        affinity;
    unsigned short priority;
    uint8_t        asid;
    unsigned char  bus_priority;
    unsigned short timetest_id;
    unsigned int   stack_size;
    void          *stack_addr;
    unsigned short detach_state;
    unsigned short stid;
} qurt_thread_attr_t;

_Static_assert(sizeof(qurt_thread_attr_t) == 36, "qurt_thread_attr_t must be 36 bytes");
_Static_assert(offsetof(qurt_thread_attr_t, name) == 0x00, "name offset");
_Static_assert(offsetof(qurt_thread_attr_t, tcb_partition) == 0x10, "tcb_partition offset");
_Static_assert(offsetof(qurt_thread_attr_t, affinity) == 0x11, "affinity offset");
_Static_assert(offsetof(qurt_thread_attr_t, priority) == 0x12, "priority offset");
_Static_assert(offsetof(qurt_thread_attr_t, asid) == 0x14, "asid offset");
_Static_assert(offsetof(qurt_thread_attr_t, bus_priority) == 0x15, "bus_priority offset");
_Static_assert(offsetof(qurt_thread_attr_t, timetest_id) == 0x16, "timetest_id offset");
_Static_assert(offsetof(qurt_thread_attr_t, stack_size) == 0x18, "stack_size offset");
_Static_assert(offsetof(qurt_thread_attr_t, stack_addr) == 0x1c, "stack_addr offset");
_Static_assert(offsetof(qurt_thread_attr_t, detach_state) == 0x20, "detach_state offset");
_Static_assert(offsetof(qurt_thread_attr_t, stid) == 0x22, "stid offset");

int qurt_thread_create(qurt_thread_t *thread_id, qurt_thread_attr_t *attr, void (*entrypoint)(void *), void *arg);
int qurt_thread_join(qurt_thread_t tid, int *status);
qurt_thread_t qurt_thread_get_id(void);
int qurt_thread_get_priority(qurt_thread_t threadid);

#ifdef __cplusplus
}
#endif

#endif /* QURT_THREAD_H */
