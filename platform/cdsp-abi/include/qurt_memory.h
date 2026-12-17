/* SPDX-License-Identifier: Apache-2.0 */
#ifndef QURT_MEMORY_H
#define QURT_MEMORY_H

#include "qurt_types.h"
#include "qurt_consts.h"

#ifdef __cplusplus
extern "C" {
#endif

int qurt_mem_cache_clean(qurt_addr_t addr, qurt_size_t size, int opcode, int type);

#ifdef __cplusplus
}
#endif

#endif /* QURT_MEMORY_H */
