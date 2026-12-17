/* SPDX-License-Identifier: Apache-2.0 */
/* Clean-room QCS6490 / Hexagon v68 FastRPC memory mapping ABI declarations. */
#ifndef HAP_MEM_H
#define HAP_MEM_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define HAP_PROT_READ  0x1
#define HAP_PROT_WRITE 0x2

void *HAP_mmap(void *addr, int len, int prot, int flags, int fd, long offset);
int   HAP_munmap(void *addr, int len);
int   HAP_mmap_get(int fd, void **vaddr, uint64_t *size);
int   HAP_mmap_put(int fd);

#ifdef __cplusplus
}
#endif

#endif /* HAP_MEM_H */
