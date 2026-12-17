/* SPDX-License-Identifier: Apache-2.0 */
#ifndef _HEX_CDSP_STDLIB_H
#define _HEX_CDSP_STDLIB_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifndef EXIT_SUCCESS
#define EXIT_SUCCESS 0
#define EXIT_FAILURE 1
#endif

void *malloc(size_t size);
void *calloc(size_t nmemb, size_t size);
void *realloc(void *ptr, size_t size);
void  free(void *ptr);
void *memalign(size_t alignment, size_t size);
int   posix_memalign(void **memptr, size_t alignment, size_t size);
void  abort(void) __attribute__((noreturn));
void  exit(int status) __attribute__((noreturn));

int                abs(int j);
long               labs(long j);
long long          llabs(long long j);
int                atoi(const char *nptr);
long               strtol(const char *nptr, char **endptr, int base);
unsigned long      strtoul(const char *nptr, char **endptr, int base);
unsigned long long strtoull(const char *nptr, char **endptr, int base);
void               qsort(void *base, size_t nmemb, size_t size, int (*compar)(const void *, const void *));

#ifdef __cplusplus
}
#endif

#endif /* _HEX_CDSP_STDLIB_H */
