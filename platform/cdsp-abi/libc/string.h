/* SPDX-License-Identifier: Apache-2.0 */
#ifndef _HEX_CDSP_STRING_H
#define _HEX_CDSP_STRING_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

void  *memcpy(void *dst, const void *src, size_t n);
void  *memmove(void *dst, const void *src, size_t n);
void  *memset(void *s, int c, size_t n);
int    memcmp(const void *s1, const void *s2, size_t n);
void  *memchr(const void *s, int c, size_t n);

size_t strlen(const char *s);
int    strcmp(const char *s1, const char *s2);
int    strncmp(const char *s1, const char *s2, size_t n);
char  *strcpy(char *dst, const char *src);
char  *strncpy(char *dst, const char *src, size_t n);
char  *strchr(const char *s, int c);
char  *strstr(const char *haystack, const char *needle);

#ifdef __cplusplus
}
#endif

#ifdef HEX_CDSP_INLINE_SMALL_MEMCPY
static inline __attribute__((always_inline)) void *__hex_cdsp_memcpy_inline(void *dst, const void *src, size_t n) {
    if (__builtin_constant_p(n) && n <= 16) {
        return __builtin_memcpy(dst, src, n);
    }
    return (memcpy)(dst, src, n);
}
#define memcpy(dst, src, n) __hex_cdsp_memcpy_inline((dst), (src), (n))
#endif

#endif /* _HEX_CDSP_STRING_H */
