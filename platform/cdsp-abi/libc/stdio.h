/* SPDX-License-Identifier: Apache-2.0 */
#ifndef _HEX_CDSP_STDIO_H
#define _HEX_CDSP_STDIO_H

#include <stdarg.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct _open_dsp_FILE FILE;
extern FILE *stderr;
extern FILE *stdout;

#ifndef EOF
#define EOF (-1)
#endif

int snprintf(char *str, size_t size, const char *format, ...) __attribute__((format(printf, 3, 4)));
int vsnprintf(char *str, size_t size, const char *format, va_list ap);
int printf(const char *format, ...) __attribute__((format(printf, 1, 2)));
int fprintf(FILE *stream, const char *format, ...) __attribute__((format(printf, 2, 3)));
int sscanf(const char *str, const char *format, ...);

#ifdef __cplusplus
}
#endif

#endif /* _HEX_CDSP_STDIO_H */
