/* SPDX-License-Identifier: Apache-2.0 */
#ifndef _HEX_CDSP_ASSERT_H
#define _HEX_CDSP_ASSERT_H

#ifdef NDEBUG
#define assert(expr) ((void)0)
#else
#ifdef __cplusplus
extern "C" {
#endif
void abort(void) __attribute__((noreturn));
#ifdef __cplusplus
}
#endif
#define assert(expr) ((expr) ? (void)0 : abort())
#endif

#ifndef static_assert
#define static_assert _Static_assert
#endif

#endif /* _HEX_CDSP_ASSERT_H */
