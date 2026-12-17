/* SPDX-License-Identifier: Apache-2.0 */
#ifndef _HEX_CDSP_MATH_H
#define _HEX_CDSP_MATH_H

#ifdef __cplusplus
extern "C" {
#endif

#ifndef INFINITY
#define INFINITY (__builtin_inff())
#endif
#ifndef NAN
#define NAN (__builtin_nanf(""))
#endif
#ifndef HUGE_VALF
#define HUGE_VALF (__builtin_huge_valf())
#endif
#ifndef HUGE_VAL
#define HUGE_VAL (__builtin_huge_val())
#endif
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define isfinite(x) __builtin_isfinite(x)
#define isnan(x)    __builtin_isnan(x)
#define isinf(x)    __builtin_isinf(x)
#define signbit(x)  __builtin_signbit(x)

float     expf(float x);
double    exp(double x);
float     exp2f(float x);
double    exp2(double x);
float     logf(float x);
double    log(double x);
float     log2f(float x);
double    log2(double x);
float     log10f(float x);
float     powf(float x, float y);
double    pow(double x, double y);
float     sinf(float x);
double    sin(double x);
float     cosf(float x);
double    cos(double x);
float     tanf(float x);
float     tanhf(float x);
float     sqrtf(float x);
double    sqrt(double x);
float     cbrtf(float x);
float     fabsf(float x);
double    fabs(double x);
float     ceilf(float x);
double    ceil(double x);
float     floorf(float x);
double    floor(double x);
float     roundf(float x);
double    round(double x);
float     truncf(float x);
float     nearbyintf(float x);
double    nearbyint(double x);
float     rintf(float x);
double    rint(double x);
long long llrintf(float x);
long long llrint(double x);
float     frexpf(float x, int *exp);
double    frexp(double x, int *exp);
float     ldexpf(float x, int exp);
double    ldexp(double x, int exp);
float     nextafterf(float x, float y);
float     fmaxf(float x, float y);
double    fmax(double x, double y);
float     fminf(float x, float y);
double    fmin(double x, double y);
float     copysignf(float x, float y);
double    copysign(double x, double y);
float     fmaf(float x, float y, float z);
double    fma(double x, double y, double z);

#ifdef __cplusplus
}
#endif

#endif /* _HEX_CDSP_MATH_H */
