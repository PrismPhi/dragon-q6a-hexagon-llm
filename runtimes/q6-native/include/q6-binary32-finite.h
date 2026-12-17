#ifndef Q6_BINARY32_FINITE_H
#define Q6_BINARY32_FINITE_H
#include <float.h>
#include <stdint.h>
_Static_assert(sizeof(float) == sizeof(uint32_t) && FLT_RADIX == 2 &&
               FLT_MANT_DIG == 24 && FLT_MAX_EXP == 128, "requires binary32");
static inline int q6_binary32_isfinite(float value)
{
    uint32_t bits;
    __builtin_memcpy(&bits, &value, sizeof(bits));
    return (bits & 0x7f800000u) != 0x7f800000u;
}
#endif
