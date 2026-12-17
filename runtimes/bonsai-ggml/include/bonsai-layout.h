#pragma once
#include <stddef.h>

#define BONSAI_B5_MIN_ROWS 2048
#define BONSAI_B5_CODES 3328
#define BONSAI_B5_TILE 3584

static inline int bonsai_use_b5(size_t rows) { return rows>=BONSAI_B5_MIN_ROWS; }
