#pragma once

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include "bonsai-tuning.h"

// Scalar reads from VTCM are expensive on v68. Keep only the small activation
// scales in ordinary DSP-private cached memory; Q8 codes and LUTs stay in VTCM.
// Each session serializes operations, and every producer worker joins before
// the scale-consuming workers start. No host mapping or cache maintenance is
// needed for this DSP-only allocation.
static inline float *bonsai_cached_scales(struct htp_context *ctx, size_t count) {
    if (!(ctx->tuning_flags & BONSAI_CACHED_SCALES) || !count ||
        count > (SIZE_MAX - 127) / sizeof(float)) return NULL;
    if (ctx->bonsai_scale_capacity >= count) return ctx->bonsai_scale_cache;
    const size_t bytes = (count * sizeof(float) + 127) & ~(size_t)127;
    float *replacement = memalign(128, bytes);
    if (!replacement) return NULL; // Original VTCM path remains available.
    free(ctx->bonsai_scale_cache);
    ctx->bonsai_scale_cache = replacement;
    ctx->bonsai_scale_capacity = bytes / sizeof(float);
    return replacement;
}
