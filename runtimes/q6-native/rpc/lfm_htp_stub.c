/* SPDX-License-Identifier: Apache-2.0 */
/* Clean-room host-side FastRPC marshaling stubs for q6-native (lfm_htp.idl). */
#include "lfm_htp.h"
#include <stddef.h>
#include <stdint.h>
#include <string.h>

struct lfm_sampler_wire {
    float temperature;
    uint32_t top_k;
    float top_p;
    float min_p;
    uint64_t seed;
};

int lfm_htp_open(const char *uri, remote_handle64 *h) {
    return remote_handle64_open(uri, h);
}

int lfm_htp_close(remote_handle64 h) {
    return remote_handle64_close(h);
}

AEEResult lfm_htp_configure(remote_handle64 h, const uint8 *weights, int weightsLen, uint32 context, uint32 batch, uint32 flags) {
    if (weightsLen < 0) return AEE_EBADPARM;
    uint32_t prim[4] = { (uint32_t)weightsLen, context, batch, flags };
    remote_arg args[2] = {
        { .buf = { prim, sizeof(prim) } },
        { .buf = { (void *)weights, (size_t)weightsLen } }
    };
    return remote_handle64_invoke(h, REMOTE_SCALARS_MAKEX(0, LFM_HTP_METHOD_CONFIGURE, 2, 0, 0, 0), args);
}

AEEResult lfm_htp_map_weights(remote_handle64 h, int32 fd, uint32 file_offset, uint32 bytes) {
    uint32_t prim[3] = { (uint32_t)fd, file_offset, bytes };
    remote_arg args[1] = {
        { .buf = { prim, sizeof(prim) } }
    };
    return remote_handle64_invoke(h, REMOTE_SCALARS_MAKEX(0, LFM_HTP_METHOD_MAP_WEIGHTS, 1, 0, 0, 0), args);
}

static AEEResult invoke_tokens_stats(remote_handle64 h, uint32_t mid, const uint32 *tokens, int tokensLen, uint32 logits, uint32 *stats, int statsLen) {
    if (tokensLen < 0 || statsLen < 0) return AEE_EBADPARM;
    uint32_t prim[3] = { (uint32_t)tokensLen, logits, (uint32_t)statsLen };
    remote_arg args[3] = {
        { .buf = { prim, sizeof(prim) } },
        { .buf = { (void *)tokens, (size_t)tokensLen * sizeof(uint32_t) } },
        { .buf = { stats, (size_t)statsLen * sizeof(uint32_t) } }
    };
    return remote_handle64_invoke(h, REMOTE_SCALARS_MAKEX(0, mid, 2, 1, 0, 0), args);
}

AEEResult lfm_htp_run(remote_handle64 h, const uint32 *tokens, int tokensLen, uint32 logits, uint32 *stats, int statsLen) {
    return invoke_tokens_stats(h, LFM_HTP_METHOD_RUN, tokens, tokensLen, logits, stats, statsLen);
}

AEEResult lfm_htp_reset(remote_handle64 h) {
    return remote_handle64_invoke(h, REMOTE_SCALARS_MAKEX(0, LFM_HTP_METHOD_RESET, 0, 0, 0, 0), NULL);
}

AEEResult lfm_htp_snapshot(remote_handle64 h, float *hidden, int hiddenLen, float *layers, int layersLen, float *logits, int logitsLen) {
    if (hiddenLen < 0 || layersLen < 0 || logitsLen < 0) return AEE_EBADPARM;
    uint32_t prim[3] = { (uint32_t)hiddenLen, (uint32_t)layersLen, (uint32_t)logitsLen };
    remote_arg args[4] = {
        { .buf = { prim, sizeof(prim) } },
        { .buf = { hidden, (size_t)hiddenLen * sizeof(float) } },
        { .buf = { layers, (size_t)layersLen * sizeof(float) } },
        { .buf = { logits, (size_t)logitsLen * sizeof(float) } }
    };
    return remote_handle64_invoke(h, REMOTE_SCALARS_MAKEX(0, LFM_HTP_METHOD_SNAPSHOT, 1, 3, 0, 0), args);
}

AEEResult lfm_htp_matmul(remote_handle64 h, uint32 tensor_id, const float *input, int inputLen, float *output, int outputLen, uint32 tokens, uint32 mode, uint32 *stats, int statsLen) {
    if (inputLen < 0 || outputLen < 0 || statsLen < 0) return AEE_EBADPARM;
    uint32_t prim[6] = { tensor_id, (uint32_t)inputLen, (uint32_t)outputLen, tokens, mode, (uint32_t)statsLen };
    remote_arg args[4] = {
        { .buf = { prim, sizeof(prim) } },
        { .buf = { (void *)input, (size_t)inputLen * sizeof(float) } },
        { .buf = { output, (size_t)outputLen * sizeof(float) } },
        { .buf = { stats, (size_t)statsLen * sizeof(uint32_t) } }
    };
    return remote_handle64_invoke(h, REMOTE_SCALARS_MAKEX(0, LFM_HTP_METHOD_MATMUL, 2, 2, 0, 0), args);
}

AEEResult lfm_htp_info(remote_handle64 h, uint32 *stats, int statsLen) {
    if (statsLen < 0) return AEE_EBADPARM;
    uint32_t prim[1] = { (uint32_t)statsLen };
    remote_arg args[2] = {
        { .buf = { prim, sizeof(prim) } },
        { .buf = { stats, (size_t)statsLen * sizeof(uint32_t) } }
    };
    return remote_handle64_invoke(h, REMOTE_SCALARS_MAKEX(0, LFM_HTP_METHOD_INFO, 1, 1, 0, 0), args);
}

AEEResult lfm_htp_tune(remote_handle64 h, uint32 flags) {
    uint32_t prim[1] = { flags };
    remote_arg args[1] = {
        { .buf = { prim, sizeof(prim) } }
    };
    return remote_handle64_invoke(h, REMOTE_SCALARS_MAKEX(0, LFM_HTP_METHOD_TUNE, 1, 0, 0, 0), args);
}

AEEResult lfm_htp_generate(remote_handle64 h, uint32 first_token, uint32 limit, uint32 *tokens, int tokensLen, uint32 *stats, int statsLen) {
    if (tokensLen < 0 || statsLen < 0) return AEE_EBADPARM;
    uint32_t prim[4] = { first_token, limit, (uint32_t)tokensLen, (uint32_t)statsLen };
    remote_arg args[3] = {
        { .buf = { prim, sizeof(prim) } },
        { .buf = { tokens, (size_t)tokensLen * sizeof(uint32_t) } },
        { .buf = { stats, (size_t)statsLen * sizeof(uint32_t) } }
    };
    return remote_handle64_invoke(h, REMOTE_SCALARS_MAKEX(0, LFM_HTP_METHOD_GENERATE, 1, 2, 0, 0), args);
}

AEEResult lfm_htp_backend_options(remote_handle64 h, uint32 flags) {
    uint32_t prim[1] = { flags };
    remote_arg args[1] = {
        { .buf = { prim, sizeof(prim) } }
    };
    return remote_handle64_invoke(h, REMOTE_SCALARS_MAKEX(0, LFM_HTP_METHOD_BACKEND_OPTIONS, 1, 0, 0, 0), args);
}

AEEResult lfm_htp_prefill_begin(remote_handle64 h, const uint32 *tokens, int tokensLen, uint32 logits, uint32 *stats, int statsLen) {
    return invoke_tokens_stats(h, LFM_HTP_METHOD_PREFILL_BEGIN, tokens, tokensLen, logits, stats, statsLen);
}

AEEResult lfm_htp_prefill_next(remote_handle64 h, uint32 *progress, int progressLen, uint32 *stats, int statsLen) {
    if (progressLen < 0 || statsLen < 0) return AEE_EBADPARM;
    uint32_t prim[2] = { (uint32_t)progressLen, (uint32_t)statsLen };
    remote_arg args[3] = {
        { .buf = { prim, sizeof(prim) } },
        { .buf = { progress, (size_t)progressLen * sizeof(uint32_t) } },
        { .buf = { stats, (size_t)statsLen * sizeof(uint32_t) } }
    };
    return remote_handle64_invoke(h, REMOTE_SCALARS_MAKEX(0, LFM_HTP_METHOD_PREFILL_NEXT, 1, 2, 0, 0), args);
}

AEEResult lfm_htp_prefill_score(remote_handle64 h, uint32 token_offset, float *logits, int logitsLen, uint32 *stats, int statsLen) {
    if (logitsLen < 0 || statsLen < 0) return AEE_EBADPARM;
    uint32_t prim[3] = { token_offset, (uint32_t)logitsLen, (uint32_t)statsLen };
    remote_arg args[3] = {
        { .buf = { prim, sizeof(prim) } },
        { .buf = { logits, (size_t)logitsLen * sizeof(float) } },
        { .buf = { stats, (size_t)statsLen * sizeof(uint32_t) } }
    };
    return remote_handle64_invoke(h, REMOTE_SCALARS_MAKEX(0, LFM_HTP_METHOD_PREFILL_SCORE, 1, 2, 0, 0), args);
}

AEEResult lfm_htp_decode_mailbox(remote_handle64 h, uint8 *memory, int memoryLen) {
    if (memoryLen < 0) return AEE_EBADPARM;
    uint32_t prim[2] = { (uint32_t)memoryLen, (uint32_t)memoryLen };
    remote_arg args[3] = {
        { .buf = { prim, sizeof(prim) } },
        { .buf = { memory, (size_t)memoryLen } },
        { .buf = { memory, (size_t)memoryLen } }
    };
    return remote_handle64_invoke(h, REMOTE_SCALARS_MAKEX(0, LFM_HTP_METHOD_DECODE_MAILBOX, 2, 1, 0, 0), args);
}

AEEResult lfm_htp_mark_compact_q4(remote_handle64 h, const uint32 *ids, int idsLen) {
    if (idsLen < 0) return AEE_EBADPARM;
    uint32_t prim[1] = { (uint32_t)idsLen };
    remote_arg args[2] = {
        { .buf = { prim, sizeof(prim) } },
        { .buf = { (void *)ids, (size_t)idsLen * sizeof(uint32_t) } }
    };
    return remote_handle64_invoke(h, REMOTE_SCALARS_MAKEX(0, LFM_HTP_METHOD_MARK_COMPACT_Q4, 2, 0, 0, 0), args);
}

AEEResult lfm_htp_compact_q4_info(remote_handle64 h, uint32 *stats, int statsLen) {
    if (statsLen < 0) return AEE_EBADPARM;
    uint32_t prim[1] = { (uint32_t)statsLen };
    remote_arg args[2] = {
        { .buf = { prim, sizeof(prim) } },
        { .buf = { stats, (size_t)statsLen * sizeof(uint32_t) } }
    };
    return remote_handle64_invoke(h, REMOTE_SCALARS_MAKEX(0, LFM_HTP_METHOD_COMPACT_Q4_INFO, 1, 1, 0, 0), args);
}

AEEResult lfm_htp_mark_compact_q4_normal(remote_handle64 h, const uint32 *ids, int idsLen) {
    if (idsLen < 0) return AEE_EBADPARM;
    uint32_t prim[1] = { (uint32_t)idsLen };
    remote_arg args[2] = {
        { .buf = { prim, sizeof(prim) } },
        { .buf = { (void *)ids, (size_t)idsLen * sizeof(uint32_t) } }
    };
    return remote_handle64_invoke(h, REMOTE_SCALARS_MAKEX(0, LFM_HTP_METHOD_MARK_COMPACT_Q4_NORMAL, 2, 0, 0, 0), args);
}

AEEResult lfm_htp_set_sampler(remote_handle64 h, float temperature, uint32 top_k, float top_p, float min_p, uint64 seed) {
    struct lfm_sampler_wire wire = { temperature, top_k, top_p, min_p, seed };
    remote_arg args[1] = {
        { .buf = { &wire, sizeof(wire) } }
    };
    return remote_handle64_invoke(h, REMOTE_SCALARS_MAKEX(0, LFM_HTP_METHOD_SET_SAMPLER, 1, 0, 0, 0), args);
}
