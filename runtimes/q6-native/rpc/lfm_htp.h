/* SPDX-License-Identifier: Apache-2.0 */
/* Clean-room FastRPC interface declarations for q6-native (lfm_htp.idl). */
#ifndef LFM_HTP_H
#define LFM_HTP_H

#include <AEEStdDef.h>
#include <AEEStdErr.h>
#include <remote.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifndef lfm_htp_URI
#define lfm_htp_URI "file:///liblfm_htp_skel.so?lfm_htp_skel_handle_invoke&_modver=1.0"
#endif

enum lfm_htp_method_id {
    LFM_HTP_METHOD_OPEN = 0,
    LFM_HTP_METHOD_CLOSE = 1,
    LFM_HTP_METHOD_CONFIGURE = 2,
    LFM_HTP_METHOD_MAP_WEIGHTS = 3,
    LFM_HTP_METHOD_RUN = 4,
    LFM_HTP_METHOD_RESET = 5,
    LFM_HTP_METHOD_SNAPSHOT = 6,
    LFM_HTP_METHOD_MATMUL = 7,
    LFM_HTP_METHOD_INFO = 8,
    LFM_HTP_METHOD_TUNE = 9,
    LFM_HTP_METHOD_GENERATE = 10,
    LFM_HTP_METHOD_BACKEND_OPTIONS = 11,
    LFM_HTP_METHOD_PREFILL_BEGIN = 12,
    LFM_HTP_METHOD_PREFILL_NEXT = 13,
    LFM_HTP_METHOD_PREFILL_SCORE = 14,
    LFM_HTP_METHOD_DECODE_MAILBOX = 15,
    LFM_HTP_METHOD_MARK_COMPACT_Q4 = 16,
    LFM_HTP_METHOD_COMPACT_Q4_INFO = 17,
    LFM_HTP_METHOD_MARK_COMPACT_Q4_NORMAL = 18,
    LFM_HTP_METHOD_SET_SAMPLER = 19
};

int lfm_htp_open(const char *uri, remote_handle64 *h);
int lfm_htp_close(remote_handle64 h);
AEEResult lfm_htp_configure(remote_handle64 h, const uint8 *weights, int weightsLen, uint32 context, uint32 batch, uint32 flags);
AEEResult lfm_htp_map_weights(remote_handle64 h, int32 fd, uint32 file_offset, uint32 bytes);
AEEResult lfm_htp_run(remote_handle64 h, const uint32 *tokens, int tokensLen, uint32 logits, uint32 *stats, int statsLen);
AEEResult lfm_htp_reset(remote_handle64 h);
AEEResult lfm_htp_snapshot(remote_handle64 h, float *hidden, int hiddenLen, float *layers, int layersLen, float *logits, int logitsLen);
AEEResult lfm_htp_matmul(remote_handle64 h, uint32 tensor_id, const float *input, int inputLen, float *output, int outputLen, uint32 tokens, uint32 mode, uint32 *stats, int statsLen);
AEEResult lfm_htp_info(remote_handle64 h, uint32 *stats, int statsLen);
AEEResult lfm_htp_tune(remote_handle64 h, uint32 flags);
AEEResult lfm_htp_generate(remote_handle64 h, uint32 first_token, uint32 limit, uint32 *tokens, int tokensLen, uint32 *stats, int statsLen);
AEEResult lfm_htp_backend_options(remote_handle64 h, uint32 flags);
AEEResult lfm_htp_prefill_begin(remote_handle64 h, const uint32 *tokens, int tokensLen, uint32 logits, uint32 *stats, int statsLen);
AEEResult lfm_htp_prefill_next(remote_handle64 h, uint32 *progress, int progressLen, uint32 *stats, int statsLen);
AEEResult lfm_htp_prefill_score(remote_handle64 h, uint32 token_offset, float *logits, int logitsLen, uint32 *stats, int statsLen);
AEEResult lfm_htp_decode_mailbox(remote_handle64 h, uint8 *memory, int memoryLen);
AEEResult lfm_htp_mark_compact_q4(remote_handle64 h, const uint32 *ids, int idsLen);
AEEResult lfm_htp_compact_q4_info(remote_handle64 h, uint32 *stats, int statsLen);
AEEResult lfm_htp_mark_compact_q4_normal(remote_handle64 h, const uint32 *ids, int idsLen);
AEEResult lfm_htp_set_sampler(remote_handle64 h, float temperature, uint32 top_k, float top_p, float min_p, uint64 seed);

#ifdef __cplusplus
}
#endif

#endif /* LFM_HTP_H */
