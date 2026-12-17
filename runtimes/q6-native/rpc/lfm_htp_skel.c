/* SPDX-License-Identifier: Apache-2.0 */
/* Clean-room cDSP FastRPC skeleton dispatcher for q6-native (lfm_htp.idl). */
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

__attribute__((visibility("default")))
int lfm_htp_skel_handle_invoke(remote_handle64 h, uint32_t sc, remote_arg *args) {
    const uint32_t mid = REMOTE_SCALARS_METHOD(sc);
    const uint32_t in_bufs = REMOTE_SCALARS_INBUFS(sc);
    const uint32_t out_bufs = REMOTE_SCALARS_OUTBUFS(sc);
    const uint32_t in_h = REMOTE_SCALARS_INHANDLES(sc);
    const uint32_t out_h = REMOTE_SCALARS_OUTHANDLES(sc);

    switch (mid) {
    case LFM_HTP_METHOD_OPEN: {
        if (in_bufs != 2 || out_bufs != 0 || in_h != 0 || out_h != 1 || !args) return AEE_EBADPARM;
        if (args[0].buf.nLen < 4) return AEE_EBADPARM;
        uint32_t uri_len = 0;
        memcpy(&uri_len, args[0].buf.pv, 4);
        const char *uri = (const char *)args[1].buf.pv;
        if (!uri_len || args[1].buf.nLen < uri_len || !uri || uri[uri_len - 1] != '\0') return AEE_EBADPARM;
        remote_handle64 out_handle = 0;
        int rc = lfm_htp_open(uri, &out_handle);
        if (rc == 0) args[2].h64 = out_handle;
        return rc;
    }
    case LFM_HTP_METHOD_CLOSE: {
        if (in_bufs != 0 || out_bufs != 0 || in_h != 1 || out_h != 0 || !args) return AEE_EBADPARM;
        return lfm_htp_close(args[0].h64);
    }
    case LFM_HTP_METHOD_CONFIGURE: {
        if (in_bufs != 2 || out_bufs != 0 || in_h != 0 || out_h != 0 || !args || args[0].buf.nLen < 16) return AEE_EBADPARM;
        uint32_t prim[4];
        memcpy(prim, args[0].buf.pv, sizeof(prim));
        if (args[1].buf.nLen < (size_t)prim[0]) return AEE_EBADPARM;
        return lfm_htp_configure(h, (const uint8 *)args[1].buf.pv, (int)prim[0], prim[1], prim[2], prim[3]);
    }
    case LFM_HTP_METHOD_MAP_WEIGHTS: {
        if (in_bufs != 1 || out_bufs != 0 || in_h != 0 || out_h != 0 || !args || args[0].buf.nLen < 12) return AEE_EBADPARM;
        uint32_t prim[3];
        memcpy(prim, args[0].buf.pv, sizeof(prim));
        return lfm_htp_map_weights(h, (int32)prim[0], prim[1], prim[2]);
    }
    case LFM_HTP_METHOD_RUN:
    case LFM_HTP_METHOD_PREFILL_BEGIN: {
        if (in_bufs != 2 || out_bufs != 1 || in_h != 0 || out_h != 0 || !args || args[0].buf.nLen < 12) return AEE_EBADPARM;
        uint32_t prim[3];
        memcpy(prim, args[0].buf.pv, sizeof(prim));
        if (args[1].buf.nLen / 4 < (size_t)prim[0] || args[2].buf.nLen / 4 < (size_t)prim[2]) return AEE_EBADPARM;
        if (mid == LFM_HTP_METHOD_RUN) {
            return lfm_htp_run(h, (const uint32 *)args[1].buf.pv, (int)prim[0], prim[1], (uint32 *)args[2].buf.pv, (int)prim[2]);
        }
        return lfm_htp_prefill_begin(h, (const uint32 *)args[1].buf.pv, (int)prim[0], prim[1], (uint32 *)args[2].buf.pv, (int)prim[2]);
    }
    case LFM_HTP_METHOD_RESET: {
        if (in_bufs != 0 || out_bufs != 0 || in_h != 0 || out_h != 0) return AEE_EBADPARM;
        return lfm_htp_reset(h);
    }
    case LFM_HTP_METHOD_SNAPSHOT: {
        if (in_bufs != 1 || out_bufs != 3 || in_h != 0 || out_h != 0 || !args || args[0].buf.nLen < 12) return AEE_EBADPARM;
        uint32_t prim[3];
        memcpy(prim, args[0].buf.pv, sizeof(prim));
        if (args[1].buf.nLen / 4 < (size_t)prim[0] || args[2].buf.nLen / 4 < (size_t)prim[1] || args[3].buf.nLen / 4 < (size_t)prim[2]) return AEE_EBADPARM;
        return lfm_htp_snapshot(h, (float *)args[1].buf.pv, (int)prim[0], (float *)args[2].buf.pv, (int)prim[1], (float *)args[3].buf.pv, (int)prim[2]);
    }
    case LFM_HTP_METHOD_MATMUL: {
        if (in_bufs != 2 || out_bufs != 2 || in_h != 0 || out_h != 0 || !args || args[0].buf.nLen < 24) return AEE_EBADPARM;
        uint32_t prim[6];
        memcpy(prim, args[0].buf.pv, sizeof(prim));
        if (args[1].buf.nLen / 4 < (size_t)prim[1] || args[2].buf.nLen / 4 < (size_t)prim[2] || args[3].buf.nLen / 4 < (size_t)prim[5]) return AEE_EBADPARM;
        return lfm_htp_matmul(h, prim[0], (const float *)args[1].buf.pv, (int)prim[1], (float *)args[2].buf.pv, (int)prim[2], prim[3], prim[4], (uint32 *)args[3].buf.pv, (int)prim[5]);
    }
    case LFM_HTP_METHOD_INFO:
    case LFM_HTP_METHOD_COMPACT_Q4_INFO: {
        if (in_bufs != 1 || out_bufs != 1 || in_h != 0 || out_h != 0 || !args || args[0].buf.nLen < 4) return AEE_EBADPARM;
        uint32_t len = 0;
        memcpy(&len, args[0].buf.pv, 4);
        if (args[1].buf.nLen / 4 < (size_t)len) return AEE_EBADPARM;
        if (mid == LFM_HTP_METHOD_INFO) return lfm_htp_info(h, (uint32 *)args[1].buf.pv, (int)len);
        return lfm_htp_compact_q4_info(h, (uint32 *)args[1].buf.pv, (int)len);
    }
    case LFM_HTP_METHOD_TUNE:
    case LFM_HTP_METHOD_BACKEND_OPTIONS: {
        if (in_bufs != 1 || out_bufs != 0 || in_h != 0 || out_h != 0 || !args || args[0].buf.nLen < 4) return AEE_EBADPARM;
        uint32_t flags = 0;
        memcpy(&flags, args[0].buf.pv, 4);
        if (mid == LFM_HTP_METHOD_TUNE) return lfm_htp_tune(h, flags);
        return lfm_htp_backend_options(h, flags);
    }
    case LFM_HTP_METHOD_GENERATE: {
        if (in_bufs != 1 || out_bufs != 2 || in_h != 0 || out_h != 0 || !args || args[0].buf.nLen < 16) return AEE_EBADPARM;
        uint32_t prim[4];
        memcpy(prim, args[0].buf.pv, sizeof(prim));
        if (args[1].buf.nLen / 4 < (size_t)prim[2] || args[2].buf.nLen / 4 < (size_t)prim[3]) return AEE_EBADPARM;
        return lfm_htp_generate(h, prim[0], prim[1], (uint32 *)args[1].buf.pv, (int)prim[2], (uint32 *)args[2].buf.pv, (int)prim[3]);
    }
    case LFM_HTP_METHOD_PREFILL_NEXT: {
        if (in_bufs != 1 || out_bufs != 2 || in_h != 0 || out_h != 0 || !args || args[0].buf.nLen < 8) return AEE_EBADPARM;
        uint32_t prim[2];
        memcpy(prim, args[0].buf.pv, sizeof(prim));
        if (args[1].buf.nLen / 4 < (size_t)prim[0] || args[2].buf.nLen / 4 < (size_t)prim[1]) return AEE_EBADPARM;
        return lfm_htp_prefill_next(h, (uint32 *)args[1].buf.pv, (int)prim[0], (uint32 *)args[2].buf.pv, (int)prim[1]);
    }
    case LFM_HTP_METHOD_PREFILL_SCORE: {
        if (in_bufs != 1 || out_bufs != 2 || in_h != 0 || out_h != 0 || !args || args[0].buf.nLen < 12) return AEE_EBADPARM;
        uint32_t prim[3];
        memcpy(prim, args[0].buf.pv, sizeof(prim));
        if (args[1].buf.nLen / 4 < (size_t)prim[1] || args[2].buf.nLen / 4 < (size_t)prim[2]) return AEE_EBADPARM;
        return lfm_htp_prefill_score(h, prim[0], (float *)args[1].buf.pv, (int)prim[1], (uint32 *)args[2].buf.pv, (int)prim[2]);
    }
    case LFM_HTP_METHOD_DECODE_MAILBOX: {
        if (in_bufs != 2 || out_bufs != 1 || in_h != 0 || out_h != 0 || !args || args[0].buf.nLen < 8) return AEE_EBADPARM;
        uint32_t prim[2];
        memcpy(prim, args[0].buf.pv, sizeof(prim));
        if (args[1].buf.nLen < (size_t)prim[0] || args[2].buf.nLen < (size_t)prim[1] || prim[1] < prim[0]) return AEE_EBADPARM;
        if (args[2].buf.pv != args[1].buf.pv && prim[0] > 0) {
            memmove(args[2].buf.pv, args[1].buf.pv, prim[0]);
        }
        return lfm_htp_decode_mailbox(h, (uint8 *)args[2].buf.pv, (int)prim[1]);
    }
    case LFM_HTP_METHOD_MARK_COMPACT_Q4:
    case LFM_HTP_METHOD_MARK_COMPACT_Q4_NORMAL: {
        if (in_bufs != 2 || out_bufs != 0 || in_h != 0 || out_h != 0 || !args || args[0].buf.nLen < 4) return AEE_EBADPARM;
        uint32_t len = 0;
        memcpy(&len, args[0].buf.pv, 4);
        if (args[1].buf.nLen / 4 < (size_t)len) return AEE_EBADPARM;
        if (mid == LFM_HTP_METHOD_MARK_COMPACT_Q4) return lfm_htp_mark_compact_q4(h, (const uint32 *)args[1].buf.pv, (int)len);
        return lfm_htp_mark_compact_q4_normal(h, (const uint32 *)args[1].buf.pv, (int)len);
    }
    case LFM_HTP_METHOD_SET_SAMPLER: {
        if (in_bufs != 1 || out_bufs != 0 || in_h != 0 || out_h != 0 || !args || args[0].buf.nLen < sizeof(struct lfm_sampler_wire)) return AEE_EBADPARM;
        struct lfm_sampler_wire wire;
        memcpy(&wire, args[0].buf.pv, sizeof(wire));
        return lfm_htp_set_sampler(h, wire.temperature, wire.top_k, wire.top_p, wire.min_p, wire.seed);
    }
    default:
        return AEE_EUNSUPPORTED;
    }
}
