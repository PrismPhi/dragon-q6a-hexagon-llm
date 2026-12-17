/* SPDX-License-Identifier: Apache-2.0 */
#include "remote.h"
#include "AEEStdErr.h"
#include "HAP_power.h"
#include "HAP_vtcm_mgr.h"
#include "HAP_perf.h"
#include "qurt.h"
#include "hmx_v68_inline.h"

#include <stdlib.h>
#include <string.h>

static unsigned g_power_client = 0;
enum { DSP_SMOKE_HANDLE_ID = 0x48534d4bu };

struct hmx_worker_ctx {
    qurt_mutex_t lock;
    qurt_cond_t  cond;
    int          done;
    int          status;
    uint32_t     factor_a;
    uint32_t     factor_w;
    uint32_t     vtcm_total;
    uint16_t     out_tile[1024];
};

static int verify_power_payload_layout(void) {
    HAP_power_request_t req_on;
    memset(&req_on, 0, sizeof(req_on));
    req_on.type = HAP_power_set_HMX;
    req_on.hmx.power_up = TRUE;
    const uint8_t *raw = (const uint8_t *)&req_on;
    static const uint8_t expected_prefix[12] = {
        0x0d, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00,
        0x01, 0x00, 0x00, 0x00
    };
    if (sizeof(req_on) != 120) return -1;
    if (memcmp(raw, expected_prefix, 12) != 0) return -2;
    for (size_t i = 12; i < 120; ++i) {
        if (raw[i] != 0) return -3;
    }
    HAP_power_request_t req_off;
    memset(&req_off, 0, sizeof(req_off));
    req_off.type = HAP_power_set_HMX;
    req_off.hmx.power_up = FALSE;
    const uint8_t *raw_off = (const uint8_t *)&req_off;
    if (raw_off[0] != 0x0d) return -4;
    for (size_t i = 1; i < 120; ++i) {
        if (raw_off[i] != 0) return -5;
    }
    return 0;
}

static void hmx_worker_entry(void *arg) {
    struct hmx_worker_ctx *ctx = (struct hmx_worker_ctx *)arg;
    unsigned char *scratch = (unsigned char *)HAP_request_VTCM(65536, 1);
    int rc = 0;
    if (!scratch) {
        rc = AEE_ENOMEMORY;
    } else {
        volatile uint16_t *activations = (volatile uint16_t *)(scratch + 0);
        volatile uint8_t  *weights     = (volatile uint8_t *)(scratch + 2048);
        volatile uint16_t *tile        = (volatile uint16_t *)(scratch + 4096);
        volatile uint32_t *bias        = (volatile uint32_t *)(scratch + 8192);

        for (unsigned i = 0; i < 1024; ++i) {
            activations[i] = (uint16_t)ctx->factor_a;
            weights[i] = (uint8_t)ctx->factor_w;
            tile[i] = 0xbeef;
        }
        for (unsigned i = 0; i < 64; ++i) {
            bias[i] = (i < 32) ? 0x2000u : 0u;
        }

        rc = qurt_hmx_try_lock();
        if (rc == 0) {
            HEX_HMX_BIAS((const void *)(scratch + 8192));
            HEX_HMX_CLRACC();
            HEX_HMX_MPY_UB_B((const void *)(scratch + 0), (const void *)(scratch + 2048), 2047u);
            HEX_HMX_SHL16();
            HEX_HMX_STORE_UH((void *)(scratch + 4096), 0u);
            for (unsigned i = 0; i < 1024; ++i) {
                ctx->out_tile[i] = tile[i];
            }
            int urc = qurt_hmx_unlock();
            if (urc != 0) rc = urc;
        }
        int rrc = HAP_release_VTCM(scratch);
        if (rc == 0 && rrc != 0) rc = rrc;
    }

    qurt_mutex_lock(&ctx->lock);
    ctx->status = rc;
    ctx->done = 1;
    qurt_cond_signal(&ctx->cond);
    qurt_mutex_unlock(&ctx->lock);
}

static int run_smoke_matrix(remote_arg *args) {
    if (!args || args[0].buf.nLen != 8 || args[1].buf.nLen != 16 ||
        args[2].buf.nLen != 1024 * sizeof(uint16_t)) {
        return AEE_EBADPARM;
    }
    const uint32_t *factors = (const uint32_t *)args[0].buf.pv;
    uint32_t *diag = (uint32_t *)args[1].buf.pv;
    uint16_t *out = (uint16_t *)args[2].buf.pv;

    int layout_rc = verify_power_payload_layout();
    if (layout_rc != 0) return layout_rc;

    unsigned int page_size = 0, page_count = 0;
    int rc = HAP_query_total_VTCM(&page_size, &page_count);
    if (rc != 0) return rc;
    uint32_t vtcm_total = page_size * page_count;

    HAP_power_request_t p;
    memset(&p, 0, sizeof(p));
    p.type = HAP_power_set_apptype;
    p.apptype = HAP_POWER_COMPUTE_CLIENT_CLASS;
    rc = HAP_power_set(&g_power_client, &p);
    if (rc != 0) return rc;

    memset(&p, 0, sizeof(p));
    p.type = HAP_power_set_HVX;
    p.hvx.power_up = TRUE;
    rc = HAP_power_set(&g_power_client, &p);
    if (rc != 0) return rc;

    memset(&p, 0, sizeof(p));
    p.type = HAP_power_set_HMX;
    p.hmx.power_up = TRUE;
    rc = HAP_power_set(&g_power_client, &p);
    if (rc != 0) return rc;

    struct hmx_worker_ctx *wctx = (struct hmx_worker_ctx *)calloc(1, sizeof(*wctx));
    void *stack = memalign(128, 16384);
    if (!wctx || !stack) {
        free(stack);
        free(wctx);
        memset(&p, 0, sizeof(p));
        p.type = HAP_power_set_HMX;
        p.hmx.power_up = FALSE;
        HAP_power_set(&g_power_client, &p);
        return AEE_ENOMEMORY;
    }

    wctx->factor_a = factors[0];
    wctx->factor_w = factors[1];
    wctx->vtcm_total = vtcm_total;
    qurt_mutex_init(&wctx->lock);
    qurt_cond_init(&wctx->cond);

    int prio = qurt_thread_get_priority(qurt_thread_get_id());
    if (prio < 1) prio = 1;
    if (prio > 254) prio = 254;

    qurt_thread_attr_t attr = {
        .name = "smoke-hmx",
        .priority = (unsigned short)prio,
        .bus_priority = QURT_THREAD_ATTR_BUS_PRIO_DEFAULT,
        .timetest_id = (unsigned short)QURT_THREAD_ATTR_TIMETEST_ID_DEFAULT,
        .stack_size = 16384,
        .stack_addr = stack,
        .detach_state = QURT_THREAD_ATTR_CREATE_JOINABLE,
    };

    qurt_thread_t tid = 0;
    uint64_t t0 = HAP_perf_get_time_us();
    rc = qurt_thread_create(&tid, &attr, hmx_worker_entry, wctx);
    if (rc == 0) {
        qurt_mutex_lock(&wctx->lock);
        while (!wctx->done) {
            qurt_cond_wait(&wctx->cond, &wctx->lock);
        }
        rc = wctx->status;
        qurt_mutex_unlock(&wctx->lock);

        int jstatus = 0;
        int jrc = qurt_thread_join(tid, &jstatus);
        if (rc == 0 && jrc != 0) rc = jrc;
    }
    uint64_t elapsed_us = HAP_perf_get_time_us() - t0;

    if (rc == 0) {
        memcpy(out, wctx->out_tile, sizeof(wctx->out_tile));
    }

    qurt_cond_destroy(&wctx->cond);
    qurt_mutex_destroy(&wctx->lock);
    free(stack);
    free(wctx);

    memset(&p, 0, sizeof(p));
    p.type = HAP_power_set_HMX;
    p.hmx.power_up = FALSE;
    int off_hmx = HAP_power_set(&g_power_client, &p);

    memset(&p, 0, sizeof(p));
    p.type = HAP_power_set_HVX;
    p.hvx.power_up = FALSE;
    int off_hvx = HAP_power_set(&g_power_client, &p);

    HAP_power_response_t resp;
    memset(&resp, 0, sizeof(resp));
    resp.type = HAP_power_get_clk_Freq;
    uint32_t clk_mhz = 0;
    if (HAP_power_get(&g_power_client, &resp) == 0) {
        clk_mhz = resp.clkFreqHz / 1000000u;
    }

    diag[0] = sizeof(HAP_power_request_t);
    diag[1] = vtcm_total;
    diag[2] = (uint32_t)elapsed_us;
    diag[3] = clk_mhz;

    if (rc != 0) return rc;
    if (off_hmx != 0) return off_hmx;
    return off_hvx;
}

__attribute__((visibility("default")))
int dsp_smoke_skel_handle_invoke(remote_handle64 handle, uint32_t sc, remote_arg *args) {
    if (sc == REMOTE_SCALARS_MAKEX(0, 0, 2, 0, 0, 1) && args) {
        args[2].h64 = DSP_SMOKE_HANDLE_ID;
        return AEE_SUCCESS;
    }
    if (sc == REMOTE_SCALARS_MAKEX(0, 1, 0, 0, 1, 0) && args && args[0].h64 == DSP_SMOKE_HANDLE_ID) {
        if (HAP_power_destroy_client) {
            HAP_power_destroy_client(&g_power_client);
        }
        return AEE_SUCCESS;
    }
    if (handle != DSP_SMOKE_HANDLE_ID || !args) {
        return AEE_EBADPARM;
    }
    if (sc == REMOTE_SCALARS_MAKEX(0, 2, 1, 2, 0, 0)) {
        return run_smoke_matrix(args);
    }
    return AEE_EUNSUPPORTED;
}
