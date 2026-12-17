/* SPDX-License-Identifier: Apache-2.0 */
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include "remote.h"

int main(void) {
    struct remote_rpc_control_unsigned_module pd = { .domain = CDSP_DOMAIN_ID, .enable = 1 };
    int rc = remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &pd, sizeof(pd));
    printf("session_control=%#x\n", rc);
    if (rc) return 1;

    remote_handle64 h = 0;
    rc = remote_handle64_open("file:///libdsp_smoke_skel.so?dsp_smoke_skel_handle_invoke&_modver=1.0" CDSP_DOMAIN, &h);
    printf("open=%#x\n", rc);
    if (rc) return 2;

    static const uint32_t cases[][2] = { {1, 1}, {2, 3}, {7, 1}, {0, 3} };
    unsigned total_matched = 0;
    unsigned total_elems = 0;

    for (unsigned i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        uint32_t factors[2] = { cases[i][0], cases[i][1] };
        uint32_t diag[4] = {0};
        uint16_t tile[1024];
        memset(tile, 0xff, sizeof(tile));

        remote_arg args[3] = {
            { .buf = { factors, sizeof(factors) } },
            { .buf = { diag, sizeof(diag) } },
            { .buf = { tile, sizeof(tile) } }
        };
        rc = remote_handle64_invoke(h, REMOTE_SCALARS_MAKE(2, 1, 2), args);
        unsigned expected = 32u * factors[0] * factors[1];
        unsigned matched = 0, minv = 65535u, maxv = 0u;
        for (unsigned j = 0; j < 1024u; ++j) {
            if (tile[j] == expected) matched++;
            if (tile[j] < minv) minv = tile[j];
            if (tile[j] > maxv) maxv = tile[j];
        }
        total_matched += matched;
        total_elems += 1024u;
        printf("case=%u rc=%#x a=%u w=%u expected=%u min=%u max=%u matched=%u/1024 pwr_bytes=%u vtcm=%u us=%u clk_mhz=%u\n",
               i, rc, factors[0], factors[1], expected, minv, maxv, matched, diag[0], diag[1], diag[2], diag[3]);
        if (rc || matched != 1024u || diag[0] != 120u) {
            remote_handle64_close(h);
            return 3;
        }
    }

    int crc = remote_handle64_close(h);
    printf("close=%#x total_matched=%u/%u\n", crc, total_matched, total_elems);
    return (rc || crc || total_matched != 4096u) ? 4 : 0;
}
