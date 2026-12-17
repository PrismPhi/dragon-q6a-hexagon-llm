/* SPDX-License-Identifier: Apache-2.0 */
/* Clean-room QCS6490 / Hexagon v68 firmware power ABI declarations. */
#ifndef HAP_POWER_H
#define HAP_POWER_H

#include <stddef.h>
#include <stdint.h>

#ifndef TRUE
#define TRUE 1
#endif
#ifndef FALSE
#define FALSE 0
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    HAP_power_set_mips_bw = 1,
    HAP_power_set_HVX     = 2,
    HAP_power_set_apptype = 3,
    HAP_power_set_DCVS_v3 = 12,
    HAP_power_set_HMX     = 13,
    HAP_power_set_HMX_v2  = 16
} HAP_power_request_type_t;

typedef enum {
    HAP_power_get_max_mips   = 0,
    HAP_power_get_max_bus_bw = 2,
    HAP_power_get_clk_Freq   = 4
} HAP_power_response_type_t;

#define HAP_POWER_COMPUTE_CLIENT_CLASS 4

#define HAP_DCVS_VCORNER_DISABLE 0
#define HAP_DCVS_VCORNER_MAX     255
#define HAP_DCVS_EXP_VCORNER_MAX 255
#define HAP_CLK_PERF_HIGH        1

typedef struct {
    uint8_t  target_corner;
    uint8_t  min_corner;
    uint8_t  max_corner;
    uint8_t  _pad0;
    uint32_t param1;
    uint32_t param2;
    uint32_t param3;
} HAP_dcvs_clock_params_t;

typedef struct {
    int32_t  type;
    uint32_t _pad_align8;
    union {
        struct {
            uint8_t power_up;
        } hvx;
        struct {
            uint8_t power_up;
        } hmx;
        struct {
            uint8_t set_power;
            uint8_t power_up;
            uint8_t set_clock;
            uint8_t target_corner;
            uint8_t min_corner;
            uint8_t max_corner;
            uint8_t perf_mode;
        } hmx_v2;
        uint32_t apptype;
        struct {
            uint8_t  set_mips;
            uint8_t  _p0[3];
            uint32_t mipsPerThread;
            uint32_t mipsTotal;
            uint8_t  set_bus_bw;
            uint8_t  _p1[3];
            uint64_t bwBytePerSec;
            uint16_t busbwUsagePercentage;
            uint16_t _p2;
            uint8_t  set_latency;
            uint8_t  _p3[3];
            int32_t  latency;
        } mips_bw;
        struct {
            uint8_t                 set_dcvs_enable;
            uint8_t                 dcvs_enable;
            uint8_t                 _p0[2];
            uint32_t                dcvs_option;
            uint8_t                 set_core_params;
            uint8_t                 _p1[3];
            HAP_dcvs_clock_params_t core_params;
            uint8_t                 set_bus_params;
            uint8_t                 _p2[3];
            HAP_dcvs_clock_params_t bus_params;
            uint8_t                 _reserved_v3[28];
            uint8_t                 set_sleep_disable;
            uint8_t                 sleep_disable;
            uint8_t                 _tail[26];
        } dcvs_v3;
        uint8_t  _raw[112];
        uint64_t _align8;
    };
} HAP_power_request_t;

typedef struct {
    int32_t  type;
    uint32_t _pad_align8;
    union {
        uint32_t max_mips;
        uint64_t max_bus_bw;
        uint32_t clkFreqHz;
    };
} HAP_power_response_t;

_Static_assert(sizeof(HAP_dcvs_clock_params_t) == 16, "HAP_dcvs_clock_params_t must be 16 bytes");
_Static_assert(sizeof(HAP_power_request_t) == 120, "HAP_power_request_t must be 120 bytes");
_Static_assert(offsetof(HAP_power_request_t, hvx.power_up) == 0x08, "hvx.power_up offset");
_Static_assert(offsetof(HAP_power_request_t, hmx.power_up) == 0x08, "hmx.power_up offset");
_Static_assert(offsetof(HAP_power_request_t, apptype) == 0x08, "apptype offset");
_Static_assert(offsetof(HAP_power_request_t, mips_bw.set_bus_bw) == 0x14, "mips_bw.set_bus_bw offset");
_Static_assert(offsetof(HAP_power_request_t, mips_bw.bwBytePerSec) == 0x18, "mips_bw.bwBytePerSec offset");
_Static_assert(offsetof(HAP_power_request_t, mips_bw.busbwUsagePercentage) == 0x20, "mips_bw.busbwUsagePercentage offset");
_Static_assert(offsetof(HAP_power_request_t, dcvs_v3.set_dcvs_enable) == 0x08, "dcvs_v3.set_dcvs_enable offset");
_Static_assert(offsetof(HAP_power_request_t, dcvs_v3.dcvs_enable) == 0x09, "dcvs_v3.dcvs_enable offset");
_Static_assert(offsetof(HAP_power_request_t, dcvs_v3.set_core_params) == 0x10, "dcvs_v3.set_core_params offset");
_Static_assert(offsetof(HAP_power_request_t, dcvs_v3.core_params) == 0x14, "dcvs_v3.core_params offset");
_Static_assert(offsetof(HAP_power_request_t, dcvs_v3.set_bus_params) == 0x24, "dcvs_v3.set_bus_params offset");
_Static_assert(offsetof(HAP_power_request_t, dcvs_v3.bus_params) == 0x28, "dcvs_v3.bus_params offset");
_Static_assert(offsetof(HAP_power_request_t, dcvs_v3.set_sleep_disable) == 0x54, "dcvs_v3.set_sleep_disable offset");
_Static_assert(offsetof(HAP_power_request_t, dcvs_v3.sleep_disable) == 0x55, "dcvs_v3.sleep_disable offset");
_Static_assert(sizeof(HAP_power_response_t) == 16, "HAP_power_response_t must be 16 bytes");
_Static_assert(offsetof(HAP_power_response_t, max_bus_bw) == 0x08, "max_bus_bw offset");
_Static_assert(offsetof(HAP_power_response_t, clkFreqHz) == 0x08, "clkFreqHz offset");

int HAP_power_set(void *context, HAP_power_request_t *request);
int HAP_power_get(void *context, HAP_power_response_t *response);
int HAP_power_destroy_client(void *context) __attribute__((weak));

#ifdef __cplusplus
}
#endif

#endif /* HAP_POWER_H */
