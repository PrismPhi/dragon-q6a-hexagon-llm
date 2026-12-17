/* SPDX-License-Identifier: Apache-2.0 */
/* Stub declarations for v73+ compute_res symbols guarded out on Hexagon v68. */
#ifndef HAP_COMPUTE_RES_H
#define HAP_COMPUTE_RES_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint64_t _opaque[16];
} compute_res_attr_t;

int  HAP_compute_res_query_VTCM(unsigned int client_id, unsigned int *total_bytes, unsigned int *avail_bytes, unsigned int *max_page, unsigned int *pages);
void HAP_compute_res_attr_init(compute_res_attr_t *attr);
void HAP_compute_res_attr_set_serialize(compute_res_attr_t *attr, int serialize);
void HAP_compute_res_attr_set_cache_mode(compute_res_attr_t *attr, int cache_mode);
void HAP_compute_res_attr_set_vtcm_param_v2(compute_res_attr_t *attr, unsigned int size, unsigned int min_size, unsigned int page_size);
void HAP_compute_res_attr_set_release_callback(compute_res_attr_t *attr, int (*cb)(unsigned int, void *), void *ctx);
void HAP_compute_res_attr_set_hmx_param(compute_res_attr_t *attr, int enable);
unsigned int HAP_compute_res_acquire(compute_res_attr_t *attr, unsigned int timeout_us);
int  HAP_compute_res_acquire_cached(unsigned int rctx, unsigned int timeout_us);
int  HAP_compute_res_release_cached(unsigned int rctx);
int  HAP_compute_res_release(unsigned int rctx);
int  HAP_compute_res_attr_get_vtcm_ptr_v2(compute_res_attr_t *attr, void **ptr, unsigned int *size);
int  HAP_compute_res_update_priority(unsigned int rctx, int priority);
int  HAP_compute_res_hmx_lock(unsigned int rctx);
int  HAP_compute_res_hmx_unlock(unsigned int rctx);

#ifdef __cplusplus
}
#endif

#endif /* HAP_COMPUTE_RES_H */
