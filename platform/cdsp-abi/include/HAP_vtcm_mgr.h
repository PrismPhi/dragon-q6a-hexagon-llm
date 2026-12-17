/* SPDX-License-Identifier: Apache-2.0 */
/* Clean-room QCS6490 / Hexagon v68 VTCM manager ABI declarations. */
#ifndef HAP_VTCM_MGR_H
#define HAP_VTCM_MGR_H

#ifdef __cplusplus
extern "C" {
#endif

void *HAP_request_VTCM(unsigned int byte_size, unsigned int single_page_flag);
int   HAP_release_VTCM(void *pVA);
int   HAP_query_total_VTCM(unsigned int *page_size, unsigned int *page_count);

#ifdef __cplusplus
}
#endif

#endif /* HAP_VTCM_MGR_H */
