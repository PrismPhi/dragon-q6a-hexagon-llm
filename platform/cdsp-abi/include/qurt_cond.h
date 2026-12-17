/* SPDX-License-Identifier: Apache-2.0 */
#ifndef QURT_COND_H
#define QURT_COND_H

#include "qurt_types.h"

#ifdef __cplusplus
extern "C" {
#endif

void qurt_cond_init(qurt_cond_t *cond);
void qurt_cond_destroy(qurt_cond_t *cond);
void qurt_cond_signal(qurt_cond_t *cond);
void qurt_cond_broadcast(qurt_cond_t *cond);
void qurt_cond_wait(qurt_cond_t *cond, qurt_mutex_t *mutex);

#ifdef __cplusplus
}
#endif

#endif /* QURT_COND_H */
