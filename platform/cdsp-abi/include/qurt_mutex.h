/* SPDX-License-Identifier: Apache-2.0 */
#ifndef QURT_MUTEX_H
#define QURT_MUTEX_H

#include "qurt_types.h"

#ifdef __cplusplus
extern "C" {
#endif

void qurt_mutex_init(qurt_mutex_t *lock);
void qurt_mutex_destroy(qurt_mutex_t *lock);
void qurt_mutex_lock(qurt_mutex_t *lock);
void qurt_mutex_unlock(qurt_mutex_t *lock);
int  qurt_mutex_try_lock(qurt_mutex_t *lock);

#ifdef __cplusplus
}
#endif

#endif /* QURT_MUTEX_H */
