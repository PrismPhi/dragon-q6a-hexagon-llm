/* SPDX-License-Identifier: Apache-2.0 */
#ifndef QURT_HMX_H
#define QURT_HMX_H

#ifdef __cplusplus
extern "C" {
#endif

int qurt_hmx_try_lock(void);
int qurt_hmx_unlock(void);

#ifdef __cplusplus
}
#endif

#endif /* QURT_HMX_H */
