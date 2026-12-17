/* SPDX-License-Identifier: Apache-2.0 */
#ifndef QURT_HVX_H
#define QURT_HVX_H

#include "qurt_consts.h"

#ifdef __cplusplus
extern "C" {
#endif

int qurt_hvx_lock(int lock_mode);
int qurt_hvx_unlock(void);
int qurt_hvx_get_units(void);

#ifdef __cplusplus
}
#endif

#endif /* QURT_HVX_H */
