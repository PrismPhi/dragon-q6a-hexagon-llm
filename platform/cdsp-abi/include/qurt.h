/* SPDX-License-Identifier: Apache-2.0 */
/* Umbrella header for clean-room QCS6490 / Hexagon v68 QuRT ABI declarations. */
#ifndef QURT_H
#define QURT_H

#include "qurt_types.h"
#include "qurt_consts.h"
#include "qurt_thread.h"
#include "qurt_mutex.h"
#include "qurt_cond.h"
#include "qurt_futex.h"
#include "qurt_hmx.h"
#include "qurt_hvx.h"
#include "qurt_memory.h"
#include "qurt_timer.h"
#include "qurt_pmu.h"

#ifdef __cplusplus
extern "C" {
#endif

int qurt_sysenv_get_max_hw_threads(qurt_sysenv_max_hthreads_t *mhwt);

#ifdef __cplusplus
}
#endif

#endif /* QURT_H */
