/* SPDX-License-Identifier: Apache-2.0 */
#ifndef QURT_PMU_H
#define QURT_PMU_H

#include "qurt_consts.h"

#ifdef __cplusplus
extern "C" {
#endif

void         qurt_pmu_set(int reg_id, unsigned int reg_value);
unsigned int qurt_pmu_get(int reg_id);
void         qurt_pmu_enable(int enable);

#ifdef __cplusplus
}
#endif

#endif /* QURT_PMU_H */
