/* SPDX-License-Identifier: Apache-2.0 */
#ifndef QURT_TIMER_H
#define QURT_TIMER_H

#ifdef __cplusplus
extern "C" {
#endif

int qurt_timer_sleep(unsigned long long duration);
int qurt_sleep(unsigned long long duration);

#ifdef __cplusplus
}
#endif

#endif /* QURT_TIMER_H */
