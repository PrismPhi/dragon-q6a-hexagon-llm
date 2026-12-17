/* SPDX-License-Identifier: Apache-2.0 */
/* Clean-room QCS6490 / Hexagon v68 QuRT constants. */
#ifndef QURT_CONSTS_H
#define QURT_CONSTS_H

#define QURT_EOK 0

#define QURT_THREAD_ATTR_NAME_MAXLEN         16
#define QURT_THREAD_ATTR_BUS_PRIO_DEFAULT    255
#define QURT_THREAD_ATTR_TIMETEST_ID_DEFAULT (-2)
#define QURT_THREAD_ATTR_CREATE_DETACHED     0
#define QURT_THREAD_ATTR_CREATE_JOINABLE     1

#define QURT_HVX_MODE_64B                    0
#define QURT_HVX_MODE_128B                   1

#define QURT_MEM_CACHE_FLUSH                 0
#define QURT_MEM_CACHE_INVALIDATE            1
#define QURT_MEM_CACHE_FLUSH_INVALIDATE      2
#define QURT_MEM_CACHE_FLUSH_ALL             3
#define QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL  4
#define QURT_MEM_ICACHE                      0
#define QURT_MEM_DCACHE                      1

#define QURT_PMUCNT0                         0
#define QURT_PMUCNT1                         1
#define QURT_PMUCNT2                         2
#define QURT_PMUCNT3                         3
#define QURT_PMUCFG                          4
#define QURT_PMUEVTCFG                       5
#define QURT_PMUCNT4                         6
#define QURT_PMUCNT5                         7
#define QURT_PMUCNT6                         8
#define QURT_PMUCNT7                         9
#define QURT_PMUEVTCFG1                      10

#endif /* QURT_CONSTS_H */
