/* SPDX-License-Identifier: Apache-2.0 */
#ifndef _HEX_CDSP_ERRNO_H
#define _HEX_CDSP_ERRNO_H

extern int *__errno_location(void);
#define errno (*__errno_location())

#define ENOMEM 12
#define EINVAL 22

#endif /* _HEX_CDSP_ERRNO_H */
