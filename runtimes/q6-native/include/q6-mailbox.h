#ifndef Q6_MAILBOX_H
#define Q6_MAILBOX_H

#include <stddef.h>
#include <stdint.h>

#define Q6_MAILBOX_MAGIC 0x4C464D42u
#define Q6_MAILBOX_CMD_NONE 0u
#define Q6_MAILBOX_CMD_STEP 1u
#define Q6_MAILBOX_CMD_STOP 2u

struct q6_mailbox {
    /* Cacheline 0 (128B): written by host, invalidated & read by DSP */
    uint32_t magic;
    uint32_t command;
    uint32_t request_seq;
    uint32_t token;
    uint32_t want_logits;
    uint32_t pad0[27];

    /* Cacheline 1 (128B): written & flushed by DSP, invalidated & read by host */
    uint32_t running;
    uint32_t started_seq;
    uint32_t complete_seq;
    uint32_t api_status;
    uint32_t pad1[28];

    /* Cacheline 2+ (384B): written & flushed by DSP before complete_seq */
    uint32_t stats[84];
    uint32_t pad2[12];
};

#define Q6_MAILBOX_BYTES ((uint32_t)sizeof(struct q6_mailbox))

#ifdef __cplusplus
static_assert(offsetof(struct q6_mailbox, running) == 128, "mailbox line 1 alignment");
static_assert(offsetof(struct q6_mailbox, stats) == 256, "mailbox stats alignment");
static_assert(sizeof(struct q6_mailbox) % 128 == 0, "mailbox size alignment");
#else
_Static_assert(offsetof(struct q6_mailbox, running) == 128, "mailbox line 1 alignment");
_Static_assert(offsetof(struct q6_mailbox, stats) == 256, "mailbox stats alignment");
_Static_assert(sizeof(struct q6_mailbox) % 128 == 0, "mailbox size alignment");
#endif

#endif
