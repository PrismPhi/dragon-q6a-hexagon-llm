#pragma once
#include <stddef.h>
#include <stdint.h>
#include "htp-ops.h"

#define BONSAI_MAILBOX_MAGIC 0x42585031u
#define BONSAI_MAILBOX_BYTES 4096
#define BONSAI_MAILBOX_RUN 1u
#define BONSAI_MAILBOX_STOP 2u

struct bonsai_mailbox {
    volatile uint32_t magic, request_seq, command;
    uint32_t input_padding[29];
    volatile uint32_t running, started_seq, complete_seq, api_status;
    uint32_t output_padding[28];
    struct htp_opbatch_rsp response;
} __attribute__((aligned(128)));

#if defined(__cplusplus)
static_assert(offsetof(bonsai_mailbox,running)==128 && offsetof(bonsai_mailbox,response)==256,"Mailbox cache-line ownership");
static_assert(sizeof(bonsai_mailbox)<=BONSAI_MAILBOX_BYTES,"Mailbox allocation");
#else
_Static_assert(offsetof(struct bonsai_mailbox,running)==128 && offsetof(struct bonsai_mailbox,response)==256,"Mailbox cache-line ownership");
_Static_assert(sizeof(struct bonsai_mailbox)<=BONSAI_MAILBOX_BYTES,"Mailbox allocation");
#endif
