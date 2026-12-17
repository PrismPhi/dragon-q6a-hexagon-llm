/* SPDX-License-Identifier: Apache-2.0 */
#ifndef Q6_RUNTIME_PROFILE_H
#define Q6_RUNTIME_PROFILE_H

/* Validated LFM3-1.7B runtime profile on Hexagon v68.
 * Preserves official quantized codes, group scales, A8 activation policy,
 * and F16-rounded KV precision. */
#define Q6_RUNTIME_VERSION "0.1.0"

/* Base tuning profile (1409259448u, including L2 attention/LM-head prefetch and dual-HVX quant);
 * caller supplies KV/F32-activation and diagnostic HMX flags. */
#define Q6_RUNTIME_TUNING_BASE 0x53ff97b8u

/* Guarded quantizer, tiled GQA attention with ordered SF reduction,
 * paired scalar-HMX producer / dual-HVX consumer FIFO, and resident scale panels. */
#define Q6_RUNTIME_BACKEND_DEFAULT 0x100a0063u
#define Q6_RUNTIME_PREFILL_DEFAULT 128u

#endif /* Q6_RUNTIME_PROFILE_H */
