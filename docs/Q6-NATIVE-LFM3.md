# `q6-native` Runtime Architecture — LFM3-1.7B on Hexagon v68

[日本語版 (Q6-NATIVE-LFM3.ja.md)](Q6-NATIVE-LFM3.ja.md)

`runtimes/q6-native/` is a standalone C/C++ inference engine designed for Qualcomm QCS6490 Hexagon v68 (128-byte Dual HVX + Integer HMX). In `v0.1.0`, it executes **Liquid AI LFM3-1.7B (`QAD-Q4_0`)** causal text generation on the cDSP without depending on QNN or `llama.cpp`.

---

## 1. Model Topology and Host/cDSP Division

LFM3-1.7B (`hidden = 2048`, `ffn = 7680`, `vocab = 128,000`, `24` layers) interleaves **13 gated 7-tap depthwise ShortConv layers** with **11 Grouped-Query Attention (`16` query heads : `4` KV heads, `head_dim = 128`) layers** (`6` full-context global attention + `5` sliding-window `256`-token attention layers, with sandwich RMSNorm and SwiGLU FFN):

- **ARM64 Host (`lfm-run` + Python CLI)**:
  - Performs read-only `mmap` validation of the tiled `Q6M1` container (`1,245,912,704` B), allocates six DMA shards (`45 KiB – 328 MiB` each) via `rpcmem_alloc`, and maps them into the cDSP address space (`fastrpc_mmap` with `FASTRPC_MAP_FD`).
  - Handles BPE tokenization, Jinja chat-template rendering, prefix KV + ShortConv state reuse across conversation turns, and character-level Unicode terminal streaming.
  - Drives single-token decode steps over a 64-byte cache-line-aligned **shared-memory FastRPC mailbox** (`q6-mailbox.h`, explicit `dc cvac` / `dc civac` maintenance on ARM64) with a 50 µs host sleep loop, keeping ARM CPU utilization around **3.3% of a single core**.
- **Hexagon v68 cDSP (`liblfm_htp_skel.so`)**:
  - Executes the forward pass and token selection on the cDSP: token embedding lookup, all 24 ShortConv / GQA / SwiGLU layers, the 128,000-vocabulary tied LM head, and both greedy `argmax` and stochastic sampling (`temperature`, `min_p`, `top_p`, `top_k`, `splitmix64` `seed`) without transferring 512 KiB FP32 logits back to the host on normal turns.

---

## 2. Reversible Weight Layouts and Memory Bandwidth Reduction

### 2.1 Tiled `Q6M1` Container and Paired Compact Q4 Shard Layout
1. **First-run GGUF repacking (`pack-model.py` + `libq6-pack.so`)**:
   - Reorganizes the official `LFM3-1.7B-QAD-Q4_0.gguf` tensors into 32-output-row, 128-byte aligned tiles without requantizing weights (`Q4_0` group size 32; `Q6_K` tied embedding/LM head group size 16; depthwise ShortConv weights transposed for contiguous channel vectorization). All 287 tensors (1,728,801,600 parameters) match reference `gguf.dequantize` F32 values.
2. **Load-time reversible compact Q4 pairing (`640 B` → `576 B` per block)**:
   - For sessions with `context <= 4096`, `lfm-run` pairs adjacent 32-element Q4 blocks inside the private RPC DMA shard, packing `512 B` of 4-bit codes with their original 16-bit binary16 scales (`576 B/block` instead of `640 B/block`) across 152 normal-exponent Q4 matrices and verifying every code byte and round-trip F32 scale bit at load time.
   - This saves **91.4 MB of DDR weight reads per decoded token** while sharing a single representation between prefill and decode.
   - For long-context sessions (`context > 4096`), compact Q4 pairing is applied only to the 24 large `2048 × 7680` FFN-down matrices (saving **23.6 MB/token**) so the 32-bit cDSP user PD retains contiguous virtual address space for long-context FP16 Key mirrors, HMX FlashAttention KV blocks, and the 250 MiB LM-head cache.

### 2.2 Reversible 250 MiB 6-Bit Tied LM-Head Cache
- The 128,000-vocabulary tied `token_embd.weight` / `output.weight` tensor (`Q6_K`, `327.68 MB` in INT8-padded tile format) accounts for ~22% of single-token decode traffic.
- On first LM-head execution, Dual-HVX workers build a 64 KiB-aligned **250 MiB (`262,144,000` B)** reversible 6-bit split cache (`384 B` packed codes + `128 B` F32 subgroup scales = `512 B/block`), verify all 262.1M codes and 16.38M scales against the source mapping, and reduce LM-head DDR reads by **20%** on every token via the exact INT32 identity `-32 * sum(a) + dot(low4, a) + 16 * dot(high2, a)`.

---

## 3. VTCM Partitioning, Multi-Tier Attention, and On-cDSP Sampling

QCS6490 provides **2,097,152 bytes (2 MiB)** of tightly coupled VTCM. At `batch = 128`, `q6-native` allocates up to **99.4% (`2,085,120` B)** of VTCM so HMX scratch panels stay on-chip:

| VTCM Region (`batch = 128`, `K = 7680` split into two 64-query tiles) | Bytes |
|---|---:|
| 13-layer ShortConv ring state (`6 × 2048 × FP32` per conv layer) | `638,976` |
| Packed HMX activations (`2` query tiles) | `983,040` |
| Resident HMX weight panel (`W4` expanded + FP16 panel scales) | `143,360` |
| HMX INT16 partial products (`2,048`-byte aligned raw stores) | `286,720` |
| HVX QFloat accumulators + HMX bias vector | `33,024` |
| Unallocated tail (< 1 K32 tile) | `12,032` |

### 3.1 Linear, Activation, and Three-Tier Attention Dispatch
- **Scalar-HMX Producer / Dual-HVX Consumer FIFO (`q6-g32-producer.c`, `q6-g32-scale.c`)**: A scalar worker (`-mno-hvx -mhmx`) streams `W4 × A8 -> INT16` HMX tiles into a 2-stage VTCM FIFO while two Dual-HVX workers convert token pairs into QFloat accumulators (`q6_int16_qfloat_pair`, verified across all 65,536 INT16 values) and apply per-32-column scales.
- **4-Vector Parallel SiLU & L1-Tiled ShortConv (`q6-pointwise.c`)**: SwiGLU evaluates a 7th-order minimax `exp` and 16-step reciprocal across 4 interleaved HVX vectors per thread.
- **Three-Tier GQA Batch Attention & Multi-Turn Prefix-Cache Behavior**:
  1. **`96 <= batch <= 256` (`q6_attention_batch_hmx`)**: Runs **64-row tiled Integer-HMX INT8 FlashAttention** with 256-token KV blocks and base-v68 integer HVX FP16 key mirrors, driving full-prompt prefill at **148–153 tok/s** (4K) and **108–110 tok/s** (16K).
  2. **`32 <= batch < 96` (`attention_batch_tiled`)**: Runs **Dual-HVX Bulk-Score / Bounded-PV Tiled GQA** in VTCM (`~60–110 tok/s` depending on history length).
  3. **`2 <= batch < 32` (`attention_batch_legacy`)**: Used for short prompt tails and **short follow-up turns in multi-turn chat**. Because prefix caching reuses prior KV and ShortConv state (`cached_tokens`), a 20-token follow-up after a 3,000-token conversation completes in **`~0.55 s` TTFT** (vs. `~21 s` without prefix caching), but divides only `20` delta tokens by the turn's prefill time (amortizing 32-row HMX weight-panel setup and per-token KV overlay reads over 20 tokens, reporting `~30–40 tok/s`).
  4. **`batch == 1` Decode (`attention_group8_pipeline`)**: Overlaps scalar `expf` softmax on one 4-head GQA group (or VTCM-assisted exact vector `exp` below 2,560 context) with Dual-HVX transposed-FP16-mirror `QK` and `PV` products on the next group, issuing `l2fetch` prefetches ahead of KV ring reads.

### 3.2 On-cDSP Stochastic Sampler (`q6-engine.c`)
To support practical generation (`temperature = 0.3, min_p = 0.15` default) without copying 128,000 FP32 logits (`512 KiB`) over FastRPC or allocating memory during decode:
1. Pre-allocates `sample_cand` (`128,000 × 8 B = 1.0 MiB`) once at engine initialization.
2. Uses Dual-HVX `argmax` to find `max_logit` across all 128K tokens (returning immediately when `temperature <= 0` or `top_k == 1`).
3. Applies an exact logit-domain threshold (`max_logit + T * log(min_p)` when `min_p > 0`, or `max_logit - 20 * T`) in a single pass, reducing the 128K vocabulary to typically `5–64` surviving candidates before sorting (insertion sort for `<= 32` candidates, in-place heapsort otherwise), `top_k` / `top_p` truncation, temperature `expf`, and deterministic `splitmix64` sampling. Sampling overhead is `~0.4 tok/s` (`15.3` vs `15.7 tok/s` at 4K; `8.95` vs `8.99 tok/s` at 16K).

---

## 4. Measured Performance, Memory Footprint, and Fidelity (Radxa Dragon Q6A)

| Context (`Prompt / Gen`) | Prefill (`tok/s`) | Decode — Sampling (`tok/s`) | Decode — Greedy (`tok/s`) | `lfm-run` Host RSS | Total Board RAM (`lfm-run` + cDSP)\* |
|---|---:|---:|---:|---:|---:|
| **`ctx 2048`** (`128 / 128`, CLI default) | **151.6 – 153.3** | **15.7** | **16.0** | `~3.6 MiB` | **`~1,572 MiB`** *(incl. 250 MiB head cache + 13 MiB mirror)* |
| **`ctx 4096`** (`512 / 128`) | **148.6 – 150.7** | **15.3** | **15.7** | `~3.6 MiB` | **`~1,614 MiB`** *(incl. 250 MiB head cache + 25 MiB mirror)* |
| **`ctx 17000`** (`16384 / 128`) | **108.3 – 109.6** | **9.0** | **9.0** | `~3.6 MiB` | **`~2,043 MiB`** *(incl. 250 MiB head cache + 101 MiB mirror)* |

*\*When running `./lfm3`, the interactive Python frontend (`tokenizers` + `jinja2`) adds `~188 MiB` of host RSS.*

- **Numerical Fidelity**:
  - **287/287** tensors (`1,728,801,600` values) verified against reference `gguf.dequantize` F32 values; **296/296** DSP matrix kernel checks pass (`worst_relative_rms = 6.26e-7`), with deterministic multi-run token sequences verified under both greedy (`-t 0`) and seeded sampling (`-t 0.3 --min-p 0.15 --seed 42`).
  - Against an independent `llama.cpp` CPU F16-KV reference on the same official GGUF: **55/55 (`100.0%`)** Japanese teacher-forced top-1 agreement (`mean KLD = 0.00138`, NPU NLL `0.5264` vs. CPU `0.5225`, PPL `1.693`) and **493/512 (`96.29%`)** bilingual corpus top-1 agreement (`mean KLD = 0.02786`, NPU NLL `2.9864` vs. CPU `3.0187`, PPL `19.81`), plus **4/4** exact passkey retrieval across 2K, 4K, 8K, and 16K contexts.
