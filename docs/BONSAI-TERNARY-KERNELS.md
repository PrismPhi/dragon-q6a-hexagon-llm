# `bonsai-ggml` Ternary Kernel Architecture — Bonsai 2 2B on Hexagon v68

[日本語版 (BONSAI-TERNARY-KERNELS.ja.md)](BONSAI-TERNARY-KERNELS.ja.md)

`runtimes/bonsai-ggml/` extends PrismML's `llama.cpp` Hexagon backend (`HTP0`) with custom **1.58-bit ternary (`{-1, 0, +1}`) HVX and integer HMX kernels**, fused Gated Delta Net (`GDN`) state operators, and GQA4 FlashAttention tailored for Qualcomm QCS6490 Hexagon v68. In `v0.1.0`, it targets **Ternary Bonsai 2 2B (`PQ2_0`)**.

---

## 1. Lossless 1.75 bits/weight Base-3 Packing (`PQ2_0` → `B5`)

Conventional NPU runtimes expand ternary weights to INT4 or INT8 in DDR, increasing memory bandwidth demand by 2.3× to 4.5×. Instead, `bonsai-ggml` repacks `PQ2_0` weights losslessly at load time into a compact **base-3 5-trits-per-byte representation (`B5`)**:

- Five ternary values ($\{-1, 0, +1\}$, mapped to $\{0, 1, 2\}$) satisfy $3^5 = 243 \le 256$, fitting losslessly into **1 byte** (`1.60` bits per weight code).
- Paired with the original **FP16 scale per 128 columns** (`0.125` bits/weight) and tile alignment metadata, major linear matrices (`rows >= 2048`, accounting for the bulk of parameter bytes) reside in DDR at **1.75 bits/weight**, while smaller projections (`rows < 2048`) use a `2.125 bits/weight` layout.
- At default `ctx = 2048`, the entire Bonsai 2 2B model, KV/GDN state caches, and NPU workspace occupy only **`~473 MiB` across 12 `dmabuf` allocations** (`~609 MiB` total board RAM delta including `llama-server`).

---

## 2. Dual-Path Matrix Multiplication and Dual-Mode Sampling

### 2.1 Decode & Small Batches (`batch < 24`): Dual-HVX `VLUT` + Non-Temporal Loads
- For `batch < 24` (including `batch = 1` autoregressive decode), two HVX worker threads stream compressed 1.75-bpw tiles directly from DDR using non-temporal vector loads, expand base-3 byte codes via 32-entry HVX vector table lookups (`Q6_Vb_vlut32`), and accumulate inner products against `Q8_K` quantized activations.
- For 2-token micro-batches (`BONSAI_B5_PREFILL_PAIR=1`), weight fetches and radix-3 table lookups are shared across the token pair.

### 2.2 Batched Prefill (`batch >= 24`, default `128`): On-the-Fly VTCM Expansion + Modular Integer HMX
- Rather than storing expanded weights in DDR, prefill expands **one 128-output-row tile at a time** from `B5` into 8-bit signed trits inside the **2 MiB VTCM** via byte `VLUT` tables (`native-hmx-prefill.c`), reusing the expanded panel across multiple 32-token query tiles (`K = 6144, N = 32` workspace fits in `1,835,264` B of VTCM).
- **Modular Two's-Complement Unsigned×Signed HMX Inner Product**:
  - Hexagon v68 integer HMX multiplies unsigned 8-bit activation lanes (`ub`) by signed 8-bit weights (`b`).
  - Signed `Q8` activations are sign-extended to 16-bit two's-complement lanes. Because the unsigned value differs from the signed value by a multiple of $2^{16} = 65536$, and the true `K = 128` ternary inner product satisfies $|S| \le 128 \times 127 = 16256 < 32768$, extracting the low 16 bits via `mxaccshl` (`HEX_HMX_SHL16`) + `mxcvta_uh` (`HEX_HMX_STORE_UH`) yields the exact signed 16-bit dot product without an extra bias-subtraction pass.
- **Cross-Operator VTCM Input Reuse**: Adjacent projections sharing the same input tensor (such as Q/K/V or Gate/Up projections) reuse the quantized HMX-formatted activation panel directly in VTCM.

### 2.3 Single-Server Dual-Mode Sampling (Practical Sampling & DSP-Fused Greedy)
`start-server.sh` launches `llama-server` with `--backend-sampling` and `--samplers temperature`, enabling per-request switching without restarting the server:
- **Practical Stochastic Sampling (CLI default: `temp=0.7, top_p=0.95, top_k=40, min_p=0.05`)**: HTTP requests specify `"samplers": ["top_k", "top_p", "min_p", "temperature"]`, filtering the vocabulary with Top-K/Top-P/Min-P before temperature sampling at **31.4 – 31.9 tok/s** (`26.1 tok/s` at 16K).
- **DSP-Fused Greedy (`-t 0` / `/temperature 0`)**: HTTP requests specify `"samplers": ["temperature"]` with `temperature = 0.0`, activating the fused cDSP LM-head epilogue (`op_bonsai_b5_argmax_add` in `native-sample.c`) and a **4 KiB shared-memory resident graph-replay loop** (`bonsai-mailbox-host.h`, 200 µs host sleep), delivering **34.2 – 35.2 tok/s** (`28.1 tok/s` at 16K) at ~2.5% single-core ARM CPU load.

---

## 3. Hybrid Gated Delta Net (`GDN`) and GQA4 FlashAttention

Bonsai 2 interleaves **18 recurrent Gated Delta Net (`GDN`) layers** with **6 Grouped-Query Attention layers** (`8` query heads : `2` KV heads, `head_dim = 256`, GQA ratio `4`):

- **Fused 4-Tap Short Convolution + SiLU + GDN State Recurrence (`native-memory.c`, `gdn-prefill-chunk.h`, `native-gdn.c`)**:
  - Fuses 32×32 state transpose concatenation, 4-tap causal convolution, SiLU activation, and 4-column batched GDN state updates in HVX registers, avoiding intermediate VTCM round-trips.
  - Across multi-turn chat sessions, `llama-server` snapshots and reuses matching prefix KV + recurrent GDN state (`cache_n`), evaluating only new delta tokens on follow-up turns (e.g., a 52-token follow-up after ~3,000 cached tokens completes prefill in `~0.81 s` TTFT).
- **64-Row HMX INT8 Prefill & Long-Context HMX Decode FlashAttention (`native-hmx-fa.c`, `native-hmx-producer.c`, `native-fa.c`)**:
  - **Prefill (`op_bonsai_hmx_fa`)**: Runs 64-row tiled HMX INT8 causal FlashAttention (`head_dim = 256`, GQA4), backed by a bounded DDR slab cache (capped at 112 MiB) of 256-token quantized INT8 K and transposed V blocks that invalidates updated blocks on `SET_ROWS`.
  - **Long-Context Decode (`op_bonsai_hmx_fa_decode`, `length >= 512`)**: Reuses the same 256-token INT8 K/V slab cache during single-token decode, evaluating all 4 GQA query heads per KV head on Integer HMX with Dual-HVX online softmax reduction (falling back to HVX `decode_fa_gqa4` only outside supported shapes). Sharing compact INT8 KV slabs across 4 query heads preserves **>80% of short-context decode speed at 16K context (`26.1 – 28.1 tok/s`)**.

---

## 4. Measured Performance, Memory Footprint, and Verification (Radxa Dragon Q6A)

Measured under firmware automatic DDR DVFS (`BONSAI_DDR_MODE=auto`) with `HTP0` NPU offloading and upstream LLVM 24 DSP binaries:

| Context (`Prompt / Gen`) | Prefill (`tok/s`) | Decode — Sampling (`tok/s`) | Decode — Greedy `temp=0` (`tok/s`) | `llama-server` Host RSS | NPU `dmabuf` / Total Board RAM |
|---|---:|---:|---:|---:|---:|
| **`ctx 2048`** (`128–256 / 64`, default) | **177.9 – 211.0** | **31.6 – 31.9** | **34.2 – 35.2** | `~156 MiB` | `~473 MiB` / **`~609 MiB` total** |
| **`ctx 2048`** (`1024 / 128`) | **239.8 – 243.1** | **31.4** | **34.4** | `~156 MiB` | `~473 MiB` / **`~609 MiB` total** |
| **`ctx 4096`** (`2990 / 32`) | **238.0** | **31.6** | **31.9+** | `~153 MiB` | `~497 MiB` / **`~640 MiB` total** |
| **`ctx 16640`** (`16384 / 128`) | **201.6 – 203.3** | **26.1** | **28.1** | `~156 MiB` | `~647 MiB` / **`~806 MiB` total** |

- **Verification Summary**:
  - Passes all **10/10 `test-backend-ops -b HTP0` suites**, **48/48 HMX FlashAttention checks** (`max_abs <= 6.1e-4`; `<= 1.4e-4` at `batch = 128`), exact `B5` LM-head reference checks, 16,384-token passkey retrieval (`0` non-finite logprobs), and seeded multi-run determinism.
  - Against CPU `llama.cpp` reference execution on the same `PQ2_0` GGUF (`510` positions per language): English Top-1 agreement **`99.02%` (`505/510`)** (`mean KLD = 0.00068`, PPL `23.78` vs. CPU `23.87`, `-0.35%`) and Japanese Top-1 agreement **`98.04%` (`500/510`)** (`mean KLD = 0.00108`, PPL `61.03` vs. CPU `60.72`, `+0.51%`); upstream LLVM 24 vs. vendor SDK DSP build matches within `ΔNLL = +0.0015`.
