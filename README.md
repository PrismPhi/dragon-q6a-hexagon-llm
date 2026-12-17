# dragon-q6a-hexagon-llm

[日本語版 README (README.ja.md)](README.ja.md)

**Hexagon SDK-independent LLM inference on the Radxa Dragon Q6A (Qualcomm QCS6490 / Hexagon v68 cDSP)**, powered by custom 128-byte Dual-HVX and Integer-HMX kernels compiled with **upstream LLVM/Clang 24**.

Running or rebuilding this repository does not require installing Qualcomm Hexagon SDK, Hexagon Tools, QNN, or SNPE.

---

## Highlights

- **Ready to Run on Dragon Q6A**: Prebuilt `linux-aarch64` host and `hexagon-v68` DSP binaries are included under `prebuilt/linux-aarch64/`. On a Dragon Q6A board with the standard Linux cDSP FastRPC driver (`/dev/fastrpc-cdsp*`), download the official GGUF checkpoints and run inference on the NPU out of the box.
- **Upstream Open-Source Toolchain (`x86_64` & On-Board `arm64`)**: DSP shared libraries (`DT_NEEDED = 0`) compile with upstream Clang/LLD 24 (`--target=hexagon -mcpu=hexagonv68 -nostdinc`), a clean-room cDSP ABI layer (`platform/cdsp-abi/`), and a build-time integer HMX instruction generator (`platform/hmx-codegen/`) — either cross-compiled on Ubuntu 24.04 `x86_64` (Linux/WSL2) or built natively on the Dragon Q6A (`arm64`).
- **Two Specialized Hexagon v68 Runtimes**:
  - **`q6-native` — Liquid AI LFM3-1.7B (`QAD-Q4_0`)**: Standalone C runtime executing embedding lookup, all 24 hybrid ShortConv + GQA layers, the 128K-vocabulary tied LM head (with a reversible 250 MiB 6-bit DDR cache), and **on-cDSP stochastic sampling (`temperature`, `min_p`, `top_p`, `top_k`, `seed`) or greedy `argmax`** with character-level terminal streaming.
  - **`bonsai-ggml` — PrismML Ternary Bonsai 2 2B (`PQ2_0`)**: Custom `ggml-hexagon` (`HTP0`) backend keeping major ternary weight matrices at **1.75 bits/weight** (lossless base-3 `5 trits/byte` packing + per-128-column FP16 scales) in DDR, combining Dual-HVX `VLUT` decode, on-the-fly 2 MiB VTCM integer-HMX prefill expansion, fused Gated Delta Net (`GDN`) state updates, and GQA4 **Integer-HMX Prefill & Decode FlashAttention** (sustaining **26.1 – 28.1 tok/s** decode at 16K context).
- **Low Host ARM CPU Overhead & Automatic DDR DVFS**: Shared-memory cDSP decode loops with non-busy host sleep keep ARM Cortex-A78 load around ~2.5%–3.6% of a single core under standard firmware automatic DDR frequency scaling.

---

## Measured Performance & Memory Footprint on Radxa Dragon Q6A

Target environment: Radxa Dragon Q6A (Qualcomm QCS6490, 12 GB LPDDR5, Ubuntu 24.04 ARM64, firmware automatic DDR DVFS, upstream LLVM 24 DSP builds). Both **practical stochastic sampling (CLI default)** and **deterministic greedy (`temperature = 0`)** decode throughputs are listed side-by-side:

| Model | Quantization | Workload (`Prompt / Gen`, Context) | Prefill (`tok/s`) | Decode — Sampling (`tok/s`)\* | Decode — Greedy `temp=0` (`tok/s`)\*\* | Host CPU (1-Core %) |
|---|---|---|---:|---:|---:|---:|
| **Ternary Bonsai 2 2B** | Official `PQ2_0` → `1.75 bpw` (`B5`) | `128–256 / 64` (`ctx 2048`) | **177.9 – 211.0** | **31.6 – 31.9** | **34.2 – 35.2** | `2.5% – 3.5%` |
| **Ternary Bonsai 2 2B** | Official `PQ2_0` → `1.75 bpw` (`B5`) | `1024 / 128` (`ctx 2048`) | **239.8 – 243.1** | **31.4** | **34.4** | `2.6% – 3.5%` |
| **Ternary Bonsai 2 2B** | Official `PQ2_0` → `1.75 bpw` (`B5`) | `16384 / 128` (`ctx 16640`) | **201.6 – 203.3** | **26.1** | **28.1** | `3.1% – 3.6%` |
| **LFM3-1.7B** | Official `QAD-Q4_0` → tiled `Q6M1` | `128 / 128` (`ctx 2048`) | **151.6 – 153.3** | **15.7** | **16.0** | `3.3%` |
| **LFM3-1.7B** | Official `QAD-Q4_0` → tiled `Q6M1` | `512 / 128` (`ctx 4096`) | **148.6 – 150.7** | **15.3** | **15.7** | `3.3%` |
| **LFM3-1.7B** | Official `QAD-Q4_0` → tiled `Q6M1` | `16384 / 128` (`ctx 17000`) | **108.3 – 109.6** | **9.0** | **9.0** | `3.3%` |

*\*Sampling uses each CLI's default settings: `temp=0.7, top_p=0.95, top_k=40, min_p=0.05` for Bonsai 2 2B (host Top-K/Top-P/Min-P chain) and `temp=0.3, min_p=0.15` for LFM3-1.7B (on-cDSP pre-filtered sampler without copying full 128K FP32 logits to host).*
*\*\*Greedy (`temp=0`) fuses vocabulary bias + `argmax` onto the cDSP LM-head epilogue with 4 KiB shared-memory graph replay on Bonsai (`-t 0`), and uses Dual-HVX `argmax` on LFM3 (`-t 0`).*

### Memory Footprint (Host Process RSS vs. Total System RAM)

On FastRPC NPU runtimes, model weights, KV caches, and cDSP heap buffers reside primarily in shared DMA allocations (`dmabuf` / `rpcmem`) outside the ARM process's anonymous `VmRSS`. Both metrics measured on Dragon Q6A are reported below:

| Runtime / Model | Context Size | Host Process `VmRSS` | NPU `dmabuf` / cDSP Allocation | Total System RAM Delta (`ΔMemAvailable`)\* |
|---|---:|---:|---:|---:|
| **Bonsai 2 2B** (`llama-server`) | `2048` *(default)* | `~156 MiB` (`VmHWM ~233 MiB`) | `~473 MiB` (`12` `dmabuf`s) | **`~609 MiB` (`~0.59 GiB`)** |
| **Bonsai 2 2B** (`llama-server`) | `4096` | `~153 MiB` (`VmHWM ~233 MiB`) | `~497 MiB` (`12` `dmabuf`s) | **`~640 MiB` (`~0.63 GiB`)** |
| **Bonsai 2 2B** (`llama-server`) | `16640` *(16K)* | `~156 MiB` (`VmHWM ~233 MiB`) | `~647 MiB` (`12` `dmabuf`s) | **`~806 MiB` (`~0.79 GiB`)** |
| **LFM3-1.7B** (`lfm-run` + cDSP) | `2048` *(default)* | `~3.6 MiB` *(+ `~188 MiB` Python CLI)* | `~1.19 GiB` shards + `250 MiB` head cache + `13 MiB` mirror | **`~1,572 MiB` (`~1.54 GiB`)** *(+ Python CLI)* |
| **LFM3-1.7B** (`lfm-run` + cDSP) | `4096` | `~3.6 MiB` *(+ `~188 MiB` Python CLI)* | `~1.19 GiB` shards + `250 MiB` head cache + `25 MiB` mirror | **`~1,614 MiB` (`~1.58 GiB`)** *(+ Python CLI)* |
| **LFM3-1.7B** (`lfm-run` + cDSP) | `17000` *(16K)* | `~3.6 MiB` *(+ `~188 MiB` Python CLI)* | `~1.19 GiB` shards + `250 MiB` head cache + `101 MiB` mirror + 17K KV | **`~2,043 MiB` (`~2.00 GiB`)** *(+ Python CLI)* |

*\*Total System RAM Delta reflects physical board memory consumed while active (`MemAvailable` before launch minus steady-state `MemAvailable` after prefill + decode). The Python CLI (`tokenizers` + `jinja2`) is only active during `./lfm3` sessions; Bonsai's `chat.py` client uses standard-library Python (`~18 MiB`).*

### Numerical Fidelity & CPU Reference Parity

Custom HVX / Integer-HMX kernels preserve upstream quantized weights without requantization and are validated against independent `llama.cpp` CPU reference evaluations on the same official GGUF checkpoints:

| Model / Runtime | Reference Comparison (`HTP0` / cDSP vs. CPU `llama.cpp`) | Top-1 Agreement | Mean KL Divergence | Perplexity / NLL Delta | Kernel & Long-Context Checks |
|---|---|---:|---:|---:|---|
| **Ternary Bonsai 2 2B** (`bonsai-ggml`) | English (WikiText-2 excerpt, `510` positions) | **`99.02%`** (`505/510`) | `0.00068` | PPL `23.78` vs. `23.87` (**`-0.35%`**) | `10/10` `test-backend-ops` suites, `48/48` HMX FA (`max_abs <= 6.1e-4`), **16K Passkey PASS** |
| **Ternary Bonsai 2 2B** (`bonsai-ggml`) | Japanese text (`510` positions) | **`98.04%`** (`500/510`) | `0.00108` | PPL `61.03` vs. `60.72` (**`+0.51%`**) | Upstream LLVM 24 vs. SDK DSP build: `ΔNLL = +0.0015`, seeded determinism PASS |
| **LFM3-1.7B** (`q6-native`) | Japanese teacher-forced (`55` positions, F16 KV) | **`100.0%`** (`55/55`) | `0.00138` | NLL `0.5264` vs. `0.5225` (PPL `1.693`) | `287/287` tensors lossless round-trip, `296/296` matrix checks (`rel_rms <= 6.26e-7`) |
| **LFM3-1.7B** (`q6-native`) | Bilingual EN/JA corpus (`512` positions, F16 KV) | **`96.29%`** (`493/512`) | `0.02786` | NLL `2.9864` vs. `3.0187` (PPL `19.81`) | **2K / 4K / 8K / 16K Passkey `4/4` PASS**, seeded determinism PASS |

*\*Figures above are fixed-sample teacher-forced reference comparisons verifying NPU kernel fidelity against CPU execution of the same quantized GGUF checkpoint (not full-dataset unquantized BF16 task benchmarks).*

> **Notes on Interactive CLI Throughput**:
> 1. **Multi-turn prefix caching (`140–240 tok/s` on Turn 1 → `~30–65 tok/s` on a short follow-up turn)**: Both runtimes cache and reuse conversation history (`cached_tokens` / `cache_n`), evaluating **only the newly appended tokens** on follow-up turns. For example, when you send a 20-token follow-up question after a 3,000-token conversation, actual response latency (TTFT) completes in **`~0.5–0.8 s`** (instead of `12–21 s` to recompute the full history), while reported `Prefill tok/s` divides only those `20` new delta tokens by `~0.55 s` (amortizing 32-row HMX weight-panel setup over a small token count, and using LFM3's `<32`-token per-token KV overlay path rather than `batch >= 96` HMX FlashAttention). Both CLIs display `(20 new, 2967 cached)` so cached turns are clearly distinguished.
> 2. **Short single prompts & automatic LPDDR5 DVFS**: 1-sentence prompts (10–30 tokens) pay fixed 32-row HMX tile setup costs (`~45–90 tok/s`), scaling up to `149–243 tok/s` on 128–1,024+ token inputs. After idle typing pauses, LPDDR5 also ramps from idle to peak frequency over the first ~0.3–1.0 s of generation.

---

## Quickstart (On Radxa Dragon Q6A)

### Prerequisites
- Radxa Dragon Q6A running Ubuntu 24.04 ARM64 with the Qualcomm cDSP FastRPC driver active (`/dev/fastrpc-cdsp` or `/dev/fastrpc-cdsp-secure`).
- System packages for FastRPC and Python virtual environments:
  ```bash
  sudo apt-get update && sudo apt-get install -y python3 python3-venv python3-pip curl libyaml-0-2 libbsd0
  ```

### 1. Clone and Run Board Setup
```bash
git clone https://github.com/PrismPhi/dragon-q6a-hexagon-llm.git
cd dragon-q6a-hexagon-llm

# Verify prebuilt binaries, create .venv, and download both official GGUF checkpoints:
./setup.sh --fetch all
```
*(To download only one model, pass `--fetch lfm3` or `--fetch bonsai`. If you already downloaded the official GGUF files elsewhere, run `./setup.sh` without `--fetch` and place them in `models/` or set `LFM_GGUF` / `BONSAI_GGUF`.)*

### 2. Run LFM3-1.7B (`./lfm3`)
On first launch, `./lfm3` extracts tokenizer metadata from the GGUF header and packs the lossless tiled runtime cache under `models/cache/`. By default, `./lfm3` uses Liquid AI's recommended sampling (`temperature=0.3, min_p=0.15`); pass `-t 0` for deterministic greedy decoding.

```bash
# Interactive multi-turn chat (reuses prefix KV & ShortConv cache across turns)
./lfm3

# Single-shot generation (default sampling: temp=0.3, min_p=0.15)
./lfm3 -p "Explain how rain forms in two concise sentences." -n 128

# Deterministic greedy decoding
./lfm3 -t 0 -p "Explain how rain forms in two concise sentences." -n 128
```

### 3. Run Ternary Bonsai 2 2B (`./bonsai`)
`./bonsai` automatically launches the background `HTP0` server (`127.0.0.1:8093`) if it is not already running. By default, `./bonsai` uses practical sampling (`temperature=0.7, top_p=0.95, top_k=40, min_p=0.05`); pass `-t 0` for DSP-fused greedy decoding. Switching between `./bonsai` and `./lfm3` automatically hands off the 2 MiB cDSP VTCM allocation.

```bash
# Interactive multi-turn chat
./bonsai

# Single-shot generation (default sampling: temp=0.7, top_p=0.95, top_k=40, min_p=0.05)
./bonsai "Introduce yourself in two concise sentences." --tokens 128

# Fastest DSP-fused greedy decoding
./bonsai -t 0 "Introduce yourself in two concise sentences." --tokens 128

# Stop the background NPU server and release cDSP memory when finished
./bonsai --stop
```

While the Bonsai server is running, its OpenAI-compatible HTTP endpoint is also available locally at `http://127.0.0.1:8093/v1/chat/completions`.

> **Troubleshooting `error 0xffffffff` without rebooting**: If an interrupted NPU process leaves the kernel cDSP GLINK channel timed out (`failed to open session 0 : error 0xffffffff`), run `./bonsai --reset-cdsp` to hot-restart the cDSP `remoteproc` firmware in ~0.1 s without rebooting Linux.

---

## Interactive CLI Commands

Both `./lfm3` and `./bonsai` support in-session slash commands (no hidden default system prompt is added unless `--system` is passed):

| Command | Description |
|---|---|
| `/new` (or `/clear`) | Reset conversation history |
| `/tokens <N>` | Change maximum generated tokens per turn |
| `/context <N>` (or `/ctx <N>`) | Resize maximum context length while preserving conversation history |
| `/temperature <T>` (or `/temp <T>`) | Set sampling temperature (`0` = deterministic DSP greedy `argmax`) |
| `/top-p <P>` / `/top-k <K>` / `/min-p <P>` | Adjust nucleus, top-k, and min-p sampling thresholds live |
| `/seed <S>` | Set deterministic PRNG seed for sampling |
| `/paste` ... `/send` | Enter multi-line input; submit with `/send` on its own line |
| `/status` *(LFM3)* | Inspect DSP session state, VTCM allocation, and cached prefix length |
| `/decode-batch <1\|8>` *(LFM3)* | `1` = character streaming per token (default); `8` = batched DSP throughput |
| `/help` / `/exit` | Display command list / exit the CLI |

---

## Repository Layout

```text
dragon-q6a-hexagon-llm/
├── platform/                   # Shared Hexagon v68 cDSP foundation
│   ├── cdsp-abi/               # Clean-room QuRT/HAP ABI headers, freestanding libc headers, cdsp-skel.ld
│   ├── hmx-codegen/            # hmx_v68_isa.json & gen_hmx_v68.py (build-time integer HMX .word generator)
│   ├── toolchain/              # Upstream LLVM 24 GPG/SHA-256 bootstrap script (x86_64 & arm64)
│   └── smoke-test/             # Standalone FastRPC + 2 MiB VTCM + QuRT thread + 32x32 HMX smoke test
├── runtimes/
│   ├── q6-native/              # Standalone C inference runtime & cDSP sampler (v0.1.0: LFM3-1.7B QAD-Q4_0)
│   └── bonsai-ggml/            # Custom Hexagon v68 ternary kernels & patches for PrismML llama.cpp (Bonsai 2 2B)
├── prebuilt/linux-aarch64/     # Verified ready-to-run ARM64 + Hexagon v68 binaries & SHA-256 manifest.json
├── docs/                       # Architecture & kernel engineering documentation (English + Japanese)
├── tools/audit-release.py      # Automated privacy, license-boundary, lockfile, and ELF binary hygiene auditor
├── setup.sh                    # Board setup, checksum verification, and official GGUF fetcher
├── lfm3                        # LFM3-1.7B launcher
└── bonsai                      # Ternary Bonsai 2 2B launcher
```

---

## Building from Source (Upstream LLVM 24)

DSP and host builds run either **natively on Radxa Dragon Q6A (`Ubuntu 24.04 arm64`)** or **cross-compiled on `Ubuntu 24.04 x86_64`** (native Linux or WSL2) using upstream LLVM 24:

```bash
# 1. Fetch and GPG/SHA-256 verify upstream LLVM 24 into ~/.cache/dragon-q6a-hexagon-llm/llvm-24
python3 platform/toolchain/fetch-llvm.py

# 2. Build LFM3 DSP library (liblfm_htp_skel.so) and ARM64 host binaries (lfm-run, libq6-pack.so)
bash runtimes/q6-native/scripts/build-dsp.sh
bash runtimes/q6-native/scripts/build-host.sh

# 3. Fetch pinned PrismML llama.cpp (0082ac24), verify source-lock.json, apply patches, and build Bonsai DSP & host backend
python3 runtimes/bonsai-ggml/scripts/prepare-sources.py
bash runtimes/bonsai-ggml/scripts/build-dsp.sh
bash runtimes/bonsai-ggml/scripts/build-host.sh
```

To rebuild `llama-server` from source as well, run `BUILD_LLAMA_SERVER=1 bash runtimes/bonsai-ggml/scripts/build-host.sh` with `cmake` and `g++` installed.

### Running On-Device Benchmarks and Hardware Smoke Tests
```bash
# LFM3-1.7B: reproducible median throughput + token determinism check (Greedy and Sampling)
./.venv/bin/python3 runtimes/q6-native/tools/benchmark.py --context 4096 --prompt-tokens 512 --decode-tokens 128 --temperature 0.0
./.venv/bin/python3 runtimes/q6-native/tools/benchmark.py --context 4096 --prompt-tokens 512 --decode-tokens 128 --temperature 0.3 --min-p 0.15

# Bonsai 2 2B: reproducible median throughput + token determinism check (Greedy and Sampling)
python3 runtimes/bonsai-ggml/tools/benchmark.py --prompt-tokens 1024 --decode-tokens 128 --temperature 0.0
python3 runtimes/bonsai-ggml/tools/benchmark.py --prompt-tokens 1024 --decode-tokens 128 --temperature 0.7

# Standalone cDSP / 2 MiB VTCM / 32x32 Integer-HMX smoke test (requires no model weights)
bash platform/smoke-test/build-smoke-test.sh
LD_LIBRARY_PATH="$PWD/prebuilt/linux-aarch64/common" ADSP_LIBRARY_PATH="$PWD/platform/smoke-test/build;/usr/lib/dsp/cdsp" ./platform/smoke-test/build/dsp-smoke-host
```

---

## Technical Documentation

- **[Hexagon v68 Architecture, Clean-Room cDSP ABI & Upstream LLVM Build](docs/ARCHITECTURE-AND-ABI.md)** ([日本語](docs/ARCHITECTURE-AND-ABI.ja.md)) — Freestanding `-nostdinc` ABI layout, integer HMX codegen, LLVM 24 HVX `memcpy` lowering mitigations, Linux GLINK/FastRPC lifecycle, and toolchain parity benchmarks.
- **[`q6-native` Runtime — LFM3-1.7B](docs/Q6-NATIVE-LFM3.md)** ([日本語](docs/Q6-NATIVE-LFM3.ja.md)) — 24-layer hybrid ShortConv/GQA schedule, reversible Q4/FP16 shard packing, 250 MiB 6-bit LM-head cache, 3-tier attention batching, on-cDSP sampling, and 2 MiB VTCM budget.
- **[`bonsai-ggml` Ternary Kernels — Bonsai 2 2B](docs/BONSAI-TERNARY-KERNELS.md)** ([日本語](docs/BONSAI-TERNARY-KERNELS.ja.md)) — Lossless 1.75-bpw base-3 packing, `VLUT` decode, modular two's-complement HMX prefill, fused Gated Delta Net, GQA4 FlashAttention, and dual-mode sampling.
- **[Development & Maintenance Notes](CONTRIBUTING.md)** ([日本語](CONTRIBUTING.ja.md)) — Practical guidelines for extending model support and running pre-release checks.

---

## Acknowledgments & References

### Acknowledgments
- **[Liquid AI](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF)** for the LFM3-1.7B architecture and official quantization-aware distilled (`QAD-Q4_0`) checkpoint.
- **[PrismML](https://github.com/PrismML-Eng/llama.cpp)** ([Ternary Bonsai 2 2B GGUF](https://huggingface.co/prism-ml/Ternary-Bonsai-2-2B-gguf), [Bonsai-demo](https://github.com/PrismML-Eng/Bonsai-demo)) for the 1.58-bit ternary Bonsai 2 model (`PQ2_0`) and Bonsai support in `llama.cpp`.
- **[llama.cpp / ggml](https://github.com/ggml-org/llama.cpp)** (Georgi Gerganov and contributors, including the `ggml-hexagon` contributors) for the GGUF ecosystem, `llama-server`, and the foundational Hexagon backend framework.
- **[LLVM Project](https://llvm.org/)** (Hexagon target, HVX intrinsics, and `lld` maintainers) for enabling Hexagon v68 compilation with upstream Clang/LLD.
- **[Qualcomm Open-Source FastRPC](https://github.com/qualcomm/fastrpc) & [QAIC](https://github.com/qualcomm/QAIC)** for the BSD-licensed user-space FastRPC library, IDL compiler, and publicly available Hexagon V68 Programmer's Reference Manual.
- **[Radxa](https://radxa.com/)** for the Radxa Dragon Q6A Linux SBC platform.

### References
- [ENERZAi — Running BitNet on Qualcomm Hexagon with Custom 1.58-bit Kernels](https://enerzai.com/resources/blog/running-bitnet-on-qualcomm-hexagon-with-custom-1.58-kernels)

---

## License

Original project contributions are licensed under the **[Apache License 2.0](LICENSE)** (`Copyright 2026 PrismPhi`).

- Third-party components — including FastRPC (`BSD-3-Clause`), QAIC-generated RPC stubs/skeletons (`BSD-3-Clause-Clear`, no patent license granted by Qualcomm Technologies, Inc.), PrismML `llama.cpp` (`MIT` and upstream notices including the Independent JPEG Group notice), and LLVM builtin headers (`Apache-2.0 WITH LLVM-exception`) — remain under their respective licenses as detailed in **[NOTICE](NOTICE)** and **[THIRD_PARTY_LICENSES/](THIRD_PARTY_LICENSES)**.
- Model weights and model-vendor tokenizer files are not distributed in this repository. Checkpoints downloaded by users are governed by their respective upstream model licenses ([Liquid AI LFM Open License v1.0](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF) and [PrismML model terms](https://huggingface.co/prism-ml/Ternary-Bonsai-2-2B-gguf)).
- Qualcomm, Hexagon, Snapdragon, Dragonwing, FastRPC, Radxa, Liquid AI, and PrismML are trademarks of their respective owners. This is an independent open-source project and is not affiliated with or endorsed by any of these organizations.
