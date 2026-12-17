# Hexagon v68 Architecture, Clean-Room cDSP ABI & Upstream LLVM 24 Build

[日本語版 (ARCHITECTURE-AND-ABI.ja.md)](ARCHITECTURE-AND-ABI.ja.md)

`dragon-q6a-hexagon-llm` builds and runs Hexagon v68 cDSP inference libraries on the Radxa Dragon Q6A (Qualcomm QCS6490) using **upstream LLVM/Clang 24** and **open-source FastRPC / QAIC**, without requiring proprietary Qualcomm Hexagon SDK or Hexagon Tools headers, compilers, or static libraries.

---

## 1. Toolchain and Clean-Room ABI Architecture

```mermaid
flowchart TD
  ISA["platform/hmx-codegen/hmx_v68_isa.json<br/>(8 Integer-HMX opcode & bitfield specs)"] --> GEN["gen_hmx_v68.py<br/>(Build-time inline header generator)"]
  GEN --> HDR["hmx_v68_inline.h<br/>(Pinned-register .word inline helpers)"]
  ABI["platform/cdsp-abi/<br/>(Clean-room QuRT/HAP + BSD FastRPC headers)"] --> CLANG["Upstream Clang 24<br/>(--target=hexagon -mcpu=hexagonv68 -nostdinc)"]
  LLVMH["LLVM 24 Resource Headers<br/>(hexagon_protos.h / hvx_hexagon_protos.h)"] --> CLANG
  HDR --> CLANG
  SRC["Runtime DSP Kernels<br/>(q6-native / bonsai-ggml)"] --> CLANG
  CLANG --> LLD["Upstream ld.lld 24 + cdsp-skel.ld<br/>(4 KiB-aligned SysV shared object)"]
  LLD --> SO["liblfm_htp_skel.so / libggml-htp-v68.so<br/>(DT_NEEDED = 0, resolved by fastrpc_shell_3)"]
```

### 1.1 Freestanding `-nostdinc` Header Boundary
Every DSP translation unit compiles with `-nostdinc`, limiting header search paths to four explicit directories:
1. **Upstream LLVM 24 resource headers** (`Apache-2.0 WITH LLVM-exception`): `<hexagon_types.h>`, `<hexagon_protos.h>`, `<hvx_hexagon_protos.h>`, `<stdint.h>`, `<stddef.h>`, `<stdbool.h>`.
2. **Public FastRPC interface headers** (`BSD-3-Clause`, `qualcomm/fastrpc` v1.0.8): `remote.h`, `rpcmem.h`, `dspqueue.h`, `AEEStdDef.h`, `AEEStdErr.h`, `HAP_debug.h`, `HAP_farf.h`.
3. **Clean-room cDSP ABI headers** (`Apache-2.0`, `platform/cdsp-abi/`): Minimal freestanding C declarations (`libc/*.h`) and QCS6490 `fastrpc_shell_3` firmware ABI structures (`HAP_power.h`, `HAP_vtcm_mgr.h`, `HAP_mem.h`, `HAP_perf.h`, `qurt_*.h`), guarded by compile-time `_Static_assert` layout checks:
   - `HAP_power_request_t`: **120 bytes** (`type` at `+0x00`, union payload at `+0x08` covering `hvx`, `hmx`, `apptype`, `mips_bw`, and `dcvs_v3` core/bus clock votes).
   - `HAP_power_response_t`: **16 bytes** (`type` at `+0x00`, response value union at `+0x08`).
   - `qurt_thread_attr_t`: **36 bytes** (`name[16]` at `+0x00`, `priority` at `+0x12`, `stack_size` at `+0x18`, `stack_addr` at `+0x1c`, `detach_state` at `+0x20`).
   - `qurt_mutex_t` / `qurt_cond_t`: **16 bytes** (8-byte aligned opaque kernel objects).
4. **RPC skeletons**: Clean-room `Apache-2.0` FastRPC marshaling for `q6-native` (`runtimes/q6-native/rpc/lfm_htp_skel.c`) and open-source QAIC-generated `BSD-3-Clause-Clear` marshaling for `bonsai-ggml` (`runtimes/bonsai-ggml/rpc/htp_iface_skel.c`).

### 1.2 Linker Layout & Dynamic Symbol Resolution (`cdsp-skel.ld`)
The QCS6490 cDSP dynamic loader (`fastrpc_shell_3`) expects a SysV hash table, `PT_DYNAMIC`, and two 4 KiB page-aligned `PT_LOAD` segments (`R|X` code/rodata and `R|W` data/bss) without GNU RELRO segments. Linking uses upstream `ld.lld`:
```text
-shared -Bsymbolic --threads=1 --hash-style=sysv -z max-page-size=4096 -z norelro -T platform/cdsp-abi/cdsp-skel.ld
```
Both resulting DSP shared libraries have **`DT_NEEDED = 0`**; external runtime symbols (~50–56 imports such as `HAP_request_VTCM`, `HAP_power_set`, `HAP_mmap`, `qurt_thread_create`, `qurt_hvx_lock`, `qurt_hmx_try_lock`, `dspqueue_*`, and math/allocator routines) bind directly to `fastrpc_shell_3` on the cDSP. In `bonsai-ggml`, `--wrap={malloc,calloc,free,realloc,memalign}` routes dynamic allocations through the cDSP wrapper allocator.

### 1.3 Build-Time Integer HMX Code Generation (`platform/hmx-codegen/`)
Upstream LLVM 24 supports Hexagon v68 scalar and 128-byte HVX intrinsics natively, while v68 integer HMX matrix operations are emitted through a build-time inline header generator:

| `hmx_v68_isa.json` Entry | Generated Helper | Pinned Registers | Role in Inference Kernels |
|---|---|---|---|
| `mxclracc` | `HEX_HMX_CLRACC()` | — | Clear 32×32 HMX internal accumulator tiles |
| `mxmem2_bias` | `HEX_HMX_BIAS(ptr)` | `r12` | Load 256-byte zero-point / unsigned offset bias vector from VTCM |
| `pair_ub_b` | `HEX_HMX_MPY_UB_B(a, w, len)` | `r12, r13, r14` | Single-tile `uint8 × int8` outer-product accumulate (`2048 B` A × `1024 B` W) |
| `deep_pair_ub_b` | `HEX_HMX_MPY_UB_B_DEEP(a, w, len)` | `r12, r13, r14` | Multi-tile `:deep` `uint8 × int8` streaming accumulate across contiguous K panels |
| `mxaccshl` | `HEX_HMX_SHL16()` | — | Shift accumulator lanes left by 16 bits to select low 16-bit partial products |
| `mxcvta_uh` | `HEX_HMX_STORE_UH(dst, off)` | `r12, r13` | Drain and convert accumulator tile to 16-bit lanes in VTCM (`2048 B`) |
| `mxcvta_uh_r` | `HEX_HMX_RETAIN_UH(dst, off)` | `r12, r13` | Non-destructive 16-bit readout (retaining accumulator for split high/low extraction) |
| `mxcvtr_ub_r` | `HEX_HMX_RETAIN_UB(dst, off)` | `r12, r13` | Non-destructive byte-plane readout used by 64-row HMX INT8 FlashAttention |

---

## 2. Compiler, Kernel, and FastRPC Engineering Notes

### 2.1 Mitigating Upstream LLVM 24 `memcpy` Lowering on HVX Vector Loops
At `-O2`/`-O3`, upstream LLVM 24's `LoopIdiomRecognize` and `MemCpyOpt` passes recognize contiguous `HVX_Vector` / `HVX_UVector` load-store loops (including **128-byte DDR↔VTCM and intra-VTCM tile copies**) and lower them to `memcpy@plt` or `memmove@plt`.

On QCS6490 cDSP, calling the C library `memcpy` in `fastrpc_shell_3` drops from single-cycle 128-byte HVX `vmem` transfers to scalar copies, which stall heavily on VTCM addresses. Compiling vector units with `-fno-builtin-memcpy -fno-builtin-memmove` plus `-DHEX_CDSP_INLINE_SMALL_MEMCPY=1` (inlining only compile-time constant `<= 16`-byte struct/lane copies via `__builtin_memcpy`) restores full HVX `vmem` throughput:

| Bonsai 2B `1024/8` Prefill Operator | Vendor Baseline (`us`) | Unmitigated LLVM 24 (`us`) | Mitigated LLVM 24 (`us`) | Root Cause Eliminated |
|---|---:|---:|---:|---|
| `GATED_DELTA_NET` (180 calls) | `866,102` | `1,287,716` (`+48.7%`) | **`866,329` (`+0.03%`)** | 6 `memmove`/`memcpy` calls in `gdn-prefill-chunk.h` |
| `SSM_CONV` (18 calls) | `73,263` | `168,827` (`+130.4%`) | **`66,337` (`-9.45%`)** | `memmove@plt` in `prefill_transpose` |
| `CONCAT` (18 calls) | `34,371` | `136,254` (`+296.4%`) | **`31,737` (`-7.66%`)** | `memmove@plt` in state concatenation |
| `MUL_MAT` (`pq2_0` HMX, 1,476 calls) | `1,677,480` | `1,655,695` (`-1.30%`) | **`1,655,823` (`-1.29%`)** | Direct `.word` HMX producer loop |
| **Total Prefill Batch (`1024/8`)** | `4,150,120` | `4,901,324` (`+18.1%`) | **`4,174,279` (`+0.58%`)** | Within `0.6%` of vendor baseline |

### 2.2 HVX IEEE-FP Flag, Scalar HMX Producer Isolation, and QuRT Cache Opcodes
- **`-mhvx-ieee-fp`**: Upstream Clang 24 requires `-mhvx=v68 -mhvx-length=128B -mhvx-ieee-fp` to define `__HVX_IEEE_FP__` and enable QFloat/FP16/FP32 conversion intrinsics.
- **`-mno-hvx` producer isolation**: QCS6490 provides two hardware HVX contexts. Dedicated scalar worker threads that feed HMX tiles concurrently while both HVX threads are locked are compiled with `-mno-hvx -mhmx` so register spills never emit HVX instructions.
- **QuRT cache maintenance constants**: On QCS6490 QuRT, `QURT_MEM_CACHE_FLUSH_ALL` (`3`) and `QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL` (`4`) are distinct operations (`qurt_consts.h`) and must be kept separate for DMA/VTCM coherence.

### 2.3 Linux FastRPC / GLINK Lifecycle, VTCM Handoff, and Zero-Reboot `0xffffffff` Recovery
On Radxa Dragon Q6A (Ubuntu 24.04 mainline-derived Qualcomm Linux stack):
- The cDSP runs as `remoteproc` (`a300000.remoteproc`, `qcom/qcs6490/radxa/dragon-q6a/cdsp.mbn`) with 12 IOMMU compute context banks (`compute-cb@1..8,11..14`) over `qcom_fastrpc` and GLINK (`fastrpcglink-apps-dsp`), rather than relying on a user-space `cdsprpcd` service.
- **2 MiB VTCM handoff**: QCS6490 exposes 2 MiB of shared VTCM. Starting `./lfm3` automatically stops an idle background `./bonsai` server first (`run-local.sh`), while `./bonsai` checks `.q6-native-session.lock` before claiming VTCM.
- **Recovering from `error 0xffffffff` without rebooting**: Both runtimes retry transient `0xffffffff` session-open errors with backoff during async PD teardown. If an abrupt process kill leaves the kernel GLINK transport out of RX intents (`a300000.remoteproc:glink-edge: intent request timed out` in `dmesg`), `./bonsai --reset-cdsp` cycles `/sys/class/remoteproc/remoteproc*/state` (`stop` → `start`), reloading `cdsp.mbn` and restoring FastRPC sessions in ~80 ms without a board reboot.

---

## 3. Upstream LLVM 24 vs. Vendor Toolchain Parity Summary

Measured on Radxa Dragon Q6A (Ubuntu 24.04 ARM64, firmware automatic DDR DVFS, interleaved thermal-controlled A/B/B/A runs):

| Workload | Metric | Vendor Toolchain Baseline | Upstream LLVM 24 Build | Delta |
|---|---|---:|---:|---:|
| **LFM3-1.7B (`QAD-Q4_0`)** | 296 Matrix Kernel Accuracy Checks | 296/296 PASS | **296/296 PASS** | All checks pass |
| **LFM3-1.7B (`QAD-Q4_0`)** | Prefill (`ctx 2048` / `4096`, sweep baseline) | `142.39` / `136.82` tok/s | **`139.86` / `134.66` tok/s** | `-1.78%` / `-1.58%` |
| **LFM3-1.7B (`QAD-Q4_0`)** | Sustained Decode (`ctx 2048` / `4096`, sweep baseline) | `14.36` / `13.27` tok/s | **`14.28` / `13.21` tok/s** | `-0.56%` / `-0.42%` |
| **Bonsai 2 2B (`PQ2_0`)** | Backend Ops (10 suites) + HMX FA (48/48) | All PASS | **All PASS** | All checks pass |
| **Bonsai 2 2B (`PQ2_0`)** | Prefill (`128` / `1024` prompt tokens) | `179.81` / `242.75` tok/s | **`178.03` / `239.73` tok/s** | `-0.99%` / `-1.25%` |
| **Bonsai 2 2B (`PQ2_0`)** | Sustained Decode (`64` / `128` tokens, `temp=0`) | `35.19` / `34.26` tok/s | **`35.23` / `34.40` tok/s** | **`+0.12%` / `+0.43%`** |
| **Both Runtimes** | Host ARM CPU Utilization (Decode) | `2.57%` – `3.29%` | **`2.52%` – `3.28%`** | ~3% of 1 core |

*\*The LFM3 A/B compiler comparison above was recorded on an earlier pre-`v0.1.0` kernel revision to isolate toolchain codegen parity under identical C/ASM source; with subsequent paired-Q4 shard packing and prefetch tuning, the `v0.1.0` runtime reaches `148.6–153.3 tok/s` prefill and `15.3–16.0 tok/s` decode at 2K–4K (see [Q6-NATIVE-LFM3.md](Q6-NATIVE-LFM3.md)).*
