# Development and Maintenance Notes

[日本語版はこちら (CONTRIBUTING.ja.md)](CONTRIBUTING.ja.md)

This document summarizes practical design, licensing, and verification conventions for maintaining and extending `dragon-q6a-hexagon-llm` (such as adding Bonsai 2 4B/9B profiles, LFM3-2B, custom quantization formats, or unified runtime components).

---

## 1. Design Conventions

### 1.1 Open Toolchain and License Boundaries
- **Upstream DSP builds**: Compile Hexagon v68 DSP shared libraries (`*_skel.so`, `libggml-htp-v68.so`) with upstream LLVM/Clang (`--target=hexagon -mcpu=hexagonv68 -nostdinc`), LLVM's built-in resource headers, `platform/cdsp-abi/`, and the build-time HMX instruction generator (`platform/hmx-codegen/gen_hmx_v68.py`), without depending on proprietary Hexagon SDK headers or archives.
- **Host builds**: Compile Linux ARM64 binaries with standard GCC/G++, linking dynamically against system libraries and BSD-licensed `libcdsprpc.so`.
- **Path-clean binaries**: Pass `-ffile-prefix-map` for source and scratch directories and run `strip --strip-unneeded` on host binaries so local workstation paths do not leak into ELF sections.
- **External model weights**: Keep model checkpoints (`.gguf`, `.bin`), tensor dumps (`.f32`), and model-vendor tokenizer files outside the repository; extract tokenizer assets locally from user-downloaded GGUF files on first run.
- **Attribution updates**: When changing an upstream commit or third-party dependency, update `NOTICE`, `THIRD_PARTY_LICENSES/ORIGINS.txt`, and `runtimes/bonsai-ggml/source-lock.json`.

### 1.2 Runtime and Benchmark Conventions
- **cDSP execution**: Target Hexagon v68 (Scalar / Dual HVX / Integer HMX) for NPU inference paths, keeping CPU reference modes explicit (`--backend cpu`).
- **Automatic DDR DVFS**: Measure and publish default benchmarks under standard firmware-managed DDR scaling (`auto`), and report both practical stochastic sampling and `temperature = 0` greedy decoding.
- **Transparent CLI defaults**: Avoid hidden default system prompts (send a system prompt only when `--system` is specified), and preserve upstream quantized codes and scales in reversible packing paths.

---

## 2. Extending Model Support

```text
platform/               Shared Hexagon v68 cDSP ABI, HMX codegen, and LLVM 24 bootstrap
runtimes/q6-native/     Standalone C runtime (LFM3-1.7B; extensible to LFM3-2B, custom quant, unified runtime)
runtimes/bonsai-ggml/   ggml-hexagon v68 backend and 1.75-bpw ternary kernels (Bonsai 2 2B; extensible to 4B/9B)
prebuilt/linux-aarch64/ Verified ARM64 + Hexagon v68 prebuilt binaries and manifest.json
```

### 2.1 Adding Bonsai 2 4B / 9B (`runtimes/bonsai-ggml/`)
1. Tune and validate VTCM / DMA / HMX parameters on hardware under automatic DDR DVFS.
2. Add `"4B"` / `"9B"` entries (Hugging Face repo, commit revision, filename, SHA-256, `vmem_mib`, `batch`, `tuning_flags`) to `runtimes/bonsai-ggml/tools/model-catalog.json` (`./bonsai --model`, `fetch-model.py`, and `model-config.py` pick up catalog entries automatically).
3. Verify kernel tests, seeded determinism, CPU reference perplexity/KL parity, and long-context stability before updating the benchmark and memory tables.

### 2.2 Adding LFM3-2B or Custom-Quantized Models (`runtimes/q6-native/`)
1. Keep container loading (`q6-model.c`), engine scheduling (`q6-engine.c`), and Hexagon v68 kernels (`dsp/`) modular:
   - **LFM3-2B**: Add the GGUF SHA-256 and tensor layout table under `runtimes/q6-native/tools/`, verify weight round-trip values, and expose `--model` in `./lfm3`.
   - **Custom quantization / non-causal models (e.g., d1-2B)**: Register a dedicated attention-mask / parallel-readout executor rather than overloading the causal decode loop. Host custom-quantized checkpoints on Hugging Face Hub (`PrismPhi/...`) while keeping packing scripts, checksums, and runtime code in this repository.

---

## 3. Pre-Release Verification Checklist

1. **Rebuild and Refresh Manifests**:
   - Rebuild modified DSP `.so` (`scripts/build-dsp.sh`, checking `DT_NEEDED = 0` and `fastrpc_shell_3` symbol resolution) and ARM64 binaries (`scripts/build-host.sh`), then update `prebuilt/linux-aarch64/manifest.json` and `source-lock.json`.
2. **Clean-Directory Hardware Check**:
   - Verify `./setup.sh`, `./lfm3`, `./bonsai`, `platform/smoke-test`, and `benchmark.py` from a clean directory on Radxa Dragon Q6A.
3. **Release Hygiene Audit**:
   ```bash
   python3 tools/audit-release.py
   ```
   Confirm `AUDIT PASSED` before pushing.
