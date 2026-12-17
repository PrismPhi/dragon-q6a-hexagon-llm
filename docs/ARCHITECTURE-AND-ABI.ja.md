# Hexagon v68 アーキテクチャ・Clean-Room cDSP ABI・上流 LLVM 24 ビルド解説

[English version (ARCHITECTURE-AND-ABI.md)](ARCHITECTURE-AND-ABI.md)

`dragon-q6a-hexagon-llm` は、プロプライエタリな Qualcomm Hexagon SDK や Hexagon Tools のヘッダー・コンパイラ・静的ライブラリに依存せず、**上流の公式 LLVM/Clang 24** と **公開 FastRPC / QAIC** を用いて Radxa Dragon Q6A（Qualcomm QCS6490 / Hexagon v68 cDSP）向けの推論カーネルをビルド・実行します。

---

## 1. ツールチェーンと Clean-Room ABI 構成

```mermaid
flowchart TD
  ISA["platform/hmx-codegen/hmx_v68_isa.json<br/>(整数 HMX 8 命令のオペコード・ビット定義)"] --> GEN["gen_hmx_v68.py<br/>(ビルド時インラインヘッダー生成器)"]
  GEN --> HDR["hmx_v68_inline.h<br/>(固定レジスタ .word インライン関数)"]
  ABI["platform/cdsp-abi/<br/>(Clean-Room QuRT/HAP + BSD FastRPC ヘッダー)"] --> CLANG["上流 Clang 24<br/>(--target=hexagon -mcpu=hexagonv68 -nostdinc)"]
  LLVMH["LLVM 24 組込ヘッダー<br/>(hexagon_protos.h / hvx_hexagon_protos.h)"] --> CLANG
  HDR --> CLANG
  SRC["各ランタイムの DSP カーネル<br/>(q6-native / bonsai-ggml)"] --> CLANG
  CLANG --> LLD["上流 ld.lld 24 + cdsp-skel.ld<br/>(4 KiB 境界 SysV 共有ライブラリ)"]
  LLD --> SO["liblfm_htp_skel.so / libggml-htp-v68.so<br/>(DT_NEEDED = 0 / fastrpc_shell_3 で動的解決)"]
```

### 1.1 `-nostdinc` によるヘッダー境界の分離
DSP 側の各コンパイル単位には `-nostdinc` を指定し、インクルード経路を以下の 4 系統に限定しています：
1. **上流 LLVM 24 リソースヘッダー**（`Apache-2.0 WITH LLVM-exception`）：`<hexagon_types.h>`, `<hexagon_protos.h>`, `<hvx_hexagon_protos.h>`, `<stdint.h>`, `<stddef.h>`, `<stdbool.h>`
2. **公開 FastRPC インターフェースヘッダー**（`BSD-3-Clause`、`qualcomm/fastrpc` v1.0.8）：`remote.h`, `rpcmem.h`, `dspqueue.h`, `AEEStdDef.h`, `AEEStdErr.h`, `HAP_debug.h`, `HAP_farf.h`
3. **Clean-Room cDSP ABI ヘッダー**（`Apache-2.0`、`platform/cdsp-abi/`）：最小フリースタンディング C 宣言（`libc/*.h`）および QCS6490 `fastrpc_shell_3` ファームウェア ABI 構造体（`HAP_power.h`, `HAP_vtcm_mgr.h`, `HAP_mem.h`, `HAP_perf.h`, `qurt_*.h`）。主要な構造体サイズとオフセットはコンパイル時の `_Static_assert` で検証しています：
   - `HAP_power_request_t`：**120 バイト**（`+0x00` に `type`、`+0x08` から `hvx` / `hmx` / `apptype` / `mips_bw` / `dcvs_v3` クロック・バス帯域投票の共用体）
   - `HAP_power_response_t`：**16 バイト**（`+0x00` に `type`、`+0x08` に応答値共用体）
   - `qurt_thread_attr_t`：**36 バイト**（`name[16]` `+0x00`, `priority` `+0x12`, `stack_size` `+0x18`, `stack_addr` `+0x1c`, `detach_state` `+0x20`）
   - `qurt_mutex_t` / `qurt_cond_t`：**16 バイト**（8 バイト整列）
4. **RPC スケルトン**：`q6-native` 用の Clean-Room `Apache-2.0` FastRPC マーシャラ（`runtimes/q6-native/rpc/lfm_htp_skel.c`）、および `bonsai-ggml` 用の公開 QAIC 生成スケルトン（`BSD-3-Clause-Clear`、`runtimes/bonsai-ggml/rpc/htp_iface_skel.c`）

### 1.2 cDSP 動的ローダ互換リンカスクリプト（`cdsp-skel.ld`）と外部シンボル解決
QCS6490 の cDSP ローダ（`fastrpc_shell_3`）は、SysV ハッシュテーブル、`PT_DYNAMIC`、および 4 KiB ページ整列の 2 つの `PT_LOAD` セグメント（`R|X` コード領域と `R|W` データ領域、RELRO なし）を要求します。リンクには上流 `ld.lld` を使用します：
```text
-shared -Bsymbolic --threads=1 --hash-style=sysv -z max-page-size=4096 -z norelro -T platform/cdsp-abi/cdsp-skel.ld
```
生成される両 DSP `.so` は **`DT_NEEDED = 0`** となり、約 50〜56 個の未定義外部シンボル（`HAP_request_VTCM`, `HAP_power_set`, `HAP_mmap`, `qurt_thread_create`, `qurt_hvx_lock`, `qurt_hmx_try_lock`, `dspqueue_*`, 数学関数・アロケータ等）はすべて実機 cDSP 上の `fastrpc_shell_3` から動的解決されます（`bonsai-ggml` では `--wrap={malloc,calloc,free,realloc,memalign}` で cDSP アロケータに接続）。

### 1.3 ビルド時 整数 HMX 命令コード生成（`platform/hmx-codegen/`）
上流 LLVM 24 は Hexagon v68 のスカラおよび 128 バイト HVX 組込関数を標準サポートしており、v68 整数 HMX 行列命令はビルド時コード生成器から `.word` として発行します：

| `hmx_v68_isa.json` 定義 | 生成インライン関数 | 固定レジスタ | 推論カーネルでの役割 |
|---|---|---|---|
| `mxclracc` | `HEX_HMX_CLRACC()` | — | 32×32 HMX 内部アキュムレータのゼロクリア |
| `mxmem2_bias` | `HEX_HMX_BIAS(ptr)` | `r12` | VTCM 上の 256 バイト ゼロ点／オフセット補正バイアスのロード |
| `pair_ub_b` | `HEX_HMX_MPY_UB_B(a, w, len)` | `r12, r13, r14` | 単一タイル `uint8 × int8` 行列積和（A `2048 B` × W `1024 B`） |
| `deep_pair_ub_b` | `HEX_HMX_MPY_UB_B_DEEP(a, w, len)` | `r12, r13, r14` | 連続 K パネルを一括処理する `:deep` マルチタイル `uint8 × int8` 積和 |
| `mxaccshl` | `HEX_HMX_SHL16()` | — | アキュムレータを 16-bit 左シフトし下位 16-bit 部分積を取り出し位置へ移動 |
| `mxcvta_uh` | `HEX_HMX_STORE_UH(dst, off)` | `r12, r13` | アキュムレータから VTCM へ 16-bit 整数タイル（`2048 B`）を書き出し |
| `mxcvta_uh_r` | `HEX_HMX_RETAIN_UH(dst, off)` | `r12, r13` | アキュムレータ値を保持したまま上位 16-bit を非破壊読み出し |
| `mxcvtr_ub_r` | `HEX_HMX_RETAIN_UB(dst, off)` | `r12, r13` | 64 行 HMX INT8 FlashAttention で用いるバイトプレーン非破壊読み出し |

---

## 2. コンパイラ最適化・カーネル・Linux FastRPC の実装知見

### 2.1 上流 LLVM 24 における HVX ベクトルコピーの `memcpy` 置換問題と対策
上流 LLVM 24（`-O2`/`-O3`）では、`LoopIdiomRecognize` および `MemCpyOpt` パスが `HVX_Vector` / `HVX_UVector` の連続ロード・ストアループ（**DDR↔VTCM 間や VTCM 内の 128 バイト単位コピー**を含む）を C 標準関数の `memcpy@plt` / `memmove@plt` 呼び出しに変換します。

QCS6490 cDSP 上で `fastrpc_shell_3` 内の `memcpy` が呼ばれると、1 サイクル 128 バイト転送の HVX `vmem` ではなくスカラコピーになり、VTCM スカラアクセスのストールが重なって大幅な遅延が生じます。これに対し、ベクトル翻訳単位へ `-fno-builtin-memcpy -fno-builtin-memmove` と `-DHEX_CDSP_INLINE_SMALL_MEMCPY=1`（定数 `<= 16` バイトの構造体・レーンコピーのみ `__builtin_memcpy` を使うインラインラッパ）を適用することで、HVX `vmem` ループを維持しています：

| Bonsai 2B `1024/8` Prefill 演算子 | ベンダ基準 (`us`) | 対策前 LLVM 24 (`us`) | 対策後 LLVM 24 (`us`) | 解消したボトルネック |
|---|---:|---:|---:|---|
| `GATED_DELTA_NET` (180 回) | `866,102` | `1,287,716` (`+48.7%`) | **`866,329` (`+0.03%`)** | `gdn-prefill-chunk.h` 内の `memmove`/`memcpy` 6 箇所 |
| `SSM_CONV` (18 回) | `73,263` | `168,827` (`+130.4%`) | **`66,337` (`-9.45%`)** | `prefill_transpose` 内の `memmove@plt` |
| `CONCAT` (18 回) | `34,371` | `136,254` (`+296.4%`) | **`31,737` (`-7.66%`)** | 状態連結時の `memmove@plt` |
| `MUL_MAT` (`pq2_0` HMX, 1,476 回) | `1,677,480` | `1,655,695` (`-1.30%`) | **`1,655,823` (`-1.29%`)** | `.word` HMX プロデューサループ |
| **Prefill バッチ合計 (`1024/8`)** | `4,150,120` | `4,901,324` (`+18.1%`) | **`4,174,279` (`+0.58%`)** | ベンダ基準比 `0.6%` 以内に収束 |

### 2.2 `-mhvx-ieee-fp` の明示・`-mno-hvx` スレッド分離・QuRT キャッシュ定数
- **`-mhvx-ieee-fp`**：上流 Clang 24 では `-mhvx=v68` のみでは `__HVX_IEEE_FP__` が定義されないため、HVX QFloat / FP16 / FP32 変換組込関数を使う翻訳単位には `-mhvx=v68 -mhvx-length=128B -mhvx-ieee-fp` を指定します。
- **`-mno-hvx` による HMX プロデューサ分離**：QCS6490 の HVX ハードウェアコンテキストは 2 基です。2 本の Dual-HVX ワーカーが両コンテキストをロックしている間に並列動作するスカラ HMX プロデューサ（`native-hmx-producer.c` 等）は、`-mno-hvx -mhmx` でビルドして HVX 命令の混入を防いでいます。
- **QuRT キャッシュ制御定数**：QCS6490 の QuRT ABI では `QURT_MEM_CACHE_FLUSH_ALL` (`3`) と `QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL` (`4`) が別機能として定義されており（`qurt_consts.h`）、DMA / VTCM 同期時の誤用を防ぐため両者を区別しています。

### 2.3 Linux FastRPC / GLINK ライフサイクル・VTCM ハンドオフ・OS 再起動なしの `0xffffffff` 復旧
Radxa Dragon Q6A（Ubuntu 24.04 Linux カーネル環境）の cDSP 実行基盤には以下の特徴があります：
- ユーザー空間の `cdsprpcd` デーモンではなく、カーネルの `remoteproc`（`a300000.remoteproc`, `qcom/qcs6490/radxa/dragon-q6a/cdsp.mbn`）・12 個の IOMMU Context Bank（`compute-cb@1..8,11..14`）・`qcom_fastrpc` および GLINK（`fastrpcglink-apps-dsp`）経由で cDSP セッションが開閉されます。
- **2 MiB VTCM の自動ハンドオフ**：`./lfm3` 起動時は待機中のバックグラウンド `./bonsai` サーバーを自動停止して VTCM を解放し（`run-local.sh`）、逆に `./bonsai` 起動時は `.q6-native-session.lock` で対話中の LFM3 セッションを保護します。
- **`error 0xffffffff` の原因と無再起動リセット**：非同期 PD 解放直後の競合に対しては両ランタイムともバックオフ再試行を行います。一方、プロセスの強制終了等でカーネル GLINK チャネルが RX intent タイムアウト（`dmesg` 上の `a300000.remoteproc:glink-edge: intent request timed out`）に陥った場合は、`./bonsai --reset-cdsp` を実行すると `/sys/class/remoteproc/remoteproc*/state`（`stop` → `start`）経由で約 80 ms で `cdsp.mbn` が再起動し、OS を再起動せずに復旧できます。

---

## 3. 実機ベンチマーク比較（ベンダツールチェーン版 vs 上流 LLVM 24 版）

Radxa Dragon Q6A 実機（Ubuntu 24.04 ARM64、ファームウェア自動 DDR 制御、熱ドリフトを相殺するインタリーブ A/B/B/A 計測の中央値）：

| ワークロード | 評価項目 | ベンダツールチェーン基準 | 上流 LLVM 24 ビルド版 | 差分 |
|---|---|---:|---:|---:|
| **LFM3-1.7B (`QAD-Q4_0`)** | 296 行列カーネル精度検査 | 296/296 PASS | **296/296 PASS** | 全件合格 |
| **LFM3-1.7B (`QAD-Q4_0`)** | Prefill 速度 (`ctx 2048` / `4096`, スイープ基準) | `142.39` / `136.82` tok/s | **`139.86` / `134.66` tok/s** | `-1.78%` / `-1.58%` |
| **LFM3-1.7B (`QAD-Q4_0`)** | 持続 Decode 速度 (`ctx 2048` / `4096`, スイープ基準) | `14.36` / `13.27` tok/s | **`14.28` / `13.21` tok/s** | `-0.56%` / `-0.42%` |
| **Bonsai 2 2B (`PQ2_0`)** | バックエンド単体試験 (10種) + HMX FA (48/48) | 全項目 PASS | **全項目 PASS** | 全件合格 |
| **Bonsai 2 2B (`PQ2_0`)** | Prefill 速度 (`128` / `1024` 入力トークン) | `179.81` / `242.75` tok/s | **`178.03` / `239.73` tok/s** | `-0.99%` / `-1.25%` |
| **Bonsai 2 2B (`PQ2_0`)** | 持続 Decode 速度 (`64` / `128` 生成, `temp=0`) | `35.19` / `34.26` tok/s | **`35.23` / `34.40` tok/s** | **`+0.12%` / `+0.43%`** |
| **両ランタイム共通** | Decode 中のホスト ARM CPU 使用率 | `2.57%` – `3.29%` | **`2.52%` – `3.28%`** | 1コア換算で約 3% |

*\*上表の LFM3 ツールチェーン A/B 比較は、同一 C/ASM ソース下でのコンパイラ出力差を分離評価した `v0.1.0` 以前のスイープ基準値です。その後の Paired-Q4 シャード配置とプリフェッチ調整を反映した `v0.1.0` 公開版では、2K〜4K で Prefill `148.6–153.3 tok/s`・Decode `15.3–16.0 tok/s` に到達しています（[Q6-NATIVE-LFM3.ja.md](Q6-NATIVE-LFM3.ja.md) 参照）。*
