# 開発・保守ノート

[English version (CONTRIBUTING.md)](CONTRIBUTING.md)

この文書は、`dragon-q6a-hexagon-llm` を今後アップデート・機能拡張する際（Bonsai 2 4B/9B の追加、LFM3-2B 対応、d1-2B 等の独自量子化モデル追加、将来の統合ランタイム化など）の設計方針とリリース前確認手順をまとめた開発メモです。

---

## 1. 基本設計方針

### 1.1 オープンツールチェーンとライセンス境界
- **上流 LLVM による DSP ビルド**：Hexagon v68 DSP 共有ライブラリ（`*_skel.so`, `libggml-htp-v68.so`）は、プロプライエタリな Hexagon SDK ヘッダーや静的アーカイブに依存せず、上流の公式 LLVM/Clang（`--target=hexagon -mcpu=hexagonv68 -nostdinc`）、LLVM 同梱リソースヘッダー、`platform/cdsp-abi/`、およびビルド時 HMX 命令生成器（`platform/hmx-codegen/gen_hmx_v68.py`）でビルドします。
- **ホストビルド**：Linux ARM64 バイナリは標準の GCC/G++ でビルドし、システム共有ライブラリおよび BSD ライセンスの `libcdsprpc.so` を動的リンクします。
- **ビルド端末パスの除去**：コンパイル時はソースルート・一時ディレクトリに対して `-ffile-prefix-map` を指定し、ホストバイナリには `strip --strip-unneeded` を適用して ELF 内にローカルパスが残らないようにします。
- **モデル重み・配布元アセットの分離**：モデル重み（`.gguf`, `.bin`）、生テンソルダンプ（`.f32`）、およびモデル配布元ライセンスの対象となる `tokenizer.json` 等はリポジトリに含めず、利用者が取得した GGUF から初回起動時にローカル抽出します。
- **権利表示の同期**：上流リビジョンや依存関係を変更した際は、`NOTICE`、`THIRD_PARTY_LICENSES/ORIGINS.txt`、`runtimes/bonsai-ggml/source-lock.json` をあわせて更新します。

### 1.2 ランタイム・ベンチマーク方針
- **cDSP 推論**：NPU 実行パスの主要演算は Hexagon v68（Scalar / Dual HVX / 整数 HMX）上で実行し、CPU 参照モード（`--backend cpu`）とは明示的に区別します。
- **自動 DDR DVFS と公正な計測**：通常動作・公開ベンチマークともに標準ファームウェアの自動 DDR 制御（`auto`）を既定とし、実用サンプリング設定と Greedy（`temperature = 0`）の両方の実測値とメモリ占有量を併記します。
- **素直な CLI 挙動**：裏で暗黙の System Prompt を付与せず（`--system` 指定時のみ送信）、公式重みの可逆パッキングでは元の量子化コードとスケールを保持します。

---

## 2. モデル追加・将来の統合ランタイム拡張メモ

```text
platform/               Hexagon v68 cDSP ABI・整数HMX生成器・LLVM 24 取得基盤
runtimes/q6-native/     独自 C ランタイム（LFM3-1.7B。LFM3-2B・独自量子化・統合ランタイムの母体）
runtimes/bonsai-ggml/   ggml-hexagon v68 バックエンド＆ 1.75-bpw 三値カーネル（Bonsai 2 2B。4B/9B 拡張対応）
prebuilt/linux-aarch64/ SHA-256 検証済みの ARM64 + Hexagon v68 ビルド済みバイナリ群
```

### 2.1 Bonsai 2 4B / 9B を追加する場合（`runtimes/bonsai-ggml/`）
1. 自動 DDR 制御下で 4B / 9B の VTCM・DMA・HMX パラメータをチューニングし、実機検証を行います。
2. `runtimes/bonsai-ggml/tools/model-catalog.json` に `"4B"` / `"9B"` エントリ（Hugging Face リポジトリ、コミット、ファイル名、SHA-256、`vmem_mib`、`batch`、`tuning_flags`）を追加します（`./bonsai --model`・`fetch-model.py`・`model-config.py` が動的に認識します）。
3. 単体カーネル試験、シード固定時の決定性、CPU 参照との Perplexity/KL 比較、長文安定性を確認してベンチマーク・メモリ表を更新します。

### 2.2 LFM3-2B や独自量子化モデル（d1-2B 等）を追加する場合（`runtimes/q6-native/`）
1. テンソル読込（`q6-model.c`）・実行制御（`q6-engine.c`）・Hexagon カーネル（`dsp/`）の分離を保って拡張します：
   - **LFM3-2B**：GGUF の SHA-256 とレイアウト定義を `runtimes/q6-native/tools/` に追加し、重み復元照合を通したうえで `./lfm3` に `--model` 選択を追加します。
   - **d1-2B（独自量子化／非 Causal Set Readout 等）**：Causal Decode ループとは別に専用 Executor を登録します。独自量子化した重み自体は Hugging Face Hub（`PrismPhi/...`）等で配布し、本リポジトリには変換スクリプト・SHA-256 マニフェスト・ランタイムを収録します。

---

## 3. リリース・Push 前の確認チェックリスト

1. **クリーン再ビルドとマニフェスト更新**：
   - 変更した DSP `.so`（`scripts/build-dsp.sh`、`DT_NEEDED = 0` および `fastrpc_shell_3` シンボル解決の確認）と ARM64 バイナリ（`scripts/build-host.sh`）を再ビルドし、`prebuilt/linux-aarch64/manifest.json` と `source-lock.json` を更新します。
2. **Dragon Q6A 実機のクリーンディレクトリでの動作確認**：
   - 実機の別ディレクトリで `./setup.sh` → `./lfm3` / `./bonsai` / `platform/smoke-test` / `benchmark.py` が単体で動作することを確認します。
3. **自動監査スクリプトの実行**：
   ```bash
   python3 tools/audit-release.py
   ```
   `AUDIT PASSED` が出ることを確認してからコミット・Push します。
