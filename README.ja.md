# dragon-q6a-hexagon-llm

[English README (README.md)](README.md)

**Qualcomm Hexagon SDK / Hexagon Tools / QNN / SNPE に依存せず**、**上流の公式 LLVM/Clang 24** でビルドした独自 128-byte Dual-HVX ＆ 整数 HMX カーネルにより、**Radxa Dragon Q6A（Qualcomm QCS6490 / Hexagon v68 cDSP）** の NPU 上で LLM 推論を実行するオープンソースランタイム集です。

---

## 主な特徴

- **Dragon Q6A 実機ですぐ推論可能**：`prebuilt/linux-aarch64/` にビルド・検証済みの ARM64 ホストバイナリと Hexagon v68 DSP バイナリ一式を収録しています。標準の Linux cDSP FastRPC ドライバ（`/dev/fastrpc-cdsp*`）が有効な Dragon Q6A があれば、公式 GGUF 重みを取得してすぐに NPU 推論を開始できます。
- **オープンソースツールチェーンによる再現ビルド（`x86_64` ＆ 実機 `arm64` セルフビルド対応）**：DSP 共有ライブラリ（`DT_NEEDED = 0`）を、上流の Clang/LLD 24（`--target=hexagon -mcpu=hexagonv68 -nostdinc`）、Clean-Room cDSP ABI 層（`platform/cdsp-abi/`）、およびビルド時 整数 HMX 命令コード生成器（`platform/hmx-codegen/`）でビルドしています。Ubuntu 24.04 `x86_64`（Linux / WSL2）でのクロスビルドに加え、Dragon Q6A 実機（`arm64`）上でのセルフビルドにも対応しています。
- **2 種類の Hexagon v68 特化ランタイムを収録**：
  - **`q6-native` — Liquid AI LFM3-1.7B (`QAD-Q4_0`)**：Embedding、全 24 層（ShortConv + GQA ハイブリッド）、12.8 万語彙の Tied LM Head（250 MiB 可逆 6-bit DDR キャッシュ付き）、および **cDSP 内確率サンプリング（`temperature` / `min_p` / `top_p` / `top_k` / `seed`）・Greedy `argmax`** までモデル演算を cDSP 上で実行する独自 C ランタイム。
  - **`bonsai-ggml` — PrismML Ternary Bonsai 2 2B (`PQ2_0`)**：主要な 1.58-bit 三値重み行列をスケール込み **1.75 bits/weight**（基数 3・`5 trits/byte` 無損失パッキング）のまま DDR に保持し、Dual-HVX `VLUT` Decode、2 MiB VTCM 内オンザフライ整数 HMX Prefill、融合 Gated Delta Net（`GDN`）、および GQA4 **整数 HMX Prefill & Decode FlashAttention**（16K 長文脈でも **26.1〜28.1 tok/s** の Decode を維持）を組み合わせたカスタム `HTP0` バックエンド。
- **低 ARM CPU 負荷 ＆ 自動 DDR DVFS**：共有メモリ Mailbox とスリープ待機により生成中の ARM CPU 使用率は 1 コア換算で 2.5%〜3.6% 程度に抑えられ、root 権限での DDR クロック固定なし（標準ファームウェア自動 DVFS）で動作します。

---

## 実機ベンチマーク性能・メモリ占有量（Radxa Dragon Q6A）

測定環境：Radxa Dragon Q6A（Qualcomm QCS6490, 12 GB LPDDR5, Ubuntu 24.04 ARM64, ファームウェア自動 DDR DVFS, 上流 LLVM 24 ビルド版 DSP バイナリ）。**実用サンプリング（CLI 既定設定）** と **Greedy（`temperature = 0`）** の両方の実測 Decode 速度を併記しています：

| モデル | 量子化形式 | ワークロード (`入力 / 生成`, Context) | Prefill (`tok/s`) | Decode — Sampling (`tok/s`)\* | Decode — Greedy `temp=0` (`tok/s`)\*\* | ホスト CPU (1コア比) |
|---|---|---|---:|---:|---:|---:|
| **Ternary Bonsai 2 2B** | 公式 `PQ2_0` → `1.75 bpw` (`B5`) | `128–256 / 64` (`ctx 2048`) | **177.9 – 211.0** | **31.6 – 31.9** | **34.2 – 35.2** | `2.5% – 3.5%` |
| **Ternary Bonsai 2 2B** | 公式 `PQ2_0` → `1.75 bpw` (`B5`) | `1024 / 128` (`ctx 2048`) | **239.8 – 243.1** | **31.4** | **34.4** | `2.6% – 3.5%` |
| **Ternary Bonsai 2 2B** | 公式 `PQ2_0` → `1.75 bpw` (`B5`) | `16384 / 128` (`ctx 16640`) | **201.6 – 203.3** | **26.1** | **28.1** | `3.1% – 3.6%` |
| **LFM3-1.7B** | 公式 `QAD-Q4_0` → タイル `Q6M1` | `128 / 128` (`ctx 2048`) | **151.6 – 153.3** | **15.7** | **16.0** | `3.3%` |
| **LFM3-1.7B** | 公式 `QAD-Q4_0` → タイル `Q6M1` | `512 / 128` (`ctx 4096`) | **148.6 – 150.7** | **15.3** | **15.7** | `3.3%` |
| **LFM3-1.7B** | 公式 `QAD-Q4_0` → タイル `Q6M1` | `16384 / 128` (`ctx 17000`) | **108.3 – 109.6** | **9.0** | **9.0** | `3.3%` |

*\*Sampling 列は各 CLI の既定サンプリング設定（Bonsai 2 2B：`temp=0.7, top_p=0.95, top_k=40, min_p=0.05`［ホスト Top-K/Top-P/Min-P チェーン］、LFM3-1.7B：`temp=0.3, min_p=0.15`［全語彙 logits のホストコピーなしで cDSP 内実行］）での実測値です。*
*\*\*Greedy（`temp=0`）列は Bonsai（`-t 0`）では DSP 内 LM Head 末尾 `argmax` 融合＋4 KiB 共有メモリグラフリプレイ、LFM3（`-t 0`）では Dual-HVX `argmax` 使用時の実測値です。*

### メモリ占有量（Host RSS と NPU 共有メモリ込みの実メモリ消費）

FastRPC を用いる NPU ランタイムでは、モデル重みや KV キャッシュの大部分が ARM プロセスの通常 `VmRSS` ではなく共有 DMA バッファ（`dmabuf` / `rpcmem`）および cDSP ヒープ上に確保されます。実機での両指標の実測値は以下の通りです：

| ランタイム / モデル | Context 設定 | ホストプロセス `VmRSS` | NPU `dmabuf` / cDSP 側主要確保量 | ボード全体の実メモリ増加量 (`ΔMemAvailable`)\* |
|---|---:|---:|---:|---:|
| **Bonsai 2 2B** (`llama-server`) | `2048` *(既定)* | `~156 MiB` (`VmHWM ~233 MiB`) | `~473 MiB` (`dmabuf` 12 本) | **`~609 MiB` (`~0.59 GiB`)** |
| **Bonsai 2 2B** (`llama-server`) | `4096` | `~153 MiB` (`VmHWM ~233 MiB`) | `~497 MiB` (`dmabuf` 12 本) | **`~640 MiB` (`~0.63 GiB`)** |
| **Bonsai 2 2B** (`llama-server`) | `16640` *(16K)* | `~156 MiB` (`VmHWM ~233 MiB`) | `~647 MiB` (`dmabuf` 12 本) | **`~806 MiB` (`~0.79 GiB`)** |
| **LFM3-1.7B** (`lfm-run` + cDSP) | `2048` *(既定)* | `~3.6 MiB` *(+ Python CLI `~188 MiB`)* | 重み `~1.19 GiB` + Head cache `250 MiB` + Mirror `13 MiB` | **`~1,572 MiB` (`~1.54 GiB`)** *(+ Python CLI)* |
| **LFM3-1.7B** (`lfm-run` + cDSP) | `4096` | `~3.6 MiB` *(+ Python CLI `~188 MiB`)* | 重み `~1.19 GiB` + Head cache `250 MiB` + Mirror `25 MiB` | **`~1,614 MiB` (`~1.58 GiB`)** *(+ Python CLI)* |
| **LFM3-1.7B** (`lfm-run` + cDSP) | `17000` *(16K)* | `~3.6 MiB` *(+ Python CLI `~188 MiB`)* | 重み `~1.19 GiB` + Head cache `250 MiB` + Mirror `101 MiB` + 17K KV | **`~2,043 MiB` (`~2.00 GiB`)** *(+ Python CLI)* |

*\*`ΔMemAvailable` は起動前と Prefill・Decode 実行後の `/proc/meminfo` `MemAvailable` の差分で、ホスト＋NPU DMA 領域を含む実メモリ消費量を表します。LFM3 の Python CLI（`tokenizers` + `jinja2`）は `./lfm3` 実行中のみ常駐し、Bonsai の `chat.py` は標準ライブラリのみ（約 `18 MiB`）で動作します。*

### 数値精度・CPU 参照実装との一致検証

独自 HVX / 整数 HMX カーネルはいずれも公式 GGUF の量子化値を再量子化せずに保持しており、同一 GGUF を用いた独立 `llama.cpp` CPU 参照実行との Teacher-Forced 比較および単体・長文テストで検証しています：

| モデル / ランタイム | CPU 参照比較条件（cDSP vs. CPU `llama.cpp`） | Top-1 一致率 | 平均 KL 情報量 (`Mean KLD`) | Perplexity / NLL 差 | 単体カーネル・長文検証 |
|---|---|---:|---:|---:|---|
| **Ternary Bonsai 2 2B** (`bonsai-ggml`) | 英語（WikiText-2 抜粋, `510` 位置） | **`99.02%`** (`505/510`) | `0.00068` | PPL `23.78` vs. `23.87` (**`-0.35%`**) | `test-backend-ops` `10/10` スイート、HMX FA `48/48` (`max_abs <= 6.1e-4`)、**16K Passkey 合格** |
| **Ternary Bonsai 2 2B** (`bonsai-ggml`) | 日本語テキスト（`510` 位置） | **`98.04%`** (`500/510`) | `0.00108` | PPL `61.03` vs. `60.72` (**`+0.51%`**) | 上流 LLVM 24 対 SDK ビルド差 `ΔNLL = +0.0015`、シード固定再現性 合格 |
| **LFM3-1.7B** (`q6-native`) | 日本語 Teacher-Forced（`55` 位置, F16 KV） | **`100.0%`** (`55/55`) | `0.00138` | NLL `0.5264` vs. `0.5225` (PPL `1.693`) | 全 `287/287` テンソル無損失復元、行列検査 `296/296` (`rel_rms <= 6.26e-7`) |
| **LFM3-1.7B** (`q6-native`) | 英日混合コーパス（`512` 位置, F16 KV） | **`96.29%`** (`493/512`) | `0.02786` | NLL `2.9864` vs. `3.0187` (PPL `19.81`) | **2K / 4K / 8K / 16K Passkey `4/4` 合格**、シード固定再現性 合格 |

*\*上表は同一の公式量子化済み GGUF に対する CPU 実行と NPU カーネル実行の数値整合性を確認する固定サンプル比較です（非量子化 BF16 やデータセット全体の一般タスクスコアではありません）。*

> **対話 CLI 表示値とバッチベンチマーク値の見え方について**：
> 1. **長文対話のマルチターン履歴キャッシュ（1 ターン目 `140〜240 tok/s` → 短文追質問ターンで `30〜65 tok/s` 前後・仕様）**：両ランタイムとも前ターンまでの会話履歴（KV・畳み込み/GDN 状態）をキャッシュ再利用し、**新しく追加された差分トークンのみ**を Prefill します。たとえば 3,000 トークンの長文の次ターンで 20 トークンの短い質問を送った場合、実際の応答待ち時間（TTFT）は **`約 0.5〜0.8 秒`**（全履歴を再計算する場合の `12〜21 秒` より大幅に高速）で完了しますが、`tok/s` は「差分の 20 トークン ÷ 0.55 秒」で算出されるため、32 行 HMX パネル準備の固定費や小バッチ経路（LFM3 では `batch < 32` 時に `batch >= 96` 用 HMX FlashAttention ではなくトークン単位の長文 KV 参照経路を使用）の比率が見かけ上大きく出ます。CLI ステータスには `(20 new, 2967 cached)` のように新規評価数とキャッシュ再利用数を併記しています。
> 2. **短文単発入力と自動 LPDDR5 DVFS**：1 文（10〜30 トークン）の単発入力でも 32 行 HMX タイル準備コストがかかるため `45〜90 tok/s` 前後となり、128〜1,024 トークン以上の入力で `149〜243 tok/s` に伸びます。また、入力待ちのアイドル後は最初の約 0.3〜1.0 秒かけて LPDDR5 クロックが省電力状態から立ち上がるため、短い応答では昇圧途中の平均速度が表示されます。

---

## クイックスタート（Radxa Dragon Q6A 実機）

### 事前要件
- Qualcomm cDSP FastRPC ドライバ（`/dev/fastrpc-cdsp` または `/dev/fastrpc-cdsp-secure`）が有効な Radxa Dragon Q6A（Ubuntu 24.04 ARM64）
- 必須システムパッケージの導入：
  ```bash
  sudo apt-get update && sudo apt-get install -y python3 python3-venv python3-pip curl libyaml-0-2 libbsd0
  ```

### 1. クローンと初期セットアップ
```bash
git clone https://github.com/PrismPhi/dragon-q6a-hexagon-llm.git
cd dragon-q6a-hexagon-llm

# 同梱バイナリの SHA-256 検証、.venv 作成、および両モデルの公式 GGUF ダウンロードを一括実行：
./setup.sh --fetch all
```
*（片方のみ取得する場合は `--fetch lfm3` または `--fetch bonsai`。すでに公式 GGUF をダウンロード済みの場合は `--fetch` なしで `./setup.sh` を実行し、`models/` に配置するか `LFM_GGUF` / `BONSAI_GGUF` 環境変数でパスを指定してください。）*

### 2. LFM3-1.7B で推論する（`./lfm3`）
初回起動時に公式 GGUF ヘッダーから Tokenizer 情報を自動抽出し、`models/cache/` に無損失タイル重みキャッシュを生成します。既定では Liquid AI 推奨サンプリング（`temperature=0.3, min_p=0.15`）で動作し、`-t 0` で決定論的 Greedy になります。

```bash
# マルチターン対話モード（会話履歴の先頭一致 KV・ShortConv 状態を自動キャッシュ）
./lfm3

# 単発プロンプト実行（既定サンプリング: temp=0.3, min_p=0.15）
./lfm3 -p "雨が降る仕組みを2文でわかりやすく説明してください。" -n 128

# Greedy デコード指定 (-t 0)
./lfm3 -t 0 -p "雨が降る仕組みを2文でわかりやすく説明してください。" -n 128
```

### 3. Ternary Bonsai 2 2B で推論する（`./bonsai`）
バックグラウンドの `HTP0` サーバー（`127.0.0.1:8093`）が未起動の場合は自動起動します。既定では実用サンプリング（`temperature=0.7, top_p=0.95, top_k=40, min_p=0.05`）で動作し、`-t 0` で DSP 融合 Greedy パスに切り替わります。また、`./bonsai` と `./lfm3` を交互に起動した際は cDSP の 2 MiB VTCM を自動でハンドオフします。

```bash
# マルチターン対話モード
./bonsai

# 単発プロンプト実行（既定サンプリング: temp=0.7, top_p=0.95, top_k=40, min_p=0.05）
./bonsai "日本語で簡潔に自己紹介してください。" --tokens 128

# DSP 融合 Greedy デコード指定 (-t 0)
./bonsai -t 0 "日本語で簡潔に自己紹介してください。" --tokens 128

# 終了後にバックグラウンド NPU サーバーを停止して cDSP メモリを解放する場合
./bonsai --stop
```

Bonsai サーバー稼働中は、`http://127.0.0.1:8093/v1/chat/completions` をローカルの OpenAI 互換 HTTP API としてそのまま利用することも可能です。

> **OS 再起動なしでの `error 0xffffffff` 復旧**：プロセスの強制終了等でカーネル cDSP GLINK チャネルがタイムアウト（`failed to open session 0 : error 0xffffffff`）した場合は、`./bonsai --reset-cdsp` を実行すると Linux を再起動せずに約 0.1 秒で cDSP ファームウェア（`remoteproc`）を再起動して復旧できます。

---

## 対話 CLI コマンド一覧

`./lfm3`・`./bonsai` ともに、既定では暗黙の System Prompt を付与しない素直な対話インターフェースを備えています（`--system` 指定時のみ送信。CLI メッセージは英語統一、日本語の入出力に対応）：

| コマンド | 説明 |
|---|---|
| `/new`（または `/clear`） | 会話履歴をリセット |
| `/tokens <N>` | 1 ターンあたりの最大生成トークン数を変更 |
| `/context <N>`（または `/ctx <N>`） | 会話履歴を保持したまま最大コンテキスト長を変更 |
| `/temperature <T>`（または `/temp <T>`） | サンプリング温度を変更（`0` で DSP Greedy `argmax`） |
| `/top-p <P>` / `/top-k <K>` / `/min-p <P>` | Top-P / Top-K / Min-P サンプリング閾値をその場で変更 |
| `/seed <S>` | サンプリング用の決定論シード値を変更 |
| `/paste` ... `/send` | 複数行テキストの貼り付け入力（単独行の `/send` で送信） |
| `/status` *(LFM3)* | DSP セッション情報・VTCM 確保量・キャッシュ済みトークン数を表示 |
| `/decode-batch <1\|8>` *(LFM3)* | `1` = 1トークン毎の文字ストリーミング（既定）、`8` = DSP バッチ生成 |
| `/help` / `/exit` | コマンド一覧表示 ／ CLI の終了 |

---

## ディレクトリ構成

```text
dragon-q6a-hexagon-llm/
├── platform/                   # Hexagon v68 cDSP 共通基盤
│   ├── cdsp-abi/               # Clean-room QuRT/HAP ABI ヘッダー、最小 libc ヘッダー、cdsp-skel.ld
│   ├── hmx-codegen/            # hmx_v68_isa.json & gen_hmx_v68.py（ビルド時 整数 HMX .word 生成器）
│   ├── toolchain/              # 上流 LLVM 24 GPG/SHA-256 検証付き取得スクリプト（x86_64 & arm64 対応）
│   └── smoke-test/             # モデル不要の単体 FastRPC + 2 MiB VTCM + QuRT + 32x32 HMX 検証テスト
├── runtimes/
│   ├── q6-native/              # 独自 C 推論ランタイム＆cDSP サンプラー（v0.1.0: LFM3-1.7B QAD-Q4_0）
│   └── bonsai-ggml/            # PrismML llama.cpp 用 Hexagon v68 三値カーネル＆パッチ群（Bonsai 2 2B）
├── prebuilt/linux-aarch64/     # SHA-256 検証済みの ARM64 + Hexagon v68 ビルド済みバイナリ一式
├── docs/                       # アーキテクチャ・カーネル設計解説ドキュメント（英語・日本語）
├── tools/audit-release.py      # 秘匿情報・ライセンス境界・ロックファイル・ELF バイナリ文字列の自動監査ツール
├── setup.sh                    # 実機初期セットアップ & 公式 GGUF 取得スクリプト
├── lfm3                        # LFM3-1.7B 起動ランチャー
└── bonsai                      # Ternary Bonsai 2 2B 起動ランチャー
```

---

## ソースからの再ビルド（上流 LLVM 24）

**Radxa Dragon Q6A 実機上（`Ubuntu 24.04 arm64`）でのセルフビルド**、または **`Ubuntu 24.04 x86_64`（Linux / WSL2）でのクロスビルド** の両方に対応しています：

```bash
# 1. 上流 LLVM 24 を取得し GPG 署名と全パッケージの SHA-256 を検証
python3 platform/toolchain/fetch-llvm.py

# 2. LFM3 用 DSP ライブラリ (liblfm_htp_skel.so) と ARM64 ホストバイナリをビルド
bash runtimes/q6-native/scripts/build-dsp.sh
bash runtimes/q6-native/scripts/build-host.sh

# 3. 固定コミットの PrismML llama.cpp (0082ac24) 取得・source-lock 検証・パッチ適用・Bonsai ビルド
python3 runtimes/bonsai-ggml/scripts/prepare-sources.py
bash runtimes/bonsai-ggml/scripts/build-dsp.sh
bash runtimes/bonsai-ggml/scripts/build-host.sh
```

`llama-server` 本体も含めてソースから再ビルドする場合は、`cmake` と `g++` を導入した環境で `BUILD_LLAMA_SERVER=1 bash runtimes/bonsai-ggml/scripts/build-host.sh` を実行してください。

### オンデバイス・ベンチマークおよびハードウェア疎通テストの実行
```bash
# LFM3-1.7B: スループット中央値＋出力トークン列の再現性チェック（Greedy および Sampling）
./.venv/bin/python3 runtimes/q6-native/tools/benchmark.py --context 4096 --prompt-tokens 512 --decode-tokens 128 --temperature 0.0
./.venv/bin/python3 runtimes/q6-native/tools/benchmark.py --context 4096 --prompt-tokens 512 --decode-tokens 128 --temperature 0.3 --min-p 0.15

# Bonsai 2 2B: スループット中央値＋出力トークン列の再現性チェック（Greedy および Sampling）
python3 runtimes/bonsai-ggml/tools/benchmark.py --prompt-tokens 1024 --decode-tokens 128 --temperature 0.0
python3 runtimes/bonsai-ggml/tools/benchmark.py --prompt-tokens 1024 --decode-tokens 128 --temperature 0.7

# モデル重み不要の cDSP / 2 MiB VTCM / 32x32 整数 HMX 単体スモークテスト
bash platform/smoke-test/build-smoke-test.sh
LD_LIBRARY_PATH="$PWD/prebuilt/linux-aarch64/common" ADSP_LIBRARY_PATH="$PWD/platform/smoke-test/build;/usr/lib/dsp/cdsp" ./platform/smoke-test/build/dsp-smoke-host
```

---

## 技術ドキュメント

- **[Hexagon v68 アーキテクチャ・Clean-Room cDSP ABI・上流 LLVM ビルド解説](docs/ARCHITECTURE-AND-ABI.ja.md)** ([English](docs/ARCHITECTURE-AND-ABI.md)) — `-nostdinc` ヘッダー境界、ビルド時 整数 HMX 生成、上流 LLVM 24 の HVX `memcpy` 置換問題と対策、Linux GLINK/FastRPC ライフサイクル、ツールチェーン比較実測。
- **[`q6-native` ランタイム設計 — LFM3-1.7B](docs/Q6-NATIVE-LFM3.ja.md)** ([English](docs/Q6-NATIVE-LFM3.md)) — 24 層ハイブリッド構成、可逆 Q4/FP16 シャード配置、250 MiB 6-bit LM Head キャッシュ、3 段階 Attention バッチ切替、cDSP 内サンプリング、2 MiB VTCM 設計。
- **[`bonsai-ggml` 三値カーネル設計 — Bonsai 2 2B](docs/BONSAI-TERNARY-KERNELS.ja.md)** ([English](docs/BONSAI-TERNARY-KERNELS.md)) — 1.75 bpw 無損失基数 3 パッキング、`VLUT` Decode、2 の補数モジュラ HMX Prefill、融合 GDN、GQA4 FlashAttention、Dual-mode サンプリング。
- **[開発・保守ノート](CONTRIBUTING.ja.md)** ([English](CONTRIBUTING.md)) — 今後のモデル追加（Bonsai 4B/9B、LFM3-2B、独自量子化モデル等）に向けた設計メモとリリース前チェック手順。

---

## Acknowledgments & References

### Acknowledgments
- **[Liquid AI](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF)** — LFM3-1.7B アーキテクチャおよび公式 `QAD-Q4_0` チェックポイントの公開に対して
- **[PrismML](https://github.com/PrismML-Eng/llama.cpp)**（[Ternary Bonsai 2 2B GGUF](https://huggingface.co/prism-ml/Ternary-Bonsai-2-2B-gguf), [Bonsai-demo](https://github.com/PrismML-Eng/Bonsai-demo)） — 1.58-bit 三値モデル Bonsai 2 (`PQ2_0`) および Bonsai 対応 `llama.cpp` フォークの公開に対して
- **[llama.cpp / ggml](https://github.com/ggml-org/llama.cpp)**（Georgi Gerganov 氏および `ggml-hexagon` コントリビュータ陣） — GGUF エコシステム、`llama-server`、および Hexagon バックエンド設計の基盤に対して
- **[LLVM Project](https://llvm.org/)** — 上流 Clang/LLD による Hexagon v68 ビルドを支えている Hexagon ターゲット・HVX intrinsics・`lld` メンテナ陣に対して
- **[Qualcomm Open-Source FastRPC](https://github.com/qualcomm/fastrpc) & [QAIC](https://github.com/qualcomm/QAIC)** — BSD ライセンスの Linux FastRPC 実装・IDL コンパイラおよび公開 Hexagon V68 Programmer's Reference Manual に対して
- **[Radxa](https://radxa.com/)** — Radxa Dragon Q6A ボードおよび Linux cDSP 環境に対して

### References
- [ENERZAi — Running BitNet on Qualcomm Hexagon with Custom 1.58-bit Kernels](https://enerzai.com/resources/blog/running-bitnet-on-qualcomm-hexagon-with-custom-1.58-kernels)

---

## ライセンス

本リポジトリのオリジナルコードは **[Apache License 2.0](LICENSE)**（`Copyright 2026 PrismPhi`）の下で提供されます。

- FastRPC（`BSD-3-Clause`）、公開 QAIC 生成スタブ／スケルトン（`BSD-3-Clause-Clear`：Qualcomm Technologies, Inc. からの特許許諾なし）、PrismML `llama.cpp` 由来部分（`MIT` および Independent JPEG Group 通知を含む上流権利表示）、LLVM 組込ヘッダー（`Apache-2.0 WITH LLVM-exception`）等の第三者コンポーネントには各ライセンスが適用されます。詳細は **[NOTICE](NOTICE)** および **[THIRD_PARTY_LICENSES/](THIRD_PARTY_LICENSES)** を参照してください。
- 本リポジトリにはモデルの重みファイルおよびモデル配布元の Tokenizer ファイルは同梱していません。利用者が各自で取得するモデル重みには各配布元のライセンス（[Liquid AI LFM Open License v1.0](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF) および [PrismML モデル利用条件](https://huggingface.co/prism-ml/Ternary-Bonsai-2-2B-gguf)）が適用されます。
- Qualcomm, Hexagon, Snapdragon, Dragonwing, FastRPC, Radxa, Liquid AI, PrismML は各社の商標または登録商標です。本プロジェクトは独立した非公式オープンソースプロジェクトであり、これら各社とは提携・承認関係にありません。
