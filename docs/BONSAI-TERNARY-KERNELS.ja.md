# `bonsai-ggml` 三値カーネル設計 — Hexagon v68 向け Bonsai 2 2B 推論バックエンド

[English version (BONSAI-TERNARY-KERNELS.md)](BONSAI-TERNARY-KERNELS.md)

`runtimes/bonsai-ggml/` は、PrismML 版 `llama.cpp` の Hexagon バックエンド（`HTP0`）を拡張し、Qualcomm QCS6490（Hexagon v68）向けの **1.58-bit 三値（`{-1, 0, +1}`）HVX / 整数 HMX カーネル**、融合 Gated Delta Net（`GDN`）演算、および GQA4 FlashAttention を実装した推論バックエンドです。`v0.1.0` では **Ternary Bonsai 2 2B (`PQ2_0`)** を対象としています。

---

## 1. スケール込み 1.75 bits/weight の無損失 3 進パッキング（`PQ2_0` → `B5`）

一般的な NPU ランタイムでは三値ウェイトを INT4 や INT8 に展開して保持するため、DDR メモリ帯域が 2.3〜4.5 倍に増加します。`bonsai-ggml` ではロード時に `PQ2_0` を再量子化せず、**1 バイトに 5 個の三値を詰める基数 3 形式（`B5`）** へ無損失変換して DDR に保持します：

- 5 個の三値（$\{-1, 0, +1\} \to \{0, 1, 2\}$）は $3^5 = 243 \le 256$ を満たすため、**1 バイトに無損失格納**できます（コード部 `1.60` bits/weight）。
- 128 列ごとの元の **FP16 スケール**（`0.125` bits/weight）とタイル整列メタデータを合わせ、パラメータ大半を占める主要線形層（`rows >= 2048`）を **1.75 bits/weight**、小規模投影層（`rows < 2048`）を `2.125 bits/weight` で保持します。
- 既定 `ctx = 2048` 時、モデル重み・KV/GDN 状態・NPU 作業領域を合わせた `dmabuf` 確保量は **`~473 MiB`（12 バッファ）**、`llama-server` プロセスを含めたボード全体の実メモリ消費増分も **`~609 MiB`** に収まります。

---

## 2. 二経路の行列積カーネルと単一サーバー Dual-Mode サンプリング

### 2.1 Decode・小バッチ（`batch < 24`）：Dual-HVX `VLUT` ＋ Non-Temporal ロード
- 1 トークン生成（Decode）および `batch < 24` の小バッチでは、2 本の HVX スレッドが 1.75 bpw 圧縮タイルを Non-Temporal ベクトルロードで DDR から直接読み出し、32 エントリのベクトル LUT 命令（`Q6_Vb_vlut32`）で三値へ展開しながら `Q8_K` 量子化活性値との内積を累算します。
- 2 トークン単位のマイクロバッチ（`BONSAI_B5_PREFILL_PAIR=1`）では、重み読み出しと基数 3 展開を 2 トークン間で共有します。

### 2.2 Prefill（`batch >= 24`、既定 `128`）：2 MiB VTCM 内オンザフライ展開＋モジュラ整数 HMX
- DDR 上で重みを事前展開する代わりに、Prefill 時は **128 出力行のタイル単位** で `B5` から **2 MiB VTCM** 上へ 8-bit 符号付き三値として一時展開し、複数の 32 トークン Query タイル間で展開済み重みパネルを再利用します（`K = 6144, N = 32` 時の作業領域は `1,835,264` B）。
- **2 の補数モジュラ演算による Unsigned×Signed 整数 HMX 内積**：
  - Hexagon v68 の整数 HMX は符号なし活性値（`ub`）× 符号付き重み（`b`）の積を計算します。
  - 符号付き `Q8` 活性値を 16-bit 2 の補数へ符号拡張して入力すると、符号なし解釈との差は $2^{16} = 65536$ の倍数になります。`K = 128` の真の三値内積は $|S| \le 128 \times 127 = 16256 < 32768$ の範囲に収まるため、`mxaccshl`（`HEX_HMX_SHL16`）と `mxcvta_uh`（`HEX_HMX_STORE_UH`）で下位 16-bit を取り出すだけで、追加のバイアス減算パスなしに符号付き 16-bit 内積が得られます。
- **演算間 VTCM 量子化入力キャッシュ**：Q/K/V 投影や Gate/Up 投影のように同一入力テンソルを参照する隣接演算間で、VTCM 上の HMX 用量子化済み入力パネルを再利用します。

### 2.3 単一サーバーでの実用サンプリング／DSP 融合 Greedy 切替
`start-server.sh` は `llama-server` を `--backend-sampling` ＋ `--samplers temperature` で起動し、サーバー再起動なしでリクエスト単位に両経路を切り替えられます：
- **実用確率サンプリング（CLI 既定：`temp=0.7, top_p=0.95, top_k=40, min_p=0.05`）**：HTTP リクエストで `"samplers": ["top_k", "top_p", "min_p", "temperature"]` を指定し、Top-K / Top-P / Min-P フィルタ後に温度サンプリングを実行します（2K で **31.4〜31.9 tok/s**、16K で **26.1 tok/s**）。
- **DSP 融合 Greedy（`-t 0` / `/temperature 0`）**：`"samplers": ["temperature"]` かつ `temperature = 0.0` を指定すると、DSP 側の LM Head 末尾融合 `argmax`（`native-sample.c` の `op_bonsai_b5_argmax_add`）と **4 KiB 共有メモリ上の常駐グラフリプレイループ**（`bonsai-mailbox-host.h`、200 µs スリープ待機）が有効化され、ARM CPU 負荷 約 2.5%（1 コア比）のまま **34.2〜35.2 tok/s**（16K で **28.1 tok/s**）で動作します。

---

## 3. Gated Delta Net（`GDN`）と GQA4 FlashAttention の高速化

Bonsai 2 は **再帰型の Gated Delta Net（`GDN`）18 層** と **Grouped-Query Attention 6 層**（Query `8` : KV `2`、`head_dim = 256`、GQA 比 `4`）のハイブリッド構成を持ちます：

- **4-Tap 短畳み込み＋SiLU＋GDN 状態漸化式の融合（`native-memory.c`, `gdn-prefill-chunk.h`, `native-gdn.c`）**：
  - 32×32 転置による状態連結、4-tap Causal Convolution、SiLU、および 4 列バッチ GDN 状態更新を HVX レジスタ内で融合し、VTCM への中間書き戻しを削減しています。
  - マルチターン対話時は `llama-server` のスロットキャッシュにより一致する先頭履歴の KV・GDN 再帰状態（`cache_n`）が再利用され、新規差分トークンのみが評価されます（例：約 3,000 トークンの履歴後の 52 トークン追質問は TTFT `約 0.81 秒` で応答開始）。
- **有界 INT8 KV スラブキャッシュ付き 64 行 HMX Prefill ＆ 長文脈 HMX Decode FlashAttention（`native-hmx-fa.c`, `native-hmx-producer.c`, `native-fa.c`）**：
  - **Prefill（`op_bonsai_hmx_fa`）**：64 行タイル HMX INT8 Causal FlashAttention を `head_dim = 256` / GQA4 に適合し、DDR 上に最大 112 MiB の 256 トークン単位 INT8 量子化 K・転置 V スラブキャッシュ（`SET_ROWS` 更新時にブロック単位で自動無効化）を保持します。
  - **長文脈 Decode（`op_bonsai_hmx_fa_decode`, `length >= 512`）**：1 トークン Decode 時にも同じ 256 トークン INT8 K/V スラブキャッシュを活用し、1 KV ヘッドを共有する 4 Query ヘッド一括で **整数 HMX FlashAttention** と Dual-HVX オンライン Softmax 簡約を実行します（形状制約外のみ HVX `decode_fa_gqa4` にフォールバック）。4 ヘッドで INT8 スラブを共有読み出しするため、16,384 トークン長文脈でも短文時の 8 割超にあたる **`26.1〜28.1 tok/s`** の Decode 速度を維持します。

---

## 4. 実機性能・メモリ占有量・検証結果（Radxa Dragon Q6A）

ファームウェア自動 DDR 制御（`BONSAI_DDR_MODE=auto`）、`HTP0` NPU オフロード、上流 LLVM 24 ビルド DSP バイナリでの実測値です：

| コンテキスト (`入力 / 生成`) | Prefill (`tok/s`) | Decode — Sampling (`tok/s`) | Decode — Greedy `temp=0` (`tok/s`) | `llama-server` Host RSS | NPU `dmabuf` / ボード実メモリ合計 |
|---|---:|---:|---:|---:|---:|
| **`ctx 2048`** (`128–256 / 64`, 既定) | **177.9 – 211.0** | **31.6 – 31.9** | **34.2 – 35.2** | `~156 MiB` | `~473 MiB` / **`~609 MiB` 合計** |
| **`ctx 2048`** (`1024 / 128`) | **239.8 – 243.1** | **31.4** | **34.4** | `~156 MiB` | `~473 MiB` / **`~609 MiB` 合計** |
| **`ctx 4096`** (`2990 / 32`) | **238.0** | **31.6** | **31.9+** | `~153 MiB` | `~497 MiB` / **`~640 MiB` 合計** |
| **`ctx 16640`** (`16384 / 128`) | **201.6 – 203.3** | **26.1** | **28.1** | `~156 MiB` | `~647 MiB` / **`~806 MiB` 合計** |

- **正当性・安定性検証**：
  - **`test-backend-ops -b HTP0` 全 10/10 スイート**、**HMX FlashAttention 検査 48/48**（`max_abs <= 6.1e-4`、`batch = 128` 時 `<= 1.4e-4`）、`B5` LM Head 参照一致、16,384 トークン Passkey 抽出（非有限 logprob `0` 件）、およびシード固定時のトークン列再現性を確認済み。
  - 同一 `PQ2_0` GGUF 上の CPU `llama.cpp` 参照実行（各言語 `510` 位置）に対し、英語 Top-1 一致 **`99.02%`（`505/510`、`mean KLD = 0.00068`、PPL `23.78` vs. CPU `23.87`、`-0.35%`）**、日本語 Top-1 一致 **`98.04%`（`500/510`、`mean KLD = 0.00108`、PPL `61.03` vs. CPU `60.72`、`+0.51%`）**、および上流 LLVM 24 対 SDK ビルド間の `ΔNLL = +0.0015` を確認済みです。
