# `q6-native` ランタイム設計 — Hexagon v68 向け LFM3-1.7B 独自 C 推論基盤

[English version (Q6-NATIVE-LFM3.md)](Q6-NATIVE-LFM3.md)

`runtimes/q6-native/` は、Qualcomm QCS6490 の Hexagon v68（128 バイト Dual HVX ＋ 整数 HMX）向けに設計されたスタンドアロン C/C++ 推論エンジンです。`v0.1.0` では QNN や `llama.cpp` を介さず、**Liquid AI LFM3-1.7B (`QAD-Q4_0`)** の推論を cDSP 上で実行します。

---

## 1. モデル構成とホスト／cDSP の役割分担

LFM3-1.7B（`hidden = 2048`, `ffn = 7680`, `vocab = 128,000`, 全 `24` 層）は、**7-tap ゲート付き深さ方向畳み込み（ShortConv）13 層** と **Grouped-Query Attention（Query `16` : KV `4`, `head_dim = 128`）11 層**（うち全文脈 Global Attention `6` 層 ＋ Sliding-Window `256` Attention `5` 層、Sandwich RMSNorm ＋ SwiGLU FFN）のハイブリッド構成を持ちます：

- **ARM64 ホスト側（`lfm-run` + Python CLI）**：
  - タイル変換済み `Q6M1` 重みコンテナ（`1,245,912,704` B）を読み取り専用で `mmap` 検証し、6 本の DMA シャード（各 45 KiB〜328 MiB、`rpcmem_alloc`）を確保して `fastrpc_mmap(..., FASTRPC_MAP_FD)` で cDSP 空間へマップします。
  - BPE トークナイズ、Jinja チャットテンプレート展開、会話ターン間の先頭トークン列一致に基づく KV・ShortConv 履歴キャッシュ再利用、および文字単位のストリーミング表示を担当します。
  - 1 トークンずつの Decode 要求は 64 バイトキャッシュライン整列の**共有メモリ Mailbox**（`q6-mailbox.h`、ARM64 `dc cvac` / `dc civac` キャッシュ同期付き）と 50 µs スリープ待機で受け渡し、生成中の ARM CPU 負荷を **1 コア換算で約 3.3%** に抑えています。
- **Hexagon v68 cDSP 側（`liblfm_htp_skel.so`）**：
  - Embedding 参照、全 24 層の ShortConv / GQA / SwiGLU 演算、12.8 万語彙の Tied LM Head、および Greedy `argmax` と確率サンプリング（`temperature` / `min_p` / `top_p` / `top_k` / `splitmix64` `seed`）を cDSP 上で実行し、通常推論時の 512 KiB FP32 logits のホスト転送を不要にしています。

---

## 2. 可逆な重み配置と DDR 帯域削減

### 2.1 無損失タイルコンテナ（`Q6M1`）と可逆 Q4 / FP16 共有シャード配置
1. **初回起動時の自動 GGUF タイル変換（`pack-model.py` + `libq6-pack.so`）**：
   - 公式 `LFM3-1.7B-QAD-Q4_0.gguf` から再量子化を行わず、32 出力行単位の 128 バイト整列タイルへ変換します（`Q4_0` は group 32、`Q6_K` Tied Head は group 16、ShortConv 畳み込み重みはチャネル連続ベクトル化向けに転置）。全 287 テンソル（1,728,801,600 要素）が参照 `gguf.dequantize` の F32 値と一致することを確認済みです。
2. **ロード時の可逆 Q4 ペア配置（1 ブロック `640 B` → `576 B`）**：
   - `context <= 4096` のセッションでは、ロード時に私有 DMA シャード内で隣接 2 個の group-32 Q4 ブロックを組にし、`512 B` の 4-bit コードと元の 16-bit（binary16）スケール語を共有配置（`576 B/block`、対象 152 行列）し、全コードと F32 復元スケールを元マップと照合してから有効化します。これにより Prefill と Decode で単一の重み領域を共有したまま、Decode 時の DDR 重み読み出し量を **1 トークンあたり 91.4 MB 削減**します。
   - 長文脈セッション（`context > 4096`）では、32-bit cDSP User PD の仮想アドレス空間上で長文用 FP16 Key ミラー・HMX FlashAttention 用 KV バッファ・250 MiB LM Head キャッシュの連続領域を確保するため、ペア配置を `2048 × 7680` の FFN-down 24 行列（**23.6 MB/token** 削減）に絞っています。

### 2.2 250 MiB 可逆 6-bit LM Head キャッシュ
- 128,000 語彙の Tied Embedding / LM Head（`Q6_K`、INT8 パディング格納時 `327.68 MB`）は Decode 帯域の約 22% を占めます。
- 初回 Head 実行時に Dual-HVX ワーカーが DDR 上に 64 KiB 整列の **250 MiB（`262,144,000` B）可逆 6-bit 分割キャッシュ**（`384 B` 6-bit コード + `128 B` F32 スケール = `512 B/block`）を構築し、全 2.62 億コードと 1,638 万スケールを照合したうえで有効化します。`-32 * sum(a) + dot(low4, a) + 16 * dot(high2, a)` の整数恒等式により元の INT32 内積を維持しつつ、毎トークンの LM Head 読み出し量を **20% 削減**します。

---

## 3. 2 MiB VTCM メモリ設計・3 段階 Attention 切替・cDSP 内サンプリング

QCS6490 の **2,097,152 bytes（2 MiB）** の VTCM を、既定 `batch = 128` 時に **最大 99.4%（`2,085,120` B）** まで割り当て、HMX 作業パネルをオンチップに保持しています：

| VTCM 領域（`batch = 128`、`K = 7680` を 64-query × 2 タイル分割時） | バイト数 |
|---|---:|
| 13 層分の ShortConv 畳み込み状態履歴（`6 × 2048 × FP32`） | `638,976` |
| パック済み HMX 活性値 A（2 query tiles） | `983,040` |
| 常駐 HMX 重みパネル W（W4 展開＋FP16 パネルスケール） | `143,360` |
| HMX INT16 部分積出力（`2,048` バイト整列） | `286,720` |
| HVX QFloat 累算バッファ ＋ HMX バイアス | `33,024` |
| 未使用末尾（1 K32 タイル未満） | `12,032` |

### 3.1 線形層・活性化・3 段階 GQA バッチディスパッチ（マルチターン対話時の速度特性）
- **Scalar-HMX Producer / Dual-HVX Consumer FIFO（`q6-g32-producer.c`, `q6-g32-scale.c`）**：専用スカラスレッド（`-mno-hvx -mhmx`）が 2 段 VTCM FIFO へ整数 HMX `W4 × A8 -> INT16` 積を連続発行し、2 本の HVX ワーカーが 2 トークン分の INT16 部分積を同時に QFloat へ変換（`q6_int16_qfloat_pair`：全 65,536 パターン照合済）してスケールを適用します。
- **4 ベクトル並列 SiLU と L1 タイル化 ShortConv（`q6-pointwise.c`）**：7 次ミニマックス `exp`＋16 段逆数計算を 4 本の HVX ベクトルでインターリーブ実行します。
- **バッチ長に応じた 3 段階の GQA Attention 切替とマルチターン対話での見え方**：
  1. **`96 <= batch <= 256`（`q6_attention_batch_hmx`）**：256 トークン単位の量子化 KV ブロックと FP16 Key ミラーを用いた **64 行タイル 整数 HMX INT8 FlashAttention** が稼働し、まとまった入力で **148〜153 tok/s**（4K）・**108〜110 tok/s**（16K）を出します。
  2. **`32 <= batch < 96`（`attention_batch_tiled`）**：VTCM タイルを用いた **Dual-HVX Tiled GQA** が稼働します（履歴長に応じ `~60〜110 tok/s`）。
  3. **`2 <= batch < 32`（`attention_batch_legacy`）**：入力末尾の端数チャンクや、**長文対話の 2 ターン目以降の短い質問**で使用されます。マルチターン対話では前ターンまでの KV・ShortConv 状態が再利用（`cached_tokens`）されるため、たとえば 3,000 トークンの履歴のあとに 20 トークンの質問を送った場合、実際の応答開始待ち時間（TTFT）は **`約 0.55 秒`**（キャッシュなし再計算時の `約 21 秒` と比較して大幅に高速）で完了します。一方、表示される `Prefill tok/s` は「新規差分の 20 トークン ÷ 0.55 秒」で計算されるため、32 行 HMX 重みパネル展開の固定費とトークン単位の長文 KV 参照時間が 20 トークンだけで割られ、見かけ上 `30〜40 tok/s` 前後として表示されます（仕様通りの正常動作です）。
  4. **`batch == 1` Decode（`attention_group8_pipeline`）**：1 つの 4-head GQA グループのスカラ `expf` Softmax（文脈 2,560 未満では VTCM 補助の厳密ベクトル `exp`）と次グループの Dual-HVX 転置 FP16 Key ミラー `QK` / `PV` 演算を重ねつつ、`Q6_l2fetch_AP` で KV リングを先読みします。

### 3.2 cDSP 内完結の確率サンプラー（`q6-engine.c`）
実用生成（既定 `temperature = 0.3, min_p = 0.15`）で 12.8 万語彙の FP32 logits（`512 KiB`）をホストへコピーせずにサンプリングするため、以下のパイプラインを cDSP 内に実装しています：
1. セッション初期化時に `sample_cand`（`128,000 × 8 B = 1.0 MiB`）を一括確保し、Decode 中の動的メモリ確保を行いません。
2. Dual-HVX `argmax` で全 12.8 万語彙の最大値 `max_logit` を求めます（`temperature <= 0` または `top_k == 1` 時はそのまま確定）。
3. 対数領域の閾値（`min_p > 0` 時は `max_logit + T * log(min_p)`、それ以外は `max_logit - 20 * T`）で 1 パス前処理を行い、候補を通常 `5〜64` 語程度に絞ってから降順ソート（32 件以下は挿入ソート、超過時は in-place ヒープソート）、`top_k` / `top_p` 切断、温度付き `expf`、および決定論的 `splitmix64` 乱数による逆関数サンプリングを行います。Greedy 比の速度差は約 `0.4 tok/s`（4K で `15.3` vs `15.7 tok/s`、16K で `8.95` vs `8.99 tok/s`）です。

---

## 4. 実機性能・メモリ占有量・数値精度（Radxa Dragon Q6A）

| コンテキスト (`入力 / 生成`) | Prefill (`tok/s`) | Decode — Sampling (`tok/s`) | Decode — Greedy (`tok/s`) | `lfm-run` Host RSS | ボード実メモリ消費 (`lfm-run` + cDSP)\* |
|---|---:|---:|---:|---:|---:|
| **`ctx 2048`** (`128 / 128`, CLI 既定) | **151.6 – 153.3** | **15.7** | **16.0** | `~3.6 MiB` | **`~1,572 MiB`** *(Head cache 250 MiB + Mirror 13 MiB 込)* |
| **`ctx 4096`** (`512 / 128`) | **148.6 – 150.7** | **15.3** | **15.7** | `~3.6 MiB` | **`~1,614 MiB`** *(Head cache 250 MiB + Mirror 25 MiB 込)* |
| **`ctx 17000`** (`16384 / 128`) | **108.3 – 109.6** | **9.0** | **9.0** | `~3.6 MiB` | **`~2,043 MiB`** *(Head cache 250 MiB + Mirror 101 MiB 込)* |

*\*`./lfm3` 対話フロントエンド（Python `tokenizers` + `jinja2`）使用時は、ホスト側に約 `188 MiB` の Python RSS が加わります。*

- **精度・再現性検証**：
  - 全 **287/287** テンソル（`1,728,801,600` 要素）の参照 `gguf.dequantize` F32 復元照合および全 **296/296 行列カーネル**の精度検査に合格（`worst_relative_rms = 6.26e-7`）し、実機上で Greedy（`-t 0`）およびシード固定サンプリング（`-t 0.3 --min-p 0.15 --seed 42`）双方での出力トークン列の再現性を確認済み。
  - 同一公式 GGUF 上の独立 CPU 参照（`llama.cpp` / F16 KV）に対し、日本語 Teacher-Forced Top-1 一致 **55/55（`100.0%`、`mean KLD = 0.00138`、NPU NLL `0.5264` vs. CPU `0.5225`、PPL `1.693`）**、英日 512 地点コーパス Top-1 一致 **493/512（`96.29%`、`mean KLD = 0.02786`、NPU NLL `2.9864` vs. CPU `3.0187`、PPL `19.81`）**、および 2K / 4K / 8K / 16K ニードル探索（Passkey Retrieval）**4/4** 正答を確認済みです。
