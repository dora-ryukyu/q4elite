<img src="assets/icon.svg" width="64" height="64" alt="q4elite">

# q4elite

[English](README.md) | **日本語**

非 root の Android スマートフォン上で **Qwen/Qwen4-35B-A3B**（テキスト専用プロファイル）をローカル実行するための、アーキテクチャ特化 C++20 推論エンジン、`.q4e` ストリーミング量子化ツール、Hexagon HTP v79 NPU バックエンド、およびスタンドアロン Android チャットアプリの統合リポジトリです。

---

## 主な特徴

- **静的 Qwen4-35B-A3B ランタイム**: C++20 で 40 層ループを直接実装（`engine/core/`）。Gated DeltaNet × 30 層、Qwen Sparse Attention × 10 層、Layer 1 Engram（PLE N-gram）、4 ストリーム Hyper-Connections、256 エキスパート Top-8 MoE に対応。
- **4 KB アライン `.q4e` フォーマット（`O_DIRECT`）**:
  - **HOBBIT ビットスライス 2+2 bit MoE エキスパート**（`qwen4_experts.q4e`）: RAM/NPU にキャッシュ済みのホットなエキスパートはフル 4-bit（`Q4_0`）で演算し、ルータ重みの小さいコールドなキャッシュミス時は上位 2-bit スライスのみを読み込んで（`--hobbit-thresh`）UFS I/O を半減できます。
  - **ゼロレイテンシ Engram SSD オフロード**（`qwen4_engram.q4e`）: トークン単位の 16 ハッシュバケット参照位置は Layer 0 開始前に確定するため、Layer 0〜1 実行中に並列 `pread64(O_DIRECT)` で非同期プリフェッチしつつ、128 MB RAM LRU キャッシュを併用します。
  - **低メモリ・ストリーミング量子化コンバータ**（`tools/q4e_quantizer/`）: FP8/BF16 の safetensors シャードをテンソル単位で逐次処理し、ホスト RAM 約 2 GB 以下で `.q4e` へ変換します。
- **Fiddler 型 ハイブリッド NPU + CPU 実行**:
  - **Hexagon HTP v79**（`engine/npu_htp_v79/`）: FastRPC Unsigned PD ＋ 128B HVX カーネル（`libq4e_htp_skel.so`）により 8 MB VTCM とゼロコピー `rpcmem` DMA-BUF スロットを活用。CDSP Unsigned PD が利用できない端末では自動で CPU へフォールバックします。
  - **Oryon ARMv8.7-A CPU**（`engine/cpu_oryon/`）: NEON + `asimddp`（`SDOT`）+ `i8mm`（`SMMLA`）+ `fp16` 手書きカーネル、Prime/Perf コアアフィニティ、ハイブリッド spin-wait スレッドプールを実装。
- **アウトオブコア MoE スケジューリング**: 2 階層 S3-FIFO エキスパートキャッシュ（CDSP DMA マップ済みホット層 + ホスト RAM 層）、コールド読み込み用バイパス DMA スロット、Strata 式エキスパート中心プリフィル、Layer $L+1$ 先読みプリフェッチ、および任意の N-gram（`--speculative-ngram`）／ネイティブ MTP（`--speculative-mtp`）投機的デコーディングを搭載。
- **CLI / OpenAI 互換 API / Android アプリ**: 対話 REPL（`--chat`）、ローカル HTTP SSE サーバ（`/v1/chat/completions`, `/v1/models`, `/health`）、および JNI 経由でエンジンをインプロセス動作させる Gradle 不使用の Android WebView APK（`app/`）を同梱。*(※ `app/` は個人での実機検証用に雑に作った簡易アプリで、**UI は日本語のみ対応**です。エンジン本体・CLI・HTTP API 自体は言語に依存せず利用できます。)*

---

## モデルサイズと必要ストレージ・RAM 目安

| ファイル / 成果物 | 役割・配置先 | サイズ（`Qwen4-35B-A3B`） |
|---|---|---:|
| `Qwen/Qwen4-35B-A3B-FP8`（33 シャード） | 変換元の Hugging Face チェックポイント（PC 上で変換時のみ使用。変換後は削除可） | **約 60.2 GB**（`56.0 GiB`） |
| `qwen4_backbone.q4e` | **必須**。Dense 層・ルータ・共有エキスパート・`lm_head`（RAM 常駐） | **約 1.83 GB**（`1.70 GiB`、既定 `--dense-quant q4_0`） / **約 2.55 GB**（`2.37 GiB`、`q8_0`） |
| `qwen4_experts.q4e` | **必須**。10,240 個の MoE エキスパート（HOBBIT 2+2 bit `Q4_0`、UFS `O_DIRECT` ＋ S3-FIFO キャッシュ） | **約 18.12 GB**（`16.88 GiB`） |
| `qwen4_engram.q4e` | **必須**。Layer 1 PLE N-gram テーブル（UFS `O_DIRECT` ＋ 128 MB LRU） | **約 21.76 GB**（`20.27 GiB`、既定 `Q8_ROW128`） / 約 41.0 GB（`38.2 GiB`、`bf16`） |
| `qwen4_embed.q4e` | **必須**。トークン埋め込み（`248,320 × 2048`、`Q8_ROW`、UFS `O_DIRECT` ＋ 16 MB キャッシュ） | **約 0.51 GB**（`0.48 GiB`） |
| トークナイザ・設定ファイル群 | **必須**。`tiktoken.model`, `config.json`, `tokenizer_config.json`, `manifest.json` | **約 4.8 MB** |
| **Android 端末側の必須合計（4 ファイル構成）** | 推論の実行に必要な最小セット | **約 42.2〜42.9 GB**（`39.3〜40.0 GiB`） |
| `qwen4_backbone_q6.q4e` *(任意)* | `tools/make_q6_backbone.py` で生成する `Q6_0` バックボーン（`q8_0` 比で約 571 MB 削減） | **約 1.98 GB**（`1.84 GiB`） |
| `qwen4_mtp.q4e` *(任意)* | `tools/make_mtp_head.py` で生成するネイティブ MTP ドラフトヘッド（`--speculative-mtp` 用） | **+0.80 GB**（`+0.74 GiB`） |
| `dist/q4elite-chat.apk` *(任意)* | スタンドアロン Android WebView APK（モデル重みは同梱せず、端末へ別途転送） | **約 1.8 MB** |

- **変換時の PC 側ピーク空き容量**: 変換元の FP8 チェックポイントと出力 `.q4e` を同時に保持するため、PC 側に **約 103 GB（約 96 GiB）** 以上の空き容量が必要です（変換自体のホスト RAM 消費は **約 2 GB 以下**）。
- **端末側の RAM 要件**: **12〜16 GB RAM** を推奨します（`qwen4_backbone.q4e` 約 1.8〜2.5 GB ＋ Engram/Embed キャッシュ ＋ `--expert-cache-mb` で指定するエキスパートキャッシュ。12 GB 端末ではキャッシュ量を抑えてください）。

---

## ハードウェア・SoC 互換性

> **注意:** 実機検証を行っているのは **Xiaomi 15 Ultra**（Snapdragon 8 Elite / SM8750、RAM 16 GB、UFS 4.1、非 root）のみです。以下の他機種・他世代 SoC に関する記述は、ソースコード上の命令セットおよび FastRPC/カーネル制約に基づく見込みであり、実機確認は行っていません。

| 対象プラットフォーム | 想定される動作状況 | 技術的補足 |
|---|---|---|
| **Xiaomi 15 Ultra**（Snapdragon 8 Elite / SM8750, 16 GB） | **動作確認済み** | CLI（`--backend hybrid` / `cpu`）および JNI APK（`com.q4elite.chat`）の双方で実機検証済み。 |
| **他の Snapdragon 8 Elite (SM8750)** 搭載機 | **そのまま動作見込み**（未検証） | Oryon 2+6 コア構成、ARMv8.7-A（`dotprod+i8mm+fp16+bf16`）、Hexagon HTP v79（8 MB VTCM）が共通。約 43 GB の空きストレージ（UFS 4.0/4.1 推奨）と 12〜16 GB RAM（12 GB 機では `--expert-cache-mb` を抑える）が必要です。ROM が非 root の CDSP Unsigned PD を拒否する場合は自動で CPU にフォールバックします。 |
| **次世代 Snapdragon**（例: SM8850 / HTP v81） | **動作する可能性が高い**（未検証） | CPU ターゲット（`armv8.7-a+dotprod+i8mm+fp16+bf16`、2+6 コア）は前方互換です。DSP 側が `-mv79` 向けスケルトン ELF を拒否する場合は、`scripts/build_npu_htp.ps1` のターゲットを `-mv81` に変更して再ビルドするか、CPU 自動フォールバックで動作します。 |
| **前世代 Snapdragon**（8 Gen 3 / HTP v75、8 Gen 2 / HTP v73） | **CPU は動作見込み・NPU は要再ビルド**（未検証） | 既定の `-mv79` 用 `libq4e_htp_skel.so` は旧世代 DSP で拒否され CPU へ自動フォールバックします。`hvx_kernels.c` は HVX v68+ 命令のみ使用（HMX や v79 固有命令なし）で、`q4e_htp_dsp.c` の VTCM 確保も `8MB -> 4MB -> 1MB -> heap` へフォールバックするため、`build_npu_htp.ps1` を `-mv75`/`-mv73` に変更（必要に応じて `build_engine.ps1` の `-march` も調整）して再ビルド可能です。 |
| **非 Qualcomm ARM64 Android**（Dimensity / Exynos / Tensor） | **CPU のみ動作可能**（未検証） | `libcdsprpc.so` が無いため NPU は無効化されます（`--backend cpu` または自動フォールバック）。ARM64 で `dotprod`・`i8mm`・`fp16` をサポートし（SVE 不要）、十分な RAM と約 43 GB の空き容量があれば動作可能です。 |

---

## リポジトリ構成

```text
├── app/                        # Gradle 不使用の Android WebView チャット APK (Java + HTML/JS)
├── assets/                     # プロジェクトアイコン
├── docs/
│   ├── ARCHITECTURE.md         # エンジン・ハードウェア設計仕様 (英語)
│   ├── PHASE9_MTP.md           # ネイティブ MTP 自己投機デコーディング解説・実測値 (英語)
│   └── Q4E_FORMAT.md           # .q4e バイナリコンテナ・ビットスライス仕様 (英語)
├── engine/
│   ├── common/                 # 共通 .q4e フォーマット構造体 (q4e_format.h)
│   ├── core/                   # 40 層 Qwen4 ループ、BPE トークナイザ、HTTP サーバ、JNI、CLI
│   ├── cpu_oryon/              # ARMv8.7-A NEON/SDOT/SMMLA カーネル & アフィニティスレッドプール
│   ├── io_ufs/                 # O_DIRECT pread64 プール、Engram LRU、S3-FIFO + HOBBIT キャッシュ
│   └── npu_htp_v79/            # Hexagon HTP v79 FastRPC ホストバックエンド & HVX 128B DSP スケルトン
├── scripts/
│   ├── bench_mtp_device.sh     # 実機向け MTP A/B 比較 & 検証ベンチマークスクリプト
│   ├── build_apk.ps1           # dist/q4elite-chat.apk のビルド & デバッグ署名 (Gradle 不使用)
│   ├── build_engine.ps1        # q4elite CLI & libq4elite_jni.so のクロスコンパイル
│   ├── build_gpu_bench.ps1     # Adreno OpenCL/Vulkan マイクロベンチマークのビルド
│   ├── build_hexagon_docker.ps1# Snapdragon Toolchain Docker シェル起動
│   ├── build_npu_htp.ps1       # libq4e_htp_skel.so のコンパイル & hexagon-sim 単体テスト実行
│   ├── build_probe.ps1         # Phase 0 ハードウェアプローブのクロスコンパイル
│   ├── deploy_android.ps1      # ADB 経由のバイナリ（および任意で .q4e モデル）配置
│   └── run_probe_adb.ps1       # ADB 接続端末上での probe_sd8elite 実行
└── tools/
    ├── bench_adreno_gpu.cpp    # Adreno 830 OpenCL/Vulkan vs Oryon CPU マイクロベンチマーク
    ├── make_mtp_head.py        # チェックポイントの MTP ヘッドを qwen4_mtp.q4e へ変換
    ├── make_q6_backbone.py     # Q8_0 バックボーンを軽量な Q6_0 バックボーンへ再パック
    ├── probe_sd8elite/         # 単体動作の Android ARM64 ハードウェアプローブ
    ├── q4e_quantizer/          # HF ダウンローダ、ストリーミング .q4e コンバータ、検証ツール、ADB 転送
    └── validate_mtp_head.py    # qwen4_mtp.q4e の構造・精度検証スクリプト
```

---

## クイックスタート

### 前提環境

- **モデル変換**: Python 3.10 以上 + `numpy`（ダウンロード時は `requests` も必要）
- **エンジン・プローブのビルド**: Windows 上の Android NDK（`28.2.13676358` または互換の API 34/35 NDK、`ANDROID_NDK_HOME` または Android SDK 標準パス）
- **Hexagon NPU スケルトンのビルド**: Docker Desktop + `ghcr.io/snapdragon-toolchain/arm64-android:v0.8`（CPU のみで実行する場合は省略可）
- **Android APK のビルド**: Android SDK `build-tools`（例: `36.0.0`）、`platforms/android-35`、JDK 11 以上、`adb`

### 1. `Qwen/Qwen4-35B-A3B-FP8` のダウンロードと `.q4e` 変換

```powershell
# チェックポイントのダウンロード（約 60.2 GB / 56.0 GiB）
python tools/q4e_quantizer/download_qwen4.py --out-dir models/Qwen4-35B-A3B-FP8

# .q4e へストリーミング変換（合計 約 42.2〜42.9 GB / 39.3〜40.0 GiB、ホスト RAM 約 2 GB 以下で完了）
python tools/q4e_quantizer/convert_qwen4.py `
  --model-dir models/Qwen4-35B-A3B-FP8 `
  --out-dir models/qwen4_35b_a3b_q4e

# 任意: 変換後の .q4e バンドルを元シャードと突き合わせて検証
python tools/q4e_quantizer/validate_q4e_bundle.py `
  --raw-dir models/Qwen4-35B-A3B-FP8 `
  --q4e-dir models/qwen4_35b_a3b_q4e

# 任意: 軽量 Q6_0 バックボーンまたはネイティブ MTP ドラフトヘッドを生成
python tools/make_q6_backbone.py
python tools/make_mtp_head.py
```

### 2. NPU スケルトン・エンジン・APK のビルド

```powershell
# 1. Hexagon HTP v79 DSP スケルトンをビルド + HVX シミュレータ単体テスト実行（Docker）
.\scripts\build_npu_htp.ps1

# 2. Android ARM64 用 CLI バイナリ（q4elite）および JNI ライブラリ（libq4elite_jni.so）をビルド
.\scripts\build_engine.ps1

# 3. スタンドアロン WebView チャット APK（dist/q4elite-chat.apk）をビルド
.\scripts\build_apk.ps1
```

### 3. Android 端末への配置と実行

```powershell
# q4elite と libq4e_htp_skel.so を /data/local/tmp/q4elite へ転送
.\scripts\deploy_android.ps1 -SkipModel

# 大容量 .q4e ファイルを 2 GiB チャンクでレジューム対応転送
python tools/q4e_quantizer/adb_push_resumable.py `
  --local models/qwen4_35b_a3b_q4e/qwen4_engram.q4e `
  --remote /data/local/tmp/q4elite/model/qwen4_engram.q4e
```

`adb shell`（または Termux）から実行する場合：

```sh
cd /data/local/tmp/q4elite

# Hexagon HTP v79 NPU セルフテスト
./q4elite --test-npu

# 対話型 CLI チャット
./q4elite --model-dir ./model --backend hybrid --threads 6 --io-threads 4 --expert-cache-mb 2048 --chat

# OpenAI 互換 HTTP SSE サーバ (http://127.0.0.1:8080)
./q4elite --model-dir ./model --backend hybrid --threads 6 --io-threads 4 --expert-cache-mb 2048 --serve 8080
```

Android アプリとして使う場合は `dist/q4elite-chat.apk` を端末にインストールしてください。インストール手順や SELinux による外部ストレージ（`/sdcard/Android/data/com.q4elite.chat/files/model`）フォールバック、UI 操作の詳細は [app/README.md](app/README.md)（英語）を参照してください。  
※ **補足**: `dist/q4elite-chat.apk` は自分用の実機テスト向けに雑に作った簡易アプリのため、**アプリ内の UI・メニュー・初期プロンプト周り等は日本語限定**となっています（推論エンジン本体・CLI・HTTP API サーバは言語を問わず利用できます）。

---

## ドキュメント

- [English README](README.md)
- [アーキテクチャ仕様 (ARCHITECTURE.md / 英語)](docs/ARCHITECTURE.md)
- [`.q4e` バイナリフォーマット v1 仕様 (Q4E_FORMAT.md / 英語)](docs/Q4E_FORMAT.md)
- [Phase 9: ネイティブ MTP 自己投機デコーディング (PHASE9_MTP.md / 英語)](docs/PHASE9_MTP.md)
- [Android チャット APK ガイド (app/README.md / 英語)](app/README.md)

---

## ライセンス

このリポジトリに含まれるソースコードは [MIT License](LICENSE) の下で公開されています。モデル重み（`Qwen/Qwen4-35B-A3B-FP8`）については提供元のライセンスに従います。
