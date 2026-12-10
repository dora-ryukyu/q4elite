# q4elite Chat (Android APK)

> **Note:** This Android app is a quick, rough prototype built for personal on-device testing, and its UI is currently **Japanese-only**. The underlying `q4elite` engine, CLI, and OpenAI-compatible HTTP server are language-agnostic.

A WebView chat UI around the native `q4elite` engine. The engine is packaged as
`lib/arm64-v8a/libq4elite_jni.so` (+ `libq4e_htp_skel.so`) and runs in-process via JNI
with `<uses-native-library android:name="libcdsprpc.so" android:required="false" />`,
so Hexagon HTP v79 NPU is accessible inside the APK linker namespace and no orphaned
child process can hold port 8080. The WebView talks to
`http://127.0.0.1:8080/v1/chat/completions` (SSE streaming).

## Build

```powershell
.\scripts\build_engine.ps1     # build/android-arm64/q4elite (needs NDK 28.2)
.\scripts\build_npu_htp.ps1    # build/android-arm64/libq4e_htp_skel.so (needs Docker)
.\scripts\build_apk.ps1        # dist/q4elite-chat.apk (debug-signed)
```

The APK build uses `aapt2`/`d8`/`zipalign`/`apksigner` from build-tools 36 directly; no
Gradle. `javac` is invoked with `-encoding UTF-8`. The signing key is
`%USERPROFILE%\.android\debug.keystore` (created on first run), so incremental installs
keep working.

## Install

```sh
adb push dist/q4elite-chat.apk /sdcard/Download/
# then tap the file on the phone (HyperOS blocks `adb install` unless
# "USB経由でのインストール" is enabled in Developer options)
```

## Model files & SELinux fallback

The app checks `/data/local/tmp/q4elite/model` first. On first launch, if that path is
unreadable (e.g. SELinux denial) and `/sdcard/Android/data/com.q4elite.chat/files/model`
contains a backbone `.q4e` file, the app automatically selects the external app-storage
directory. You can also switch between both paths with one tap from the error splash
screen, banner, or Settings modal:

```sh
adb shell mkdir -p /sdcard/Android/data/com.q4elite.chat/files/model
adb push models/qwen4_35b_a3b_q4e/*.q4e /sdcard/Android/data/com.q4elite.chat/files/model/
```

The engine falls back to buffered reads when the filesystem rejects `O_DIRECT`
(`IoPool::open_direct_ro`), so FUSE-backed external storage works. Existing `.q4e` files
on the device are never overwritten or deleted by the app.

## UI & Settings

* **Streaming Japanese chat** with history persisted in `localStorage`.
* **Thinking toggle (`思考: ON/OFF`)**: Sends `enable_thinking: false/true` to the
  server. When OFF (default), the server prefills an empty `<think>\n\n</think>\n\n` block
  after `<|im_start|>assistant\n` so the model answers directly without spending tokens on
  reasoning. Any non-empty `<think>...</think>` block is rendered as a collapsible
  `<details>` block.
* **Code blocks**: Fenced code blocks (` ``` `) render in monospace with a one-tap copy
  button backed by Android `ClipboardManager`.
* **Settings**:
  * Model directory (with live readability / file existence probe and one-tap presets)
  * Backbone file (`--backbone-file`): `qwen4_backbone.q4e` (default),
    `qwen4_backbone_q6.q4e` (-571 MB), `qwen4_backbone_q4.q4e` (fast), each with live
    existence status
  * Backend (`hybrid`/`cpu`/`npu`), CPU threads (`1-8`)
  * Expert RAM cache: Auto (~65% of available RAM, 2–10 GB) or manual slider (`0–10 GB` in 1 GB steps)
  * MTP draft count `K` (`0-3`, **default `0` / off**; optional for long-form/code
    generation when `temperature == 0` and `qwen4_mtp.q4e` is present)
  * Temperature and max tokens (saved live without restarting the engine)
* **Non-destructive restart & recovery**: Engine start/stop runs sequentially on a
  background executor (no UI-thread blocking) with `engine.log` rotation at 512 KB.
  Restarting keeps chat history intact behind an overlay, and request errors expose inline
  Retry / Restart Engine / Log buttons.
* The final SSE chunk carries `usage` and `q4elite_stats` (prefill/decode tok/s, cache
  hit), shown under the composer.

## Known issues

* HyperOS refuses `adb install` unless "USB経由でのインストール" is enabled (use the
  file manager via `/sdcard/Download/q4elite-chat.apk`).
* The engine is single-request; the UI disables the composer while streaming.
* Thinking mode: even with `/no_think`, the model may occasionally emit a short
  `<think>...</think>` block; the UI collapses it automatically.
