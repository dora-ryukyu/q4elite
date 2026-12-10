package com.q4elite.chat;

import android.app.Activity;
import android.app.ActivityManager;
import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.Context;
import android.content.SharedPreferences;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.os.PowerManager;
import android.util.Log;
import android.view.ViewGroup;
import android.view.WindowManager;
import android.webkit.JavascriptInterface;
import android.webkit.WebChromeClient;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.Toast;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.text.SimpleDateFormat;
import java.util.Date;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Thin shell around the native q4elite engine.
 *
 * The engine is packaged as lib/arm64-v8a/libq4elite_jni.so (alongside libq4e_htp_skel.so)
 * and runs in-process via JNI so it inherits the app linker namespace (enabling
 * <uses-native-library android:name="libcdsprpc.so"/> for Hexagon HTP v79 NPU) and never
 * leaves orphaned child processes holding port 8080.
 */
public class MainActivity extends Activity {
    private static final String TAG = "q4elite";
    private static final int PORT = 8080;
    private static final String DEFAULT_MODEL_DIR = "/data/local/tmp/q4elite/model";
    private static final String DEFAULT_BACKBONE = "qwen4_backbone.q4e";
    private static final String[] BACKBONE_CANDIDATES = {
        "qwen4_backbone.q4e",
        "qwen4_backbone_q6.q4e",
        "qwen4_backbone_q4.q4e"
    };
    private static final long MAX_LOG_BYTES = 512L * 1024L;

    private static volatile boolean nativeLoaded = false;
    private static volatile String nativeLoadError = null;

    static {
        try {
            System.loadLibrary("q4elite_jni");
            nativeLoaded = true;
        } catch (Throwable t) {
            nativeLoadError = t.toString();
            Log.e(TAG, "Failed to load libq4elite_jni.so", t);
        }
    }

    private static native int nativeRunServer(
            String modelDir,
            String backboneFile,
            String backend,
            int threads,
            int mtp,
            int expertCacheMb,
            String nativeDir,
            String logPath,
            int port);

    private static native void nativeStopServer();

    private WebView web;
    private volatile Thread serverThread;
    private volatile boolean serverAlive = false;
    private volatile int activeCacheMb = 2048;
    private volatile String activeBackend = "";
    private volatile boolean activeNpu = false;
    private volatile boolean activeMtp = false;
    private volatile long bootDurationMs = 0L;
    private volatile long bootAvailRamMb = 0L;
    private volatile long bootTotalRamMb = 0L;
    private final Handler ui = new Handler(Looper.getMainLooper());
    private final ExecutorService engineExec = Executors.newSingleThreadExecutor(r -> {
        Thread t = new Thread(r, "engine-lifecycle");
        t.setDaemon(true);
        return t;
    });
    private final AtomicBoolean starting = new AtomicBoolean(false);
    private volatile boolean chatLoaded = false;
    private SharedPreferences prefs;
    private PowerManager.WakeLock wakeLock;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        PowerManager pm = (PowerManager) getSystemService(Context.POWER_SERVICE);
        if (pm != null) {
            wakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, TAG + ":engine");
            wakeLock.setReferenceCounted(false);
        }
        prefs = getSharedPreferences("q4elite", MODE_PRIVATE);
        if (!prefs.contains("model_dir")) {
            String initialDir = DEFAULT_MODEL_DIR;
            String extDir = extModelDir();
            if (!hasAnyBackbone(DEFAULT_MODEL_DIR) && hasAnyBackbone(extDir)) {
                initialDir = extDir;
            }
            prefs.edit().putString("model_dir", initialDir).apply();
        }
        if (!prefs.contains("backbone_file")) {
            String dir = pref("model_dir", DEFAULT_MODEL_DIR);
            prefs.edit().putString("backbone_file", pickAvailableBackbone(dir, DEFAULT_BACKBONE)).apply();
        }

        web = new WebView(this);
        WebSettings ws = web.getSettings();
        ws.setJavaScriptEnabled(true);
        ws.setDomStorageEnabled(true);
        ws.setAllowFileAccess(true);
        ws.setAllowContentAccess(true);
        ws.setCacheMode(WebSettings.LOAD_NO_CACHE);
        web.setWebViewClient(new WebViewClient());
        web.setWebChromeClient(new WebChromeClient());
        web.setKeepScreenOn(true);
        web.addJavascriptInterface(new Bridge(), "Q4E");
        setContentView(web, new ViewGroup.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));

        showSplash("エンジン起動中…");
        startEngine(false);
    }

    private String extModelDir() {
        File ext = getExternalFilesDir(null);
        if (ext != null) {
            return new File(ext, "model").getAbsolutePath();
        }
        return "/sdcard/Android/data/" + getPackageName() + "/files/model";
    }

    private static boolean isReadableFile(String dir, String name) {
        if (dir == null || dir.isEmpty() || name == null || name.isEmpty()) return false;
        File f = new File(dir, name);
        return f.isFile() && f.canRead();
    }

    private static boolean hasAnyBackbone(String dir) {
        if (dir == null || dir.isEmpty()) return false;
        File d = new File(dir);
        if (!d.isDirectory() || !d.canRead()) return false;
        for (String name : BACKBONE_CANDIDATES) {
            if (isReadableFile(dir, name)) return true;
        }
        return false;
    }

    private static String pickAvailableBackbone(String dir, String preferred) {
        if (isReadableFile(dir, preferred)) return preferred;
        for (String name : BACKBONE_CANDIDATES) {
            if (isReadableFile(dir, name)) return name;
        }
        return preferred;
    }

    private void showSplash(String message) {
        String html = "<!DOCTYPE html><html lang='ja'><head><meta charset='utf-8'>"
                + "<meta name='viewport' content='width=device-width,initial-scale=1'></head>"
                + "<body style='margin:0;background:#0f1115;color:#d7dbe0;"
                + "font-family:-apple-system,\"Hiragino Sans\",\"Noto Sans JP\",sans-serif;"
                + "display:flex;align-items:center;justify-content:center;min-height:100vh;font-size:16px'>"
                + "<div style='text-align:center;padding:20px'>"
                + "<div style='font-size:22px;font-weight:700;margin-bottom:8px'>q4elite</div>"
                + "<div>" + escapeHtml(message) + "</div></div></body></html>";
        web.loadDataWithBaseURL(null, html, "text/html", "utf-8", null);
    }

    private void showErrorSplash(String title, String detail) {
        String curDir = pref("model_dir", DEFAULT_MODEL_DIR);
        String extDir = extModelDir();
        boolean extReady = hasAnyBackbone(extDir) && !extDir.equals(curDir);
        boolean defReady = hasAnyBackbone(DEFAULT_MODEL_DIR) && !DEFAULT_MODEL_DIR.equals(curDir);
        StringBuilder actions = new StringBuilder();
        actions.append("<button onclick='Q4E.restart()' style='background:#5b8cff;color:#fff;border:none;"
                + "border-radius:9px;padding:9px 14px;font-size:13px;margin:4px'>再試行</button>");
        if (extReady) {
            actions.append("<button onclick='Q4E.useModelDirAndRestart(\"" + jsAttrEscape(extDir) + "\")' "
                    + "style='background:#2b6f4e;color:#fff;border:none;border-radius:9px;padding:9px 14px;"
                    + "font-size:13px;margin:4px'>アプリ領域のモデルに切替</button>");
        } else if (defReady) {
            actions.append("<button onclick='Q4E.useModelDirAndRestart(\"" + jsAttrEscape(DEFAULT_MODEL_DIR) + "\")' "
                    + "style='background:#2b6f4e;color:#fff;border:none;border-radius:9px;padding:9px 14px;"
                    + "font-size:13px;margin:4px'>既定パスに切替</button>");
        }
        actions.append("<button onclick='Q4E.openChatUi()' style='background:#1e222b;color:#e6e9ee;"
                + "border:1px solid #2a2f3a;border-radius:9px;padding:9px 14px;font-size:13px;margin:4px'>"
                + "設定画面を開く</button>");

        String copyGuide = "adb shell mkdir -p " + extDir + "\n"
                + "adb push models/qwen4_35b_a3b_q4e/*.q4e " + extDir + "/";

        String html = "<!DOCTYPE html><html lang='ja'><head><meta charset='utf-8'>"
                + "<meta name='viewport' content='width=device-width,initial-scale=1'></head>"
                + "<body style='margin:0;background:#0f1115;color:#e6e9ee;"
                + "font-family:-apple-system,\"Hiragino Sans\",\"Noto Sans JP\",sans-serif;padding:20px'>"
                + "<div style='max-width:640px;margin:0 auto'>"
                + "<div style='font-size:20px;font-weight:700;margin-bottom:6px'>q4elite</div>"
                + "<div style='color:#ffb4b4;margin-bottom:12px'>" + escapeHtml(title) + "</div>"
                + "<div style='margin-bottom:12px'>" + actions + "</div>"
                + "<div style='font-size:12px;color:#8b93a1;margin-bottom:4px'>"
                + "SELinux 等で " + escapeHtml(curDir) + " を読めない場合はアプリ領域へ配置してください:</div>"
                + "<pre style='background:#171a21;border:1px solid #2a2f3a;border-radius:10px;padding:10px;"
                + "font-size:11px;white-space:pre-wrap;word-break:break-all;margin:0 0 12px'>"
                + escapeHtml(copyGuide) + "</pre>"
                + "<div style='font-size:12px;color:#8b93a1;margin-bottom:4px'>ログ末尾:</div>"
                + "<pre style='background:#0b0d11;border:1px solid #2a2f3a;border-radius:10px;padding:10px;"
                + "font-size:11px;white-space:pre-wrap;word-break:break-all;max-height:48vh;overflow:auto'>"
                + escapeHtml(detail) + "</pre>"
                + "</div></body></html>";
        web.loadDataWithBaseURL(null, html, "text/html", "utf-8", null);
    }

    private void notifyChatState(String state, String message) {
        String js = "window.onEngineState && window.onEngineState(\""
                + jsonEscape(state) + "\",\"" + jsonEscape(message) + "\");";
        web.evaluateJavascript(js, null);
    }

    private String pref(String key, String def) {
        return prefs.getString(key, def);
    }

    private int prefInt(String key, int def) {
        try {
            return Integer.parseInt(pref(key, Integer.toString(def)));
        } catch (NumberFormatException e) {
            return def;
        }
    }

    private void rotateLogIfNeeded(File logFile) {
        if (logFile.exists() && logFile.length() > MAX_LOG_BYTES) {
            File prev = new File(logFile.getParentFile(), "engine.log.1");
            if (prev.exists()) {
                //noinspection ResultOfMethodCallIgnored
                prev.delete();
            }
            if (!logFile.renameTo(prev)) {
                try (FileOutputStream out = new FileOutputStream(logFile, false)) {
                    // truncated
                } catch (IOException ignored) {
                }
            }
        }
    }

    private long availRamMb() {
        ActivityManager am = (ActivityManager) getSystemService(Context.ACTIVITY_SERVICE);
        if (am == null) return 4096L;
        ActivityManager.MemoryInfo mi = new ActivityManager.MemoryInfo();
        am.getMemoryInfo(mi);
        return mi.availMem / (1024L * 1024L);
    }

    private long totalRamMb() {
        ActivityManager am = (ActivityManager) getSystemService(Context.ACTIVITY_SERVICE);
        if (am == null) return 0L;
        ActivityManager.MemoryInfo mi = new ActivityManager.MemoryInfo();
        am.getMemoryInfo(mi);
        return mi.totalMem / (1024L * 1024L);
    }

    private int resolveExpertCacheMb() {
        String raw = pref("expert_cache_gb", "auto");
        if (!"auto".equalsIgnoreCase(raw)) {
            try {
                int gb = Math.max(0, Math.min(10, Integer.parseInt(raw.trim())));
                return gb * 1024;
            } catch (NumberFormatException ignored) {
            }
        }
        // Auto: ~65% of currently available RAM, clamped to [2048, 10240] MB, rounded to 256 MB.
        long avail = availRamMb();
        long target = (avail * 65L) / 100L;
        target = Math.max(2048L, Math.min(10240L, target));
        return (int) ((target / 256L) * 256L);
    }

    private void startEngine(final boolean keepChatUi) {
        if (!starting.compareAndSet(false, true)) {
            Log.i(TAG, "startEngine ignored: already starting");
            return;
        }

        if (keepChatUi && chatLoaded) {
            notifyChatState("restarting", "エンジンを再起動しています…（会話履歴は保持されます）");
        } else {
            chatLoaded = false;
            showSplash("モデル読み込み中…（数十秒かかります）");
        }

        final String modelDir = pref("model_dir", DEFAULT_MODEL_DIR);
        final String backboneFile = pref("backbone_file", DEFAULT_BACKBONE);
        final String backend = pref("backend", "hybrid");
        final int threads = prefInt("threads", 6);
        final int mtp = prefInt("mtp", 0);
        final String cachePref = pref("expert_cache_gb", "auto");
        final int expertCacheMb = resolveExpertCacheMb();
        activeCacheMb = expertCacheMb;
        activeBackend = "";
        activeNpu = false;
        activeMtp = false;
        bootDurationMs = 0L;
        final long bootStartMs = System.currentTimeMillis();
        final File logFile = new File(getFilesDir(), "engine.log");
        final String nativeDir = getApplicationInfo().nativeLibraryDir;

        engineExec.execute(() -> {
            try {
                if (!nativeLoaded) {
                    throw new IllegalStateException("libq4elite_jni.so load failed: " + nativeLoadError);
                }
                stopEngineSync();
                rotateLogIfNeeded(logFile);

                Thread t = new Thread(() -> {
                    serverAlive = true;
                    try {
                        int rc = nativeRunServer(
                                modelDir,
                                backboneFile,
                                backend,
                                threads,
                                mtp,
                                expertCacheMb,
                                nativeDir,
                                logFile.getAbsolutePath(),
                                PORT);
                        Log.i(TAG, "nativeRunServer exited rc=" + rc);
                    } catch (Throwable err) {
                        Log.e(TAG, "nativeRunServer crashed", err);
                    } finally {
                        serverAlive = false;
                    }
                }, "q4elite-server");
                t.setDaemon(true);
                serverThread = t;
                t.start();
                Log.i(TAG, "JNI engine thread started: dir=" + modelDir
                        + " backbone=" + backboneFile + " backend=" + backend
                        + " threads=" + threads + " mtp=" + mtp + " cacheMb=" + expertCacheMb);

                if (waitHealthy(180_000, t)) {
                    bootDurationMs = System.currentTimeMillis() - bootStartMs;
                    bootAvailRamMb = availRamMb();
                    bootTotalRamMb = totalRamMb();
                    String readyLine = String.format(Locale.US,
                            "[App] Ready in %dms | backend=%s (NPU=%s) | cache=%dMB (%s) | freeRAM=%d/%dMB",
                            bootDurationMs,
                            activeBackend.isEmpty() ? backend : activeBackend,
                            activeNpu ? "ON" : "OFF",
                            expertCacheMb, cachePref,
                            bootAvailRamMb, bootTotalRamMb);
                    Log.i(TAG, readyLine);
                    appendEngineLog(logFile, readyLine);
                    starting.set(false);
                    ui.post(() -> {
                        if (keepChatUi && chatLoaded) {
                            notifyChatState("ready", "");
                        } else {
                            chatLoaded = true;
                            web.loadUrl("file:///android_asset/chat.html");
                        }
                    });
                } else {
                    String tail = logTail(4000);
                    starting.set(false);
                    ui.post(() -> {
                        if (keepChatUi && chatLoaded) {
                            notifyChatState("error", "エンジンが応答しません。ログまたはモデル配置を確認してください。");
                        } else {
                            showErrorSplash("エンジンが応答しません。", tail);
                        }
                    });
                }
            } catch (Throwable e) {
                Log.e(TAG, "engine start failed", e);
                starting.set(false);
                String msg = e.toString();
                ui.post(() -> {
                    if (keepChatUi && chatLoaded) {
                        notifyChatState("error", "起動失敗: " + msg);
                    } else {
                        showErrorSplash("起動失敗: " + msg, logTail(4000));
                    }
                });
            }
        });
    }

    private void appendEngineLog(File logFile, String message) {
        String ts = new SimpleDateFormat("HH:mm:ss", Locale.US).format(new Date());
        String line = "[" + ts + "] " + message + "\n";
        try (FileOutputStream out = new FileOutputStream(logFile, true)) {
            out.write(line.getBytes(StandardCharsets.UTF_8));
        } catch (IOException ignored) {
        }
    }

    private static String extractJsonString(String json, String key) {
        if (json == null || key == null) return "";
        String needle = "\"" + key + "\":\"";
        int start = json.indexOf(needle);
        if (start < 0) return "";
        start += needle.length();
        StringBuilder sb = new StringBuilder();
        boolean esc = false;
        for (int i = start; i < json.length(); i++) {
            char c = json.charAt(i);
            if (esc) {
                sb.append(c);
                esc = false;
            } else if (c == '\\') {
                esc = true;
            } else if (c == '"') {
                break;
            } else {
                sb.append(c);
            }
        }
        return sb.toString();
    }

    private static boolean extractJsonBool(String json, String key, boolean def) {
        if (json == null || key == null) return def;
        String needle = "\"" + key + "\":";
        int idx = json.indexOf(needle);
        if (idx < 0) return def;
        String rest = json.substring(idx + needle.length()).trim();
        if (rest.startsWith("true")) return true;
        if (rest.startsWith("false")) return false;
        return def;
    }

    private static String readSmallStream(InputStream in) throws IOException {
        if (in == null) return "";
        ByteArrayOutputStream bos = new ByteArrayOutputStream();
        byte[] buf = new byte[1024];
        int n;
        int total = 0;
        while ((n = in.read(buf)) > 0 && total < 8192) {
            bos.write(buf, 0, n);
            total += n;
        }
        return bos.toString(StandardCharsets.UTF_8.name());
    }

    private boolean waitHealthy(long timeoutMs, Thread srv) {
        long deadline = System.currentTimeMillis() + timeoutMs;
        while (System.currentTimeMillis() < deadline) {
            if (srv != null && !srv.isAlive()) return false;
            try {
                HttpURLConnection c = (HttpURLConnection) new URL(
                        "http://127.0.0.1:" + PORT + "/health").openConnection();
                c.setConnectTimeout(800);
                c.setReadTimeout(800);
                int code = c.getResponseCode();
                InputStream in = code == 200 ? c.getInputStream() : c.getErrorStream();
                String body = "";
                if (in != null) {
                    try {
                        if (code == 200) {
                            body = readSmallStream(in);
                        }
                    } finally {
                        in.close();
                    }
                }
                c.disconnect();
                if (code == 200) {
                    String b = extractJsonString(body, "backend");
                    if (!b.isEmpty()) {
                        activeBackend = b;
                    }
                    boolean npuFlag = extractJsonBool(body, "npu_active",
                            activeBackend.contains("htp") || activeBackend.contains("npu"));
                    activeNpu = npuFlag;
                    activeMtp = extractJsonBool(body, "mtp_active", false);
                    return true;
                }
            } catch (IOException ignored) {
                // not up yet
            }
            try {
                Thread.sleep(500);
            } catch (InterruptedException e) {
                return false;
            }
        }
        return false;
    }

    private void stopEngineSync() {
        Thread t = serverThread;
        serverThread = null;
        if (nativeLoaded) {
            nativeStopServer();
        }
        if (t != null && t.isAlive()) {
            try {
                t.join(8000);
            } catch (InterruptedException ignored) {
            }
        }
        serverAlive = false;
    }

    @Override
    protected void onResume() {
        super.onResume();
        acquireWakeLock();
    }

    @Override
    protected void onPause() {
        if (!starting.get()) {
            releaseWakeLock();
        }
        super.onPause();
    }

    private void acquireWakeLock() {
        try {
            if (wakeLock != null && !wakeLock.isHeld()) {
                wakeLock.acquire(30 * 60 * 1000L);
            }
        } catch (Throwable ignored) {
        }
    }

    private void releaseWakeLock() {
        try {
            if (wakeLock != null && wakeLock.isHeld()) {
                wakeLock.release();
            }
        } catch (Throwable ignored) {
        }
    }

    @Override
    protected void onDestroy() {
        releaseWakeLock();
        if (nativeLoaded) {
            nativeStopServer();
        }
        engineExec.shutdown();
        super.onDestroy();
    }

    private String logTail(int maxBytes) {
        File f = new File(getFilesDir(), "engine.log");
        if (!f.exists()) return "(no log)";
        try (FileInputStream in = new FileInputStream(f)) {
            long len = f.length();
            long skip = Math.max(0, len - maxBytes);
            long skipped = 0;
            while (skipped < skip) {
                long s = in.skip(skip - skipped);
                if (s <= 0) break;
                skipped += s;
            }
            byte[] buf = new byte[(int) Math.min(maxBytes, len)];
            int n = in.read(buf);
            return new String(buf, 0, Math.max(0, n), StandardCharsets.UTF_8);
        } catch (IOException e) {
            return "(log read failed: " + e + ")";
        }
    }

    private static String escapeHtml(String s) {
        if (s == null) return "";
        return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;");
    }

    private static String jsAttrEscape(String s) {
        return jsonEscape(s).replace("'", "\\'");
    }

    private static String jsonEscape(String s) {
        if (s == null) return "";
        StringBuilder sb = new StringBuilder();
        for (char c : s.toCharArray()) {
            switch (c) {
                case '"': sb.append("\\\""); break;
                case '\\': sb.append("\\\\"); break;
                case '\n': sb.append("\\n"); break;
                case '\r': sb.append("\\r"); break;
                case '\t': sb.append("\\t"); break;
                default:
                    if (c < 0x20) sb.append(String.format("\\u%04x", (int) c));
                    else sb.append(c);
            }
        }
        return sb.toString();
    }

    private String probeDirJson(String dir) {
        File d = new File(dir == null ? "" : dir);
        boolean exists = d.isDirectory();
        boolean readable = exists && d.canRead();
        boolean mtpFile = isReadableFile(dir, "qwen4_mtp.q4e");
        StringBuilder bb = new StringBuilder("{");
        boolean anyBackbone = false;
        for (int i = 0; i < BACKBONE_CANDIDATES.length; i++) {
            String name = BACKBONE_CANDIDATES[i];
            boolean ok = isReadableFile(dir, name);
            if (ok) anyBackbone = true;
            if (i > 0) bb.append(',');
            bb.append('"').append(jsonEscape(name)).append("\":").append(ok);
        }
        bb.append('}');
        return "{\"dir_exists\":" + exists
                + ",\"dir_readable\":" + readable
                + ",\"any_backbone\":" + anyBackbone
                + ",\"mtp_exists\":" + mtpFile
                + ",\"backbones\":" + bb + "}";
    }

    /** JS bridge: settings persistence + engine lifecycle. */
    private class Bridge {
        @JavascriptInterface
        public String settings() {
            String dir = pref("model_dir", DEFAULT_MODEL_DIR);
            String backbone = pref("backbone_file", DEFAULT_BACKBONE);
            String extDir = extModelDir();
            File d = new File(dir);
            boolean exists = d.isDirectory();
            boolean readable = exists && d.canRead();
            boolean model = isReadableFile(dir, backbone);
            boolean anyBackbone = hasAnyBackbone(dir);
            boolean mtpFile = isReadableFile(dir, "qwen4_mtp.q4e");
            StringBuilder bb = new StringBuilder("{");
            for (int i = 0; i < BACKBONE_CANDIDATES.length; i++) {
                String name = BACKBONE_CANDIDATES[i];
                if (i > 0) bb.append(',');
                bb.append('"').append(jsonEscape(name)).append("\":").append(isReadableFile(dir, name));
            }
            bb.append('}');
            Thread t = serverThread;
            boolean running = serverAlive && t != null && t.isAlive();
            return "{\"model_dir\":\"" + jsonEscape(dir) + "\""
                    + ",\"default_model_dir\":\"" + jsonEscape(DEFAULT_MODEL_DIR) + "\""
                    + ",\"ext_model_dir\":\"" + jsonEscape(extDir) + "\""
                    + ",\"default_dir_ready\":" + hasAnyBackbone(DEFAULT_MODEL_DIR)
                    + ",\"ext_dir_ready\":" + hasAnyBackbone(extDir)
                    + ",\"dir_exists\":" + exists
                    + ",\"dir_readable\":" + readable
                    + ",\"model_exists\":" + model
                    + ",\"any_backbone\":" + anyBackbone
                    + ",\"mtp_exists\":" + mtpFile
                    + ",\"backbone_file\":\"" + jsonEscape(backbone) + "\""
                    + ",\"backbones\":" + bb
                    + ",\"backend\":\"" + jsonEscape(pref("backend", "hybrid")) + "\""
                    + ",\"active_backend\":\"" + jsonEscape(activeBackend.isEmpty() ? pref("backend", "hybrid") : activeBackend) + "\""
                    + ",\"npu_active\":" + activeNpu
                    + ",\"mtp_active\":" + activeMtp
                    + ",\"boot_ms\":" + bootDurationMs
                    + ",\"boot_avail_ram_mb\":" + bootAvailRamMb
                    + ",\"threads\":" + prefInt("threads", 6)
                    + ",\"mtp\":" + prefInt("mtp", 0)
                    + ",\"expert_cache_gb\":\"" + jsonEscape(pref("expert_cache_gb", "auto")) + "\""
                    + ",\"active_cache_mb\":" + activeCacheMb
                    + ",\"avail_ram_mb\":" + availRamMb()
                    + ",\"total_ram_mb\":" + totalRamMb()
                    + ",\"temperature\":\"" + jsonEscape(pref("temperature", "0.0")) + "\""
                    + ",\"max_tokens\":\"" + jsonEscape(pref("max_tokens", "512")) + "\""
                    + ",\"thinking\":\"" + jsonEscape(pref("thinking", "0")) + "\""
                    + ",\"running\":" + running
                    + ",\"starting\":" + starting.get()
                    + "}";
        }

        @JavascriptInterface
        public String probeDir(String dir) {
            return probeDirJson(dir);
        }

        @JavascriptInterface
        public void save(String key, String value) {
            prefs.edit().putString(key, value).apply();
        }

        @JavascriptInterface
        public void restart() {
            ui.post(() -> startEngine(chatLoaded));
        }

        @JavascriptInterface
        public void useModelDirAndRestart(String dir) {
            String clean = dir == null ? DEFAULT_MODEL_DIR : dir.trim();
            String bb = pickAvailableBackbone(clean, pref("backbone_file", DEFAULT_BACKBONE));
            prefs.edit()
                    .putString("model_dir", clean)
                    .putString("backbone_file", bb)
                    .apply();
            ui.post(() -> startEngine(chatLoaded));
        }

        @JavascriptInterface
        public void openChatUi() {
            ui.post(() -> {
                chatLoaded = true;
                web.loadUrl("file:///android_asset/chat.html");
            });
        }

        @JavascriptInterface
        public String logTail() {
            return MainActivity.this.logTail(24000);
        }

        @JavascriptInterface
        public void copyText(String text) {
            ui.post(() -> {
                ClipboardManager cm = (ClipboardManager) getSystemService(Context.CLIPBOARD_SERVICE);
                if (cm != null) {
                    cm.setPrimaryClip(ClipData.newPlainText("q4elite", text == null ? "" : text));
                    Toast.makeText(MainActivity.this, "コピーしました", Toast.LENGTH_SHORT).show();
                }
            });
        }

        @JavascriptInterface
        public void toast(String message) {
            ui.post(() -> Toast.makeText(MainActivity.this, message, Toast.LENGTH_SHORT).show());
        }
    }
}
