#include "http_server.h"
#include "qwen4_model.h"
#include "tiktoken_bpe.h"

#include <fcntl.h>
#include <jni.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>

namespace {

std::string format_now_ts() {
    std::time_t now = std::time(nullptr);
    std::tm tm_buf{};
    localtime_r(&now, &tm_buf);
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%04d-%02d-%02d %02d:%02d:%02d",
                  tm_buf.tm_year + 1900, tm_buf.tm_mon + 1, tm_buf.tm_mday,
                  tm_buf.tm_hour, tm_buf.tm_min, tm_buf.tm_sec);
    return std::string(buf);
}

bool read_meminfo_mb(long& avail_mb, long& total_mb) {
    avail_mb = -1;
    total_mb = -1;
    FILE* f = std::fopen("/proc/meminfo", "r");
    if (!f) return false;
    char line[256];
    while (std::fgets(line, sizeof(line), f)) {
        long kb = 0;
        if (std::sscanf(line, "MemTotal: %ld kB", &kb) == 1) {
            total_mb = kb / 1024;
        } else if (std::sscanf(line, "MemAvailable: %ld kB", &kb) == 1) {
            avail_mb = kb / 1024;
        }
        if (avail_mb >= 0 && total_mb >= 0) break;
    }
    std::fclose(f);
    return avail_mb >= 0 || total_mb >= 0;
}

std::string jstr_to_std(JNIEnv* env, jstring js) {
    if (!js) return "";
    const char* p = env->GetStringUTFChars(js, nullptr);
    if (!p) return "";
    std::string out(p);
    env->ReleaseStringUTFChars(js, p);
    return out;
}

q4e::BackendMode parse_backend_jni(const std::string& s) {
    if (s == "npu") return q4e::BackendMode::NPU;
    if (s == "hybrid") return q4e::BackendMode::HYBRID;
    if (s == "cpu") return q4e::BackendMode::CPU;
    return q4e::BackendMode::AUTO;
}

void redirect_stdio_to_log(const std::string& log_path) {
    if (log_path.empty()) return;
    int fd = open(log_path.c_str(), O_WRONLY | O_CREAT | O_APPEND, 0644);
    if (fd >= 0) {
        dup2(fd, STDOUT_FILENO);
        dup2(fd, STDERR_FILENO);
        close(fd);
        setvbuf(stdout, nullptr, _IOLBF, 0);
        setvbuf(stderr, nullptr, _IONBF, 0);
    }
}

} // namespace

extern "C" JNIEXPORT jint JNICALL
Java_com_q4elite_chat_MainActivity_nativeRunServer(JNIEnv* env,
                                                   jclass /*cls*/,
                                                   jstring jModelDir,
                                                   jstring jBackboneFile,
                                                   jstring jBackend,
                                                   jint threads,
                                                   jint mtp,
                                                   jint expertCacheMb,
                                                   jstring jNativeDir,
                                                   jstring jLogPath,
                                                   jint port) {
    const std::string model_dir = jstr_to_std(env, jModelDir);
    const std::string backbone_file = jstr_to_std(env, jBackboneFile);
    const std::string backend = jstr_to_std(env, jBackend);
    const std::string native_dir = jstr_to_std(env, jNativeDir);
    const std::string log_path = jstr_to_std(env, jLogPath);

    redirect_stdio_to_log(log_path);
    if (!native_dir.empty()) {
        setenv("ADSP_LIBRARY_PATH", native_dir.c_str(), 1);
    }

    const auto t_boot_start = std::chrono::steady_clock::now();
    long avail_before_mb = -1;
    long total_ram_mb = -1;
    read_meminfo_mb(avail_before_mb, total_ram_mb);

    const size_t cache_mb = expertCacheMb >= 0 ? static_cast<size_t>(expertCacheMb) : 2048u;
    const std::string ts_start = format_now_ts();
    printf("\n=== [%s] q4elite JNI server start ===\n", ts_start.c_str());
    printf("[Startup] config: dir=%s backbone=%s backend=%s threads=%d mtp=%d cache_mb=%zu port=%d\n",
           model_dir.c_str(), backbone_file.c_str(), backend.c_str(),
           static_cast<int>(threads), static_cast<int>(mtp), cache_mb, static_cast<int>(port));
    printf("[Startup] system: avail_ram=%ldMB / total_ram=%ldMB\n", avail_before_mb, total_ram_mb);
    fflush(stdout);

    q4e::RuntimeOptions opts;
    opts.threads = threads > 0 ? static_cast<int>(threads) : 6;
    opts.io_threads = 4;
    opts.expert_cache_mb = cache_mb;
    opts.dsp_va_budget_mb = 1536;
    opts.hobbit_thresh = 0.08f;
    opts.backend = parse_backend_jni(backend);
    if (!backbone_file.empty()) {
        opts.backbone_file = backbone_file;
    }
    if (mtp > 0) {
        opts.mtp_drafts = static_cast<int>(mtp);
        opts.mtp_file = "qwen4_mtp.q4e";
    } else {
        opts.mtp_drafts = 0;
    }

    q4e::Qwen4Model model;
    const auto t_model_start = std::chrono::steady_clock::now();
    if (!model.load(model_dir, opts)) {
        fprintf(stderr, "[%s] [Startup] Failed to load Qwen4 .q4e model from %s\n",
                format_now_ts().c_str(), model_dir.c_str());
        fflush(stderr);
        return 1;
    }
    const double model_load_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_model_start).count();

    q4e::TiktokenBpe tok;
    const auto t_tok_start = std::chrono::steady_clock::now();
    if (!tok.load(model_dir + "/tiktoken.model", model_dir + "/tokenizer_config.json")) {
        fprintf(stderr, "[%s] [Startup] Failed to load tiktoken.model from %s\n",
                format_now_ts().c_str(), model_dir.c_str());
        fflush(stderr);
        return 2;
    }
    const double tok_load_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_tok_start).count();
    const double total_boot_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_boot_start).count();

    long avail_after_mb = -1;
    long total_after_mb = -1;
    read_meminfo_mb(avail_after_mb, total_after_mb);
    const long ram_delta_mb = (avail_before_mb >= 0 && avail_after_mb >= 0)
        ? (avail_after_mb - avail_before_mb) : 0;
    const char* active_backend = model.backend_name();
    const bool npu_on = (std::strstr(active_backend, "htp") != nullptr ||
                         std::strstr(active_backend, "npu") != nullptr);

    printf("[Startup Summary] backend=%s (NPU=%s, req=%s) | backbone=%s | threads=%d io=%d | mtp=%s(K=%d)\n",
           active_backend, npu_on ? "ON" : "OFF", backend.c_str(),
           opts.backbone_file.c_str(), opts.threads, opts.io_threads,
           model.mtp_active() ? "ON" : "OFF", model.mtp_draft_limit());
    printf("[Startup Summary] cache: expert=%zuMB engram=%zuMB embed=%zuMB dsp_va=%zuMB | ram: avail=%ldMB/%ldMB (delta=%+ldMB)\n",
           opts.expert_cache_mb, opts.engram_cache_mb, opts.embed_cache_mb, opts.dsp_va_budget_mb,
           avail_after_mb, total_after_mb > 0 ? total_after_mb : total_ram_mb, ram_delta_mb);
    printf("[Startup Summary] boot_time: model=%.0fms tok=%.0fms total=%.0fms\n",
           model_load_ms, tok_load_ms, total_boot_ms);
    fflush(stdout);

    q4e::HttpServerConfig sc;
    sc.host = "127.0.0.1";
    sc.port = static_cast<int>(port);
    int rc = q4e::run_openai_http_server(model, tok, sc);
    printf("=== [%s] q4elite JNI server exited (rc=%d) ===\n", format_now_ts().c_str(), rc);
    fflush(stdout);
    return rc;
}

extern "C" JNIEXPORT void JNICALL
Java_com_q4elite_chat_MainActivity_nativeStopServer(JNIEnv* /*env*/, jclass /*cls*/) {
    q4e::request_http_server_stop();
}
