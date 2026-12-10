#include "http_server.h"
#include "generation.h"
#include "json_lite.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <random>
#include <sstream>
#include <vector>

namespace q4e {

namespace {

std::string format_hms_now() {
    std::time_t now = std::time(nullptr);
    std::tm tm_buf{};
    localtime_r(&now, &tm_buf);
    char buf[16];
    std::snprintf(buf, sizeof(buf), "%02d:%02d:%02d",
                  tm_buf.tm_hour, tm_buf.tm_min, tm_buf.tm_sec);
    return std::string(buf);
}

bool read_meminfo_mb_http(long& avail_mb, long& total_mb) {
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

bool backend_uses_npu(const char* name) {
    if (!name) return false;
    return std::strstr(name, "htp") != nullptr || std::strstr(name, "npu") != nullptr;
}

std::string build_q4elite_stats_json(double ttft_ms,
                                     double prefill_ms,
                                     double decode_ms,
                                     double total_ms,
                                     double prefill_tps,
                                     double decode_tps,
                                     size_t prompt_tokens,
                                     size_t completion_tokens,
                                     const std::string& finish_reason,
                                     double hit_pct,
                                     uint64_t cache_hits,
                                     uint64_t cache_acquires,
                                     const char* backend_name) {
    char buf[768];
    std::snprintf(
        buf, sizeof(buf),
        "{\"ttft_ms\":%.1f,\"prefill_ms\":%.1f,\"decode_ms\":%.1f,\"total_ms\":%.1f,"
        "\"prefill_tok_s\":%.2f,\"decode_tok_s\":%.2f,"
        "\"prompt_tokens\":%zu,\"completion_tokens\":%zu,\"total_tokens\":%zu,"
        "\"finish_reason\":\"%s\",\"cache_hit_pct\":%.1f,"
        "\"cache_hits\":%llu,\"cache_acquires\":%llu,\"backend\":\"%s\"}",
        ttft_ms, prefill_ms, decode_ms, total_ms,
        prefill_tps, decode_tps,
        prompt_tokens, completion_tokens, prompt_tokens + completion_tokens,
        json_escape(finish_reason).c_str(), hit_pct,
        static_cast<unsigned long long>(cache_hits),
        static_cast<unsigned long long>(cache_acquires),
        json_escape(backend_name ? backend_name : "").c_str());
    return std::string(buf);
}

bool send_all(int fd, const char* data, size_t len) {
#ifdef MSG_NOSIGNAL
    constexpr int kFlags = MSG_NOSIGNAL;
#else
    constexpr int kFlags = 0;
#endif
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = send(fd, data + sent, len - sent, kFlags);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

bool send_str(int fd, const std::string& s) {
    return send_all(fd, s.data(), s.size());
}

void send_http_json(int fd, int status_code, const char* status_text, const std::string& body) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status_code << " " << status_text << "\r\n"
        << "Content-Type: application/json; charset=utf-8\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Access-Control-Allow-Headers: *\r\n"
        << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n\r\n"
        << body;
    send_str(fd, oss.str());
}

bool send_sse_headers(int fd) {
    static const char kHeaders[] =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Headers: *\r\n"
        "Connection: close\r\n\r\n";
    return send_all(fd, kHeaders, sizeof(kHeaders) - 1);
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::string body;
    bool valid = false;
};

std::string to_lower_ascii(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

HttpRequest read_http_request(int fd) {
    HttpRequest req;
    std::string raw;
    raw.reserve(4096);
    char buf[4096];
    size_t hdr_end = std::string::npos;

    while (hdr_end == std::string::npos) {
        ssize_t n = recv(fd, buf, sizeof(buf), 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return req;
        }
        if (n == 0) return req;
        raw.append(buf, static_cast<size_t>(n));
        hdr_end = raw.find("\r\n\r\n");
        if (raw.size() > 1024 * 1024) return req;
    }

    const std::string hdrs = raw.substr(0, hdr_end);
    const size_t line_end = hdrs.find("\r\n");
    const std::string req_line = (line_end == std::string::npos) ? hdrs : hdrs.substr(0, line_end);
    {
        std::istringstream iss(req_line);
        std::string target;
        iss >> req.method >> target;
        if (req.method.empty() || target.empty()) return req;
        const size_t q = target.find('?');
        req.path = (q == std::string::npos) ? target : target.substr(0, q);
    }

    size_t content_len = 0;
    size_t pos = (line_end == std::string::npos) ? hdrs.size() : (line_end + 2);
    while (pos < hdrs.size()) {
        size_t next = hdrs.find("\r\n", pos);
        if (next == std::string::npos) next = hdrs.size();
        const std::string line = hdrs.substr(pos, next - pos);
        const size_t col = line.find(':');
        if (col != std::string::npos) {
            const std::string key = to_lower_ascii(line.substr(0, col));
            if (key == "content-length") {
                content_len = static_cast<size_t>(std::strtoull(line.c_str() + col + 1, nullptr, 10));
            }
        }
        pos = next + 2;
    }

    if (content_len > 32 * 1024 * 1024) return req;
    const size_t body_start = hdr_end + 4;
    req.body = raw.substr(body_start);
    while (req.body.size() < content_len) {
        ssize_t n = recv(fd, buf, std::min(sizeof(buf), content_len - req.body.size()), 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return req;
        }
        if (n == 0) break;
        req.body.append(buf, static_cast<size_t>(n));
    }
    if (req.body.size() > content_len) req.body.resize(content_len);
    req.valid = true;
    return req;
}

void handle_chat_completions(int client_fd,
                           Qwen4Model& model,
                           const TiktokenBpe& tok,
                           const HttpServerConfig& cfg,
                           const std::string& body) {
    JsonVal root;
    try {
        root = JsonParser::parse(body);
    } catch (const std::exception& e) {
        send_http_json(client_fd, 400, "Bad Request",
                       std::string("{\"error\":{\"message\":\"") + json_escape(e.what()) + "\"}}");
        return;
    }
    if (root.type != JsonVal::OBJ) {
        send_http_json(client_fd, 400, "Bad Request", "{\"error\":{\"message\":\"Expected JSON object\"}}");
        return;
    }

    const JsonVal* msgs_val = root.find("messages");
    if (!msgs_val || msgs_val->type != JsonVal::ARR || msgs_val->arr.empty()) {
        send_http_json(client_fd, 400, "Bad Request", "{\"error\":{\"message\":\"Missing messages array\"}}");
        return;
    }

    std::vector<ChatMessage> messages;
    for (const auto& item : msgs_val->arr) {
        const JsonVal* rv = item.find("role");
        const JsonVal* cv = item.find("content");
        if (!rv || !cv) continue;
        std::string content;
        if (cv->type == JsonVal::STR) {
            content = cv->as_str();
        } else if (cv->type == JsonVal::ARR) {
            for (const auto& part : cv->arr) {
                if (const JsonVal* tv = part.find("text")) {
                    content += tv->as_str();
                }
            }
        }
        messages.push_back(ChatMessage{rv->as_str("user"), content});
    }
    if (messages.empty()) {
        send_http_json(client_fd, 400, "Bad Request", "{\"error\":{\"message\":\"Empty messages\"}}");
        return;
    }

    int max_tokens = 512;
    if (const JsonVal* v = root.find("max_tokens")) max_tokens = static_cast<int>(v->as_int(512));
    else if (const JsonVal* v2 = root.find("max_completion_tokens")) max_tokens = static_cast<int>(v2->as_int(512));
    max_tokens = std::clamp(max_tokens, 1, 65536);

    float temp = 0.7f;
    if (const JsonVal* v = root.find("temperature")) temp = static_cast<float>(v->as_double(0.7));
    float top_p = 0.95f;
    if (const JsonVal* v = root.find("top_p")) top_p = static_cast<float>(v->as_double(0.95));
    int top_k = 20;
    if (const JsonVal* v = root.find("top_k")) top_k = static_cast<int>(v->as_int(20));
    bool stream = false;
    if (const JsonVal* v = root.find("stream")) stream = v->as_bool(false);
    bool enable_thinking = true;
    if (const JsonVal* v = root.find("enable_thinking")) {
        enable_thinking = v->as_bool(true);
    } else if (const JsonVal* kw = root.find("chat_template_kwargs")) {
        if (kw->type == JsonVal::OBJ) {
            if (const JsonVal* et = kw->find("enable_thinking")) {
                enable_thinking = et->as_bool(true);
            }
        }
    }

    const std::string prompt_str = format_chatml_prompt(messages, true, enable_thinking);
    const std::vector<int32_t> prompt_ids = tok.encode(prompt_str);
    const int32_t eos_id = model.config().eos_token_id;
    const int32_t im_end_id = tok.lookup_special("<|im_end|>");

    const auto t_req_start = std::chrono::steady_clock::now();
    printf("[%s] [Req] stream=%d prompt_tok=%zu max_tok=%d temp=%.2f think=%d\n",
           format_hms_now().c_str(), stream ? 1 : 0, prompt_ids.size(),
           max_tokens, static_cast<double>(temp), enable_thinking ? 1 : 0);
    fflush(stdout);

    model.reset_state();
    model.reset_telemetry();
    std::vector<float> logits;
    const auto t_prefill_start = std::chrono::steady_clock::now();
    if (!model.forward_tokens(prompt_ids.data(), prompt_ids.size(), logits)) {
        fprintf(stderr, "[%s] [Err] Model prefill failed (prompt_tok=%zu)\n",
                format_hms_now().c_str(), prompt_ids.size());
        fflush(stderr);
        send_http_json(client_fd, 500, "Internal Server Error",
                       "{\"error\":{\"message\":\"Model prefill failed\"}}");
        return;
    }
    const double wall_prefill_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_prefill_start).count();

    const auto now_sec = std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    const std::string comp_id = "chatcmpl-q4e-" + std::to_string(now_sec);
    std::mt19937 rng(static_cast<uint32_t>(now_sec ^ 0x5A17u));
    Utf8StreamBuffer utf8_buf;
    std::string full_text;
    std::string finish_reason = "length";
    size_t comp_tokens = 0;
    bool first_tok_recorded = false;
    double ttft_ms = 0.0;
    auto mark_first_token = [&]() {
        if (!first_tok_recorded) {
            first_tok_recorded = true;
            ttft_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_req_start).count();
        }
    };
    auto log_done = [&](double prefill_ms, double decode_ms, double total_ms,
                        double prefill_tps, double decode_tps,
                        double hit_pct, uint64_t cache_hits, uint64_t cache_acquires) {
        printf("[%s] [Done] finish=%s in=%zu out=%zu total=%zu | "
               "ttft=%.0fms prefill=%.0fms(%.2f tok/s) decode=%.0fms(%.2f tok/s) total=%.0fms | "
               "cache=%.1f%%(%llu/%llu) | backend=%s\n",
               format_hms_now().c_str(), finish_reason.c_str(),
               prompt_ids.size(), comp_tokens, prompt_ids.size() + comp_tokens,
               ttft_ms, prefill_ms, prefill_tps, decode_ms, decode_tps, total_ms,
               hit_pct,
               static_cast<unsigned long long>(cache_hits),
               static_cast<unsigned long long>(cache_acquires),
               model.backend_name());
        fflush(stdout);
    };

    if (stream) {
        if (!send_sse_headers(client_fd)) return;
        {
            std::ostringstream chunk0;
            chunk0 << "data: {\"id\":\"" << comp_id << "\",\"object\":\"chat.completion.chunk\","
                   << "\"created\":" << now_sec << ",\"model\":\"" << json_escape(cfg.model_id) << "\","
                   << "\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n";
            if (!send_str(client_fd, chunk0.str())) return;
        }
        auto emit_piece = [&](const std::string& piece) -> bool {
            if (piece.empty()) return true;
            std::ostringstream chunk;
            chunk << "data: {\"id\":\"" << comp_id << "\",\"object\":\"chat.completion.chunk\","
                  << "\"created\":" << now_sec << ",\"model\":\"" << json_escape(cfg.model_id) << "\","
                  << "\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" << json_escape(piece)
                  << "\"},\"finish_reason\":null}]}\n\n";
            return send_str(client_fd, chunk.str());
        };

        bool stop_now = false;
        bool client_aborted = false;
        const size_t vocab = model.config().vocab_size;
        auto argmax_row = [&](const std::vector<float>& all, size_t row) {
            const float* r = all.data() + row * vocab;
            size_t best = 0;
            float bv = r[0];
            for (size_t i = 1; i < vocab; ++i) {
                if (r[i] > bv) { bv = r[i]; best = i; }
            }
            return static_cast<int32_t>(best);
        };

        int step = 0;
        while (step < max_tokens && !stop_now) {
            const int32_t next_id = sample_logits(logits, temp, top_p, top_k, rng);
            if (is_stop_token(next_id, eos_id, im_end_id)) {
                finish_reason = "stop";
                break;
            }
            // Phase 9: native MTP drafting is greedy-only; temp>0 falls back to plain decode.
            if (model.mtp_active() && temp == 0.0f && max_tokens - step > 1) {
                std::vector<int32_t> drafts;
                if (model.mtp_draft(next_id, drafts) && !drafts.empty()) {
                    std::vector<int32_t> batch;
                    batch.reserve(drafts.size() + 1);
                    batch.push_back(next_id);
                    batch.insert(batch.end(), drafts.begin(), drafts.end());
                    std::vector<float> all;
                    if (!model.forward_tokens_verify(batch.data(), batch.size(), all)) {
                        finish_reason = "error";
                        break;
                    }
                    size_t accept = 0;
                    for (size_t i = 0; i < drafts.size(); ++i) {
                        if (argmax_row(all, i) == batch[i + 1]) ++accept;
                        else break;
                    }
                    const size_t keep = accept + 1;
                    model.rollback_verify(keep);
                    for (size_t i = 0; i < keep && step < max_tokens; ++i) {
                        if (is_stop_token(batch[i], eos_id, im_end_id)) {
                            finish_reason = "stop";
                            stop_now = true;
                            break;
                        }
                        ++step;
                        ++comp_tokens;
                        mark_first_token();
                        if (!emit_piece(utf8_buf.push(tok.decode_token(batch[i])))) {
                            finish_reason = "abort";
                            client_aborted = true;
                            stop_now = true;
                            break;
                        }
                    }
                    if (!stop_now) {
                        logits.assign(all.begin() + static_cast<ptrdiff_t>((keep - 1) * vocab),
                                      all.begin() + static_cast<ptrdiff_t>(keep * vocab));
                    }
                    continue;
                }
            }
            ++step;
            ++comp_tokens;
            mark_first_token();
            if (!emit_piece(utf8_buf.push(tok.decode_token(next_id)))) {
                finish_reason = "abort";
                client_aborted = true;
                break;
            }
            if (!model.forward_tokens(&next_id, 1, logits)) {
                finish_reason = "error";
                break;
            }
        }
        if (!client_aborted) {
            const std::string rem = utf8_buf.flush();
            if (!rem.empty()) {
                std::ostringstream chunk;
                chunk << "data: {\"id\":\"" << comp_id << "\",\"object\":\"chat.completion.chunk\","
                      << "\"created\":" << now_sec << ",\"model\":\"" << json_escape(cfg.model_id) << "\","
                      << "\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" << json_escape(rem) << "\"},\"finish_reason\":null}]}\n\n";
                if (!send_str(client_fd, chunk.str())) {
                    finish_reason = "abort";
                    client_aborted = true;
                }
            }
        }
        const double total_ms_s =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_req_start).count();
        if (!first_tok_recorded) ttft_ms = total_ms_s;
        const auto tel_s = model.get_telemetry();
        const double prefill_ms_s = tel_s.prefill_ms > 0.0 ? tel_s.prefill_ms : wall_prefill_ms;
        const double decode_ms_s = tel_s.decode_ms > 0.0
            ? tel_s.decode_ms : std::max(0.0, total_ms_s - prefill_ms_s);
        const size_t pf_tok_s = tel_s.prefill_tokens > 0 ? tel_s.prefill_tokens : prompt_ids.size();
        const size_t dc_tok_s = tel_s.decode_tokens > 0 ? tel_s.decode_tokens : comp_tokens;
        const double prefill_tps_s = prefill_ms_s > 0.0 ? (1000.0 * pf_tok_s / prefill_ms_s) : 0.0;
        const double decode_tps_s = decode_ms_s > 0.0 ? (1000.0 * dc_tok_s / decode_ms_s) : 0.0;
        const double hit_pct_s = tel_s.experts.total_acquires > 0
            ? (100.0 * tel_s.experts.cache_hits / tel_s.experts.total_acquires) : 0.0;

        log_done(prefill_ms_s, decode_ms_s, total_ms_s, prefill_tps_s, decode_tps_s,
                 hit_pct_s, tel_s.experts.cache_hits, tel_s.experts.total_acquires);

        if (!client_aborted) {
            const std::string stats_json = build_q4elite_stats_json(
                ttft_ms, prefill_ms_s, decode_ms_s, total_ms_s,
                prefill_tps_s, decode_tps_s, prompt_ids.size(), comp_tokens,
                finish_reason, hit_pct_s, tel_s.experts.cache_hits,
                tel_s.experts.total_acquires, model.backend_name());
            std::ostringstream done_chunk;
            done_chunk << "data: {\"id\":\"" << comp_id << "\",\"object\":\"chat.completion.chunk\","
                       << "\"created\":" << now_sec << ",\"model\":\"" << json_escape(cfg.model_id) << "\","
                       << "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" << finish_reason << "\"}],"
                       << "\"usage\":{\"prompt_tokens\":" << prompt_ids.size()
                       << ",\"completion_tokens\":" << comp_tokens
                       << ",\"total_tokens\":" << (prompt_ids.size() + comp_tokens) << "},"
                       << "\"q4elite_stats\":" << stats_json << "}\n\n"
                       << "data: [DONE]\n\n";
            send_str(client_fd, done_chunk.str());
        }
        return;
    }

    for (int step = 0; step < max_tokens; ++step) {
        const int32_t next_id = sample_logits(logits, temp, top_p, top_k, rng);
        if (is_stop_token(next_id, eos_id, im_end_id)) {
            finish_reason = "stop";
            break;
        }
        comp_tokens++;
        mark_first_token();
        full_text += utf8_buf.push(tok.decode_token(next_id));
        if (!model.forward_tokens(&next_id, 1, logits)) {
            finish_reason = "error";
            break;
        }
    }
    full_text += utf8_buf.flush();

    const double total_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_req_start).count();
    if (!first_tok_recorded) ttft_ms = total_ms;
    const auto tel = model.get_telemetry();
    const double prefill_ms = tel.prefill_ms > 0.0 ? tel.prefill_ms : wall_prefill_ms;
    const double decode_ms = tel.decode_ms > 0.0
        ? tel.decode_ms : std::max(0.0, total_ms - prefill_ms);
    const size_t pf_tok = tel.prefill_tokens > 0 ? tel.prefill_tokens : prompt_ids.size();
    const size_t dc_tok = tel.decode_tokens > 0 ? tel.decode_tokens : comp_tokens;
    const double prefill_tps = prefill_ms > 0.0 ? (1000.0 * pf_tok / prefill_ms) : 0.0;
    const double decode_tps  = decode_ms  > 0.0 ? (1000.0 * dc_tok / decode_ms)  : 0.0;
    const double hit_pct = tel.experts.total_acquires > 0
        ? (100.0 * tel.experts.cache_hits / tel.experts.total_acquires) : 0.0;

    log_done(prefill_ms, decode_ms, total_ms, prefill_tps, decode_tps,
             hit_pct, tel.experts.cache_hits, tel.experts.total_acquires);

    const std::string stats_json = build_q4elite_stats_json(
        ttft_ms, prefill_ms, decode_ms, total_ms,
        prefill_tps, decode_tps, prompt_ids.size(), comp_tokens,
        finish_reason, hit_pct, tel.experts.cache_hits,
        tel.experts.total_acquires, model.backend_name());

    std::ostringstream resp;
    resp << "{\"id\":\"" << comp_id << "\",\"object\":\"chat.completion\","
         << "\"created\":" << now_sec << ",\"model\":\"" << json_escape(cfg.model_id) << "\","
         << "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\""
         << json_escape(full_text) << "\"},\"finish_reason\":\"" << finish_reason << "\"}],"
         << "\"usage\":{\"prompt_tokens\":" << prompt_ids.size()
         << ",\"completion_tokens\":" << comp_tokens
         << ",\"total_tokens\":" << (prompt_ids.size() + comp_tokens) << "},"
         << "\"q4elite_stats\":" << stats_json << "}";
    send_http_json(client_fd, 200, "OK", resp.str());
}

std::atomic<bool> g_stop_requested{false};
std::atomic<int> g_listen_fd{-1};

} // namespace

void request_http_server_stop() {
    g_stop_requested.store(true);
    int fd = g_listen_fd.exchange(-1);
    if (fd >= 0) {
        shutdown(fd, SHUT_RDWR);
        close(fd);
    }
}

int run_openai_http_server(Qwen4Model& model, const TiktokenBpe& tok, const HttpServerConfig& cfg) {
    std::signal(SIGPIPE, SIG_IGN);
    g_stop_requested.store(false);

    int srv_fd = socket(AF_INET, SOCK_STREAM, 0);
    if (srv_fd < 0) {
        fprintf(stderr, "HTTP socket() failed: %s\n", std::strerror(errno));
        return 1;
    }
    int yes = 1;
    setsockopt(srv_fd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(cfg.port));
    if (inet_pton(AF_INET, cfg.host.c_str(), &addr.sin_addr) != 1) {
        fprintf(stderr, "Invalid bind IP '%s'\n", cfg.host.c_str());
        close(srv_fd);
        return 1;
    }
    if (bind(srv_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        fprintf(stderr, "HTTP bind(%s:%d) failed: %s\n", cfg.host.c_str(), cfg.port, std::strerror(errno));
        close(srv_fd);
        return 1;
    }
    if (listen(srv_fd, 8) != 0) {
        fprintf(stderr, "HTTP listen() failed: %s\n", std::strerror(errno));
        close(srv_fd);
        return 1;
    }

    g_listen_fd.store(srv_fd);
    printf("q4elite OpenAI server listening on http://%s:%d (backend=%s)\n",
           cfg.host.c_str(), cfg.port, model.backend_name());
    printf("  Endpoints: GET /health | GET /v1/models | POST /v1/chat/completions\n");
    fflush(stdout);

    while (!g_stop_requested.load()) {
        sockaddr_in cli{};
        socklen_t clilen = sizeof(cli);
        int cli_fd = accept(srv_fd, reinterpret_cast<sockaddr*>(&cli), &clilen);
        if (cli_fd < 0) {
            if (g_stop_requested.load()) break;
            if (errno == EINTR) continue;
            break;
        }
        HttpRequest req = read_http_request(cli_fd);
        if (req.valid) {
            if (req.method == "OPTIONS") {
                send_str(cli_fd,
                         "HTTP/1.1 204 No Content\r\n"
                         "Access-Control-Allow-Origin: *\r\n"
                         "Access-Control-Allow-Headers: *\r\n"
                         "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                         "Connection: close\r\n\r\n");
            } else if (req.method == "GET" && req.path == "/health") {
                long avail_mb = -1;
                long total_mb = -1;
                read_meminfo_mb_http(avail_mb, total_mb);
                const char* bname = model.backend_name();
                std::ostringstream hb;
                hb << "{\"status\":\"ok\",\"backend\":\"" << json_escape(bname)
                   << "\",\"npu_active\":" << (backend_uses_npu(bname) ? "true" : "false")
                   << ",\"mtp_active\":" << (model.mtp_active() ? "true" : "false")
                   << ",\"mtp_drafts\":" << model.mtp_draft_limit()
                   << ",\"avail_ram_mb\":" << avail_mb
                   << ",\"total_ram_mb\":" << total_mb
                   << ",\"model\":\"" << json_escape(cfg.model_id) << "\"}";
                send_http_json(cli_fd, 200, "OK", hb.str());
            } else if (req.method == "GET" && req.path == "/v1/models") {
                std::string b = "{\"object\":\"list\",\"data\":[{\"id\":\"" +
                                json_escape(cfg.model_id) +
                                "\",\"object\":\"model\",\"owned_by\":\"q4elite\"}]}";
                send_http_json(cli_fd, 200, "OK", b);
            } else if (req.method == "POST" && req.path == "/v1/chat/completions") {
                handle_chat_completions(cli_fd, model, tok, cfg, req.body);
            } else {
                send_http_json(cli_fd, 404, "Not Found", "{\"error\":{\"message\":\"Not found\"}}");
            }
        }
        close(cli_fd);
    }

    int rem_fd = g_listen_fd.exchange(-1);
    if (rem_fd >= 0) {
        close(rem_fd);
    }
    return 0;
}

} // namespace q4e
