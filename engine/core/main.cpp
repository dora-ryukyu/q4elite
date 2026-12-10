#include "generation.h"
#include "http_server.h"
#include "qwen4_model.h"
#include "tiktoken_bpe.h"
#include "../npu_htp_v79/htp_backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::vector<int32_t> parse_csv_tokens(const std::string& csv) {
    std::vector<int32_t> out;
    std::stringstream ss(csv);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(static_cast<int32_t>(std::stol(item)));
    }
    return out;
}

q4e::BackendMode parse_backend(const std::string& s) {
    if (s == "npu") return q4e::BackendMode::NPU;
    if (s == "hybrid") return q4e::BackendMode::HYBRID;
    if (s == "cpu") return q4e::BackendMode::CPU;
    return q4e::BackendMode::AUTO;
}

void print_stage_profile(const char* label, const q4e::StageProfile& p) {
    printf("[Profile %s] hc=%.1f gdn_proj=%.1f gdn_state=%.1f qsa_proj=%.1f qsa_attn=%.1f "
           "router=%.1f shared=%.1f routed=%.1f lm_head=%.1f ms\n",
           label, p.hc_ms, p.gdn_proj_ms, p.gdn_state_ms, p.qsa_proj_ms, p.qsa_attn_ms,
           p.moe_router_ms, p.moe_shared_ms, p.moe_routed_ms, p.lm_head_ms);
}

void print_telemetry(const q4e::InferenceTelemetry& tel) {
    const double prefill_tps = tel.prefill_ms > 0.0 ? (1000.0 * tel.prefill_tokens / tel.prefill_ms) : 0.0;
    const double decode_tps  = tel.decode_ms  > 0.0 ? (1000.0 * tel.decode_tokens  / tel.decode_ms)  : 0.0;
    const double hit_pct = tel.experts.total_acquires > 0
        ? (100.0 * tel.experts.cache_hits / tel.experts.total_acquires) : 0.0;
    printf("[Stats] prefill=%zu tok (%.2f tok/s, %.1f ms) | decode=%zu tok (%.2f tok/s, %.1f ms)\n",
           tel.prefill_tokens, prefill_tps, tel.prefill_ms,
           tel.decode_tokens, decode_tps, tel.decode_ms);
    if (tel.prefill_tokens > 0) print_stage_profile("prefill", tel.prefill_prof);
    if (tel.decode_tokens > 0)  print_stage_profile("decode", tel.decode_prof);
    printf("[Cache] experts: acquires=%llu hit=%.1f%% prefetch_hits=%llu miss_q4=%llu miss_2b=%llu ssd=%.2f MB (wait=%.1f ms)\n",
           static_cast<unsigned long long>(tel.experts.total_acquires),
           hit_pct,
           static_cast<unsigned long long>(tel.experts.prefetch_hits),
           static_cast<unsigned long long>(tel.experts.misses_full_q4),
           static_cast<unsigned long long>(tel.experts.misses_hobbit_2b),
           static_cast<double>(tel.experts.ssd_bytes_read) / (1024.0 * 1024.0),
           tel.experts.ssd_wait_ms);
    const q4e::ExpertCacheTelemetry& ep = tel.experts_prefill;
    if (ep.total_acquires > 0 && tel.experts.total_acquires >= ep.total_acquires) {
        const double d_wait = tel.experts.ssd_wait_ms - ep.ssd_wait_ms;
        const uint64_t d_acq = tel.experts.total_acquires - ep.total_acquires;
        const double d_spec = tel.experts.speculative_wait_ms - ep.speculative_wait_ms;
        const uint64_t d_spec_n = tel.experts.speculative_wait_cnt - ep.speculative_wait_cnt;
        const double d_dem = tel.experts.demand_async_wait_ms - ep.demand_async_wait_ms;
        const uint64_t d_dem_n = tel.experts.demand_async_wait_cnt - ep.demand_async_wait_cnt;
        const double d_sync = tel.experts.sync_pread_wait_ms - ep.sync_pread_wait_ms;
        const uint64_t d_sync_n = tel.experts.sync_pread_cnt - ep.sync_pread_cnt;
        printf("[Cache decode] acquires=%llu wait=%.1f ms | spec=%.1f/%llu demand=%.1f/%llu sync=%.1f/%llu memcpy=%.1f ms\n",
               static_cast<unsigned long long>(d_acq), d_wait,
               d_spec, static_cast<unsigned long long>(d_spec_n),
               d_dem, static_cast<unsigned long long>(d_dem_n),
               d_sync, static_cast<unsigned long long>(d_sync_n),
               tel.experts.promote_memcpy_ms - ep.promote_memcpy_ms);
    }
    printf("[Engram] lookups=%llu lru_hits=%llu ssd_reads=%llu (%.2f MB, wait=%.2f ms)\n",
           static_cast<unsigned long long>(tel.engram.lookups),
           static_cast<unsigned long long>(tel.engram.lru_hits),
           static_cast<unsigned long long>(tel.engram.ssd_reads),
           static_cast<double>(tel.engram.ssd_bytes) / (1024.0 * 1024.0),
           tel.engram.wait_ms);
    if (tel.npu.active) {
        printf("[NPU] HTP v79 vtcm=%.1f MB hvx=%u va=%.1f MB exp_batches=%llu exp=%llu lm_head=%llu inv=%llu compute=%.1f ms\n",
               static_cast<double>(tel.npu.vtcm_bytes) / (1024.0 * 1024.0),
               tel.npu.hvx_threads,
               static_cast<double>(tel.npu.mapped_va_bytes) / (1024.0 * 1024.0),
               static_cast<unsigned long long>(tel.npu.expert_batches),
               static_cast<unsigned long long>(tel.npu.expert_calls),
               static_cast<unsigned long long>(tel.npu.lm_head_calls),
               static_cast<unsigned long long>(tel.npu.cache_invalidates),
               tel.npu.compute_ms);
    }
}

void print_usage(const char* argv0) {
    printf("Usage: %s --model-dir <dir> [options]\n"
           "  --prompt <text>         Input text prompt\n"
           "  --tokens <id,id,...>    Raw comma-separated token IDs (bypass tokenizer)\n"
           "  --max-tokens <N>        Tokens to generate (default 64, 0=prefill only)\n"
           "  --temp <float>          Sampling temperature (0=greedy, default 0.0)\n"
           "  --top-p <float>         Nucleus top-p (default 0.95)\n"
           "  --top-k <N>             Top-k candidates before top-p (default 20, 0=disabled)\n"
           "  --threads <N>           Oryon CPU compute threads (default 4)\n"
           "  --io-threads <N>        UFS O_DIRECT I/O threads (default 4)\n"
           "  --expert-cache-mb <MB>  S3-FIFO RAM expert cache budget (default 4096)\n"
           "  --engram-cache-mb <MB>  Engram row RAM LRU cache (default 128)\n"
           "  --dsp-va-mb <MB>        CDSP FastRPC VA budget for NPU (default 2048)\n"
           "  --hobbit-thresh <float> HOBBIT 2-bit miss threshold (0=disabled, default 0.08)\n"
           "  --no-lookahead          Disable Layer L+1 speculative expert prefetch\n"
           "  --backend <mode>        auto|npu|hybrid|cpu (default auto)\n"
           "  --backbone-file <name>  Dense trunk file inside --model-dir (default qwen4_backbone.q4e)\n"
           "  --chat                  Interactive Termux REPL preserving KV/GDN state\n"
           "  --serve <port>          Run OpenAI-compatible HTTP server on port\n"
           "  --host <ip>             HTTP bind IP (default 127.0.0.1)\n"
           "  --dump-logits <path>    Write raw float32 logits after each step to file\n"
           "  --speculative-ngram <K> Enable N-gram self-speculation (0=off, try 3)\n"
           "  --speculative-min-match <N> Minimum suffix match length (default 3)\n"
           "  --speculative-mtp <K>   Native MTP self-speculation, K drafts per verify (0=off, try 3)\n"
           "  --mtp-file <name>       MTP weights inside --model-dir (default qwen4_mtp.q4e)\n"
           "  --test-tokenizer <text> Test Tiktoken BPE encode/decode and exit\n"
           "  --test-npu              Run Hexagon HTP v79 FastRPC self-test and exit\n",
           argv0);
}

int run_interactive_chat(q4e::Qwen4Model& model,
                         const q4e::TiktokenBpe& tok,
                         int max_tokens,
                         float temp,
                         float top_p,
                         int top_k) {
    printf("q4elite interactive chat (backend=%s). Commands: /reset, /stats, /exit\n",
           model.backend_name());
    fflush(stdout);

    const int32_t eos_id = model.config().eos_token_id;
    const int32_t im_end_id = tok.lookup_special("<|im_end|>");
    std::mt19937 rng(42);
    bool first_turn = true;
    bool ended_with_im_end = true;
    std::string line;

    while (true) {
        printf("\nYou> ");
        fflush(stdout);
        if (!std::getline(std::cin, line)) break;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        if (line == "/exit" || line == "/quit") break;
        if (line == "/reset") {
            model.reset_state();
            model.reset_telemetry();
            first_turn = true;
            ended_with_im_end = true;
            printf("[state reset]\n");
            continue;
        }
        if (line == "/stats") {
            print_telemetry(model.get_telemetry());
            continue;
        }

        std::string chunk;
        if (first_turn) {
            chunk = "<|im_start|>user\n" + line + "<|im_end|>\n<|im_start|>assistant\n";
            first_turn = false;
        } else {
            chunk = (ended_with_im_end ? "\n" : "<|im_end|>\n") +
                    std::string("<|im_start|>user\n") + line + "<|im_end|>\n<|im_start|>assistant\n";
        }

        std::vector<int32_t> ids = tok.encode(chunk);
        std::vector<float> logits;
        if (!model.forward_tokens(ids.data(), ids.size(), logits)) {
            fprintf(stderr, "Chat prefill failed\n");
            return 1;
        }

        printf("Assistant> ");
        fflush(stdout);
        q4e::Utf8StreamBuffer ubuf;
        ended_with_im_end = false;
        const int gen_lim = (max_tokens > 0) ? max_tokens : 512;
        for (int step = 0; step < gen_lim; ++step) {
            const int32_t next_id = q4e::sample_logits(logits, temp, top_p, top_k, rng);
            if (q4e::is_stop_token(next_id, eos_id, im_end_id)) {
                ended_with_im_end = (next_id == im_end_id);
                // Feed stop token once so model state advances coherently into next turn
                if (ended_with_im_end) {
                    model.forward_tokens(&next_id, 1, logits);
                }
                break;
            }
            const std::string ready = ubuf.push(tok.decode_token(next_id));
            if (!ready.empty()) {
                fwrite(ready.data(), 1, ready.size(), stdout);
                fflush(stdout);
            }
            if (!model.forward_tokens(&next_id, 1, logits)) break;
        }
        const std::string rem = ubuf.flush();
        if (!rem.empty()) {
            fwrite(rem.data(), 1, rem.size(), stdout);
        }
        printf("\n");
        fflush(stdout);
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    std::string model_dir;
    std::string prompt;
    std::string tokens_csv;
    std::string dump_logits_path;
    std::string test_tok_text;
    std::string host = "127.0.0.1";
    int serve_port = -1;
    bool chat_mode = false;
    bool test_npu = false;
    int spec_ngram = 0;
    int spec_min_match = 3;
    int max_tokens = 64;
    float temp = 0.0f;
    float top_p = 0.95f;
    int top_k = 20;
    q4e::RuntimeOptions opts;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model-dir" && i + 1 < argc) model_dir = argv[++i];
        else if (a == "--prompt" && i + 1 < argc) prompt = argv[++i];
        else if (a == "--tokens" && i + 1 < argc) tokens_csv = argv[++i];
        else if (a == "--max-tokens" && i + 1 < argc) max_tokens = std::stoi(argv[++i]);
        else if (a == "--temp" && i + 1 < argc) temp = std::stof(argv[++i]);
        else if (a == "--top-p" && i + 1 < argc) top_p = std::stof(argv[++i]);
        else if (a == "--top-k" && i + 1 < argc) top_k = std::stoi(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) opts.threads = std::stoi(argv[++i]);
        else if (a == "--io-threads" && i + 1 < argc) opts.io_threads = std::stoi(argv[++i]);
        else if (a == "--expert-cache-mb" && i + 1 < argc) opts.expert_cache_mb = std::stoul(argv[++i]);
        else if (a == "--engram-cache-mb" && i + 1 < argc) opts.engram_cache_mb = std::stoul(argv[++i]);
        else if (a == "--dsp-va-mb" && i + 1 < argc) opts.dsp_va_budget_mb = std::stoul(argv[++i]);
        else if (a == "--hobbit-thresh" && i + 1 < argc) opts.hobbit_thresh = std::stof(argv[++i]);
        else if (a == "--no-lookahead") opts.lookahead_prefetch = false;
        else if (a == "--backend" && i + 1 < argc) opts.backend = parse_backend(argv[++i]);
        else if (a == "--backbone-file" && i + 1 < argc) opts.backbone_file = argv[++i];
        else if (a == "--chat") chat_mode = true;
        else if (a == "--serve" && i + 1 < argc) serve_port = std::stoi(argv[++i]);
        else if (a == "--host" && i + 1 < argc) host = argv[++i];
        else if (a == "--dump-logits" && i + 1 < argc) dump_logits_path = argv[++i];
        else if (a == "--speculative-ngram" && i + 1 < argc) spec_ngram = std::stoi(argv[++i]);
        else if (a == "--speculative-min-match" && i + 1 < argc) spec_min_match = std::stoi(argv[++i]);
        else if (a == "--speculative-mtp" && i + 1 < argc) opts.mtp_drafts = std::stoi(argv[++i]);
        else if (a == "--mtp-file" && i + 1 < argc) opts.mtp_file = argv[++i];
        else if (a == "--test-tokenizer" && i + 1 < argc) test_tok_text = argv[++i];
        else if (a == "--test-npu") test_npu = true;
        else if (a == "--help" || a == "-h") { print_usage(argv[0]); return 0; }
        else {
            fprintf(stderr, "Unknown argument: %s\n", a.c_str());
            print_usage(argv[0]);
            return 1;
        }
    }

    if (test_npu) {
        q4e::ThreadPool pool(opts.threads);
        return q4e::HtpBackend::run_full_parity_test(pool, opts.dsp_va_budget_mb) ? 0 : 2;
    }

    if (model_dir.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    if (opts.mtp_drafts < 0) opts.mtp_drafts = 0;
    if (opts.mtp_drafts > 0 && opts.mtp_file.empty()) opts.mtp_file = "qwen4_mtp.q4e";

    if (!test_tok_text.empty()) {
        q4e::TiktokenBpe tok;
        if (!tok.load(model_dir + "/tiktoken.model", model_dir + "/tokenizer_config.json")) {
            fprintf(stderr, "Failed to load tiktoken.model from %s\n", model_dir.c_str());
            return 1;
        }
        auto ids = tok.encode(test_tok_text);
        std::string rt = tok.decode(ids);
        printf("Vocab=%zu | Encoded %zu tokens:", tok.vocab_size(), ids.size());
        for (int32_t id : ids) printf(" %d", id);
        printf("\nRoundtrip match=%s | text=%s\n", (rt == test_tok_text) ? "YES" : "NO", rt.c_str());
        return (rt == test_tok_text) ? 0 : 2;
    }

    q4e::Qwen4Model model;
    if (!model.load(model_dir, opts)) {
        fprintf(stderr, "Failed to load Qwen4 .q4e model from %s\n", model_dir.c_str());
        return 1;
    }

    // Phase 6 Step 1C: exactness gate for the verification-state rollback.
    if (std::getenv("Q4E_TEST_ROLLBACK") != nullptr) {
        q4e::TiktokenBpe tok_r;
        if (!tok_r.load(model_dir + "/tiktoken.model", model_dir + "/tokenizer_config.json")) {
            fprintf(stderr, "rollback test: tokenizer load failed\n");
            return 1;
        }
        std::string p = prompt.empty() ? std::string("Hello") : prompt;
        std::vector<int32_t> ids = tok_r.encode(p);
        std::vector<float> lg;
        if (!model.forward_tokens(ids.data(), ids.size(), lg)) return 1;
        const size_t V = model.config().vocab_size;
        auto argmax_vec = [](const std::vector<float>& v) {
            size_t best = 0;
            float bv = v[0];
            for (size_t i = 1; i < v.size(); ++i) {
                if (v[i] > bv) { bv = v[i]; best = i; }
            }
            return best;
        };
        for (int i = 0; i < 16; ++i) {
            const int32_t nid = static_cast<int32_t>(argmax_vec(lg));
            ids.push_back(nid);
            if (!model.forward_tokens(&nid, 1, lg)) break;
        }
        std::vector<int32_t> T(ids.end() - 4, ids.end());
        std::vector<float> all;
        if (!model.forward_tokens_verify(T.data(), T.size(), all)) {
            fprintf(stderr, "[RollbackTest] initial verify failed\n");
            return 1;
        }
        model.rollback_verify(0);  // back to the pre-verify state
        std::vector<float> base;
        for (int i = 0; i < 4; ++i) {
            if (!model.forward_tokens(&T[i], 1, base)) return 1;
        }
        {
            // k = 4: full batch forward without any rollback (isolates batch-vs-sequential
            // kernel differences from rollback bugs).
            model.rollback_verify(0);
            std::vector<float> all4;
            if (!model.forward_tokens_verify(T.data(), T.size(), all4)) return 1;
            std::vector<float> row3(all4.end() - static_cast<ptrdiff_t>(V), all4.end());
            model.rollback_verify(0);
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (size_t i = 0; i < row3.size(); ++i) {
                dot += static_cast<double>(base[i]) * row3[i];
                na += static_cast<double>(base[i]) * base[i];
                nb += static_cast<double>(row3[i]) * row3[i];
            }
            const double cos = (na > 0.0 && nb > 0.0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 0.0;
            printf("[RollbackTest] batch_only(no rollback) cos=%.7f argmax_base=%zu argmax_batch=%zu\n",
                   cos, argmax_vec(base), argmax_vec(row3));
        }
        for (int k = 1; k <= 3; ++k) {
            model.rollback_verify(0);
            std::vector<float> all_k;
            if (!model.forward_tokens_verify(T.data(), T.size(), all_k)) return 1;
            model.rollback_verify(static_cast<size_t>(k));
            std::vector<float> lg_k;
            for (int i = k; i < 4; ++i) {
                if (!model.forward_tokens(&T[i], 1, lg_k)) return 1;
            }
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (size_t i = 0; i < lg_k.size(); ++i) {
                dot += static_cast<double>(base[i]) * lg_k[i];
                na += static_cast<double>(base[i]) * base[i];
                nb += static_cast<double>(lg_k[i]) * lg_k[i];
            }
            const double cos = (na > 0.0 && nb > 0.0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 0.0;
            printf("[RollbackTest] k=%d cos=%.7f argmax_base=%zu argmax_test=%zu\n",
                   k, cos, argmax_vec(base), argmax_vec(lg_k));
        }
        (void)V;
        return 0;
    }

    // Warm-cache verification-cost bench (Phase 6 Step 0b): runs a normal 32-token
    // decode first so the S3-FIFO cache and the mmap'ed backbone are hot, then times a
    // single M-token batched forward (the shape a speculative verifier would use).
    if (const char* bench_env = std::getenv("Q4E_BENCH_VERIFY_M")) {
        const int M = std::max(1, std::atoi(bench_env));
        q4e::TiktokenBpe tok_b;
        if (!tok_b.load(model_dir + "/tiktoken.model", model_dir + "/tokenizer_config.json")) {
            fprintf(stderr, "bench: failed to load tokenizer\n");
            return 1;
        }
        std::string p = prompt.empty() ? std::string("Hello") : prompt;
        std::vector<int32_t> ids = tok_b.encode(p);
        std::vector<float> logits;
        if (!model.forward_tokens(ids.data(), ids.size(), logits)) return 1;
        for (int i = 0; i < 32; ++i) {
            int32_t best = 0;
            float bv = logits[0];
            for (size_t v = 1; v < logits.size(); ++v) {
                if (logits[v] > bv) { bv = logits[v]; best = static_cast<int32_t>(v); }
            }
            ids.push_back(best);
            if (!model.forward_tokens(&best, 1, logits)) break;
        }
        model.reset_telemetry();
        std::vector<int32_t> seq(ids.end() - M, ids.end());
        const auto tb0 = std::chrono::steady_clock::now();
        const bool ok = model.forward_tokens(seq.data(), seq.size(), logits);
        const double total_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - tb0).count();
        const double lm_ms = (M > 1) ? model.bench_lm_head_rows_ms(static_cast<size_t>(M)) : 0.0;
        const auto tel = model.get_telemetry();
        const auto& e = tel.experts;
        printf("[VerifyBench] M=%d ok=%d ctx=%zu total_ms=%.1f lm_head_M_ms=%.1f net_ms=%.1f "
               "| acquires=%llu hit=%llu miss_q4=%llu miss_2b=%llu wait_ms=%.1f "
               "| routed_ms=%.1f gdn_ms=%.1f shared_ms=%.1f\n",
               M, ok ? 1 : 0, ids.size(), total_ms, lm_ms, total_ms + lm_ms,
               static_cast<unsigned long long>(e.total_acquires),
               static_cast<unsigned long long>(e.cache_hits),
               static_cast<unsigned long long>(e.misses_full_q4),
               static_cast<unsigned long long>(e.misses_hobbit_2b),
               e.ssd_wait_ms, tel.prefill_prof.moe_routed_ms,
               tel.prefill_prof.gdn_proj_ms, tel.prefill_prof.moe_shared_ms);
        return 0;
    }

    // Phase 9: time the real verification path (every row's head mixer + lm_head) so the
    // MTP cost model uses T(M) from forward_tokens_verify, not the normal forward bench.
    if (const char* bench_v = std::getenv("Q4E_BENCH_VERIFY_MTP")) {
        const int M = std::max(2, std::atoi(bench_v));
        q4e::TiktokenBpe tok_v;
        if (!tok_v.load(model_dir + "/tiktoken.model", model_dir + "/tokenizer_config.json")) {
            fprintf(stderr, "verify-mtp bench: tokenizer load failed\n");
            return 1;
        }
        std::string p = prompt.empty() ? std::string("Hello") : prompt;
        std::vector<int32_t> ids = tok_v.encode(p);
        std::vector<float> lg;
        if (!model.forward_tokens(ids.data(), ids.size(), lg)) return 1;
        for (int i = 0; i < 32; ++i) {
            int32_t best = 0;
            float bv = lg[0];
            for (size_t v = 1; v < lg.size(); ++v) {
                if (lg[v] > bv) { bv = lg[v]; best = static_cast<int32_t>(v); }
            }
            ids.push_back(best);
            if (!model.forward_tokens(&best, 1, lg)) break;
        }
        const auto tel0 = model.get_telemetry();
        const double decode_per_tok = tel0.decode_tokens
            ? tel0.decode_ms / static_cast<double>(tel0.decode_tokens) : 0.0;
        std::vector<int32_t> seq(ids.end() - M, ids.end());
        model.reset_telemetry();
        std::vector<float> all;
        const auto tv0 = std::chrono::steady_clock::now();
        const bool ok = model.forward_tokens_verify(seq.data(), seq.size(), all);
        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - tv0).count();
        model.rollback_verify(0);
        printf("[VerifyMTP] M=%d ok=%d ms=%.1f per_row=%.1f T_M=%.3f decode_ms_per_tok=%.1f "
               "lm_head_M_ms=%.1f mtp=%d\n",
               M, ok ? 1 : 0, ms, ms / static_cast<double>(M),
               decode_per_tok > 0.0 ? ms / decode_per_tok : 0.0, decode_per_tok,
               model.bench_lm_head_rows_ms(static_cast<size_t>(M)), model.mtp_active() ? 1 : 0);
        print_stage_profile("verify", model.get_telemetry().decode_prof);
        return 0;
    }

    if (chat_mode || serve_port > 0) {
        q4e::TiktokenBpe tok;
        if (!tok.load(model_dir + "/tiktoken.model", model_dir + "/tokenizer_config.json")) {
            fprintf(stderr, "Failed to load tiktoken.model for chat/server mode\n");
            return 1;
        }
        if (serve_port > 0) {
            q4e::HttpServerConfig sc;
            sc.host = host;
            sc.port = serve_port;
            return q4e::run_openai_http_server(model, tok, sc);
        }
        return run_interactive_chat(model, tok, max_tokens, temp, top_p, top_k);
    }

    std::vector<int32_t> prompt_ids;
    q4e::TiktokenBpe tok;
    bool has_tok = false;
    if (!tokens_csv.empty()) {
        prompt_ids = parse_csv_tokens(tokens_csv);
    } else {
        if (!tok.load(model_dir + "/tiktoken.model", model_dir + "/tokenizer_config.json")) {
            fprintf(stderr, "Failed to load tiktoken.model (or pass --tokens)\n");
            return 1;
        }
        has_tok = true;
        if (prompt.empty()) prompt = "Hello";
        prompt_ids = tok.encode(prompt);
    }

    std::ofstream dump_fs;
    if (!dump_logits_path.empty()) {
        dump_fs.open(dump_logits_path, std::ios::binary | std::ios::trunc);
    }

    std::vector<float> logits;
    if (!model.forward_tokens(prompt_ids.data(), prompt_ids.size(), logits)) {
        fprintf(stderr, "Prefill failed\n");
        return 1;
    }
    if (dump_fs.is_open()) {
        dump_fs.write(reinterpret_cast<const char*>(logits.data()),
                      static_cast<std::streamsize>(logits.size() * sizeof(float)));
    }

    std::mt19937 rng(42);
    const int32_t eos_id = model.config().eos_token_id;
    const int32_t im_end_id = has_tok ? tok.lookup_special("<|im_end|>") : -1;
    q4e::Utf8StreamBuffer ubuf;
    std::vector<int32_t> history = prompt_ids;
    int emitted = 0;
    bool stopped = false;
    const bool spec_enabled = (spec_ngram > 0 && temp == 0.0f);
    const bool spec_mtp = (opts.mtp_drafts > 0 && temp == 0.0f && model.mtp_active());
    size_t spec_calls = 0, spec_proposed = 0, spec_accepted = 0, spec_verify_tokens = 0;
    double spec_verify_ms = 0.0, spec_rollback_ms = 0.0;
    size_t mtp_calls = 0, mtp_proposed = 0, mtp_accepted = 0, mtp_kept = 0;
    size_t mtp_draft_fail = 0;
    double mtp_draft_ms = 0.0;
    if (spec_mtp) {
        printf("[MTP] speculative decode enabled: K=%d\n", opts.mtp_drafts);
    }
    auto emit_one = [&](int32_t t) -> bool {
        if (has_tok) {
            if (q4e::is_stop_token(t, eos_id, im_end_id)) return false;
            const std::string piece = ubuf.push(tok.decode_token(t));
            fwrite(piece.data(), 1, piece.size(), stdout);
            fflush(stdout);
        } else {
            printf(" %d", t);
            fflush(stdout);
            if (t == eos_id) return false;
        }
        history.push_back(t);
        return true;
    };
    (void)spec_enabled;
    while (!stopped && emitted < max_tokens) {
        const int32_t next_id = q4e::sample_logits(logits, temp, top_p, top_k, rng);
        if (spec_mtp && emitted < max_tokens) {
            // Native MTP drafter: the trained head proposes K tokens, the Q8 trunk
            // verifies them in one batched pass, then rollback_verify() truncates both
            // the trunk state and the MTP KV to the accepted prefix.
            std::vector<int32_t> drafts;
            const auto td0 = std::chrono::steady_clock::now();
            const bool drafted = model.mtp_draft(next_id, drafts);
            const double draft_this = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - td0).count();
            mtp_draft_ms += draft_this;
            if (!drafted || drafts.empty()) {
                ++mtp_draft_fail;
            } else {
                std::vector<int32_t> batch;
                batch.reserve(drafts.size() + 1);
                batch.push_back(next_id);
                batch.insert(batch.end(), drafts.begin(), drafts.end());
                const auto tv0 = std::chrono::steady_clock::now();
                std::vector<float> all;
                if (!model.forward_tokens_verify(batch.data(), batch.size(), all)) break;
                spec_verify_ms += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - tv0).count();
                ++mtp_calls;
                const size_t V = model.config().vocab_size;
                auto argmax_row = [&](size_t row) {
                    size_t best = 0;
                    float bv = all[row * V];
                    for (size_t i = 1; i < V; ++i) {
                        if (all[row * V + i] > bv) { bv = all[row * V + i]; best = i; }
                    }
                    return static_cast<int32_t>(best);
                };
                size_t accept = 0;
                for (size_t i = 0; i < drafts.size(); ++i) {
                    ++mtp_proposed;
                    if (argmax_row(i) == batch[i + 1]) {
                        ++accept;
                        ++mtp_accepted;
                    } else {
                        break;
                    }
                }
                static const bool mtp_dbg = (std::getenv("Q4E_MTP_DEBUG") != nullptr);
                if (mtp_dbg) {
                    auto rank_in_row = [&](size_t row, int32_t tok) {
                        const float* r = all.data() + row * V;
                        size_t better = 0;
                        for (size_t i = 0; i < V; ++i) {
                            if (r[i] > r[tok]) ++better;
                        }
                        return better;
                    };
                    fprintf(stderr, "[MTPDBG] next=%d drafts=[", next_id);
                    for (size_t i = 0; i < drafts.size(); ++i) {
                        fprintf(stderr, "%s%d", i ? "," : "", drafts[i]);
                    }
                    fprintf(stderr, "] target_argmax=[");
                    for (size_t i = 0; i < drafts.size(); ++i) {
                        fprintf(stderr, "%s%d", i ? "," : "", argmax_row(i));
                    }
                    fprintf(stderr, "] rank_draft_in_row=[");
                    for (size_t i = 0; i < drafts.size(); ++i) {
                        fprintf(stderr, "%s%zu", i ? "," : "", rank_in_row(i, batch[i + 1]));
                    }
                    fprintf(stderr, "] accept=%zu\n", accept);
                }
                const size_t keep = accept + 1;
                const auto trb0 = std::chrono::steady_clock::now();
                model.rollback_verify(keep);
                const double rollback_this = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - trb0).count();
                spec_rollback_ms += rollback_this;
                model.add_speculative_ms(draft_this + rollback_this);
                mtp_kept += keep;
                for (size_t i = 0; i < keep && emitted < max_tokens; ++i) {
                    if (!emit_one(batch[i])) { stopped = true; break; }
                    ++emitted;
                }
                if (stopped) break;
                logits.assign(all.begin() + static_cast<ptrdiff_t>((keep - 1) * V),
                              all.begin() + static_cast<ptrdiff_t>(keep * V));
                if (dump_fs.is_open()) {
                    dump_fs.write(reinterpret_cast<const char*>(logits.data()),
                                  static_cast<std::streamsize>(logits.size() * sizeof(float)));
                }
                continue;
            }
        }
        if (!spec_mtp && spec_ngram > 0 && temp == 0.0f) {
            // Prompt/History lookup drafter: match the longest suffix of (history + next_id).
            std::vector<int32_t> seq = history;
            seq.push_back(next_id);
            int match_len = 0;
            size_t mpos = 0;
            const int max_n = std::min<int>(6, static_cast<int>(seq.size() / 2));
            for (int n = max_n; n >= spec_min_match; --n) {
                const size_t suffix = seq.size() - static_cast<size_t>(n);
                for (size_t q = suffix; q-- > static_cast<size_t>(n);) {
                    bool eq = true;
                    for (int i = 0; i < n; ++i) {
                        if (seq[q - static_cast<size_t>(n) + static_cast<size_t>(i)] !=
                            seq[suffix + static_cast<size_t>(i)]) {
                            eq = false;
                            break;
                        }
                    }
                    if (eq) { match_len = n; mpos = q - static_cast<size_t>(n); break; }
                }
                if (match_len > 0) break;
            }
            int k = 0;
            if (match_len > 0) {
                const int want = (match_len == 3) ? 2 : (match_len <= 5 ? 3 : 4);
                const size_t avail = seq.size() - (mpos + static_cast<size_t>(match_len));
                k = std::min<int>(std::min(want, spec_ngram), static_cast<int>(avail));
            }
            if (k > 0) {
                std::vector<int32_t> batch;
                batch.reserve(static_cast<size_t>(k) + 1);
                batch.push_back(next_id);
                for (int i = 0; i < k; ++i) {
                    batch.push_back(seq[mpos + static_cast<size_t>(match_len) + static_cast<size_t>(i)]);
                }
                const auto tv0 = std::chrono::steady_clock::now();
                std::vector<float> all;
                if (!model.forward_tokens_verify(batch.data(), batch.size(), all)) break;
                spec_verify_ms += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - tv0).count();
                ++spec_calls;
                const size_t V = model.config().vocab_size;
                auto argmax_row = [&](size_t row) {
                    size_t best = 0;
                    float bv = all[row * V];
                    for (size_t i = 1; i < V; ++i) {
                        if (all[row * V + i] > bv) { bv = all[row * V + i]; best = i; }
                    }
                    return static_cast<int32_t>(best);
                };
                int accept = 0;
                for (int i = 0; i < k; ++i) {
                    ++spec_proposed;
                    if (argmax_row(static_cast<size_t>(i)) == batch[static_cast<size_t>(i) + 1]) {
                        ++accept;
                        ++spec_accepted;
                    } else {
                        break;
                    }
                }
                const size_t keep = static_cast<size_t>(accept) + 1;
                const size_t kept = (accept == k) ? static_cast<size_t>(k) + 1 : keep;
                const auto trb0 = std::chrono::steady_clock::now();
                model.rollback_verify(kept);
                spec_rollback_ms += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - trb0).count();
                spec_verify_tokens += kept;
                for (size_t i = 0; i < kept && emitted < max_tokens; ++i) {
                    if (!emit_one(batch[i])) { stopped = true; break; }
                    ++emitted;
                }
                if (stopped) break;
                logits.assign(all.begin() + static_cast<ptrdiff_t>((kept - 1) * V),
                              all.begin() + static_cast<ptrdiff_t>(kept * V));
                if (dump_fs.is_open()) {
                    dump_fs.write(reinterpret_cast<const char*>(logits.data()),
                                  static_cast<std::streamsize>(logits.size() * sizeof(float)));
                }
                continue;
            }
        }
        if (!emit_one(next_id)) break;
        ++emitted;
        if (!model.forward_tokens(&next_id, 1, logits)) break;
        if (dump_fs.is_open()) {
            dump_fs.write(reinterpret_cast<const char*>(logits.data()),
                          static_cast<std::streamsize>(logits.size() * sizeof(float)));
        }
    }
    if (spec_ngram > 0 && temp == 0.0f) {
        if (!has_tok) printf("\n");
        const double rate = spec_proposed > 0
            ? (100.0 * static_cast<double>(spec_accepted) / static_cast<double>(spec_proposed)) : 0.0;
        const double per_call = spec_calls > 0
            ? (static_cast<double>(spec_verify_tokens) / static_cast<double>(spec_calls)) : 0.0;
        printf("[Spec] verify_calls=%zu proposed=%zu accepted=%zu accept_rate=%.1f%% "
               "tokens_per_verify=%.2f verify_ms=%.1f rollback_ms=%.1f\n",
               spec_calls, spec_proposed, spec_accepted, rate, per_call,
               spec_verify_ms, spec_rollback_ms);
    }
    if (spec_mtp) {
        const size_t rounds = mtp_calls + mtp_draft_fail;
        const double rate = mtp_proposed > 0
            ? (100.0 * static_cast<double>(mtp_accepted) / static_cast<double>(mtp_proposed)) : 0.0;
        const double per_call = mtp_calls > 0
            ? (static_cast<double>(mtp_kept) / static_cast<double>(mtp_calls)) : 0.0;
        const double avg_draft = rounds > 0 ? mtp_draft_ms / static_cast<double>(rounds) : 0.0;
        printf("[SpecMTP] verify_calls=%zu proposed=%zu accepted=%zu accept_rate=%.1f%% "
               "tokens_per_verify=%.2f draft_fail=%zu draft_ms=%.1f (avg=%.1f) verify_ms=%.1f rollback_ms=%.1f\n",
               mtp_calls, mtp_proposed, mtp_accepted, rate, per_call, mtp_draft_fail,
               mtp_draft_ms, avg_draft, spec_verify_ms, spec_rollback_ms);
    }
    if (has_tok) {
        std::string rem = ubuf.flush();
        if (!rem.empty()) fwrite(rem.data(), 1, rem.size(), stdout);
    }
    printf("\n");

    print_telemetry(model.get_telemetry());
    return 0;
}
