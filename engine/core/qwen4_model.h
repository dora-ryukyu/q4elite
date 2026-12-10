#pragma once

#include "../common/q4e_format.h"
#include "../cpu_oryon/oryon_kernels.h"
#include "../cpu_oryon/thread_pool.h"
#include "../io_ufs/engram_store.h"
#include "../io_ufs/expert_cache.h"
#include "../io_ufs/io_pool.h"
#include "../npu_htp_v79/htp_backend.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace q4e {

struct TensorView {
    DType dtype = DType::F32;
    uint32_t ndim = 0;
    uint64_t shape[4]{};
    const void* data = nullptr;
    uint64_t bytes = 0;

    size_t numel() const noexcept {
        if (ndim == 0) return 0;
        size_t n = 1;
        for (uint32_t i = 0; i < ndim; ++i) n *= static_cast<size_t>(shape[i]);
        return n;
    }
};

struct Qwen4Config {
    uint32_t hidden_size = 2048;
    uint32_t num_hidden_layers = 40;
    uint32_t num_experts = 256;
    uint32_t num_experts_per_tok = 8;
    uint32_t moe_intermediate_size = 512;
    uint32_t shared_expert_intermediate_size = 512;
    uint32_t vocab_size = 248320;
    uint32_t hc_count = 4;
    uint32_t hc_lowrank = 256;

    uint32_t head_dim = 256;
    uint32_t num_attention_heads = 16;
    uint32_t num_key_value_heads = 2;

    uint32_t linear_num_key_heads = 16;
    uint32_t linear_num_value_heads = 32;
    uint32_t linear_key_head_dim = 128;
    uint32_t linear_value_head_dim = 128;
    uint32_t linear_conv_kernel_dim = 4;

    uint32_t indexer_n_heads = 4;
    uint32_t indexer_head_dim = 128;
    uint32_t indexer_budget = 2048;
    uint32_t indexer_compress_ratio = 4;

    float partial_rotary_factor = 0.25f;
    float rope_theta = 10000000.0f;
    float rms_norm_eps = 1e-6f;

    int32_t ple_layer_idx = -1;
    uint32_t ple_conv_kernel_size = 4;
    uint32_t ngram_size = 3;
    uint32_t heads_per_ngram = 8;
    int32_t eos_token_id = 248044;

    std::vector<bool> is_linear_layer;
};

enum class BackendMode {
    AUTO = 0,
    NPU,
    HYBRID,
    CPU,
};

struct RuntimeOptions {
    int threads = 4;
    int io_threads = 4;
    // 2048 MB: with the two-tier cache, anything larger pushes RSS past ~4.5 GB on a
    // 16 GB device and starts thrashing swap (measured 2026-12-08).
    size_t expert_cache_mb = 2048;
    size_t engram_cache_mb = 128;
    size_t embed_cache_mb = 16;
    size_t dsp_va_budget_mb = 2048;
    float hobbit_thresh = 0.08f; // 0 disables HOBBIT 2-bit miss substitution
    bool lookahead_prefetch = true;
    BackendMode backend = BackendMode::AUTO;
    // Alternate dense-trunk file inside the model dir (A/B of Q4 backbone variants).
    std::string backbone_file = "qwen4_backbone.q4e";
    // Phase 9: native MTP self-speculation. `mtp_file` empty disables the loader;
    // `mtp_drafts == 0` keeps the file mapped but skips all draft/verify work.
    std::string mtp_file;
    int mtp_drafts = 0;
};

struct StageProfile {
    double hc_ms = 0.0;
    double gdn_proj_ms = 0.0;
    double gdn_state_ms = 0.0;
    double qsa_proj_ms = 0.0;
    double qsa_attn_ms = 0.0;
    double moe_router_ms = 0.0;
    double moe_shared_ms = 0.0;
    double moe_routed_ms = 0.0;
    double lm_head_ms = 0.0;
};

struct InferenceTelemetry {
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    size_t prefill_tokens = 0;
    size_t decode_tokens = 0;
    StageProfile prefill_prof;
    StageProfile decode_prof;
    EngramTelemetry engram;
    ExpertCacheTelemetry experts;
    ExpertCacheTelemetry experts_prefill;  // snapshot at the end of prefill (zero when unused)
    HtpTelemetry npu;
};

class Qwen4Model {
public:
    Qwen4Model() = default;
    ~Qwen4Model();

    bool load(const std::string& model_dir, const RuntimeOptions& opts);
    void reset_state();

    // Runs forward over token sequence [0..n_tokens-1], writes logits of the LAST token into out_logits [vocab_size].
    bool forward_tokens(const int32_t* tokens, size_t n_tokens, std::vector<float>& out_logits);

    const Qwen4Config& config() const noexcept { return cfg_; }
    const char* backend_name() const noexcept { return backend_name_.c_str(); }
    InferenceTelemetry get_telemetry() const;
    void reset_telemetry();

    // Bench helper (Phase 6): time an M-row lm_head projection with dummy activations.
    double bench_lm_head_rows_ms(size_t M);

    // Phase 6 speculative verification: runs n_tokens>=2 in one batched pass and
    // returns logits for every row (n_tokens * vocab_size). Call rollback_verify()
    // afterwards to cut the recurrent/KV state back to the accepted prefix.
    bool forward_tokens_verify(const int32_t* tokens, size_t n_tokens,
                               std::vector<float>& out_all_logits);
    void rollback_verify(size_t keep_steps);
    size_t verify_num_tokens() const noexcept { return verify_tokens_.size(); }

    // Phase 9 MTP (multi-token prediction) head.
    bool mtp_ready() const noexcept { return mtp_loaded_; }
    bool mtp_active() const noexcept { return mtp_loaded_ && opts_.mtp_drafts > 0; }
    int mtp_cache_len() const noexcept { return mtp_pos_; }
    int mtp_draft_limit() const noexcept { return opts_.mtp_drafts; }
    // Appends up to opts_.mtp_drafts greedy draft tokens that follow `next_token`
    // (already sampled at cur_pos_). The MTP KV must be synced to cur_pos_.
    bool mtp_draft(int32_t next_token, std::vector<int32_t>& out);
    // Draft/rollback work happens outside forward_tokens; fold it into the decode
    // accounting so [Stats] tok/s is the real wall-clock rate for speculative runs.
    void add_speculative_ms(double ms) { decode_ms_ += ms; }

private:
    struct HCWeights {
        TensorView norm;
        TensorView down;
        TensorView up;
        TensorView inject;
    };

    struct LayerWeights {
        bool is_linear = true;
        HCWeights attn_hc;
        HCWeights mlp_hc;

        // Gated DeltaNet
        TensorView gdn_A_log;
        TensorView gdn_dt_bias;
        TensorView gdn_conv1d;
        TensorView gdn_in_proj_qkv;
        TensorView gdn_in_proj_z;
        TensorView gdn_in_proj_a;
        TensorView gdn_in_proj_b;
        TensorView gdn_norm;
        TensorView gdn_out_proj;

        // Qwen Sparse Attention (QSA)
        TensorView qsa_q_proj;
        TensorView qsa_k_proj;
        TensorView qsa_v_proj;
        TensorView qsa_o_proj;
        TensorView qsa_q_norm;
        TensorView qsa_k_norm;
        TensorView qsa_idx_qk_proj;
        TensorView qsa_idx_q_norm;
        TensorView qsa_idx_k_norm;

        // Layer 1 PLE
        TensorView ple_key;
        TensorView ple_value;
        TensorView ple_norm_key;
        TensorView ple_norm_query;
        TensorView ple_norm_conv;
        TensorView ple_conv1d;

        // MoE Router + Shared Expert
        TensorView mlp_gate;
        std::vector<uint8_t> mlp_gate_la_q4;
        TensorView sh_gate;
        TensorView sh_up;
        TensorView sh_down;
        TensorView sh_expert_gate;
    };

    struct LinearLayerState {
        std::vector<float> conv_hist; // [conv_dim, kernel - 1]
        std::vector<float> ssm_state; // [n_v_heads, head_v_dim, head_k_dim]
    };

    // One native MTP block: the same QSA+MoE layer shape as a full-attention trunk
    // layer, prefixed by [enorm(e) ; hnorm(h)_s] -> eh_proj and followed by its own
    // hyper-connection head mixer. The lm_head is shared with the trunk.
    struct MtpWeights {
        LayerWeights block;
        HCWeights head;
        TensorView eh_proj;
        TensorView emb_norm;
        TensorView hidden_norm;
        // Optional Q4_0 lm_head copy used only by the drafter (no target logits).
        TensorView draft_lm_head;
        std::vector<TensorView> expert_gate;
        std::vector<TensorView> expert_up;
        std::vector<TensorView> expert_down;
    };

    struct QsaLayerState {
        std::vector<float> k_cache;      // flat [pos, n_kv, head_dim]
        std::vector<float> v_cache;      // flat [pos, n_kv, head_dim]
        std::vector<float> idx_k_raw;    // flat [pos, idx_dim]
        std::vector<float> idx_k_pooled; // flat [num_blocks, idx_dim]
    };

    const TensorView* find_tensor(const std::string& name) const;
    TensorView require_tensor(const std::string& name) const;

    void hc_mix(const float* res_hc, const HCWeights& w, float* mixed_out, float* inject_out);
    void hc_mix_batch(size_t n_tokens, const float* res_hc_batch, const HCWeights& w,
                      float* mixed_batch, float* inject_batch);
    void hc_combine(float* res_hc, const float* block_out, const float* inject);

    void run_ple(float* res_hc, const float* engram_emb, size_t layer_idx);
    void run_gdn_state_step(size_t layer_idx, const float* qkv, const float* z,
                            const float* a, const float* b, float* final_out);
    void run_gdn_token(size_t layer_idx, const float* cur, int pos, float* out, StageProfile* prof);
    void run_gdn_batch(size_t layer_idx, const float* cur_batch, size_t n_tokens,
                       float* out_batch, StageProfile* prof);
    void qsa_select_tokens(const QsaLayerState& st, const float* q_idx, size_t total_len,
                           std::vector<size_t>& selected_tokens,
                           std::vector<std::pair<float, size_t>>& scores) const;
    void qsa_compute_heads(const QsaLayerState& st, const float* q_heads, const float* q_full,
                           const size_t* sel, size_t n_sel, size_t hs, size_t he,
                           float* scores_buf, float* attn_out) const;
    void run_qsa_attn_step(size_t layer_idx, int pos, float* qk_idx_buf, const float* q_full,
                            float* k_cur, const float* v_cur, float* attn_out);
    void qsa_attn_step_impl(const LayerWeights& lw, QsaLayerState& st, int pos, float* qk_idx_buf,
                            const float* q_full, float* k_cur, const float* v_cur, float* attn_out);
    void run_qsa_token(size_t layer_idx, const float* cur, int pos, float* out, StageProfile* prof);
    void qsa_token_impl(const LayerWeights& lw, QsaLayerState& st, const float* cur, int pos,
                        float* out, StageProfile* prof);
    void run_qsa_batch(size_t layer_idx, const float* cur_batch, int start_pos, size_t n_tokens,
                       float* out_batch, StageProfile* prof);
    void qsa_kv_sync_batch(const LayerWeights& lw, QsaLayerState& st, const float* cur_batch,
                           int start_pos, size_t n_tokens);
    void prefetch_layer_lookahead(size_t target_layer, const float* hidden,
                                  bool hidden_already_quantized, size_t check_k,
                                  size_t max_p, StageProfile* prof);
    void run_moe_shared_token(size_t layer_idx, const float* cur, float* out, StageProfile* prof);
    void run_moe_layer_batch(size_t layer_idx, const float* cur_batch, size_t n_tokens,
                             float* out_batch, StageProfile* prof);

    // --- Phase 9 MTP head ---
    bool load_mtp(const std::string& path);
    TensorView require_mtp(const std::string& name) const;
    void mtp_truncate(int pos);
    void mtp_sync_rows(const int32_t* tokens, const float* h_rows, int start_pos,
                       size_t n_tokens, const float* h_before);
    void mtp_block_step(const float* h_prev, int32_t token, int pos, float* logits, float* h_out);
    void mtp_moe_token(const float* cur, float* out);
    int32_t mtp_argmax(const float* logits) const;

    // --- Phase 6 verification state (allocated on first forward_tokens_verify) ---
    struct GdnSnap {
        std::vector<float> conv;
        std::vector<float> ssm;
    };
    void snapshot_state();
    void restore_state(size_t keep_steps);
    std::vector<GdnSnap> snap_gdn_;
    std::vector<float> snap_ple_;
    std::vector<size_t> snap_qsa_k_, snap_qsa_v_, snap_qsa_idx_, snap_qsa_pooled_;
    int snap_pos_ = 0;
    std::vector<int32_t> snap_history_;
    std::vector<std::vector<float>> cap_qkv_, cap_z_, cap_a_, cap_b_;
    std::vector<std::vector<float>> ple_snaps_;
    std::vector<int32_t> verify_tokens_;
    std::vector<float> verify_hidden_;
    std::vector<float> verify_all_logits_;
    bool verify_capture_ = false;
    bool snap_valid_ = false;
    bool verify_pending_tokens_ = false;
    size_t verify_ple_idx_ = 0;

    // Phase 8 lookahead prefetch experiments
    int la_mode_ = 0;
    bool la_stats_enabled_ = false;
    std::vector<std::vector<uint32_t>> la_pred_;
    uint64_t la_pred_total_ = 0;
    uint64_t la_pred_hits_ = 0;
    uint64_t la_cold_total_ = 0;
    uint64_t la_cold_covered_ = 0;

    RuntimeOptions opts_{};
    Qwen4Config cfg_{};

    int backbone_fd_ = -1;
    void* backbone_mmap_ = nullptr;
    size_t backbone_mmap_bytes_ = 0;
    std::unordered_map<std::string, TensorView> tensors_;

    HCWeights head_hc_;
    TensorView lm_head_;
    std::vector<LayerWeights> layers_;

    // Persistent pools & storage
    std::unique_ptr<HtpBackend> htp_;
    void* lm_head_dma_host_ = nullptr;
    uint64_t lm_head_dsp_va_ = 0;
    std::string backend_name_ = "oryon-cpu";

    std::unique_ptr<ThreadPool> cpu_pool_;
    std::unique_ptr<IoPool> io_pool_;
    std::unique_ptr<EngramStore> engram_;
    std::unique_ptr<ExpertCache> experts_;

    // Recurrent & KV state
    int cur_pos_ = 0;
    std::vector<int32_t> token_history_;
    std::vector<float> ple_conv_hist_; // [hc * hidden, (ple_conv_kernel - 1) * ngram_size]
    std::vector<LinearLayerState> linear_states_;
    std::vector<QsaLayerState> qsa_states_;

    // --- Phase 9 MTP state ---
    bool mtp_loaded_ = false;
    int mtp_pos_ = 0;                 // positions currently present in mtp_qsa_
    int mtp_draft_start_ = -1;        // cur_pos_ at the last successful mtp_draft()
    int mtp_fd_ = -1;
    void* mtp_mmap_ = nullptr;
    size_t mtp_mmap_bytes_ = 0;
    std::unordered_map<std::string, TensorView> mtp_tensors_;
    MtpWeights mtp_;
    QsaLayerState mtp_qsa_;
    std::vector<float> mtp_h_last_;   // trunk h at cur_pos_ - 1 (draft seed)
    std::vector<float> mtp_h_step_;   // h output of the latest MTP block step
    std::vector<std::vector<float>> mtp_draft_h_; // per-step h, only kept for K+1 accept
    std::vector<float> mtp_hn_, mtp_en_, mtp_x_, mtp_res_hc_;
    std::vector<float> mtp_attn_mixed_, mtp_attn_inject_, mtp_attn_out_;
    std::vector<float> mtp_ffn_mixed_, mtp_ffn_inject_, mtp_ffn_out_;
    std::vector<float> mtp_logits_, mtp_hidden_;
    std::vector<float> mtp_route_, mtp_exp_g_, mtp_exp_u_, mtp_exp_d_;
    std::vector<float> mtp_shared_g_, mtp_shared_u_, mtp_shared_d_;
    std::vector<std::pair<float, uint32_t>> mtp_ranked_;
    // Trunk joint points for the speculative loop.
    std::vector<float> trunk_last_h_;   // h at the last committed position
    std::vector<float> verify_res_hc_;  // [n_verify, hc*hidden] pre-mixer residuals
    std::vector<float> pre_verify_h_;   // trunk_last_h_ at snapshot time
    size_t verify_h_rows_ = 0;

    // Reusable scratch buffers
    std::vector<int8_t> scratch_q8_;
    std::vector<float> scratch_d_;
    std::vector<int8_t> scratch_inter_q8_;
    std::vector<float> scratch_inter_d_;
    std::vector<float> rope_inv_freq_;
    std::vector<float> idx_rope_inv_freq_;
    std::vector<float> sc_hc_xn_, sc_hc_lo_, sc_hc_gate_;
    std::vector<int8_t> sc_hc_lo_q8_;
    std::vector<float> sc_hc_lo_d_;
    std::vector<float> sc_gdn_qkv_, sc_gdn_z_, sc_gdn_a_, sc_gdn_b_, sc_gdn_conv_, sc_gdn_out_;
    std::vector<float> sc_qsa_idx_, sc_qsa_qf_, sc_qsa_k_, sc_qsa_v_, sc_qsa_qh_, sc_qsa_ao_;
    std::vector<size_t> sc_qsa_sel_;
    std::vector<float> sc_qsa_scores_, sc_qsa_pooled_;
    std::vector<std::pair<float, size_t>> sc_qsa_idx_scores_;
    std::vector<float> sc_moe_rl_, sc_moe_eg_, sc_moe_eu_, sc_moe_ed_, sc_moe_shg_, sc_moe_shu_, sc_moe_shd_;
    std::vector<float> sc_moe_next_rl_;
    std::vector<std::pair<float, uint32_t>> sc_moe_ranked_;
    std::vector<std::pair<float, uint32_t>> sc_moe_next_ranked_;
    BsXPlanes sc_moe_xplanes_;

    double prefill_ms_ = 0.0;
    double decode_ms_ = 0.0;
    size_t prefill_tokens_ = 0;
    size_t decode_tokens_ = 0;
    StageProfile prefill_prof_{};
    StageProfile decode_prof_{};
    ExpertCacheTelemetry prefill_telem_{};
    bool prefill_telem_valid_ = false;
};

} // namespace q4e
