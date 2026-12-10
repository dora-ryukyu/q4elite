#include "qwen4_model.h"
#include "json_lite.h"
#include "../cpu_oryon/oryon_kernels.h"

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>

namespace q4e {

Qwen4Model::~Qwen4Model() {
    if (la_stats_enabled_ && (la_pred_total_ > 0 || la_cold_total_ > 0)) {
        const double prec = la_pred_total_ > 0
            ? (100.0 * static_cast<double>(la_pred_hits_) / static_cast<double>(la_pred_total_)) : 0.0;
        const double rec = la_cold_total_ > 0
            ? (100.0 * static_cast<double>(la_cold_covered_) / static_cast<double>(la_cold_total_)) : 0.0;
        fprintf(stderr, "[LookaheadStats mode=%d] pred=%llu hits=%llu (prec=%.1f%%) | cold=%llu covered=%llu (recall=%.1f%%)\n",
                la_mode_,
                static_cast<unsigned long long>(la_pred_total_),
                static_cast<unsigned long long>(la_pred_hits_),
                prec,
                static_cast<unsigned long long>(la_cold_total_),
                static_cast<unsigned long long>(la_cold_covered_),
                rec);
    }
    // Release caches before HtpBackend so DMA slot free hooks find the backend alive.
    experts_.reset();
    engram_.reset();
    htp_.reset();
    if (mtp_mmap_ && mtp_mmap_ != MAP_FAILED) {
        munmap(mtp_mmap_, mtp_mmap_bytes_);
    }
    if (mtp_fd_ >= 0) close(mtp_fd_);
    if (backbone_mmap_ && backbone_mmap_ != MAP_FAILED) {
        munmap(backbone_mmap_, backbone_mmap_bytes_);
    }
    if (backbone_fd_ >= 0) close(backbone_fd_);
}

const TensorView* Qwen4Model::find_tensor(const std::string& name) const {
    auto it = tensors_.find(name);
    return (it == tensors_.end()) ? nullptr : &it->second;
}

TensorView Qwen4Model::require_tensor(const std::string& name) const {
    const TensorView* p = find_tensor(name);
    if (!p) {
        fprintf(stderr, "FATAL: Missing tensor in qwen4_backbone.q4e: %s\n", name.c_str());
        return TensorView{};
    }
    return *p;
}

bool Qwen4Model::load(const std::string& model_dir, const RuntimeOptions& opts) {
    opts_ = opts;
    const std::string bb_name = opts_.backbone_file.empty() ? "qwen4_backbone.q4e" : opts_.backbone_file;
    const std::string bb_path = model_dir + "/" + bb_name;
    backbone_fd_ = open(bb_path.c_str(), O_RDONLY);
    if (backbone_fd_ < 0) {
        fprintf(stderr, "Failed to open %s\n", bb_path.c_str());
        return false;
    }
    struct stat st{};
    if (fstat(backbone_fd_, &st) != 0) return false;
    backbone_mmap_bytes_ = static_cast<size_t>(st.st_size);
    backbone_mmap_ = mmap(nullptr, backbone_mmap_bytes_, PROT_READ, MAP_PRIVATE, backbone_fd_, 0);
    if (backbone_mmap_ == MAP_FAILED) {
        fprintf(stderr, "mmap failed on %s\n", bb_path.c_str());
        return false;
    }
    (void)madvise(backbone_mmap_, backbone_mmap_bytes_, MADV_WILLNEED);

    const uint8_t* base = static_cast<const uint8_t*>(backbone_mmap_);
    Q4ECommonHeader ch{};
    std::memcpy(&ch, base, sizeof(ch));
    if (!validate_common_header(ch, FileKind::BACKBONE)) {
        fprintf(stderr, "Invalid qwen4_backbone.q4e header\n");
        return false;
    }

    Q4EBackboneHeader bbh{};
    std::memcpy(&bbh, base + sizeof(Q4ECommonHeader), sizeof(bbh));

    // Parse embedded config.json
    std::string cfg_str(reinterpret_cast<const char*>(base + bbh.config_json_offset),
                        bbh.config_json_bytes);
    JsonVal root = JsonParser::parse(cfg_str);
    const JsonVal* tc = root.find("text_config");
    const JsonVal& j = (tc && tc->type == JsonVal::OBJ) ? *tc : root;

    auto get_u32 = [&](const char* key, uint32_t def) -> uint32_t {
        if (const JsonVal* v = j.find(key)) return static_cast<uint32_t>(v->as_int(def));
        if (const JsonVal* v = root.find(key)) return static_cast<uint32_t>(v->as_int(def));
        return def;
    };
    auto get_f32 = [&](const char* key, float def) -> float {
        if (const JsonVal* v = j.find(key)) return static_cast<float>(v->as_double(def));
        if (const JsonVal* v = root.find(key)) return static_cast<float>(v->as_double(def));
        return def;
    };

    cfg_.hidden_size = get_u32("hidden_size", ch.hidden_size);
    cfg_.num_hidden_layers = get_u32("num_hidden_layers", ch.num_hidden_layers);
    cfg_.num_experts = get_u32("num_experts", ch.num_experts);
    cfg_.num_experts_per_tok = get_u32("num_experts_per_tok", 8);
    cfg_.moe_intermediate_size = get_u32("moe_intermediate_size", ch.moe_intermediate_size);
    cfg_.shared_expert_intermediate_size = get_u32("shared_expert_intermediate_size", cfg_.moe_intermediate_size);
    cfg_.vocab_size = get_u32("vocab_size", ch.vocab_size);
    cfg_.hc_count = get_u32("hc_count", 4);
    cfg_.hc_lowrank = get_u32("hc_lowrank", 256);
    cfg_.head_dim = get_u32("head_dim", 256);
    cfg_.num_attention_heads = get_u32("num_attention_heads", 16);
    cfg_.num_key_value_heads = get_u32("num_key_value_heads", 2);
    cfg_.linear_num_key_heads = get_u32("linear_num_key_heads", 16);
    cfg_.linear_num_value_heads = get_u32("linear_num_value_heads", 32);
    cfg_.linear_key_head_dim = get_u32("linear_key_head_dim", 128);
    cfg_.linear_value_head_dim = get_u32("linear_value_head_dim", 128);
    cfg_.linear_conv_kernel_dim = get_u32("linear_conv_kernel_dim", 4);
    cfg_.indexer_n_heads = get_u32("indexer_n_heads", 4);
    cfg_.indexer_head_dim = get_u32("indexer_head_dim", 128);
    cfg_.indexer_budget = get_u32("indexer_budget", 2048);
    cfg_.indexer_compress_ratio = get_u32("indexer_compress_ratio", 4);
    cfg_.partial_rotary_factor = get_f32("partial_rotary_factor", 0.25f);
    cfg_.rms_norm_eps = get_f32("rms_norm_eps", 1e-6f);

    if (const JsonVal* rp = j.find("rope_parameters")) {
        if (const JsonVal* rt = rp->find("rope_theta")) {
            cfg_.rope_theta = static_cast<float>(rt->as_double(10000000.0));
        }
    } else {
        cfg_.rope_theta = get_f32("rope_theta", 10000000.0f);
    }

    if (const JsonVal* ple = j.find("ple_layer_ids"); ple && !ple->arr.empty()) {
        cfg_.ple_layer_idx = static_cast<int32_t>(ple->arr[0].as_int(2) - 1);
    }
    cfg_.ple_conv_kernel_size = get_u32("ple_conv_kernel_size", 4);
    cfg_.ngram_size = get_u32("ngram_size", 3);
    cfg_.heads_per_ngram = get_u32("heads_per_ngram", 8);
    if (const JsonVal* eos = j.find("eos_token_id")) {
        if (eos->type == JsonVal::ARR && !eos->arr.empty()) {
            cfg_.eos_token_id = static_cast<int32_t>(eos->arr.back().as_int(248044));
        } else {
            cfg_.eos_token_id = static_cast<int32_t>(eos->as_int(248044));
        }
    }

    cfg_.is_linear_layer.assign(cfg_.num_hidden_layers, true);
    if (const JsonVal* lt = j.find("layer_types"); lt && lt->arr.size() == cfg_.num_hidden_layers) {
        for (size_t i = 0; i < cfg_.num_hidden_layers; ++i) {
            cfg_.is_linear_layer[i] = (lt->arr[i].as_str() == "linear_attention");
        }
    } else {
        for (size_t i = 0; i < cfg_.num_hidden_layers; ++i) {
            cfg_.is_linear_layer[i] = ((i + 1) % 4 != 0);
        }
    }

    // Index all backbone tensors
    tensors_.reserve(bbh.num_tensors);
    for (uint32_t i = 0; i < bbh.num_tensors; ++i) {
        Q4ETensorEntry te{};
        std::memcpy(&te, base + bbh.table_offset + i * sizeof(Q4ETensorEntry), sizeof(te));
        TensorView tv;
        tv.dtype = static_cast<DType>(te.dtype);
        tv.ndim = te.ndim;
        for (int d = 0; d < 4; ++d) tv.shape[d] = te.shape[d];
        tv.data = base + te.data_offset;
        tv.bytes = te.data_bytes;
        tensors_[std::string(te.name)] = tv;
    }

    head_hc_.norm = require_tensor("model.language_model.hyper_connection_mixer.hc_norm.weight");
    head_hc_.down = require_tensor("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight");
    head_hc_.up   = require_tensor("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight");
    lm_head_      = require_tensor("lm_head.weight");

    if (const char* lm = std::getenv("Q4E_LA_MODE")) la_mode_ = std::atoi(lm);
    la_stats_enabled_ = (std::getenv("Q4E_LA_STATS") != nullptr);
    la_pred_.assign(cfg_.num_hidden_layers, {});

    layers_.resize(cfg_.num_hidden_layers);
    for (uint32_t l = 0; l < cfg_.num_hidden_layers; ++l) {
        LayerWeights& lw = layers_[l];
        lw.is_linear = cfg_.is_linear_layer[l];
        const std::string lp = "model.language_model.layers." + std::to_string(l) + ".";

        lw.attn_hc.norm   = require_tensor(lp + "attn_hyper_connection.hc_norm.weight");
        lw.attn_hc.down   = require_tensor(lp + "attn_hyper_connection.input_mix_weight_down.weight");
        lw.attn_hc.up     = require_tensor(lp + "attn_hyper_connection.input_mix_weight_up.weight");
        lw.attn_hc.inject = require_tensor(lp + "attn_hyper_connection.block_inject_weight.weight");

        lw.mlp_hc.norm    = require_tensor(lp + "mlp_hyper_connection.hc_norm.weight");
        lw.mlp_hc.down    = require_tensor(lp + "mlp_hyper_connection.input_mix_weight_down.weight");
        lw.mlp_hc.up      = require_tensor(lp + "mlp_hyper_connection.input_mix_weight_up.weight");
        lw.mlp_hc.inject  = require_tensor(lp + "mlp_hyper_connection.block_inject_weight.weight");

        if (lw.is_linear) {
            lw.gdn_A_log       = require_tensor(lp + "linear_attn.A_log");
            lw.gdn_dt_bias     = require_tensor(lp + "linear_attn.dt_bias");
            lw.gdn_conv1d      = require_tensor(lp + "linear_attn.conv1d.weight");
            lw.gdn_in_proj_qkv = require_tensor(lp + "linear_attn.in_proj_qkv.weight");
            lw.gdn_in_proj_z   = require_tensor(lp + "linear_attn.in_proj_z.weight");
            lw.gdn_in_proj_a   = require_tensor(lp + "linear_attn.in_proj_a.weight");
            lw.gdn_in_proj_b   = require_tensor(lp + "linear_attn.in_proj_b.weight");
            lw.gdn_norm        = require_tensor(lp + "linear_attn.norm.weight");
            lw.gdn_out_proj    = require_tensor(lp + "linear_attn.out_proj.weight");
        } else {
            lw.qsa_q_proj      = require_tensor(lp + "self_attn.q_proj.weight");
            lw.qsa_k_proj      = require_tensor(lp + "self_attn.k_proj.weight");
            lw.qsa_v_proj      = require_tensor(lp + "self_attn.v_proj.weight");
            lw.qsa_o_proj      = require_tensor(lp + "self_attn.o_proj.weight");
            lw.qsa_q_norm      = require_tensor(lp + "self_attn.q_norm.weight");
            lw.qsa_k_norm      = require_tensor(lp + "self_attn.k_norm.weight");
            lw.qsa_idx_qk_proj = require_tensor(lp + "self_attn.indexer.index_qk_proj.weight");
            lw.qsa_idx_q_norm  = require_tensor(lp + "self_attn.indexer.q_layernorm.weight");
            lw.qsa_idx_k_norm  = require_tensor(lp + "self_attn.indexer.k_layernorm.weight");
        }

        if (static_cast<int32_t>(l) == cfg_.ple_layer_idx) {
            lw.ple_key        = require_tensor(lp + "ple.key_proj.weight");
            lw.ple_value      = require_tensor(lp + "ple.value_proj.weight");
            lw.ple_norm_key   = require_tensor(lp + "ple.norm_key.weight");
            lw.ple_norm_query = require_tensor(lp + "ple.norm_query.weight");
            lw.ple_norm_conv  = require_tensor(lp + "ple.norm_conv.weight");
            lw.ple_conv1d     = require_tensor(lp + "ple.conv1d.weight");
        }

        lw.mlp_gate       = require_tensor(lp + "mlp.gate.weight");
        lw.sh_gate        = require_tensor(lp + "mlp.shared_expert.gate_proj.weight");
        lw.sh_up          = require_tensor(lp + "mlp.shared_expert.up_proj.weight");
        lw.sh_down        = require_tensor(lp + "mlp.shared_expert.down_proj.weight");
        lw.sh_expert_gate = require_tensor(lp + "mlp.shared_expert_gate.weight");
    }

    cpu_pool_ = std::make_unique<ThreadPool>(opts_.threads);
    io_pool_  = std::make_unique<IoPool>(opts_.io_threads, opts_.threads);

    // Split the expert cache into a CDSP-mapped tier (NPU-hot) and a plain host-RAM
    // tier. The FastRPC VA window is finite (2560 MB, minus headroom for the static
    // and bypass buffers), so capping the whole cache at that limit wastes RAM. The
    // first N slots stay DMA-backed; the spill-over slots are host RAM only and are
    // executed on the CPU (ExpertView::dsp_va == 0).
    size_t expert_cache_mb = opts_.expert_cache_mb;
    size_t dma_slot_budget_mb = 0;
    size_t va_budget_mb = opts_.dsp_va_budget_mb;
    if (opts_.backend != BackendMode::CPU) {
        constexpr size_t kVaHeadroomMb = 320;
        constexpr size_t kHtpVaCapMb = 2560;  // mirrors HtpBackend::kMaxDspVaBudgetMb
        const size_t max_dma_mb = kHtpVaCapMb - kVaHeadroomMb;
        if (opts_.backend == BackendMode::NPU) {
            // The NPU backend runs cold experts on the DSP, so the whole cache must be mapped.
            if (expert_cache_mb > max_dma_mb) {
                fprintf(stderr, "[NPU] clamping expert cache %zu -> %zu MB (DSP VA cap %zu MB)\n",
                        expert_cache_mb, max_dma_mb, kHtpVaCapMb);
                expert_cache_mb = max_dma_mb;
            }
            dma_slot_budget_mb = expert_cache_mb;
        } else {
            dma_slot_budget_mb = std::min<size_t>(expert_cache_mb, max_dma_mb);
        }
        va_budget_mb = std::min<size_t>(kHtpVaCapMb,
                                        std::max(va_budget_mb, dma_slot_budget_mb + kVaHeadroomMb));
    }

    backend_name_ = "oryon-cpu";
    lm_head_dma_host_ = nullptr;
    lm_head_dsp_va_ = 0;
    if (opts_.backend != BackendMode::CPU) {
        htp_ = std::make_unique<HtpBackend>();
        if (htp_->init(va_budget_mb, 4, model_dir)) {
            backend_name_ = (opts_.backend == BackendMode::NPU)
                ? "hexagon-htp-v79"
                : "fiddler-htp-v79+oryon";
            // Keep lm_head_ on Oryon CPU (6 threads ~25ms vs ~837ms on NPU), freeing ~540MB CDSP VA + CMA RAM for hot experts.
        } else {
            if (opts_.backend == BackendMode::NPU) {
                fprintf(stderr, "Failed to initialize Hexagon HTP v79 backend (--backend npu): %s\n",
                        htp_->last_error().c_str());
                htp_.reset();
                return false;
            }
            fprintf(stderr, "[NPU] Hexagon HTP v79 unavailable (%s); continuing with oryon-cpu\n",
                    htp_->last_error().c_str());
            htp_.reset();
        }
    }

    engram_   = std::make_unique<EngramStore>(*io_pool_, opts_.engram_cache_mb, opts_.embed_cache_mb);
    experts_  = std::make_unique<ExpertCache>(*io_pool_, expert_cache_mb, 24);

    if (!engram_->open_embed(model_dir + "/qwen4_embed.q4e")) {
        fprintf(stderr, "Failed to open qwen4_embed.q4e\n");
        return false;
    }
    if (cfg_.ple_layer_idx >= 0) {
        if (!engram_->open_engram(model_dir + "/qwen4_engram.q4e")) {
            fprintf(stderr, "Failed to open qwen4_engram.q4e\n");
            return false;
        }
    }

    DmaBufferHooks dma_hooks;
    if (htp_ && htp_->ready()) {
        HtpBackend* htp_raw = htp_.get();
        dma_hooks.alloc = [htp_raw](size_t bytes, void*& host_out, uint64_t& dsp_va_out) {
            return htp_raw->alloc_slot(bytes, host_out, dsp_va_out);
        };
        dma_hooks.free = [htp_raw](void* host_ptr, uint64_t dsp_va) {
            htp_raw->free_slot(host_ptr, dsp_va);
        };
        dma_hooks.sync_to_dsp = [htp_raw](void* host_ptr, uint64_t dsp_va, size_t bytes) {
            htp_raw->sync_to_dsp(host_ptr, dsp_va, bytes);
        };
    }
    experts_->set_dma_slot_budget_mb(dma_slot_budget_mb);
    const bool bypass_dma = (opts_.backend == BackendMode::NPU) ||
                            (opts_.backend != BackendMode::CPU && std::getenv("Q4E_BYPASS_DMA") != nullptr);
    if (!experts_->open(model_dir + "/qwen4_experts.q4e", std::move(dma_hooks), bypass_dma)) {
        fprintf(stderr, "Failed to open qwen4_experts.q4e\n");
        return false;
    }

    const size_t max_cols = std::max<size_t>({
        cfg_.hidden_size * cfg_.hc_count,
        cfg_.num_attention_heads * cfg_.head_dim,
        cfg_.linear_num_value_heads * cfg_.linear_value_head_dim,
        engram_->has_engram() ? (engram_->engram_header().num_heads * engram_->engram_header().row_dim) : 0ULL,
        cfg_.moe_intermediate_size,
        cfg_.shared_expert_intermediate_size
    });
    scratch_q8_.resize(max_cols + 64);
    scratch_d_.resize((max_cols + 31) / 32 + 4);
    scratch_inter_q8_.resize(std::max(cfg_.moe_intermediate_size, cfg_.shared_expert_intermediate_size) + 64);
    scratch_inter_d_.resize((scratch_inter_q8_.size() + 31) / 32 + 4);

    // Precompute RoPE inverse-frequency tables (eliminates per-head std::pow calls)
    const size_t rot_dim = static_cast<size_t>(static_cast<float>(cfg_.head_dim) * cfg_.partial_rotary_factor);
    const size_t rot_half = rot_dim / 2;
    rope_inv_freq_.resize(rot_half);
    for (size_t i = 0; i < rot_half; ++i) {
        const float exp_val = -2.0f * static_cast<float>(i) / static_cast<float>(rot_dim);
        rope_inv_freq_[i] = std::pow(cfg_.rope_theta, exp_val);
    }
    const size_t idx_rot_dim = std::min(rot_dim, static_cast<size_t>(cfg_.indexer_head_dim));
    const size_t idx_rot_half = idx_rot_dim / 2;
    idx_rope_inv_freq_.resize(idx_rot_half);
    for (size_t i = 0; i < idx_rot_half; ++i) {
        const float exp_val = -2.0f * static_cast<float>(i) / static_cast<float>(idx_rot_dim);
        idx_rope_inv_freq_[i] = std::pow(cfg_.rope_theta, exp_val);
    }

    // Preallocate per-token scratch buffers
    const size_t H = cfg_.hidden_size;
    const size_t hc_dim = static_cast<size_t>(cfg_.hc_count) * H;
    const size_t lr = cfg_.hc_lowrank;
    const size_t gdn_q_dim = static_cast<size_t>(cfg_.linear_num_key_heads) * cfg_.linear_key_head_dim;
    const size_t gdn_v_dim = static_cast<size_t>(cfg_.linear_num_value_heads) * cfg_.linear_value_head_dim;
    const size_t gdn_conv_dim = 2 * gdn_q_dim + gdn_v_dim;
    sc_hc_xn_.resize(hc_dim);
    sc_hc_lo_.resize(lr);
    sc_hc_lo_q8_.resize(lr + 32);
    sc_hc_lo_d_.resize((lr + 31) / 32 + 2);
    sc_hc_gate_.resize(hc_dim);
    sc_gdn_qkv_.resize(gdn_conv_dim);
    sc_gdn_z_.resize(gdn_v_dim);
    sc_gdn_a_.resize(cfg_.linear_num_value_heads);
    sc_gdn_b_.resize(cfg_.linear_num_value_heads);
    sc_gdn_conv_.resize(gdn_conv_dim);
    sc_gdn_out_.resize(gdn_v_dim);
    sc_qsa_idx_.resize((static_cast<size_t>(cfg_.indexer_n_heads) + 1) * cfg_.indexer_head_dim);
    sc_qsa_qf_.resize(static_cast<size_t>(cfg_.num_attention_heads) * 2 * cfg_.head_dim);
    sc_qsa_k_.resize(static_cast<size_t>(cfg_.num_key_value_heads) * cfg_.head_dim);
    sc_qsa_v_.resize(static_cast<size_t>(cfg_.num_key_value_heads) * cfg_.head_dim);
    sc_qsa_qh_.resize(static_cast<size_t>(cfg_.num_attention_heads) * cfg_.head_dim);
    sc_qsa_ao_.resize(static_cast<size_t>(cfg_.num_attention_heads) * cfg_.head_dim);
    sc_qsa_pooled_.resize(cfg_.indexer_head_dim);
    sc_moe_rl_.resize(cfg_.num_experts);
    sc_moe_next_rl_.resize(cfg_.num_experts);
    sc_moe_ranked_.resize(cfg_.num_experts);
    sc_moe_next_ranked_.resize(cfg_.num_experts);
    sc_moe_eg_.resize(cfg_.moe_intermediate_size);
    sc_moe_eu_.resize(cfg_.moe_intermediate_size);
    sc_moe_ed_.resize(H);
    sc_moe_shg_.resize(cfg_.shared_expert_intermediate_size);
    sc_moe_shu_.resize(cfg_.shared_expert_intermediate_size);
    sc_moe_shd_.resize(H);

    // Pre-quantize lookahead router weights (mlp.gate) F32 -> Q4_0 once at load (~8x faster lookahead)
    const size_t gate_row_bytes = ((H + 31) / 32) * 18ULL;
    cpu_pool_->parallel_for(0, cfg_.num_hidden_layers, [&](size_t l0, size_t l1, int) {
        for (size_t l = l0; l < l1; ++l) {
            LayerWeights& lw = layers_[l];
            if (lw.mlp_gate.dtype == DType::F32 && lw.mlp_gate.data) {
                lw.mlp_gate_la_q4.resize(static_cast<size_t>(cfg_.num_experts) * gate_row_bytes);
                quantize_f32_to_q4_0(static_cast<const float*>(lw.mlp_gate.data),
                                     lw.mlp_gate_la_q4.data(),
                                     cfg_.num_experts,
                                     H);
            }
        }
    });

    if (!opts_.mtp_file.empty()) {
        if (!load_mtp(model_dir + "/" + opts_.mtp_file)) return false;
    }

    reset_state();
    return true;
}

void Qwen4Model::reset_state() {
    cur_pos_ = 0;
    token_history_.clear();
    const size_t hc_dim = static_cast<size_t>(cfg_.hc_count) * cfg_.hidden_size;
    const size_t ple_hist_cols = (cfg_.ple_conv_kernel_size - 1) * cfg_.ngram_size;
    ple_conv_hist_.assign(hc_dim * ple_hist_cols, 0.0f);

    linear_states_.resize(cfg_.num_hidden_layers);
    qsa_states_.resize(cfg_.num_hidden_layers);

    const size_t gdn_q_dim = cfg_.linear_num_key_heads * cfg_.linear_key_head_dim;
    const size_t gdn_v_dim = cfg_.linear_num_value_heads * cfg_.linear_value_head_dim;
    const size_t conv_dim = 2 * gdn_q_dim + gdn_v_dim;
    const size_t conv_hist_cols = cfg_.linear_conv_kernel_dim - 1;

    for (size_t l = 0; l < cfg_.num_hidden_layers; ++l) {
        if (cfg_.is_linear_layer[l]) {
            linear_states_[l].conv_hist.assign(conv_dim * conv_hist_cols, 0.0f);
            linear_states_[l].ssm_state.assign(
                static_cast<size_t>(cfg_.linear_num_value_heads) *
                cfg_.linear_value_head_dim * cfg_.linear_key_head_dim, 0.0f);
        } else {
            qsa_states_[l].k_cache.clear();
            qsa_states_[l].v_cache.clear();
            qsa_states_[l].idx_k_raw.clear();
            qsa_states_[l].idx_k_pooled.clear();
        }
    }

    mtp_truncate(0);
    mtp_h_last_.assign(hc_dim, 0.0f);
    mtp_draft_h_.clear();
    mtp_draft_start_ = -1;
    trunk_last_h_.clear();
    verify_res_hc_.clear();
    pre_verify_h_.clear();
    verify_h_rows_ = 0;
}

void Qwen4Model::hc_mix(const float* res_hc, const HCWeights& w, float* mixed_out, float* inject_out) {
    const size_t H = cfg_.hidden_size;
    const size_t hc = cfg_.hc_count;
    const size_t hc_dim = hc * H;
    const size_t norm_len = w.norm.numel();
    const float* norm_w = static_cast<const float*>(w.norm.data);

    for (size_t s = 0; s < hc; ++s) {
        const float* sw = (norm_len >= hc_dim) ? (norm_w + s * H) : norm_w;
        rms_norm(res_hc + s * H, sw, sc_hc_xn_.data() + s * H, H, cfg_.rms_norm_eps, true);
    }

    quantize_row_q8_0(sc_hc_xn_.data(), scratch_q8_.data(), scratch_d_.data(), hc_dim);

    const size_t lr = cfg_.hc_lowrank;
    const bool do_inject = (inject_out != nullptr && w.inject.data != nullptr);
    if (do_inject) {
        // down (lr rows) and inject (hc rows) read the same quantized input; one
        // barrier instead of two, and the 4-row inject no longer runs as its own
        // tiny task (it is called twice per layer).
        MatvecTask tasks[2];
        tasks[0].dtype = w.down.dtype;
        tasks[0].w = w.down.data;
        tasks[0].y = sc_hc_lo_.data();
        tasks[0].rows = lr;
        tasks[1].dtype = w.inject.dtype;
        tasks[1].w = w.inject.data;
        tasks[1].y = inject_out;
        tasks[1].rows = hc;
        matvec_multi(*cpu_pool_, tasks, 2, sc_hc_xn_.data(),
                     scratch_q8_.data(), scratch_d_.data(), hc_dim);
    } else {
        matvec(*cpu_pool_, w.down.dtype, w.down.data, sc_hc_xn_.data(),
               scratch_q8_.data(), scratch_d_.data(), sc_hc_lo_.data(), lr, hc_dim);
    }
    const float inv_hc = 1.0f / static_cast<float>(hc);
    for (size_t i = 0; i < lr; ++i) sc_hc_lo_[i] *= inv_hc;
    silu_inplace(sc_hc_lo_.data(), lr);

    quantize_row_q8_0(sc_hc_lo_.data(), sc_hc_lo_q8_.data(), sc_hc_lo_d_.data(), lr);
    matvec(*cpu_pool_, w.up.dtype, w.up.data, sc_hc_lo_.data(),
           sc_hc_lo_q8_.data(), sc_hc_lo_d_.data(), sc_hc_gate_.data(), hc_dim, lr);

    hc_mix_gate_accum(sc_hc_xn_.data(), sc_hc_gate_.data(), mixed_out, hc, H);

    if (do_inject) {
        for (size_t s = 0; s < hc; ++s) inject_out[s] *= inv_hc;
    }
}

void Qwen4Model::hc_mix_batch(size_t n_tokens, const float* res_hc_batch, const HCWeights& w,
                              float* mixed_batch, float* inject_batch) {
    if (n_tokens == 1) {
        hc_mix(res_hc_batch, w, mixed_batch, inject_batch);
        return;
    }
    const size_t H = cfg_.hidden_size;
    const size_t hc = cfg_.hc_count;
    const size_t hc_dim = hc * H;
    const size_t lr = cfg_.hc_lowrank;
    const size_t norm_len = w.norm.numel();
    const float* norm_w = static_cast<const float*>(w.norm.data);
    const size_t nblk_hc = (hc_dim + 31) / 32;
    const size_t q8_stride_hc = nblk_hc * 32;
    const size_t nblk_lr = (lr + 31) / 32;
    const size_t q8_stride_lr = nblk_lr * 32;

    std::vector<float> xn_b(n_tokens * hc_dim);
    std::vector<int8_t> xq8_b(n_tokens * q8_stride_hc);
    std::vector<float> xd_b(n_tokens * nblk_hc);
    for (size_t t = 0; t < n_tokens; ++t) {
        const float* r = res_hc_batch + t * hc_dim;
        float* xn = xn_b.data() + t * hc_dim;
        for (size_t s = 0; s < hc; ++s) {
            const float* sw = (norm_len >= hc_dim) ? (norm_w + s * H) : norm_w;
            rms_norm(r + s * H, sw, xn + s * H, H, cfg_.rms_norm_eps, true);
        }
        quantize_row_q8_0(xn, xq8_b.data() + t * q8_stride_hc, xd_b.data() + t * nblk_hc, hc_dim);
    }

    std::vector<float> lo_b(n_tokens * lr);
    matmul(*cpu_pool_, w.down.dtype, w.down.data, xn_b.data(), hc_dim,
           xq8_b.data(), xd_b.data(), q8_stride_hc, nblk_hc,
           lo_b.data(), n_tokens, lr, hc_dim);

    const float inv_hc = 1.0f / static_cast<float>(hc);
    std::vector<int8_t> lo_q8_b(n_tokens * q8_stride_lr);
    std::vector<float> lo_d_b(n_tokens * nblk_lr);
    for (size_t t = 0; t < n_tokens; ++t) {
        float* lot = lo_b.data() + t * lr;
        for (size_t i = 0; i < lr; ++i) lot[i] *= inv_hc;
        silu_inplace(lot, lr);
        quantize_row_q8_0(lot, lo_q8_b.data() + t * q8_stride_lr, lo_d_b.data() + t * nblk_lr, lr);
    }

    std::vector<float> gate_b(n_tokens * hc_dim);
    matmul(*cpu_pool_, w.up.dtype, w.up.data, lo_b.data(), lr,
           lo_q8_b.data(), lo_d_b.data(), q8_stride_lr, nblk_lr,
           gate_b.data(), n_tokens, hc_dim, lr);

    for (size_t t = 0; t < n_tokens; ++t) {
        hc_mix_gate_accum(xn_b.data() + t * hc_dim, gate_b.data() + t * hc_dim,
                          mixed_batch + t * H, hc, H);
    }

    if (inject_batch && w.inject.data) {
        matmul(*cpu_pool_, w.inject.dtype, w.inject.data, xn_b.data(), hc_dim,
               xq8_b.data(), xd_b.data(), q8_stride_hc, nblk_hc,
               inject_batch, n_tokens, hc, hc_dim);
        for (size_t i = 0; i < n_tokens * hc; ++i) inject_batch[i] *= inv_hc;
    }
}

void Qwen4Model::hc_combine(float* res_hc, const float* block_out, const float* inject) {
    const size_t H = cfg_.hidden_size;
    const size_t hc = cfg_.hc_count;
    for (size_t s = 0; s < hc; ++s) {
        const float w = 2.0f * fast_sigmoid(inject[s]);
        float* dst = res_hc + s * H;
#if defined(__ARM_NEON) || defined(__aarch64__)
        const float32x4_t vw = vdupq_n_f32(w);
        size_t j = 0;
        for (; j + 4 <= H; j += 4) {
            vst1q_f32(dst + j, vfmaq_f32(vld1q_f32(dst + j), vw, vld1q_f32(block_out + j)));
        }
        for (; j < H; ++j) dst[j] += w * block_out[j];
#else
        for (size_t j = 0; j < H; ++j) dst[j] += w * block_out[j];
#endif
    }
}

void Qwen4Model::run_ple(float* res_hc, const float* engram_emb, size_t layer_idx) {
    const LayerWeights& lw = layers_[layer_idx];
    const size_t H = cfg_.hidden_size;
    const size_t hc = cfg_.hc_count;
    const size_t hc_dim = hc * H;
    const size_t emb_dim = static_cast<size_t>(engram_->engram_header().num_heads) *
                           engram_->engram_header().row_dim;

    quantize_row_q8_0(engram_emb, scratch_q8_.data(), scratch_d_.data(), emb_dim);

    std::vector<float> key(hc_dim);
    std::vector<float> value(H);
    matvec(*cpu_pool_, lw.ple_key.dtype, lw.ple_key.data, engram_emb,
           scratch_q8_.data(), scratch_d_.data(), key.data(), hc_dim, emb_dim);
    matvec(*cpu_pool_, lw.ple_value.dtype, lw.ple_value.data, engram_emb,
           scratch_q8_.data(), scratch_d_.data(), value.data(), H, emb_dim);

    const float* w_nk = static_cast<const float*>(lw.ple_norm_key.data);
    const float* w_nq = static_cast<const float*>(lw.ple_norm_query.data);
    const float* w_nc = static_cast<const float*>(lw.ple_norm_conv.data);
    const size_t nk_len = lw.ple_norm_key.numel();
    const size_t nq_len = lw.ple_norm_query.numel();
    const size_t nc_len = lw.ple_norm_conv.numel();

    std::vector<float> gated(hc_dim);
    const float inv_sqrt_h = 1.0f / std::sqrt(static_cast<float>(H));
    std::vector<float> kn(H), qn(H);

    for (size_t s = 0; s < hc; ++s) {
        rms_norm(key.data() + s * H, (nk_len >= hc_dim) ? (w_nk + s * H) : w_nk,
                 kn.data(), H, cfg_.rms_norm_eps, true);
        rms_norm(res_hc + s * H, (nq_len >= hc_dim) ? (w_nq + s * H) : w_nq,
                 qn.data(), H, cfg_.rms_norm_eps, true);
        float dot = 0.0f;
        for (size_t j = 0; j < H; ++j) dot += kn[j] * qn[j];
        dot *= inv_sqrt_h;
        const float mag = std::sqrt(std::max(std::fabs(dot), 1e-6f));
        const float g = fast_sigmoid(std::copysign(mag, dot));
        for (size_t j = 0; j < H; ++j) {
            gated[s * H + j] = value[j] * g;
        }
    }

    std::vector<float> normed(hc_dim);
    for (size_t s = 0; s < hc; ++s) {
        rms_norm(gated.data() + s * H, (nc_len >= hc_dim) ? (w_nc + s * H) : w_nc,
                 normed.data() + s * H, H, cfg_.rms_norm_eps, true);
    }

    // Dilated depthwise causal conv1d: kernel=K, dilation=D, history=(K-1)*D
    const size_t K = cfg_.ple_conv_kernel_size;
    const size_t D = cfg_.ngram_size;
    const size_t hist_cols = (K - 1) * D;
    const float* conv_w = static_cast<const float*>(lw.ple_conv1d.data);

    std::vector<float> conv_out(hc_dim);
    for (size_t c = 0; c < hc_dim; ++c) {
        float* ch_hist = ple_conv_hist_.data() + c * hist_cols;
        float acc = 0.0f;
        for (size_t k = 0; k + 1 < K; ++k) {
            const size_t hidx = k * D; // [0 .. hist_cols - 1], oldest at 0
            acc += conv_w[c * K + k] * ch_hist[hidx];
        }
        acc += conv_w[c * K + (K - 1)] * normed[c];
        conv_out[c] = fast_silu(acc);

        // Shift channel history left by 1, insert normed[c] at tail
        if (hist_cols > 1) {
            std::memmove(ch_hist, ch_hist + 1, (hist_cols - 1) * sizeof(float));
        }
        if (hist_cols > 0) {
            ch_hist[hist_cols - 1] = normed[c];
        }
    }

    for (size_t i = 0; i < hc_dim; ++i) {
        res_hc[i] += gated[i] + conv_out[i];
    }
}

void Qwen4Model::run_gdn_state_step(size_t layer_idx,
                                      const float* qkv,
                                      const float* z,
                                      const float* a,
                                      const float* b,
                                      float* final_out) {
    const LayerWeights& lw = layers_[layer_idx];
    LinearLayerState& st = linear_states_[layer_idx];

    const size_t nk = cfg_.linear_num_key_heads;
    const size_t nv = cfg_.linear_num_value_heads;
    const size_t hk_dim = cfg_.linear_key_head_dim;
    const size_t hv_dim = cfg_.linear_value_head_dim;
    const size_t q_dim = nk * hk_dim;
    const size_t v_dim = nv * hv_dim;
    const size_t conv_dim = 2 * q_dim + v_dim;
    const size_t K = cfg_.linear_conv_kernel_dim;
    const size_t hist_cols = K - 1;

    // Causal depthwise conv1d + SiLU (channel-independent)
    const float* conv_w = static_cast<const float*>(lw.gdn_conv1d.data);
    float* conv_out = sc_gdn_conv_.data();
    for (size_t c = 0; c < conv_dim; ++c) {
        float* ch_hist = st.conv_hist.data() + c * hist_cols;
        float acc = 0.0f;
        for (size_t k = 0; k < hist_cols; ++k) {
            acc += conv_w[c * K + k] * ch_hist[k];
        }
        acc += conv_w[c * K + hist_cols] * qkv[c];
        conv_out[c] = acc;
        if (hist_cols > 1) std::memmove(ch_hist, ch_hist + 1, (hist_cols - 1) * sizeof(float));
        if (hist_cols > 0) ch_hist[hist_cols - 1] = qkv[c];
    }
    silu_inplace(conv_out, conv_dim);

    float* q_ptr = conv_out;
    float* k_ptr = conv_out + q_dim;
    float* v_ptr = conv_out + 2 * q_dim;

    const float q_scale = 1.0f / std::sqrt(static_cast<float>(hk_dim));
    for (size_t hk = 0; hk < nk; ++hk) {
        l2_norm_inplace(q_ptr + hk * hk_dim, hk_dim, cfg_.rms_norm_eps);
        l2_norm_inplace(k_ptr + hk * hk_dim, hk_dim, cfg_.rms_norm_eps);
        for (size_t i = 0; i < hk_dim; ++i) {
            q_ptr[hk * hk_dim + i] *= q_scale;
        }
    }

    const float* a_log = static_cast<const float*>(lw.gdn_A_log.data);
    const float* dt_bias = static_cast<const float*>(lw.gdn_dt_bias.data);
    const float* ssm_norm_w = static_cast<const float*>(lw.gdn_norm.data);
    const size_t v_per_k = nv / nk; // HF grouped V-head order

    auto run_heads = [&](size_t hv0, size_t hv1, int) {
        float raw_stack[256];
        std::vector<float> raw_heap;
        float* raw_out = raw_stack;
        if (hv_dim > 256) {
            raw_heap.resize(hv_dim);
            raw_out = raw_heap.data();
        }

        for (size_t hv = hv0; hv < hv1; ++hv) {
            const size_t hk = hv / v_per_k;
            const float* qh = q_ptr + hk * hk_dim;
            const float* kh = k_ptr + hk * hk_dim;
            const float* vh = v_ptr + hv * hv_dim;
            float* S = st.ssm_state.data() + hv * hv_dim * hk_dim;

            const float beta = fast_sigmoid(b[hv]);
            const float gate = -std::exp(a_log[hv]) * fast_softplus(a[hv] + dt_bias[hv]);
            const float decay = std::exp(gate);

            for (size_t vi = 0; vi < hv_dim; ++vi) {
                float* s_row = S + vi * hk_dim;
#if defined(__ARM_NEON) || defined(__aarch64__)
                if (vi + 1 < hv_dim) {
                    const float* next_row = S + (vi + 1) * hk_dim;
                    __builtin_prefetch(next_row);
                    if (hk_dim > 16) __builtin_prefetch(next_row + 16);
                    if (hk_dim > 32) __builtin_prefetch(next_row + 32);
                    if (hk_dim > 48) __builtin_prefetch(next_row + 48);
                }
                const float32x4_t vdecay = vdupq_n_f32(decay);
                float32x4_t vp0 = vdupq_n_f32(0.0f);
                float32x4_t vp1 = vdupq_n_f32(0.0f);
                size_t ki = 0;
                for (; ki + 8 <= hk_dim; ki += 8) {
                    const float32x4_t sv0 = vmulq_f32(vld1q_f32(s_row + ki + 0), vdecay);
                    const float32x4_t sv1 = vmulq_f32(vld1q_f32(s_row + ki + 4), vdecay);
                    vst1q_f32(s_row + ki + 0, sv0);
                    vst1q_f32(s_row + ki + 4, sv1);
                    vp0 = vfmaq_f32(vp0, sv0, vld1q_f32(kh + ki + 0));
                    vp1 = vfmaq_f32(vp1, sv1, vld1q_f32(kh + ki + 4));
                }
                float32x4_t vp = vaddq_f32(vp0, vp1);
                for (; ki + 4 <= hk_dim; ki += 4) {
                    const float32x4_t sv = vmulq_f32(vld1q_f32(s_row + ki), vdecay);
                    vst1q_f32(s_row + ki, sv);
                    vp = vfmaq_f32(vp, sv, vld1q_f32(kh + ki));
                }
                float p = vaddvq_f32(vp);
                for (; ki < hk_dim; ++ki) {
                    s_row[ki] *= decay;
                    p += s_row[ki] * kh[ki];
                }
                const float delta = beta * (vh[vi] - p);
                const float32x4_t vdelta = vdupq_n_f32(delta);
                float32x4_t vo0 = vdupq_n_f32(0.0f);
                float32x4_t vo1 = vdupq_n_f32(0.0f);
                ki = 0;
                for (; ki + 8 <= hk_dim; ki += 8) {
                    const float32x4_t sv0 = vfmaq_f32(vld1q_f32(s_row + ki + 0), vdelta, vld1q_f32(kh + ki + 0));
                    const float32x4_t sv1 = vfmaq_f32(vld1q_f32(s_row + ki + 4), vdelta, vld1q_f32(kh + ki + 4));
                    vst1q_f32(s_row + ki + 0, sv0);
                    vst1q_f32(s_row + ki + 4, sv1);
                    vo0 = vfmaq_f32(vo0, sv0, vld1q_f32(qh + ki + 0));
                    vo1 = vfmaq_f32(vo1, sv1, vld1q_f32(qh + ki + 4));
                }
                float32x4_t vo = vaddq_f32(vo0, vo1);
                for (; ki + 4 <= hk_dim; ki += 4) {
                    const float32x4_t sv = vfmaq_f32(vld1q_f32(s_row + ki), vdelta, vld1q_f32(kh + ki));
                    vst1q_f32(s_row + ki, sv);
                    vo = vfmaq_f32(vo, sv, vld1q_f32(qh + ki));
                }
                float o = vaddvq_f32(vo);
                for (; ki < hk_dim; ++ki) {
                    s_row[ki] += delta * kh[ki];
                    o += s_row[ki] * qh[ki];
                }
#else
                float p = 0.0f;
                for (size_t ki = 0; ki < hk_dim; ++ki) {
                    s_row[ki] *= decay;
                    p += s_row[ki] * kh[ki];
                }
                const float delta = beta * (vh[vi] - p);
                float o = 0.0f;
                for (size_t ki = 0; ki < hk_dim; ++ki) {
                    s_row[ki] += delta * kh[ki];
                    o += s_row[ki] * qh[ki];
                }
#endif
                raw_out[vi] = o;
            }

            // Gated RMSNorm with standard (non-zero-centered) weight + SIGMOID gate (Qwen4!)
            float* fout = final_out + hv * hv_dim;
            rms_norm(raw_out, ssm_norm_w, fout, hv_dim, cfg_.rms_norm_eps, false);
            mul_sigmoid_inplace(fout, z + hv * hv_dim, hv_dim);
        }
    };

    if (cpu_pool_->size() > 1 && nv >= 4) {
        cpu_pool_->parallel_for(0, nv, run_heads);
    } else {
        run_heads(0, nv, 0);
    }
}

void Qwen4Model::run_gdn_token(size_t layer_idx, const float* cur, int, float* out, StageProfile* prof) {
    const auto t_proj0 = std::chrono::steady_clock::now();
    const LayerWeights& lw = layers_[layer_idx];

    const size_t H = cfg_.hidden_size;
    const size_t nk = cfg_.linear_num_key_heads;
    const size_t nv = cfg_.linear_num_value_heads;
    const size_t q_dim = nk * cfg_.linear_key_head_dim;
    const size_t v_dim = nv * cfg_.linear_value_head_dim;
    const size_t conv_dim = 2 * q_dim + v_dim;

    quantize_row_q8_0(cur, scratch_q8_.data(), scratch_d_.data(), H);

    const MatvecTask gdn_tasks[4] = {
        {lw.gdn_in_proj_qkv.dtype, lw.gdn_in_proj_qkv.data, sc_gdn_qkv_.data(), conv_dim},
        {lw.gdn_in_proj_z.dtype,   lw.gdn_in_proj_z.data,   sc_gdn_z_.data(),   v_dim},
        {lw.gdn_in_proj_a.dtype,   lw.gdn_in_proj_a.data,   sc_gdn_a_.data(),   nv},
        {lw.gdn_in_proj_b.dtype,   lw.gdn_in_proj_b.data,   sc_gdn_b_.data(),   nv},
    };
    matvec_multi(*cpu_pool_, gdn_tasks, 4, cur, scratch_q8_.data(), scratch_d_.data(), H);

    const auto t_st0 = std::chrono::steady_clock::now();
    if (prof) prof->gdn_proj_ms += std::chrono::duration<double, std::milli>(t_st0 - t_proj0).count();

    run_gdn_state_step(layer_idx, sc_gdn_qkv_.data(), sc_gdn_z_.data(),
                       sc_gdn_a_.data(), sc_gdn_b_.data(), sc_gdn_out_.data());

    const auto t_st1 = std::chrono::steady_clock::now();
    if (prof) prof->gdn_state_ms += std::chrono::duration<double, std::milli>(t_st1 - t_st0).count();

    quantize_row_q8_0(sc_gdn_out_.data(), scratch_q8_.data(), scratch_d_.data(), v_dim);
    matvec(*cpu_pool_, lw.gdn_out_proj.dtype, lw.gdn_out_proj.data, sc_gdn_out_.data(),
           scratch_q8_.data(), scratch_d_.data(), out, H, v_dim);
    if (prof) prof->gdn_proj_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_st1).count();
}

void Qwen4Model::run_gdn_batch(size_t layer_idx, const float* cur_batch, size_t n_tokens,
                               float* out_batch, StageProfile* prof) {
    if (n_tokens == 1) {
        run_gdn_token(layer_idx, cur_batch, 0, out_batch, prof);
        return;
    }
    const auto t_proj0 = std::chrono::steady_clock::now();
    const LayerWeights& lw = layers_[layer_idx];
    const size_t H = cfg_.hidden_size;
    const size_t nk = cfg_.linear_num_key_heads;
    const size_t nv = cfg_.linear_num_value_heads;
    const size_t q_dim = nk * cfg_.linear_key_head_dim;
    const size_t v_dim = nv * cfg_.linear_value_head_dim;
    const size_t conv_dim = 2 * q_dim + v_dim;

    const size_t nblk_h = (H + 31) / 32;
    const size_t q8_stride_h = nblk_h * 32;
    std::vector<int8_t> x_q8(n_tokens * q8_stride_h);
    std::vector<float> x_d(n_tokens * nblk_h);
    for (size_t t = 0; t < n_tokens; ++t) {
        quantize_row_q8_0(cur_batch + t * H, x_q8.data() + t * q8_stride_h, x_d.data() + t * nblk_h, H);
    }

    std::vector<float> qkv_b(n_tokens * conv_dim);
    std::vector<float> z_b(n_tokens * v_dim);
    std::vector<float> a_b(n_tokens * nv);
    std::vector<float> b_b(n_tokens * nv);

    matmul(*cpu_pool_, lw.gdn_in_proj_qkv.dtype, lw.gdn_in_proj_qkv.data, cur_batch, H,
           x_q8.data(), x_d.data(), q8_stride_h, nblk_h, qkv_b.data(), n_tokens, conv_dim, H);
    matmul(*cpu_pool_, lw.gdn_in_proj_z.dtype, lw.gdn_in_proj_z.data, cur_batch, H,
           x_q8.data(), x_d.data(), q8_stride_h, nblk_h, z_b.data(), n_tokens, v_dim, H);
    matmul(*cpu_pool_, lw.gdn_in_proj_a.dtype, lw.gdn_in_proj_a.data, cur_batch, H,
           x_q8.data(), x_d.data(), q8_stride_h, nblk_h, a_b.data(), n_tokens, nv, H);
    matmul(*cpu_pool_, lw.gdn_in_proj_b.dtype, lw.gdn_in_proj_b.data, cur_batch, H,
           x_q8.data(), x_d.data(), q8_stride_h, nblk_h, b_b.data(), n_tokens, nv, H);

    // Phase 6: keep the per-token projection outputs so rollback can replay only the
    // recurrent state update instead of re-running the projections.
    if (verify_capture_ && layer_idx < cap_qkv_.size()) {
        cap_qkv_[layer_idx] = qkv_b;
        cap_z_[layer_idx] = z_b;
        cap_a_[layer_idx] = a_b;
        cap_b_[layer_idx] = b_b;
    }

    const auto t_st0 = std::chrono::steady_clock::now();
    if (prof) prof->gdn_proj_ms += std::chrono::duration<double, std::milli>(t_st0 - t_proj0).count();

    std::vector<float> final_b(n_tokens * v_dim);
    for (size_t t = 0; t < n_tokens; ++t) {
        run_gdn_state_step(layer_idx,
                           qkv_b.data() + t * conv_dim,
                           z_b.data() + t * v_dim,
                           a_b.data() + t * nv,
                           b_b.data() + t * nv,
                           final_b.data() + t * v_dim);
    }

    const auto t_st1 = std::chrono::steady_clock::now();
    if (prof) prof->gdn_state_ms += std::chrono::duration<double, std::milli>(t_st1 - t_st0).count();

    const size_t nblk_v = (v_dim + 31) / 32;
    const size_t q8_stride_v = nblk_v * 32;
    std::vector<int8_t> f_q8(n_tokens * q8_stride_v);
    std::vector<float> f_d(n_tokens * nblk_v);
    for (size_t t = 0; t < n_tokens; ++t) {
        quantize_row_q8_0(final_b.data() + t * v_dim, f_q8.data() + t * q8_stride_v, f_d.data() + t * nblk_v, v_dim);
    }
    matmul(*cpu_pool_, lw.gdn_out_proj.dtype, lw.gdn_out_proj.data, final_b.data(), v_dim,
           f_q8.data(), f_d.data(), q8_stride_v, nblk_v, out_batch, n_tokens, H, v_dim);
    if (prof) prof->gdn_proj_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_st1).count();
}

static inline void precompute_rope_cs(const std::vector<float>& inv_freq, int pos,
                                      float* cos_out, float* sin_out) noexcept {
    const size_t half = inv_freq.size();
    const float pf = static_cast<float>(pos);
    for (size_t i = 0; i < half; ++i) {
        const float angle = pf * inv_freq[i];
        cos_out[i] = std::cos(angle);
        sin_out[i] = std::sin(angle);
    }
}

static inline void apply_rope_precomp(float* vec, const float* cos_t, const float* sin_t, size_t half) noexcept {
    size_t i = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
    for (; i + 4 <= half; i += 4) {
        const float32x4_t vc = vld1q_f32(cos_t + i);
        const float32x4_t vs = vld1q_f32(sin_t + i);
        const float32x4_t x0 = vld1q_f32(vec + i);
        const float32x4_t x1 = vld1q_f32(vec + i + half);
        vst1q_f32(vec + i,        vfmsq_f32(vmulq_f32(x0, vc), x1, vs));
        vst1q_f32(vec + i + half, vfmaq_f32(vmulq_f32(x1, vc), x0, vs));
    }
#endif
    for (; i < half; ++i) {
        const float c = cos_t[i];
        const float s = sin_t[i];
        const float x0 = vec[i];
        const float x1 = vec[i + half];
        vec[i]        = x0 * c - x1 * s;
        vec[i + half] = x1 * c + x0 * s;
    }
}

static inline void apply_rope_cached(float* vec, const std::vector<float>& inv_freq, int pos) noexcept {
    const size_t half = inv_freq.size();
    if (half <= 64) {
        float cos_b[64], sin_b[64];
        precompute_rope_cs(inv_freq, pos, cos_b, sin_b);
        apply_rope_precomp(vec, cos_b, sin_b, half);
    } else {
        std::vector<float> cos_b(half), sin_b(half);
        precompute_rope_cs(inv_freq, pos, cos_b.data(), sin_b.data());
        apply_rope_precomp(vec, cos_b.data(), sin_b.data(), half);
    }
}

static inline float dot_f32_f32_neon(const float* a, const float* b, size_t n) noexcept {
    size_t d = 0;
#if defined(__aarch64__)
    float32x4_t s0 = vdupq_n_f32(0.0f);
    float32x4_t s1 = vdupq_n_f32(0.0f);
    float32x4_t s2 = vdupq_n_f32(0.0f);
    float32x4_t s3 = vdupq_n_f32(0.0f);
    for (; d + 16 <= n; d += 16) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + d),      vld1q_f32(b + d));
        s1 = vfmaq_f32(s1, vld1q_f32(a + d + 4),  vld1q_f32(b + d + 4));
        s2 = vfmaq_f32(s2, vld1q_f32(a + d + 8),  vld1q_f32(b + d + 8));
        s3 = vfmaq_f32(s3, vld1q_f32(a + d + 12), vld1q_f32(b + d + 12));
    }
    for (; d + 8 <= n; d += 8) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + d),     vld1q_f32(b + d));
        s1 = vfmaq_f32(s1, vld1q_f32(a + d + 4), vld1q_f32(b + d + 4));
    }
    float acc = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
#else
    float acc = 0.0f;
#endif
    for (; d < n; ++d) acc += a[d] * b[d];
    return acc;
}

static inline void dot2_f32_f32(const float* q0, const float* q1, const float* k, size_t n,
                                float& out0, float& out1) noexcept {
    size_t d = 0;
#if defined(__aarch64__)
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
    float32x4_t b0 = vdupq_n_f32(0.0f), b1 = vdupq_n_f32(0.0f);
    for (; d + 8 <= n; d += 8) {
        const float32x4_t k0 = vld1q_f32(k + d);
        const float32x4_t k1 = vld1q_f32(k + d + 4);
        a0 = vfmaq_f32(a0, vld1q_f32(q0 + d),     k0);
        a1 = vfmaq_f32(a1, vld1q_f32(q0 + d + 4), k1);
        b0 = vfmaq_f32(b0, vld1q_f32(q1 + d),     k0);
        b1 = vfmaq_f32(b1, vld1q_f32(q1 + d + 4), k1);
    }
    float acc0 = vaddvq_f32(vaddq_f32(a0, a1));
    float acc1 = vaddvq_f32(vaddq_f32(b0, b1));
#else
    float acc0 = 0.0f, acc1 = 0.0f;
#endif
    for (; d < n; ++d) {
        const float kv = k[d];
        acc0 += q0[d] * kv;
        acc1 += q1[d] * kv;
    }
    out0 = acc0;
    out1 = acc1;
}

static inline void accum_v_f32_1head(float* oh, const float* v_base, size_t kv_stride, size_t hk_off,
                                     const size_t* sel, const float* w, size_t n_sel, size_t h_dim) noexcept {
    size_t si = 0;
#if defined(__aarch64__)
    for (; si + 4 <= n_sel; si += 4) {
        const float* v0 = v_base + sel[si + 0] * kv_stride + hk_off;
        const float* v1 = v_base + sel[si + 1] * kv_stride + hk_off;
        const float* v2 = v_base + sel[si + 2] * kv_stride + hk_off;
        const float* v3 = v_base + sel[si + 3] * kv_stride + hk_off;
        const float32x4_t w0 = vdupq_n_f32(w[si + 0]);
        const float32x4_t w1 = vdupq_n_f32(w[si + 1]);
        const float32x4_t w2 = vdupq_n_f32(w[si + 2]);
        const float32x4_t w3 = vdupq_n_f32(w[si + 3]);
        size_t d = 0;
        for (; d + 8 <= h_dim; d += 8) {
            float32x4_t o_lo = vld1q_f32(oh + d);
            float32x4_t o_hi = vld1q_f32(oh + d + 4);
            o_lo = vfmaq_f32(o_lo, w0, vld1q_f32(v0 + d));
            o_hi = vfmaq_f32(o_hi, w0, vld1q_f32(v0 + d + 4));
            o_lo = vfmaq_f32(o_lo, w1, vld1q_f32(v1 + d));
            o_hi = vfmaq_f32(o_hi, w1, vld1q_f32(v1 + d + 4));
            o_lo = vfmaq_f32(o_lo, w2, vld1q_f32(v2 + d));
            o_hi = vfmaq_f32(o_hi, w2, vld1q_f32(v2 + d + 4));
            o_lo = vfmaq_f32(o_lo, w3, vld1q_f32(v3 + d));
            o_hi = vfmaq_f32(o_hi, w3, vld1q_f32(v3 + d + 4));
            vst1q_f32(oh + d,     o_lo);
            vst1q_f32(oh + d + 4, o_hi);
        }
        for (; d < h_dim; ++d) {
            oh[d] += w[si + 0] * v0[d] + w[si + 1] * v1[d]
                   + w[si + 2] * v2[d] + w[si + 3] * v3[d];
        }
    }
#endif
    for (; si < n_sel; ++si) {
        const float* vt = v_base + sel[si] * kv_stride + hk_off;
        const float wt = w[si];
        size_t d = 0;
#if defined(__aarch64__)
        const float32x4_t vw = vdupq_n_f32(wt);
        for (; d + 8 <= h_dim; d += 8) {
            vst1q_f32(oh + d,     vfmaq_f32(vld1q_f32(oh + d),     vw, vld1q_f32(vt + d)));
            vst1q_f32(oh + d + 4, vfmaq_f32(vld1q_f32(oh + d + 4), vw, vld1q_f32(vt + d + 4)));
        }
#endif
        for (; d < h_dim; ++d) oh[d] += wt * vt[d];
    }
}

static inline void accum_v_f32_2head(float* oh0, float* oh1,
                                     const float* v_base, size_t kv_stride, size_t hk_off,
                                     const size_t* sel, const float* w0_arr, const float* w1_arr,
                                     size_t n_sel, size_t h_dim) noexcept {
    size_t si = 0;
#if defined(__aarch64__)
    for (; si + 4 <= n_sel; si += 4) {
        const float* vp0 = v_base + sel[si + 0] * kv_stride + hk_off;
        const float* vp1 = v_base + sel[si + 1] * kv_stride + hk_off;
        const float* vp2 = v_base + sel[si + 2] * kv_stride + hk_off;
        const float* vp3 = v_base + sel[si + 3] * kv_stride + hk_off;
        const float32x4_t a0 = vdupq_n_f32(w0_arr[si + 0]);
        const float32x4_t a1 = vdupq_n_f32(w0_arr[si + 1]);
        const float32x4_t a2 = vdupq_n_f32(w0_arr[si + 2]);
        const float32x4_t a3 = vdupq_n_f32(w0_arr[si + 3]);
        const float32x4_t b0 = vdupq_n_f32(w1_arr[si + 0]);
        const float32x4_t b1 = vdupq_n_f32(w1_arr[si + 1]);
        const float32x4_t b2 = vdupq_n_f32(w1_arr[si + 2]);
        const float32x4_t b3 = vdupq_n_f32(w1_arr[si + 3]);
        size_t d = 0;
        for (; d + 8 <= h_dim; d += 8) {
            const float32x4_t r0l = vld1q_f32(vp0 + d), r0h = vld1q_f32(vp0 + d + 4);
            const float32x4_t r1l = vld1q_f32(vp1 + d), r1h = vld1q_f32(vp1 + d + 4);
            const float32x4_t r2l = vld1q_f32(vp2 + d), r2h = vld1q_f32(vp2 + d + 4);
            const float32x4_t r3l = vld1q_f32(vp3 + d), r3h = vld1q_f32(vp3 + d + 4);

            float32x4_t o0l = vld1q_f32(oh0 + d), o0h = vld1q_f32(oh0 + d + 4);
            o0l = vfmaq_f32(o0l, a0, r0l); o0h = vfmaq_f32(o0h, a0, r0h);
            o0l = vfmaq_f32(o0l, a1, r1l); o0h = vfmaq_f32(o0h, a1, r1h);
            o0l = vfmaq_f32(o0l, a2, r2l); o0h = vfmaq_f32(o0h, a2, r2h);
            o0l = vfmaq_f32(o0l, a3, r3l); o0h = vfmaq_f32(o0h, a3, r3h);
            vst1q_f32(oh0 + d, o0l); vst1q_f32(oh0 + d + 4, o0h);

            float32x4_t o1l = vld1q_f32(oh1 + d), o1h = vld1q_f32(oh1 + d + 4);
            o1l = vfmaq_f32(o1l, b0, r0l); o1h = vfmaq_f32(o1h, b0, r0h);
            o1l = vfmaq_f32(o1l, b1, r1l); o1h = vfmaq_f32(o1h, b1, r1h);
            o1l = vfmaq_f32(o1l, b2, r2l); o1h = vfmaq_f32(o1h, b2, r2h);
            o1l = vfmaq_f32(o1l, b3, r3l); o1h = vfmaq_f32(o1h, b3, r3h);
            vst1q_f32(oh1 + d, o1l); vst1q_f32(oh1 + d + 4, o1h);
        }
        for (; d < h_dim; ++d) {
            const float x0 = vp0[d], x1 = vp1[d], x2 = vp2[d], x3 = vp3[d];
            oh0[d] += w0_arr[si] * x0 + w0_arr[si + 1] * x1 + w0_arr[si + 2] * x2 + w0_arr[si + 3] * x3;
            oh1[d] += w1_arr[si] * x0 + w1_arr[si + 1] * x1 + w1_arr[si + 2] * x2 + w1_arr[si + 3] * x3;
        }
    }
#endif
    for (; si < n_sel; ++si) {
        const float* vt = v_base + sel[si] * kv_stride + hk_off;
        const float wa = w0_arr[si];
        const float wb = w1_arr[si];
        size_t d = 0;
#if defined(__aarch64__)
        const float32x4_t vwa = vdupq_n_f32(wa);
        const float32x4_t vwb = vdupq_n_f32(wb);
        for (; d + 8 <= h_dim; d += 8) {
            const float32x4_t rl = vld1q_f32(vt + d);
            const float32x4_t rh = vld1q_f32(vt + d + 4);
            vst1q_f32(oh0 + d,     vfmaq_f32(vld1q_f32(oh0 + d),     vwa, rl));
            vst1q_f32(oh0 + d + 4, vfmaq_f32(vld1q_f32(oh0 + d + 4), vwa, rh));
            vst1q_f32(oh1 + d,     vfmaq_f32(vld1q_f32(oh1 + d),     vwb, rl));
            vst1q_f32(oh1 + d + 4, vfmaq_f32(vld1q_f32(oh1 + d + 4), vwb, rh));
        }
#endif
        for (; d < h_dim; ++d) {
            const float x = vt[d];
            oh0[d] += wa * x;
            oh1[d] += wb * x;
        }
    }
}

void Qwen4Model::qsa_select_tokens(const QsaLayerState& st, const float* q_idx, size_t total_len,
                                   std::vector<size_t>& selected_tokens,
                                   std::vector<std::pair<float, size_t>>& scores) const {
    const size_t idx_nh = cfg_.indexer_n_heads;
    const size_t idx_dim = cfg_.indexer_head_dim;
    const size_t kpool = cfg_.indexer_compress_ratio;
    const size_t num_complete_blocks = total_len / kpool;
    const size_t max_top_blocks = cfg_.indexer_budget / kpool;

    if (num_complete_blocks <= max_top_blocks) {
        selected_tokens.resize(total_len);
        std::iota(selected_tokens.begin(), selected_tokens.end(), 0);
        return;
    }

    const float inv_sqrt_idx = 1.0f / std::sqrt(static_cast<float>(idx_dim));
    scores.resize(num_complete_blocks);
    for (size_t p = 0; p < num_complete_blocks; ++p) {
        const float* kp = st.idx_k_pooled.data() + p * idx_dim;
        float sc = 0.0f;
        for (size_t h = 0; h < idx_nh; ++h) {
            const float dot = dot_f32_f32_neon(q_idx + h * idx_dim, kp, idx_dim);
            if (dot > 0.0f) sc += dot;
        }
        scores[p] = {sc * inv_sqrt_idx, p};
    }
    std::partial_sort(scores.begin(), scores.begin() + static_cast<ptrdiff_t>(max_top_blocks),
                      scores.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
    selected_tokens.clear();
    selected_tokens.reserve(max_top_blocks * kpool + (total_len - num_complete_blocks * kpool));
    for (size_t i = 0; i < max_top_blocks; ++i) {
        const size_t b_id = scores[i].second;
        for (size_t m = 0; m < kpool; ++m) selected_tokens.push_back(b_id * kpool + m);
    }
    for (size_t t = num_complete_blocks * kpool; t < total_len; ++t) {
        selected_tokens.push_back(t);
    }
    std::sort(selected_tokens.begin(), selected_tokens.end());
}

void Qwen4Model::qsa_compute_heads(const QsaLayerState& st, const float* q_heads, const float* q_full,
                                   const size_t* sel, size_t n_sel, size_t hs, size_t he,
                                   float* scores_buf, float* attn_out) const {
    const size_t n_h = cfg_.num_attention_heads;
    const size_t n_kv = cfg_.num_key_value_heads;
    const size_t h_dim = cfg_.head_dim;
    const size_t q_per_kv = n_h / n_kv;
    const size_t kv_stride = n_kv * h_dim;
    const float kq_scale = 1.0f / std::sqrt(static_cast<float>(h_dim));
    const float* k_base = st.k_cache.data();
    const float* v_base = st.v_cache.data();

    std::fill(attn_out + hs * h_dim, attn_out + he * h_dim, 0.0f);
    float* sc0 = scores_buf;
    float* sc1 = scores_buf + n_sel;

    for (size_t h = hs; h < he;) {
        const size_t hk = h / q_per_kv;
        const size_t hk_off = hk * h_dim;
        if (h + 1 < he && ((h + 1) / q_per_kv) == hk) {
            const float* q0 = q_heads + h * h_dim;
            const float* q1 = q_heads + (h + 1) * h_dim;
            for (size_t si = 0; si < n_sel; ++si) {
                const float* kt = k_base + sel[si] * kv_stride + hk_off;
                float d0 = 0.0f, d1 = 0.0f;
                dot2_f32_f32(q0, q1, kt, h_dim, d0, d1);
                sc0[si] = d0 * kq_scale;
                sc1[si] = d1 * kq_scale;
            }
            softmax_inplace(sc0, n_sel);
            softmax_inplace(sc1, n_sel);
            float* oh0 = attn_out + h * h_dim;
            float* oh1 = attn_out + (h + 1) * h_dim;
            accum_v_f32_2head(oh0, oh1, v_base, kv_stride, hk_off, sel, sc0, sc1, n_sel, h_dim);
            mul_sigmoid_inplace(oh0, q_full + h * 2 * h_dim + h_dim, h_dim);
            mul_sigmoid_inplace(oh1, q_full + (h + 1) * 2 * h_dim + h_dim, h_dim);
            h += 2;
        } else {
            const float* qh = q_heads + h * h_dim;
            for (size_t si = 0; si < n_sel; ++si) {
                const float* kt = k_base + sel[si] * kv_stride + hk_off;
                sc0[si] = dot_f32_f32_neon(qh, kt, h_dim) * kq_scale;
            }
            softmax_inplace(sc0, n_sel);
            float* oh = attn_out + h * h_dim;
            accum_v_f32_1head(oh, v_base, kv_stride, hk_off, sel, sc0, n_sel, h_dim);
            mul_sigmoid_inplace(oh, q_full + h * 2 * h_dim + h_dim, h_dim);
            h += 1;
        }
    }
}

void Qwen4Model::run_qsa_attn_step(size_t layer_idx, int pos, float* qk_idx_buf, const float* q_full,
                                     float* k_cur, const float* v_cur, float* attn_out) {
    qsa_attn_step_impl(layers_[layer_idx], qsa_states_[layer_idx], pos, qk_idx_buf, q_full,
                       k_cur, v_cur, attn_out);
}

void Qwen4Model::qsa_attn_step_impl(const LayerWeights& lw, QsaLayerState& st, int pos,
                                     float* qk_idx_buf, const float* q_full,
                                     float* k_cur, const float* v_cur, float* attn_out) {
    const size_t n_h = cfg_.num_attention_heads;
    const size_t n_kv = cfg_.num_key_value_heads;
    const size_t h_dim = cfg_.head_dim;
    const size_t idx_nh = cfg_.indexer_n_heads;
    const size_t idx_dim = cfg_.indexer_head_dim;
    const size_t kpool = cfg_.indexer_compress_ratio;
    const size_t idx_half = idx_rope_inv_freq_.size();
    const size_t rope_half = rope_inv_freq_.size();

    float* q_idx = qk_idx_buf;
    const float* k_raw = qk_idx_buf + idx_nh * idx_dim;
    st.idx_k_raw.insert(st.idx_k_raw.end(), k_raw, k_raw + idx_dim);

    const float* w_iq_norm = static_cast<const float*>(lw.qsa_idx_q_norm.data);
    const float* w_ik_norm = static_cast<const float*>(lw.qsa_idx_k_norm.data);
    float idx_cos[64], idx_sin[64];
    std::vector<float> idx_cos_dyn, idx_sin_dyn;
    float* icos = idx_cos;
    float* isin = idx_sin;
    if (idx_half > 64) {
        idx_cos_dyn.resize(idx_half);
        idx_sin_dyn.resize(idx_half);
        icos = idx_cos_dyn.data();
        isin = idx_sin_dyn.data();
    }
    precompute_rope_cs(idx_rope_inv_freq_, pos, icos, isin);
    for (size_t h = 0; h < idx_nh; ++h) {
        float* qh = q_idx + h * idx_dim;
        rms_norm(qh, w_iq_norm, qh, idx_dim, cfg_.rms_norm_eps, true);
        apply_rope_precomp(qh, icos, isin, idx_half);
    }

    const size_t total_len = static_cast<size_t>(pos) + 1;
    if (total_len % kpool == 0) {
        const size_t blk_start = total_len - kpool;
        sc_qsa_pooled_.assign(idx_dim, 0.0f);
        for (size_t m = 0; m < kpool; ++m) {
            const float* kr = st.idx_k_raw.data() + (blk_start + m) * idx_dim;
            for (size_t d = 0; d < idx_dim; ++d) sc_qsa_pooled_[d] += kr[d];
        }
        const float inv_p = 1.0f / static_cast<float>(kpool);
        for (size_t d = 0; d < idx_dim; ++d) sc_qsa_pooled_[d] *= inv_p;
        rms_norm(sc_qsa_pooled_.data(), w_ik_norm, sc_qsa_pooled_.data(), idx_dim, cfg_.rms_norm_eps, true);
        apply_rope_cached(sc_qsa_pooled_.data(), idx_rope_inv_freq_, static_cast<int>(blk_start));
        st.idx_k_pooled.insert(st.idx_k_pooled.end(), sc_qsa_pooled_.begin(), sc_qsa_pooled_.end());
    }

    qsa_select_tokens(st, q_idx, total_len, sc_qsa_sel_, sc_qsa_idx_scores_);

    const float* w_qn = static_cast<const float*>(lw.qsa_q_norm.data);
    const float* w_kn = static_cast<const float*>(lw.qsa_k_norm.data);
    float* q_heads = sc_qsa_qh_.data();

    float rope_cos[64], rope_sin[64];
    std::vector<float> rope_cos_dyn, rope_sin_dyn;
    float* rcos = rope_cos;
    float* rsin = rope_sin;
    if (rope_half > 64) {
        rope_cos_dyn.resize(rope_half);
        rope_sin_dyn.resize(rope_half);
        rcos = rope_cos_dyn.data();
        rsin = rope_sin_dyn.data();
    }
    precompute_rope_cs(rope_inv_freq_, pos, rcos, rsin);

    for (size_t h = 0; h < n_h; ++h) {
        const float* src_q = q_full + h * 2 * h_dim;
        float* dst_q = q_heads + h * h_dim;
        rms_norm(src_q, w_qn, dst_q, h_dim, cfg_.rms_norm_eps, true);
        apply_rope_precomp(dst_q, rcos, rsin, rope_half);
    }

    for (size_t hk = 0; hk < n_kv; ++hk) {
        float* dst_k = k_cur + hk * h_dim;
        rms_norm(dst_k, w_kn, dst_k, h_dim, cfg_.rms_norm_eps, true);
        apply_rope_precomp(dst_k, rcos, rsin, rope_half);
    }

    const size_t kv_dim = n_kv * h_dim;
    const size_t old_kv = st.k_cache.size();
    st.k_cache.resize(old_kv + kv_dim);
    st.v_cache.resize(old_kv + kv_dim);
    std::memcpy(st.k_cache.data() + old_kv, k_cur, kv_dim * sizeof(float));
    std::memcpy(st.v_cache.data() + old_kv, v_cur, kv_dim * sizeof(float));

    const size_t n_sel = sc_qsa_sel_.size();
    const size_t n_threads = cpu_pool_ ? static_cast<size_t>(std::max(1, cpu_pool_->size())) : 1u;
    const size_t need_scores = n_threads * 2u * n_sel;
    if (sc_qsa_scores_.size() < need_scores) sc_qsa_scores_.resize(need_scores);

    if (n_sel >= 32 && n_threads > 1) {
        cpu_pool_->parallel_for(0, n_h, [&](size_t hs, size_t he, int tid) {
            float* t_scores = sc_qsa_scores_.data() + static_cast<size_t>(tid) * 2u * n_sel;
            qsa_compute_heads(st, q_heads, q_full, sc_qsa_sel_.data(), n_sel, hs, he, t_scores, attn_out);
        });
    } else {
        qsa_compute_heads(st, q_heads, q_full, sc_qsa_sel_.data(), n_sel, 0, n_h,
                          sc_qsa_scores_.data(), attn_out);
    }
}

void Qwen4Model::run_qsa_token(size_t layer_idx, const float* cur, int pos, float* out, StageProfile* prof) {
    qsa_token_impl(layers_[layer_idx], qsa_states_[layer_idx], cur, pos, out, prof);
}

void Qwen4Model::qsa_token_impl(const LayerWeights& lw, QsaLayerState& st, const float* cur, int pos,
                                float* out, StageProfile* prof) {
    const auto t_qproj0 = std::chrono::steady_clock::now();

    const size_t H = cfg_.hidden_size;
    const size_t n_h = cfg_.num_attention_heads;
    const size_t n_kv = cfg_.num_key_value_heads;
    const size_t h_dim = cfg_.head_dim;
    const size_t qk_idx_rows = static_cast<size_t>(cfg_.indexer_n_heads + 1) * cfg_.indexer_head_dim;

    quantize_row_q8_0(cur, scratch_q8_.data(), scratch_d_.data(), H);

    const MatvecTask qsa_tasks[4] = {
        {lw.qsa_idx_qk_proj.dtype, lw.qsa_idx_qk_proj.data, sc_qsa_idx_.data(), qk_idx_rows},
        {lw.qsa_q_proj.dtype,      lw.qsa_q_proj.data,      sc_qsa_qf_.data(),  n_h * 2 * h_dim},
        {lw.qsa_k_proj.dtype,      lw.qsa_k_proj.data,      sc_qsa_k_.data(),   n_kv * h_dim},
        {lw.qsa_v_proj.dtype,      lw.qsa_v_proj.data,      sc_qsa_v_.data(),   n_kv * h_dim},
    };
    matvec_multi(*cpu_pool_, qsa_tasks, 4, cur, scratch_q8_.data(), scratch_d_.data(), H);

    const auto t_a0 = std::chrono::steady_clock::now();
    if (prof) prof->qsa_proj_ms += std::chrono::duration<double, std::milli>(t_a0 - t_qproj0).count();

    qsa_attn_step_impl(lw, st, pos, sc_qsa_idx_.data(), sc_qsa_qf_.data(),
                       sc_qsa_k_.data(), sc_qsa_v_.data(), sc_qsa_ao_.data());

    const auto t_oq0 = std::chrono::steady_clock::now();
    if (prof) prof->qsa_attn_ms += std::chrono::duration<double, std::milli>(t_oq0 - t_a0).count();

    quantize_row_q8_0(sc_qsa_ao_.data(), scratch_q8_.data(), scratch_d_.data(), n_h * h_dim);
    matvec(*cpu_pool_, lw.qsa_o_proj.dtype, lw.qsa_o_proj.data, sc_qsa_ao_.data(),
           scratch_q8_.data(), scratch_d_.data(), out, H, n_h * h_dim);
    if (prof) prof->qsa_proj_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_oq0).count();
}

void Qwen4Model::run_qsa_batch(size_t layer_idx, const float* cur_batch, int start_pos, size_t n_tokens,
                               float* out_batch, StageProfile* prof) {
    if (n_tokens == 1) {
        run_qsa_token(layer_idx, cur_batch, start_pos, out_batch, prof);
        return;
    }
    const auto t_qproj0 = std::chrono::steady_clock::now();
    const LayerWeights& lw = layers_[layer_idx];
    const size_t H = cfg_.hidden_size;
    const size_t n_h = cfg_.num_attention_heads;
    const size_t n_kv = cfg_.num_key_value_heads;
    const size_t h_dim = cfg_.head_dim;
    const size_t qk_idx_rows = static_cast<size_t>(cfg_.indexer_n_heads + 1) * cfg_.indexer_head_dim;
    const size_t qf_dim = n_h * 2 * h_dim;
    const size_t kv_dim = n_kv * h_dim;
    const size_t ao_dim = n_h * h_dim;

    const size_t nblk_h = (H + 31) / 32;
    const size_t q8_stride_h = nblk_h * 32;
    std::vector<int8_t> x_q8(n_tokens * q8_stride_h);
    std::vector<float> x_d(n_tokens * nblk_h);
    for (size_t t = 0; t < n_tokens; ++t) {
        quantize_row_q8_0(cur_batch + t * H, x_q8.data() + t * q8_stride_h, x_d.data() + t * nblk_h, H);
    }

    std::vector<float> idx_b(n_tokens * qk_idx_rows);
    std::vector<float> qf_b(n_tokens * qf_dim);
    std::vector<float> k_b(n_tokens * kv_dim);
    std::vector<float> v_b(n_tokens * kv_dim);

    matmul(*cpu_pool_, lw.qsa_idx_qk_proj.dtype, lw.qsa_idx_qk_proj.data, cur_batch, H,
           x_q8.data(), x_d.data(), q8_stride_h, nblk_h, idx_b.data(), n_tokens, qk_idx_rows, H);
    matmul(*cpu_pool_, lw.qsa_q_proj.dtype, lw.qsa_q_proj.data, cur_batch, H,
           x_q8.data(), x_d.data(), q8_stride_h, nblk_h, qf_b.data(), n_tokens, qf_dim, H);
    matmul(*cpu_pool_, lw.qsa_k_proj.dtype, lw.qsa_k_proj.data, cur_batch, H,
           x_q8.data(), x_d.data(), q8_stride_h, nblk_h, k_b.data(), n_tokens, kv_dim, H);
    matmul(*cpu_pool_, lw.qsa_v_proj.dtype, lw.qsa_v_proj.data, cur_batch, H,
           x_q8.data(), x_d.data(), q8_stride_h, nblk_h, v_b.data(), n_tokens, kv_dim, H);

    const auto t_a0 = std::chrono::steady_clock::now();
    if (prof) prof->qsa_proj_ms += std::chrono::duration<double, std::milli>(t_a0 - t_qproj0).count();

    std::vector<float> ao_b(n_tokens * ao_dim);
    if (n_tokens <= 8) {
        for (size_t t = 0; t < n_tokens; ++t) {
            run_qsa_attn_step(layer_idx,
                              start_pos + static_cast<int>(t),
                              idx_b.data() + t * qk_idx_rows,
                              qf_b.data() + t * qf_dim,
                              k_b.data() + t * kv_dim,
                              v_b.data() + t * kv_dim,
                              ao_b.data() + t * ao_dim);
        }
    } else {
        QsaLayerState& st = qsa_states_[layer_idx];
        const size_t idx_nh = cfg_.indexer_n_heads;
        const size_t idx_dim = cfg_.indexer_head_dim;
        const size_t kpool = cfg_.indexer_compress_ratio;
        const size_t idx_half = idx_rope_inv_freq_.size();
        const size_t rope_half = rope_inv_freq_.size();
        const float* w_iq_norm = static_cast<const float*>(lw.qsa_idx_q_norm.data);
        const float* w_ik_norm = static_cast<const float*>(lw.qsa_idx_k_norm.data);
        const float* w_qn = static_cast<const float*>(lw.qsa_q_norm.data);
        const float* w_kn = static_cast<const float*>(lw.qsa_k_norm.data);

        const size_t old_idx = st.idx_k_raw.size();
        st.idx_k_raw.resize(old_idx + n_tokens * idx_dim);
        const size_t old_kv = st.k_cache.size();
        st.k_cache.resize(old_kv + n_tokens * kv_dim);
        st.v_cache.resize(old_kv + n_tokens * kv_dim);

        float idx_cos[64], idx_sin[64], rope_cos[64], rope_sin[64];
        std::vector<float> idx_cos_dyn, idx_sin_dyn, rope_cos_dyn, rope_sin_dyn;
        float *icos = idx_cos, *isin = idx_sin, *rcos = rope_cos, *rsin = rope_sin;
        if (idx_half > 64) {
            idx_cos_dyn.resize(idx_half); idx_sin_dyn.resize(idx_half);
            icos = idx_cos_dyn.data(); isin = idx_sin_dyn.data();
        }
        if (rope_half > 64) {
            rope_cos_dyn.resize(rope_half); rope_sin_dyn.resize(rope_half);
            rcos = rope_cos_dyn.data(); rsin = rope_sin_dyn.data();
        }

        // Sequential prep pass: norm+RoPE idx Q and K, pool indexer blocks, convert K/V to FP16.
        for (size_t t = 0; t < n_tokens; ++t) {
            const int pos = start_pos + static_cast<int>(t);
            const size_t total_len = static_cast<size_t>(pos) + 1;
            float* q_idx = idx_b.data() + t * qk_idx_rows;
            const float* k_raw = q_idx + idx_nh * idx_dim;
            std::memcpy(st.idx_k_raw.data() + old_idx + t * idx_dim, k_raw, idx_dim * sizeof(float));

            precompute_rope_cs(idx_rope_inv_freq_, pos, icos, isin);
            for (size_t h = 0; h < idx_nh; ++h) {
                float* qh = q_idx + h * idx_dim;
                rms_norm(qh, w_iq_norm, qh, idx_dim, cfg_.rms_norm_eps, true);
                apply_rope_precomp(qh, icos, isin, idx_half);
            }

            if (total_len % kpool == 0) {
                const size_t blk_start = total_len - kpool;
                sc_qsa_pooled_.assign(idx_dim, 0.0f);
                for (size_t m = 0; m < kpool; ++m) {
                    const float* kr = st.idx_k_raw.data() + (blk_start + m) * idx_dim;
                    for (size_t d = 0; d < idx_dim; ++d) sc_qsa_pooled_[d] += kr[d];
                }
                const float inv_p = 1.0f / static_cast<float>(kpool);
                for (size_t d = 0; d < idx_dim; ++d) sc_qsa_pooled_[d] *= inv_p;
                rms_norm(sc_qsa_pooled_.data(), w_ik_norm, sc_qsa_pooled_.data(), idx_dim, cfg_.rms_norm_eps, true);
                apply_rope_cached(sc_qsa_pooled_.data(), idx_rope_inv_freq_, static_cast<int>(blk_start));
                st.idx_k_pooled.insert(st.idx_k_pooled.end(), sc_qsa_pooled_.begin(), sc_qsa_pooled_.end());
            }

            precompute_rope_cs(rope_inv_freq_, pos, rcos, rsin);
            float* k_cur = k_b.data() + t * kv_dim;
            for (size_t hk = 0; hk < n_kv; ++hk) {
                float* dst_k = k_cur + hk * h_dim;
                rms_norm(dst_k, w_kn, dst_k, h_dim, cfg_.rms_norm_eps, true);
                apply_rope_precomp(dst_k, rcos, rsin, rope_half);
            }
            std::memcpy(st.k_cache.data() + old_kv + t * kv_dim, k_cur, kv_dim * sizeof(float));
            std::memcpy(st.v_cache.data() + old_kv + t * kv_dim, v_b.data() + t * kv_dim, kv_dim * sizeof(float));
        }

        // Parallel causal attention pass with folded token bijection for balanced triangular work.
        const size_t max_len = static_cast<size_t>(std::max(0, start_pos)) + n_tokens;
        cpu_pool_->parallel_for(0, n_tokens, [&](size_t is, size_t ie, int) {
            std::vector<float> qh(n_h * h_dim);
            std::vector<size_t> sel;
            std::vector<std::pair<float, size_t>> idx_sc;
            std::vector<float> att_sc(2u * max_len);
            float w_rcos[64], w_rsin[64];
            std::vector<float> w_rcos_dyn, w_rsin_dyn;
            float* trcos = w_rcos;
            float* trsin = w_rsin;
            if (rope_half > 64) {
                w_rcos_dyn.resize(rope_half); w_rsin_dyn.resize(rope_half);
                trcos = w_rcos_dyn.data(); trsin = w_rsin_dyn.data();
            }

            for (size_t i = is; i < ie; ++i) {
                const size_t t = (i & 1u) ? (n_tokens - 1u - (i >> 1u)) : (i >> 1u);
                const int pos = start_pos + static_cast<int>(t);
                const size_t total_len = static_cast<size_t>(pos) + 1;
                const float* q_full = qf_b.data() + t * qf_dim;

                precompute_rope_cs(rope_inv_freq_, pos, trcos, trsin);
                for (size_t h = 0; h < n_h; ++h) {
                    const float* src_q = q_full + h * 2 * h_dim;
                    float* dst_q = qh.data() + h * h_dim;
                    rms_norm(src_q, w_qn, dst_q, h_dim, cfg_.rms_norm_eps, true);
                    apply_rope_precomp(dst_q, trcos, trsin, rope_half);
                }

                qsa_select_tokens(st, idx_b.data() + t * qk_idx_rows, total_len, sel, idx_sc);
                const size_t n_sel = sel.size();
                if (att_sc.size() < 2u * n_sel) att_sc.resize(2u * n_sel);
                qsa_compute_heads(st, qh.data(), q_full, sel.data(), n_sel, 0, n_h,
                                  att_sc.data(), ao_b.data() + t * ao_dim);
            }
        });
    }

    const auto t_oq0 = std::chrono::steady_clock::now();
    if (prof) prof->qsa_attn_ms += std::chrono::duration<double, std::milli>(t_oq0 - t_a0).count();

    const size_t nblk_ao = (ao_dim + 31) / 32;
    const size_t q8_stride_ao = nblk_ao * 32;
    std::vector<int8_t> ao_q8(n_tokens * q8_stride_ao);
    std::vector<float> ao_d(n_tokens * nblk_ao);
    for (size_t t = 0; t < n_tokens; ++t) {
        quantize_row_q8_0(ao_b.data() + t * ao_dim, ao_q8.data() + t * q8_stride_ao, ao_d.data() + t * nblk_ao, ao_dim);
    }
    matmul(*cpu_pool_, lw.qsa_o_proj.dtype, lw.qsa_o_proj.data, ao_b.data(), ao_dim,
           ao_q8.data(), ao_d.data(), q8_stride_ao, nblk_ao, out_batch, n_tokens, H, ao_dim);
    if (prof) prof->qsa_proj_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_oq0).count();
}

void Qwen4Model::qsa_kv_sync_batch(const LayerWeights& lw, QsaLayerState& st, const float* cur_batch,
                                   int start_pos, size_t n_tokens) {
    if (n_tokens == 0) return;
    const size_t H = cfg_.hidden_size;
    const size_t n_kv = cfg_.num_key_value_heads;
    const size_t h_dim = cfg_.head_dim;
    const size_t idx_nh = cfg_.indexer_n_heads;
    const size_t idx_dim = cfg_.indexer_head_dim;
    const size_t kpool = cfg_.indexer_compress_ratio;
    const size_t qk_idx_rows = static_cast<size_t>(idx_nh + 1) * idx_dim;
    const size_t kv_dim = n_kv * h_dim;

    const size_t nblk_h = (H + 31) / 32;
    const size_t q8_stride_h = nblk_h * 32;
    std::vector<int8_t> x_q8(n_tokens * q8_stride_h);
    std::vector<float> x_d(n_tokens * nblk_h);
    for (size_t t = 0; t < n_tokens; ++t) {
        quantize_row_q8_0(cur_batch + t * H, x_q8.data() + t * q8_stride_h, x_d.data() + t * nblk_h, H);
    }

    std::vector<float> idx_b(n_tokens * qk_idx_rows);
    std::vector<float> k_b(n_tokens * kv_dim);
    std::vector<float> v_b(n_tokens * kv_dim);

    matmul(*cpu_pool_, lw.qsa_idx_qk_proj.dtype, lw.qsa_idx_qk_proj.data, cur_batch, H,
           x_q8.data(), x_d.data(), q8_stride_h, nblk_h, idx_b.data(), n_tokens, qk_idx_rows, H);
    matmul(*cpu_pool_, lw.qsa_k_proj.dtype, lw.qsa_k_proj.data, cur_batch, H,
           x_q8.data(), x_d.data(), q8_stride_h, nblk_h, k_b.data(), n_tokens, kv_dim, H);
    matmul(*cpu_pool_, lw.qsa_v_proj.dtype, lw.qsa_v_proj.data, cur_batch, H,
           x_q8.data(), x_d.data(), q8_stride_h, nblk_h, v_b.data(), n_tokens, kv_dim, H);

    const size_t rope_half = rope_inv_freq_.size();
    const float* w_ik_norm = static_cast<const float*>(lw.qsa_idx_k_norm.data);
    const float* w_kn = static_cast<const float*>(lw.qsa_k_norm.data);

    const size_t old_idx = st.idx_k_raw.size();
    st.idx_k_raw.resize(old_idx + n_tokens * idx_dim);
    const size_t old_kv = st.k_cache.size();
    st.k_cache.resize(old_kv + n_tokens * kv_dim);
    st.v_cache.resize(old_kv + n_tokens * kv_dim);

    float rope_cos[64], rope_sin[64];
    std::vector<float> rope_cos_dyn, rope_sin_dyn;
    float* rcos = rope_cos;
    float* rsin = rope_sin;
    if (rope_half > 64) {
        rope_cos_dyn.resize(rope_half);
        rope_sin_dyn.resize(rope_half);
        rcos = rope_cos_dyn.data();
        rsin = rope_sin_dyn.data();
    }

    for (size_t t = 0; t < n_tokens; ++t) {
        const int pos = start_pos + static_cast<int>(t);
        const size_t total_len = static_cast<size_t>(pos) + 1;
        const float* k_raw = idx_b.data() + t * qk_idx_rows + idx_nh * idx_dim;
        std::memcpy(st.idx_k_raw.data() + old_idx + t * idx_dim, k_raw, idx_dim * sizeof(float));

        if (total_len % kpool == 0) {
            const size_t blk_start = total_len - kpool;
            sc_qsa_pooled_.assign(idx_dim, 0.0f);
            for (size_t m = 0; m < kpool; ++m) {
                const float* kr = st.idx_k_raw.data() + (blk_start + m) * idx_dim;
                for (size_t d = 0; d < idx_dim; ++d) sc_qsa_pooled_[d] += kr[d];
            }
            const float inv_p = 1.0f / static_cast<float>(kpool);
            for (size_t d = 0; d < idx_dim; ++d) sc_qsa_pooled_[d] *= inv_p;
            rms_norm(sc_qsa_pooled_.data(), w_ik_norm, sc_qsa_pooled_.data(), idx_dim, cfg_.rms_norm_eps, true);
            apply_rope_cached(sc_qsa_pooled_.data(), idx_rope_inv_freq_, static_cast<int>(blk_start));
            st.idx_k_pooled.insert(st.idx_k_pooled.end(), sc_qsa_pooled_.begin(), sc_qsa_pooled_.end());
        }

        precompute_rope_cs(rope_inv_freq_, pos, rcos, rsin);
        float* k_cur = k_b.data() + t * kv_dim;
        for (size_t hk = 0; hk < n_kv; ++hk) {
            float* dst_k = k_cur + hk * h_dim;
            rms_norm(dst_k, w_kn, dst_k, h_dim, cfg_.rms_norm_eps, true);
            apply_rope_precomp(dst_k, rcos, rsin, rope_half);
        }
        std::memcpy(st.k_cache.data() + old_kv + t * kv_dim, k_cur, kv_dim * sizeof(float));
        std::memcpy(st.v_cache.data() + old_kv + t * kv_dim, v_b.data() + t * kv_dim, kv_dim * sizeof(float));
    }
}

void Qwen4Model::prefetch_layer_lookahead(size_t target_layer, const float* hidden,
                                          bool hidden_already_quantized, size_t check_k,
                                          size_t max_p, StageProfile* prof) {
    if (!opts_.lookahead_prefetch || target_layer >= cfg_.num_hidden_layers) return;
    const auto t0 = std::chrono::steady_clock::now();
    const LayerWeights& target_lw = layers_[target_layer];
    const size_t H = cfg_.hidden_size;
    const size_t n_exp = cfg_.num_experts;
    const size_t top_k = cfg_.num_experts_per_tok;

    if (!hidden_already_quantized) {
        quantize_row_q8_0(hidden, scratch_q8_.data(), scratch_d_.data(), H);
    }
    float* next_rl = sc_moe_next_rl_.data();
    if (!target_lw.mlp_gate_la_q4.empty()) {
        matvec_q4_0(*cpu_pool_, target_lw.mlp_gate_la_q4.data(),
                    scratch_q8_.data(), scratch_d_.data(), next_rl, n_exp, H);
    } else {
        matvec(*cpu_pool_, target_lw.mlp_gate.dtype, target_lw.mlp_gate.data, hidden,
               scratch_q8_.data(), scratch_d_.data(), next_rl, n_exp, H);
    }
    auto& nr = sc_moe_next_ranked_;
    for (uint32_t e = 0; e < n_exp; ++e) nr[e] = {next_rl[e], e};
    const size_t sort_k = std::min(n_exp, std::max(top_k, check_k));
    std::partial_sort(nr.begin(), nr.begin() + static_cast<ptrdiff_t>(sort_k), nr.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
    const float max_l = nr[0].first;
    float exp_w[16]{};
    float nw = 0.0f;
    const size_t k_lim = std::min<size_t>(std::min(top_k, sort_k), 16);
    for (size_t k = 0; k < k_lim; ++k) {
        exp_w[k] = std::exp(nr[k].first - max_l);
        nw += exp_w[k];
    }
    const float inv_nw = (nw > 0.0f) ? (1.0f / nw) : 1.0f;
    const uint32_t tl = static_cast<uint32_t>(target_layer);
    std::vector<uint32_t> pids;
    std::vector<bool> p2b;
    pids.reserve(max_p);
    p2b.reserve(max_p);
    const size_t ck = std::min(sort_k, check_k);
    for (size_t k = 0; k < ck && pids.size() < max_p; ++k) {
        const uint32_t peid = nr[k].second;
        if (experts_->is_cached(tl, peid)) continue;
        pids.push_back(peid);
        const float w_est = (k < k_lim) ? (exp_w[k] * inv_nw) : 0.0f;
        p2b.push_back(opts_.hobbit_thresh > 0.0f && k >= 2 && w_est < opts_.hobbit_thresh);
        if (la_stats_enabled_ && target_layer < la_pred_.size()) {
            auto& lp = la_pred_[target_layer];
            if (std::find(lp.begin(), lp.end(), peid) == lp.end()) {
                lp.push_back(peid);
            }
        }
    }
    if (!pids.empty()) {
        experts_->prefetch_experts_async(tl, pids, p2b);
    }
    if (prof) {
        prof->moe_router_ms += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
    }
}

void Qwen4Model::run_moe_shared_token(size_t layer_idx, const float* cur, float* out, StageProfile* prof) {
    const auto t_r0 = std::chrono::steady_clock::now();
    const LayerWeights& lw = layers_[layer_idx];
    const size_t H = cfg_.hidden_size;
    const size_t n_exp = cfg_.num_experts;
    const size_t top_k = cfg_.num_experts_per_tok;
    const size_t d_ff = cfg_.moe_intermediate_size;
    const size_t d_sh = cfg_.shared_expert_intermediate_size;

    quantize_row_q8_0(cur, scratch_q8_.data(), scratch_d_.data(), H);

    // 1. Router logits -> Softmax -> Top-K normalized weights
    float* rlogits = sc_moe_rl_.data();
    matvec(*cpu_pool_, lw.mlp_gate.dtype, lw.mlp_gate.data, cur,
           scratch_q8_.data(), scratch_d_.data(), rlogits, n_exp, H);
    softmax_inplace(rlogits, n_exp);

    auto& ranked = sc_moe_ranked_;
    for (uint32_t e = 0; e < n_exp; ++e) ranked[e] = {rlogits[e], e};
    std::partial_sort(ranked.begin(), ranked.begin() + static_cast<ptrdiff_t>(top_k),
                      ranked.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });

    static const bool trace_layers = (std::getenv("Q4E_TRACE_LAYERS") != nullptr);
    if (trace_layers && decode_tokens_ == 0) {
        float w8 = (top_k < n_exp) ? ranked[top_k].first : 0.0f;
        for (size_t k = top_k + 1; k < n_exp; ++k) {
            if (ranked[k].first > w8) w8 = ranked[k].first;
        }
        fprintf(stderr, "[TRACE] D_R L=%02zu top8=%u,%u,%u,%u,%u,%u,%u,%u gap=%.3e\n",
                layer_idx,
                ranked[0].second, ranked[1].second, ranked[2].second, ranked[3].second,
                ranked[4].second, ranked[5].second, ranked[6].second, ranked[7].second,
                static_cast<double>(ranked[top_k - 1].first - w8));
    }

    float wsum = 0.0f;
    for (size_t k = 0; k < top_k; ++k) wsum += ranked[k].first;
    const float inv_w = (wsum > 0.0f) ? (1.0f / wsum) : 1.0f;

    // 2. Classify Cached vs Cold and submit ALL Layer L demand misses FIRST (high I/O priority)
    struct PendingExpert { ExpertView ev; float rw; };
    std::vector<PendingExpert> cached_list;
    cached_list.reserve(top_k);
    std::vector<int32_t> pinned_slots;
    pinned_slots.reserve(top_k);
    std::vector<size_t> cold_indices;
    cold_indices.reserve(top_k);

    for (size_t k = 0; k < top_k; ++k) {
        const float rw = ranked[k].first * inv_w;
        const uint32_t eid = ranked[k].second;
        ExpertView ev;
        if (experts_->acquire_cached_pinned(static_cast<uint32_t>(layer_idx), eid, ev)) {
            if (ev.slot_idx >= 0) pinned_slots.push_back(ev.slot_idx);
            cached_list.push_back(PendingExpert{ev, rw});
        } else {
            cold_indices.push_back(k);
        }
    }

    if (la_stats_enabled_ && layer_idx < la_pred_.size() && !la_pred_[layer_idx].empty()) {
        const auto& lp = la_pred_[layer_idx];
        la_pred_total_ += lp.size();
        for (uint32_t pid : lp) {
            for (size_t k = 0; k < top_k; ++k) {
                if (ranked[k].second == pid) {
                    la_pred_hits_++;
                    break;
                }
            }
        }
        la_cold_total_ += cold_indices.size();
        for (size_t k : cold_indices) {
            const uint32_t ceid = ranked[k].second;
            if (std::find(lp.begin(), lp.end(), ceid) != lp.end()) {
                la_cold_covered_++;
            }
        }
        la_pred_[layer_idx].clear();
    }

    size_t inflight_bytes = 0;
    for (size_t k : cold_indices) {
        const float rw = ranked[k].first * inv_w;
        const uint32_t eid = ranked[k].second;
        inflight_bytes += experts_->prepare_demand_expert(
            static_cast<uint32_t>(layer_idx), eid, rw, static_cast<uint32_t>(k), opts_.hobbit_thresh);
    }
    experts_->cancel_unpinned_speculative(static_cast<uint32_t>(layer_idx));

    const auto t_r1 = std::chrono::steady_clock::now();
    if (prof) prof->moe_router_ms += std::chrono::duration<double, std::milli>(t_r1 - t_r0).count();

    // 3. Strata Lookahead Prefetch for Layer+1 (low I/O priority, runs behind demand reads!)
    if (opts_.lookahead_prefetch && (layer_idx + 1) < cfg_.num_hidden_layers && la_mode_ != 2) {
        const size_t check_k = (la_mode_ == 1) ? 8u : 6u;
        const size_t max_p   = (la_mode_ == 1) ? 8u : 4u;
        prefetch_layer_lookahead(layer_idx + 1, cur, true, check_k, max_p, prof);
    }

    std::fill(out, out + H, 0.0f);
    float* eg = sc_moe_eg_.data();
    float* eu = sc_moe_eu_.data();
    float* ed = sc_moe_ed_.data();

    prepare_bitsliced_x_planes(scratch_q8_.data(), H, sc_moe_xplanes_);

    auto run_cpu_expert = [&](const ExpertView& ev, float rw) {
        const size_t gate_blk_off = 0;
        const size_t up_blk_off = ev.gate_blocks;
        const size_t down_blk_off = ev.gate_blocks + ev.up_blocks;

        matvec_q4_0_bitsliced_gate_up_prepacked(
            *cpu_pool_, ev.is_2bit, ev.scales_f16, ev.q_hi, ev.q_lo,
            gate_blk_off, up_blk_off, scratch_q8_.data(), sc_moe_xplanes_,
            scratch_d_.data(), eg, eu, d_ff, H);

        silu_mul_inplace(eg, eu, d_ff);
        quantize_row_q8_0(eg, scratch_inter_q8_.data(), scratch_inter_d_.data(), d_ff);

        if (ev.is_2bit) {
            matvec_q4_0_bitsliced_2bit(*cpu_pool_, ev.scales_f16, ev.q_hi, down_blk_off,
                                       scratch_inter_q8_.data(), scratch_inter_d_.data(), ed, H, d_ff);
        } else {
            matvec_q4_0_bitsliced_full(*cpu_pool_, ev.scales_f16, ev.q_hi, ev.q_lo, down_blk_off,
                                       scratch_inter_q8_.data(), scratch_inter_d_.data(), ed, H, d_ff);
        }
        for (size_t j = 0; j < H; ++j) out[j] += rw * ed[j];
    };

    auto run_shared_expert = [&]() -> float {
        float* sg = sc_moe_shg_.data();
        float* su = sc_moe_shu_.data();
        float* sd = sc_moe_shd_.data();
        float s_gate_logit = 0.0f;
        const MatvecTask sh_tasks[3] = {
            {lw.sh_gate.dtype,        lw.sh_gate.data,        sg,            d_sh},
            {lw.sh_up.dtype,          lw.sh_up.data,          su,            d_sh},
            {lw.sh_expert_gate.dtype, lw.sh_expert_gate.data, &s_gate_logit, 1},
        };
        matvec_multi(*cpu_pool_, sh_tasks, 3, cur, scratch_q8_.data(), scratch_d_.data(), H);
        const float sh_scale = fast_sigmoid(s_gate_logit);
        silu_mul_inplace(sg, su, d_sh);
        quantize_row_q8_0(sg, scratch_inter_q8_.data(), scratch_inter_d_.data(), d_sh);
        matvec(*cpu_pool_, lw.sh_down.dtype, lw.sh_down.data, sg,
               scratch_inter_q8_.data(), scratch_inter_d_.data(), sd, H, d_sh);
        return sh_scale;
    };

    // 4. Unified Physics-Matched Adaptive Fiddler NPU + CPU scheduling
    const bool use_htp = (htp_ && htp_->ready());
    static const bool force_npu_cached = (std::getenv("Q4E_FORCE_NPU_CACHED") != nullptr);
    size_t max_npu = 0;
    if (use_htp) {
        if (opts_.backend == BackendMode::NPU || force_npu_cached) {
            max_npu = cached_list.size();
        } else {
            if (inflight_bytes >= 10000000ULL) max_npu = 3;
            else if (inflight_bytes >= 7500000ULL) max_npu = 2;
            else if (inflight_bytes >= 5000000ULL) max_npu = 1;
            else max_npu = 0;
        }
    }

    std::vector<uint64_t> npu_vas;
    std::vector<float> npu_rws;
    std::vector<int32_t> npu_2b;
    std::vector<PendingExpert> npu_fallback;
    std::vector<PendingExpert> cpu_cached;
    std::vector<bool> picked(cached_list.size(), false);
    auto try_pick = [&](bool want_dirty) {
        for (size_t idx = 0; idx < cached_list.size() && npu_fallback.size() < max_npu; ++idx) {
            if (picked[idx]) continue;
            const auto& ce = cached_list[idx];
            if (ce.ev.dsp_va == 0 || ce.ev.dsp_dirty != want_dirty) continue;
            picked[idx] = true;
            int32_t fl = ce.ev.is_2bit ? 1 : 0;
            if (ce.ev.dsp_dirty && ce.ev.host_ptr && ce.ev.rd_bytes > 0) {
                htp_->clean_host_dcache(ce.ev.host_ptr, ce.ev.rd_bytes);
                fl |= 2;
            }
            npu_vas.push_back(ce.ev.dsp_va);
            npu_rws.push_back(ce.rw);
            npu_2b.push_back(fl);
            npu_fallback.push_back(ce);
        }
    };
    if (use_htp && max_npu > 0) {
        try_pick(false); // Prefer clean DMA slots first (zero D-cache invalidate cost)
        try_pick(true);
    }
    for (size_t idx = 0; idx < cached_list.size(); ++idx) {
        if (!picked[idx]) cpu_cached.push_back(cached_list[idx]);
    }

    const auto& eh = experts_->experts_header();
    std::vector<float> npu_out;
    const bool submitted_npu = use_htp && !npu_vas.empty();
    if (submitted_npu) {
        npu_out.assign(H, 0.0f);
        std::vector<float> x_copy(cur, cur + H);
        htp_->submit_experts_batch_async(std::move(npu_vas),
                                         std::move(npu_rws),
                                         std::move(npu_2b),
                                         eh.slice0_bytes,
                                         eh.blocks_per_expert,
                                         eh.gate_blocks,
                                         eh.up_blocks,
                                         eh.down_blocks,
                                         static_cast<uint32_t>(H),
                                         static_cast<uint32_t>(d_ff),
                                         std::move(x_copy),
                                         npu_out.data());
    }

    // Compute CPU cached experts & shared expert while demand UFS reads (+ NPU) execute in parallel
    const auto t_rc0 = std::chrono::steady_clock::now();
    for (const auto& ce : cpu_cached) {
        run_cpu_expert(ce.ev, ce.rw);
    }
    const auto t_sh0 = std::chrono::steady_clock::now();
    if (prof) prof->moe_routed_ms += std::chrono::duration<double, std::milli>(t_sh0 - t_rc0).count();

    const float sh_scale = run_shared_expert();
    const auto t_routed0 = std::chrono::steady_clock::now();
    if (prof) prof->moe_shared_ms += std::chrono::duration<double, std::milli>(t_routed0 - t_sh0).count();

    std::vector<PendingExpert> npu_cold;
    for (size_t k : cold_indices) {
        const float rw = ranked[k].first * inv_w;
        const uint32_t eid = ranked[k].second;
        ExpertView ev = experts_->acquire_expert(
            static_cast<uint32_t>(layer_idx), eid, rw, static_cast<uint32_t>(k), opts_.hobbit_thresh);
        if (use_htp && opts_.backend == BackendMode::NPU && ev.dsp_va != 0) {
            if (ev.slot_idx >= 0) {
                experts_->pin_slot(ev.slot_idx);
                pinned_slots.push_back(ev.slot_idx);
            }
            npu_cold.push_back(PendingExpert{ev, rw});
        } else {
            run_cpu_expert(ev, rw);
        }
    }

    if (submitted_npu) {
        bool npu_ok = htp_->wait_experts_batch_async();
        if (npu_ok) {
            for (size_t j = 0; j < H; ++j) {
                if (!std::isfinite(npu_out[j])) {
                    npu_ok = false;
                    fprintf(stderr, "[WARN] Non-finite NPU expert output at layer=%zu count=%zu; falling back to CPU\n",
                            layer_idx, npu_fallback.size());
                    break;
                }
            }
        }
        if (npu_ok) {
            for (const auto& fb : npu_fallback) {
                if (fb.ev.dsp_dirty) {
                    experts_->clear_dsp_dirty(fb.ev.slot_idx, fb.ev.bypass_idx, fb.ev.key);
                }
            }
            static const bool layer_parity = (std::getenv("Q4E_LAYER_PARITY") != nullptr);
            if (layer_parity && decode_tokens_ == 0 && !npu_fallback.empty()) {
                std::vector<float> ref_out(H, 0.0f);
                std::vector<float> rg(d_ff), ru(d_ff), rd(H);
                for (const auto& fb : npu_fallback) {
                    const ExpertView& ev = fb.ev;
                    const size_t go = 0, uo = ev.gate_blocks, doff = ev.gate_blocks + ev.up_blocks;
                    if (ev.is_2bit) {
                        matvec_q4_0_bitsliced_gate_up_2bit(*cpu_pool_, ev.scales_f16, ev.q_hi, go, uo,
                                                           scratch_q8_.data(), scratch_d_.data(), rg.data(), ru.data(), d_ff, H);
                    } else {
                        matvec_q4_0_bitsliced_gate_up_full(*cpu_pool_, ev.scales_f16, ev.q_hi, ev.q_lo, go, uo,
                                                           scratch_q8_.data(), scratch_d_.data(), rg.data(), ru.data(), d_ff, H);
                    }
                    silu_mul_inplace(rg.data(), ru.data(), d_ff);
                    quantize_row_q8_0(rg.data(), scratch_inter_q8_.data(), scratch_inter_d_.data(), d_ff);
                    if (ev.is_2bit) {
                        matvec_q4_0_bitsliced_2bit(*cpu_pool_, ev.scales_f16, ev.q_hi, doff,
                                                   scratch_inter_q8_.data(), scratch_inter_d_.data(), rd.data(), H, d_ff);
                    } else {
                        matvec_q4_0_bitsliced_full(*cpu_pool_, ev.scales_f16, ev.q_hi, ev.q_lo, doff,
                                                   scratch_inter_q8_.data(), scratch_inter_d_.data(), rd.data(), H, d_ff);
                    }
                    for (size_t j = 0; j < H; ++j) ref_out[j] += fb.rw * rd[j];
                }
                double dot = 0.0, na = 0.0, nb = 0.0;
                float md = 0.0f;
                for (size_t j = 0; j < H; ++j) {
                    dot += static_cast<double>(ref_out[j]) * npu_out[j];
                    na += static_cast<double>(ref_out[j]) * ref_out[j];
                    nb += static_cast<double>(npu_out[j]) * npu_out[j];
                    md = std::max(md, std::fabs(ref_out[j] - npu_out[j]));
                }
                const double den = std::sqrt(na) * std::sqrt(nb);
                fprintf(stderr, "[PARITY] layer=%zu n=%zu cos=%.7f max_diff=%.3e\n",
                        layer_idx, npu_fallback.size(), (den > 0.0) ? (dot / den) : 0.0, static_cast<double>(md));
            }
            for (size_t j = 0; j < H; ++j) out[j] += npu_out[j];
        } else {
            for (const auto& fb : npu_fallback) {
                run_cpu_expert(fb.ev, fb.rw);
            }
        }
    }

    if (!npu_cold.empty()) {
        std::vector<uint64_t> c_vas;
        std::vector<float> c_rws;
        std::vector<int32_t> c_2b;
        for (const auto& nc : npu_cold) {
            int32_t fl = nc.ev.is_2bit ? 1 : 0;
            if (nc.ev.dsp_dirty && nc.ev.host_ptr && nc.ev.rd_bytes > 0) {
                htp_->clean_host_dcache(nc.ev.host_ptr, nc.ev.rd_bytes);
                fl |= 2;
            }
            c_vas.push_back(nc.ev.dsp_va);
            c_rws.push_back(nc.rw);
            c_2b.push_back(fl);
        }
        std::vector<float> cold_out(H, 0.0f);
        bool cold_ok = htp_->run_experts_swiglu_batch(
            c_vas.data(), c_rws.data(), c_2b.data(),
            static_cast<int>(c_vas.size()),
            eh.slice0_bytes, eh.blocks_per_expert,
            eh.gate_blocks, eh.up_blocks, eh.down_blocks,
            static_cast<uint32_t>(H), static_cast<uint32_t>(d_ff),
            cur, cold_out.data());
        if (cold_ok) {
            for (size_t j = 0; j < H; ++j) {
                if (!std::isfinite(cold_out[j])) { cold_ok = false; break; }
            }
        }
        if (cold_ok) {
            for (const auto& nc : npu_cold) {
                if (nc.ev.dsp_dirty) {
                    experts_->clear_dsp_dirty(nc.ev.slot_idx, nc.ev.bypass_idx, nc.ev.key);
                }
            }
            for (size_t j = 0; j < H; ++j) out[j] += cold_out[j];
        } else {
            for (const auto& nc : npu_cold) {
                run_cpu_expert(nc.ev, nc.rw);
            }
        }
    }
    if (prof) prof->moe_routed_ms += std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_routed0).count();

    const float* sh_sd = sc_moe_shd_.data();
    for (size_t j = 0; j < H; ++j) out[j] += sh_scale * sh_sd[j];

    for (int32_t sidx : pinned_slots) {
        experts_->unpin_slot(sidx);
    }
}

void Qwen4Model::run_moe_layer_batch(size_t layer_idx, const float* cur_batch,
                                     size_t n_tokens, float* out_batch, StageProfile* prof) {
    if (n_tokens == 1) {
        run_moe_shared_token(layer_idx, cur_batch, out_batch, prof);
        return;
    }
    const auto t_m0 = std::chrono::steady_clock::now();

    // Strata-style Expert-Centric Prefill Scheduling:
    // Group all prompt tokens by expert_id; process cached experts first, then cold experts once in offset order!
    const LayerWeights& lw = layers_[layer_idx];
    const size_t H = cfg_.hidden_size;
    const size_t n_exp = cfg_.num_experts;
    const size_t top_k = cfg_.num_experts_per_tok;
    const size_t d_ff = cfg_.moe_intermediate_size;
    const size_t d_sh = cfg_.shared_expert_intermediate_size;

    const size_t nblk_h = (H + 31) / 32;
    const size_t nblk_dff = (d_ff + 31) / 32;
    const size_t q8_stride_h = nblk_h * 32;
    const size_t q8_stride_dff = nblk_dff * 32;

    static const bool no_batch_prefill = (std::getenv("Q4E_NO_BATCH_PREFILL") != nullptr);
    static const bool trace_layers = (std::getenv("Q4E_TRACE_LAYERS") != nullptr);

    std::vector<int8_t> batch_x_q8(n_tokens * q8_stride_h);
    std::vector<float> batch_x_d(n_tokens * nblk_h);
    struct TokAssign { size_t tok; float rw; uint32_t rank; };
    std::vector<std::vector<TokAssign>> by_expert(n_exp);
    std::vector<std::pair<float, uint32_t>> ranked(n_exp);

    if (no_batch_prefill) {
        std::vector<float> rlogits(n_exp);
        for (size_t t = 0; t < n_tokens; ++t) {
            const float* cur = cur_batch + t * H;
            quantize_row_q8_0(cur, scratch_q8_.data(), scratch_d_.data(), H);
            matvec(*cpu_pool_, lw.mlp_gate.dtype, lw.mlp_gate.data, cur,
                   scratch_q8_.data(), scratch_d_.data(), rlogits.data(), n_exp, H);
            softmax_inplace(rlogits.data(), n_exp);
            for (uint32_t e = 0; e < n_exp; ++e) ranked[e] = {rlogits[e], e};
            std::partial_sort(ranked.begin(), ranked.begin() + static_cast<ptrdiff_t>(top_k),
                              ranked.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });
            if (trace_layers && t + 1 == n_tokens) {
                float w8 = (top_k < n_exp) ? ranked[top_k].first : 0.0f;
                for (size_t k = top_k + 1; k < n_exp; ++k) {
                    if (ranked[k].first > w8) w8 = ranked[k].first;
                }
                fprintf(stderr, "[TRACE] P_R L=%02zu top8=%u,%u,%u,%u,%u,%u,%u,%u gap=%.3e\n",
                        layer_idx,
                        ranked[0].second, ranked[1].second, ranked[2].second, ranked[3].second,
                        ranked[4].second, ranked[5].second, ranked[6].second, ranked[7].second,
                        static_cast<double>(ranked[top_k - 1].first - w8));
            }
            float wsum = 0.0f;
            for (size_t k = 0; k < top_k; ++k) wsum += ranked[k].first;
            const float inv_w = (wsum > 0.0f) ? (1.0f / wsum) : 1.0f;
            for (size_t k = 0; k < top_k; ++k) {
                by_expert[ranked[k].second].push_back(TokAssign{t, ranked[k].first * inv_w, static_cast<uint32_t>(k)});
            }
            quantize_row_q8_0(cur, batch_x_q8.data() + t * q8_stride_h, batch_x_d.data() + t * nblk_h, H);
        }
    } else {
        for (size_t t = 0; t < n_tokens; ++t) {
            quantize_row_q8_0(cur_batch + t * H,
                              batch_x_q8.data() + t * q8_stride_h,
                              batch_x_d.data() + t * nblk_h,
                              H);
        }

        std::vector<float> all_rlogits(n_tokens * n_exp);
        matmul(*cpu_pool_, lw.mlp_gate.dtype, lw.mlp_gate.data, cur_batch, H,
               batch_x_q8.data(), batch_x_d.data(), q8_stride_h, nblk_h,
               all_rlogits.data(), n_tokens, n_exp, H);

        for (size_t t = 0; t < n_tokens; ++t) {
            float* rlogits = all_rlogits.data() + t * n_exp;
            softmax_inplace(rlogits, n_exp);
            for (uint32_t e = 0; e < n_exp; ++e) ranked[e] = {rlogits[e], e};
            std::partial_sort(ranked.begin(), ranked.begin() + static_cast<ptrdiff_t>(top_k),
                              ranked.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });
            if (trace_layers && t + 1 == n_tokens) {
                float w8 = (top_k < n_exp) ? ranked[top_k].first : 0.0f;
                for (size_t k = top_k + 1; k < n_exp; ++k) {
                    if (ranked[k].first > w8) w8 = ranked[k].first;
                }
                fprintf(stderr, "[TRACE] P_R L=%02zu top8=%u,%u,%u,%u,%u,%u,%u,%u gap=%.3e\n",
                        layer_idx,
                        ranked[0].second, ranked[1].second, ranked[2].second, ranked[3].second,
                        ranked[4].second, ranked[5].second, ranked[6].second, ranked[7].second,
                        static_cast<double>(ranked[top_k - 1].first - w8));
            }
            float wsum = 0.0f;
            for (size_t k = 0; k < top_k; ++k) wsum += ranked[k].first;
            const float inv_w = (wsum > 0.0f) ? (1.0f / wsum) : 1.0f;
            for (size_t k = 0; k < top_k; ++k) {
                by_expert[ranked[k].second].push_back(TokAssign{t, ranked[k].first * inv_w, static_cast<uint32_t>(k)});
            }
        }
    }

    std::fill(out_batch, out_batch + n_tokens * H, 0.0f);

    std::vector<uint32_t> active_cached, active_cold;
    for (uint32_t e = 0; e < n_exp; ++e) {
        if (by_expert[e].empty()) continue;
        if (experts_->is_cached(static_cast<uint32_t>(layer_idx), e)) active_cached.push_back(e);
        else active_cold.push_back(e);
    }

    std::vector<float> grp_eg, grp_eu, grp_ed;
    std::vector<int8_t> grp_x_q8, grp_i_q8;
    std::vector<float> grp_x_d, grp_i_d;

    auto run_group = [&](uint32_t eid) {
        const auto& assigns = by_expert[eid];
        const size_t M = assigns.size();
        float max_rw = 0.0f;
        uint32_t min_rank = 999;
        for (const auto& a : assigns) {
            max_rw = std::max(max_rw, a.rw);
            min_rank = std::min(min_rank, a.rank);
        }
        ExpertView ev = experts_->acquire_expert(
            static_cast<uint32_t>(layer_idx), eid, max_rw, min_rank, opts_.hobbit_thresh,
            static_cast<uint32_t>(M));
        const size_t gate_blk_off = 0;
        const size_t up_blk_off = ev.gate_blocks;
        const size_t down_blk_off = ev.gate_blocks + ev.up_blocks;

        if (M == 1) {
            const auto& a = assigns[0];
            const int8_t* xq = batch_x_q8.data() + a.tok * q8_stride_h;
            const float* xd = batch_x_d.data() + a.tok * nblk_h;
            grp_eg.resize(d_ff);
            grp_eu.resize(d_ff);
            grp_ed.resize(H);
            if (ev.is_2bit) {
                matvec_q4_0_bitsliced_gate_up_2bit(*cpu_pool_, ev.scales_f16, ev.q_hi, gate_blk_off, up_blk_off,
                                                   xq, xd, grp_eg.data(), grp_eu.data(), d_ff, H);
            } else {
                matvec_q4_0_bitsliced_gate_up_full(*cpu_pool_, ev.scales_f16, ev.q_hi, ev.q_lo, gate_blk_off, up_blk_off,
                                                   xq, xd, grp_eg.data(), grp_eu.data(), d_ff, H);
            }
            silu_mul_inplace(grp_eg.data(), grp_eu.data(), d_ff);
            quantize_row_q8_0(grp_eg.data(), scratch_inter_q8_.data(), scratch_inter_d_.data(), d_ff);
            if (ev.is_2bit) {
                matvec_q4_0_bitsliced_2bit(*cpu_pool_, ev.scales_f16, ev.q_hi, down_blk_off,
                                           scratch_inter_q8_.data(), scratch_inter_d_.data(), grp_ed.data(), H, d_ff);
            } else {
                matvec_q4_0_bitsliced_full(*cpu_pool_, ev.scales_f16, ev.q_hi, ev.q_lo, down_blk_off,
                                           scratch_inter_q8_.data(), scratch_inter_d_.data(), grp_ed.data(), H, d_ff);
            }
            float* dst = out_batch + a.tok * H;
            for (size_t j = 0; j < H; ++j) dst[j] += a.rw * grp_ed[j];
            return;
        }

        // Batched SMMLA (i8mm) path: touch cold/cached expert weights ONCE across all M tokens
        grp_x_q8.resize(M * q8_stride_h);
        grp_x_d.resize(M * nblk_h);
        for (size_t m = 0; m < M; ++m) {
            const size_t tok = assigns[m].tok;
            std::memcpy(grp_x_q8.data() + m * q8_stride_h, batch_x_q8.data() + tok * q8_stride_h, q8_stride_h);
            std::memcpy(grp_x_d.data() + m * nblk_h, batch_x_d.data() + tok * nblk_h, nblk_h * sizeof(float));
        }
        grp_eg.resize(M * d_ff);
        grp_eu.resize(M * d_ff);
        grp_ed.resize(M * H);
        grp_i_q8.resize(M * q8_stride_dff);
        grp_i_d.resize(M * nblk_dff);

        if (ev.is_2bit) {
            matmul_q4_0_bitsliced_2bit(*cpu_pool_, ev.scales_f16, ev.q_hi, gate_blk_off,
                                       grp_x_q8.data(), grp_x_d.data(), q8_stride_h, nblk_h,
                                       grp_eg.data(), M, d_ff, H);
            matmul_q4_0_bitsliced_2bit(*cpu_pool_, ev.scales_f16, ev.q_hi, up_blk_off,
                                       grp_x_q8.data(), grp_x_d.data(), q8_stride_h, nblk_h,
                                       grp_eu.data(), M, d_ff, H);
        } else {
            matmul_q4_0_bitsliced_full(*cpu_pool_, ev.scales_f16, ev.q_hi, ev.q_lo, gate_blk_off,
                                       grp_x_q8.data(), grp_x_d.data(), q8_stride_h, nblk_h,
                                       grp_eg.data(), M, d_ff, H);
            matmul_q4_0_bitsliced_full(*cpu_pool_, ev.scales_f16, ev.q_hi, ev.q_lo, up_blk_off,
                                       grp_x_q8.data(), grp_x_d.data(), q8_stride_h, nblk_h,
                                       grp_eu.data(), M, d_ff, H);
        }
        for (size_t m = 0; m < M; ++m) {
            float* egm = grp_eg.data() + m * d_ff;
            const float* eum = grp_eu.data() + m * d_ff;
            silu_mul_inplace(egm, eum, d_ff);
            quantize_row_q8_0(egm, grp_i_q8.data() + m * q8_stride_dff, grp_i_d.data() + m * nblk_dff, d_ff);
        }
        if (ev.is_2bit) {
            matmul_q4_0_bitsliced_2bit(*cpu_pool_, ev.scales_f16, ev.q_hi, down_blk_off,
                                       grp_i_q8.data(), grp_i_d.data(), q8_stride_dff, nblk_dff,
                                       grp_ed.data(), M, H, d_ff);
        } else {
            matmul_q4_0_bitsliced_full(*cpu_pool_, ev.scales_f16, ev.q_hi, ev.q_lo, down_blk_off,
                                       grp_i_q8.data(), grp_i_d.data(), q8_stride_dff, nblk_dff,
                                       grp_ed.data(), M, H, d_ff);
        }
        for (size_t m = 0; m < M; ++m) {
            float* dst = out_batch + assigns[m].tok * H;
            const float* edm = grp_ed.data() + m * H;
            const float rw = assigns[m].rw;
            for (size_t j = 0; j < H; ++j) dst[j] += rw * edm[j];
        }
    };

    const auto t_mr0 = std::chrono::steady_clock::now();
    if (prof) prof->moe_router_ms += std::chrono::duration<double, std::milli>(t_mr0 - t_m0).count();

    std::vector<float> cold_max_rw(active_cold.size(), 0.0f);
    std::vector<uint32_t> cold_min_rank(active_cold.size(), 999u);
    for (size_t i = 0; i < active_cold.size(); ++i) {
        for (const auto& a : by_expert[active_cold[i]]) {
            cold_max_rw[i] = std::max(cold_max_rw[i], a.rw);
            cold_min_rank[i] = std::min(cold_min_rank[i], a.rank);
        }
    }

    // Launch initial sliding-window UFS reads for cold experts BEFORE running shared/cached compute
    constexpr size_t kColdWindow = 8;
    const size_t init_win = std::min(kColdWindow, active_cold.size());
    for (size_t i = 0; i < init_win; ++i) {
        experts_->prepare_demand_expert(
            static_cast<uint32_t>(layer_idx), active_cold[i],
            cold_max_rw[i], cold_min_rank[i], opts_.hobbit_thresh);
    }

    // Overlap Shared Expert compute with pending UFS cold reads; add into out_batch after routed experts
    std::vector<float> shd_b(n_tokens * H);
    std::vector<float> sh_logits(n_tokens);
    const auto t_msh0 = std::chrono::steady_clock::now();
    if (no_batch_prefill) {
        std::vector<float> sg(d_sh), su(d_sh);
        for (size_t t = 0; t < n_tokens; ++t) {
            const float* cur = cur_batch + t * H;
            quantize_row_q8_0(cur, scratch_q8_.data(), scratch_d_.data(), H);
            matvec(*cpu_pool_, lw.sh_gate.dtype, lw.sh_gate.data, cur,
                   scratch_q8_.data(), scratch_d_.data(), sg.data(), d_sh, H);
            matvec(*cpu_pool_, lw.sh_up.dtype, lw.sh_up.data, cur,
                   scratch_q8_.data(), scratch_d_.data(), su.data(), d_sh, H);
            matvec(*cpu_pool_, lw.sh_expert_gate.dtype, lw.sh_expert_gate.data, cur,
                   scratch_q8_.data(), scratch_d_.data(), &sh_logits[t], 1, H);
            silu_mul_inplace(sg.data(), su.data(), d_sh);
            quantize_row_q8_0(sg.data(), scratch_inter_q8_.data(), scratch_inter_d_.data(), d_sh);
            matvec(*cpu_pool_, lw.sh_down.dtype, lw.sh_down.data, sg.data(),
                   scratch_inter_q8_.data(), scratch_inter_d_.data(), shd_b.data() + t * H, H, d_sh);
        }
    } else {
        std::vector<float> shg_b(n_tokens * d_sh), shu_b(n_tokens * d_sh);
        matmul(*cpu_pool_, lw.sh_gate.dtype, lw.sh_gate.data, cur_batch, H,
               batch_x_q8.data(), batch_x_d.data(), q8_stride_h, nblk_h, shg_b.data(), n_tokens, d_sh, H);
        matmul(*cpu_pool_, lw.sh_up.dtype, lw.sh_up.data, cur_batch, H,
               batch_x_q8.data(), batch_x_d.data(), q8_stride_h, nblk_h, shu_b.data(), n_tokens, d_sh, H);
        matmul(*cpu_pool_, lw.sh_expert_gate.dtype, lw.sh_expert_gate.data, cur_batch, H,
               batch_x_q8.data(), batch_x_d.data(), q8_stride_h, nblk_h, sh_logits.data(), n_tokens, 1, H);

        const size_t nblk_sh = (d_sh + 31) / 32;
        const size_t q8_stride_sh = nblk_sh * 32;
        std::vector<int8_t> shi_q8(n_tokens * q8_stride_sh);
        std::vector<float> shi_d(n_tokens * nblk_sh);
        for (size_t t = 0; t < n_tokens; ++t) {
            float* sg = shg_b.data() + t * d_sh;
            silu_mul_inplace(sg, shu_b.data() + t * d_sh, d_sh);
            quantize_row_q8_0(sg, shi_q8.data() + t * q8_stride_sh, shi_d.data() + t * nblk_sh, d_sh);
        }
        matmul(*cpu_pool_, lw.sh_down.dtype, lw.sh_down.data, shg_b.data(), d_sh,
               shi_q8.data(), shi_d.data(), q8_stride_sh, nblk_sh, shd_b.data(), n_tokens, H, d_sh);
    }
    const auto t_msh1 = std::chrono::steady_clock::now();
    if (prof) prof->moe_shared_ms += std::chrono::duration<double, std::milli>(t_msh1 - t_msh0).count();

    for (uint32_t e : active_cached) run_group(e);
    for (size_t i = 0; i < active_cold.size(); ++i) {
        if (i + kColdWindow < active_cold.size()) {
            const size_t nxt = i + kColdWindow;
            experts_->prepare_demand_expert(
                static_cast<uint32_t>(layer_idx), active_cold[nxt],
                cold_max_rw[nxt], cold_min_rank[nxt], opts_.hobbit_thresh);
        }
        run_group(active_cold[i]);
    }
    for (size_t t = 0; t < n_tokens; ++t) {
        const float sh_scale = fast_sigmoid(sh_logits[t]);
        float* dst = out_batch + t * H;
        const float* sd = shd_b.data() + t * H;
        for (size_t j = 0; j < H; ++j) dst[j] += sh_scale * sd[j];
    }
    if (prof) prof->moe_routed_ms += std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_msh1).count();
}

TensorView Qwen4Model::require_mtp(const std::string& name) const {
    auto it = mtp_tensors_.find(name);
    if (it == mtp_tensors_.end()) {
        fprintf(stderr, "FATAL: Missing tensor in %s: %s\n", opts_.mtp_file.c_str(), name.c_str());
        return TensorView{};
    }
    return it->second;
}

bool Qwen4Model::load_mtp(const std::string& path) {
    mtp_fd_ = open(path.c_str(), O_RDONLY);
    if (mtp_fd_ < 0) {
        fprintf(stderr, "Failed to open MTP file %s\n", path.c_str());
        return false;
    }
    struct stat st{};
    if (fstat(mtp_fd_, &st) != 0) return false;
    mtp_mmap_bytes_ = static_cast<size_t>(st.st_size);
    mtp_mmap_ = mmap(nullptr, mtp_mmap_bytes_, PROT_READ, MAP_PRIVATE, mtp_fd_, 0);
    if (mtp_mmap_ == MAP_FAILED) {
        fprintf(stderr, "mmap failed on %s\n", path.c_str());
        return false;
    }

    const uint8_t* base = static_cast<const uint8_t*>(mtp_mmap_);
    Q4ECommonHeader ch{};
    std::memcpy(&ch, base, sizeof(ch));
    if (!validate_common_header(ch, FileKind::BACKBONE)) {
        fprintf(stderr, "Invalid q4e MTP header in %s\n", path.c_str());
        return false;
    }
    Q4EBackboneHeader bbh{};
    std::memcpy(&bbh, base + sizeof(Q4ECommonHeader), sizeof(bbh));
    mtp_tensors_.reserve(bbh.num_tensors);
    for (uint32_t i = 0; i < bbh.num_tensors; ++i) {
        Q4ETensorEntry te{};
        std::memcpy(&te, base + bbh.table_offset + i * sizeof(Q4ETensorEntry), sizeof(te));
        TensorView tv;
        tv.dtype = static_cast<DType>(te.dtype);
        tv.ndim = te.ndim;
        for (int d = 0; d < 4; ++d) tv.shape[d] = te.shape[d];
        tv.data = base + te.data_offset;
        tv.bytes = te.data_bytes;
        mtp_tensors_[std::string(te.name)] = tv;
    }

    const size_t H = cfg_.hidden_size;
    const size_t hc = cfg_.hc_count;
    const size_t hc_dim = hc * H;
    auto expect2 = [&](const TensorView& tv, uint64_t r, uint64_t c, const char* tag) {
        if (tv.ndim != 2 || tv.shape[0] != r || tv.shape[1] != c) {
            fprintf(stderr, "MTP tensor %s has shape [%llu,%llu], expected [%llu,%llu]\n", tag,
                    static_cast<unsigned long long>(tv.shape[0]),
                    static_cast<unsigned long long>(tv.shape[1]),
                    static_cast<unsigned long long>(r), static_cast<unsigned long long>(c));
            return false;
        }
        return true;
    };
    auto expect_f32 = [&](const TensorView& tv, uint64_t n, const char* tag) {
        if (tv.dtype != DType::F32 || tv.numel() != n) {
            fprintf(stderr, "MTP norm %s must be F32[%llu]\n", tag,
                    static_cast<unsigned long long>(n));
            return false;
        }
        return true;
    };

    MtpWeights& m = mtp_;
    m.eh_proj = require_mtp("mtp.eh_proj.weight");
    m.emb_norm = require_mtp("mtp.pre_fc_norm_embedding.weight");
    m.hidden_norm = require_mtp("mtp.pre_fc_norm_hidden.weight");
    if (!expect2(m.eh_proj, H, 2 * H, "mtp.eh_proj") ||
        !expect_f32(m.emb_norm, H, "mtp.pre_fc_norm_embedding") ||
        !expect_f32(m.hidden_norm, hc_dim, "mtp.pre_fc_norm_hidden")) {
        return false;
    }
    if (mtp_tensors_.find("mtp.draft_lm_head.weight") != mtp_tensors_.end()) {
        m.draft_lm_head = require_mtp("mtp.draft_lm_head.weight");
        if (!expect2(m.draft_lm_head, cfg_.vocab_size, H, "mtp.draft_lm_head") ||
            m.draft_lm_head.dtype != DType::Q4_0) {
            fprintf(stderr, "MTP draft_lm_head must be Q4_0 [%u,%zu]\n",
                    cfg_.vocab_size, H);
            return false;
        }
    }

    const std::string lp = "mtp.layers.0.";
    LayerWeights& lw = m.block;
    lw.is_linear = false;
    lw.attn_hc.norm = require_mtp(lp + "attn_hyper_connection.hc_norm.weight");
    lw.attn_hc.down = require_mtp(lp + "attn_hyper_connection.input_mix_weight_down.weight");
    lw.attn_hc.up = require_mtp(lp + "attn_hyper_connection.input_mix_weight_up.weight");
    lw.attn_hc.inject = require_mtp(lp + "attn_hyper_connection.block_inject_weight.weight");
    lw.mlp_hc.norm = require_mtp(lp + "mlp_hyper_connection.hc_norm.weight");
    lw.mlp_hc.down = require_mtp(lp + "mlp_hyper_connection.input_mix_weight_down.weight");
    lw.mlp_hc.up = require_mtp(lp + "mlp_hyper_connection.input_mix_weight_up.weight");
    lw.mlp_hc.inject = require_mtp(lp + "mlp_hyper_connection.block_inject_weight.weight");
    lw.qsa_q_proj = require_mtp(lp + "self_attn.q_proj.weight");
    lw.qsa_k_proj = require_mtp(lp + "self_attn.k_proj.weight");
    lw.qsa_v_proj = require_mtp(lp + "self_attn.v_proj.weight");
    lw.qsa_o_proj = require_mtp(lp + "self_attn.o_proj.weight");
    lw.qsa_q_norm = require_mtp(lp + "self_attn.q_norm.weight");
    lw.qsa_k_norm = require_mtp(lp + "self_attn.k_norm.weight");
    lw.qsa_idx_qk_proj = require_mtp(lp + "self_attn.indexer.index_qk_proj.weight");
    lw.qsa_idx_q_norm = require_mtp(lp + "self_attn.indexer.q_layernorm.weight");
    lw.qsa_idx_k_norm = require_mtp(lp + "self_attn.indexer.k_layernorm.weight");
    lw.mlp_gate = require_mtp(lp + "mlp.gate.weight");
    lw.sh_gate = require_mtp(lp + "mlp.shared_expert.gate_proj.weight");
    lw.sh_up = require_mtp(lp + "mlp.shared_expert.up_proj.weight");
    lw.sh_down = require_mtp(lp + "mlp.shared_expert.down_proj.weight");
    lw.sh_expert_gate = require_mtp(lp + "mlp.shared_expert_gate.weight");
    m.head.norm = require_mtp("mtp.hyper_connection_mixer.hc_norm.weight");
    m.head.down = require_mtp("mtp.hyper_connection_mixer.input_mix_weight_down.weight");
    m.head.up = require_mtp("mtp.hyper_connection_mixer.input_mix_weight_up.weight");

    const size_t n_h = cfg_.num_attention_heads;
    const size_t n_kv = cfg_.num_key_value_heads;
    const size_t h_dim = cfg_.head_dim;
    const size_t qk_idx_rows = static_cast<size_t>(cfg_.indexer_n_heads + 1) * cfg_.indexer_head_dim;
    const bool dense_ok =
        expect2(lw.qsa_q_proj, n_h * 2 * h_dim, H, "q_proj") &&
        expect2(lw.qsa_k_proj, n_kv * h_dim, H, "k_proj") &&
        expect2(lw.qsa_v_proj, n_kv * h_dim, H, "v_proj") &&
        expect2(lw.qsa_o_proj, H, n_h * h_dim, "o_proj") &&
        expect2(lw.qsa_idx_qk_proj, qk_idx_rows, H, "index_qk_proj") &&
        expect2(lw.attn_hc.down, cfg_.hc_lowrank, hc_dim, "attn_hc.down") &&
        expect2(lw.attn_hc.up, hc_dim, cfg_.hc_lowrank, "attn_hc.up") &&
        expect2(lw.mlp_hc.down, cfg_.hc_lowrank, hc_dim, "mlp_hc.down") &&
        expect2(lw.mlp_hc.up, hc_dim, cfg_.hc_lowrank, "mlp_hc.up") &&
        expect2(m.head.down, cfg_.hc_lowrank, hc_dim, "mtp_head.down") &&
        expect2(m.head.up, hc_dim, cfg_.hc_lowrank, "mtp_head.up") &&
        expect_f32(lw.attn_hc.norm, hc_dim, "attn_hc.norm") &&
        expect_f32(lw.mlp_hc.norm, hc_dim, "mlp_hc.norm") &&
        expect_f32(m.head.norm, hc_dim, "mtp_head.norm") &&
        expect_f32(lw.qsa_q_norm, h_dim, "q_norm") &&
        expect_f32(lw.qsa_k_norm, h_dim, "k_norm") &&
        expect_f32(lw.qsa_idx_q_norm, cfg_.indexer_head_dim, "idx_q_norm") &&
        expect_f32(lw.qsa_idx_k_norm, cfg_.indexer_head_dim, "idx_k_norm");
    if (!dense_ok) return false;

    const size_t n_exp = cfg_.num_experts;
    const size_t d_ff = cfg_.moe_intermediate_size;
    m.expert_gate.resize(n_exp);
    m.expert_up.resize(n_exp);
    m.expert_down.resize(n_exp);
    for (size_t e = 0; e < n_exp; ++e) {
        const std::string ep = lp + "mlp.experts." + std::to_string(e) + ".";
        m.expert_gate[e] = require_mtp(ep + "gate_proj.weight");
        m.expert_up[e] = require_mtp(ep + "up_proj.weight");
        m.expert_down[e] = require_mtp(ep + "down_proj.weight");
        if (!expect2(m.expert_gate[e], d_ff, H, "expert gate") ||
            !expect2(m.expert_up[e], d_ff, H, "expert up") ||
            !expect2(m.expert_down[e], H, d_ff, "expert down")) {
            return false;
        }
    }
    if (!expect2(lw.mlp_gate, n_exp, H, "mlp.gate")) return false;

    // State / scratch. hc_mix and the QSA kernels use the shared scratch buffers,
    // which were sized in load() before this call.
    mtp_qsa_ = QsaLayerState{};
    mtp_hn_.assign(hc_dim, 0.0f);
    mtp_en_.assign(H, 0.0f);
    mtp_x_.assign(2 * H, 0.0f);
    mtp_res_hc_.assign(hc_dim, 0.0f);
    mtp_attn_mixed_.assign(H, 0.0f);
    mtp_attn_inject_.assign(hc, 0.0f);
    mtp_attn_out_.assign(H, 0.0f);
    mtp_ffn_mixed_.assign(H, 0.0f);
    mtp_ffn_inject_.assign(hc, 0.0f);
    mtp_ffn_out_.assign(H, 0.0f);
    mtp_logits_.assign(cfg_.vocab_size, 0.0f);
    mtp_hidden_.assign(H, 0.0f);
    mtp_h_step_.assign(hc_dim, 0.0f);
    mtp_h_last_.assign(hc_dim, 0.0f);
    mtp_route_.assign(n_exp, 0.0f);
    mtp_ranked_.assign(n_exp, {0.0f, 0u});
    mtp_exp_g_.assign(d_ff, 0.0f);
    mtp_exp_u_.assign(d_ff, 0.0f);
    mtp_exp_d_.assign(H, 0.0f);
    mtp_shared_g_.assign(cfg_.shared_expert_intermediate_size, 0.0f);
    mtp_shared_u_.assign(cfg_.shared_expert_intermediate_size, 0.0f);
    mtp_shared_d_.assign(H, 0.0f);

    mtp_loaded_ = true;
    mtp_pos_ = 0;
    fprintf(stderr, "[MTP] loaded %s: %u tensors, experts=%zu, eh_proj=%s, draft_lm_head=%s\n",
            path.c_str(), bbh.num_tensors, n_exp,
            m.eh_proj.dtype == DType::Q8_0 ? "Q8_0"
                : (m.eh_proj.dtype == DType::Q4_0 ? "Q4_0" : "F32"),
            m.draft_lm_head.data ? "Q4_0" : "shared");
    return true;
}

void Qwen4Model::mtp_truncate(int pos) {
    if (pos < 0) pos = 0;
    const size_t new_len = static_cast<size_t>(pos);
    const size_t n_kv = cfg_.num_key_value_heads;
    const size_t h_dim = cfg_.head_dim;
    const size_t idx_dim = cfg_.indexer_head_dim;
    const size_t kpool = std::max<size_t>(1, cfg_.indexer_compress_ratio);
    mtp_qsa_.k_cache.resize(new_len * n_kv * h_dim);
    mtp_qsa_.v_cache.resize(new_len * n_kv * h_dim);
    mtp_qsa_.idx_k_raw.resize(new_len * idx_dim);
    mtp_qsa_.idx_k_pooled.resize((new_len / kpool) * idx_dim);
    mtp_pos_ = pos;
}

void Qwen4Model::mtp_moe_token(const float* cur, float* out) {
    const size_t H = cfg_.hidden_size;
    const size_t n_exp = cfg_.num_experts;
    const size_t top_k = cfg_.num_experts_per_tok;
    const size_t d_ff = cfg_.moe_intermediate_size;
    const size_t d_sh = cfg_.shared_expert_intermediate_size;
    const LayerWeights& lw = mtp_.block;

    quantize_row_q8_0(cur, scratch_q8_.data(), scratch_d_.data(), H);
    matvec(*cpu_pool_, lw.mlp_gate.dtype, lw.mlp_gate.data, cur,
           scratch_q8_.data(), scratch_d_.data(), mtp_route_.data(), n_exp, H);
    softmax_inplace(mtp_route_.data(), n_exp);
    auto& ranked = mtp_ranked_;
    for (uint32_t e = 0; e < n_exp; ++e) ranked[e] = {mtp_route_[e], e};
    std::partial_sort(ranked.begin(), ranked.begin() + static_cast<std::ptrdiff_t>(top_k),
                      ranked.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
    float wsum = 0.0f;
    for (size_t k = 0; k < top_k; ++k) wsum += ranked[k].first;
    const float inv_w = (wsum > 0.0f) ? (1.0f / wsum) : 1.0f;

    std::fill(out, out + H, 0.0f);

    float sh_logit = 0.0f;
    const MatvecTask sh_tasks[3] = {
        {lw.sh_gate.dtype,        lw.sh_gate.data,        mtp_shared_g_.data(), d_sh},
        {lw.sh_up.dtype,          lw.sh_up.data,          mtp_shared_u_.data(), d_sh},
        {lw.sh_expert_gate.dtype, lw.sh_expert_gate.data, &sh_logit,            1},
    };
    matvec_multi(*cpu_pool_, sh_tasks, 3, cur, scratch_q8_.data(), scratch_d_.data(), H);
    silu_mul_inplace(mtp_shared_g_.data(), mtp_shared_u_.data(), d_sh);
    quantize_row_q8_0(mtp_shared_g_.data(), scratch_inter_q8_.data(), scratch_inter_d_.data(), d_sh);
    matvec(*cpu_pool_, lw.sh_down.dtype, lw.sh_down.data, mtp_shared_g_.data(),
           scratch_inter_q8_.data(), scratch_inter_d_.data(), mtp_shared_d_.data(), H, d_sh);

    for (size_t k = 0; k < top_k; ++k) {
        const uint32_t e = ranked[k].second;
        const float rw = ranked[k].first * inv_w;
        matvec(*cpu_pool_, mtp_.expert_gate[e].dtype, mtp_.expert_gate[e].data, cur,
               scratch_q8_.data(), scratch_d_.data(), mtp_exp_g_.data(), d_ff, H);
        matvec(*cpu_pool_, mtp_.expert_up[e].dtype, mtp_.expert_up[e].data, cur,
               scratch_q8_.data(), scratch_d_.data(), mtp_exp_u_.data(), d_ff, H);
        silu_mul_inplace(mtp_exp_g_.data(), mtp_exp_u_.data(), d_ff);
        quantize_row_q8_0(mtp_exp_g_.data(), scratch_inter_q8_.data(), scratch_inter_d_.data(), d_ff);
        matvec(*cpu_pool_, mtp_.expert_down[e].dtype, mtp_.expert_down[e].data, mtp_exp_g_.data(),
               scratch_inter_q8_.data(), scratch_inter_d_.data(), mtp_exp_d_.data(), H, d_ff);
        for (size_t j = 0; j < H; ++j) out[j] += rw * mtp_exp_d_[j];
    }

    const float sh_scale = fast_sigmoid(sh_logit);
    for (size_t j = 0; j < H; ++j) out[j] += sh_scale * mtp_shared_d_[j];
}

void Qwen4Model::mtp_block_step(const float* h_prev, int32_t token, int pos,
                                float* logits, float* h_out) {
    const size_t H = cfg_.hidden_size;
    const size_t hc = cfg_.hc_count;
    const size_t hc_dim = hc * H;
    const LayerWeights& lw = mtp_.block;

    // The MTP pre-projections are zero-centred gammas like every other Qwen4 norm: the
    // checkpoint stores `w`, the forward applies `1 + w` (verified empirically -- raw
    // gammas leave the draft at rank ~190k of 248k, shifted ones predict the trunk's
    // argmax). Unlike hc_mix, the hidden norm reduces over the full hc*n_embd residual
    // as one vector, not per stream.
    rms_norm(h_prev, static_cast<const float*>(mtp_.hidden_norm.data), mtp_hn_.data(),
             hc_dim, cfg_.rms_norm_eps, true);
    engram_->get_token_embedding(token, mtp_en_.data());
    rms_norm(mtp_en_.data(), static_cast<const float*>(mtp_.emb_norm.data), mtp_en_.data(),
             H, cfg_.rms_norm_eps, true);

    // One matmul per hc stream: [enorm(e) ; hnorm(h)_s] -> res_hc_s.
    for (size_t s = 0; s < hc; ++s) {
        std::memcpy(mtp_x_.data(), mtp_en_.data(), H * sizeof(float));
        std::memcpy(mtp_x_.data() + H, mtp_hn_.data() + s * H, H * sizeof(float));
        quantize_row_q8_0(mtp_x_.data(), scratch_q8_.data(), scratch_d_.data(), 2 * H);
        matvec(*cpu_pool_, mtp_.eh_proj.dtype, mtp_.eh_proj.data, mtp_x_.data(),
               scratch_q8_.data(), scratch_d_.data(), mtp_res_hc_.data() + s * H, H, 2 * H);
    }

    if (!logits && !h_out) {
        hc_mix(mtp_res_hc_.data(), lw.attn_hc, mtp_attn_mixed_.data(), nullptr);
        qsa_kv_sync_batch(lw, mtp_qsa_, mtp_attn_mixed_.data(), pos, 1);
        mtp_pos_ = pos + 1;
        return;
    }

    hc_mix(mtp_res_hc_.data(), lw.attn_hc, mtp_attn_mixed_.data(), mtp_attn_inject_.data());
    qsa_token_impl(lw, mtp_qsa_, mtp_attn_mixed_.data(), pos, mtp_attn_out_.data(), nullptr);
    hc_combine(mtp_res_hc_.data(), mtp_attn_out_.data(), mtp_attn_inject_.data());

    hc_mix(mtp_res_hc_.data(), lw.mlp_hc, mtp_ffn_mixed_.data(), mtp_ffn_inject_.data());
    mtp_moe_token(mtp_ffn_mixed_.data(), mtp_ffn_out_.data());
    hc_combine(mtp_res_hc_.data(), mtp_ffn_out_.data(), mtp_ffn_inject_.data());

    if (h_out) std::memcpy(h_out, mtp_res_hc_.data(), hc_dim * sizeof(float));
    mtp_pos_ = pos + 1;

    if (!logits) return;
    hc_mix(mtp_res_hc_.data(), mtp_.head, mtp_hidden_.data(), nullptr);
    quantize_row_q8_0(mtp_hidden_.data(), scratch_q8_.data(), scratch_d_.data(), H);
    const void* head_w = mtp_.draft_lm_head.data ? mtp_.draft_lm_head.data : lm_head_.data;
    const DType head_dt = mtp_.draft_lm_head.data ? mtp_.draft_lm_head.dtype : lm_head_.dtype;
    matvec(*cpu_pool_, head_dt, head_w, mtp_hidden_.data(),
           scratch_q8_.data(), scratch_d_.data(), logits, cfg_.vocab_size, H);

    static const bool dbg = (std::getenv("Q4E_MTP_DEBUG") != nullptr);
    if (dbg) {
        static int dbg_calls = 0;
        if (dbg_calls < 12) {
            auto rms = [](const float* p, size_t n) {
                double ss = 0.0;
                for (size_t i = 0; i < n; ++i) ss += static_cast<double>(p[i]) * p[i];
                return std::sqrt(ss / static_cast<double>(n));
            };
            float lmax = logits[0], lmin = logits[0];
            double lmean = 0.0;
            for (size_t i = 0; i < cfg_.vocab_size; ++i) {
                lmax = std::max(lmax, logits[i]);
                lmin = std::min(lmin, logits[i]);
                lmean += logits[i];
            }
            lmean /= static_cast<double>(cfg_.vocab_size);
            fprintf(stderr,
                    "[MTPRMS] #%d pos=%d h=%.4f en=%.4f eh=%.4f attn=%.4f ffn=%.4f hid=%.4f "
                    "logit max=%.3f mean=%.3f min=%.3f\n",
                    dbg_calls, pos, rms(h_prev, hc_dim), rms(mtp_en_.data(), H),
                    rms(mtp_res_hc_.data(), hc_dim), rms(mtp_attn_out_.data(), H),
                    rms(mtp_ffn_out_.data(), H), rms(mtp_hidden_.data(), H),
                    static_cast<double>(lmax), lmean, static_cast<double>(lmin));
            ++dbg_calls;
        }
    }
}

void Qwen4Model::mtp_sync_rows(const int32_t* tokens, const float* h_rows, int start_pos,
                               size_t n_tokens, const float* h_before) {
    if (!mtp_active() || n_tokens == 0 || !h_rows) return;
    if (mtp_pos_ != start_pos) mtp_truncate(start_pos);

    // Batched KV-only prefill sync: eh_proj -> attn hc_mix -> idx_qk/k/v KV append
    // (skips Q projection, causal attention, o_proj, and MTP MoE since residuals come from trunk).
    const size_t H = cfg_.hidden_size;
    const size_t hc = cfg_.hc_count;
    const size_t hc_dim = hc * H;
    const size_t eh_in = 2 * H;
    const size_t nblk_in = (eh_in + 31) / 32;
    const size_t q8_stride_in = nblk_in * 32;
    const size_t chunk = 16;

    std::vector<float> hn, en, xb, res, amix;
    std::vector<int8_t> xq8;
    std::vector<float> xd;

    for (size_t t0 = 0; t0 < n_tokens; t0 += chunk) {
        const size_t n = std::min(chunk, n_tokens - t0);
        const size_t rows = n * hc;
        hn.assign(n * hc_dim, 0.0f);
        en.assign(n * H, 0.0f);
        xb.assign(rows * eh_in, 0.0f);
        for (size_t t = 0; t < n; ++t) {
            const float* hp = (t0 + t == 0) ? h_before : (h_rows + (t0 + t - 1) * hc_dim);
            if (!hp) hp = h_rows;  // position 0 has no previous hidden; seed with its own
            rms_norm(hp, static_cast<const float*>(mtp_.hidden_norm.data),
                     hn.data() + t * hc_dim, hc_dim, cfg_.rms_norm_eps, true);
            engram_->get_token_embedding(tokens[t0 + t], en.data() + t * H);
            rms_norm(en.data() + t * H, static_cast<const float*>(mtp_.emb_norm.data),
                     en.data() + t * H, H, cfg_.rms_norm_eps, true);
        }
        for (size_t t = 0; t < n; ++t) {
            for (size_t s = 0; s < hc; ++s) {
                float* row = xb.data() + (t * hc + s) * eh_in;
                std::memcpy(row, en.data() + t * H, H * sizeof(float));
                std::memcpy(row + H, hn.data() + t * hc_dim + s * H, H * sizeof(float));
            }
        }
        xq8.assign(rows * q8_stride_in, 0);
        xd.assign(rows * nblk_in, 0.0f);
        for (size_t r = 0; r < rows; ++r) {
            quantize_row_q8_0(xb.data() + r * eh_in, xq8.data() + r * q8_stride_in,
                              xd.data() + r * nblk_in, eh_in);
        }
        res.assign(rows * H, 0.0f);
        matmul(*cpu_pool_, mtp_.eh_proj.dtype, mtp_.eh_proj.data, xb.data(), eh_in,
               xq8.data(), xd.data(), q8_stride_in, nblk_in, res.data(), rows, H, eh_in);

        amix.assign(n * H, 0.0f);
        hc_mix_batch(n, res.data(), mtp_.block.attn_hc, amix.data(), nullptr);
        qsa_kv_sync_batch(mtp_.block, mtp_qsa_, amix.data(), start_pos + static_cast<int>(t0), n);
        mtp_pos_ = start_pos + static_cast<int>(t0 + n);
    }
    mtp_h_last_.assign(h_rows + (n_tokens - 1) * hc_dim, h_rows + n_tokens * hc_dim);
}

int32_t Qwen4Model::mtp_argmax(const float* logits) const {
    size_t best = 0;
    float bv = logits[0];
    for (size_t i = 1; i < cfg_.vocab_size; ++i) {
        if (logits[i] > bv) { bv = logits[i]; best = i; }
    }
    return static_cast<int32_t>(best);
}

bool Qwen4Model::mtp_draft(int32_t next_token, std::vector<int32_t>& out) {
    out.clear();
    if (!mtp_active()) return false;
    if (mtp_pos_ != cur_pos_) {
        fprintf(stderr, "[MTP] draft skipped: kv=%d trunk=%d\n", mtp_pos_, cur_pos_);
        return false;
    }
    std::vector<float> h(mtp_h_last_);
    int32_t tok = next_token;
    mtp_draft_h_.clear();
    mtp_draft_start_ = cur_pos_;
    for (int i = 0; i < opts_.mtp_drafts; ++i) {
        mtp_block_step(h.data(), tok, cur_pos_ + i, mtp_logits_.data(), mtp_h_step_.data());
        bool finite = true;
        const size_t V = cfg_.vocab_size;
        for (size_t j = 0; j < V; j += 64) {
            if (!std::isfinite(mtp_logits_[j])) { finite = false; break; }
        }
        if (!finite) {
            fprintf(stderr, "[MTP] non-finite draft logits at step %d; disabling this round\n", i);
            mtp_truncate(cur_pos_);
            mtp_draft_start_ = -1;
            out.clear();
            return false;
        }
        tok = mtp_argmax(mtp_logits_.data());
        out.push_back(tok);
        mtp_draft_h_.push_back(std::vector<float>(mtp_h_step_.begin(), mtp_h_step_.end()));
        h = mtp_h_step_;
    }
    mtp_pos_ = cur_pos_ + opts_.mtp_drafts;
    return true;
}

bool Qwen4Model::forward_tokens(const int32_t* tokens, size_t n_tokens, std::vector<float>& out_logits) {
    if (n_tokens == 0) return false;
    // First single-token call marks the end of prefill: snapshot the cumulative cache
    // telemetry so the report can separate prefill from decode I/O waits.
    if (n_tokens == 1 && !prefill_telem_valid_ && experts_) {
        prefill_telem_ = experts_->telemetry();
        prefill_telem_valid_ = true;
    }
    auto t0 = std::chrono::steady_clock::now();
    StageProfile* prof = (n_tokens > 1 && !verify_capture_) ? &prefill_prof_ : &decode_prof_;

    // 1. Launch async Engram SSD prefetch BEFORE Layer 0 begins!
    std::vector<uint64_t> ple_rows;
    std::vector<float> engram_emb_all;
    const size_t ple_emb_stride = engram_->has_engram()
        ? static_cast<size_t>(engram_->engram_header().num_heads) * engram_->engram_header().row_dim
        : 0;
    if (engram_->has_engram()) {
        engram_->compute_ple_rows(tokens, n_tokens,
                                  token_history_.data(), token_history_.size(),
                                  ple_rows);
        engram_->prefetch_engram_async(ple_rows);
    }

    const size_t H = cfg_.hidden_size;
    const size_t hc = cfg_.hc_count;
    const size_t hc_dim = hc * H;

    // 2. Embed tokens & broadcast to 4-stream residual [T, hc, H]
    std::vector<float> res_hc(n_tokens * hc_dim);
    std::vector<float> tok_emb(H);
    for (size_t t = 0; t < n_tokens; ++t) {
        engram_->get_token_embedding(tokens[t], tok_emb.data());
        for (size_t s = 0; s < hc; ++s) {
            std::memcpy(res_hc.data() + t * hc_dim + s * H, tok_emb.data(), H * sizeof(float));
        }
    }

    std::vector<float> attn_mixed(n_tokens * H);
    std::vector<float> attn_inject(n_tokens * hc);
    std::vector<float> attn_out(n_tokens * H);
    std::vector<float> ffn_mixed(n_tokens * H);
    std::vector<float> ffn_inject(n_tokens * hc);
    std::vector<float> ffn_out(n_tokens * H);

    static const bool no_batch_prefill = (std::getenv("Q4E_NO_BATCH_PREFILL") != nullptr);
    static const bool trace_layers = (std::getenv("Q4E_TRACE_LAYERS") != nullptr);
    auto vec_l2_sum = [](const float* p, size_t n, double& l2_out, double& sum_out) {
        double ss = 0.0, s = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const double v = static_cast<double>(p[i]);
            ss += v * v;
            s += v;
        }
        l2_out = std::sqrt(ss);
        sum_out = s;
    };

    // 3. Static 40-layer Qwen4 trunk
    for (uint32_t l = 0; l < cfg_.num_hidden_layers; ++l) {
        if (static_cast<int32_t>(l) == cfg_.ple_layer_idx && engram_->has_engram()) {
            engram_emb_all.resize(n_tokens * ple_emb_stride);
            engram_->wait_and_gather_engram(ple_rows, engram_emb_all.data());
            for (size_t t = 0; t < n_tokens; ++t) {
                run_ple(res_hc.data() + t * hc_dim, engram_emb_all.data() + t * ple_emb_stride, l);
                if (verify_capture_ && verify_ple_idx_ < ple_snaps_.size()) {
                    ple_snaps_[verify_ple_idx_] = ple_conv_hist_;
                    ++verify_ple_idx_;
                }
            }
        }

        // Token Mixer (GDN or QSA): batched projections across n_tokens + sequential causal state
        if (n_tokens == 1) {
            float* r = res_hc.data();
            const auto thc0 = std::chrono::steady_clock::now();
            hc_mix(r, layers_[l].attn_hc, attn_mixed.data(), attn_inject.data());
            prof->hc_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - thc0).count();
            if (opts_.lookahead_prefetch && (la_mode_ == 2 || la_mode_ == 3)) {
                prefetch_layer_lookahead(l, attn_mixed.data(), false, 8, 6, prof);
            }
            if (layers_[l].is_linear) {
                run_gdn_token(l, attn_mixed.data(), cur_pos_, attn_out.data(), prof);
            } else {
                run_qsa_token(l, attn_mixed.data(), cur_pos_, attn_out.data(), prof);
            }
            const auto thc1 = std::chrono::steady_clock::now();
            hc_combine(r, attn_out.data(), attn_inject.data());
            prof->hc_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - thc1).count();
        } else if (no_batch_prefill) {
            for (size_t t = 0; t < n_tokens; ++t) {
                float* r = res_hc.data() + t * hc_dim;
                const auto thc0 = std::chrono::steady_clock::now();
                hc_mix(r, layers_[l].attn_hc, attn_mixed.data() + t * H, attn_inject.data() + t * hc);
                prof->hc_ms += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - thc0).count();
                if (layers_[l].is_linear) {
                    run_gdn_token(l, attn_mixed.data() + t * H, cur_pos_ + static_cast<int>(t), attn_out.data() + t * H, prof);
                } else {
                    run_qsa_token(l, attn_mixed.data() + t * H, cur_pos_ + static_cast<int>(t), attn_out.data() + t * H, prof);
                }
                const auto thc1 = std::chrono::steady_clock::now();
                hc_combine(r, attn_out.data() + t * H, attn_inject.data() + t * hc);
                prof->hc_ms += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - thc1).count();
            }
        } else {
            const auto thc0 = std::chrono::steady_clock::now();
            hc_mix_batch(n_tokens, res_hc.data(), layers_[l].attn_hc,
                         attn_mixed.data(), attn_inject.data());
            prof->hc_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - thc0).count();
            if (layers_[l].is_linear) {
                run_gdn_batch(l, attn_mixed.data(), n_tokens, attn_out.data(), prof);
            } else {
                run_qsa_batch(l, attn_mixed.data(), cur_pos_, n_tokens, attn_out.data(), prof);
            }
            const auto thc1 = std::chrono::steady_clock::now();
            for (size_t t = 0; t < n_tokens; ++t) {
                hc_combine(res_hc.data() + t * hc_dim, attn_out.data() + t * H,
                           attn_inject.data() + t * hc);
            }
            prof->hc_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - thc1).count();
        }

        // MoE FFN
        const auto tmhc0 = std::chrono::steady_clock::now();
        if (no_batch_prefill && n_tokens > 1) {
            for (size_t t = 0; t < n_tokens; ++t) {
                hc_mix(res_hc.data() + t * hc_dim, layers_[l].mlp_hc,
                       ffn_mixed.data() + t * H, ffn_inject.data() + t * hc);
            }
        } else {
            hc_mix_batch(n_tokens, res_hc.data(), layers_[l].mlp_hc,
                         ffn_mixed.data(), ffn_inject.data());
        }
        prof->hc_ms += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - tmhc0).count();
        run_moe_layer_batch(l, ffn_mixed.data(), n_tokens, ffn_out.data(), prof);
        const auto tmhc1 = std::chrono::steady_clock::now();
        for (size_t t = 0; t < n_tokens; ++t) {
            hc_combine(res_hc.data() + t * hc_dim, ffn_out.data() + t * H,
                       ffn_inject.data() + t * hc);
        }
        prof->hc_ms += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - tmhc1).count();

        if (trace_layers && (n_tokens > 1 || decode_tokens_ == 0)) {
            const size_t last = n_tokens - 1;
            double attn_l2 = 0.0, attn_sum = 0.0;
            double ffn_l2 = 0.0, ffn_sum = 0.0;
            double res_l2 = 0.0, res_sum = 0.0;
            vec_l2_sum(attn_out.data() + last * H, H, attn_l2, attn_sum);
            vec_l2_sum(ffn_out.data() + last * H, H, ffn_l2, ffn_sum);
            vec_l2_sum(res_hc.data() + last * hc_dim, hc_dim, res_l2, res_sum);
            (void)attn_sum;
            (void)ffn_sum;
            fprintf(stderr, "[TRACE] %s L=%02u attn_l2=%.7f ffn_l2=%.7f res_l2=%.7f res_sum=%.7f\n",
                    (n_tokens > 1) ? "P" : "D", l, attn_l2, ffn_l2, res_l2, res_sum);
        }
    }

    // 4. Final Hyper-Connection Mixer + LM Head
    out_logits.resize(cfg_.vocab_size);
    const auto tfhc0 = std::chrono::steady_clock::now();
    auto tlm0 = tfhc0;
    if (verify_capture_) {
        // Verification pass: project every row (head mixer + batched lm_head).
        verify_hidden_.resize(n_tokens * H);
        for (size_t t = 0; t < n_tokens; ++t) {
            hc_mix(res_hc.data() + t * hc_dim, head_hc_,
                   verify_hidden_.data() + t * H, nullptr);
        }
        tlm0 = std::chrono::steady_clock::now();
        prof->hc_ms += std::chrono::duration<double, std::milli>(tlm0 - tfhc0).count();
        const size_t nblk_h = (H + 31) / 32;
        const size_t q8_stride_h = nblk_h * 32;
        std::vector<int8_t> vq8(n_tokens * q8_stride_h);
        std::vector<float> vd(n_tokens * nblk_h);
        for (size_t t = 0; t < n_tokens; ++t) {
            quantize_row_q8_0(verify_hidden_.data() + t * H,
                              vq8.data() + t * q8_stride_h,
                              vd.data() + t * nblk_h, H);
        }
        verify_all_logits_.assign(n_tokens * cfg_.vocab_size, 0.0f);
        matmul(*cpu_pool_, lm_head_.dtype, lm_head_.data, verify_hidden_.data(), H,
               vq8.data(), vd.data(), q8_stride_h, nblk_h,
               verify_all_logits_.data(), n_tokens, cfg_.vocab_size, H);
        std::copy(verify_all_logits_.end() - static_cast<ptrdiff_t>(cfg_.vocab_size),
                  verify_all_logits_.end(), out_logits.begin());
    } else {
        const float* last_hc = res_hc.data() + (n_tokens - 1) * hc_dim;
        std::vector<float> final_hidden(H);
        hc_mix(last_hc, head_hc_, final_hidden.data(), nullptr);
        tlm0 = std::chrono::steady_clock::now();
        prof->hc_ms += std::chrono::duration<double, std::milli>(tlm0 - tfhc0).count();
        quantize_row_q8_0(final_hidden.data(), scratch_q8_.data(), scratch_d_.data(), H);
        bool lm_done = false;
        if (htp_ && htp_->ready() && lm_head_dsp_va_ != 0) {
            if (lm_head_.dtype == DType::Q8_0) {
                lm_done = htp_->matvec_q8_0(lm_head_dsp_va_, cfg_.vocab_size, static_cast<uint32_t>(H),
                                            scratch_q8_.data(), scratch_d_.data(), out_logits.data());
            } else if (lm_head_.dtype == DType::Q4_0) {
                lm_done = htp_->matvec_q4_0(lm_head_dsp_va_, cfg_.vocab_size, static_cast<uint32_t>(H),
                                            scratch_q8_.data(), scratch_d_.data(), out_logits.data());
            }
        }
        if (!lm_done) {
            matvec(*cpu_pool_, lm_head_.dtype, lm_head_.data, final_hidden.data(),
                   scratch_q8_.data(), scratch_d_.data(), out_logits.data(), cfg_.vocab_size, H);
        }
    }
    prof->lm_head_ms += std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - tlm0).count();

    // Phase 9: keep the MTP block's KV aligned with the trunk positions. The MTP head
    // consumes the pre-mixer residual, so this has to run while res_hc is still live.
    if (!verify_capture_) {
        if (mtp_active()) {
            const float* h_before = (trunk_last_h_.size() == hc_dim) ? trunk_last_h_.data() : nullptr;
            const auto tsync0 = std::chrono::steady_clock::now();
            mtp_sync_rows(tokens, res_hc.data(), cur_pos_, n_tokens, h_before);
            if (std::getenv("Q4E_MTP_STATS")) {
                fprintf(stderr, "[MTP sync] tokens=%zu ms=%.1f\n", n_tokens,
                        std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - tsync0).count());
            }
        }
        trunk_last_h_.assign(res_hc.end() - static_cast<std::ptrdiff_t>(hc_dim), res_hc.end());
    } else if (mtp_active()) {
        verify_res_hc_ = res_hc;
        verify_h_rows_ = n_tokens;
    }

    // Update position & history
    cur_pos_ += static_cast<int>(n_tokens);
    token_history_.insert(token_history_.end(), tokens, tokens + n_tokens);
    if (token_history_.size() > 8) {
        token_history_.erase(token_history_.begin(),
                             token_history_.begin() + static_cast<ptrdiff_t>(token_history_.size() - 8));
    }

    auto t1 = std::chrono::steady_clock::now();
    const double dt_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (verify_capture_) {
        decode_ms_ += dt_ms;
    } else if (n_tokens > 1) {
        prefill_ms_ += dt_ms;
        prefill_tokens_ += n_tokens;
    } else {
        decode_ms_ += dt_ms;
        decode_tokens_ += 1;
    }
    return true;
}

void Qwen4Model::snapshot_state() {
    const size_t n_lin = linear_states_.size();
    snap_gdn_.resize(n_lin);
    for (size_t l = 0; l < n_lin; ++l) {
        snap_gdn_[l].conv = linear_states_[l].conv_hist;
        snap_gdn_[l].ssm = linear_states_[l].ssm_state;
    }
    snap_ple_ = ple_conv_hist_;
    snap_pos_ = cur_pos_;
    snap_history_ = token_history_;
    pre_verify_h_ = trunk_last_h_;
    const size_t n_qsa = qsa_states_.size();
    snap_qsa_k_.resize(n_qsa);
    snap_qsa_v_.resize(n_qsa);
    snap_qsa_idx_.resize(n_qsa);
    snap_qsa_pooled_.resize(n_qsa);
    for (size_t l = 0; l < n_qsa; ++l) {
        snap_qsa_k_[l] = qsa_states_[l].k_cache.size();
        snap_qsa_v_[l] = qsa_states_[l].v_cache.size();
        snap_qsa_idx_[l] = qsa_states_[l].idx_k_raw.size();
        snap_qsa_pooled_[l] = qsa_states_[l].idx_k_pooled.size();
    }
    snap_valid_ = true;
}

void Qwen4Model::restore_state(size_t keep_steps) {
    if (!snap_valid_) return;
    if (verify_pending_tokens_) {
        decode_tokens_ += keep_steps;
        verify_pending_tokens_ = false;
    }
    const size_t M = verify_tokens_.size();
    if (keep_steps >= M && M > 0) {
        return; // All speculative tokens accepted: live state already matches M steps.
    }
    const size_t nv = cfg_.linear_num_value_heads;
    const size_t hv = cfg_.linear_value_head_dim;

    // 1. GDN: restore the pre-verify snapshot, then replay the accepted prefix.
    std::vector<float> dummy(nv * hv);
    for (size_t l = 0; l < linear_states_.size(); ++l) {
        LinearLayerState& st = linear_states_[l];
        st.conv_hist = snap_gdn_[l].conv;
        st.ssm_state = snap_gdn_[l].ssm;
        if (keep_steps == 0 || M == 0) continue;
        if (l >= cap_qkv_.size() || cap_qkv_[l].empty() || cap_qkv_[l].size() % M != 0) continue;
        const size_t conv_dim = cap_qkv_[l].size() / M;
        const size_t vdim = cap_z_[l].size() / M;
        for (size_t t = 0; t < keep_steps && t < M; ++t) {
            run_gdn_state_step(l,
                               cap_qkv_[l].data() + t * conv_dim,
                               cap_z_[l].data() + t * vdim,
                               cap_a_[l].data() + t * nv,
                               cap_b_[l].data() + t * nv,
                               dummy.data());
        }
    }

    // 2. PLE history: per-token snapshots taken during the verify pass.
    if (keep_steps > 0 && !ple_snaps_.empty()) {
        const size_t idx = std::min(keep_steps, ple_snaps_.size()) - 1;
        if (!ple_snaps_[idx].empty()) ple_conv_hist_ = ple_snaps_[idx];
    } else {
        ple_conv_hist_ = snap_ple_;
    }

    // 3. QSA caches: append-only, so truncation to the accepted length is exact.
    const size_t new_len = static_cast<size_t>(std::max(0, snap_pos_)) + keep_steps;
    const size_t n_kv = cfg_.num_key_value_heads;
    const size_t hdim = cfg_.head_dim;
    const size_t idx_dim = cfg_.indexer_head_dim;
    const size_t kpool = std::max<size_t>(1, cfg_.indexer_compress_ratio);
    for (size_t l = 0; l < qsa_states_.size(); ++l) {
        QsaLayerState& st = qsa_states_[l];
        st.k_cache.resize(new_len * n_kv * hdim);
        st.v_cache.resize(new_len * n_kv * hdim);
        st.idx_k_raw.resize(new_len * idx_dim);
        st.idx_k_pooled.resize((new_len / kpool) * idx_dim);
    }

    // 4. Scalar state + token history.
    cur_pos_ = static_cast<int>(new_len);
    token_history_ = snap_history_;
    for (size_t t = 0; t < keep_steps && t < verify_tokens_.size(); ++t) {
        token_history_.push_back(verify_tokens_[t]);
    }
    if (token_history_.size() > 8) {
        token_history_.erase(token_history_.begin(),
                             token_history_.begin() + static_cast<ptrdiff_t>(token_history_.size() - 8));
    }
}

bool Qwen4Model::forward_tokens_verify(const int32_t* tokens, size_t n_tokens,
                                       std::vector<float>& out_all_logits) {
    if (n_tokens < 2) return false;
    snapshot_state();
    verify_tokens_.assign(tokens, tokens + n_tokens);
    verify_ple_idx_ = 0;
    ple_snaps_.assign(n_tokens, {});
    cap_qkv_.assign(linear_states_.size(), {});
    cap_z_.assign(linear_states_.size(), {});
    cap_a_.assign(linear_states_.size(), {});
    cap_b_.assign(linear_states_.size(), {});
    verify_capture_ = true;
    verify_pending_tokens_ = true;
    std::vector<float> tmp;
    const bool ok = forward_tokens(tokens, n_tokens, tmp);
    verify_capture_ = false;
    if (ok) out_all_logits = verify_all_logits_;
    else verify_pending_tokens_ = false;
    return ok;
}

void Qwen4Model::rollback_verify(size_t keep_steps) {
    if (!snap_valid_) return;
    restore_state(keep_steps);
    if (!mtp_active()) return;

    const size_t M = verify_tokens_.size();
    const size_t keep = std::min(keep_steps, M);
    const size_t K = static_cast<size_t>(std::max(0, opts_.mtp_drafts));
    const size_t hc_dim = static_cast<size_t>(cfg_.hc_count) * cfg_.hidden_size;
    if (mtp_draft_start_ != snap_pos_ || mtp_draft_h_.empty()) {
        // This round was verified without an MTP draft chain (n-gram drafter, direct
        // API use, ...). Rebuild the KV from the trunk residuals so the cache stays in
        // lockstep instead of silently falling behind cur_pos_.
        mtp_truncate(snap_pos_);
        if (keep > 0 && verify_res_hc_.size() >= keep * hc_dim) {
            mtp_sync_rows(verify_tokens_.data(), verify_res_hc_.data(), snap_pos_, keep,
                          pre_verify_h_.data());
        }
    } else {
        // The draft chain wrote positions [snap_pos_, snap_pos_ + K). Committed tokens are
        // [snap_pos_, snap_pos_ + keep), so truncation alone is exact unless every draft
        // (and therefore the sampled head token) was accepted.
        mtp_truncate(snap_pos_ + static_cast<int>(std::min(keep, K)));
        if (keep == M && M == K + 1 && mtp_draft_h_.size() == K && K > 0) {
            // All accepted: the chain stopped at the last draft's own hidden, so append the
            // KV row the next attention position needs for the final committed token.
            mtp_block_step(mtp_draft_h_.back().data(), verify_tokens_[M - 1],
                           snap_pos_ + static_cast<int>(M) - 1, nullptr, nullptr);
        }
    }
    if (keep > 0 && verify_res_hc_.size() >= keep * hc_dim) {
        trunk_last_h_.assign(verify_res_hc_.begin() + static_cast<std::ptrdiff_t>((keep - 1) * hc_dim),
                             verify_res_hc_.begin() + static_cast<std::ptrdiff_t>(keep * hc_dim));
    } else {
        trunk_last_h_ = pre_verify_h_;
    }
    mtp_h_last_ = trunk_last_h_;
    if (mtp_pos_ != cur_pos_ && std::getenv("Q4E_MTP_DEBUG")) {
        fprintf(stderr, "[MTP] rollback desync: kv=%d cur_pos=%d keep=%zu M=%zu\n",
                mtp_pos_, cur_pos_, keep, M);
    }
}

double Qwen4Model::bench_lm_head_rows_ms(size_t M) {
    const size_t H = cfg_.hidden_size;
    const size_t nblk = (H + 31) / 32;
    const size_t q8_stride = nblk * 32;
    std::vector<float> x(M * H, 0.125f);
    std::vector<int8_t> q8(M * q8_stride);
    std::vector<float> d(M * nblk);
    for (size_t r = 0; r < M; ++r) {
        quantize_row_q8_0(x.data() + r * H, q8.data() + r * q8_stride, d.data() + r * nblk, H);
    }
    std::vector<float> y(M * cfg_.vocab_size);
    const auto t0 = std::chrono::steady_clock::now();
    matmul(*cpu_pool_, lm_head_.dtype, lm_head_.data, x.data(), H,
           q8.data(), d.data(), q8_stride, nblk, y.data(), M, cfg_.vocab_size, H);
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
}

InferenceTelemetry Qwen4Model::get_telemetry() const {    InferenceTelemetry it;
    it.prefill_ms = prefill_ms_;
    it.decode_ms = decode_ms_;
    it.prefill_tokens = prefill_tokens_;
    it.decode_tokens = decode_tokens_;
    it.prefill_prof = prefill_prof_;
    it.decode_prof = decode_prof_;
    if (engram_) it.engram = engram_->telemetry();
    if (experts_) it.experts = experts_->telemetry();
    if (prefill_telem_valid_) it.experts_prefill = prefill_telem_;
    if (htp_) it.npu = htp_->telemetry();
    return it;
}

void Qwen4Model::reset_telemetry() {
    prefill_ms_ = 0.0;
    decode_ms_ = 0.0;
    prefill_tokens_ = 0;
    decode_tokens_ = 0;
    prefill_prof_ = {};
    decode_prof_ = {};
    prefill_telem_ = {};
    prefill_telem_valid_ = false;
    if (engram_) engram_->reset_telemetry();
    if (experts_) experts_->reset_telemetry();
    if (htp_) htp_->reset_telemetry();
    la_pred_total_ = 0;
    la_pred_hits_ = 0;
    la_cold_total_ = 0;
    la_cold_covered_ = 0;
    for (auto& lp : la_pred_) lp.clear();
}

} // namespace q4e
