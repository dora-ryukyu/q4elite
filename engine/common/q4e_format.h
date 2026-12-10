#pragma once

#include <cstdint>
#include <cstring>

namespace q4e {

inline constexpr char kMagic[8] = {'Q', '4', 'E', 'L', 'I', 'T', 'E', '1'};
inline constexpr uint32_t kFormatVersion = 1;
inline constexpr uint64_t kDiskAlign = 4096ULL;

enum class FileKind : uint32_t {
    BACKBONE = 1,
    EXPERTS  = 2,
    ENGRAM   = 3,
    EMBED    = 4,
};

enum class DType : uint32_t {
    F32            = 0,
    F16            = 1,
    BF16           = 2,
    Q8_0           = 3,
    Q4_0           = 4,
    Q4_0_BITSLICED = 5,
    Q8_ROW128      = 6,
    Q8_ROW         = 7,
    Q6_0           = 8,
};

enum HeaderFlags : uint32_t {
    FLAG_V_ORDER_HF_GROUPED = 1u << 0,
    FLAG_NORMS_RAW_HF       = 1u << 1,
    FLAG_FROM_FP8_SOURCE    = 1u << 2,
};

struct Q4ECommonHeader {
    char     magic[8];
    uint32_t version;
    uint32_t file_kind;
    uint64_t header_bytes;
    uint64_t payload_bytes;
    uint32_t hidden_size;
    uint32_t num_hidden_layers;
    uint32_t num_experts;
    uint32_t moe_intermediate_size;
    uint32_t vocab_size;
    uint32_t flags;
    uint64_t reserved;
};
static_assert(sizeof(Q4ECommonHeader) == 64, "Q4ECommonHeader must be 64 bytes");

struct Q4EBackboneHeader {
    uint32_t num_tensors;
    uint32_t config_json_bytes;
    uint64_t config_json_offset;
    uint64_t table_offset;
    uint64_t reserved[5];
};
static_assert(sizeof(Q4EBackboneHeader) == 64, "Q4EBackboneHeader must be 64 bytes");

struct Q4ETensorEntry {
    char     name[96];
    uint32_t dtype;
    uint32_t ndim;
    uint64_t shape[4];
    uint64_t data_offset;
    uint64_t data_bytes;
    uint64_t reserved;
};
static_assert(sizeof(Q4ETensorEntry) == 160, "Q4ETensorEntry must be 160 bytes");

struct Q4EExpertsHeader {
    uint32_t expert_stride_bytes;
    uint32_t slice0_bytes;
    uint32_t slice1_bytes;
    uint32_t blocks_per_expert;
    uint32_t gate_blocks;
    uint32_t up_blocks;
    uint32_t down_blocks;
    uint32_t pad[9];
};
static_assert(sizeof(Q4EExpertsHeader) == 64, "Q4EExpertsHeader must be 64 bytes");

struct Q4EEngramHeader {
    uint32_t ple_layer_idx;
    uint32_t ngram_size;
    uint32_t heads_per_ngram;
    uint32_t num_heads;
    uint32_t row_dim;
    uint32_t row_dtype;
    uint32_t row_stride_bytes;
    uint32_t eos_token_id;
    uint32_t image_token_id;
    uint32_t reserved0;
    uint64_t total_rows;
    uint64_t multipliers[8];
    uint64_t head_offsets[32];
    uint64_t head_vocab_sizes[32];
    uint64_t reserved1[2];
};
static_assert(sizeof(Q4EEngramHeader) == 640, "Q4EEngramHeader must be 640 bytes");

struct Q4EEmbedHeader {
    uint32_t vocab_size;
    uint32_t hidden_size;
    uint32_t row_dtype;
    uint32_t row_stride_bytes;
    uint64_t reserved[6];
};
static_assert(sizeof(Q4EEmbedHeader) == 64, "Q4EEmbedHeader must be 64 bytes");

inline constexpr uint64_t align_up(uint64_t val, uint64_t align = kDiskAlign) noexcept {
    return (val + align - 1ULL) & ~(align - 1ULL);
}

inline bool validate_common_header(const Q4ECommonHeader& h, FileKind expected_kind) noexcept {
    return std::memcmp(h.magic, kMagic, 8) == 0 &&
           h.version == kFormatVersion &&
           h.file_kind == static_cast<uint32_t>(expected_kind) &&
           (h.header_bytes % kDiskAlign) == 0;
}

inline uint64_t expert_offset(const Q4ECommonHeader& ch,
                              const Q4EExpertsHeader& eh,
                              uint32_t layer_idx,
                              uint32_t expert_id) noexcept {
    const uint64_t idx = static_cast<uint64_t>(layer_idx) * ch.num_experts + expert_id;
    return ch.header_bytes + idx * eh.expert_stride_bytes;
}

} // namespace q4e
