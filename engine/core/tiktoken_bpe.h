#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace q4e {

class TiktokenBpe {
public:
    bool load(const std::string& tiktoken_model_path,
              const std::string& tokenizer_config_path = "");

    std::vector<int32_t> encode(const std::string& text) const;
    std::string decode(const std::vector<int32_t>& ids) const;
    std::string decode_token(int32_t id) const;

    size_t vocab_size() const noexcept { return id_to_bytes_.size(); }
    int32_t lookup_special(const std::string& token) const;

private:
    void bpe_encode_chunk(const std::string& bytes, std::vector<int32_t>& out) const;

    std::unordered_map<std::string, int32_t> bytes_to_id_;
    std::unordered_map<int32_t, std::string> id_to_bytes_;
    std::unordered_map<std::string, int32_t> special_to_id_;
    std::vector<std::pair<std::string, int32_t>> sorted_specials_;
};

} // namespace q4e
