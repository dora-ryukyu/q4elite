#include "tiktoken_bpe.h"
#include "json_lite.h"

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <limits>
#include <sstream>

namespace q4e {

namespace {

int b64_val(unsigned char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}

std::string b64_decode(const std::string& in) {
    std::string out;
    int val = 0, valb = -8;
    for (unsigned char c : in) {
        if (c == '=') break;
        int d = b64_val(c);
        if (d < 0) continue;
        val = (val << 6) + d;
        valb += 6;
        if (valb >= 0) {
            out.push_back(static_cast<char>((val >> valb) & 0xFF));
            valb -= 8;
        }
    }
    return out;
}

size_t utf8_char_len(unsigned char c) {
    if ((c & 0x80) == 0) return 1;
    if ((c & 0xE0) == 0xC0) return 2;
    if ((c & 0xF0) == 0xE0) return 3;
    if ((c & 0xF8) == 0xF0) return 4;
    return 1;
}

bool is_ascii_letter(unsigned char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}

bool is_ascii_digit(unsigned char c) {
    return (c >= '0' && c <= '9');
}

bool is_ascii_ws(unsigned char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}

// Lightweight UTF-8 pre-tokenizer approximating Qwen4 cl100k/o200k byte chunks
std::vector<std::string> pretokenize_chunks(const std::string& text) {
    std::vector<std::string> chunks;
    size_t i = 0;
    const size_t n = text.size();
    while (i < n) {
        unsigned char c = static_cast<unsigned char>(text[i]);
        if (c == '\r' || c == '\n') {
            size_t j = i + 1;
            while (j < n && (text[j] == '\r' || text[j] == '\n')) j++;
            chunks.push_back(text.substr(i, j - i));
            i = j;
        } else if (is_ascii_ws(c)) {
            size_t j = i + 1;
            while (j < n && is_ascii_ws(static_cast<unsigned char>(text[j])) &&
                   text[j] != '\r' && text[j] != '\n') {
                j++;
            }
            if (j < n && !is_ascii_ws(static_cast<unsigned char>(text[j])) && (j - i) == 1 && text[i] == ' ') {
                // Attach single leading space to following word/letter sequence (standard GPT/Qwen BPE)
                unsigned char nxt = static_cast<unsigned char>(text[j]);
                if (is_ascii_letter(nxt) || nxt >= 0x80) {
                    size_t k = j;
                    while (k < n) {
                        unsigned char ck = static_cast<unsigned char>(text[k]);
                        if (is_ascii_letter(ck)) { k++; }
                        else if (ck >= 0x80) { k += std::min(utf8_char_len(ck), n - k); }
                        else break;
                    }
                    chunks.push_back(text.substr(i, k - i));
                    i = k;
                    continue;
                }
            }
            chunks.push_back(text.substr(i, j - i));
            i = j;
        } else if (is_ascii_letter(c) || c >= 0x80) {
            size_t j = i;
            while (j < n) {
                unsigned char cj = static_cast<unsigned char>(text[j]);
                if (is_ascii_letter(cj)) { j++; }
                else if (cj >= 0x80) { j += std::min(utf8_char_len(cj), n - j); }
                else break;
            }
            chunks.push_back(text.substr(i, j - i));
            i = j;
        } else if (is_ascii_digit(c)) {
            // Digits chunked up to 3 (matching Qwen/GPT-4 tokenizer)
            size_t j = i;
            while (j < n && (j - i) < 3 && is_ascii_digit(static_cast<unsigned char>(text[j]))) j++;
            chunks.push_back(text.substr(i, j - i));
            i = j;
        } else {
            size_t j = i + 1;
            while (j < n) {
                unsigned char cj = static_cast<unsigned char>(text[j]);
                if (is_ascii_ws(cj) || is_ascii_letter(cj) || is_ascii_digit(cj) || cj >= 0x80) break;
                j++;
            }
            chunks.push_back(text.substr(i, j - i));
            i = j;
        }
    }
    return chunks;
}

} // namespace

bool TiktokenBpe::load(const std::string& tiktoken_model_path,
                       const std::string& tokenizer_config_path) {
    std::ifstream ifs(tiktoken_model_path);
    if (!ifs) return false;

    bytes_to_id_.clear();
    id_to_bytes_.clear();
    special_to_id_.clear();
    sorted_specials_.clear();

    std::string line;
    while (std::getline(ifs, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        auto sp = line.find(' ');
        if (sp == std::string::npos) continue;
        std::string raw = b64_decode(line.substr(0, sp));
        int32_t rank = static_cast<int32_t>(std::stol(line.substr(sp + 1)));
        bytes_to_id_[raw] = rank;
        id_to_bytes_[rank] = std::move(raw);
    }

    if (!tokenizer_config_path.empty()) {
        std::ifstream tfs(tokenizer_config_path);
        if (tfs) {
            std::ostringstream ss;
            ss << tfs.rdbuf();
            try {
                JsonVal root = JsonParser::parse(ss.str());
                if (const JsonVal* added = root.find("added_tokens_decoder")) {
                    if (added->type == JsonVal::OBJ) {
                        for (const auto& kv : added->obj) {
                            int32_t tid = static_cast<int32_t>(std::stol(kv.first));
                            if (const JsonVal* cont = kv.second.find("content")) {
                                std::string tok = cont->as_str();
                                if (!tok.empty()) {
                                    special_to_id_[tok] = tid;
                                    id_to_bytes_[tid] = tok;
                                    sorted_specials_.emplace_back(tok, tid);
                                }
                            }
                        }
                    }
                }
            } catch (...) {
                // Keep BPE base vocab even if optional tokenizer_config fails
            }
        }
    }

    std::sort(sorted_specials_.begin(), sorted_specials_.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
    return !bytes_to_id_.empty();
}

void TiktokenBpe::bpe_encode_chunk(const std::string& bytes, std::vector<int32_t>& out) const {
    if (bytes.empty()) return;
    auto exact = bytes_to_id_.find(bytes);
    if (exact != bytes_to_id_.end()) {
        out.push_back(exact->second);
        return;
    }

    std::vector<std::string> parts;
    parts.reserve(bytes.size());
    for (char c : bytes) {
        parts.emplace_back(1, c);
    }

    while (parts.size() > 1) {
        int32_t best_rank = std::numeric_limits<int32_t>::max();
        size_t best_idx = parts.size();
        for (size_t i = 0; i + 1 < parts.size(); ++i) {
            std::string merged = parts[i] + parts[i + 1];
            auto it = bytes_to_id_.find(merged);
            if (it != bytes_to_id_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_idx = i;
            }
        }
        if (best_idx == parts.size()) break;
        parts[best_idx] += parts[best_idx + 1];
        parts.erase(parts.begin() + static_cast<ptrdiff_t>(best_idx + 1));
    }

    for (const auto& p : parts) {
        auto it = bytes_to_id_.find(p);
        if (it != bytes_to_id_.end()) {
            out.push_back(it->second);
        }
    }
}

std::vector<int32_t> TiktokenBpe::encode(const std::string& text) const {
    std::vector<int32_t> ids;
    size_t pos = 0;
    while (pos < text.size()) {
        size_t next_sp_pos = text.size();
        int32_t next_sp_id = -1;
        size_t next_sp_len = 0;

        for (const auto& sp : sorted_specials_) {
            size_t found = text.find(sp.first, pos);
            if (found != std::string::npos && found < next_sp_pos) {
                next_sp_pos = found;
                next_sp_id = sp.second;
                next_sp_len = sp.first.size();
                if (found == pos) break;
            }
        }

        if (next_sp_pos > pos) {
            auto chunks = pretokenize_chunks(text.substr(pos, next_sp_pos - pos));
            for (const auto& ch : chunks) {
                bpe_encode_chunk(ch, ids);
            }
        }
        if (next_sp_id >= 0) {
            ids.push_back(next_sp_id);
            pos = next_sp_pos + next_sp_len;
        } else {
            break;
        }
    }
    return ids;
}

std::string TiktokenBpe::decode_token(int32_t id) const {
    auto it = id_to_bytes_.find(id);
    return (it != id_to_bytes_.end()) ? it->second : "";
}

std::string TiktokenBpe::decode(const std::vector<int32_t>& ids) const {
    std::string out;
    for (int32_t id : ids) {
        out += decode_token(id);
    }
    return out;
}

int32_t TiktokenBpe::lookup_special(const std::string& token) const {
    auto it = special_to_id_.find(token);
    return (it != special_to_id_.end()) ? it->second : -1;
}

} // namespace q4e
