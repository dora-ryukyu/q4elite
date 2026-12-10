#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace q4e {

struct ChatMessage {
    std::string role;
    std::string content;
};

inline bool is_stop_token(int32_t id, int32_t eos_id, int32_t im_end_id) noexcept {
    if (id == eos_id) return true;
    if (im_end_id >= 0 && id == im_end_id) return true;
    return false;
}

inline int32_t sample_logits(const std::vector<float>& logits,
                             float temp,
                             float top_p,
                             int top_k,
                             std::mt19937& rng) {
    if (logits.empty()) return 0;
    if (temp <= 0.0f) {
        return static_cast<int32_t>(
            std::distance(logits.begin(), std::max_element(logits.begin(), logits.end())));
    }
    const size_t V = logits.size();
    std::vector<std::pair<float, int32_t>> cands(V);
    for (size_t i = 0; i < V; ++i) {
        cands[i] = {logits[i], static_cast<int32_t>(i)};
    }
    const size_t k_lim = (top_k > 0 && static_cast<size_t>(top_k) < V) ? static_cast<size_t>(top_k) : V;
    if (k_lim < V) {
        std::partial_sort(cands.begin(), cands.begin() + static_cast<ptrdiff_t>(k_lim), cands.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
    } else {
        std::sort(cands.begin(), cands.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });
    }

    const float mx = cands[0].first;
    double sum = 0.0;
    for (size_t i = 0; i < k_lim; ++i) {
        double p = std::exp(static_cast<double>(cands[i].first - mx) / static_cast<double>(temp));
        cands[i].first = static_cast<float>(p);
        sum += p;
    }
    const float inv = (sum > 0.0) ? static_cast<float>(1.0 / sum) : 1.0f;
    for (size_t i = 0; i < k_lim; ++i) cands[i].first *= inv;

    float cum = 0.0f;
    size_t cutoff = 0;
    for (; cutoff < k_lim; ++cutoff) {
        cum += cands[cutoff].first;
        if (cum >= top_p) {
            cutoff++;
            break;
        }
    }
    cutoff = std::max<size_t>(cutoff, 1);

    std::uniform_real_distribution<float> dist(0.0f, cum);
    const float r = dist(rng);
    float acc = 0.0f;
    for (size_t i = 0; i < cutoff; ++i) {
        acc += cands[i].first;
        if (r <= acc) return cands[i].second;
    }
    return cands[0].second;
}

inline std::string format_chatml_prompt(const std::vector<ChatMessage>& messages,
                                        bool add_generation_prompt = true,
                                        bool enable_thinking = true) {
    std::string out;
    for (const auto& m : messages) {
        out += "<|im_start|>";
        out += m.role;
        out += "\n";
        out += m.content;
        out += "<|im_end|>\n";
    }
    if (add_generation_prompt) {
        out += "<|im_start|>assistant\n";
        if (!enable_thinking) {
            out += "<think>\n\n</think>\n\n";
        }
    }
    return out;
}

inline std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

// Buffers incomplete trailing UTF-8 codepoints across BPE tokens during streaming.
class Utf8StreamBuffer {
public:
    std::string push(const std::string& piece) {
        buf_ += piece;
        const size_t valid_len = find_valid_prefix(buf_);
        std::string ready = buf_.substr(0, valid_len);
        buf_.erase(0, valid_len);
        return ready;
    }

    std::string flush() {
        std::string rest;
        rest.swap(buf_);
        return rest;
    }

private:
    static size_t find_valid_prefix(const std::string& s) {
        const size_t n = s.size();
        if (n == 0) return 0;
        // Walk backwards at most 3 bytes looking for an incomplete UTF-8 leading byte
        for (size_t tail = 1; tail <= 3 && tail <= n; ++tail) {
            const unsigned char c = static_cast<unsigned char>(s[n - tail]);
            if ((c & 0x80) == 0) return n; // ASCII
            if ((c & 0xC0) == 0xC0) {
                size_t expected = 1;
                if ((c & 0xE0) == 0xC0) expected = 2;
                else if ((c & 0xF0) == 0xE0) expected = 3;
                else if ((c & 0xF8) == 0xF0) expected = 4;
                return (tail < expected) ? (n - tail) : n;
            }
        }
        return n;
    }

    std::string buf_;
};

} // namespace q4e
