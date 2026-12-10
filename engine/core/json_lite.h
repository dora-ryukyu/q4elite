#pragma once

#include <cctype>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace q4e {

struct JsonVal {
    enum Type { JNULL, BOOL, NUM, STR, ARR, OBJ } type = JNULL;
    bool bval = false;
    double nval = 0.0;
    std::string sval;
    std::vector<JsonVal> arr;
    std::map<std::string, JsonVal> obj;

    const JsonVal* find(const std::string& k) const {
        if (type != OBJ) return nullptr;
        auto it = obj.find(k);
        return (it == obj.end()) ? nullptr : &it->second;
    }

    int64_t as_int(int64_t def = 0) const {
        if (type == NUM) return static_cast<int64_t>(nval);
        return def;
    }

    double as_double(double def = 0.0) const {
        return (type == NUM) ? nval : def;
    }

    bool as_bool(bool def = false) const {
        return (type == BOOL) ? bval : def;
    }

    std::string as_str(const std::string& def = "") const {
        return (type == STR) ? sval : def;
    }
};

class JsonParser {
public:
    static JsonVal parse(const std::string& src) {
        JsonParser p(src);
        p.skip_ws();
        return p.parse_val();
    }

private:
    explicit JsonParser(const std::string& s) : s_(s), pos_(0) {}

    void skip_ws() {
        while (pos_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[pos_]))) pos_++;
    }

    char peek() const { return pos_ < s_.size() ? s_[pos_] : '\0'; }
    char get() { return pos_ < s_.size() ? s_[pos_++] : '\0'; }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7F) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FF) {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp <= 0xFFFF) {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }

    std::string parse_str() {
        if (get() != '"') throw std::runtime_error("JSON expected '\"'");
        std::string out;
        while (pos_ < s_.size()) {
            char c = get();
            if (c == '"') return out;
            if (c == '\\') {
                char e = get();
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (pos_ + 4 > s_.size()) throw std::runtime_error("JSON bad \\u");
                        uint32_t cp = static_cast<uint32_t>(std::stoul(s_.substr(pos_, 4), nullptr, 16));
                        pos_ += 4;
                        if (cp >= 0xD800 && cp <= 0xDBFF && pos_ + 6 <= s_.size() && s_[pos_] == '\\' && s_[pos_ + 1] == 'u') {
                            uint32_t lo = static_cast<uint32_t>(std::stoul(s_.substr(pos_ + 2, 4), nullptr, 16));
                            pos_ += 6;
                            cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("JSON unterminated string");
    }

    JsonVal parse_val() {
        skip_ws();
        char c = peek();
        if (c == '"') {
            JsonVal v;
            v.type = JsonVal::STR;
            v.sval = parse_str();
            return v;
        }
        if (c == '{') {
            get();
            JsonVal v;
            v.type = JsonVal::OBJ;
            skip_ws();
            if (peek() == '}') { get(); return v; }
            while (pos_ < s_.size()) {
                skip_ws();
                std::string k = parse_str();
                skip_ws();
                if (get() != ':') throw std::runtime_error("JSON expected ':'");
                v.obj.emplace(std::move(k), parse_val());
                skip_ws();
                char sep = get();
                if (sep == '}') return v;
                if (sep != ',') throw std::runtime_error("JSON expected ',' or '}'");
            }
            throw std::runtime_error("JSON unterminated object");
        }
        if (c == '[') {
            get();
            JsonVal v;
            v.type = JsonVal::ARR;
            skip_ws();
            if (peek() == ']') { get(); return v; }
            while (pos_ < s_.size()) {
                v.arr.push_back(parse_val());
                skip_ws();
                char sep = get();
                if (sep == ']') return v;
                if (sep != ',') throw std::runtime_error("JSON expected ',' or ']'");
            }
            throw std::runtime_error("JSON unterminated array");
        }
        if (s_.compare(pos_, 4, "true") == 0) { pos_ += 4; JsonVal v; v.type = JsonVal::BOOL; v.bval = true; return v; }
        if (s_.compare(pos_, 5, "false") == 0) { pos_ += 5; JsonVal v; v.type = JsonVal::BOOL; v.bval = false; return v; }
        if (s_.compare(pos_, 4, "null") == 0) { pos_ += 4; return JsonVal{}; }
        char* endp = nullptr;
        double d = std::strtod(s_.c_str() + pos_, &endp);
        if (endp == s_.c_str() + pos_) throw std::runtime_error("JSON parse error");
        pos_ = static_cast<size_t>(endp - s_.c_str());
        JsonVal v;
        v.type = JsonVal::NUM;
        v.nval = d;
        return v;
    }

    const std::string& s_;
    size_t pos_;
};

} // namespace q4e
