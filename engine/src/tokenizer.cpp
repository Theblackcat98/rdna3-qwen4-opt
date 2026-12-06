#include "qwen4/tokenizer.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <queue>
#include <stdexcept>

namespace qwen4 {

namespace {

// Decode one UTF-8 codepoint starting at s[pos], advancing pos.
uint32_t next_utf8_cp(const std::string & s, size_t & pos) {
    const unsigned char c0 = (unsigned char)s[pos];
    if (c0 < 0x80) {
        pos += 1;
        return c0;
    } else if ((c0 & 0xE0) == 0xC0 && pos + 1 < s.size()) {
        uint32_t cp = ((uint32_t)(c0 & 0x1F) << 6) | ((unsigned char)s[pos + 1] & 0x3F);
        pos += 2;
        return cp;
    } else if ((c0 & 0xF0) == 0xE0 && pos + 2 < s.size()) {
        uint32_t cp = ((uint32_t)(c0 & 0x0F) << 12) | (((unsigned char)s[pos + 1] & 0x3F) << 6)
                    | ((unsigned char)s[pos + 2] & 0x3F);
        pos += 3;
        return cp;
    } else if ((c0 & 0xF8) == 0xF0 && pos + 3 < s.size()) {
        uint32_t cp = ((uint32_t)(c0 & 0x07) << 18) | (((unsigned char)s[pos + 1] & 0x3F) << 12)
                    | (((unsigned char)s[pos + 2] & 0x3F) << 6) | ((unsigned char)s[pos + 3] & 0x3F);
        pos += 4;
        return cp;
    }
    pos += 1;
    return c0;
}

std::string encode_utf8_cp(uint32_t cp) {
    std::string out;
    if (cp < 0x80) {
        out.push_back((char)cp);
    } else if (cp < 0x800) {
        out.push_back((char)(0xC0 | (cp >> 6)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back((char)(0xE0 | (cp >> 12)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else {
        out.push_back((char)(0xF0 | (cp >> 18)));
        out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    }
    return out;
}

// Unicode character categories sufficient for Qwen4 pre-tokenization:
//   \p{L}, \p{M}, \p{N}, \s, \r, \n
bool is_ascii_letter(uint32_t cp) {
    return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z');
}

bool is_digit(uint32_t cp) {
    return (cp >= '0' && cp <= '9')
        || (cp >= 0x0660 && cp <= 0x0669)
        || (cp >= 0xFF10 && cp <= 0xFF19);
}

bool is_whitespace(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\f' || cp == '\v'
        || cp == 0x00A0 || cp == 0x2000 || (cp >= 0x2001 && cp <= 0x200A) || cp == 0x3000;
}

bool is_newline(uint32_t cp) {
    return cp == '\r' || cp == '\n';
}

bool is_mark(uint32_t cp) {
    return (cp >= 0x0300 && cp <= 0x036F)
        || (cp >= 0x1AB0 && cp <= 0x1AFF)
        || (cp >= 0x1DC0 && cp <= 0x1DFF)
        || (cp >= 0x20D0 && cp <= 0x20FF)
        || (cp >= 0xFE20 && cp <= 0xFE2F);
}

bool is_letter(uint32_t cp) {
    if (is_ascii_letter(cp)) return true;
    if (cp < 0x80) return false;
    if (is_whitespace(cp) || is_digit(cp) || is_mark(cp)) return false;
    // Latin-1 / Extended, Greek, Cyrillic, Hebrew, Arabic, Devanagari, Thai, CJK, Hangul, Kana
    if ((cp >= 0x00C0 && cp <= 0x02AF && cp != 0x00D7 && cp != 0x00F7)
        || (cp >= 0x0370 && cp <= 0x1FFF)
        || (cp >= 0x3040 && cp <= 0x30FF)
        || (cp >= 0x3400 && cp <= 0x9FFF)
        || (cp >= 0xAC00 && cp <= 0xD7AF)
        || (cp >= 0xF900 && cp <= 0xFAFF)
        || (cp >= 0x20000 && cp <= 0x2FA1F)) {
        return true;
    }
    return false;
}

bool is_letter_or_mark(uint32_t cp) {
    return is_letter(cp) || is_mark(cp);
}

// GGUF binary reader helpers
struct GgufReader {
    std::ifstream & f;

    template <typename T>
    T read() {
        T v{};
        if (!f.read(reinterpret_cast<char *>(&v), sizeof(T))) {
            throw std::runtime_error("Qwen4Tokenizer: unexpected EOF reading GGUF");
        }
        return v;
    }

    std::string read_str() {
        uint64_t len = read<uint64_t>();
        std::string s(len, '\0');
        if (len > 0 && !f.read(s.data(), (std::streamsize)len)) {
            throw std::runtime_error("Qwen4Tokenizer: unexpected EOF reading GGUF string");
        }
        return s;
    }

    static size_t scalar_size(uint32_t t) {
        switch (t) {
            case 0: case 1: case 7: return 1;
            case 2: case 3:         return 2;
            case 4: case 5: case 6: return 4;
            case 10: case 11: case 12: return 8;
            default: return 0;
        }
    }

    void skip_value(uint32_t t) {
        if (t == 8) {
            uint64_t len = read<uint64_t>();
            f.seekg((std::streamoff)len, std::ios::cur);
        } else if (t == 9) {
            uint32_t et = read<uint32_t>();
            uint64_t cnt = read<uint64_t>();
            size_t sz = scalar_size(et);
            if (sz > 0) {
                f.seekg((std::streamoff)(sz * cnt), std::ios::cur);
            } else {
                for (uint64_t i = 0; i < cnt; ++i) skip_value(et);
            }
        } else {
            size_t sz = scalar_size(t);
            if (sz == 0) throw std::runtime_error("Qwen4Tokenizer: unknown GGUF KV type");
            f.seekg((std::streamoff)sz, std::ios::cur);
        }
    }
};

} // namespace

void Qwen4Tokenizer::init_byte_tables() {
    bool printable[256] = {};
    for (int b = '!'; b <= '~'; ++b) printable[b] = true;
    for (int b = 0xA1; b <= 0xAC; ++b) printable[b] = true;
    for (int b = 0xAE; b <= 0xFF; ++b) printable[b] = true;

    cp_to_byte_.clear();
    uint32_t extra = 256;
    for (int b = 0; b < 256; ++b) {
        uint32_t cp = printable[b] ? (uint32_t)b : extra++;
        byte_to_u8_[b] = encode_utf8_cp(cp);
        cp_to_byte_[cp] = (uint8_t)b;
    }
}

void Qwen4Tokenizer::load_from_gguf(const std::string & gguf_path) {
    init_byte_tables();

    std::ifstream f(gguf_path, std::ios::binary);
    if (!f) throw std::runtime_error("Qwen4Tokenizer: failed to open " + gguf_path);
    GgufReader r{f};

    char magic[4];
    f.read(magic, 4);
    if (std::memcmp(magic, "GGUF", 4) != 0) throw std::runtime_error("Qwen4Tokenizer: bad GGUF magic");
    (void)r.read<uint32_t>(); // version
    (void)r.read<uint64_t>(); // n_tensors
    const uint64_t n_kv = r.read<uint64_t>();

    id_to_token_.clear();
    token_type_.clear();
    merge_ranks_.clear();

    for (uint64_t i = 0; i < n_kv; ++i) {
        const std::string key = r.read_str();
        const uint32_t vtype  = r.read<uint32_t>();

        if (key == "tokenizer.ggml.tokens" && vtype == 9) {
            const uint32_t et = r.read<uint32_t>();
            const uint64_t cnt = r.read<uint64_t>();
            if (et != 8) throw std::runtime_error("Expected string array for tokenizer.ggml.tokens");
            id_to_token_.resize(cnt);
            for (uint64_t j = 0; j < cnt; ++j) id_to_token_[j] = r.read_str();
        } else if (key == "tokenizer.ggml.token_type" && vtype == 9) {
            const uint32_t et = r.read<uint32_t>();
            const uint64_t cnt = r.read<uint64_t>();
            if (et != 5 && et != 4) throw std::runtime_error("Expected int32 array for tokenizer.ggml.token_type");
            token_type_.resize(cnt);
            f.read(reinterpret_cast<char *>(token_type_.data()), (std::streamsize)(cnt * sizeof(int32_t)));
        } else if (key == "tokenizer.ggml.merges" && vtype == 9) {
            const uint32_t et = r.read<uint32_t>();
            const uint64_t cnt = r.read<uint64_t>();
            if (et != 8) throw std::runtime_error("Expected string array for tokenizer.ggml.merges");
            merge_ranks_.reserve((size_t)(cnt * 1.3));
            for (uint64_t j = 0; j < cnt; ++j) {
                std::string m = r.read_str();
                merge_ranks_.emplace(std::move(m), (int32_t)j);
            }
        } else if (key == "tokenizer.ggml.eos_token_id" && (vtype == 4 || vtype == 5)) {
            eos_id_ = (int32_t)r.read<uint32_t>();
        } else if (key == "tokenizer.ggml.padding_token_id" && (vtype == 4 || vtype == 5)) {
            eot_id_ = (int32_t)r.read<uint32_t>();
        } else {
            r.skip_value(vtype);
        }
    }

    if (id_to_token_.empty()) {
        throw std::runtime_error("Qwen4Tokenizer: tokenizer.ggml.tokens missing from GGUF");
    }
    if (token_type_.size() != id_to_token_.size()) {
        token_type_.assign(id_to_token_.size(), 1);
    }

    token_to_id_.clear();
    token_to_id_.reserve((size_t)(id_to_token_.size() * 1.3));
    id_to_raw_bytes_.resize(id_to_token_.size());
    special_tokens_.clear();

    for (size_t id = 0; id < id_to_token_.size(); ++id) {
        const std::string & tok = id_to_token_[id];
        token_to_id_.emplace(tok, (int32_t)id);

        if (token_type_[id] == 3) {
            // Control/special token: decode literally as its string
            id_to_raw_bytes_[id] = tok;
            special_tokens_.emplace_back(tok, (int32_t)id);
        } else if (token_type_[id] == 1) {
            // Normal GPT-2 byte-level BPE token: invert byte_to_u8_
            std::string raw;
            raw.reserve(tok.size());
            size_t pos = 0;
            while (pos < tok.size()) {
                uint32_t cp = next_utf8_cp(tok, pos);
                auto it = cp_to_byte_.find(cp);
                if (it != cp_to_byte_.end()) {
                    raw.push_back((char)it->second);
                } else {
                    raw += encode_utf8_cp(cp);
                }
            }
            id_to_raw_bytes_[id] = std::move(raw);
        } else {
            id_to_raw_bytes_[id].clear();
        }
    }

    // Sort special tokens longest-first so greedy prefix match is unambiguous
    std::sort(special_tokens_.begin(), special_tokens_.end(),
              [](const auto & a, const auto & b) { return a.first.size() > b.first.size(); });

    if (auto id = token_id("<|im_start|>");   id >= 0) im_start_id_ = id;
    if (auto id = token_id("<|im_end|>");     id >= 0) im_end_id_   = id;
    if (auto id = token_id("<|endoftext|>");  id >= 0) eot_id_      = id;
    if (auto id = token_id("<think>");        id >= 0) think_start_ = id;
    if (auto id = token_id("</think>");       id >= 0) think_end_   = id;
}

int32_t Qwen4Tokenizer::token_id(const std::string & piece) const {
    auto it = token_to_id_.find(piece);
    return (it != token_to_id_.end()) ? it->second : -1;
}

bool Qwen4Tokenizer::is_special(int32_t id) const {
    if (id < 0 || (size_t)id >= token_type_.size()) return false;
    return token_type_[id] != 1;
}

bool Qwen4Tokenizer::is_eos(int32_t id) const {
    return id == eos_id_ || id == eot_id_ || id == im_end_id_;
}

// Exact Qwen4 pre-tokenizer (matches LLAMA_VOCAB_PRE_TYPE_QWEN35):
// (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])
// |[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
// |\p{N}
// | ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
// |\s*[\r\n]+
// |\s+(?!\S)
// |\s+
void Qwen4Tokenizer::pretokenize_qwen4(const std::string & text, std::vector<std::string> & chunks) const {
    // Decode UTF-8 into codepoints + byte offsets
    std::vector<uint32_t> cps;
    std::vector<size_t> offs;
    cps.reserve(text.size());
    offs.reserve(text.size() + 1);
    size_t pos = 0;
    while (pos < text.size()) {
        offs.push_back(pos);
        cps.push_back(next_utf8_cp(text, pos));
    }
    offs.push_back(text.size());
    const size_t N = cps.size();

    auto to_lower_ascii = [](uint32_t c) -> uint32_t {
        return (c >= 'A' && c <= 'Z') ? (c + 32) : c;
    };

    size_t i = 0;
    while (i < N) {
        const size_t start = i;
        const uint32_t c0 = cps[i];

        // 1. English contractions: 's, 't, 're, 've, 'm, 'll, 'd (case-insensitive)
        if (c0 == '\'' && i + 1 < N) {
            uint32_t c1 = to_lower_ascii(cps[i + 1]);
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                i += 2;
                chunks.emplace_back(text.substr(offs[start], offs[i] - offs[start]));
                continue;
            }
            if (i + 2 < N) {
                uint32_t c2 = to_lower_ascii(cps[i + 2]);
                if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                    i += 3;
                    chunks.emplace_back(text.substr(offs[start], offs[i] - offs[start]));
                    continue;
                }
            }
        }

        // 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if (is_letter_or_mark(c0)) {
            i += 1;
            while (i < N && is_letter_or_mark(cps[i])) ++i;
            chunks.emplace_back(text.substr(offs[start], offs[i] - offs[start]));
            continue;
        }
        if (!is_newline(c0) && !is_letter(c0) && !is_digit(c0) && i + 1 < N && is_letter_or_mark(cps[i + 1])) {
            i += 2;
            while (i < N && is_letter_or_mark(cps[i])) ++i;
            chunks.emplace_back(text.substr(offs[start], offs[i] - offs[start]));
            continue;
        }

        // 3. Single digit \p{N}
        if (is_digit(c0)) {
            i += 1;
            chunks.emplace_back(text.substr(offs[start], offs[i] - offs[start]));
            continue;
        }

        // 4.  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        {
            size_t j = i;
            if (c0 == ' ' && j + 1 < N && !is_whitespace(cps[j + 1]) && !is_letter_or_mark(cps[j + 1]) && !is_digit(cps[j + 1])) {
                j += 1;
            }
            if (!is_whitespace(cps[j]) && !is_letter_or_mark(cps[j]) && !is_digit(cps[j])) {
                j += 1;
                while (j < N && !is_whitespace(cps[j]) && !is_letter_or_mark(cps[j]) && !is_digit(cps[j])) ++j;
                while (j < N && is_newline(cps[j])) ++j;
                i = j;
                chunks.emplace_back(text.substr(offs[start], offs[i] - offs[start]));
                continue;
            }
        }

        // 5. \s*[\r\n]+ | \s+(?!\S) | \s+
        if (is_whitespace(c0)) {
            size_t j = i;
            size_t last_nl = N;
            while (j < N && is_whitespace(cps[j])) {
                if (is_newline(cps[j])) last_nl = j;
                ++j;
            }
            if (last_nl != N) {
                i = last_nl + 1;
            } else if (j < N && j > i + 1) {
                // \s+(?!\S): keep trailing single whitespace attached to next token!
                i = j - 1;
            } else {
                i = j;
            }
            chunks.emplace_back(text.substr(offs[start], offs[i] - offs[start]));
            continue;
        }

        // Fallback single codepoint
        i += 1;
        chunks.emplace_back(text.substr(offs[start], offs[i] - offs[start]));
    }
}

void Qwen4Tokenizer::encode_chunk(const std::string & chunk, std::vector<int32_t> & out) const {
    if (chunk.empty()) return;

    // Convert raw bytes to GPT-2 printable UTF-8 string
    std::string bpe_str;
    bpe_str.reserve(chunk.size() * 2);
    for (unsigned char b : chunk) bpe_str += byte_to_u8_[b];

    // Qwen4 ignore_merges = true: if the full chunk is already in vocab, emit directly!
    auto direct = token_to_id_.find(bpe_str);
    if (direct != token_to_id_.end()) {
        out.push_back(direct->second);
        return;
    }

    // Standard priority-queue GPT-2 BPE over byte symbols
    struct Sym {
        std::string text;
        int prev = -1;
        int next = -1;
        bool alive = true;
    };
    std::vector<Sym> syms;
    syms.reserve(chunk.size());
    for (size_t idx = 0; idx < chunk.size(); ++idx) {
        Sym s;
        s.text = byte_to_u8_[(unsigned char)chunk[idx]];
        s.prev = (idx > 0) ? (int)idx - 1 : -1;
        s.next = (idx + 1 < chunk.size()) ? (int)idx + 1 : -1;
        syms.push_back(std::move(s));
    }

    struct Cand {
        int32_t rank;
        int left;
        int right;
        size_t left_len;
        size_t right_len;
        bool operator>(const Cand & o) const {
            return (rank != o.rank) ? (rank > o.rank) : (left > o.left);
        }
    };
    std::priority_queue<Cand, std::vector<Cand>, std::greater<Cand>> pq;

    auto try_push = [&](int l, int r) {
        if (l < 0 || r < 0 || !syms[l].alive || !syms[r].alive) return;
        std::string key;
        key.reserve(syms[l].text.size() + 1 + syms[r].text.size());
        key.append(syms[l].text);
        key.push_back(' ');
        key.append(syms[r].text);
        auto it = merge_ranks_.find(key);
        if (it != merge_ranks_.end()) {
            pq.push(Cand{it->second, l, r, syms[l].text.size(), syms[r].text.size()});
        }
    };

    for (int idx = 0; idx + 1 < (int)syms.size(); ++idx) {
        try_push(idx, idx + 1);
    }

    while (!pq.empty()) {
        Cand c = pq.top();
        pq.pop();
        if (!syms[c.left].alive || !syms[c.right].alive) continue;
        if (syms[c.left].next != c.right) continue;
        if (syms[c.left].text.size() != c.left_len || syms[c.right].text.size() != c.right_len) continue;

        syms[c.left].text.append(syms[c.right].text);
        syms[c.right].alive = false;
        const int nxt = syms[c.right].next;
        syms[c.left].next = nxt;
        if (nxt >= 0) syms[nxt].prev = c.left;

        try_push(syms[c.left].prev, c.left);
        try_push(c.left, nxt);
    }

    for (int idx = 0; idx >= 0; idx = syms[idx].next) {
        auto it = token_to_id_.find(syms[idx].text);
        if (it != token_to_id_.end()) {
            out.push_back(it->second);
        }
    }
}

std::vector<int32_t> Qwen4Tokenizer::encode(const std::string & text, bool parse_special) const {
    std::vector<int32_t> out;
    if (text.empty()) return out;
    out.reserve(text.size() / 3 + 8);

    auto encode_plain = [&](const std::string & seg) {
        if (seg.empty()) return;
        std::vector<std::string> chunks;
        pretokenize_qwen4(seg, chunks);
        for (const auto & ch : chunks) encode_chunk(ch, out);
    };

    if (!parse_special) {
        encode_plain(text);
        return out;
    }

    // Split text on control/special tokens (longest match at earliest position)
    size_t pos = 0;
    while (pos < text.size()) {
        size_t best_pos = std::string::npos;
        int32_t best_id = -1;
        size_t best_len = 0;
        for (const auto & sp : special_tokens_) {
            size_t f = text.find(sp.first, pos);
            if (f != std::string::npos) {
                if (f < best_pos || (f == best_pos && sp.first.size() > best_len)) {
                    best_pos = f;
                    best_id  = sp.second;
                    best_len = sp.first.size();
                }
            }
        }
        if (best_pos == std::string::npos) {
            encode_plain(text.substr(pos));
            break;
        }
        if (best_pos > pos) {
            encode_plain(text.substr(pos, best_pos - pos));
        }
        out.push_back(best_id);
        pos = best_pos + best_len;
    }
    return out;
}

std::string Qwen4Tokenizer::token_bytes(int32_t id, bool skip_special) const {
    if (id < 0 || (size_t)id >= id_to_raw_bytes_.size()) return {};
    if (skip_special && token_type_[id] != 1) return {};
    return id_to_raw_bytes_[id];
}

std::string Qwen4Tokenizer::decode(const std::vector<int32_t> & ids, bool skip_special) const {
    std::string out;
    for (int32_t id : ids) out += token_bytes(id, skip_special);
    return out;
}

// ============================================================================
// Streaming UTF-8 Buffer
// ============================================================================

std::string Utf8StreamBuffer::push(const std::string & raw_bytes) {
    pending_.append(raw_bytes);
    size_t valid_end = 0;
    size_t i = 0;
    const size_t n = pending_.size();
    while (i < n) {
        const unsigned char c = (unsigned char)pending_[i];
        size_t need = 1;
        if (c < 0x80) need = 1;
        else if ((c & 0xE0) == 0xC0) need = 2;
        else if ((c & 0xF0) == 0xE0) need = 3;
        else if ((c & 0xF8) == 0xF0) need = 4;
        else {
            // Invalid leading byte: emit replacement or skip
            i += 1;
            valid_end = i;
            continue;
        }
        if (i + need > n) break; // incomplete trailing sequence — hold for next token!
        i += need;
        valid_end = i;
    }
    std::string out = pending_.substr(0, valid_end);
    pending_.erase(0, valid_end);
    return out;
}

std::string Utf8StreamBuffer::flush() {
    std::string out;
    if (!pending_.empty()) {
        // Replace trailing incomplete sequence with U+FFFD
        out = "\xEF\xBF\xBD";
        pending_.clear();
    }
    return out;
}

} // namespace qwen4
