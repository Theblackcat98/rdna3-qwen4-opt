#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace qwen4 {

// Zero-dependency GGUF GPT-2 byte-level BPE tokenizer tailored for Qwen4 (pre=qwen4, ignore_merges=true).
class Qwen4Tokenizer {
public:
    Qwen4Tokenizer() = default;

    // Load vocab, token_types, merges, and special IDs directly from GGUF shard 1.
    void load_from_gguf(const std::string & gguf_path);

    // Encode UTF-8 text into Qwen4 token IDs.
    // If parse_special is true, control tokens like <|im_start|>, <|im_end|>, <think>, </think>
    // are recognized directly; when false, all text is tokenized as literal data (anti-injection!).
    std::vector<int32_t> encode(const std::string & text, bool parse_special = false) const;

    // Decode a single token ID into raw bytes (may be partial UTF-8 for multi-byte chars).
    std::string token_bytes(int32_t id, bool skip_special = false) const;

    // Decode a sequence of token IDs into a UTF-8 string.
    std::string decode(const std::vector<int32_t> & ids, bool skip_special = true) const;

    // Look up a special/literal token ID by exact vocab string (-1 if not found).
    int32_t token_id(const std::string & piece) const;

    bool is_special(int32_t id) const;
    bool is_eos(int32_t id) const;

    int32_t eos_id()       const { return eos_id_; }       // 248046 <|im_end|>
    int32_t eot_id()       const { return eot_id_; }       // 248044 <|endoftext|>
    int32_t im_start_id()  const { return im_start_id_; }  // 248045 <|im_start|>
    int32_t im_end_id()    const { return im_end_id_; }    // 248046 <|im_end|>
    int32_t think_start()  const { return think_start_; }  // 248068 <think>
    int32_t think_end()    const { return think_end_; }    // 248069 </think>
    size_t  vocab_size()   const { return id_to_token_.size(); }

private:
    void init_byte_tables();
    void encode_chunk(const std::string & chunk, std::vector<int32_t> & out) const;
    void pretokenize_qwen4(const std::string & text, std::vector<std::string> & chunks) const;

    std::vector<std::string> id_to_token_;
    std::vector<int32_t>     token_type_;
    std::vector<std::string> id_to_raw_bytes_;
    std::unordered_map<std::string, int32_t> token_to_id_;
    std::unordered_map<std::string, int32_t> merge_ranks_; // "tokA tokB" -> rank

    // Special tokens (type == 3) sorted longest-first for greedy matching
    std::vector<std::pair<std::string, int32_t>> special_tokens_;

    // GPT-2 byte <-> UTF-8 printable unicode mapping
    std::string byte_to_u8_[256];
    std::unordered_map<uint32_t, uint8_t> cp_to_byte_;

    int32_t eos_id_      = 248046;
    int32_t eot_id_      = 248044;
    int32_t im_start_id_ = 248045;
    int32_t im_end_id_   = 248046;
    int32_t think_start_ = 248068;
    int32_t think_end_   = 248069;
};

// Streaming UTF-8 buffer: accumulates raw bytes from tokens and flushes only complete UTF-8 codepoints!
class Utf8StreamBuffer {
public:
    // Append raw token bytes and return all complete valid UTF-8 prefix bytes.
    std::string push(const std::string & raw_bytes);
    // Flush any remaining bytes at end-of-stream (replacing incomplete bytes with U+FFFD if needed).
    std::string flush();

private:
    std::string pending_;
};

} // namespace qwen4
