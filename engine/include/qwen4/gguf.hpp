#pragma once

#include "qwen4/types.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace qwen4 {

struct GgufTensorInfo {
    std::string name;
    uint32_t    n_dims     = 0;
    uint64_t    ne[4]      = {1, 1, 1, 1};
    GgmlType    type       = GgmlType::F32;
    uint64_t    data_offs  = 0; // absolute byte offset inside its shard file
    size_t      nbytes     = 0;
    int         shard_idx  = 0;
};

struct GgufShard {
    std::string path;
    int         fd         = -1;
    void *      mmap_base  = nullptr;
    size_t      file_size  = 0;
    uint64_t    data_start = 0;
};

// Zero-dependency multi-shard GGUF v3 parser + mmap reader for Qwen4-35B-A3B.
class GgufModelFile {
public:
    GgufModelFile() = default;
    ~GgufModelFile();

    GgufModelFile(const GgufModelFile &) = delete;
    GgufModelFile & operator=(const GgufModelFile &) = delete;

    // Opens shard 1 (and automatically discovers sibling -0000N-of-000NN.gguf shards).
    void open(const std::string & first_shard_path);
    void close();

    const ModelConfig & config() const { return cfg_; }
    const std::unordered_map<std::string, GgufTensorInfo> & tensors() const { return tensors_; }
    const GgufTensorInfo * find_tensor(const std::string & name) const;
    const GgufTensorInfo & require_tensor(const std::string & name) const;

    // Direct pointer into mmap'd shard (for zero-copy reading or hipMemcpy to VRAM/pinned RAM).
    const void * tensor_data(const GgufTensorInfo & info) const;

    // PLE n-gram hash constants (read from GGUF KV)
    struct PleMeta {
        uint32_t layer_idx      = 1;
        uint32_t ngram_size     = 3;
        uint32_t heads_per_ngram= 8;
        uint32_t n_heads        = 16;
        uint32_t head_dim       = 128;
        uint32_t conv_kernel    = 4;
        uint32_t eos_token_id   = 0;
        uint32_t image_token_id = 0;
        std::vector<uint64_t> layer_multipliers;
        std::vector<uint32_t> head_offsets;
        std::vector<uint32_t> head_vocab_sizes;
    };
    const PleMeta & ple() const { return ple_; }

    size_t num_shards() const { return shards_.size(); }

    // Drop dead Shard 0 bulk weight pages (~22 GiB) from Linux page cache after VRAM/pinned upload,
    // then pre-fault ONLY token_embd (~410 MiB) + Shard 2 PLE (~10.7 GiB) so random PLE gathers = 0.02 ms!
    void finalize_post_load_page_cache();

private:
    void parse_shard(int shard_idx, const std::string & path);

    ModelConfig cfg_;
    PleMeta     ple_;
    std::vector<GgufShard> shards_;
    std::unordered_map<std::string, GgufTensorInfo> tensors_;
};

} // namespace qwen4
