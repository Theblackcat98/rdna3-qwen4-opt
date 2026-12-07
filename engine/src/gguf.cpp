#include "qwen4/gguf.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <regex>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

namespace qwen4 {

namespace {

enum class GgufValType : uint32_t {
    UINT8   = 0,
    INT8    = 1,
    UINT16  = 2,
    INT16   = 3,
    UINT32  = 4,
    INT32   = 5,
    FLOAT32 = 6,
    BOOL    = 7,
    STRING  = 8,
    ARRAY   = 9,
    UINT64  = 10,
    INT64   = 11,
    FLOAT64 = 12,
};

struct Cursor {
    const uint8_t * ptr = nullptr;
    const uint8_t * end = nullptr;

    template <typename T>
    T read() {
        if (ptr + sizeof(T) > end) {
            throw std::runtime_error("GGUF unexpected EOF");
        }
        T val;
        std::memcpy(&val, ptr, sizeof(T));
        ptr += sizeof(T);
        return val;
    }

    std::string read_str() {
        const uint64_t len = read<uint64_t>();
        if (ptr + len > end) {
            throw std::runtime_error("GGUF string past EOF");
        }
        std::string s(reinterpret_cast<const char *>(ptr), (size_t)len);
        ptr += len;
        return s;
    }

    void skip(size_t n) {
        if (ptr + n > end) {
            throw std::runtime_error("GGUF skip past EOF");
        }
        ptr += n;
    }

    uint64_t read_u64_any(GgufValType t) {
        switch (t) {
            case GgufValType::UINT8:  return read<uint8_t>();
            case GgufValType::INT8:   return (uint64_t)read<int8_t>();
            case GgufValType::UINT16: return read<uint16_t>();
            case GgufValType::INT16:  return (uint64_t)read<int16_t>();
            case GgufValType::UINT32: return read<uint32_t>();
            case GgufValType::INT32:  return (uint64_t)read<int32_t>();
            case GgufValType::UINT64: return read<uint64_t>();
            case GgufValType::INT64:  return (uint64_t)read<int64_t>();
            case GgufValType::BOOL:   return read<uint8_t>() ? 1 : 0;
            default: throw std::runtime_error("GGUF expected integer value");
        }
    }

    float read_f32_any(GgufValType t) {
        if (t == GgufValType::FLOAT32) return read<float>();
        if (t == GgufValType::FLOAT64) return (float)read<double>();
        throw std::runtime_error("GGUF expected float value");
    }

    void skip_val(GgufValType t) {
        switch (t) {
            case GgufValType::UINT8:
            case GgufValType::INT8:
            case GgufValType::BOOL:    skip(1); break;
            case GgufValType::UINT16:
            case GgufValType::INT16:   skip(2); break;
            case GgufValType::UINT32:
            case GgufValType::INT32:
            case GgufValType::FLOAT32: skip(4); break;
            case GgufValType::UINT64:
            case GgufValType::INT64:
            case GgufValType::FLOAT64: skip(8); break;
            case GgufValType::STRING:  (void)read_str(); break;
            case GgufValType::ARRAY: {
                const auto et = static_cast<GgufValType>(read<uint32_t>());
                const uint64_t cnt = read<uint64_t>();
                for (uint64_t i = 0; i < cnt; ++i) skip_val(et);
                break;
            }
            default:
                throw std::runtime_error("GGUF unknown val type");
        }
    }
};

} // namespace

GgufModelFile::~GgufModelFile() {
    close();
}

void GgufModelFile::close() {
    for (auto & s : shards_) {
        if (s.mmap_base && s.mmap_base != MAP_FAILED) {
            munmap(s.mmap_base, s.file_size);
        }
        if (s.fd >= 0) {
            ::close(s.fd);
        }
    }
    shards_.clear();
    tensors_.clear();
}

void GgufModelFile::open(const std::string & first_shard_path) {
    close();

    // Auto-discover multi-shard files matching ...-00001-of-000NN.gguf
    std::vector<std::string> paths;
    std::regex re(R"((.*-)(\d{5})(-of-)(\d{5})(\.gguf)$)");
    std::smatch m;
    if (std::regex_match(first_shard_path, m, re)) {
        const int total = std::stoi(m[4].str());
        for (int i = 1; i <= total; ++i) {
            char buf[16];
            std::snprintf(buf, sizeof(buf), "%05d", i);
            std::string p = m[1].str() + buf + m[3].str() + m[4].str() + m[5].str();
            if (!std::filesystem::exists(p)) {
                throw std::runtime_error("Missing GGUF shard: " + p);
            }
            paths.push_back(p);
        }
    } else {
        paths.push_back(first_shard_path);
    }

    shards_.resize(paths.size());
    for (size_t i = 0; i < paths.size(); ++i) {
        parse_shard((int)i, paths[i]);
    }
}

void GgufModelFile::parse_shard(int shard_idx, const std::string & path) {
    auto & sh = shards_[shard_idx];
    sh.path = path;
    sh.fd = ::open(path.c_str(), O_RDONLY);
    if (sh.fd < 0) {
        throw std::runtime_error("Failed to open GGUF: " + path);
    }
    struct stat st {};
    if (fstat(sh.fd, &st) != 0) {
        throw std::runtime_error("fstat failed: " + path);
    }
    sh.file_size = (size_t)st.st_size;
    sh.mmap_base = mmap(nullptr, sh.file_size, PROT_READ, MAP_PRIVATE, sh.fd, 0);
    if (sh.mmap_base == MAP_FAILED) {
        sh.mmap_base = nullptr;
        throw std::runtime_error("mmap failed: " + path);
    }
    // Defer Shard 2 PLE pre-faulting until finalize_post_load_page_cache() (after dead Shard 0
    // weights are dropped from OS page cache, preventing Linux page reclaim from evicting PLE!).
    if (shard_idx > 0) {
        (void)madvise(sh.mmap_base, sh.file_size, MADV_RANDOM);
    }

    Cursor c{reinterpret_cast<const uint8_t *>(sh.mmap_base),
             reinterpret_cast<const uint8_t *>(sh.mmap_base) + sh.file_size};

    char magic[4];
    std::memcpy(magic, c.ptr, 4);
    c.skip(4);
    if (std::memcmp(magic, "GGUF", 4) != 0) {
        throw std::runtime_error("Invalid GGUF magic in " + path);
    }
    const uint32_t version = c.read<uint32_t>();
    if (version < 2 || version > 3) {
        throw std::runtime_error("Unsupported GGUF version: " + std::to_string(version));
    }
    const uint64_t n_tensors = c.read<uint64_t>();
    const uint64_t n_kv      = c.read<uint64_t>();

    uint64_t alignment = 32;

    for (uint64_t i = 0; i < n_kv; ++i) {
        const std::string key = c.read_str();
        const auto vtype = static_cast<GgufValType>(c.read<uint32_t>());

        if (key == "general.alignment") {
            alignment = c.read_u64_any(vtype);
        } else if (key == "qwen4exp.block_count") {
            cfg_.n_layer_all = (uint32_t)c.read_u64_any(vtype);
        } else if (key == "qwen4exp.nextn_predict_layers") {
            cfg_.n_layer_nextn = (uint32_t)c.read_u64_any(vtype);
        } else if (key == "qwen4exp.embedding_length") {
            cfg_.n_embd = (uint32_t)c.read_u64_any(vtype);
        } else if (key == "qwen4exp.context_length") {
            cfg_.n_ctx_train = (uint32_t)c.read_u64_any(vtype);
        } else if (key == "qwen4exp.attention.head_count") {
            cfg_.n_head = (uint32_t)c.read_u64_any(vtype);
        } else if (key == "qwen4exp.attention.head_count_kv") {
            cfg_.n_head_kv = (uint32_t)c.read_u64_any(vtype);
        } else if (key == "qwen4exp.attention.key_length") {
            cfg_.head_dim = (uint32_t)c.read_u64_any(vtype);
        } else if (key == "qwen4exp.attention.layer_norm_rms_epsilon") {
            cfg_.rms_norm_eps = c.read_f32_any(vtype);
        } else if (key == "qwen4exp.rope.freq_base") {
            cfg_.rope_freq_base = c.read_f32_any(vtype);
        } else if (key == "qwen4exp.rope.dimension_count") {
            cfg_.rope_dim = (uint32_t)c.read_u64_any(vtype);
        } else if (key == "qwen4exp.rope.dimension_sections" && vtype == GgufValType::ARRAY) {
            const auto et = static_cast<GgufValType>(c.read<uint32_t>());
            const uint64_t cnt = c.read<uint64_t>();
            for (uint64_t j = 0; j < cnt; ++j) {
                uint64_t v = c.read_u64_any(et);
                if (j < 4) cfg_.rope_sections[j] = (uint32_t)v;
            }
        } else if (key == "qwen4exp.expert_count") {
            cfg_.n_expert = (uint32_t)c.read_u64_any(vtype);
        } else if (key == "qwen4exp.expert_used_count") {
            cfg_.n_expert_used = (uint32_t)c.read_u64_any(vtype);
        } else if (key == "qwen4exp.expert_feed_forward_length") {
            cfg_.n_ff_exp = (uint32_t)c.read_u64_any(vtype);
        } else if (key == "qwen4exp.expert_shared_feed_forward_length") {
            cfg_.n_ff_shexp = (uint32_t)c.read_u64_any(vtype);
        } else if (key == "qwen4exp.hyper_connection_count") {
            cfg_.hc_count = (uint32_t)c.read_u64_any(vtype);
        } else if (key == "qwen4exp.hyper_connection_low_rank") {
            cfg_.hc_lowrank = (uint32_t)c.read_u64_any(vtype);
        } else if (key == "qwen4exp.ssm.conv_kernel") {
            cfg_.ssm_conv_kernel = (uint32_t)c.read_u64_any(vtype);
        } else if (key == "qwen4exp.ssm.state_size") {
            cfg_.ssm_state_size = (uint32_t)c.read_u64_any(vtype);
        } else if (key == "qwen4exp.ssm.group_count") {
            cfg_.ssm_group_count = (uint32_t)c.read_u64_any(vtype);
        } else if (key == "qwen4exp.ssm.time_step_rank") {
            cfg_.ssm_time_step_rank = (uint32_t)c.read_u64_any(vtype);
        } else if (key == "qwen4exp.ssm.inner_size") {
            cfg_.ssm_inner_size = (uint32_t)c.read_u64_any(vtype);
        } else if (key == "qwen4exp.attention.indexer.head_count") {
            cfg_.idx_n_head = (uint32_t)c.read_u64_any(vtype);
        } else if (key == "qwen4exp.attention.indexer.key_length") {
            cfg_.idx_head_dim = (uint32_t)c.read_u64_any(vtype);
        } else if (key == "qwen4exp.attention.indexer.top_k") {
            cfg_.idx_top_k = (uint32_t)c.read_u64_any(vtype);
        } else if (key == "qwen4exp.attention.recurrent_layers" && vtype == GgufValType::ARRAY) {
            const auto et = static_cast<GgufValType>(c.read<uint32_t>());
            const uint64_t cnt = c.read<uint64_t>();
            for (uint64_t j = 0; j < cnt; ++j) {
                uint64_t v = c.read_u64_any(et);
                if (j < 64) cfg_.is_recurrent[j] = (v != 0);
            }
        } else if (key == "qwen4exp.ple.ngram_size") {
            ple_.ngram_size = (uint32_t)c.read_u64_any(vtype);
        } else if (key == "qwen4exp.ple.heads_per_ngram") {
            ple_.heads_per_ngram = (uint32_t)c.read_u64_any(vtype);
            ple_.n_heads = (ple_.ngram_size - 1) * ple_.heads_per_ngram;
        } else if (key == "qwen4exp.ple.conv_kernel") {
            ple_.conv_kernel = (uint32_t)c.read_u64_any(vtype);
        } else if (key == "qwen4exp.ple.eos_token_id") {
            ple_.eos_token_id = (uint32_t)c.read_u64_any(vtype);
        } else if (key == "qwen4exp.ple.image_token_id") {
            ple_.image_token_id = (uint32_t)c.read_u64_any(vtype);
        } else if (key == "qwen4exp.embedding_length_per_layer") {
            ple_.head_dim = (uint32_t)c.read_u64_any(vtype);
        } else if (key == "qwen4exp.ple.layers" && vtype == GgufValType::ARRAY) {
            const auto et = static_cast<GgufValType>(c.read<uint32_t>());
            const uint64_t cnt = c.read<uint64_t>();
            for (uint64_t j = 0; j < cnt; ++j) {
                uint64_t v = c.read_u64_any(et);
                if (j == 0) ple_.layer_idx = (uint32_t)v;
            }
        } else if (key == "qwen4exp.ple.layer_multipliers" && vtype == GgufValType::ARRAY) {
            const auto et = static_cast<GgufValType>(c.read<uint32_t>());
            const uint64_t cnt = c.read<uint64_t>();
            ple_.layer_multipliers.resize(cnt);
            for (uint64_t j = 0; j < cnt; ++j) ple_.layer_multipliers[j] = c.read_u64_any(et);
        } else if (key == "qwen4exp.ple.head_offsets" && vtype == GgufValType::ARRAY) {
            const auto et = static_cast<GgufValType>(c.read<uint32_t>());
            const uint64_t cnt = c.read<uint64_t>();
            ple_.head_offsets.resize(cnt);
            for (uint64_t j = 0; j < cnt; ++j) ple_.head_offsets[j] = (uint32_t)c.read_u64_any(et);
        } else if (key == "qwen4exp.ple.head_vocab_sizes" && vtype == GgufValType::ARRAY) {
            const auto et = static_cast<GgufValType>(c.read<uint32_t>());
            const uint64_t cnt = c.read<uint64_t>();
            ple_.head_vocab_sizes.resize(cnt);
            for (uint64_t j = 0; j < cnt; ++j) ple_.head_vocab_sizes[j] = (uint32_t)c.read_u64_any(et);
        } else {
            c.skip_val(vtype);
        }
    }

    std::vector<GgufTensorInfo> shard_tensors;
    shard_tensors.reserve(n_tensors);
    for (uint64_t i = 0; i < n_tensors; ++i) {
        GgufTensorInfo t;
        t.name      = c.read_str();
        t.n_dims    = c.read<uint32_t>();
        if (t.n_dims > 4) throw std::runtime_error("GGUF tensor dims > 4: " + t.name);
        for (uint32_t d = 0; d < t.n_dims; ++d) {
            t.ne[d] = c.read<uint64_t>();
        }
        t.type      = static_cast<GgmlType>(c.read<uint32_t>());
        t.data_offs = c.read<uint64_t>();
        t.shard_idx = shard_idx;
        const uint64_t n_rows = t.ne[1] * t.ne[2] * t.ne[3];
        t.nbytes    = ggml_row_bytes(t.type, t.ne[0]) * (size_t)n_rows;
        shard_tensors.push_back(std::move(t));
    }

    const uint64_t hdr_bytes = (uint64_t)(c.ptr - reinterpret_cast<const uint8_t *>(sh.mmap_base));
    sh.data_start = ((hdr_bytes + alignment - 1) / alignment) * alignment;

    for (auto & t : shard_tensors) {
        t.data_offs += sh.data_start;
        if (t.data_offs + t.nbytes > sh.file_size) {
            throw std::runtime_error("GGUF tensor out of bounds: " + t.name);
        }
        if (t.name == "output.weight" || t.name == "token_embd.weight") {
            cfg_.n_vocab = (uint32_t)t.ne[1];
        }
        tensors_.emplace(t.name, std::move(t));
    }
}

const GgufTensorInfo * GgufModelFile::find_tensor(const std::string & name) const {
    auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}

const GgufTensorInfo & GgufModelFile::require_tensor(const std::string & name) const {
    const auto * t = find_tensor(name);
    if (!t) throw std::runtime_error("Required GGUF tensor missing: " + name);
    return *t;
}

const void * GgufModelFile::tensor_data(const GgufTensorInfo & info) const {
    const auto & sh = shards_.at(info.shard_idx);
    return reinterpret_cast<const uint8_t *>(sh.mmap_base) + info.data_offs;
}

void GgufModelFile::finalize_post_load_page_cache() {
    if (shards_.empty()) return;
    // 1. Release Shard 0 bulk weights (~22 GiB) from OS page cache now that VRAM + pinned slabs hold them!
    if (shards_[0].fd >= 0) {
        (void)posix_fadvise(shards_[0].fd, 0, 0, POSIX_FADV_DONTNEED);
    }
    if (shards_[0].mmap_base && shards_[0].file_size > 0) {
        (void)madvise(shards_[0].mmap_base, shards_[0].file_size, MADV_DONTNEED);
    }

    auto touch_range = [](const void * ptr, size_t nbytes) {
        if (!ptr || nbytes == 0) return;
        const size_t pg = (size_t)sysconf(_SC_PAGESIZE);
        const auto * base = reinterpret_cast<const uint8_t *>(ptr);
        const size_t n_threads = 4;
        std::vector<std::thread> workers;
        workers.reserve(n_threads);
        std::atomic<uint64_t> sink{0};
        for (size_t tid = 0; tid < n_threads; ++tid) {
            const size_t s0 = (nbytes * tid) / n_threads;
            const size_t s1 = (nbytes * (tid + 1)) / n_threads;
            workers.emplace_back([&, s0, s1]() {
                uint64_t acc = 0;
                const size_t start = (s0 + pg - 1) & ~(pg - 1);
                for (size_t off = start; off < s1; off += pg) {
                    acc += base[off];
                }
                sink.fetch_add(acc, std::memory_order_relaxed);
            });
        }
        for (auto & w : workers) w.join();
        (void)sink.load();
    };

    // 2. Re-warm ONLY token_embd.weight (~410-500 MiB) from Shard 0
    if (const auto * tok = find_tensor("token_embd.weight")) {
        touch_range(tensor_data(*tok), tok->nbytes);
    }

    auto read_mem_avail_bytes = []() -> size_t {
        std::ifstream mi("/proc/meminfo");
        std::string k;
        size_t kb = 0;
        while (mi >> k >> kb) {
            if (k == "MemAvailable:") return kb * 1024ULL;
            mi.ignore(256, '\n');
        }
        return 0;
    };
    const size_t min_headroom = 6ULL * 1024 * 1024 * 1024;

    // 3a. Single-file GGUF: if per_layer_token_embd.weight lives in Shard 0, re-warm & mark MADV_RANDOM!
    if (const auto * ple = find_tensor("per_layer_token_embd.weight"); ple && ple->shard_idx == 0) {
        const size_t pg = (size_t)sysconf(_SC_PAGESIZE);
        const uintptr_t addr = reinterpret_cast<uintptr_t>(tensor_data(*ple));
        const uintptr_t aligned = addr & ~(pg - 1);
        const size_t span = ple->nbytes + (addr - aligned);
        if (read_mem_avail_bytes() >= ple->nbytes + min_headroom) {
            (void)madvise(reinterpret_cast<void *>(aligned), span, MADV_SEQUENTIAL);
            touch_range(tensor_data(*ple), ple->nbytes);
        }
        (void)madvise(reinterpret_cast<void *>(aligned), span, MADV_RANDOM);
    }

    // 3b. Multi-shard GGUF: pre-fault Shard 2+ PLE n-gram table (~10.7 GiB) if host has ample free RAM
    for (size_t si = 1; si < shards_.size(); ++si) {
        auto & sh = shards_[si];
        if (read_mem_avail_bytes() >= sh.file_size + min_headroom) {
            (void)madvise(sh.mmap_base, sh.file_size, MADV_SEQUENTIAL);
            touch_range(sh.mmap_base, sh.file_size);
        }
        (void)madvise(sh.mmap_base, sh.file_size, MADV_RANDOM);
    }
}

} // namespace qwen4
