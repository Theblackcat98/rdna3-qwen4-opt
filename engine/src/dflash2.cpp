#include "qwen4/dflash2.hpp"
#include "qwen4/dequant_cpu.hpp"
#include "qwen4/kernels.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <unordered_map>

namespace qwen4 {

namespace {

struct DFlashTensor {
    uint32_t n_dims = 0;
    uint64_t ne[4]  = {1, 1, 1, 1};
    GgmlType type   = GgmlType::F32;
    uint64_t offset = 0; // relative to data_start
    size_t   nbytes = 0;
};

struct BufReader {
    const uint8_t * ptr = nullptr;
    size_t          len = 0;
    size_t          pos = 0;

    template <typename T>
    T read() {
        if (pos + sizeof(T) > len) throw std::runtime_error("DFlash2 GGUF unexpected EOF");
        T v;
        std::memcpy(&v, ptr + pos, sizeof(T));
        pos += sizeof(T);
        return v;
    }

    std::string read_str() {
        const uint64_t n = read<uint64_t>();
        if (pos + n > len) throw std::runtime_error("DFlash2 GGUF string EOF");
        std::string s(reinterpret_cast<const char *>(ptr + pos), (size_t)n);
        pos += (size_t)n;
        return s;
    }

    void skip(size_t n) {
        if (pos + n > len) throw std::runtime_error("DFlash2 GGUF skip EOF");
        pos += n;
    }
};

size_t gguf_scalar_size(uint32_t t) {
    switch (t) {
        case 0: case 1: case 7: return 1;
        case 2: case 3:         return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
        default: throw std::runtime_error("DFlash2 GGUF unknown scalar type");
    }
}

uint64_t read_uint_scalar(BufReader & r, uint32_t t) {
    switch (t) {
        case 0:  return r.read<uint8_t>();
        case 1:  return (uint64_t)r.read<int8_t>();
        case 2:  return r.read<uint16_t>();
        case 3:  return (uint64_t)r.read<int16_t>();
        case 4:  return r.read<uint32_t>();
        case 5:  return (uint64_t)r.read<int32_t>();
        case 10: return r.read<uint64_t>();
        case 11: return (uint64_t)r.read<int64_t>();
        default: throw std::runtime_error("DFlash2 GGUF expected integer KV");
    }
}

double read_float_scalar(BufReader & r, uint32_t t) {
    if (t == 6) return (double)r.read<float>();
    if (t == 12) return r.read<double>();
    return (double)read_uint_scalar(r, t);
}

std::string df_blk_name(int il, const char * suffix) {
    char buf[128];
    std::snprintf(buf, sizeof(buf), "blk.%d.%s", il, suffix);
    return std::string(buf);
}

} // namespace

DFlash2Model::~DFlash2Model() {
    close();
}

void DFlash2Model::close() {
    loaded_ = false;
    h_sel_prev_ = nullptr;
    h_sel_next_ = nullptr;
    layers_.clear();
    if (mmap_base_ && mmap_base_ != MAP_FAILED) {
        ::munmap(mmap_base_, file_size_);
    }
    mmap_base_ = nullptr;
    file_size_ = 0;
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
}

void DFlash2Model::load(const std::string & gguf_path) {
    close();

    fd_ = ::open(gguf_path.c_str(), O_RDONLY);
    if (fd_ < 0) throw std::runtime_error("Failed to open DFlash2 GGUF: " + gguf_path);
    struct stat st {};
    if (::fstat(fd_, &st) != 0) throw std::runtime_error("Failed to stat DFlash2 GGUF: " + gguf_path);
    file_size_ = (size_t)st.st_size;
    mmap_base_ = ::mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (mmap_base_ == MAP_FAILED) {
        mmap_base_ = nullptr;
        throw std::runtime_error("Failed to mmap DFlash2 GGUF: " + gguf_path);
    }

    BufReader r{static_cast<const uint8_t *>(mmap_base_), file_size_, 0};
    char magic[4] = {};
    for (int i = 0; i < 4; ++i) magic[i] = (char)r.read<uint8_t>();
    if (std::memcmp(magic, "GGUF", 4) != 0) {
        throw std::runtime_error("Invalid GGUF magic in DFlash2 file: " + gguf_path);
    }
    const uint32_t version = r.read<uint32_t>();
    if (version < 2 || version > 3) {
        throw std::runtime_error("Unsupported DFlash2 GGUF version");
    }
    const uint64_t n_tensors = r.read<uint64_t>();
    const uint64_t n_kv      = r.read<uint64_t>();

    cfg_ = DFlash2Config{};
    uint64_t alignment = 32;

    for (uint64_t i = 0; i < n_kv; ++i) {
        const std::string key = r.read_str();
        const uint32_t vt = r.read<uint32_t>();
        if (vt == 8) {
            (void)r.read_str();
        } else if (vt == 9) {
            const uint32_t et = r.read<uint32_t>();
            const uint64_t cnt = r.read<uint64_t>();
            if (key == "dflash.target_layers") {
                cfg_.target_layers.clear();
                cfg_.target_layers.reserve((size_t)cnt);
                for (uint64_t j = 0; j < cnt; ++j) {
                    cfg_.target_layers.push_back((int)read_uint_scalar(r, et));
                }
            } else if (et == 8) {
                for (uint64_t j = 0; j < cnt; ++j) (void)r.read_str();
            } else {
                r.skip((size_t)cnt * gguf_scalar_size(et));
            }
        } else {
            if (key == "general.alignment")                            alignment            = read_uint_scalar(r, vt);
            else if (key == "dflash.block_count")                      cfg_.n_layer         = (int)read_uint_scalar(r, vt);
            else if (key == "dflash.embedding_length")                 cfg_.n_embd          = (int)read_uint_scalar(r, vt);
            else if (key == "dflash.feed_forward_length")              cfg_.n_ff            = (int)read_uint_scalar(r, vt);
            else if (key == "dflash.attention.head_count")             cfg_.n_head          = (int)read_uint_scalar(r, vt);
            else if (key == "dflash.attention.head_count_kv")          cfg_.n_head_kv       = (int)read_uint_scalar(r, vt);
            else if (key == "dflash.attention.key_length")             cfg_.head_dim        = (int)read_uint_scalar(r, vt);
            else if (key == "dflash.rope.dimension_count")             cfg_.rope_dim        = (int)read_uint_scalar(r, vt);
            else if (key == "dflash.rope.freq_base")                   cfg_.rope_freq_base  = (float)read_float_scalar(r, vt);
            else if (key == "dflash.attention.layer_norm_rms_epsilon") cfg_.rms_norm_eps    = (float)read_float_scalar(r, vt);
            else if (key == "dflash.block_size")                       cfg_.block_size      = (int)read_uint_scalar(r, vt);
            else if (key == "dflash.conv_kernel_size")                 cfg_.conv_kernel_size= (int)read_uint_scalar(r, vt);
            else if (key == "dflash.conv_group_size")                  cfg_.conv_group_size = (int)read_uint_scalar(r, vt);
            else if (key == "dflash.selector_rank")                    cfg_.selector_rank   = (int)read_uint_scalar(r, vt);
            else if (key == "dflash.selector_top_k")                   cfg_.selector_top_k  = (int)read_uint_scalar(r, vt);
            else if (key == "dflash.logit_scale")                      cfg_.logit_scale     = (float)read_float_scalar(r, vt);
            else if (key == "dflash.attention.sliding_window")         cfg_.sliding_window  = (int)read_uint_scalar(r, vt);
            else if (key == "dflash.attention.causal")                 cfg_.causal          = (r.read<uint8_t>() != 0);
            else if (key == "tokenizer.ggml.mask_token_id")            cfg_.mask_token_id   = (int)read_uint_scalar(r, vt);
            else r.skip(gguf_scalar_size(vt));
        }
    }

    if (cfg_.target_layers.empty()) {
        cfg_.target_layers = {20, 24, 28, 32, 36};
    }

    std::unordered_map<std::string, DFlashTensor> tensors;
    tensors.reserve((size_t)n_tensors * 2);
    for (uint64_t i = 0; i < n_tensors; ++i) {
        DFlashTensor ti;
        const std::string name = r.read_str();
        ti.n_dims = r.read<uint32_t>();
        for (uint32_t d = 0; d < ti.n_dims && d < 4; ++d) ti.ne[d] = r.read<uint64_t>();
        for (uint32_t d = 4; d < ti.n_dims; ++d) (void)r.read<uint64_t>();
        ti.type   = static_cast<GgmlType>(r.read<uint32_t>());
        ti.offset = r.read<uint64_t>();
        const size_t row_b = ggml_row_bytes(ti.type, ti.ne[0]);
        ti.nbytes = row_b * (size_t)ti.ne[1] * (size_t)ti.ne[2] * (size_t)ti.ne[3];
        tensors.emplace(name, ti);
    }

    const uint64_t data_start = (r.pos + alignment - 1) & ~(alignment - 1);
    const uint8_t * data_base = static_cast<const uint8_t *>(mmap_base_) + data_start;

    auto req = [&](const std::string & name) -> const DFlashTensor & {
        auto it = tensors.find(name);
        if (it == tensors.end()) throw std::runtime_error("DFlash2 missing tensor: " + name);
        return it->second;
    };
    auto upload = [&](const std::string & name, DeviceBuffer & dst, GgmlType * out_type = nullptr) {
        const auto & ti = req(name);
        if (out_type) *out_type = ti.type;
        dst.alloc(ti.nbytes);
        HIP_CHECK(hipMemcpy(dst.ptr, data_base + ti.offset, ti.nbytes, hipMemcpyHostToDevice));
    };

    // 1. Upload encoder & head weights (~270 MiB total across 5 layers!)
    upload("fc.weight",              d_fc_,         &fc_type_);
    upload("enc.output_norm.weight", d_enc_norm_);
    upload("output_norm.weight",     d_out_norm_);
    upload("selector_hidden.weight", d_sel_hidden_, &sel_hidden_type_);

    // 2. CPU-mmap selector_predecessor & selector_successor (129 MiB -> 0 MiB VRAM!)
    {
        const auto & tp = req("selector_predecessor.weight");
        const auto & ts = req("selector_successor.weight");
        h_sel_prev_     = data_base + tp.offset;
        sel_prev_type_  = tp.type;
        sel_prev_row_b_ = ggml_row_bytes(tp.type, tp.ne[0]);
        sel_vocab_      = (int)tp.ne[1];
        h_sel_next_     = data_base + ts.offset;
        sel_next_type_  = ts.type;
        sel_next_row_b_ = ggml_row_bytes(ts.type, ts.ne[0]);

        // Advise OS kernel for fast random row lookup
        const size_t pg = (size_t)::sysconf(_SC_PAGESIZE);
        auto advise = [&](const void * ptr, size_t len) {
            uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
            uintptr_t aligned = addr & ~(pg - 1);
            ::madvise(reinterpret_cast<void *>(aligned), len + (addr - aligned), MADV_RANDOM);
        };
        advise(h_sel_prev_, tp.nbytes);
        advise(h_sel_next_, ts.nbytes);
    }

    // 3. Upload 5 DFlash2 layers + allocate FP16 SWA-2048 ring KV cache (10 MiB total!)
    layers_.resize((size_t)cfg_.n_layer);
    const size_t ring_bytes = (size_t)cfg_.sliding_window * cfg_.n_head_kv * cfg_.head_dim * sizeof(uint16_t);
    for (int il = 0; il < cfg_.n_layer; ++il) {
        auto & L = layers_[il];
        upload(df_blk_name(il, "attn_norm.weight"),      L.attn_norm);
        upload(df_blk_name(il, "attn_conv_base"),        L.attn_conv_base);
        upload(df_blk_name(il, "attn_conv_proj.weight"), L.attn_conv_proj, &L.attn_conv_type);
        upload(df_blk_name(il, "attn_q.weight"),         L.wq,             &L.wq_type);
        upload(df_blk_name(il, "attn_k.weight"),         L.wk,             &L.wk_type);
        upload(df_blk_name(il, "attn_v.weight"),         L.wv,             &L.wv_type);
        upload(df_blk_name(il, "attn_output.weight"),    L.wo,             &L.wo_type);
        upload(df_blk_name(il, "attn_q_norm.weight"),    L.attn_q_norm);
        upload(df_blk_name(il, "attn_k_norm.weight"),    L.attn_k_norm);

        upload(df_blk_name(il, "ffn_norm.weight"),       L.ffn_norm);
        upload(df_blk_name(il, "ffn_conv_base"),         L.ffn_conv_base);
        upload(df_blk_name(il, "ffn_conv_proj.weight"),  L.ffn_conv_proj,  &L.ffn_conv_type);
        upload(df_blk_name(il, "ffn_gate.weight"),       L.ffn_gate,       &L.ffn_gate_type);
        upload(df_blk_name(il, "ffn_up.weight"),         L.ffn_up);
        upload(df_blk_name(il, "ffn_down.weight"),       L.ffn_down,       &L.ffn_down_type);

        L.k_ring.alloc(ring_bytes);
        L.v_ring.alloc(ring_bytes);
    }

    // 4. Allocate scratch buffers (~12 MiB total!)
    const int n_taps = (int)cfg_.target_layers.size();
    const int H      = cfg_.n_embd;
    const int FF     = cfg_.n_ff;
    const int KV_DIM = cfg_.n_head_kv * cfg_.head_dim;
    const int Q_DIM  = cfg_.n_head * cfg_.head_dim;
    const int PROJ   = 2 * cfg_.conv_kernel_size * (H / cfg_.conv_group_size);

    d_inj_taps_q8_.alloc((size_t)kInjectChunk * ((size_t)n_taps * H / 32) * sizeof(BlockQ8_1));
    d_inj_fc_out_.alloc((size_t)kInjectChunk * H * sizeof(float));
    d_inj_g_q8_.alloc((size_t)kInjectChunk * (H / 32) * sizeof(BlockQ8_1));
    d_inj_k_.alloc((size_t)kInjectChunk * KV_DIM * sizeof(float));
    d_inj_v_.alloc((size_t)kInjectChunk * KV_DIM * sizeof(float));

    d_inpL_.alloc((size_t)kMaxBlock * H * sizeof(float));
    d_norm_f32_.alloc((size_t)kMaxBlock * H * sizeof(float));
    d_norm_q8_.alloc((size_t)kMaxBlock * (H / 32) * sizeof(BlockQ8_1));
    d_conv_dyn_.alloc((size_t)kMaxBlock * PROJ * sizeof(float));
    d_conv_q8_.alloc((size_t)kMaxBlock * (H / 32) * sizeof(BlockQ8_1));
    d_q_blk_.alloc((size_t)kMaxBlock * Q_DIM * sizeof(float));
    d_k_blk_.alloc((size_t)kMaxBlock * KV_DIM * sizeof(float));
    d_v_blk_.alloc((size_t)kMaxBlock * KV_DIM * sizeof(float));
    d_attn_q8_.alloc((size_t)kMaxBlock * (Q_DIM / 32) * sizeof(BlockQ8_1));
    d_branch_f32_.alloc((size_t)kMaxBlock * H * sizeof(float));
    d_ffn_mid_q8_.alloc((size_t)kMaxBlock * (FF / 32) * sizeof(BlockQ8_1));
    d_gate_.alloc((size_t)kMaxBlock * cfg_.selector_rank * sizeof(float));

    d_top_s1_vals_.alloc((size_t)kMaxBlock * 64 * 16 * sizeof(float));
    d_top_s1_ids_.alloc((size_t)kMaxBlock * 64 * 16 * sizeof(int32_t));
    d_top_ids_.alloc((size_t)kMaxBlock * 16 * sizeof(int32_t));
    d_top_vals_.alloc((size_t)kMaxBlock * 16 * sizeof(float));

    h_top_ids_pin_.alloc((size_t)kMaxBlock * 16 * sizeof(int32_t));
    h_top_vals_pin_.alloc((size_t)kMaxBlock * 16 * sizeof(float));
    h_gate_pin_.alloc((size_t)kMaxBlock * cfg_.selector_rank * sizeof(float));

    reset();
    loaded_ = true;

    std::printf(
        "[DFlash2] Loaded %s: layers=%d block=%d swa=%d causal=%d mask=%d rank=%d topk=%d | taps=[",
        gguf_path.c_str(), cfg_.n_layer, cfg_.block_size, cfg_.sliding_window,
        cfg_.causal ? 1 : 0, cfg_.mask_token_id, cfg_.selector_rank, cfg_.selector_top_k);
    for (size_t i = 0; i < cfg_.target_layers.size(); ++i) {
        std::printf("%s%d", i ? "," : "", cfg_.target_layers[i]);
    }
    std::printf("] (selector tables CPU-mmapped = 0 MiB VRAM)\n");
}

void DFlash2Model::reset(hipStream_t stream) {
    kv_len_ = 0;
    kv_valid_start_ = 0;
    for (auto & L : layers_) {
        if (L.k_ring.ptr) {
            if (stream) HIP_CHECK(hipMemsetAsync(L.k_ring.ptr, 0, L.k_ring.bytes, stream));
            else        HIP_CHECK(hipMemset(L.k_ring.ptr, 0, L.k_ring.bytes));
        }
        if (L.v_ring.ptr) {
            if (stream) HIP_CHECK(hipMemsetAsync(L.v_ring.ptr, 0, L.v_ring.bytes, stream));
            else        HIP_CHECK(hipMemset(L.v_ring.ptr, 0, L.v_ring.bytes));
        }
    }
}

void DFlash2Model::inject_kv(const float * d_taps, int n_tokens, int pos0, hipStream_t stream) {
    if (!loaded_ || n_tokens <= 0) return;

    const int n_taps = (int)cfg_.target_layers.size();
    const int H      = cfg_.n_embd;
    const int tap_dim = n_taps * H; // 10240
    const int kv_dim  = cfg_.n_head_kv * cfg_.head_dim; // 256

    // If n_tokens > swa_window, skip older tokens that would immediately be overwritten in the ring!
    int skip = 0;
    if (n_tokens > cfg_.sliding_window) {
        skip = n_tokens - cfg_.sliding_window;
    }

    int off = skip;
    while (off < n_tokens) {
        const int chunk = std::min(kInjectChunk, n_tokens - off);
        const float * taps_ptr = d_taps + (size_t)off * tap_dim;

        // 1. inp_g = RMSNorm(fc * taps, enc.output_norm) -> d_inj_g_q8_
        launch_quantize_q8_1(taps_ptr, d_inj_taps_q8_.as<BlockQ8_1>(), tap_dim, chunk, stream);
        launch_gemv_dyn(fc_type_, d_fc_.ptr, d_inj_taps_q8_.as<BlockQ8_1>(),
                        d_inj_fc_out_.as<float>(), H, tap_dim, chunk, 1.0f, stream);
        launch_rmsnorm_q8_1(d_inj_fc_out_.as<float>(), d_enc_norm_.as<float>(),
                            nullptr, d_inj_g_q8_.as<BlockQ8_1>(),
                            H, 1, chunk, cfg_.rms_norm_eps, 0, stream);

        // 2. For each of the 5 DFlash2 layers: project K/V, RMSNorm+RoPE K, store FP16 into ring!
        for (int il = 0; il < cfg_.n_layer; ++il) {
            auto & L = layers_[il];
            launch_gemv_dyn(L.wk_type, L.wk.ptr, d_inj_g_q8_.as<BlockQ8_1>(),
                            d_inj_k_.as<float>(), kv_dim, H, chunk, 1.0f, stream);
            launch_gemv_dyn(L.wv_type, L.wv.ptr, d_inj_g_q8_.as<BlockQ8_1>(),
                            d_inj_v_.as<float>(), kv_dim, H, chunk, 1.0f, stream);
            launch_dflash2_kv_prep_store(
                d_inj_k_.as<float>(), d_inj_v_.as<float>(), L.attn_k_norm.as<float>(),
                L.k_ring.as<uint16_t>(), L.v_ring.as<uint16_t>(),
                pos0 + off, chunk, cfg_.n_head_kv, cfg_.head_dim, cfg_.sliding_window,
                cfg_.rope_freq_base, cfg_.rms_norm_eps, stream);
        }
        off += chunk;
    }

    const int new_end = pos0 + n_tokens;
    if (kv_len_ == 0 && pos0 > 0) {
        // First injection after a synthetic context jump
        kv_valid_start_ = pos0 + skip;
    } else if (new_end - cfg_.sliding_window > kv_valid_start_) {
        kv_valid_start_ = new_end - cfg_.sliding_window;
    }
    kv_len_ = new_end;
}

void DFlash2Model::draft_block(
    int32_t anchor_tok,
    int pos0,
    int n_draft,
    const float * d_block_embd,
    GgmlType lm_head_type,
    const void * d_lm_head,
    int lm_head_vocab,
    const int32_t * d_id_map,
    float * d_logits_scratch,
    float temp,
    std::mt19937_64 * rng,
    DFlash2DraftOut & out,
    hipStream_t stream)
{
    out.tokens.clear();
    out.q_dists.clear();
    if (!loaded_ || n_draft <= 0) return;

    const int max_d = cfg_.block_size - 1;
    n_draft = std::min(n_draft, max_d);
    const int B       = n_draft + 1; // [anchor, MASK, ..., MASK]
    const int H       = cfg_.n_embd;
    const int FF      = cfg_.n_ff;
    const int Q_DIM   = cfg_.n_head * cfg_.head_dim;
    const int KV_DIM  = cfg_.n_head_kv * cfg_.head_dim;
    const int PROJ    = 2 * cfg_.conv_kernel_size * (H / cfg_.conv_group_size);
    const int rank    = cfg_.selector_rank;
    const int top_k   = cfg_.selector_top_k;

    // 1. Copy noise block embeddings into d_inpL_ [B, H]
    HIP_CHECK(hipMemcpyAsync(d_inpL_.ptr, d_block_embd, (size_t)B * H * sizeof(float),
                             hipMemcpyDeviceToDevice, stream));

    // 2. Run 5 DFlash2 causal SWA-2048 layers with GroupedDynamicCausalConv!
    for (int il = 0; il < cfg_.n_layer; ++il) {
        const auto & L = layers_[il];

        // 2a. Attention norm -> dynamic conv proj -> conv(side=0) -> Q8_1
        launch_rmsnorm_q8_1(d_inpL_.as<float>(), L.attn_norm.as<float>(),
                            d_norm_f32_.as<float>(), d_norm_q8_.as<BlockQ8_1>(),
                            H, 1, B, cfg_.rms_norm_eps, 0, stream);
        launch_gemv_dyn(L.attn_conv_type, L.attn_conv_proj.ptr, d_norm_q8_.as<BlockQ8_1>(),
                        d_conv_dyn_.as<float>(), PROJ, H, B, 1.0f, stream);
        launch_dflash2_conv(d_norm_f32_.as<float>(), d_conv_dyn_.as<float>(), L.attn_conv_base.as<float>(),
                            nullptr, nullptr, d_conv_q8_.as<BlockQ8_1>(),
                            B, H, cfg_.conv_kernel_size, cfg_.conv_group_size, /*side=*/0, stream);

        // 2b. Q/K/V projections + Q/K RMSNorm & NeoX RoPE + Causal SWA-2048 Attention -> Q8_1
        launch_gemv_dyn(L.wq_type, L.wq.ptr, d_conv_q8_.as<BlockQ8_1>(), d_q_blk_.as<float>(), Q_DIM,  H, B, 1.0f, stream);
        launch_gemv_dyn(L.wk_type, L.wk.ptr, d_conv_q8_.as<BlockQ8_1>(), d_k_blk_.as<float>(), KV_DIM, H, B, 1.0f, stream);
        launch_gemv_dyn(L.wv_type, L.wv.ptr, d_conv_q8_.as<BlockQ8_1>(), d_v_blk_.as<float>(), KV_DIM, H, B, 1.0f, stream);

        launch_dflash2_qkv_prep(
            d_q_blk_.as<float>(), d_k_blk_.as<float>(),
            L.attn_q_norm.as<float>(), L.attn_k_norm.as<float>(),
            pos0, B, cfg_.n_head, cfg_.n_head_kv, cfg_.head_dim,
            cfg_.rope_freq_base, cfg_.rms_norm_eps, stream);

        launch_dflash2_causal_swa_attn(
            d_q_blk_.as<float>(), d_k_blk_.as<float>(), d_v_blk_.as<float>(),
            L.k_ring.as<uint16_t>(), L.v_ring.as<uint16_t>(),
            d_attn_q8_.as<BlockQ8_1>(),
            pos0, kv_valid_start_, B,
            cfg_.n_head, cfg_.n_head_kv, cfg_.head_dim, cfg_.sliding_window, cfg_.causal, stream);

        // 2c. O projection -> conv(side=1) + residual add -> d_inpL_ (alias-free via d_norm_f32_ -> swap!)
        launch_gemv_dyn(L.wo_type, L.wo.ptr, d_attn_q8_.as<BlockQ8_1>(),
                        d_branch_f32_.as<float>(), H, Q_DIM, B, 1.0f, stream);
        // Write ffn_inp = conv_out + inpL into d_norm_f32_ first, then copy/use directly!
        // Note: d_branch_f32_ is input to conv, d_inpL_ is residual -> output directly to d_inpL_ is SAFE because
        // residual[t, c] is read at the same (t, c) and hidden is d_branch_f32_ (distinct buffer)!
        launch_dflash2_conv(d_branch_f32_.as<float>(), d_conv_dyn_.as<float>(), L.attn_conv_base.as<float>(),
                            d_inpL_.as<float>(), d_inpL_.as<float>(), nullptr,
                            B, H, cfg_.conv_kernel_size, cfg_.conv_group_size, /*side=*/1, stream);

        // 2d. FFN norm -> dynamic conv proj -> conv(side=0) -> Q8_1
        launch_rmsnorm_q8_1(d_inpL_.as<float>(), L.ffn_norm.as<float>(),
                            d_norm_f32_.as<float>(), d_norm_q8_.as<BlockQ8_1>(),
                            H, 1, B, cfg_.rms_norm_eps, 0, stream);
        launch_gemv_dyn(L.ffn_conv_type, L.ffn_conv_proj.ptr, d_norm_q8_.as<BlockQ8_1>(),
                        d_conv_dyn_.as<float>(), PROJ, H, B, 1.0f, stream);
        launch_dflash2_conv(d_norm_f32_.as<float>(), d_conv_dyn_.as<float>(), L.ffn_conv_base.as<float>(),
                            nullptr, nullptr, d_conv_q8_.as<BlockQ8_1>(),
                            B, H, cfg_.conv_kernel_size, cfg_.conv_group_size, /*side=*/0, stream);

        // 2e. SwiGLU FFN (2048 -> 6144 -> 2048) -> conv(side=1) + residual add -> d_inpL_
        launch_gemv_swiglu_dyn(L.ffn_gate_type, L.ffn_gate.ptr, L.ffn_up.ptr,
                               d_conv_q8_.as<BlockQ8_1>(), nullptr, d_ffn_mid_q8_.as<BlockQ8_1>(),
                               FF, H, B, stream);
        launch_gemv_dyn(L.ffn_down_type, L.ffn_down.ptr, d_ffn_mid_q8_.as<BlockQ8_1>(),
                        d_branch_f32_.as<float>(), H, FF, B, 1.0f, stream);
        launch_dflash2_conv(d_branch_f32_.as<float>(), d_conv_dyn_.as<float>(), L.ffn_conv_base.as<float>(),
                            d_inpL_.as<float>(), d_inpL_.as<float>(), nullptr,
                            B, H, cfg_.conv_kernel_size, cfg_.conv_group_size, /*side=*/1, stream);
    }

    // 3. Final RMSNorm ONLY on prediction positions 1 .. B-1 (n_draft rows!) -> d_norm_q8_[0..n_draft-1]
    launch_rmsnorm_q8_1(d_inpL_.as<float>() + (size_t)H, d_out_norm_.as<float>(),
                        nullptr, d_norm_q8_.as<BlockQ8_1>(),
                        H, 1, n_draft, cfg_.rms_norm_eps, 0, stream);

    // 4. Selector hidden gate [n_draft, 256] + Target LM Head logits [n_draft, V] + Exact Top-16!
    launch_gemv_dyn(sel_hidden_type_, d_sel_hidden_.ptr, d_norm_q8_.as<BlockQ8_1>(),
                    d_gate_.as<float>(), rank, H, n_draft, 1.0f, stream);
    launch_gemv_dyn(lm_head_type, d_lm_head, d_norm_q8_.as<BlockQ8_1>(),
                    d_logits_scratch, lm_head_vocab, H, n_draft, cfg_.logit_scale, stream);
    launch_dflash2_top16_logits(
        d_logits_scratch, lm_head_vocab, n_draft, d_id_map,
        d_top_s1_vals_.as<float>(), d_top_s1_ids_.as<int32_t>(),
        d_top_ids_.as<int32_t>(), d_top_vals_.as<float>(), stream);

    // 5. Tiny D2H (< 8 KiB) -> CPU sequential DFlash2 lattice walk (< 15 us, 0 MiB VRAM!)
    HIP_CHECK(hipMemcpyAsync(h_top_ids_pin_.ptr, d_top_ids_.ptr,
                             (size_t)n_draft * top_k * sizeof(int32_t), hipMemcpyDeviceToHost, stream));
    HIP_CHECK(hipMemcpyAsync(h_top_vals_pin_.ptr, d_top_vals_.ptr,
                             (size_t)n_draft * top_k * sizeof(float), hipMemcpyDeviceToHost, stream));
    HIP_CHECK(hipMemcpyAsync(h_gate_pin_.ptr, d_gate_.ptr,
                             (size_t)n_draft * rank * sizeof(float), hipMemcpyDeviceToHost, stream));
    HIP_CHECK(hipStreamSynchronize(stream));

    const int32_t * cand_ids  = h_top_ids_pin_.as<int32_t>();
    const float   * cand_vals = h_top_vals_pin_.as<float>();
    const float   * gates     = h_gate_pin_.as<float>();

    const auto * prev_base = static_cast<const uint8_t *>(h_sel_prev_);
    const auto * next_base = static_cast<const uint8_t *>(h_sel_next_);

    std::vector<float> pred_vec((size_t)rank);
    std::vector<float> succ_vec((size_t)rank);
    std::vector<float> cond((size_t)rank);
    float scores[32];
    float probs[32];

    const bool stochastic = (temp > 0.0f && rng != nullptr);
    out.tokens.reserve((size_t)n_draft);
    if (stochastic) out.q_dists.resize((size_t)n_draft);

    int32_t prev_id = anchor_tok;
    for (int i = 0; i < n_draft; ++i) {
        const int32_t * row_ids  = cand_ids  + (size_t)i * top_k;
        const float   * row_u    = cand_vals + (size_t)i * top_k;
        const float   * row_gate = gates     + (size_t)i * rank;

        if (prev_id >= 0 && prev_id < sel_vocab_) {
            dequant_row_cpu(sel_prev_type_, prev_base + (size_t)prev_id * sel_prev_row_b_, pred_vec.data(), rank);
        } else {
            std::fill(pred_vec.begin(), pred_vec.end(), 0.0f);
        }
        for (int r = 0; r < rank; ++r) cond[r] = pred_vec[r] * row_gate[r];

        int best_k = 0;
        float best_s = -1e30f;
        for (int k = 0; k < top_k; ++k) {
            const int32_t cid = row_ids[k];
            float dot = 0.0f;
            if (cid >= 0 && cid < sel_vocab_) {
                dequant_row_cpu(sel_next_type_, next_base + (size_t)cid * sel_next_row_b_, succ_vec.data(), rank);
                for (int r = 0; r < rank; ++r) dot += succ_vec[r] * cond[r];
            }
            const float sc = row_u[k] + dot;
            scores[k] = sc;
            if (sc > best_s) {
                best_s = sc;
                best_k = k;
            }
        }

        int picked_k = best_k;
        if (stochastic) {
            const float inv_t = 1.0f / temp;
            double sum = 0.0;
            for (int k = 0; k < top_k; ++k) {
                probs[k] = std::exp((scores[k] - best_s) * inv_t);
                sum += probs[k];
            }
            const float inv_sum = (sum > 0.0) ? (float)(1.0 / sum) : 1.0f;
            for (int k = 0; k < top_k; ++k) probs[k] *= inv_sum;

            // Walk sorted by token id for seed stability (matches llama.cpp speculative.cpp!)
            int order[32];
            for (int k = 0; k < top_k; ++k) order[k] = k;
            std::sort(order, order + top_k, [&](int a, int b) { return row_ids[a] < row_ids[b]; });

            double u = std::uniform_real_distribution<double>(0.0, 1.0)(*rng);
            for (int idx = 0; idx < top_k; ++idx) {
                const int k = order[idx];
                u -= probs[k];
                if (u < 0.0) {
                    picked_k = k;
                    break;
                }
            }

            auto & qd = out.q_dists[i];
            qd.reserve((size_t)top_k);
            for (int k = 0; k < top_k; ++k) {
                qd.emplace_back(row_ids[k], probs[k]);
            }
        }

        prev_id = row_ids[picked_k];
        out.tokens.push_back(prev_id);
    }
}

} // namespace qwen4
