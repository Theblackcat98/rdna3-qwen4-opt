#include "qwen4/engine.hpp"
#include "qwen4/dequant_cpu.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <stdexcept>
#include <thread>

namespace qwen4 {

namespace {

// Fast GGUF metadata-only reader for building the smart English/Code/Special draft vocab ID map (~15 ms)
std::vector<int32_t> build_smart_draft_vocab_ids(const std::string & gguf_path, int n_vocab, int dv) {
    std::vector<std::string> tokens;
    std::vector<int32_t>     types;

    std::ifstream f(gguf_path, std::ios::binary);
    if (f) {
        auto rd_u32 = [&]() { uint32_t v = 0; f.read((char *)&v, 4); return v; };
        auto rd_u64 = [&]() { uint64_t v = 0; f.read((char *)&v, 8); return v; };
        auto rd_str = [&]() {
            uint64_t len = rd_u64();
            std::string s(len, '\0');
            if (len > 0) f.read(s.data(), (std::streamsize)len);
            return s;
        };
        auto ssz = [](uint32_t t) -> size_t {
            switch (t) {
                case 0: case 1: case 7: return 1;
                case 2: case 3:         return 2;
                case 4: case 5: case 6: return 4;
                case 10: case 11: case 12: return 8;
                default: return 0;
            }
        };
        char magic[4] = {};
        f.read(magic, 4);
        if (std::memcmp(magic, "GGUF", 4) == 0) {
            (void)rd_u32(); // ver
            (void)rd_u64(); // n_tensors
            const uint64_t n_kv = rd_u64();
            for (uint64_t i = 0; i < n_kv && f.good(); ++i) {
                const std::string key = rd_str();
                const uint32_t vt = rd_u32();
                if (vt == 8) {
                    const uint64_t len = rd_u64();
                    f.seekg((std::streamoff)len, std::ios::cur);
                } else if (vt == 9) {
                    const uint32_t et = rd_u32();
                    const uint64_t cnt = rd_u64();
                    if (key == "tokenizer.ggml.tokens" && et == 8) {
                        tokens.resize(cnt);
                        for (uint64_t j = 0; j < cnt; ++j) tokens[j] = rd_str();
                    } else if (key == "tokenizer.ggml.token_type" && (et == 5 || et == 4)) {
                        types.resize(cnt);
                        f.read((char *)types.data(), (std::streamsize)(cnt * 4));
                    } else if (et == 8) {
                        for (uint64_t j = 0; j < cnt; ++j) {
                            const uint64_t len = rd_u64();
                            f.seekg((std::streamoff)len, std::ios::cur);
                        }
                    } else {
                        f.seekg((std::streamoff)(ssz(et) * cnt), std::ios::cur);
                    }
                } else {
                    f.seekg((std::streamoff)ssz(vt), std::ios::cur);
                }
                if (!tokens.empty() && !types.empty()) break;
            }
        }
    }

    std::vector<uint8_t> picked((size_t)n_vocab, 0);
    std::vector<int32_t> ids;
    ids.reserve((size_t)dv);
    auto add_id = [&](int32_t id) {
        if (id >= 0 && id < n_vocab && !picked[id] && (int)ids.size() < dv) {
            picked[id] = 1;
            ids.push_back(id);
        }
    };

    // Priority 1: ALL special/control tokens (<|im_end|>, <think>, </think>, <tool_call>, etc.)!
    if ((int)types.size() == n_vocab) {
        for (int i = 0; i < n_vocab; ++i) {
            if (types[i] != 1) add_id(i);
        }
    } else {
        for (int i = std::max(0, n_vocab - 276); i < n_vocab; ++i) add_id(i);
    }

    // Priority 2: First 4,096 base tokens (all single bytes, punctuation, top multilingual & ASCII)
    for (int i = 0; i < std::min(4096, n_vocab); ++i) add_id(i);

    // Priority 3: Pure ASCII + GPT-2 BPE whitespace (Ġ=C4 A0, Ċ=C4 8A, ĉ=C4 89, č=C4 8D) in BPE merge rank order!
    if ((int)tokens.size() == n_vocab) {
        auto is_ascii_bpe = [](const std::string & s) -> bool {
            for (size_t k = 0; k < s.size(); ) {
                const uint8_t c0 = (uint8_t)s[k];
                if (c0 < 0x80) { ++k; continue; }
                if (c0 == 0xC4 && k + 1 < s.size()) {
                    const uint8_t c1 = (uint8_t)s[k + 1];
                    if (c1 == 0xA0 || c1 == 0x8A || c1 == 0x89 || c1 == 0x8D) { k += 2; continue; }
                }
                return false;
            }
            return true;
        };
        for (int i = 4096; i < n_vocab && (int)ids.size() < dv; ++i) {
            if (is_ascii_bpe(tokens[i])) add_id(i);
        }
    }

    // Priority 4: Fill any remaining slots in raw merge-rank order
    for (int i = 0; i < n_vocab && (int)ids.size() < dv; ++i) add_id(i);

    return ids;
}

std::string blk_name(int il, const char * suffix) {
    char buf[128];
    std::snprintf(buf, sizeof(buf), "blk.%d.%s", il, suffix);
    return std::string(buf);
}

void launch_gemv_auto(
    GgmlType t, const void * W, const BlockQ8_1 * x_q8, float * y,
    int M, int K, int T, float scale_const, hipStream_t stream)
{
    launch_gemv_dyn(t, W, x_q8, y, M, K, T, scale_const, stream);
}

void launch_gemv_f32_or_q8(
    GgmlType t, const void * W, const float * x_f32, const BlockQ8_1 * x_q8, float * y,
    int M, int K, int T, float scale_const, hipStream_t stream)
{
    if (t == GgmlType::BF16 && scale_const == 1.0f && x_f32 != nullptr) {
        launch_gemv_bf16(static_cast<const uint16_t *>(W), x_f32, y, M, K, T, stream);
        return;
    }
    launch_gemv_dyn(t, W, x_q8, y, M, K, T, scale_const, stream);
}

} // namespace

// ============================================================================
// GPU MoE LRU Cache
// ============================================================================

void Qwen4Engine::MoeLruCache::init(int slots, size_t max_slab_bytes) {
    n_slots = slots;
    slab_bytes = (max_slab_bytes + 255ULL) & ~255ULL;

    if (slots > 0 && slab_bytes > 0) {
        d_slab_pool.alloc((size_t)slots * slab_bytes);
    }
    slot_layer.assign(slots, -1);
    slot_expert.assign(slots, -1);
    slot_stamp.assign(slots, 0);
    reset();
}

void Qwen4Engine::MoeLruCache::reset() {
    std::fill(slot_layer.begin(), slot_layer.end(), (int16_t)-1);
    std::fill(slot_expert.begin(), slot_expert.end(), (int16_t)-1);
    std::fill(slot_stamp.begin(), slot_stamp.end(), (uint64_t)0);
    std::memset(lookup, -1, sizeof(lookup));
    std::memset(miss_seen, 0, sizeof(miss_seen));
    filled_slots = 0;
    clock_tick = 1;
}

void Qwen4Engine::MoeLruCache::invalidate_range(
    int start_slot, int count, const std::function<void(int, int)> & on_evict)
{
    const int end_slot = std::min(n_slots, start_slot + count);
    for (int s = std::max(0, start_slot); s < end_slot; ++s) {
        if (slot_layer[s] >= 0) {
            const int il  = slot_layer[s];
            const int exp = slot_expert[s];
            lookup[il][exp] = -1;
            slot_layer[s]   = -1;
            slot_expert[s]  = -1;
            if (filled_slots > 0) filled_slots--;
            if (on_evict) on_evict(il, exp);
        }
        slot_stamp[s] = 0;
    }
}

void Qwen4Engine::MoeLruCache::touch_hit(int layer, int expert) {
    const int32_t s = lookup[layer][expert];
    if (s >= 0) {
        slot_stamp[s] = ++clock_tick;
    }
}

int Qwen4Engine::MoeLruCache::allocate_or_evict(
    int layer, int expert, int & out_evicted_layer, int & out_evicted_expert)
{
    out_evicted_layer  = -1;
    out_evicted_expert = -1;
    const int32_t existing = lookup[layer][expert];
    if (existing >= 0) {
        slot_stamp[existing] = ++clock_tick;
        return existing;
    }
    int best = 0;
    uint64_t best_ts = slot_stamp[0];
    for (int i = 1; i < n_slots; ++i) {
        if (slot_stamp[i] < best_ts) {
            best_ts = slot_stamp[i];
            best = i;
            if (best_ts == 0) break;
        }
    }
    if (slot_layer[best] >= 0) {
        out_evicted_layer  = slot_layer[best];
        out_evicted_expert = slot_expert[best];
        lookup[out_evicted_layer][out_evicted_expert] = -1;
    } else {
        filled_slots++;
    }
    slot_layer[best]  = (int16_t)layer;
    slot_expert[best] = (int16_t)expert;
    slot_stamp[best]  = ++clock_tick;
    lookup[layer][expert] = best;
    return best;
}

// ============================================================================
// Lifecycle & Safe VRAM-Guarded Model Loader
// ============================================================================

Qwen4Engine::~Qwen4Engine() {
    invalidate_graphs();
    if (ev_trunk_done_)    { (void)hipEventDestroy(ev_trunk_done_);    ev_trunk_done_    = nullptr; }
    if (ev_dma_)           { (void)hipEventDestroy(ev_dma_);           ev_dma_           = nullptr; }
    if (ev_prefill_start_) { (void)hipEventDestroy(ev_prefill_start_); ev_prefill_start_ = nullptr; }
    for (int i = 0; i < kMaxPrefillBufs; ++i) {
        if (ev_prefill_dma_[i]) { (void)hipEventDestroy(ev_prefill_dma_[i]); ev_prefill_dma_[i] = nullptr; }
        if (ev_prefill_use_[i]) { (void)hipEventDestroy(ev_prefill_use_[i]); ev_prefill_use_[i] = nullptr; }
    }
    if (dma_stream_) {
        (void)hipStreamSynchronize(dma_stream_);
        (void)hipStreamDestroy(dma_stream_);
        dma_stream_ = nullptr;
    }
    if (stream_) {
        (void)hipStreamSynchronize(stream_);
        (void)hipStreamDestroy(stream_);
        stream_ = nullptr;
    }
}

void Qwen4Engine::set_use_hip_graph(bool enable) {
    if (use_hip_graph_ != enable) {
        use_hip_graph_ = enable;
        if (!enable) invalidate_graphs();
    }
}

void Qwen4Engine::invalidate_graphs() {
    for (int t = 0; t <= kMaxT; ++t) {
        if (trunk_res_graphs_[t]) {
            (void)hipGraphExecDestroy(trunk_res_graphs_[t]);
            trunk_res_graphs_[t] = nullptr;
        }
        trunk_res_ready_[t] = false;
        for (int m = 0; m < 3; ++m) {
            if (trunk_tail_graphs_[t][m]) {
                (void)hipGraphExecDestroy(trunk_tail_graphs_[t][m]);
                trunk_tail_graphs_[t][m] = nullptr;
            }
            trunk_tail_ready_[t][m] = false;
        }
    }
    for (int m = 0; m < 2; ++m) {
        for (int l = 0; l < 2; ++l) {
            if (mtp_graphs_[m][l]) {
                (void)hipGraphExecDestroy(mtp_graphs_[m][l]);
                mtp_graphs_[m][l] = nullptr;
            }
            mtp_graph_ready_[m][l] = false;
        }
    }
}

void Qwen4Engine::upload_tensor(const std::string & name, DeviceBuffer & dst, GgmlType * out_type) {
    const auto & info = gguf_.require_tensor(name);
    if (out_type) *out_type = info.type;
    dst.alloc(info.nbytes);
    HIP_CHECK(hipMemcpy(dst.ptr, gguf_.tensor_data(info), info.nbytes, hipMemcpyHostToDevice));
}

void Qwen4Engine::load_tensor_pinned(const std::string & name, PinnedBuffer & dst) {
    const auto & info = gguf_.require_tensor(name);
    dst.alloc(info.nbytes);
    std::memcpy(dst.ptr, gguf_.tensor_data(info), info.nbytes);
}

void Qwen4Engine::load(const std::string & first_shard_path, const EngineOptions & opts) {
    opts_ = opts;
    VramGuard::assert_safe_idle(0);

    HIP_CHECK(hipStreamCreate(&stream_));
    HIP_CHECK(hipStreamCreateWithFlags(&dma_stream_, hipStreamNonBlocking));
    HIP_CHECK(hipEventCreateWithFlags(&ev_trunk_done_,    hipEventDisableTiming));
    HIP_CHECK(hipEventCreateWithFlags(&ev_dma_,           hipEventDisableTiming));
    HIP_CHECK(hipEventCreateWithFlags(&ev_prefill_start_, hipEventDisableTiming));
    for (int i = 0; i < kMaxPrefillBufs; ++i) {
        HIP_CHECK(hipEventCreateWithFlags(&ev_prefill_dma_[i], hipEventDisableTiming));
        HIP_CHECK(hipEventCreateWithFlags(&ev_prefill_use_[i], hipEventDisableTiming));
    }
    init_attn_gdn_scratch();
    init_quant_scratch();
    init_dyn_quant_tables();
    gguf_.open(first_shard_path);

    std::fill(std::begin(tap_slot_for_layer_), std::end(tap_slot_for_layer_), -1);
    if (!opts_.dflash2_path.empty()) {
        dflash2_.load(opts_.dflash2_path);
        const auto & tl = dflash2_.config().target_layers;
        for (size_t k = 0; k < tl.size(); ++k) {
            if (tl[k] >= 0 && tl[k] < 40) tap_slot_for_layer_[tl[k]] = (int)k;
        }
    }

    const auto & cfg = gguf_.config();
    const int n_trunk = (int)cfg.n_layer_main(); // 40
    const bool has_dflash2 = dflash2_.is_loaded();
    const bool has_mtp = !has_dflash2 && opts_.enable_mtp && (cfg.n_layer_nextn > 0) &&
                         (gguf_.find_tensor("blk.40.nextn.eh_proj.weight") != nullptr);
    const int n_total_layers = has_mtp ? (n_trunk + 1) : n_trunk;

    // 1. Host mmap pointers for embeddings (0 MiB VRAM, supports ANY GGML quant!)
    const auto & tok_info = gguf_.require_tensor("token_embd.weight");
    h_tok_embd_    = gguf_.tensor_data(tok_info);
    tok_embd_type_ = tok_info.type;
    tok_row_bytes_ = ggml_row_bytes(tok_embd_type_, cfg.n_embd);

    const auto * ple_info = gguf_.find_tensor("per_layer_token_embd.weight");
    if (ple_info) {
        h_ple_embd_     = gguf_.tensor_data(*ple_info);
        ple_embd_type_  = ple_info->type;
        ple_head_bytes_ = ggml_row_bytes(ple_embd_type_, gguf_.ple().head_dim);
    }

    // 2. Upload global head weights (in-place row-permuted d_output_w_ eliminates duplicate 105 MiB draft head!)
    upload_tensor("output_hc_norm.weight", d_out_hc_norm_);
    upload_tensor("output_hc_down.weight", d_out_hc_down_, &out_hc_down_type_);
    upload_tensor("output_hc_up.weight",   d_out_hc_up_,   &out_hc_up_type_);

    h_vocab_perm_.clear();
    draft_vocab_active_ = 0;
    if (has_mtp && opts_.use_ic_draft_head) {
        const int dv = std::min((int)cfg.n_vocab, opts_.draft_vocab_size);
        draft_vocab_active_ = dv;
        std::vector<int32_t> draft_ids = build_smart_draft_vocab_ids(first_shard_path, (int)cfg.n_vocab, dv);
        std::vector<uint8_t> seen((size_t)cfg.n_vocab, 0);
        h_vocab_perm_.reserve((size_t)cfg.n_vocab);
        for (int32_t id : draft_ids) {
            seen[id] = 1;
            h_vocab_perm_.push_back(id);
        }
        for (int32_t id = 0; id < (int32_t)cfg.n_vocab; ++id) {
            if (!seen[id]) h_vocab_perm_.push_back(id);
        }
        d_vocab_perm_.alloc((size_t)cfg.n_vocab * sizeof(int32_t));
        HIP_CHECK(hipMemcpy(d_vocab_perm_.ptr, h_vocab_perm_.data(),
                            (size_t)cfg.n_vocab * sizeof(int32_t), hipMemcpyHostToDevice));

        // Permute rows once on CPU so rows [0..dv-1] are the exact smart draft vocab and [0..n_vocab-1] is full vocab!
        const auto & out_ti = gguf_.require_tensor("output.weight");
        output_type_ = out_ti.type;
        const auto * h_out_raw = reinterpret_cast<const uint8_t *>(gguf_.tensor_data(out_ti));
        const size_t row_bytes = ggml_row_bytes(output_type_, cfg.n_embd);
        std::vector<uint8_t> h_perm_raw((size_t)cfg.n_vocab * row_bytes);
        for (size_t r = 0; r < cfg.n_vocab; ++r) {
            std::memcpy(h_perm_raw.data() + r * row_bytes,
                        h_out_raw + (size_t)h_vocab_perm_[r] * row_bytes, row_bytes);
        }
        d_output_w_.alloc(h_perm_raw.size());
        HIP_CHECK(hipMemcpy(d_output_w_.ptr, h_perm_raw.data(), h_perm_raw.size(), hipMemcpyHostToDevice));
    } else {
        upload_tensor("output.weight", d_output_w_, &output_type_);
    }

    // 3. Upload all DENSE weights for all layers (blk.0..39 + optional blk.40)
    layers_.resize(n_total_layers);
    gdn_states_.resize(n_trunk);
    qsa_caches_.resize(n_total_layers);

    for (int il = 0; il < n_total_layers; ++il) {
        auto & L = layers_[il];
        L.is_recurrent = (il < n_trunk) ? cfg.is_recurrent[il] : false;
        L.is_ple       = (il == (int)gguf_.ple().layer_idx) && (h_ple_embd_ != nullptr);

        upload_tensor(blk_name(il, "hc_attn_norm.weight"),        L.hc_attn_norm);
        upload_tensor(blk_name(il, "hc_attn_down_inject.weight"), L.hc_attn_down_inject, &L.hc_attn_down_type);
        upload_tensor(blk_name(il, "hc_attn_up.weight"),          L.hc_attn_up,          &L.hc_attn_up_type);

        upload_tensor(blk_name(il, "hc_ffn_norm.weight"),         L.hc_ffn_norm);
        upload_tensor(blk_name(il, "hc_ffn_down_inject.weight"),  L.hc_ffn_down_inject,  &L.hc_ffn_down_type);
        upload_tensor(blk_name(il, "hc_ffn_up.weight"),           L.hc_ffn_up,           &L.hc_ffn_up_type);

        if (L.is_recurrent) {
            upload_tensor(blk_name(il, "attn_qkv_gate.weight"),   L.attn_qkv_gate,  &L.attn_qkv_type);
            upload_tensor(blk_name(il, "ssm_conv1d.weight"),      L.ssm_conv1d);
            upload_tensor(blk_name(il, "ssm_dt.bias"),            L.ssm_dt);
            upload_tensor(blk_name(il, "ssm_a"),                  L.ssm_a);
            upload_tensor(blk_name(il, "ssm_beta_alpha.weight"),  L.ssm_beta_alpha, &L.ssm_ba_type);
            upload_tensor(blk_name(il, "ssm_norm.weight"),        L.ssm_norm);
            upload_tensor(blk_name(il, "ssm_out.weight"),         L.ssm_out,        &L.ssm_out_type);
        } else {
            upload_tensor(blk_name(il, "attn_q.weight"),          L.attn_q,         &L.attn_q_type);
            upload_tensor(blk_name(il, "attn_k.weight"),          L.attn_k,         &L.attn_k_type);
            upload_tensor(blk_name(il, "attn_v.weight"),          L.attn_v,         &L.attn_v_type);
            upload_tensor(blk_name(il, "attn_output.weight"),     L.attn_output,    &L.attn_out_type);
            upload_tensor(blk_name(il, "attn_q_norm.weight"),     L.attn_q_norm);
            upload_tensor(blk_name(il, "attn_k_norm.weight"),     L.attn_k_norm);
            upload_tensor(blk_name(il, "indexer.q_proj.weight"),  L.idx_q_proj,     &L.idx_q_type);
            upload_tensor(blk_name(il, "indexer.k_proj.weight"),  L.idx_k_proj,     &L.idx_k_type);
            upload_tensor(blk_name(il, "indexer.q_norm.weight"),  L.idx_q_norm);
            upload_tensor(blk_name(il, "indexer.k_norm.weight"),  L.idx_k_norm);
        }

        if (L.is_ple) {
            upload_tensor(blk_name(il, "ple_key.weight"),        L.ple_key,        &L.ple_key_type);
            upload_tensor(blk_name(il, "ple_value.weight"),      L.ple_value,      &L.ple_val_type);
            upload_tensor(blk_name(il, "ple_norm_key.weight"),   L.ple_norm_key);
            upload_tensor(blk_name(il, "ple_norm_query.weight"), L.ple_norm_query);
            upload_tensor(blk_name(il, "ple_norm_conv.weight"),  L.ple_norm_conv);
            // kernel_ple_dilated_conv_add expects F16 weights; convert BF16/F32 cleanly on load!
            {
                const auto & cinfo = gguf_.require_tensor(blk_name(il, "ple_conv1d.weight"));
                const size_t total = (size_t)cinfo.ne[0] * cinfo.ne[1] * cinfo.ne[2] * cinfo.ne[3];
                if (cinfo.type == GgmlType::F16) {
                    upload_tensor(blk_name(il, "ple_conv1d.weight"), L.ple_conv1d);
                } else {
                    std::vector<uint16_t> h_f16(total);
                    if (cinfo.type == GgmlType::BF16) {
                        const auto * src = reinterpret_cast<const uint16_t *>(gguf_.tensor_data(cinfo));
                        for (size_t i = 0; i < total; ++i) h_f16[i] = f32_to_fp16_cpu(bf16_to_f32_cpu(src[i]));
                    } else if (cinfo.type == GgmlType::F32) {
                        const auto * src = reinterpret_cast<const float *>(gguf_.tensor_data(cinfo));
                        for (size_t i = 0; i < total; ++i) h_f16[i] = f32_to_fp16_cpu(src[i]);
                    } else {
                        throw std::runtime_error(std::string("Unsupported ple_conv1d.weight type: ") + ggml_type_info(cinfo.type).name);
                    }
                    L.ple_conv1d.alloc(total * sizeof(uint16_t));
                    HIP_CHECK(hipMemcpy(L.ple_conv1d.ptr, h_f16.data(), total * sizeof(uint16_t), hipMemcpyHostToDevice));
                }
            }
        }

        // Upload router gate weights as FP16 (saves 41 MiB VRAM and halves router memory bandwidth!)
        {
            const auto & rinfo = gguf_.require_tensor(blk_name(il, "ffn_gate_inp.weight"));
            const size_t total = (size_t)cfg.n_expert * cfg.n_embd;
            std::vector<uint16_t> h_f16(total);
            if (rinfo.type == GgmlType::F32) {
                const auto * src = reinterpret_cast<const float *>(gguf_.tensor_data(rinfo));
                for (size_t i = 0; i < total; ++i) h_f16[i] = f32_to_fp16_cpu(src[i]);
            } else if (rinfo.type == GgmlType::F16) {
                std::memcpy(h_f16.data(), gguf_.tensor_data(rinfo), total * sizeof(uint16_t));
            } else {
                const auto * src = reinterpret_cast<const uint8_t *>(gguf_.tensor_data(rinfo));
                const size_t rb = ggml_row_bytes(rinfo.type, cfg.n_embd);
                std::vector<float> tmp((size_t)cfg.n_embd);
                for (size_t e = 0; e < cfg.n_expert; ++e) {
                    dequant_row_cpu(rinfo.type, src + e * rb, tmp.data(), (int)cfg.n_embd);
                    for (size_t k = 0; k < cfg.n_embd; ++k) h_f16[e * cfg.n_embd + k] = f32_to_fp16_cpu(tmp[k]);
                }
            }
            L.ffn_gate_inp.alloc(total * sizeof(uint16_t));
            HIP_CHECK(hipMemcpy(L.ffn_gate_inp.ptr, h_f16.data(), total * sizeof(uint16_t), hipMemcpyHostToDevice));
        }
        upload_tensor(blk_name(il, "ffn_gate_inp_shexp.weight"), L.ffn_gate_inp_shexp);
        upload_tensor(blk_name(il, "ffn_gate_shexp.weight"),     L.ffn_gate_shexp, &L.shexp_gate_type);
        upload_tensor(blk_name(il, "ffn_up_shexp.weight"),       L.ffn_up_shexp);
        upload_tensor(blk_name(il, "ffn_down_shexp.weight"),     L.ffn_down_shexp, &L.shexp_down_type);
    }

    if (has_mtp) {
        const int il = n_trunk;
        upload_tensor(blk_name(il, "nextn.enorm.weight"),        mtp_w_.enorm);
        upload_tensor(blk_name(il, "nextn.hnorm.weight"),        mtp_w_.hnorm);
        upload_tensor(blk_name(il, "nextn.eh_proj.weight"),      mtp_w_.eh_proj,      &mtp_w_.eh_proj_type);
        upload_tensor(blk_name(il, "nextn.hc_head_norm.weight"), mtp_w_.hc_head_norm);
        upload_tensor(blk_name(il, "nextn.hc_head_down.weight"), mtp_w_.hc_head_down, &mtp_w_.hc_head_down_type);
        upload_tensor(blk_name(il, "nextn.hc_head_up.weight"),   mtp_w_.hc_head_up,   &mtp_w_.hc_head_up_type);
        // blk.40 MoE experts are speculative-draft-only (verified 100% losslessly by trunk!):
        // re-quantize Q5_K/Q6_K/Q8_0 -> Q4_0 in memory to reclaim 96 MiB VRAM + 2x faster blk.40 MoE!
        auto & Lm = layers_[il];
        Lm.moe_resident = true;
        auto upload_drafter_moe_q4_0 = [&](const std::string & name, DeviceBuffer & dst,
                                           GgmlType * out_type, int n_rows_total, int row_dim) {
            const auto & info = gguf_.require_tensor(name);
            if (info.type == GgmlType::Q5_K || info.type == GgmlType::Q6_K || info.type == GgmlType::Q8_0) {
                const auto * src = reinterpret_cast<const uint8_t *>(gguf_.tensor_data(info));
                const size_t src_rb = ggml_row_bytes(info.type, (uint64_t)row_dim);
                const size_t dst_nb = (size_t)(row_dim >> 5);
                std::vector<BlockQ4_0> qbuf((size_t)n_rows_total * dst_nb);
                const int n_threads = 8;
                std::vector<std::thread> threads;
                threads.reserve(n_threads);
                for (int tid = 0; tid < n_threads; ++tid) {
                    threads.emplace_back([&, tid]() {
                        const int r0 = (n_rows_total * tid) / n_threads;
                        const int r1 = (n_rows_total * (tid + 1)) / n_threads;
                        std::vector<float> tmp((size_t)row_dim);
                        for (int r = r0; r < r1; ++r) {
                            dequant_row_cpu(info.type, src + (size_t)r * src_rb, tmp.data(), row_dim);
                            quantize_row_q4_0_cpu(tmp.data(), qbuf.data() + (size_t)r * dst_nb, row_dim);
                        }
                    });
                }
                for (auto & th : threads) th.join();
                if (out_type) *out_type = GgmlType::Q4_0;
                dst.alloc(qbuf.size() * sizeof(BlockQ4_0));
                HIP_CHECK(hipMemcpy(dst.ptr, qbuf.data(), qbuf.size() * sizeof(BlockQ4_0), hipMemcpyHostToDevice));
            } else {
                upload_tensor(name, dst, out_type);
            }
        };
        const int n_exp_m = (int)cfg.n_expert;
        upload_drafter_moe_q4_0(blk_name(il, "ffn_gate_exps.weight"), Lm.ffn_gate_exps_gpu,
                                &Lm.moe_gate_type, n_exp_m * 512, (int)cfg.n_embd);
        upload_drafter_moe_q4_0(blk_name(il, "ffn_up_exps.weight"),   Lm.ffn_up_exps_gpu,
                                nullptr,           n_exp_m * 512, (int)cfg.n_embd);
        upload_drafter_moe_q4_0(blk_name(il, "ffn_down_exps.weight"), Lm.ffn_down_exps_gpu,
                                &Lm.moe_down_type, n_exp_m * (int)cfg.n_embd, 512);
    }

    // 4. Allocate Persistent States (GDN + PLE unified ring buffers for 0.00 ms O(1) rollback, QSA KV + Indexer)
    const int def_snaps = has_dflash2
        ? std::min(kMaxT - 1, std::max(1, dflash2_.config().block_size - 1))
        : (has_mtp ? 3 : 0);
    n_snaps_ = (opts_.max_draft_tokens > 0 && (has_dflash2 || has_mtp))
        ? std::min(def_snaps, opts_.max_draft_tokens)
        : def_snaps;
    n_state_slots_ = n_snaps_ + 1;
    cur_state_slot_ = 0;
    if (has_dflash2) {
        const size_t n_taps = dflash2_.config().target_layers.size();
        d_dflash_taps_.alloc((size_t)kPrefillT * n_taps * cfg.n_embd * sizeof(float));
        d_dflash_embd_.alloc((size_t)kMaxT * cfg.n_embd * sizeof(float));
        h_dflash_embd_pin_.alloc((size_t)kMaxT * cfg.n_embd * sizeof(float));
    }
    for (int il = 0; il < n_trunk; ++il) {
        if (layers_[il].is_recurrent) {
            gdn_states_[il].conv_ring.alloc((size_t)n_state_slots_ * 3 * 8192 * sizeof(float));
            gdn_states_[il].ssm_ring.alloc((size_t)n_state_slots_ * 32 * 128 * 128 * sizeof(uint16_t));
        }
    }
    d_ple_conv_ring_.alloc((size_t)n_state_slots_ * 9 * 8192 * sizeof(float));
    d_step_meta_.alloc((size_t)(2 + kMaxT) * sizeof(int32_t));
    d_pos0_mtp_.alloc(sizeof(int32_t));
    d_prefill_h_prev_.alloc(8192 * sizeof(float));

    const size_t kv_blk_sz = (opts_.kv_type == KvQuantType::Q4_0) ? sizeof(BlockQ4_0) : sizeof(BlockQ8_0);
    const size_t kv_layer_bytes = (size_t)2 * opts_.max_ctx * 8 * kv_blk_sz;
    const size_t pool_q_bytes   = (size_t)(opts_.max_ctx / 4) * 128 * sizeof(int8_t);
    const size_t pool_d_bytes   = (size_t)(opts_.max_ctx / 4) * sizeof(uint16_t);
    for (int il = 0; il < n_total_layers; ++il) {
        if (!layers_[il].is_recurrent) {
            qsa_caches_[il].k_cache.alloc(kv_layer_bytes);
            qsa_caches_[il].v_cache.alloc(kv_layer_bytes);
            qsa_caches_[il].k_raw_ring.alloc(16 * 128 * sizeof(uint16_t));
            qsa_caches_[il].k_pooled_q.alloc(pool_q_bytes);
            qsa_caches_[il].k_pooled_d.alloc(pool_d_bytes);
        }
    }

    // 5. Allocate Scratch Buffers (sized for kPrefillT=512 with zero-overhead aliasing, hipGraph-safe for T=1..4!)
    h_emb_pin_.alloc(kPrefillT * 2048 * sizeof(float));
    h_ple_pin_.alloc(kPrefillT * 2048 * sizeof(float));
    h_router_trace_coh_.alloc((size_t)40 * kMaxT * 8 * sizeof(int32_t));
    h_exp_slab_ptrs_pin_.alloc((size_t)40 * 256 * sizeof(const uint8_t *));
    d_exp_slab_ptrs_.alloc((size_t)40 * 256 * sizeof(const uint8_t *));
    dma_pending_ = false;
    last_cached_trace_T_ = 0;
    h_argmax_coh_.alloc(kMaxT * sizeof(int32_t));
    h_argmax_flag_coh_.alloc(sizeof(uint32_t));
    *h_argmax_flag_coh_.as<uint32_t>() = 0;
    argmax_poll_seq_ = 0;
    stream_idle_ = true;
    h_argmax_pin_.alloc(kMaxT * sizeof(int32_t));

    d_pool_a_.alloc((size_t)kPrefillT * 12288 * sizeof(float));
    d_pool_b_.alloc((size_t)kPrefillT * 8192  * sizeof(float));

    d_emb_.alloc(kPrefillT * 2048 * sizeof(float));
    d_ple_emb_.alloc(kPrefillT * 2048 * sizeof(float));
    d_res_hc_.alloc(kPrefillT * 8192 * sizeof(float));
    if (has_mtp) {
        d_h_nextn_.alloc(kPrefillT * 8192 * sizeof(float));
        d_h_mtp_a_.alloc(8192 * sizeof(float));
        d_h_mtp_b_.alloc(8192 * sizeof(float));
    }

    d_hc_xn_f32_.alloc(kPrefillT * 8192 * sizeof(float));
    d_hc_xn_q8_.alloc(kPrefillT * (8192 / 32) * sizeof(BlockQ8_1));
    d_hc_lo_inj_.alloc(kPrefillT * 260 * sizeof(float));
    d_hc_lo_q8_.alloc(kPrefillT * (256 / 32) * sizeof(BlockQ8_1));
    d_cur_f32_.alloc(kPrefillT * 2048 * sizeof(float));
    d_cur_q8_.alloc(kPrefillT * (2048 / 32) * sizeof(BlockQ8_1));
    d_branch_out_.alloc(kPrefillT * 2048 * sizeof(float));

    d_ba_.alloc(kPrefillT * 64 * sizeof(float));
    d_attn_out_q8_.alloc(kPrefillT * (4096 / 32) * sizeof(BlockQ8_1));

    d_k_in_.alloc(kPrefillT * 512 * sizeof(float));
    d_v_in_.alloc(kPrefillT * 512 * sizeof(float));
    d_idx_q_.alloc(kPrefillT * 512 * sizeof(float));
    d_idx_k_.alloc(kPrefillT * 128 * sizeof(float));
    d_idx_scores_.alloc((size_t)kIdxBatch * ((opts_.max_ctx / 4) + 64) * sizeof(uint16_t));
    d_idx_sel_.alloc(kPrefillT * 512 * sizeof(int32_t));

    d_router_logits_.alloc(kPrefillT * 256 * sizeof(float));
    d_router_ids_.alloc(kPrefillT * 8 * sizeof(int32_t));
    d_router_ews_.alloc(kPrefillT * 8 * sizeof(float));
    d_shexp_mid_f32_.alloc(kMaxT * 512 * sizeof(float));
    d_shexp_mid_q8_.alloc(kPrefillT * (512 / 32) * sizeof(BlockQ8_1));
    d_shexp_out_.alloc(kPrefillT * 2048 * sizeof(float));
    d_shexp_scale_.alloc(kMaxT * sizeof(float));
    d_moe_act_q8_.alloc(kPrefillT * 8 * (512 / 32) * sizeof(BlockQ8_1));
    d_exp_counts_.alloc(256 * sizeof(int32_t));
    d_exp_offsets_.alloc(256 * sizeof(int32_t));
    d_grouped_slots_.alloc(kPrefillT * 8 * sizeof(int32_t));

    logits_max_rows_ = has_dflash2 ? kMaxT : 4;
    d_logits_.alloc((size_t)logits_max_rows_ * cfg.n_vocab * sizeof(float));
    d_argmax_id_.alloc(kMaxT * sizeof(int32_t));
    d_max_val_.alloc(kMaxT * sizeof(float));
    d_cands_.alloc((size_t)kMaxT * kMaxCands * sizeof(LogitCandidate));
    d_cand_cnts_.alloc(kMaxT * sizeof(uint32_t));
    h_max_val_pin_.alloc(kMaxT * sizeof(float));
    h_cands_pin_.alloc((size_t)kMaxT * kMaxCands * sizeof(LogitCandidate));
    h_cand_cnts_pin_.alloc(kMaxT * sizeof(uint32_t));

    // 6. Query live VramGuard remaining budget for Trunk MoE Experts + GPU MoE LRU Cache!
    //    Compute exact per-layer MoE sizes first so mixed-quant GGUFs (e.g. UD-IQ3_XXS/UD-Q3_K_XL)
    //    fit 40/40 resident automatically when VRAM allows!
    const int n_exp = (int)cfg.n_expert;
    std::vector<size_t> cum_moe_bytes((size_t)n_trunk + 1, 0);
    for (int il = 0; il < n_trunk; ++il) {
        auto & L = layers_[il];
        const auto & tg = gguf_.require_tensor(blk_name(il, "ffn_gate_exps.weight"));
        const auto & tu = gguf_.require_tensor(blk_name(il, "ffn_up_exps.weight"));
        const auto & td = gguf_.require_tensor(blk_name(il, "ffn_down_exps.weight"));
        L.moe_gate_type   = tg.type;
        L.moe_down_type   = td.type;
        L.gate_exp_bytes  = tg.nbytes / (size_t)n_exp;
        L.up_exp_bytes    = tu.nbytes / (size_t)n_exp;
        L.down_exp_bytes  = td.nbytes / (size_t)n_exp;
        L.slab_exp_bytes  = L.gate_exp_bytes + L.up_exp_bytes + L.down_exp_bytes;
        L.moe_layer_bytes = tg.nbytes + tu.nbytes + td.nbytes;
        cum_moe_bytes[il + 1] = cum_moe_bytes[il] + L.moe_layer_bytes;
    }

    const size_t rem_bytes = VramGuard::safe_budget_bytes(opts_.vram_margin_mib, 0);
    const size_t rem_mib   = rem_bytes >> 20;
    const size_t total_moe_mib = (cum_moe_bytes[n_trunk] + (1ULL << 20) - 1) >> 20;

    int n_res = 0;
    if (opts_.force_resident_moe >= 0) {
        n_res = std::min(n_trunk, opts_.force_resident_moe);
    } else if (rem_mib >= total_moe_mib) {
        n_res = n_trunk;
    } else {
        // Principled single-graph zero-copy cache sizing: reserve >= max(2000, 205 MiB/cached-layer)
        // (~128-140 cache slots/layer -> 98.0-98.8% hit rate with 0.00 ms overlapped DMA wait AND fast PP!
        // Auto-selects 25/40 res @ 64K (2057 slots, 1345 t/s PP) and 20/40 res @ 256K (2562 slots, 1203 t/s PP),
        // while still fitting 40/40 resident on 3-bit quants like UD-IQ3_XXS / UD-IQ3_S!)
        n_res = 0;
        for (int cand = n_trunk - 1; cand >= 0; --cand) {
            const size_t res_need   = (cum_moe_bytes[cand] + (1ULL << 20) - 1) >> 20;
            const size_t avg_cached_mib = (cand < n_trunk)
                ? (((cum_moe_bytes[n_trunk] - cum_moe_bytes[cand]) / (size_t)(n_trunk - cand)) >> 20)
                : 0;
            const size_t per_cached_cache = std::max<size_t>(140, (avg_cached_mib * 205 + 208) / 416);
            const size_t min_cache_mib    = std::max<size_t>(1600, (avg_cached_mib * 2000 + 208) / 416);
            const size_t cache_need = std::max<size_t>(min_cache_mib, (size_t)(n_trunk - cand) * per_cached_cache);
            if (rem_mib >= res_need + cache_need) {
                n_res = cand;
                break;
            }
        }
    }

    size_t max_cached_slab_bytes = 0;
    for (int il = 0; il < n_trunk; ++il) {
        auto & L = layers_[il];
        if (il < n_res) {
            L.moe_resident = true;
            const auto & tg = gguf_.require_tensor(blk_name(il, "ffn_gate_exps.weight"));
            const auto & tu = gguf_.require_tensor(blk_name(il, "ffn_up_exps.weight"));
            const auto & td = gguf_.require_tensor(blk_name(il, "ffn_down_exps.weight"));
            L.moe_gate_type = tg.type;
            L.moe_down_type = td.type;
            // Pack each resident expert contiguously [gate | up | down] in VRAM (0 extra VRAM!):
            // eliminates 140 MiB gate/up L2 set aliasing & cuts GPU TLB misses 3x -> ~7-8 us/layer faster!
            L.ffn_exps_slab_gpu.alloc((size_t)n_exp * L.slab_exp_bytes);
            auto * dst_gpu = L.ffn_exps_slab_gpu.as<uint8_t>();
            HIP_CHECK(hipMemcpy2D(dst_gpu, L.slab_exp_bytes,
                                  gguf_.tensor_data(tg), L.gate_exp_bytes,
                                  L.gate_exp_bytes, (size_t)n_exp, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy2D(dst_gpu + L.gate_exp_bytes, L.slab_exp_bytes,
                                  gguf_.tensor_data(tu), L.up_exp_bytes,
                                  L.up_exp_bytes, (size_t)n_exp, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy2D(dst_gpu + L.gate_exp_bytes + L.up_exp_bytes, L.slab_exp_bytes,
                                  gguf_.tensor_data(td), L.down_exp_bytes,
                                  L.down_exp_bytes, (size_t)n_exp, hipMemcpyHostToDevice));
        } else {
            L.moe_resident = false;
            const auto & tg = gguf_.require_tensor(blk_name(il, "ffn_gate_exps.weight"));
            const auto & tu = gguf_.require_tensor(blk_name(il, "ffn_up_exps.weight"));
            const auto & td = gguf_.require_tensor(blk_name(il, "ffn_down_exps.weight"));
            const size_t g_eb   = L.gate_exp_bytes;
            const size_t u_eb   = L.up_exp_bytes;
            const size_t d_eb   = L.down_exp_bytes;
            const size_t slab_b = L.slab_exp_bytes;
            max_cached_slab_bytes = std::max(max_cached_slab_bytes, slab_b);
            L.ffn_exps_slab_host.alloc((size_t)n_exp * slab_b);
            const auto * src_g = reinterpret_cast<const uint8_t *>(gguf_.tensor_data(tg));
            const auto * src_u = reinterpret_cast<const uint8_t *>(gguf_.tensor_data(tu));
            const auto * src_d = reinterpret_cast<const uint8_t *>(gguf_.tensor_data(td));
            auto * dst = L.ffn_exps_slab_host.as<uint8_t>();
            for (int e = 0; e < n_exp; ++e) {
                uint8_t * slot = dst + (size_t)e * slab_b;
                std::memcpy(slot,               src_g + (size_t)e * g_eb, g_eb);
                std::memcpy(slot + g_eb,        src_u + (size_t)e * u_eb, u_eb);
                std::memcpy(slot + g_eb + u_eb, src_d + (size_t)e * d_eb, d_eb);
            }
        }
    }

    // Allocate GPU MoE Cache using remaining safe VRAM + populate 80 KiB VRAM slab pointer table!
    int cache_slots = 0;
    if (n_res < n_trunk) {
        const size_t post_rem = VramGuard::safe_budget_bytes(opts_.vram_margin_mib, 0);
        const size_t slot_bytes = (max_cached_slab_bytes + 255ULL) & ~255ULL;
        const int max_needed_slots = (n_trunk - n_res) * n_exp;
        cache_slots = std::min(max_needed_slots, (int)(post_rem / slot_bytes));
        cache_slots = std::max(cache_slots, 64); // minimum 64 slots for T=8*8
        moe_cache_.init(cache_slots, max_cached_slab_bytes);
    }

    stats_.n_resident_moe_layers = n_res;
    stats_.n_cached_moe_layers   = n_trunk - n_res;
    stats_.moe_cache_slots       = cache_slots;
    init_exp_slab_ptr_table();

    // Free ~22 GiB dead Shard 0 weight pages from OS page cache, then pre-fault token_embd + Shard 2 PLE!
    gguf_.finalize_post_load_page_cache();

    reset_kv_and_state();

    const auto vs = VramGuard::query(0);
    stats_.sysfs_vram_used_mib   = vs.sysfs_used_mib;
    stats_.vram_allocated_mib    = vs.total_mib - vs.hip_free_mib;

    char ic_buf[32];
    if (has_mtp && opts_.use_ic_draft_head) {
        std::snprintf(ic_buf, sizeof(ic_buf), "%dK-smart", draft_vocab_active_ / 1024);
    } else {
        std::snprintf(ic_buf, sizeof(ic_buf), "248K");
    }
    const double cache_mib = (double)cache_slots * (double)moe_cache_.slab_bytes / (1024.0 * 1024.0);
    std::printf(
        "[Qwen4Engine] Loaded: ctx=%d kv=%s draft=%s ic_head=%s | moe_q=%s/%s | resident_moe=%d/%d cached_moe=%d (cache=%d slots = %.0f MiB) | sysfs_vram=%zu/%zu MiB\n",
        opts_.max_ctx,
        opts_.kv_type == KvQuantType::Q4_0 ? "Q4_0" : "Q8_0",
        has_dflash2 ? "DFlash2" : (has_mtp ? "MTP" : "OFF"),
        ic_buf,
        ggml_type_info(layers_[0].moe_gate_type).name,
        ggml_type_info(layers_[0].moe_down_type).name,
        n_res, n_trunk, n_trunk - n_res, cache_slots,
        cache_mib,
        vs.sysfs_used_mib, vs.total_mib);
}

void Qwen4Engine::reset_kv_and_state() {
    wait_pending_dma_on_stream();
    pos_ = 0;
    mtp_pos_ = 0;
    cur_state_slot_ = 0;
    last_cached_trace_T_ = 0;
    token_history_.clear();
    stats_.moe_cache_hits = 0;
    stats_.moe_cache_misses = 0;

    for (auto & s : gdn_states_) {
        if (s.conv_ring.ptr) HIP_CHECK(hipMemsetAsync(s.conv_ring.ptr, 0, 3 * 8192 * sizeof(float), stream_));
        if (s.ssm_ring.ptr)  HIP_CHECK(hipMemsetAsync(s.ssm_ring.ptr,  0, (size_t)32 * 128 * 128 * sizeof(uint16_t), stream_));
    }
    if (d_ple_conv_ring_.ptr) {
        HIP_CHECK(hipMemsetAsync(d_ple_conv_ring_.ptr, 0, 9 * 8192 * sizeof(float), stream_));
    }
    for (auto & q : qsa_caches_) {
        if (q.k_raw_ring.ptr) HIP_CHECK(hipMemsetAsync(q.k_raw_ring.ptr, 0, q.k_raw_ring.bytes, stream_));
    }
    if (dflash2_.is_loaded()) dflash2_.reset(stream_);
    HIP_CHECK(hipStreamSynchronize(stream_));
    stream_idle_ = true;
}

void Qwen4Engine::set_synthetic_context_len(int ctx_len) {
    if (ctx_len < 0 || ctx_len >= opts_.max_ctx - 1024) {
        throw std::runtime_error("set_synthetic_context_len out of range");
    }
    // Zero-init KV and pooled keys up to ctx_len so QSA indexer & sparse FA scan full ctx_len!
    for (auto & q : qsa_caches_) {
        if (q.k_cache.ptr)    HIP_CHECK(hipMemsetAsync(q.k_cache.ptr,    0, q.k_cache.bytes,    stream_));
        if (q.v_cache.ptr)    HIP_CHECK(hipMemsetAsync(q.v_cache.ptr,    0, q.v_cache.bytes,    stream_));
        if (q.k_pooled_q.ptr) HIP_CHECK(hipMemsetAsync(q.k_pooled_q.ptr, 0, q.k_pooled_q.bytes, stream_));
        if (q.k_pooled_d.ptr) HIP_CHECK(hipMemsetAsync(q.k_pooled_d.ptr, 0, q.k_pooled_d.bytes, stream_));
    }
    HIP_CHECK(hipStreamSynchronize(stream_));
    pos_ = ctx_len;
    mtp_pos_ = ctx_len;
    if (dflash2_.is_loaded()) dflash2_.set_kv_len(ctx_len);
    token_history_.assign(ctx_len, (int32_t)gguf_.ple().eos_token_id);
}

void Qwen4Engine::restore_recurrent_snapshot(int snap_idx) {
    // TRUE ZERO-COPY O(1) ring-slot rollback: 0 bytes copied, 0 HIP calls, 0.000 ms!
    if (snap_idx >= 0 && snap_idx < kMaxT) {
        cur_state_slot_ = last_out_slots_[snap_idx];
    }
}

void Qwen4Engine::poll_argmax_ready(int count) {
    const uint32_t target = argmax_poll_seq_ + (uint32_t)count;
    const volatile uint32_t * flag_ptr = h_argmax_flag_coh_.as<const volatile uint32_t>();
    uint64_t spins = 0;
    while ((int32_t)(__atomic_load_n(flag_ptr, __ATOMIC_ACQUIRE) - target) < 0) {
        __builtin_ia32_pause();
        if (++spins == 500000000ULL) {
            HIP_CHECK(hipStreamSynchronize(stream_));
            break;
        }
    }
    argmax_poll_seq_ = target;
    stream_idle_ = true;
}

// ============================================================================
// CPU Embedding & PLE N-Gram Hash Gather (Zero VRAM!)
// ============================================================================

void Qwen4Engine::gather_token_embd_cpu(const int32_t * tokens, int T, float * dst) {
    const int H = (int)gguf_.config().n_embd; // 2048
    const auto * base = reinterpret_cast<const uint8_t *>(h_tok_embd_);
    for (int t = 0; t < T; ++t) {
        const int32_t tok = tokens[t];
        dequant_row_cpu(tok_embd_type_, base + (size_t)tok * tok_row_bytes_, dst + (size_t)t * H, H);
    }
}

void Qwen4Engine::gather_ple_embd_cpu(const int32_t * tokens, int T, int pos0, float * dst) {
    if (!h_ple_embd_) return;
    const auto & ple = gguf_.ple();
    const int n_gram   = (int)ple.ngram_size;       // 3
    const int n_heads  = (int)ple.n_heads;          // 16
    const int per_gram = (int)ple.heads_per_ngram;  // 8
    const int head_dim = (int)ple.head_dim;         // 128
    const int64_t eos  = (int64_t)ple.eos_token_id; // 248044
    const auto * ple_base = reinterpret_cast<const uint8_t *>(h_ple_embd_);

    for (int i = 0; i < T; ++i) {
        int64_t ctx[8];
        ctx[0] = tokens[i];
        bool cut = false;
        for (int s = 1; s < n_gram; ++s) {
            int64_t pred = -1;
            if (!cut) {
                if (i - s >= 0) {
                    pred = tokens[i - s];
                } else {
                    const int hist_idx = pos0 + i - s;
                    if (hist_idx >= 0 && hist_idx < (int)token_history_.size()) {
                        pred = token_history_[hist_idx];
                    }
                }
            }
            cut = cut || pred < 0 || pred == eos;
            ctx[s] = cut ? eos : pred;
        }

        float * out_tok = dst + (size_t)i * (n_heads * head_dim);
        for (int n = 2; n <= n_gram; ++n) {
            uint64_t mixed = (uint64_t)ctx[0] * ple.layer_multipliers[0];
            for (int j = 1; j < n; ++j) {
                mixed ^= (uint64_t)ctx[j] * ple.layer_multipliers[j];
            }
            const int base = (n - 2) * per_gram;
            for (int g = 0; g < per_gram; ++g) {
                const int h_i = base + g;
                const uint32_t row = (uint32_t)(mixed % ple.head_vocab_sizes[h_i] + ple.head_offsets[h_i]);
                dequant_row_cpu(ple_embd_type_, ple_base + (size_t)row * ple_head_bytes_,
                                out_tok + h_i * head_dim, head_dim);
            }
        }
    }
}

// ============================================================================
// Forward Building Blocks
// ============================================================================

void Qwen4Engine::run_hc_mix(
    const float * d_res_hc,
    const DeviceBuffer & w_norm, const DeviceBuffer & w_down, GgmlType down_type,
    const DeviceBuffer & w_up, GgmlType up_type,
    bool has_inject, int T, bool skip_norm)
{
    const auto & cfg = gguf_.config();
    const int H  = (int)cfg.n_embd;      // 2048
    const int C  = (int)cfg.hc_count;    // 4
    const int HC = H * C;                // 8192
    const int LR = (int)cfg.hc_lowrank;  // 256
    const int M_down = has_inject ? (LR + C) : LR;

    // 1. Grouped RMSNorm over 4 streams -> xn_f32 [T, 8192] & xn_q8 [T, 256]
    //    Skipped when fused into the preceding hc_post_combine_rmsnorm_q8_1!
    if (!skip_norm) {
        launch_rmsnorm_q8_1(d_res_hc, w_norm.as<float>(),
                            d_hc_xn_f32_.as<float>(), d_hc_xn_q8_.as<BlockQ8_1>(),
                            H, C, T, cfg.rms_norm_eps, H, stream_);
    }

    // 2. lo_inject = (W_down @ xn_q8) * (1 / 4)
    launch_gemv_auto(down_type, w_down.ptr, d_hc_xn_q8_.as<BlockQ8_1>(),
                     d_hc_lo_inj_.as<float>(), M_down, HC, T, 0.25f, stream_);

    // 3+4. FUSED HC-Up (Q6_K shortk256 + SiLU) + HC-Pre-Gated -> (d_cur_f32_, d_cur_q8_)!
    //      At T=1 (single-token decode & blk.40 MTP steps): eliminates 80 launches + ptr_hc_gate R+W.
    //      At T>=2: shortk256<T> reads W_up (1.72 MiB) once across all T tokens (-0.23 ms vs Grid(64,T)).
    if (up_type == GgmlType::Q6_K && T == 1) {
        launch_hc_up_q6_k_pre_gated(w_up.as<BlockQ6_K>(), d_hc_lo_inj_.as<float>(),
                                    d_hc_xn_f32_.as<float>(), d_cur_f32_.as<float>(),
                                    d_cur_q8_.as<BlockQ8_1>(), H, C, T, M_down, stream_);
        return;
    }

    // Fallback for prefill (T > 8) or non-Q6_K hc_up (e.g. output_hc / blk.40)
    if (up_type == GgmlType::Q6_K) {
        launch_gemv_q6_k_shortk256(w_up.as<BlockQ6_K>(), d_hc_lo_inj_.as<float>(),
                                   ptr_hc_gate(), HC, T, M_down, true, stream_);
    } else {
        launch_quantize_q8_1(d_hc_lo_inj_.as<float>(), d_hc_lo_q8_.as<BlockQ8_1>(),
                             LR, T, stream_, M_down, true);
        launch_gemv_auto(up_type, w_up.ptr, d_hc_lo_q8_.as<BlockQ8_1>(),
                         ptr_hc_gate(), HC, LR, T, 1.0f, stream_);
    }
    launch_hc_pre_gated(d_hc_xn_f32_.as<float>(), ptr_hc_gate(),
                        d_cur_f32_.as<float>(), d_cur_q8_.as<BlockQ8_1>(),
                        H, C, T, stream_);
}

void Qwen4Engine::init_exp_slab_ptr_table() {
    const int n_trunk = (int)gguf_.config().n_layer_main();
    const int n_exp   = (int)gguf_.config().n_expert;
    auto ** h_table = h_exp_slab_ptrs_pin_.as<const uint8_t *>();
    std::memset(h_table, 0, (size_t)40 * 256 * sizeof(const uint8_t *));
    for (int il = 0; il < n_trunk; ++il) {
        const auto & L = layers_[il];
        if (L.moe_resident && L.ffn_exps_slab_gpu.ptr) {
            const auto * dev_base = L.ffn_exps_slab_gpu.as<uint8_t>();
            for (int e = 0; e < n_exp; ++e) {
                h_table[(size_t)il * 256 + e] = dev_base + (size_t)e * L.slab_exp_bytes;
            }
        } else if (!L.moe_resident && L.ffn_exps_slab_host.dev_ptr) {
            const auto * dev_base = L.ffn_exps_slab_host.dev_as<uint8_t>();
            for (int e = 0; e < n_exp; ++e) {
                h_table[(size_t)il * 256 + e] = dev_base + (size_t)e * L.slab_exp_bytes;
            }
        }
    }
    HIP_CHECK(hipMemcpy(d_exp_slab_ptrs_.ptr, h_table,
                        (size_t)40 * 256 * sizeof(const uint8_t *), hipMemcpyHostToDevice));
}

void Qwen4Engine::wait_pending_dma_on_stream() {
    if (!dma_pending_) return;
    HIP_CHECK(hipStreamWaitEvent(stream_, ev_dma_, 0));
    dma_pending_ = false;
}

void Qwen4Engine::promote_cached_experts_async(int max_promotes) {
    const int T = last_cached_trace_T_;
    last_cached_trace_T_ = 0;
    const int n_trunk = (int)gguf_.config().n_layer_main();
    const int n_res   = stats_.n_resident_moe_layers;
    if (T <= 0 || n_res >= n_trunk || moe_cache_.n_slots <= 0) return;

    if (dma_pending_) {
        HIP_CHECK(hipEventSynchronize(ev_dma_));
        dma_pending_ = false;
    }

    const int n_used = (int)gguf_.config().n_expert_used;
    const int total_slots = T * n_used;
    auto ** h_table = h_exp_slab_ptrs_pin_.as<const uint8_t *>();
    auto * cache_slab_base = moe_cache_.d_slab_pool.as<uint8_t>();
    const size_t pool_slot_b = moe_cache_.slab_bytes;

    struct MissItem { int il; int exp_id; uint8_t prio; };
    MissItem misses[40 * kMaxT * 8];
    int n_misses = 0;

    // Pass 1: Touch ALL hits first so hot experts from this step can NEVER be evicted by misses!
    for (int il = n_res; il < n_trunk; ++il) {
        const int32_t * ids = h_router_trace_coh_.as<const int32_t>() + (size_t)il * kMaxT * 8;
        for (int s = 0; s < total_slots; ++s) {
            const int e = ids[s];
            if (e < 0 || e >= 256) continue;
            if (moe_cache_.is_cached(il, e)) {
                moe_cache_.touch_hit(il, e);
                stats_.moe_cache_hits++;
                if (profile_enabled_) prof_.layer_hits[il]++;
            } else {
                stats_.moe_cache_misses++;
                if (profile_enabled_) prof_.layer_misses[il]++;
                bool dup = false;
                for (int k = n_misses - 1; k >= 0 && misses[k].il == il; --k) {
                    if (misses[k].exp_id == e) { dup = true; break; }
                }
                if (!dup) {
                    if (moe_cache_.miss_seen[il][e] < 255) moe_cache_.miss_seen[il][e]++;
                    misses[n_misses++] = {il, e, moe_cache_.miss_seen[il][e]};
                }
            }
        }
    }

    if (n_misses == 0 || max_promotes <= 0) return;

    // Pass 2: Immediate 1-hit background LRU promotion on dma_stream_!
    // Because Graph A (blk.0..n_res-1, ~5-7 ms) runs concurrently with dma_stream_ before ev_dma_ is waited on,
    // up to 48 slabs (~2.7 ms) transfer with 0.00 ms stall for BOTH T=1 and MTP-2!
    const int eff_max_promotes = (n_res >= 12) ? std::max(max_promotes, 48) : std::min(max_promotes, 16);
    int promoted = 0;
    auto try_promote = [&](const MissItem & m) {
        if (promoted >= eff_max_promotes) return;
        int ev_il = -1, ev_exp = -1;
        const int cslot = moe_cache_.allocate_or_evict(m.il, m.exp_id, ev_il, ev_exp);
        if (ev_il >= 0 && ev_exp >= 0) {
            const auto & Le = layers_[ev_il];
            h_table[(size_t)ev_il * 256 + ev_exp] =
                Le.ffn_exps_slab_host.dev_as<uint8_t>() + (size_t)ev_exp * Le.slab_exp_bytes;
        }
        const auto & L = layers_[m.il];
        uint8_t * dst_slab = cache_slab_base + (size_t)cslot * pool_slot_b;
        const uint8_t * src_slab = L.ffn_exps_slab_host.as<uint8_t>() + (size_t)m.exp_id * L.slab_exp_bytes;
        HIP_CHECK(hipMemcpyAsync(dst_slab, src_slab, L.slab_exp_bytes, hipMemcpyHostToDevice, dma_stream_));
        h_table[(size_t)m.il * 256 + m.exp_id] = dst_slab;
        moe_cache_.miss_seen[m.il][m.exp_id] = 0;
        promoted++;
    };

    // Promote multi-hit misses first, then 1-hit misses!
    for (int i = 0; i < n_misses && promoted < eff_max_promotes; ++i) {
        if (misses[i].prio >= 2) try_promote(misses[i]);
    }
    for (int i = 0; i < n_misses && promoted < eff_max_promotes; ++i) {
        if (misses[i].prio == 1) try_promote(misses[i]);
    }

    if (promoted > 0) {
        const size_t off_ptrs = (size_t)n_res * 256;
        const size_t cnt_ptrs = (size_t)(n_trunk - n_res) * 256;
        HIP_CHECK(hipMemcpyAsync(
            d_exp_slab_ptrs_.as<const uint8_t *>() + off_ptrs,
            h_table + off_ptrs,
            cnt_ptrs * sizeof(const uint8_t *),
            hipMemcpyHostToDevice, dma_stream_));
        HIP_CHECK(hipEventRecord(ev_dma_, dma_stream_));
        dma_pending_ = true;
    }
}

void Qwen4Engine::prefetch_moe_layer_async(int il, int buf_idx) {
    const auto & L = layers_[il];
    const size_t slot_off    = (size_t)buf_idx * 256;
    const size_t layer_bytes = (size_t)256 * L.slab_exp_bytes;

    // Single contiguous PCIe DMA for all 256 experts (gate+up+down)!
    HIP_CHECK(hipMemcpyAsync(
        moe_cache_.d_slab_pool.as<uint8_t>() + slot_off * moe_cache_.slab_bytes,
        L.ffn_exps_slab_host.ptr, layer_bytes, hipMemcpyHostToDevice, dma_stream_));
    HIP_CHECK(hipEventRecord(ev_prefill_dma_[buf_idx], dma_stream_));
}

void Qwen4Engine::run_layer_pre_router(int il, int pos0, int T, const int32_t * d_pos0, bool save_snaps,
                                       bool record_router_trace, bool attn_norm_fused) {
    const auto & cfg = gguf_.config();
    const auto & L   = layers_[il];
    const int H = (int)cfg.n_embd;      // 2048
    const int C = (int)cfg.hc_count;    // 4
    const int LR = (int)cfg.hc_lowrank; // 256
    const int top_k_blocks = (int)(cfg.idx_top_k / 4); // 512

    // -1. DFlash2 Target Hidden-State Tap Capture (exact match to qwen4exp.cpp::hc_stream_mean(res_hc)!)
    if (dflash2_.is_loaded() && il < 40 && tap_slot_for_layer_[il] >= 0) {
        launch_hc_stream_mean(d_res_hc_.as<float>(), d_dflash_taps_.as<float>(),
                              T, H, (int)dflash2_.config().target_layers.size(),
                              tap_slot_for_layer_[il], stream_);
    }

    // 0. Layer-1 PLE N-gram Engram injection (BEFORE hc_attn_mix!)
    const int32_t * d_slots = (T <= kMaxT) ? (d_step_meta_.as<int32_t>() + 1) : nullptr;
    if (L.is_ple) {
        if (L.ple_key_type != GgmlType::BF16 || L.ple_val_type != GgmlType::BF16) {
            launch_quantize_q8_1(d_ple_emb_.as<float>(), d_cur_q8_.as<BlockQ8_1>(), H, T, stream_);
        }
        launch_gemv_f32_or_q8(L.ple_key_type, L.ple_key.ptr, d_ple_emb_.as<float>(), d_cur_q8_.as<BlockQ8_1>(),
                              ptr_ple_key(), 8192, H, T, 1.0f, stream_);
        launch_gemv_f32_or_q8(L.ple_val_type, L.ple_value.ptr, d_ple_emb_.as<float>(), d_cur_q8_.as<BlockQ8_1>(),
                              ptr_ple_val(), H, H, T, 1.0f, stream_);
        float * ple_ptr = d_slots
            ? d_ple_conv_ring_.as<float>()
            : (d_ple_conv_ring_.as<float>() + (size_t)cur_state_slot_ * 9 * 8192);
        launch_ple_inject(ptr_ple_key(), ptr_ple_val(),
                          L.ple_norm_key.as<float>(), L.ple_norm_query.as<float>(), L.ple_norm_conv.as<float>(),
                          L.ple_conv1d.as<uint16_t>(), ple_ptr, d_res_hc_.as<float>(),
                          T, cfg.rms_norm_eps, stream_, nullptr, d_slots,
                          d_pool_b_.as<float>(), d_hc_xn_f32_.as<float>());
    }

    // 1. Attention HC Pre-Mix (skips RMSNorm when fused into previous layer's FFN post-combine!)
    run_hc_mix(d_res_hc_.as<float>(),
               L.hc_attn_norm, L.hc_attn_down_inject, L.hc_attn_down_type,
               L.hc_attn_up, L.hc_attn_up_type, true, T, attn_norm_fused);

    // 2. Token Mixer: GDN (30 layers) or QSA + Lightning Indexer (10 trunk + blk.40)
    if (L.is_recurrent) {
        launch_gemv_auto(L.attn_qkv_type, L.attn_qkv_gate.ptr, d_cur_q8_.as<BlockQ8_1>(),
                         ptr_qkvz(), 12288, H, T, 1.0f, stream_);
        launch_gemv_auto(L.ssm_ba_type, L.ssm_beta_alpha.ptr, d_cur_q8_.as<BlockQ8_1>(),
                         d_ba_.as<float>(), 64, H, T, 1.0f, stream_);
        float * conv_ptr = d_slots
            ? gdn_states_[il].conv_ring.as<float>()
            : (gdn_states_[il].conv_ring.as<float>() + (size_t)cur_state_slot_ * 3 * 8192);
        uint16_t * ssm_ptr = d_slots
            ? gdn_states_[il].ssm_ring.as<uint16_t>()
            : (gdn_states_[il].ssm_ring.as<uint16_t>() + (size_t)cur_state_slot_ * 32 * 128 * 128);
        launch_gdn_conv1d_silu_l2(ptr_qkvz(), conv_ptr,
                                  L.ssm_conv1d.as<float>(), ptr_qkv_conv(), T, cfg.rms_norm_eps, stream_,
                                  nullptr, d_slots);
        launch_gdn_delta_step_norm_gate_bf16(ptr_qkv_conv(), ptr_qkvz(), d_ba_.as<float>(),
                                             L.ssm_dt.as<float>(), L.ssm_a.as<float>(), L.ssm_norm.as<float>(),
                                             ssm_ptr, d_attn_out_q8_.as<BlockQ8_1>(),
                                             T, cfg.rms_norm_eps, stream_, d_slots, d_hc_xn_f32_.as<float>());
        launch_gemv_auto(L.ssm_out_type, L.ssm_out.ptr, d_attn_out_q8_.as<BlockQ8_1>(),
                         d_branch_out_.as<float>(), H, 4096, T, 1.0f, stream_);
    } else {
        auto & qc = qsa_caches_[il];
        launch_gemv_f32_or_q8(L.idx_k_type, L.idx_k_proj.ptr, d_cur_f32_.as<float>(), d_cur_q8_.as<BlockQ8_1>(),
                              d_idx_k_.as<float>(), 128, H, T, 1.0f, stream_);
        launch_gemv_f32_or_q8(L.idx_q_type, L.idx_q_proj.ptr, d_cur_f32_.as<float>(), d_cur_q8_.as<BlockQ8_1>(),
                              d_idx_q_.as<float>(), 512, H, T, 1.0f, stream_);
        if (T <= kIdxBatch) {
            launch_qsa_indexer_update_and_select(
                d_idx_k_.as<float>(), d_idx_q_.as<float>(),
                L.idx_k_norm.as<float>(), L.idx_q_norm.as<float>(),
                qc.k_raw_ring.as<uint16_t>(), qc.k_pooled_q.as<int8_t>(), qc.k_pooled_d.as<uint16_t>(),
                d_idx_scores_.as<float>(), d_idx_sel_.as<int32_t>(),
                pos0, T, top_k_blocks, cfg.rope_freq_base, cfg.rms_norm_eps, stream_,
                d_pos0, d_pos0 ? opts_.max_ctx : 0);
        } else {
            for (int sub = 0; sub < T; sub += kIdxBatch) {
                const int st = std::min(kIdxBatch, T - sub);
                launch_qsa_indexer_update_and_select(
                    d_idx_k_.as<float>() + (size_t)sub * 128,
                    d_idx_q_.as<float>() + (size_t)sub * 512,
                    L.idx_k_norm.as<float>(), L.idx_q_norm.as<float>(),
                    qc.k_raw_ring.as<uint16_t>(), qc.k_pooled_q.as<int8_t>(), qc.k_pooled_d.as<uint16_t>(),
                    d_idx_scores_.as<float>(),
                    d_idx_sel_.as<int32_t>() + (size_t)sub * top_k_blocks,
                    pos0 + sub, st, top_k_blocks, cfg.rope_freq_base, cfg.rms_norm_eps, stream_,
                    nullptr, 0);
            }
        }

        launch_gemv_auto(L.attn_q_type, L.attn_q.ptr, d_cur_q8_.as<BlockQ8_1>(), ptr_q_full(), 8192, H, T, 1.0f, stream_);
        launch_gemv_auto(L.attn_k_type, L.attn_k.ptr, d_cur_q8_.as<BlockQ8_1>(), d_k_in_.as<float>(),   512,  H, T, 1.0f, stream_);
        launch_gemv_auto(L.attn_v_type, L.attn_v.ptr, d_cur_q8_.as<BlockQ8_1>(), d_v_in_.as<float>(),   512,  H, T, 1.0f, stream_);

        launch_qsa_qkv_prep_store(
            ptr_q_full(), d_k_in_.as<float>(), d_v_in_.as<float>(),
            L.attn_q_norm.as<float>(), L.attn_k_norm.as<float>(),
            ptr_q_rot(), ptr_q_gate(),
            qc.k_cache.ptr, qc.v_cache.ptr, opts_.kv_type,
            pos0, T, opts_.max_ctx, cfg.rope_freq_base, cfg.rms_norm_eps, stream_, d_pos0);

        launch_qsa_sparse_flash_attn_gate_q8(
            ptr_q_rot(), ptr_q_gate(),
            qc.k_cache.ptr, qc.v_cache.ptr, opts_.kv_type,
            d_idx_sel_.as<int32_t>(), d_attn_out_q8_.as<BlockQ8_1>(),
            pos0, T, opts_.max_ctx, top_k_blocks, stream_, d_pos0);

        launch_gemv_auto(L.attn_out_type, L.attn_output.ptr, d_attn_out_q8_.as<BlockQ8_1>(),
                         d_branch_out_.as<float>(), H, 4096, T, 1.0f, stream_);
    }

    // 3+4. FUSED Attention HC Post-Combine + FFN HC RMSNorm->Q8_1 + FFN HC Pre-Mix!
    launch_hc_post_combine_rmsnorm_q8_1(
        d_res_hc_.as<float>(), d_branch_out_.as<float>(),
        d_hc_lo_inj_.as<float>(), LR + C, LR,
        L.hc_ffn_norm.as<float>(), d_hc_xn_f32_.as<float>(), d_hc_xn_q8_.as<BlockQ8_1>(),
        nullptr, H, C, T, cfg.rms_norm_eps, stream_);
    run_hc_mix(d_res_hc_.as<float>(),
               L.hc_ffn_norm, L.hc_ffn_down_inject, L.hc_ffn_down_type,
               L.hc_ffn_up, L.hc_ffn_up_type, true, T, /*skip_norm=*/true);

    // 5. MoE Router (+ fused parallel shexp gate sigmoid when T <= kMaxT & Q8_0 shexp_down!)
    int32_t * trace_dst = (!L.moe_resident && record_router_trace && il < 40 && T <= kMaxT)
        ? (h_router_trace_coh_.dev_as<int32_t>() + (size_t)il * kMaxT * 8)
        : nullptr;
    const bool fuse_shexp_scale = (T <= kMaxT && L.shexp_down_type == GgmlType::Q8_0);
    launch_moe_router_topk8_f16(L.ffn_gate_inp.as<uint16_t>(), d_cur_f32_.as<float>(),
                                d_router_logits_.as<float>(), d_router_ids_.as<int32_t>(),
                                d_router_ews_.as<float>(), H, (int)cfg.n_expert, T, stream_,
                                trace_dst, nullptr,
                                fuse_shexp_scale ? L.ffn_gate_inp_shexp.as<float>() : nullptr,
                                fuse_shexp_scale ? d_shexp_scale_.as<float>() : nullptr);
}

void Qwen4Engine::run_layer_shexp(int il, int T) {
    const auto & cfg = gguf_.config();
    const auto & L   = layers_[il];
    const int H = (int)cfg.n_embd;
    const bool fuse_shexp_scale = (T <= kMaxT && L.shexp_down_type == GgmlType::Q8_0);

    launch_gemv_swiglu_dyn(L.shexp_gate_type, L.ffn_gate_shexp.ptr, L.ffn_up_shexp.ptr,
                           d_cur_q8_.as<BlockQ8_1>(), nullptr,
                           d_shexp_mid_q8_.as<BlockQ8_1>(), 512, H, T, stream_);
    if (fuse_shexp_scale) {
        launch_gemv_q8_0(L.ffn_down_shexp.as<BlockQ8_0>(), d_shexp_mid_q8_.as<BlockQ8_1>(),
                         d_shexp_out_.as<float>(), H, 512, T, 1.0f, stream_, d_shexp_scale_.as<float>());
    } else {
        launch_gemv_auto(L.shexp_down_type, L.ffn_down_shexp.ptr, d_shexp_mid_q8_.as<BlockQ8_1>(),
                         d_shexp_out_.as<float>(), H, 512, T, 1.0f, stream_);
        launch_shexp_gate_scale(L.ffn_gate_inp_shexp.as<float>(), d_cur_f32_.as<float>(),
                                d_shexp_out_.as<float>(), H, T, stream_);
    }
}

void Qwen4Engine::run_layer(int il, int pos0, int T, bool /*is_mtp_layer*/,
                            const int32_t * d_pos0, bool save_snaps, bool record_router_trace,
                            const float * next_attn_norm, float * h_nextn_copy) {
    const auto & cfg = gguf_.config();
    const auto & L   = layers_[il];
    const int H  = (int)cfg.n_embd;
    const int C  = (int)cfg.hc_count;
    const int LR = (int)cfg.hc_lowrank;
    const bool attn_norm_fused = (il > 0 && il < (int)cfg.n_layer_main() && !L.is_ple);

    run_layer_pre_router(il, pos0, T, d_pos0, save_snaps, record_router_trace, attn_norm_fused);
    run_layer_shexp(il, T);

    if (L.moe_resident) {
        if (L.ffn_exps_slab_gpu.ptr) {
            if (T > 8) {
                // Expert-grouped MoE reads each unique active expert ONCE across prefill (T > 8)!
                const auto * base = L.ffn_exps_slab_gpu.as<uint8_t>();
                launch_moe_prefill_grouped_dyn(
                    L.moe_gate_type, L.moe_down_type,
                    base, base + L.gate_exp_bytes, base + L.gate_exp_bytes + L.up_exp_bytes,
                    d_cur_q8_.as<BlockQ8_1>(), d_router_ids_.as<int32_t>(), d_router_ews_.as<float>(),
                    d_shexp_out_.as<float>(), d_moe_act_q8_.as<BlockQ8_1>(), d_branch_out_.as<float>(),
                    d_exp_counts_.as<int32_t>(), d_exp_offsets_.as<int32_t>(), d_grouped_slots_.as<int32_t>(),
                    512, H, (int)cfg.n_expert, (int)cfg.n_expert_used, T, stream_,
                    L.slab_exp_bytes);
            } else {
                // Contiguous VRAM per-expert slabs [gate|up|down] via 80 KiB VRAM pointer table!
                const uint8_t * const * d_table = d_exp_slab_ptrs_.as<const uint8_t *>() + (size_t)il * 256;
                launch_moe_swiglu_q8_table_dyn(
                    L.moe_gate_type, d_table, L.gate_exp_bytes,
                    d_cur_q8_.as<BlockQ8_1>(), d_router_ids_.as<int32_t>(),
                    d_moe_act_q8_.as<BlockQ8_1>(), 512, H, (int)cfg.n_expert_used, T, stream_);
                launch_moe_down_reduce_table_dyn(
                    L.moe_down_type, d_table, L.gate_exp_bytes + L.up_exp_bytes,
                    d_moe_act_q8_.as<BlockQ8_1>(), d_router_ids_.as<int32_t>(),
                    d_router_ews_.as<float>(), d_shexp_out_.as<float>(),
                    d_branch_out_.as<float>(), H, 512, (int)cfg.n_expert_used, T, stream_);
            }
        } else if (T > 8) {
            launch_moe_prefill_grouped_dyn(
                L.moe_gate_type, L.moe_down_type,
                L.ffn_gate_exps_gpu.ptr, L.ffn_up_exps_gpu.ptr, L.ffn_down_exps_gpu.ptr,
                d_cur_q8_.as<BlockQ8_1>(), d_router_ids_.as<int32_t>(), d_router_ews_.as<float>(),
                d_shexp_out_.as<float>(), d_moe_act_q8_.as<BlockQ8_1>(), d_branch_out_.as<float>(),
                d_exp_counts_.as<int32_t>(), d_exp_offsets_.as<int32_t>(), d_grouped_slots_.as<int32_t>(),
                512, H, (int)cfg.n_expert, (int)cfg.n_expert_used, T, stream_);
        } else {
            launch_moe_swiglu_q8_dyn(
                L.moe_gate_type, L.ffn_gate_exps_gpu.ptr, L.ffn_up_exps_gpu.ptr,
                d_cur_q8_.as<BlockQ8_1>(), d_router_ids_.as<int32_t>(),
                d_moe_act_q8_.as<BlockQ8_1>(), 512, H, (int)cfg.n_expert_used, T, stream_);
            launch_moe_down_reduce_dyn(
                L.moe_down_type, L.ffn_down_exps_gpu.ptr, d_moe_act_q8_.as<BlockQ8_1>(),
                d_router_ids_.as<int32_t>(), d_router_ews_.as<float>(),
                d_shexp_out_.as<float>(), d_branch_out_.as<float>(),
                H, 512, (int)cfg.n_expert_used, T, stream_);
        }
    } else {
        // Single-Graph VRAM-Table MoE: cached experts read from VRAM pool, misses read directly
        // over Non-Coherent Zero-Copy PCIe (cached in 80 MiB Infinity Cache) with ZERO CPU sync!
        const uint8_t * const * d_table = d_exp_slab_ptrs_.as<const uint8_t *>() + (size_t)il * 256;
        launch_moe_swiglu_q8_table_dyn(
            L.moe_gate_type, d_table, L.gate_exp_bytes,
            d_cur_q8_.as<BlockQ8_1>(), d_router_ids_.as<int32_t>(),
            d_moe_act_q8_.as<BlockQ8_1>(), 512, H, (int)cfg.n_expert_used, T, stream_);
        launch_moe_down_reduce_table_dyn(
            L.moe_down_type, d_table, L.gate_exp_bytes + L.up_exp_bytes,
            d_moe_act_q8_.as<BlockQ8_1>(), d_router_ids_.as<int32_t>(),
            d_router_ews_.as<float>(), d_shexp_out_.as<float>(),
            d_branch_out_.as<float>(), H, 512, (int)cfg.n_expert_used, T, stream_);
    }

    if (next_attn_norm != nullptr) {
        launch_hc_post_combine_rmsnorm_q8_1(
            d_res_hc_.as<float>(), d_branch_out_.as<float>(),
            d_hc_lo_inj_.as<float>(), LR + C, LR,
            next_attn_norm, d_hc_xn_f32_.as<float>(), d_hc_xn_q8_.as<BlockQ8_1>(),
            h_nextn_copy, H, C, T, cfg.rms_norm_eps, stream_);
    } else {
        launch_hc_post_combine(d_res_hc_.as<float>(), d_branch_out_.as<float>(),
                               d_hc_lo_inj_.as<float>(), LR + C, LR, H, C, T, stream_);
        if (h_nextn_copy != nullptr) {
            HIP_CHECK(hipMemcpyAsync(h_nextn_copy, d_res_hc_.ptr, (size_t)T * 8192 * sizeof(float),
                                     hipMemcpyDeviceToDevice, stream_));
        }
    }
}

// ============================================================================
// Public Forward & Generation APIs
// ============================================================================

void Qwen4Engine::forward_trunk(const int32_t * tokens, int T, bool compute_logits,
                                bool logits_last_only, bool argmax_only) {
    if (T < 1 || T > kPrefillT) throw std::runtime_error("forward_trunk: T out of range");
    const auto & cfg = gguf_.config();
    const int n_trunk = (int)cfg.n_layer_main();
    const int n_res   = stats_.n_resident_moe_layers;
    const int H = (int)cfg.n_embd;
    const int C = (int)cfg.hc_count;
    const int pos0 = pos_;
    const bool allow_graph  = use_hip_graph_ && (T <= kMaxT);
    const bool save_snaps   = (T > 1) && (T <= kMaxT) && (n_snaps_ >= T - 1);
    const bool use_bulk_moe = (T >= kBulkMoeThreshold) && (n_res < n_trunk) && (moe_cache_.n_slots >= 512);

    auto now_ms = []() {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    };

    // 1. CPU embedding & PLE gather into pinned memory -> race-free H2D
    if (!stream_idle_) {
        HIP_CHECK(hipStreamSynchronize(stream_));
        stream_idle_ = true;
    }
    double t_c0 = profile_enabled_ ? now_ms() : 0.0;
    gather_token_embd_cpu(tokens, T, h_emb_pin_.as<float>());
    gather_ple_embd_cpu(tokens, T, pos0, h_ple_pin_.as<float>());

    HIP_CHECK(hipMemcpyAsync(d_emb_.ptr, h_emb_pin_.ptr, (size_t)T * H * sizeof(float), hipMemcpyHostToDevice, stream_));
    if (h_ple_embd_) {
        HIP_CHECK(hipMemcpyAsync(d_ple_emb_.ptr, h_ple_pin_.ptr, (size_t)T * H * sizeof(float), hipMemcpyHostToDevice, stream_));
    }
    stream_idle_ = false;
    if (profile_enabled_) prof_.cpu_gather_ms += now_ms() - t_c0;

    // Update GPU step metadata: [pos0, in_slot, out_slot_0..out_slot_{T-1}] in 1 tiny 40-byte H2D copy!
    if (T <= kMaxT) {
        int32_t meta[2 + kMaxT] = {};
        meta[0] = pos0;
        meta[1] = cur_state_slot_;
        if (save_snaps && n_state_slots_ >= T) {
            for (int t = 0; t < T - 1; ++t) {
                const int sl = (cur_state_slot_ + 1 + t) % n_state_slots_;
                meta[2 + t] = sl;
                last_out_slots_[t] = sl;
            }
            // Final token t = T-1 safely overwrites cur_state_slot_ (t=0 already loaded it into registers!)
            meta[2 + (T - 1)] = cur_state_slot_;
            last_out_slots_[T - 1] = cur_state_slot_;
        } else {
            for (int t = 0; t < T; ++t) {
                meta[2 + t] = cur_state_slot_;
                last_out_slots_[t] = cur_state_slot_;
            }
        }
        HIP_CHECK(hipMemcpyAsync(d_step_meta_.ptr, meta, (size_t)(2 + T) * sizeof(int32_t),
                                 hipMemcpyHostToDevice, stream_));
    }

    const int32_t * d_perm = d_vocab_perm_.ptr ? d_vocab_perm_.as<int32_t>() : nullptr;
    const bool last_only_eff = logits_last_only || (argmax_only ? (T > kMaxT) : (T > logits_max_rows_));
    const bool fuse_last_to_out = compute_logits && !last_only_eff;

    auto next_norm_for_layer = [&](int il) -> const float * {
        if (il + 1 < n_trunk) {
            return layers_[il + 1].is_ple ? nullptr : layers_[il + 1].hc_attn_norm.as<float>();
        }
        return fuse_last_to_out ? d_out_hc_norm_.as<float>() : nullptr;
    };
    auto h_nextn_for_layer = [&](int il) -> float * {
        return (il == n_trunk - 1) ? d_h_nextn_.as<float>() : nullptr;
    };

    auto emit_trunk_head = [&](bool do_logits, bool last_only, bool do_argmax, bool out_norm_fused) {
        if (!do_logits) return;
        if (last_only) {
            run_hc_mix(d_res_hc_.as<float>() + (size_t)(T - 1) * 8192,
                       d_out_hc_norm_, d_out_hc_down_, out_hc_down_type_,
                       d_out_hc_up_, out_hc_up_type_, false, 1, /*skip_norm=*/false);
            if (do_argmax) {
                launch_lm_head_argmax_dyn(output_type_, d_output_w_.ptr, d_cur_q8_.as<BlockQ8_1>(),
                                          d_argmax_id_.as<int32_t>(), d_perm, (int)cfg.n_vocab, H, 1, stream_,
                                          h_argmax_coh_.dev_as<int32_t>(), h_argmax_flag_coh_.dev_as<uint32_t>());
            } else {
                launch_gemv_dyn(output_type_, d_output_w_.ptr, d_cur_q8_.as<BlockQ8_1>(),
                                d_logits_.as<float>(), (int)cfg.n_vocab, H, 1, 1.0f, stream_);
            }
        } else {
            run_hc_mix(d_res_hc_.as<float>(),
                       d_out_hc_norm_, d_out_hc_down_, out_hc_down_type_,
                       d_out_hc_up_, out_hc_up_type_, false, T, /*skip_norm=*/out_norm_fused);
            if (do_argmax) {
                launch_lm_head_argmax_dyn(output_type_, d_output_w_.ptr, d_cur_q8_.as<BlockQ8_1>(),
                                          d_argmax_id_.as<int32_t>(), d_perm, (int)cfg.n_vocab, H, T, stream_,
                                          h_argmax_coh_.dev_as<int32_t>(), h_argmax_flag_coh_.dev_as<uint32_t>());
            } else {
                launch_gemv_dyn(output_type_, d_output_w_.ptr, d_cur_q8_.as<BlockQ8_1>(),
                                d_logits_.as<float>(), (int)cfg.n_vocab, H, T, 1.0f, stream_);
            }
        }
    };

    // 2. FAST PATH: 2-Graph Overlapped Trunk Execution!
    //    Graph A (blk.0..n_res-1) launches IMMEDIATELY while dma_stream_ finishes background MoE cache
    //    promotion (~6-8 ms overlap window!), then stream_ waits ev_dma_ (0.00 ms!) before Graph B
    //    (blk.n_res..39 + fused d_h_nextn_ + output_hc + 248K LM head). ZERO CPU polls, ZERO DMA stalls!
    if (allow_graph && compute_logits && !use_bulk_moe) {
        const int gmode = last_only_eff ? 2 : (argmax_only ? 0 : 1);
        double t_r0 = profile_enabled_ ? now_ms() : 0.0;
        if (n_res > 0 && n_res < n_trunk) {
            if (!trunk_res_ready_[T]) {
                HIP_CHECK(hipStreamSynchronize(stream_));
                hipGraph_t g = nullptr;
                HIP_CHECK(hipStreamBeginCapture(stream_, hipStreamCaptureModeThreadLocal));
                launch_hc_init(d_emb_.as<float>(), d_res_hc_.as<float>(), H, C, T, stream_);
                for (int il = 0; il < n_res; ++il) {
                    run_layer(il, 0, T, false, d_step_meta_.as<int32_t>(), save_snaps, false,
                              next_norm_for_layer(il), h_nextn_for_layer(il));
                }
                HIP_CHECK(hipStreamEndCapture(stream_, &g));
                HIP_CHECK(hipGraphInstantiate(&trunk_res_graphs_[T], g, nullptr, nullptr, 0));
                HIP_CHECK(hipGraphDestroy(g));
                trunk_res_ready_[T] = true;
            }
            if (!trunk_tail_ready_[T][gmode]) {
                HIP_CHECK(hipStreamSynchronize(stream_));
                hipGraph_t g = nullptr;
                HIP_CHECK(hipStreamBeginCapture(stream_, hipStreamCaptureModeThreadLocal));
                for (int il = n_res; il < n_trunk; ++il) {
                    run_layer(il, 0, T, false, d_step_meta_.as<int32_t>(), save_snaps, /*record_router_trace=*/true,
                              next_norm_for_layer(il), h_nextn_for_layer(il));
                }
                emit_trunk_head(true, last_only_eff, argmax_only && !last_only_eff, fuse_last_to_out);
                HIP_CHECK(hipStreamEndCapture(stream_, &g));
                HIP_CHECK(hipGraphInstantiate(&trunk_tail_graphs_[T][gmode], g, nullptr, nullptr, 0));
                HIP_CHECK(hipGraphDestroy(g));
                trunk_tail_ready_[T][gmode] = true;
            }
            HIP_CHECK(hipGraphLaunch(trunk_res_graphs_[T], stream_));
            wait_pending_dma_on_stream();
            HIP_CHECK(hipGraphLaunch(trunk_tail_graphs_[T][gmode], stream_));
            last_cached_trace_T_ = T;
        } else {
            wait_pending_dma_on_stream();
            if (!trunk_tail_ready_[T][gmode]) {
                HIP_CHECK(hipStreamSynchronize(stream_));
                hipGraph_t g = nullptr;
                HIP_CHECK(hipStreamBeginCapture(stream_, hipStreamCaptureModeThreadLocal));
                launch_hc_init(d_emb_.as<float>(), d_res_hc_.as<float>(), H, C, T, stream_);
                for (int il = 0; il < n_trunk; ++il) {
                    run_layer(il, 0, T, false, d_step_meta_.as<int32_t>(), save_snaps, /*record_router_trace=*/true,
                              next_norm_for_layer(il), h_nextn_for_layer(il));
                }
                emit_trunk_head(true, last_only_eff, argmax_only && !last_only_eff, fuse_last_to_out);
                HIP_CHECK(hipStreamEndCapture(stream_, &g));
                HIP_CHECK(hipGraphInstantiate(&trunk_tail_graphs_[T][gmode], g, nullptr, nullptr, 0));
                HIP_CHECK(hipGraphDestroy(g));
                trunk_tail_ready_[T][gmode] = true;
            }
            HIP_CHECK(hipGraphLaunch(trunk_tail_graphs_[T][gmode], stream_));
            if (n_res < n_trunk) last_cached_trace_T_ = T;
        }
        if (profile_enabled_) {
            HIP_CHECK(hipStreamSynchronize(stream_));
            prof_.resident_ms += now_ms() - t_r0;
        }
    } else {
        wait_pending_dma_on_stream();
        // Eager / Prefill path (T > 8 OR graph disabled)
        // Wave 3: bulk-prefill DMA pipeline depth, sized to the slab pool.
        // One layer slab is 416 MiB ≈ 14.6 ms at 28.5 GB/s PCIe; a cached
        // layer's grouped GEMM at T=512 takes ~9 ms, so in steady state the
        // DMA can never keep up inside the cached section alone — depth only
        // pays by letting the DMA consume the *resident* section's compute
        // window (~26 layers ≈ 230 ms at 64K) as run-ahead. The old 2-buffer
        // pipeline used 29 ms of that window and then stalled ~5.6 ms per
        // cached layer. Pool-sized depth (8 buffers @ 64K = 2,057 slots,
        // 10 @ 256K = 2,562 slots) stages most/all cached layers during the
        // resident window and drains the stall to ~0. Buffers are pool slots
        // 0..n_pb*256-1, freed by the invalidate_range below; nothing else
        // runs against the pool during prefill.
        const int n_cached_layers = n_trunk - n_res;
        const int n_pb = use_bulk_moe
            ? std::max(2, std::min({kMaxPrefillBufs, moe_cache_.n_slots / 256, n_cached_layers}))
            : 2;
        if (use_bulk_moe) {
            HIP_CHECK(hipEventRecord(ev_prefill_start_, stream_));
            HIP_CHECK(hipStreamWaitEvent(dma_stream_, ev_prefill_start_, 0));
            for (int b = 0; b < n_pb && n_res + b < n_trunk; ++b) {
                prefetch_moe_layer_async(n_res + b, b);
            }
        }

        double t_r0 = profile_enabled_ ? now_ms() : 0.0;
        launch_hc_init(d_emb_.as<float>(), d_res_hc_.as<float>(), H, C, T, stream_);
        for (int il = 0; il < n_res; ++il) {
            run_layer(il, pos0, T, false, nullptr, save_snaps, false,
                      next_norm_for_layer(il), h_nextn_for_layer(il));
        }
        if (profile_enabled_) {
            HIP_CHECK(hipStreamSynchronize(stream_));
            prof_.resident_ms += now_ms() - t_r0;
        }

        double t_m0 = profile_enabled_ ? now_ms() : 0.0;
        if (use_bulk_moe) {
            const int LR = (int)cfg.hc_lowrank;
            for (int il = n_res; il < n_trunk; ++il) {
                const int buf = (il - n_res) % n_pb;
                const bool attn_norm_fused = (il > 0 && !layers_[il].is_ple);
                run_layer_pre_router(il, pos0, T, nullptr, false, /*record_router_trace=*/false, attn_norm_fused);
                run_layer_shexp(il, T);

                HIP_CHECK(hipStreamWaitEvent(stream_, ev_prefill_dma_[buf], 0));

                const auto & L = layers_[il];
                const uint8_t * buf_base = moe_cache_.d_slab_pool.as<uint8_t>()
                                         + (size_t)buf * 256 * moe_cache_.slab_bytes;
                const void * d_g = buf_base;
                const void * d_u = buf_base + L.gate_exp_bytes;
                const void * d_d = buf_base + L.gate_exp_bytes + L.up_exp_bytes;

                launch_moe_prefill_grouped_dyn(
                    L.moe_gate_type, L.moe_down_type,
                    d_g, d_u, d_d,
                    d_cur_q8_.as<BlockQ8_1>(), d_router_ids_.as<int32_t>(), d_router_ews_.as<float>(),
                    d_shexp_out_.as<float>(), d_moe_act_q8_.as<BlockQ8_1>(), d_branch_out_.as<float>(),
                    d_exp_counts_.as<int32_t>(), d_exp_offsets_.as<int32_t>(), d_grouped_slots_.as<int32_t>(),
                    512, H, (int)cfg.n_expert, (int)cfg.n_expert_used, T, stream_,
                    L.slab_exp_bytes);

                const float * next_nw = next_norm_for_layer(il);
                float * hn_copy = h_nextn_for_layer(il);
                if (next_nw != nullptr) {
                    launch_hc_post_combine_rmsnorm_q8_1(
                        d_res_hc_.as<float>(), d_branch_out_.as<float>(),
                        d_hc_lo_inj_.as<float>(), LR + C, LR,
                        next_nw, d_hc_xn_f32_.as<float>(), d_hc_xn_q8_.as<BlockQ8_1>(),
                        hn_copy, H, C, T, cfg.rms_norm_eps, stream_);
                } else {
                    launch_hc_post_combine(d_res_hc_.as<float>(), d_branch_out_.as<float>(),
                                           d_hc_lo_inj_.as<float>(), LR + C, LR, H, C, T, stream_);
                    if (hn_copy != nullptr) {
                        HIP_CHECK(hipMemcpyAsync(hn_copy, d_res_hc_.ptr, (size_t)T * 8192 * sizeof(float),
                                                 hipMemcpyDeviceToDevice, stream_));
                    }
                }

                if (il + n_pb < n_trunk) {
                    HIP_CHECK(hipEventRecord(ev_prefill_use_[buf], stream_));
                    HIP_CHECK(hipStreamWaitEvent(dma_stream_, ev_prefill_use_[buf], 0));
                    prefetch_moe_layer_async(il + n_pb, buf);
                }
            }
            // Invalidate the slots overwritten by bulk prefill (n_pb * 256) & reset their VRAM table entries to Zero-Copy host!
            auto ** h_table = h_exp_slab_ptrs_pin_.as<const uint8_t *>();
            bool any_ev = false;
            moe_cache_.invalidate_range(0, n_pb * 256, [&](int ev_il, int ev_exp) {
                const auto & Le = layers_[ev_il];
                h_table[(size_t)ev_il * 256 + ev_exp] =
                    Le.ffn_exps_slab_host.dev_as<uint8_t>() + (size_t)ev_exp * Le.slab_exp_bytes;
                any_ev = true;
            });
            if (any_ev) {
                const size_t off_ptrs = (size_t)n_res * 256;
                const size_t cnt_ptrs = (size_t)(n_trunk - n_res) * 256;
                HIP_CHECK(hipMemcpyAsync(
                    d_exp_slab_ptrs_.as<const uint8_t *>() + off_ptrs,
                    h_table + off_ptrs,
                    cnt_ptrs * sizeof(const uint8_t *),
                    hipMemcpyHostToDevice, stream_));
            }
        } else {
            const bool rec_trace = (T <= kMaxT) && (n_res < n_trunk);
            for (int il = n_res; il < n_trunk; ++il) {
                run_layer(il, pos0, T, false, nullptr, save_snaps, rec_trace,
                          next_norm_for_layer(il), h_nextn_for_layer(il));
            }
            if (rec_trace) last_cached_trace_T_ = T;
        }
        if (profile_enabled_) {
            HIP_CHECK(hipStreamSynchronize(stream_));
            prof_.cached_ms += now_ms() - t_m0;
        }

        double t_h0 = profile_enabled_ ? now_ms() : 0.0;
        emit_trunk_head(compute_logits, last_only_eff, argmax_only, fuse_last_to_out);
        if (profile_enabled_ && compute_logits) {
            HIP_CHECK(hipStreamSynchronize(stream_));
            prof_.head_ms += now_ms() - t_h0;
        }
    }
    if (profile_enabled_) prof_.trunk_calls++;

    pos_ += T;
    for (int t = 0; t < T; ++t) token_history_.push_back(tokens[t]);
}

void Qwen4Engine::prefill_mtp_chunk(int pos0, int chunk) {
    const auto & cfg = gguf_.config();
    const int il = (int)cfg.n_layer_main(); // 40
    const int H  = (int)cfg.n_embd;         // 2048
    const int C  = (int)cfg.hc_count;       // 4

    // Pair (h_{p-1}, x_p) at contiguous MTP cell (p - 1) for every p >= 1!
    // d_emb_[0..chunk-1] and d_h_nextn_[0..chunk-1] are ALREADY on GPU from forward_trunk!
    const int skip0 = (pos0 == 0) ? 1 : 0;
    const int M = chunk - skip0;
    if (M > 0) {
        const float * d_e_ptr = d_emb_.as<float>() + (size_t)skip0 * H;
        const float * d_h_ptr = nullptr;
        if (skip0 == 1) {
            // pos0 == 0: for t=1..chunk-1, h_{p-1} is d_h_nextn_[0..M-1] (already contiguous!)
            d_h_ptr = d_h_nextn_.as<float>();
        } else {
            // pos0 >= 1: assemble [d_prefill_h_prev_, d_h_nextn_[0..M-2]] into ptr_mtp_h_in()
            HIP_CHECK(hipMemcpyAsync(ptr_mtp_h_in(), d_prefill_h_prev_.ptr,
                                     8192 * sizeof(float), hipMemcpyDeviceToDevice, stream_));
            if (M > 1) {
                HIP_CHECK(hipMemcpyAsync(ptr_mtp_h_in() + 8192, d_h_nextn_.ptr,
                                         (size_t)(M - 1) * 8192 * sizeof(float), hipMemcpyDeviceToDevice, stream_));
            }
            d_h_ptr = ptr_mtp_h_in();
        }
        const int pos_mtp0 = pos0 + skip0 - 1;
        launch_rmsnorm_q8_1(d_e_ptr, mtp_w_.enorm.as<float>(),
                            ptr_mtp_enorm(), nullptr, H, 1, M, cfg.rms_norm_eps, 0, stream_);
        launch_rmsnorm_q8_1(d_h_ptr, mtp_w_.hnorm.as<float>(),
                            ptr_mtp_hnorm(), nullptr, H, C, M, cfg.rms_norm_eps, H, stream_);
        launch_mtp_eh_concat_q8(ptr_mtp_enorm(), ptr_mtp_hnorm(),
                                ptr_mtp_eh_q8(), H, C, M, stream_);
        launch_gemv_auto(mtp_w_.eh_proj_type, mtp_w_.eh_proj.ptr, ptr_mtp_eh_q8(),
                         d_res_hc_.as<float>(), H, 2 * H, C * M, 1.0f, stream_);
        run_layer(il, pos_mtp0, M, true, nullptr, false);
    }

    // Carry over last hidden state of this chunk for next chunk (or first generated token!)
    HIP_CHECK(hipMemcpyAsync(d_prefill_h_prev_.ptr,
                             d_h_nextn_.as<float>() + (size_t)(chunk - 1) * 8192,
                             8192 * sizeof(float), hipMemcpyDeviceToDevice, stream_));
}

void Qwen4Engine::prefill_range(const int32_t * tokens, int N) {
    const auto & cfg = gguf_.config();
    const bool has_mtp = (layers_.size() > cfg.n_layer_main());
    const bool has_df2 = dflash2_.is_loaded();
    const int  df2_swa = has_df2 ? dflash2_.config().sliding_window : 0;
    const int  df2_tap_dim = has_df2 ? (int)dflash2_.config().target_layers.size() * (int)cfg.n_embd : 0;
    const bool can_bulk = (stats_.n_resident_moe_layers == (int)cfg.n_layer_main()) || (moe_cache_.n_slots >= 512);
    const int max_chunk = can_bulk ? kPrefillT : std::max(1, std::min(kBulkMoeThreshold - 1, moe_cache_.n_slots / 8));

    int off = 0;
    while (off < N) {
        const int chunk = std::min(max_chunk, N - off);
        const bool is_last = (off + chunk == N);
        const int pos0 = pos_;
        forward_trunk(tokens + off, chunk, is_last, /*logits_last_only=*/true);

        // Keep blk.40 MTP KV cache warm with the FULL prompt history in ONE batched GPU pass!
        if (has_mtp) {
            prefill_mtp_chunk(pos0, chunk);
        }
        // Inject last min(N, swa_window) prompt tokens into DFlash2 FP16 SWA ring KV!
        if (has_df2) {
            const int win_start_off = std::max(0, N - df2_swa);
            if (off + chunk > win_start_off) {
                const int skip = std::max(0, win_start_off - off);
                dflash2_.inject_kv(
                    d_dflash_taps_.as<float>() + (size_t)skip * df2_tap_dim,
                    chunk - skip, pos0 + skip, stream_);
            }
        }
        off += chunk;
    }
    HIP_CHECK(hipStreamSynchronize(stream_));
}

void Qwen4Engine::prefill(const std::vector<int32_t> & prompt_tokens) {
    prefill_range(prompt_tokens.data(), (int)prompt_tokens.size());
}

void Qwen4Engine::get_logits(std::vector<float> & out, int tok_idx) const {
    const size_t V = gguf_.config().n_vocab;
    out.resize(V);
    HIP_CHECK(hipStreamSynchronize(stream_));
    if (!h_vocab_perm_.empty()) {
        std::vector<float> tmp(V);
        HIP_CHECK(hipMemcpy(tmp.data(), d_logits_.as<float>() + (size_t)tok_idx * V,
                            V * sizeof(float), hipMemcpyDeviceToHost));
        for (size_t r = 0; r < V; ++r) {
            out[(size_t)h_vocab_perm_[r]] = tmp[r];
        }
    } else {
        HIP_CHECK(hipMemcpy(out.data(), d_logits_.as<float>() + (size_t)tok_idx * V,
                            V * sizeof(float), hipMemcpyDeviceToHost));
    }
}

int32_t Qwen4Engine::argmax_trunk(int tok_idx) {
    const int V = (int)gguf_.config().n_vocab;
    launch_argmax_f32(d_logits_.as<float>() + (size_t)tok_idx * V,
                      d_argmax_id_.as<int32_t>(), nullptr, V, stream_);
    HIP_CHECK(hipMemcpyAsync(h_argmax_pin_.ptr, d_argmax_id_.ptr, sizeof(int32_t),
                             hipMemcpyDeviceToHost, stream_));
    HIP_CHECK(hipStreamSynchronize(stream_));
    const int32_t local_id = h_argmax_pin_.as<int32_t>()[0];
    return (!h_vocab_perm_.empty() && local_id >= 0 && local_id < (int32_t)h_vocab_perm_.size())
        ? h_vocab_perm_[local_id]
        : local_id;
}

int32_t Qwen4Engine::run_mtp_draft_step(int32_t token, const float * d_h_in, int pos_mtp,
                                        float * d_h_out, bool compute_logits, bool need_logits) {
    const auto & cfg = gguf_.config();
    const int il = (int)cfg.n_layer_main(); // 40
    const int H  = (int)cfg.n_embd;         // 2048
    const int C  = (int)cfg.hc_count;       // 4

    // 1. Gather embedding for `token` on CPU -> race-free H2D
    if (!stream_idle_) {
        HIP_CHECK(hipStreamSynchronize(stream_));
        stream_idle_ = true;
    }
    gather_token_embd_cpu(&token, 1, h_emb_pin_.as<float>());
    HIP_CHECK(hipMemcpyAsync(d_emb_.ptr, h_emb_pin_.ptr, H * sizeof(float), hipMemcpyHostToDevice, stream_));
    stream_idle_ = false;

    // Check if we can run the captured blk.40 hipGraph (A->B = slot 0, B->A = slot 1, lmode = 0:argmax / 1:logits)!
    int gslot = -1;
    const int lmode = need_logits ? 1 : 0;
    if (use_hip_graph_ && compute_logits) {
        if (d_h_in == d_h_mtp_a_.as<float>() && d_h_out == d_h_mtp_b_.as<float>()) gslot = 0;
        else if (d_h_in == d_h_mtp_b_.as<float>() && d_h_out == d_h_mtp_a_.as<float>()) gslot = 1;
    }

    auto emit_mtp_body = [&](const int32_t * d_pos_ptr) {
        launch_rmsnorm_q8_1(d_emb_.as<float>(), mtp_w_.enorm.as<float>(),
                            ptr_mtp_enorm(), nullptr, H, 1, 1, cfg.rms_norm_eps, 0, stream_);
        launch_rmsnorm_q8_1(d_h_in, mtp_w_.hnorm.as<float>(),
                            ptr_mtp_hnorm(), nullptr, H, C, 1, cfg.rms_norm_eps, H, stream_);
        launch_mtp_eh_concat_q8(ptr_mtp_enorm(), ptr_mtp_hnorm(),
                                ptr_mtp_eh_q8(), H, C, 1, stream_);
        launch_gemv_auto(mtp_w_.eh_proj_type, mtp_w_.eh_proj.ptr, ptr_mtp_eh_q8(),
                         d_res_hc_.as<float>(), H, 2 * H, C, 1.0f, stream_);
        run_layer(il, pos_mtp, 1, true, d_pos_ptr, false, false,
                  compute_logits ? mtp_w_.hc_head_norm.as<float>() : nullptr, d_h_out);
        if (compute_logits) {
            run_hc_mix(d_res_hc_.as<float>(),
                       mtp_w_.hc_head_norm, mtp_w_.hc_head_down, mtp_w_.hc_head_down_type,
                       mtp_w_.hc_head_up, mtp_w_.hc_head_up_type, false, 1, /*skip_norm=*/true);
            const bool use_ic = opts_.use_ic_draft_head && (draft_vocab_active_ > 0) && (d_vocab_perm_.ptr != nullptr);
            const int V = use_ic ? draft_vocab_active_ : (int)cfg.n_vocab;
            const void * w_head = d_output_w_.ptr;
            const int32_t * id_map = d_vocab_perm_.ptr ? d_vocab_perm_.as<int32_t>() : nullptr;
            if (!need_logits) {
                launch_lm_head_argmax_dyn(output_type_, w_head, d_cur_q8_.as<BlockQ8_1>(),
                                          d_argmax_id_.as<int32_t>(), id_map, V, H, 1, stream_,
                                          h_argmax_coh_.dev_as<int32_t>(), h_argmax_flag_coh_.dev_as<uint32_t>());
            } else {
                launch_gemv_dyn(output_type_, w_head, d_cur_q8_.as<BlockQ8_1>(),
                                d_logits_.as<float>(), V, H, 1, 1.0f, stream_);
            }
        }
    };

    if (gslot >= 0) {
        HIP_CHECK(hipMemcpyAsync(d_pos0_mtp_.ptr, &pos_mtp, sizeof(int32_t), hipMemcpyHostToDevice, stream_));
        if (!mtp_graph_ready_[gslot][lmode]) {
            HIP_CHECK(hipStreamSynchronize(stream_));
            hipGraph_t g = nullptr;
            HIP_CHECK(hipStreamBeginCapture(stream_, hipStreamCaptureModeGlobal));
            emit_mtp_body(d_pos0_mtp_.as<int32_t>());
            HIP_CHECK(hipStreamEndCapture(stream_, &g));
            HIP_CHECK(hipGraphInstantiate(&mtp_graphs_[gslot][lmode], g, nullptr, nullptr, 0));
            HIP_CHECK(hipGraphDestroy(g));
            mtp_graph_ready_[gslot][lmode] = true;
        }
        HIP_CHECK(hipGraphLaunch(mtp_graphs_[gslot][lmode], stream_));
    } else {
        emit_mtp_body(nullptr);
        if (!compute_logits) return 0;
    }

    if (need_logits) return 0; // caller extracts stochastic distribution from d_logits_
    poll_argmax_ready(1);
    return h_argmax_coh_.as<const int32_t>()[0];
}

std::vector<int32_t> Qwen4Engine::generate_greedy_t1(int32_t first_token, int n_tokens, double & out_ms) {
    std::vector<int32_t> out;
    out.reserve(n_tokens);
    int32_t cur = first_token;

    HIP_CHECK(hipStreamSynchronize(stream_));
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < n_tokens; ++i) {
        out.push_back(cur);
        if (i + 1 == n_tokens) break;
        forward_trunk(&cur, 1, true, false, /*argmax_only=*/true);
        poll_argmax_ready(1);
        cur = h_argmax_coh_.as<const int32_t>()[0];
        promote_cached_experts_async(6);
    }
    wait_pending_dma_on_stream();
    HIP_CHECK(hipStreamSynchronize(stream_));
    auto t1 = std::chrono::steady_clock::now();
    out_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return out;
}

void Qwen4Engine::run_dflash2_draft(
    int32_t anchor_tok, int pos0, int n_draft, float temp,
    std::mt19937_64 * rng, DFlash2DraftOut & out)
{
    const auto & cfg = gguf_.config();
    const int H = (int)cfg.n_embd;
    const int max_d = std::min(kMaxT - 1, dflash2_.config().block_size - 1);
    n_draft = std::max(1, std::min(max_d, n_draft));
    const int B = n_draft + 1;

    int32_t blk_toks[kMaxT];
    blk_toks[0] = anchor_tok;
    const int32_t mask_id = dflash2_.config().mask_token_id;
    for (int i = 1; i < B; ++i) blk_toks[i] = mask_id;

    // CPU gather embeddings for [anchor_tok, MASK, ..., MASK] -> race-free H2D
    HIP_CHECK(hipStreamSynchronize(stream_));
    gather_token_embd_cpu(blk_toks, B, h_dflash_embd_pin_.as<float>());
    HIP_CHECK(hipMemcpyAsync(d_dflash_embd_.ptr, h_dflash_embd_pin_.ptr,
                             (size_t)B * H * sizeof(float), hipMemcpyHostToDevice, stream_));

    const int V = (int)cfg.n_vocab;
    const void * w_head = d_output_w_.ptr;
    const int32_t * id_map = d_vocab_perm_.ptr ? d_vocab_perm_.as<int32_t>() : nullptr;

    dflash2_.draft_block(
        anchor_tok, pos0, n_draft, d_dflash_embd_.as<float>(),
        output_type_, w_head, V, id_map,
        d_logits_.as<float>(), temp, rng, out, stream_);
}

// Wave 3: confidence-adaptive speculative draft depth.
//
// Fixed-depth speculation wastes work at both ends. On high-acceptance
// stretches (code/JSON) a deeper draft amortizes the verify trunk better;
// on low-acceptance prose every extra draft step (~0.55 ms of blk.40, plus
// a wider T verify) is paid for tokens that get rejected. This controller
// keeps EMAs of per-slot acceptance and of the two cycle costs (draft,
// trunk verify by T) and picks the depth maximizing predicted tokens/ms.
// Priors: trunk T=1..3 are the Wave 2 measurements, T=4..8 extrapolated
// at the measured ~1.1 ms/T marginal; online measurements replace them.
// Hysteresis (3%) + a 4-iteration warmup at the caller's depth keep it
// from oscillating, and a max-depth probe every 16 iterations keeps the
// deeper slots' acceptance measurable (they are unobservable otherwise).
// Host-side only: zero GPU work, zero output change —
// greedy acceptance stays exact for any depth sequence.
struct AdaptiveDraftCtl {
    static constexpr double kAlpha = 0.12;
    static constexpr int    kProbeEvery = 16; // iterations between max-depth probes
    double p_slot[7]    = {0.85, 0.68, 0.52, 0.42, 0.35, 0.30, 0.26};
    double trunk_ms[9]  = {0.0, 8.8, 9.9, 11.0, 12.1, 13.2, 14.3, 15.4, 16.5}; // index = T
    double draft_ms     = 0.55;  // per autoregressive draft step (blk.40 MTP)
    double draft_blk_ms = 0.0;   // whole-block draft cost (DFlash2); 0 = unmeasured
    int    cur          = 0;
    int    iters        = 0;
    int    since_probe  = 0;
    uint32_t obs[7]     = {};    // per-slot observation counts

    static double ema(double old_v, double x) { return old_v + kAlpha * (x - old_v); }

    void observe(int k_draft, int n_acc, double draft_total_ms, double trunk_total_ms, bool block_draft) {
        for (int j = 0; j < k_draft && j < 7; ++j) {
            // CONDITIONAL acceptance: slot j is only genuinely reached when
            // every earlier slot accepted (n_acc >= j). Recording (n_acc > j)
            // unconditionally would teach the controller P(prefix survives
            // through j) instead of P(j accepts | reached), double-counting
            // the early slots in expected_tokens' product and systematically
            // underrating every deeper slot.
            if (n_acc < j) break;
            const double x = (n_acc > j) ? 1.0 : 0.0;
            // Fast average for a slot's first 16 samples (the prior counts as
            // ~4 pseudo-observations, so one lucky sample can't swing it),
            // EMA after that (tracks slow drift).
            p_slot[j] = (obs[j] < 16)
                ? p_slot[j] + (x - p_slot[j]) / (double)(obs[j] + 4)
                : ema(p_slot[j], x);
            obs[j]++;
        }
        if (k_draft > 0 && draft_total_ms > 0.0) {
            if (block_draft) {
                draft_blk_ms = (draft_blk_ms <= 0.0) ? draft_total_ms : ema(draft_blk_ms, draft_total_ms);
            } else {
                draft_ms = ema(draft_ms, draft_total_ms / (double)k_draft);
            }
        }
        const int T = k_draft + 1;
        if (T >= 1 && T <= 8 && trunk_total_ms > 0.0) {
            trunk_ms[T] = ema(trunk_ms[T], trunk_total_ms);
        }
        ++iters;
        ++since_probe;
    }

    double expected_tokens(int k) const {
        double e = 1.0, prod = 1.0;
        for (int j = 0; j < k; ++j) { prod *= p_slot[j]; e += prod; }
        return e;
    }
    double cycle_ms(int k, bool block_draft) const {
        const double draft = block_draft ? (draft_blk_ms > 0.0 ? draft_blk_ms : 1.10)
                                         : (double)k * draft_ms;
        return trunk_ms[k + 1] + draft;
    }
    int choose(int max_depth, bool block_draft) {
        if (cur <= 0) cur = max_depth;
        cur = std::min(cur, max_depth);
        if (iters < 4) return cur; // warmup at the caller's depth
        // Exploration probe: slot j's acceptance is only observable on
        // iterations that actually draft past it, so a purely greedy policy
        // seals itself — once it drops to depth k it can never learn that a
        // deeper slot improved (or that its pessimistic prior was wrong).
        // One max-depth iteration every kProbeEvery iterations keeps every
        // slot's estimate honest in both directions; bounded cost, and the
        // probe does not move `cur`.
        if (since_probe >= kProbeEvery && max_depth > cur) {
            since_probe = 0;
            return max_depth;
        }
        int best = cur;
        double best_rate = expected_tokens(cur) / cycle_ms(cur, block_draft);
        for (int k = 1; k <= max_depth; ++k) {
            if (k == cur) continue;
            const double r = expected_tokens(k) / cycle_ms(k, block_draft);
            if (r > best_rate * 1.03) { best_rate = r; best = k; }
        }
        cur = best;
        return cur;
    }
};

std::vector<int32_t> Qwen4Engine::generate_greedy_mtp(
    int32_t first_token, int n_tokens, int n_draft, MtpStats & out_stats)
{
    const bool has_df2 = dflash2_.is_loaded();
    const bool has_mtp = layers_.size() > gguf_.config().n_layer_main();
    if (!has_df2 && !has_mtp) {
        throw std::runtime_error("generate_greedy_mtp called but neither DFlash2 nor MTP blk.40 is loaded");
    }
    const int max_d = has_df2 ? std::min(kMaxT - 1, dflash2_.config().block_size - 1) : 3;
    n_draft = std::max(1, std::min(max_d, n_draft));
    out_stats = {};

    // Wave 3: adaptive speculative depth (opt-in; fixed depth otherwise).
    const bool adaptive = opts_.adaptive_draft && max_d > 1;
    AdaptiveDraftCtl ctl;
    ctl.cur = n_draft;

    std::vector<int32_t> out;
    out.reserve(n_tokens);
    out.push_back(first_token);
    if (n_tokens <= 1) return out;

    HIP_CHECK(hipStreamSynchronize(stream_));
    auto t0 = std::chrono::steady_clock::now();

    int32_t cur_tok = first_token;
    if (!has_df2) {
        // Update blk.40 KV cell (pos_-1) with (h_{pos-1}, first_token) if prefill happened!
        if (pos_ >= 1) {
            (void)run_mtp_draft_step(first_token, d_prefill_h_prev_.as<float>(), pos_ - 1, nullptr, false);
        }
        // Seed trunk with first_token -> produces cur_tok & trunk hidden state d_h_nextn_[0]
        forward_trunk(&first_token, 1, true);
        cur_tok = argmax_trunk(0);
        HIP_CHECK(hipMemcpyAsync(d_h_mtp_a_.ptr, d_h_nextn_.ptr, 8192 * sizeof(float),
                                 hipMemcpyDeviceToDevice, stream_));
        out.push_back(cur_tok);
        out_stats.total_tokens = 1;
    }

    int32_t verify_buf[kMaxT];
    int32_t target_argmax[kMaxT];
    DFlash2DraftOut df_out;

    while ((int)out.size() < n_tokens) {
        const int rem = n_tokens - (int)out.size();
        const int k_draft = std::min(adaptive ? ctl.choose(max_d, has_df2) : n_draft, rem);
        const auto it_t0 = std::chrono::steady_clock::now();

        verify_buf[0] = cur_tok;
        if (has_df2) {
            auto td0 = std::chrono::steady_clock::now();
            run_dflash2_draft(cur_tok, pos_, k_draft, 0.0f, nullptr, df_out);
            if (profile_enabled_) {
                prof_.mtp_draft_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
                prof_.mtp_calls++;
            }
            for (int d = 0; d < k_draft; ++d) verify_buf[d + 1] = df_out.tokens[d];
        } else {
            float * h_in  = d_h_mtp_a_.as<float>();
            float * h_out = d_h_mtp_b_.as<float>();
            const int d_pos0 = pos_ - 1;
            for (int d = 0; d < k_draft; ++d) {
                auto td0 = std::chrono::steady_clock::now();
                int32_t next_d = run_mtp_draft_step(verify_buf[d], h_in, d_pos0 + d, h_out, true);
                if (profile_enabled_) {
                    prof_.mtp_draft_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
                    prof_.mtp_calls++;
                }
                verify_buf[d + 1] = next_d;
                std::swap(h_in, h_out);
            }
        }
        const auto it_t1 = std::chrono::steady_clock::now();
        out_stats.draft_proposed += k_draft;

        // 2. Single batched trunk verify pass (T = k_draft + 1) WITH per-token GDN+PLE snapshots + FUSED ARGMAX!
        const int T = k_draft + 1;
        const int saved_pos = pos_;
        const size_t saved_hist = token_history_.size();
        forward_trunk(verify_buf, T, true, false, /*argmax_only=*/true);
        out_stats.verify_calls++;

        // Zero-syscall coherent atomic poll for T fused-argmax winners (~1 us vs ~40 us hipStreamSynchronize!)
        poll_argmax_ready(T);
        std::memcpy(target_argmax, h_argmax_coh_.as<const int32_t>(), (size_t)T * sizeof(int32_t));
        const auto it_t2 = std::chrono::steady_clock::now();
        // Launch background frequency-guarded cache promotion on dma_stream_ -> overlaps 100% with blk.40 / DFlash2!
        promote_cached_experts_async(16);

        // 3. Exact greedy acceptance check (100% lossless!)
        int n_acc = 0;
        while (n_acc < k_draft && target_argmax[n_acc] == verify_buf[n_acc + 1]) {
            out_stats.acc_by_slot[n_acc]++;
            n_acc++;
        }
        out_stats.draft_accepted += n_acc;
        if (adaptive) {
            auto ms_between = [](const auto & a, const auto & b) {
                return std::chrono::duration<double, std::milli>(b - a).count();
            };
            ctl.observe(k_draft, n_acc, ms_between(it_t0, it_t1), ms_between(it_t1, it_t2), has_df2);
        }

        for (int a = 0; a < n_acc && (int)out.size() < n_tokens; ++a) {
            out.push_back(verify_buf[a + 1]);
            out_stats.total_tokens++;
        }
        cur_tok = target_argmax[n_acc];
        if ((int)out.size() < n_tokens) {
            out.push_back(cur_tok);
            out_stats.total_tokens++;
        }

        // 4. Update drafter state with committed tokens!
        if (has_df2) {
            dflash2_.inject_kv(d_dflash_taps_.as<float>(), n_acc + 1, saved_pos, stream_);
        } else {
            HIP_CHECK(hipMemcpyAsync(d_h_mtp_a_.ptr, d_h_nextn_.as<float>() + (size_t)n_acc * 8192,
                                     8192 * sizeof(float), hipMemcpyDeviceToDevice, stream_));
        }

        // 5. TRUE ZERO-COPY O(1) ring-slot rollback (0 bytes copied, 0.000 ms!)
        if (n_acc < k_draft) {
            restore_recurrent_snapshot(n_acc);
            pos_ = saved_pos + n_acc + 1;
            token_history_.resize(saved_hist + n_acc + 1);
        }
    }

    wait_pending_dma_on_stream();
    HIP_CHECK(hipStreamSynchronize(stream_));
    auto t1 = std::chrono::steady_clock::now();
    out_stats.decode_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return out;
}

namespace {

struct SparseDist {
    std::vector<std::pair<int32_t, float>> probs; // sorted by prob descending, sums to 1.0

    float prob_of(int32_t id) const {
        for (const auto & kv : probs) {
            if (kv.first == id) return kv.second;
        }
        return 0.0f;
    }

    int32_t sample(std::mt19937_64 & rng) const {
        if (probs.empty()) return 0;
        if (probs.size() == 1) return probs[0].first;
        std::uniform_real_distribution<float> ud(0.0f, 1.0f);
        float r = ud(rng);
        float cum = 0.0f;
        for (const auto & kv : probs) {
            cum += kv.second;
            if (r <= cum) return kv.first;
        }
        return probs.back().first;
    }
};

SparseDist build_dist_from_cands(
    std::vector<LogitCandidate> & cands,
    const SamplingParams & sp,
    const std::vector<uint8_t> & seen_mask)
{
    SparseDist out;
    if (cands.empty()) return out;

    const bool has_rep  = (sp.repeat_penalty != 1.0f);
    const bool has_pres = (sp.presence_penalty != 0.0f);
    if (has_rep || has_pres) {
        for (auto & c : cands) {
            if ((size_t)c.id < seen_mask.size() && seen_mask[c.id]) {
                if (has_rep) {
                    c.logit = (c.logit > 0.0f) ? (c.logit / sp.repeat_penalty) : (c.logit * sp.repeat_penalty);
                }
                if (has_pres) {
                    c.logit -= sp.presence_penalty;
                }
            }
        }
    }

    // Greedy after penalties
    if (sp.temp <= 0.0f) {
        auto best = std::max_element(cands.begin(), cands.end(),
                                     [](const auto & a, const auto & b) { return a.logit < b.logit; });
        out.probs.emplace_back(best->id, 1.0f);
        return out;
    }

    // Top-K partial sort
    size_t k = cands.size();
    if (sp.top_k > 0 && (size_t)sp.top_k < k) {
        k = (size_t)sp.top_k;
        std::partial_sort(cands.begin(), cands.begin() + k, cands.end(),
                          [](const auto & a, const auto & b) { return a.logit > b.logit; });
        cands.resize(k);
    } else {
        std::sort(cands.begin(), cands.end(),
                  [](const auto & a, const auto & b) { return a.logit > b.logit; });
    }

    const float inv_t = 1.0f / sp.temp;
    const float max_l = cands[0].logit;
    double sum = 0.0;
    out.probs.resize(cands.size());
    for (size_t i = 0; i < cands.size(); ++i) {
        float p = std::exp((cands[i].logit - max_l) * inv_t);
        out.probs[i] = {cands[i].id, p};
        sum += p;
    }
    if (sum <= 0.0) {
        out.probs.assign(1, {cands[0].id, 1.0f});
        return out;
    }
    const float inv_sum = (float)(1.0 / sum);
    for (auto & kv : out.probs) kv.second *= inv_sum;

    // Min-P filter
    if (sp.min_p > 0.0f && out.probs.size() > 1) {
        const float cutoff = sp.min_p * out.probs[0].second;
        size_t keep = 1;
        while (keep < out.probs.size() && out.probs[keep].second >= cutoff) ++keep;
        out.probs.resize(keep);
    }

    // Top-P (nucleus) filter
    if (sp.top_p > 0.0f && sp.top_p < 1.0f && out.probs.size() > 1) {
        float cum = 0.0f;
        size_t keep = 0;
        for (; keep < out.probs.size(); ++keep) {
            cum += out.probs[keep].second;
            if (cum >= sp.top_p && keep + 1 >= 1) {
                ++keep;
                break;
            }
        }
        out.probs.resize(std::max<size_t>(1, keep));
    }

    // Renormalize
    double rsum = 0.0;
    for (const auto & kv : out.probs) rsum += kv.second;
    if (rsum > 0.0) {
        const float inv_r = (float)(1.0 / rsum);
        for (auto & kv : out.probs) kv.second *= inv_r;
    }
    return out;
}

int32_t sample_residual(const SparseDist & p, const SparseDist & q, std::mt19937_64 & rng) {
    std::vector<std::pair<int32_t, float>> diff;
    diff.reserve(p.probs.size());
    double sum = 0.0;
    for (const auto & kv : p.probs) {
        float r = kv.second - q.prob_of(kv.first);
        if (r > 0.0f) {
            diff.emplace_back(kv.first, r);
            sum += r;
        }
    }
    if (sum <= 0.0 || diff.empty()) return p.sample(rng);
    std::uniform_real_distribution<float> ud(0.0f, (float)sum);
    float u = ud(rng);
    float cum = 0.0f;
    for (const auto & kv : diff) {
        cum += kv.second;
        if (u <= cum) return kv.first;
    }
    return diff.back().first;
}

} // namespace

GenerateResult Qwen4Engine::generate_stream(
    const std::vector<int32_t> & prompt_tokens,
    int max_tokens,
    int n_draft,
    const SamplingParams & sp,
    const std::vector<int32_t> & stop_tokens,
    const std::function<bool(int32_t)> & on_token,
    const std::atomic<bool> * cancel_flag)
{
    GenerateResult res;
    if (prompt_tokens.empty()) return res;

    const auto & cfg = gguf_.config();
    const int V_full = (int)cfg.n_vocab;
    const bool has_mtp = (layers_.size() > cfg.n_layer_main());
    const bool use_ic  = opts_.use_ic_draft_head && (draft_vocab_active_ > 0) && !h_vocab_perm_.empty();
    const int V_draft  = use_ic ? draft_vocab_active_ : V_full;
    const std::vector<int32_t> * full_map_ptr  = h_vocab_perm_.empty() ? nullptr : &h_vocab_perm_;
    const std::vector<int32_t> * draft_map_ptr = use_ic ? &h_vocab_perm_ : full_map_ptr;
    const bool pure_greedy = (sp.temp <= 0.0f) && (sp.presence_penalty == 0.0f) && (sp.repeat_penalty == 1.0f);

    if ((int)prompt_tokens.size() >= opts_.max_ctx - 8) {
        throw std::runtime_error("Prompt length exceeds engine max_ctx");
    }

    auto is_stop = [&](int32_t id) {
        for (int32_t s : stop_tokens) if (s == id) return true;
        return false;
    };
    auto is_cancelled = [&]() {
        return cancel_flag != nullptr && cancel_flag->load(std::memory_order_relaxed);
    };

    std::mt19937_64 rng(sp.seed != 0 ? sp.seed : std::random_device{}());
    std::uniform_real_distribution<float> ud01(0.0f, 1.0f);

    // Track seen tokens for presence/repeat penalties
    std::vector<uint8_t> seen_mask;
    const bool need_seen = (sp.presence_penalty != 0.0f || sp.repeat_penalty != 1.0f);
    if (need_seen) {
        seen_mask.assign((size_t)V_full, 0);
        for (int32_t t : prompt_tokens) {
            if (t >= 0 && t < V_full) seen_mask[t] = 1;
        }
    }

    // Helper: extract SparseDist for T rows from d_logits_[0..T-1] using fast GPU candidate filter
    std::vector<float> host_full_fallback;
    auto extract_dists = [&](int T_rows, int V_dim, SparseDist * out_dists,
                             const std::vector<int32_t> * id_map = nullptr) {
        const float margin = std::max(18.0f, 16.0f * std::max(sp.temp, 1.0f) + std::fabs(sp.presence_penalty) + 2.0f);
        launch_logit_candidates_f32(d_logits_.as<float>(), V_dim, T_rows, margin, kMaxCands,
                                    d_argmax_id_.as<int32_t>(), d_max_val_.as<float>(),
                                    d_cands_.as<LogitCandidate>(), d_cand_cnts_.as<uint32_t>(), stream_);
        HIP_CHECK(hipMemcpyAsync(h_cand_cnts_pin_.ptr, d_cand_cnts_.ptr,
                                 (size_t)T_rows * sizeof(uint32_t), hipMemcpyDeviceToHost, stream_));
        HIP_CHECK(hipStreamSynchronize(stream_));
        const uint32_t * cnts = h_cand_cnts_pin_.as<uint32_t>();

        std::vector<LogitCandidate> cands;
        for (int t = 0; t < T_rows; ++t) {
            if (cnts[t] > 0 && (int)cnts[t] <= kMaxCands) {
                HIP_CHECK(hipMemcpy(h_cands_pin_.as<LogitCandidate>() + (size_t)t * kMaxCands,
                                    d_cands_.as<LogitCandidate>() + (size_t)t * kMaxCands,
                                    (size_t)cnts[t] * sizeof(LogitCandidate), hipMemcpyDeviceToHost));
                cands.assign(h_cands_pin_.as<LogitCandidate>() + (size_t)t * kMaxCands,
                             h_cands_pin_.as<LogitCandidate>() + (size_t)t * kMaxCands + cnts[t]);
            } else {
                // Rare flat-distribution overflow fallback: read full row
                host_full_fallback.resize((size_t)V_dim);
                HIP_CHECK(hipMemcpy(host_full_fallback.data(),
                                    d_logits_.as<float>() + (size_t)t * V_dim,
                                    (size_t)V_dim * sizeof(float), hipMemcpyDeviceToHost));
                cands.resize((size_t)V_dim);
                for (int i = 0; i < V_dim; ++i) cands[i] = {i, host_full_fallback[i]};
            }
            if (id_map != nullptr) {
                for (auto & c : cands) {
                    if (c.id >= 0 && c.id < (int)id_map->size()) c.id = (*id_map)[c.id];
                }
            }
            out_dists[t] = build_dist_from_cands(cands, sp, seen_mask);
        }
    };

    // 1. Multi-turn prefix KV reuse (exact match on token_history_ with strict extension!)
    int n_reused = 0;
    const int P = (int)prompt_tokens.size();
    if (pos_ > 0 && pos_ == (int)token_history_.size() && P > pos_) {
        bool match = true;
        for (int i = 0; i < pos_; ++i) {
            if (token_history_[i] != prompt_tokens[i]) { match = false; break; }
        }
        if (match) n_reused = pos_;
    }

    auto tp0 = std::chrono::steady_clock::now();
    if (n_reused == 0) {
        reset_kv_and_state();
    }
    const int n_to_prefill = P - n_reused;
    prefill_range(prompt_tokens.data() + n_reused, n_to_prefill);
    auto tp1 = std::chrono::steady_clock::now();

    res.n_prompt_total  = P;
    res.n_prompt_reused = n_reused;
    res.prefill_ms      = std::chrono::duration<double, std::milli>(tp1 - tp0).count();

    if (max_tokens <= 0 || is_cancelled()) return res;

    // Sample first generated token from the last prompt token's logits (always placed in d_logits_[0] by prefill_range)!
    auto td0 = std::chrono::steady_clock::now();
    const int last_row = 0;
    int32_t cur_tok = 0;
    if (pure_greedy) {
        cur_tok = argmax_trunk(last_row);
    } else {
        SparseDist d0;
        extract_dists(1, V_full, &d0, full_map_ptr);
        cur_tok = d0.sample(rng);
    }

    auto emit_tok = [&](int32_t tok) -> bool {
        if (is_stop(tok)) {
            res.finish_reason = "stop";
            return false;
        }
        res.tokens.push_back(tok);
        res.n_gen++;
        res.mtp.total_tokens++;
        if (need_seen && tok >= 0 && tok < V_full) seen_mask[tok] = 1;
        if (on_token && !on_token(tok)) {
            res.finish_reason = "stop";
            return false;
        }
        if (res.n_gen >= max_tokens) {
            res.finish_reason = "length";
            return false;
        }
        return true;
    };

    if (!emit_tok(cur_tok)) {
        res.decode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
        return res;
    }

    // Seed d_h_mtp_a_ with h_{pos_ - 1} (already stored in d_prefill_h_prev_ by prefill_range!)
    const bool has_df2 = dflash2_.is_loaded();
    if (has_mtp) {
        HIP_CHECK(hipMemcpyAsync(d_h_mtp_a_.ptr, d_prefill_h_prev_.ptr, 8192 * sizeof(float),
                                 hipMemcpyDeviceToDevice, stream_));
    }

    const bool use_spec = (has_mtp || has_df2) && (n_draft > 0);
    const int max_draft = has_df2
        ? std::max(0, std::min(std::min(kMaxT - 1, dflash2_.config().block_size - 1), n_draft))
        : std::max(0, std::min(3, n_draft));

    // Wave 3: adaptive speculative depth (opt-in; fixed depth otherwise).
    const bool adaptive = use_spec && opts_.adaptive_draft && max_draft > 1;
    AdaptiveDraftCtl ctl;
    ctl.cur = max_draft;

    int32_t verify_buf[kMaxT];
    int32_t target_argmax[kMaxT];
    SparseDist draft_dists[kMaxT];
    SparseDist target_dists[kMaxT];
    DFlash2DraftOut df_out;

    while (res.n_gen < max_tokens && !is_cancelled()) {
        if (pos_ + kMaxT >= opts_.max_ctx) {
            res.finish_reason = "length";
            break;
        }

        if (!use_spec) {
            // Standard T=1 decode
            const int saved_p = pos_;
            forward_trunk(&cur_tok, 1, true, false, /*argmax_only=*/pure_greedy);
            if (has_df2) {
                dflash2_.inject_kv(d_dflash_taps_.as<float>(), 1, saved_p, stream_);
            } else if (has_mtp) {
                HIP_CHECK(hipMemcpyAsync(d_prefill_h_prev_.ptr, d_h_nextn_.ptr, 8192 * sizeof(float),
                                         hipMemcpyDeviceToDevice, stream_));
            }
            if (pure_greedy) {
                poll_argmax_ready(1);
                cur_tok = h_argmax_coh_.as<const int32_t>()[0];
            } else {
                extract_dists(1, V_full, target_dists, full_map_ptr);
                cur_tok = target_dists[0].sample(rng);
            }
            promote_cached_experts_async(6);
            if (!emit_tok(cur_tok)) break;
            continue;
        }

        // Speculative Decode: DFlash2 (1..7) OR blk.40 MTP (1..3)
        const int rem_toks = max_tokens - res.n_gen;
        const int k_draft  = std::min(adaptive ? ctl.choose(max_draft, has_df2) : max_draft, rem_toks);
        const auto it_t0 = std::chrono::steady_clock::now();

        verify_buf[0] = cur_tok;
        if (has_df2) {
            const bool stoch_df2 = (!pure_greedy && sp.temp > 0.0f);
            run_dflash2_draft(cur_tok, pos_, k_draft, stoch_df2 ? sp.temp : 0.0f,
                              stoch_df2 ? &rng : nullptr, df_out);
            for (int d = 0; d < k_draft; ++d) {
                verify_buf[d + 1] = df_out.tokens[d];
                if (!pure_greedy) {
                    if (stoch_df2) {
                        draft_dists[d].probs = std::move(df_out.q_dists[d]);
                    } else {
                        draft_dists[d].probs.assign(1, {verify_buf[d + 1], 1.0f});
                    }
                }
            }
        } else {
            float * h_in  = d_h_mtp_a_.as<float>();
            float * h_out = d_h_mtp_b_.as<float>();
            const int d_pos0 = pos_ - 1;
            for (int d = 0; d < k_draft; ++d) {
                int32_t next_d = run_mtp_draft_step(verify_buf[d], h_in, d_pos0 + d, h_out, true, !pure_greedy);
                if (!pure_greedy) {
                    extract_dists(1, V_draft, &draft_dists[d], draft_map_ptr);
                    next_d = draft_dists[d].sample(rng);
                }
                verify_buf[d + 1] = next_d;
                std::swap(h_in, h_out);
            }
        }
        const auto it_t1 = std::chrono::steady_clock::now();
        res.mtp.draft_proposed += k_draft;

        const int T = k_draft + 1;
        const int saved_pos  = pos_;
        const size_t saved_hist = token_history_.size();
        forward_trunk(verify_buf, T, true, false, /*argmax_only=*/pure_greedy);
        res.mtp.verify_calls++;

        int n_acc = 0;
        int32_t bonus_tok = 0;

        if (pure_greedy) {
            poll_argmax_ready(T);
            std::memcpy(target_argmax, h_argmax_coh_.as<const int32_t>(), (size_t)T * sizeof(int32_t));
            promote_cached_experts_async(16);

            while (n_acc < k_draft && target_argmax[n_acc] == verify_buf[n_acc + 1]) {
                res.mtp.acc_by_slot[n_acc]++;
                n_acc++;
            }
            bonus_tok = target_argmax[n_acc];
        } else {
            extract_dists(T, V_full, target_dists, full_map_ptr);
            promote_cached_experts_async(16);
            bool rejected = false;
            for (int d = 0; d < k_draft; ++d) {
                const int32_t cand = verify_buf[d + 1];
                const float p_val = target_dists[d].prob_of(cand);
                const float q_val = draft_dists[d].prob_of(cand);
                if (q_val > 0.0f && ud01(rng) * q_val <= p_val) {
                    res.mtp.acc_by_slot[n_acc]++;
                    n_acc++;
                } else {
                    bonus_tok = sample_residual(target_dists[d], draft_dists[d], rng);
                    rejected = true;
                    break;
                }
            }
            if (!rejected) {
                bonus_tok = target_dists[k_draft].sample(rng);
            }
        }
        const auto it_t2 = std::chrono::steady_clock::now();
        res.mtp.draft_accepted += n_acc;
        if (adaptive) {
            auto ms_between = [](const auto & a, const auto & b) {
                return std::chrono::duration<double, std::milli>(b - a).count();
            };
            ctl.observe(k_draft, n_acc, ms_between(it_t0, it_t1), ms_between(it_t1, it_t2), has_df2);
        }

        // Emit accepted draft tokens + bonus token one by one (stopping immediately on EOS / stop / cancel!)
        bool keep_going = true;
        int committed_idx = n_acc; // index inside [0..T-1] of last trunk-processed token to retain
        for (int a = 0; a < n_acc; ++a) {
            if (!emit_tok(verify_buf[a + 1])) {
                // Stopped at verify_buf[a+1]: retain trunk state up through verify_buf[a] (index a)!
                committed_idx = a;
                keep_going = false;
                break;
            }
        }
        if (keep_going) {
            cur_tok = bonus_tok;
            if (!emit_tok(cur_tok)) {
                keep_going = false;
            }
        }

        // Update drafter state with committed tokens!
        if (has_df2) {
            dflash2_.inject_kv(d_dflash_taps_.as<float>(), committed_idx + 1, saved_pos, stream_);
        } else {
            HIP_CHECK(hipMemcpyAsync(d_h_mtp_a_.ptr, d_h_nextn_.as<float>() + (size_t)committed_idx * 8192,
                                     8192 * sizeof(float), hipMemcpyDeviceToDevice, stream_));
            HIP_CHECK(hipMemcpyAsync(d_prefill_h_prev_.ptr, d_h_mtp_a_.ptr,
                                     8192 * sizeof(float), hipMemcpyDeviceToDevice, stream_));
        }

        if (committed_idx < k_draft) {
            restore_recurrent_snapshot(committed_idx);
            pos_ = saved_pos + committed_idx + 1;
            token_history_.resize(saved_hist + committed_idx + 1);
        }

        if (!keep_going) break;
    }

    wait_pending_dma_on_stream();
    HIP_CHECK(hipStreamSynchronize(stream_));
    res.decode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
    res.mtp.decode_ms = res.decode_ms;
    return res;
}

} // namespace qwen4
