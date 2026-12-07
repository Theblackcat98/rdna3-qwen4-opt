#pragma once

#include "qwen4/hip_check.hpp"
#include "qwen4/types.hpp"

#include <hip/hip_runtime.h>
#include <cstdint>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace qwen4 {

struct DFlash2Config {
    int   n_layer          = 5;
    int   n_embd           = 2048;
    int   n_ff             = 6144;
    int   n_head           = 16;
    int   n_head_kv        = 2;
    int   head_dim         = 128;
    int   rope_dim         = 128;
    float rope_freq_base   = 10000000.0f;
    float rms_norm_eps     = 1e-6f;
    int   block_size       = 8;
    int   conv_kernel_size = 2;
    int   conv_group_size  = 16;
    int   selector_rank    = 256;
    int   selector_top_k   = 16;
    int   sliding_window   = 2048;
    bool  causal           = true;
    int   mask_token_id    = 248077;
    float logit_scale      = 1.0f;
    std::vector<int> target_layers; // e.g. [20, 24, 28, 32, 36]
};

struct DFlash2DraftOut {
    std::vector<int32_t> tokens; // length n_draft
    // When stochastic (temp > 0), exact top-K (token_id, prob) distribution for each draft step (0..n_draft-1)
    std::vector<std::vector<std::pair<int32_t, float>>> q_dists;
};

// HIP kernel launch declarations (implemented in kernels_dflash2.hip)
void launch_hc_stream_mean(
    const float * res_hc, float * taps_out,
    int T, int H, int n_taps, int tap_idx, hipStream_t stream);

void launch_dflash2_conv(
    const float * hidden, const float * dyn, const float * base,
    const float * residual, float * out_f32, BlockQ8_1 * out_q8,
    int B, int H, int kernel_size, int group_size, int side, hipStream_t stream);

void launch_dflash2_kv_prep_store(
    const float * k_in, const float * v_in, const float * k_norm_w,
    uint16_t * k_ring_f16, uint16_t * v_ring_f16,
    int pos0, int T, int n_head_kv, int head_dim, int swa_window,
    float rope_base, float eps, hipStream_t stream);

void launch_dflash2_qkv_prep(
    float * q_io, float * k_io,
    const float * q_norm_w, const float * k_norm_w,
    int pos0, int B, int n_head, int n_head_kv, int head_dim,
    float rope_base, float eps, hipStream_t stream);

void launch_dflash2_causal_swa_attn(
    const float * q_blk, const float * k_blk, const float * v_blk,
    const uint16_t * k_ring_f16, const uint16_t * v_ring_f16,
    BlockQ8_1 * out_q8,
    int pos0, int kv_valid_start, int B,
    int n_head, int n_head_kv, int head_dim, int swa_window, bool causal,
    hipStream_t stream);

void launch_dflash2_top16_logits(
    const float * logits, int V, int M_pred, const int32_t * id_map,
    float * stage1_vals, int32_t * stage1_ids,
    int32_t * out_ids, float * out_vals, hipStream_t stream);

// Self-contained DFlash2 Block-Diffusion Speculative Drafter for Qwen4-35B-A3B.
// Keeps 5 transformer layers (~270 MiB) + FP16 SWA-2048 ring KV (10 MiB) on GPU,
// and CPU-mmaps selector_predecessor/selector_successor (129 MiB -> 0 MiB VRAM, <15 us CPU walk!).
class DFlash2Model {
public:
    DFlash2Model() = default;
    ~DFlash2Model();

    DFlash2Model(const DFlash2Model &) = delete;
    DFlash2Model & operator=(const DFlash2Model &) = delete;

    void load(const std::string & gguf_path);
    void close();
    void reset(hipStream_t stream = nullptr);

    bool is_loaded() const { return loaded_; }
    const DFlash2Config & config() const { return cfg_; }
    int kv_len() const { return kv_len_; }

    // Inject target hidden-state taps [n_tokens, n_taps * n_embd] starting at target position `pos0`.
    // Safe to call with any n_tokens >= 1 (chunks internally, only injects last min(n_tokens, swa_window)).
    void inject_kv(const float * d_taps, int n_tokens, int pos0, hipStream_t stream);

    // Draft `n_draft` (1..block_size-1) tokens in ONE parallel 5-layer diffusion pass + CPU lattice walk!
    // `d_block_embd` is [n_draft+1, n_embd] FP32 gathered from target's token_embd for [anchor_tok, MASK, ...].
    // `d_lm_head` is target's LM head weight (either full 248K or smart 64K) of type `lm_head_type`.
    void draft_block(
        int32_t anchor_tok,
        int pos0,
        int n_draft,
        const float * d_block_embd,
        GgmlType lm_head_type,
        const void * d_lm_head,
        int lm_head_vocab,
        const int32_t * d_id_map,
        float * d_logits_scratch, // caller's [>= n_draft, lm_head_vocab] FP32 scratch
        float temp,               // <= 0.0f for greedy, > 0.0f for stochastic (populates out.q_dists)
        std::mt19937_64 * rng,
        DFlash2DraftOut & out,
        hipStream_t stream);

    // Roll back logical kv_len_ (e.g., on prefix reset or synthetic ctx jump)
    void set_kv_len(int pos) { kv_len_ = pos; kv_valid_start_ = pos; }

private:
    struct Layer {
        DeviceBuffer attn_norm;       // F32 [2048]
        DeviceBuffer attn_conv_base;  // F32 [2048, 2, 2]
        DeviceBuffer attn_conv_proj;  // [2048, 512]
        GgmlType     attn_conv_type = GgmlType::Q8_0;
        DeviceBuffer wq, wk, wv, wo;
        GgmlType     wq_type = GgmlType::Q8_0;
        GgmlType     wk_type = GgmlType::Q8_0;
        GgmlType     wv_type = GgmlType::Q8_0;
        GgmlType     wo_type = GgmlType::Q8_0;
        DeviceBuffer attn_q_norm;     // F32 [128]
        DeviceBuffer attn_k_norm;     // F32 [128]

        DeviceBuffer ffn_norm;        // F32 [2048]
        DeviceBuffer ffn_conv_base;   // F32 [2048, 2, 2]
        DeviceBuffer ffn_conv_proj;   // [2048, 512]
        GgmlType     ffn_conv_type = GgmlType::Q8_0;
        DeviceBuffer ffn_gate, ffn_up, ffn_down;
        GgmlType     ffn_gate_type = GgmlType::Q8_0;
        GgmlType     ffn_down_type = GgmlType::Q8_0;

        // FP16 SWA ring KV cache: [sliding_window, n_head_kv, head_dim]
        DeviceBuffer k_ring;
        DeviceBuffer v_ring;
    };

    static constexpr int kInjectChunk = 256;
    static constexpr int kMaxBlock    = 16;

    bool          loaded_ = false;
    DFlash2Config cfg_;

    // Single-file mmap (kept open for CPU-mmapped selector_predecessor & selector_successor!)
    int      fd_        = -1;
    void *   mmap_base_ = nullptr;
    size_t   file_size_ = 0;

    // Encoder fusion + final norm + selector_hidden (on GPU)
    DeviceBuffer d_fc_;
    GgmlType     fc_type_ = GgmlType::Q8_0;
    DeviceBuffer d_enc_norm_;
    DeviceBuffer d_out_norm_;
    DeviceBuffer d_sel_hidden_;
    GgmlType     sel_hidden_type_ = GgmlType::Q8_0;

    // CPU-mmapped selector embedding tables (0 MiB VRAM!)
    const void * h_sel_prev_       = nullptr;
    GgmlType     sel_prev_type_    = GgmlType::Q8_0;
    size_t       sel_prev_row_b_   = 0;
    int          sel_vocab_        = 0;
    const void * h_sel_next_       = nullptr;
    GgmlType     sel_next_type_    = GgmlType::Q8_0;
    size_t       sel_next_row_b_   = 0;

    std::vector<Layer> layers_;

    // Persistent GPU scratch buffers (all pre-allocated at load -> ~12 MiB total!)
    DeviceBuffer d_inj_taps_q8_;   // [kInjectChunk, n_taps*2048/32] BlockQ8_1
    DeviceBuffer d_inj_fc_out_;    // [kInjectChunk, 2048] F32
    DeviceBuffer d_inj_g_q8_;      // [kInjectChunk, 64] BlockQ8_1
    DeviceBuffer d_inj_k_;         // [kInjectChunk, 256] F32
    DeviceBuffer d_inj_v_;         // [kInjectChunk, 256] F32

    DeviceBuffer d_inpL_;          // [kMaxBlock, 2048] F32
    DeviceBuffer d_norm_f32_;      // [kMaxBlock, 2048] F32
    DeviceBuffer d_norm_q8_;       // [kMaxBlock, 64] BlockQ8_1
    DeviceBuffer d_conv_dyn_;      // [kMaxBlock, 512] F32
    DeviceBuffer d_conv_q8_;       // [kMaxBlock, 64] BlockQ8_1
    DeviceBuffer d_q_blk_;         // [kMaxBlock, 2048] F32
    DeviceBuffer d_k_blk_;         // [kMaxBlock, 256] F32
    DeviceBuffer d_v_blk_;         // [kMaxBlock, 256] F32
    DeviceBuffer d_attn_q8_;       // [kMaxBlock, 64] BlockQ8_1
    DeviceBuffer d_branch_f32_;    // [kMaxBlock, 2048] F32
    DeviceBuffer d_ffn_mid_q8_;    // [kMaxBlock, 6144/32] BlockQ8_1
    DeviceBuffer d_gate_;          // [kMaxBlock, 256] F32

    DeviceBuffer d_top_s1_vals_;   // [kMaxBlock, 64 * 16] F32
    DeviceBuffer d_top_s1_ids_;    // [kMaxBlock, 64 * 16] int32
    DeviceBuffer d_top_ids_;       // [kMaxBlock, 16] int32
    DeviceBuffer d_top_vals_;      // [kMaxBlock, 16] F32

    PinnedBuffer h_top_ids_pin_;   // [kMaxBlock, 16] int32
    PinnedBuffer h_top_vals_pin_;  // [kMaxBlock, 16] F32
    PinnedBuffer h_gate_pin_;      // [kMaxBlock, 256] F32

    int kv_len_         = 0; // exclusive upper bound of injected positions
    int kv_valid_start_ = 0; // earliest valid injected position in ring
};

} // namespace qwen4
