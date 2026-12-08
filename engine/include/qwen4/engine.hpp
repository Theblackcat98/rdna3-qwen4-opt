#pragma once

#include "qwen4/dflash2.hpp"
#include "qwen4/gguf.hpp"
#include "qwen4/hip_check.hpp"
#include "qwen4/kernels.hpp"
#include "qwen4/vram_guard.hpp"

#include <hip/hip_runtime.h>
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace qwen4 {

struct EngineOptions {
    int         max_ctx          = 65536;
    KvQuantType kv_type          = KvQuantType::Q4_0;
    bool        enable_mtp       = true;
    std::string dflash2_path;             // Optional DFlash2 GGUF path (auto-disables blk.40 MTP & enables T=1..8!)
    int         max_draft_tokens = 0;     // 0 = auto (7 for DFlash2, 3 for MTP); >0 saves GDN snapshot VRAM!
    bool        adaptive_draft   = false; // Wave 3: pick speculative depth per-iteration from measured acceptance + cycle costs
    bool        use_ic_draft_head= true;  // 64K exact-quant Smart Infinity-Cache draft LM head (all special + top code/English!)
    int         draft_vocab_size = 65536;
    size_t      vram_margin_mib  = 1792;  // Keep >= 1.75 GiB free for GNOME Wayland
    int         force_resident_moe = -1;  // -1 = auto from VramGuard; >=0 = override
};

struct EngineStats {
    int    n_resident_moe_layers = 0;
    int    n_cached_moe_layers   = 0;
    int    moe_cache_slots       = 0;
    size_t vram_allocated_mib    = 0;
    size_t sysfs_vram_used_mib   = 0;
    uint64_t moe_cache_hits      = 0;
    uint64_t moe_cache_misses    = 0;
};

struct ProfileBreakdown {
    double resident_ms   = 0.0;
    double cached_ms     = 0.0;
    double cached_pre_ms = 0.0;
    double cached_dma_ms = 0.0;
    double cached_post_ms= 0.0;
    double head_ms       = 0.0;
    double cpu_gather_ms = 0.0;
    double mtp_draft_ms  = 0.0;
    double rollback_ms   = 0.0;
    uint64_t trunk_calls = 0;
    uint64_t mtp_calls   = 0;
    uint64_t layer_hits[40]   = {};
    uint64_t layer_misses[40] = {};
};

struct MtpStats {
    uint64_t total_tokens      = 0;
    uint64_t draft_proposed    = 0;
    uint64_t draft_accepted    = 0;
    uint64_t verify_calls      = 0;
    uint64_t acc_by_slot[8]    = {};
    double   decode_ms         = 0.0;
};

struct SamplingParams {
    float    temp             = 1.0f;  // <= 0.0f = exact greedy
    float    top_p            = 0.95f;
    int      top_k            = 20;
    float    min_p            = 0.0f;
    float    presence_penalty = 0.0f;
    float    repeat_penalty   = 1.0f;
    uint64_t seed             = 0;     // 0 = random_device
};

struct GenerateResult {
    std::vector<int32_t> tokens;
    int         n_prompt_total   = 0;
    int         n_prompt_reused  = 0;
    int         n_gen            = 0;
    double      prefill_ms       = 0.0;
    double      decode_ms        = 0.0;
    MtpStats    mtp;
    std::string finish_reason    = "stop"; // "stop" | "length"
};

// Complete bespoke C++20/HIP RDNA3 (gfx1100) inference engine for Qwen4-35B-A3B.
class Qwen4Engine {
public:
    Qwen4Engine() = default;
    ~Qwen4Engine();

    Qwen4Engine(const Qwen4Engine &) = delete;
    Qwen4Engine & operator=(const Qwen4Engine &) = delete;

    void load(const std::string & first_shard_path, const EngineOptions & opts = {});
    void reset_kv_and_state();

    // Advance trunk by T tokens (1 <= T <= kPrefillT) starting at current pos_.
    // If compute_logits is true, computes full 248,320 logits into d_logits_ (or fused argmax into d_argmax_id_ when argmax_only=true).
    // If logits_last_only is true (or T > kMaxT), computes ONLY token (T-1)'s logits into d_logits_[0].
    // Advances pos_ by T and appends tokens to token_history_.
    void forward_trunk(const int32_t * tokens, int T, bool compute_logits = true,
                       bool logits_last_only = false, bool argmax_only = false);

    // Prefill an arbitrary-length prompt in fast batched chunks up to kPrefillT=256 (computes logits for final token into row 0).
    void prefill(const std::vector<int32_t> & prompt_tokens);

    // Copy logits for token index `tok_idx` (0..T-1) of the last forward_trunk() call to host.
    void get_logits(std::vector<float> & out, int tok_idx = 0) const;

    // Argmax over last forward_trunk()'s logits for token index `tok_idx` (0..T-1).
    int32_t argmax_trunk(int tok_idx = 0);

    // Generate `n_tokens` greedily without MTP (T=1 baseline).
    std::vector<int32_t> generate_greedy_t1(int32_t first_token, int n_tokens, double & out_ms);

    // Generate `n_tokens` greedily with NextN MTP speculative decoding (n_draft = 1..3).
    // 100% lossless exact greedy equivalence to T=1!
    std::vector<int32_t> generate_greedy_mtp(int32_t first_token, int n_tokens, int n_draft, MtpStats & out_stats);

    // Full streaming generation with multi-turn prefix KV reuse, greedy or lossless stochastic MTP sampling,
    // stop-token checking, and cancellation. `on_token(tok)` returns false to stop generation early (e.g. stop string or disconnect).
    GenerateResult generate_stream(
        const std::vector<int32_t> & prompt_tokens,
        int max_tokens,
        int n_draft,
        const SamplingParams & sp,
        const std::vector<int32_t> & stop_tokens,
        const std::function<bool(int32_t)> & on_token,
        const std::atomic<bool> * cancel_flag = nullptr);

    // Enable/disable hipGraph capture for the resident trunk layers (T=1..4)
    void set_use_hip_graph(bool enable);
    bool use_hip_graph() const { return use_hip_graph_; }

    // Set artificial starting position (for 256K long-context synthetic KV benchmarking!)
    void set_synthetic_context_len(int ctx_len);

    int pos() const { return pos_; }
    bool has_dflash2() const { return dflash2_.is_loaded(); }
    const ModelConfig & config() const { return gguf_.config(); }
    const EngineStats & stats() const { return stats_; }
    void set_profile(bool enable) { profile_enabled_ = enable; prof_ = {}; }
    const ProfileBreakdown & profile() const { return prof_; }

private:
    struct LayerWeights {
        bool is_recurrent = true;
        bool is_ple       = false;
        bool moe_resident = false; // true = GPU VRAM, false = pinned RAM + LRU cache

        // Hyper-Connections
        DeviceBuffer hc_attn_norm;        // F32 [8192]
        DeviceBuffer hc_attn_down_inject; // [8192, 260] (any quant)
        DeviceBuffer hc_attn_up;          // [256, 8192] (any quant)
        GgmlType     hc_attn_down_type = GgmlType::Q8_0;
        GgmlType     hc_attn_up_type   = GgmlType::Q6_K;

        DeviceBuffer hc_ffn_norm;         // F32 [8192]
        DeviceBuffer hc_ffn_down_inject;
        DeviceBuffer hc_ffn_up;
        GgmlType     hc_ffn_down_type  = GgmlType::Q8_0;
        GgmlType     hc_ffn_up_type    = GgmlType::Q6_K;

        // GDN (30 layers)
        DeviceBuffer attn_qkv_gate;       // [2048, 12288] (any quant)
        GgmlType     attn_qkv_type     = GgmlType::Q5_K;
        DeviceBuffer ssm_conv1d;          // F32 [4, 8192]
        DeviceBuffer ssm_dt;              // F32 [32]
        DeviceBuffer ssm_a;               // F32 [32]
        DeviceBuffer ssm_beta_alpha;      // [2048, 64] (any quant)
        GgmlType     ssm_ba_type       = GgmlType::Q8_0;
        DeviceBuffer ssm_norm;            // F32 [128]
        DeviceBuffer ssm_out;             // [4096, 2048] (any quant)
        GgmlType     ssm_out_type      = GgmlType::Q8_0;

        // QSA (10 trunk + blk.40)
        DeviceBuffer attn_q;              // [2048, 8192] (any quant)
        DeviceBuffer attn_k;              // [2048, 512]
        DeviceBuffer attn_v;              // [2048, 512]
        DeviceBuffer attn_output;         // [4096, 2048]
        GgmlType     attn_q_type       = GgmlType::Q8_0;
        GgmlType     attn_k_type       = GgmlType::Q8_0;
        GgmlType     attn_v_type       = GgmlType::Q8_0;
        GgmlType     attn_out_type     = GgmlType::Q8_0;
        DeviceBuffer attn_q_norm;         // F32 [256]
        DeviceBuffer attn_k_norm;         // F32 [256]
        DeviceBuffer idx_q_proj;          // [2048, 512] (BF16 or quantized)
        DeviceBuffer idx_k_proj;          // [2048, 128]
        GgmlType     idx_q_type        = GgmlType::BF16;
        GgmlType     idx_k_type        = GgmlType::BF16;
        DeviceBuffer idx_q_norm;          // F32 [128]
        DeviceBuffer idx_k_norm;          // F32 [128]

        // Layer-1 PLE
        DeviceBuffer ple_key;             // [2048, 8192] (BF16 or quantized)
        DeviceBuffer ple_value;           // [2048, 2048]
        GgmlType     ple_key_type      = GgmlType::BF16;
        GgmlType     ple_val_type      = GgmlType::BF16;
        DeviceBuffer ple_norm_key;        // F32 [8192]
        DeviceBuffer ple_norm_query;      // F32 [8192]
        DeviceBuffer ple_norm_conv;       // F32 [8192]
        DeviceBuffer ple_conv1d;          // F16 [4, 8192]

        // MoE Router + Shared Expert
        DeviceBuffer ffn_gate_inp;        // FP16 [2048, 256] (halves VRAM & bandwidth!)
        DeviceBuffer ffn_gate_inp_shexp;  // F32 [2048]
        DeviceBuffer ffn_gate_shexp;      // [2048, 512] (any quant)
        DeviceBuffer ffn_up_shexp;        // [2048, 512]
        DeviceBuffer ffn_down_shexp;      // [512, 2048]
        GgmlType     shexp_gate_type   = GgmlType::Q8_0;
        GgmlType     shexp_down_type   = GgmlType::Q8_0;

        // MoE Experts: contiguous per-expert slabs [256][gate|up|down] in VRAM (resident trunk)
        // OR Non-Coherent Zero-Copy host slabs (cached trunk), OR separate Q4_0 tensors (blk.40 drafter)
        DeviceBuffer ffn_exps_slab_gpu;
        DeviceBuffer ffn_gate_exps_gpu;
        DeviceBuffer ffn_up_exps_gpu;
        DeviceBuffer ffn_down_exps_gpu;
        NonCoherentPinnedBuffer ffn_exps_slab_host;
        GgmlType     moe_gate_type     = GgmlType::IQ4_XS;
        GgmlType     moe_down_type     = GgmlType::Q4_K;
        size_t       gate_exp_bytes    = 0;
        size_t       up_exp_bytes      = 0;
        size_t       down_exp_bytes    = 0;
        size_t       slab_exp_bytes    = 0;
        size_t       moe_layer_bytes   = 0;
    };

    struct MtpExtraWeights {
        DeviceBuffer enorm;        // F32 [2048]
        DeviceBuffer hnorm;        // F32 [8192]
        DeviceBuffer eh_proj;      // [4096, 2048] (any quant)
        GgmlType     eh_proj_type      = GgmlType::Q5_K;
        DeviceBuffer hc_head_norm; // F32 [8192]
        DeviceBuffer hc_head_down; // [8192, 256]
        DeviceBuffer hc_head_up;   // [256, 8192]
        GgmlType     hc_head_down_type = GgmlType::Q5_K;
        GgmlType     hc_head_up_type   = GgmlType::Q5_K;
    };

    struct GdnState {
        DeviceBuffer conv_ring; // [n_state_slots, 3, 8192] F32 (unified ring: zero-copy O(1) rollback!)
        DeviceBuffer ssm_ring;  // [n_state_slots, 32, 128, 128] BF16 (FP32 compute, 2x less VRAM & state BW!)
    };

    struct QsaCache {
        DeviceBuffer k_cache;    // [2, max_ctx, 8 blocks] Q4_0 or Q8_0
        DeviceBuffer v_cache;    // [2, max_ctx, 8 blocks] Q4_0 or Q8_0
        DeviceBuffer k_raw_ring; // [16, 128] FP16
        DeviceBuffer k_pooled_q; // [max_ctx/4, 128] INT8 (8.0 MiB/layer @ 256K -> saves 87 MiB VRAM!)
        DeviceBuffer k_pooled_d; // [max_ctx/4] FP16 scales (128 KiB/layer @ 256K)
    };

    // GPU MoE Frequency-Guarded LRU Cache for non-resident layers (Single-Graph VRAM Table + Zero-Copy Fallback!)
    struct MoeLruCache {
        int n_slots = 0;
        int filled_slots = 0;
        size_t slab_bytes = 0; // max(gate+up+down) across non-resident layers (aligned to 256 B)

        DeviceBuffer d_slab_pool;  // [n_slots][slab_bytes]

        // Per-slot owner: (layer, expert) or (-1, -1)
        std::vector<int16_t> slot_layer;
        std::vector<int16_t> slot_expert;
        std::vector<uint64_t> slot_stamp;
        uint64_t clock_tick = 1;

        // Direct lookup: layer [0..39] x expert [0..255] -> slot index or -1
        int32_t lookup[40][256];
        // 2-hit admission filter: prevents 1-shot cold experts from evicting hot working set
        uint8_t miss_seen[40][256];

        void init(int slots, size_t max_slab_bytes);
        void reset();
        void invalidate_range(int start_slot, int count, const std::function<void(int, int)> & on_evict = nullptr);
        bool is_cached(int layer, int expert) const { return lookup[layer][expert] >= 0; }
        void touch_hit(int layer, int expert);
        int  allocate_or_evict(int layer, int expert, int & out_evicted_layer, int & out_evicted_expert);
    };

    // Internal helpers
    void upload_tensor(const std::string & name, DeviceBuffer & dst, GgmlType * out_type = nullptr);
    void load_tensor_pinned(const std::string & name, PinnedBuffer & dst);
    void gather_token_embd_cpu(const int32_t * tokens, int T, float * dst);
    void gather_ple_embd_cpu(const int32_t * tokens, int T, int pos0, float * dst);

    void run_hc_mix(
        const float * d_res_hc,
        const DeviceBuffer & w_norm, const DeviceBuffer & w_down, GgmlType down_type,
        const DeviceBuffer & w_up, GgmlType up_type,
        bool has_inject, int T, bool skip_norm = false);
    void run_layer(int il, int pos0, int T, bool is_mtp_layer = false,
                   const int32_t * d_pos0 = nullptr, bool save_snaps = false,
                   bool record_router_trace = false,
                   const float * next_attn_norm = nullptr, float * h_nextn_copy = nullptr);
    void run_layer_pre_router(int il, int pos0, int T, const int32_t * d_pos0, bool save_snaps,
                              bool record_router_trace = false, bool attn_norm_fused = false);
    void run_layer_shexp(int il, int T);
    void init_exp_slab_ptr_table();
    void wait_pending_dma_on_stream();
    void promote_cached_experts_async(int max_promotes);
    void prefetch_moe_layer_async(int il, int buf_idx);
    void prefill_mtp_chunk(int pos0, int chunk);
    int32_t run_mtp_draft_step(int32_t token, const float * d_h_in, int pos_mtp, float * d_h_out,
                               bool compute_logits = true, bool need_logits = false);
    void run_dflash2_draft(int32_t anchor_tok, int pos0, int n_draft, float temp,
                           std::mt19937_64 * rng, DFlash2DraftOut & out);
    void restore_recurrent_snapshot(int snap_idx);
    void poll_argmax_ready(int count);
    void invalidate_graphs();

    GgufModelFile gguf_;
    EngineOptions opts_;
    EngineStats   stats_;
    hipStream_t   stream_     = nullptr;
    hipStream_t   dma_stream_ = nullptr;
    hipEvent_t    ev_trunk_done_     = nullptr;
    hipEvent_t    ev_dma_            = nullptr;
    static constexpr int kMaxPrefillBufs = 12; // Wave 3: bulk-prefill DMA pipeline depth cap (actual depth is slab-pool-sized at runtime)
    hipEvent_t    ev_prefill_start_  = nullptr;
    hipEvent_t    ev_prefill_dma_[kMaxPrefillBufs] = {};
    hipEvent_t    ev_prefill_use_[kMaxPrefillBufs] = {};
    bool          dma_pending_       = false;
    int           last_cached_trace_T_ = 0;

    // Host mmap pointers for embeddings (zero VRAM cost, ANY GGML quant!)
    const void * h_tok_embd_      = nullptr;
    GgmlType     tok_embd_type_   = GgmlType::Q5_K;
    size_t       tok_row_bytes_   = 0;
    const void * h_ple_embd_      = nullptr;
    GgmlType     ple_embd_type_   = GgmlType::IQ4_NL;
    size_t       ple_head_bytes_  = 0;

    // Global head weights
    DeviceBuffer d_out_hc_norm_;   // F32 [8192]
    DeviceBuffer d_out_hc_down_;   // [8192, 256] (any quant)
    DeviceBuffer d_out_hc_up_;     // [256, 8192] (any quant)
    GgmlType     out_hc_down_type_ = GgmlType::Q8_0;
    GgmlType     out_hc_up_type_   = GgmlType::Q8_0;
    DeviceBuffer d_output_w_;      // [2048, 248320] (in-place permuted when IC draft head enabled: rows 0..dv-1 = draft vocab!)
    GgmlType     output_type_      = GgmlType::Q6_K;
    DeviceBuffer d_vocab_perm_;    // int32 [248320] (permuted row -> canonical vocab ID; empty when unpermuted)
    std::vector<int32_t> h_vocab_perm_;
    int          draft_vocab_active_ = 0;

    std::vector<LayerWeights> layers_; // 40 trunk + 1 optional blk.40 MTP
    MtpExtraWeights           mtp_w_;
    DFlash2Model              dflash2_;
    int                       tap_slot_for_layer_[40] = {};
    DeviceBuffer              d_dflash_taps_;     // [kPrefillT, n_taps * 2048] F32 (20 MiB when DFlash2 active)
    DeviceBuffer              d_dflash_embd_;     // [kMaxT, 2048] F32
    PinnedBuffer              h_dflash_embd_pin_; // [kMaxT, 2048] F32

    // Persistent States & Caches
    std::vector<GdnState> gdn_states_;      // indexed by layer 0..39 (non-empty for GDN)
    std::vector<QsaCache> qsa_caches_;      // indexed by layer 0..40 (non-empty for QSA)
    DeviceBuffer          d_ple_conv_ring_; // [n_state_slots_, 9, 8192] F32
    int                   n_snaps_ = 0;
    int                   n_state_slots_ = 1;
    int                   cur_state_slot_ = 0;
    int32_t               last_out_slots_[8] = {};
    DeviceBuffer          d_step_meta_;     // [10] int32_t: [0]=pos0, [1]=in_slot, [2..9]=out_slots[0..7]
    DeviceBuffer          d_pos0_mtp_;      // [1] int32_t (for blk.40 MTP hipGraph!)
    DeviceBuffer          d_prefill_h_prev_;// [8192] F32 (cross-chunk carryover for MTP prefill!)

    // 2-Graph Overlapped Trunk Execution:
    //   trunk_res_graphs_[T]       : hc_init + blk.0..n_res-1 (runs concurrently with dma_stream_ promotion!)
    //   wait ev_dma_               : 0.00 ms because dma_stream_ had blk.40 + blk.0..n_res-1 (~6-8 ms overlap!)
    //   trunk_tail_graphs_[T][mode]: blk.n_res..39 + d_h_nextn_ + output_hc + 248K LM head
    hipGraphExec_t        trunk_res_graphs_[9]     = {};
    bool                  trunk_res_ready_[9]      = {};
    hipGraphExec_t        trunk_tail_graphs_[9][3] = {};
    bool                  trunk_tail_ready_[9][3]  = {};
    // Captured hipGraphs for blk.40 MTP draft steps ([0:A->B, 1:B->A][0:fused-argmax, 1:full-logits])
    hipGraphExec_t        mtp_graphs_[2][2] = {};
    bool                  mtp_graph_ready_[2][2] = {};

    MoeLruCache moe_cache_;

    // Scratch Activation Buffers (sized for kPrefillT=512 with zero-overhead aliasing, 100% hipGraph-safe for T=1..8!)
    static constexpr int kMaxT = 8;
    static constexpr int kPrefillT = 512;
    static constexpr int kIdxBatch = 64;
    static constexpr int kBulkMoeThreshold = 64; // T >= 64 uses pool-sized pipelined PCIe DMA + grouped MoE (Wave 3)
    static constexpr int kCachedPtrStride  = kBulkMoeThreshold * 8; // 512 slots for T < 64 LRU cache path

    PinnedBuffer h_emb_pin_;       // [kPrefillT, 2048] F32
    PinnedBuffer h_ple_pin_;       // [kPrefillT, 2048] F32
    CoherentPinnedBuffer h_router_trace_coh_; // [40][kMaxT * 8] int32_t (10 KiB: GPU records cached-layer IDs inside single graph!)
    PinnedBuffer         h_exp_slab_ptrs_pin_;// [40][256] const uint8_t* (80 KiB host shadow of VRAM slab pointer table)
    DeviceBuffer         d_exp_slab_ptrs_;    // [40][256] const uint8_t* (80 KiB VRAM: cache slot OR Non-Coherent Zero-Copy host slab!)
    CoherentPinnedBuffer h_argmax_coh_;      // [kMaxT] int32_t (direct coherent argmax winner!)
    CoherentPinnedBuffer h_argmax_flag_coh_; // [1] uint32_t (zero-syscall argmax completion counter!)
    uint32_t argmax_poll_seq_ = 0;
    bool stream_idle_ = true;
    PinnedBuffer h_argmax_pin_;    // [kMaxT] int32_t

    // Shared scratch pools for mutually-exclusive large [kPrefillT, 8192/12288] intermediates (saves 96 MiB!)
    DeviceBuffer d_pool_a_;        // [kPrefillT, 12288] F32 -> qkvz / q_full / ple_key / hc_gate / mtp_h_in
    DeviceBuffer d_pool_b_;        // [kPrefillT, 8192]  F32 -> qkv_conv / (q_rot + q_gate) / mtp_hnorm

    DeviceBuffer d_emb_;           // [kPrefillT, 2048] F32
    DeviceBuffer d_ple_emb_;       // [kPrefillT, 2048] F32
    DeviceBuffer d_res_hc_;        // [kPrefillT, 8192] F32
    DeviceBuffer d_h_nextn_;       // [kPrefillT, 8192] F32 (trunk residual before final head)
    DeviceBuffer d_h_mtp_a_;       // [8192] F32
    DeviceBuffer d_h_mtp_b_;       // [8192] F32

    DeviceBuffer d_hc_xn_f32_;     // [kPrefillT, 8192] F32
    DeviceBuffer d_hc_xn_q8_;      // [kPrefillT, 256] BlockQ8_1
    DeviceBuffer d_hc_lo_inj_;     // [kPrefillT, 260] F32
    DeviceBuffer d_hc_lo_q8_;      // [kPrefillT, 8] BlockQ8_1 (for Q8_0 / Q5_K hc_up!)
    DeviceBuffer d_cur_f32_;       // [kPrefillT, 2048] F32
    DeviceBuffer d_cur_q8_;        // [kPrefillT, 64] BlockQ8_1
    DeviceBuffer d_branch_out_;    // [kPrefillT, 2048] F32

    // GDN / QSA / PLE scratch (big tensors alias d_pool_a_ & d_pool_b_!)
    DeviceBuffer d_ba_;            // [kPrefillT, 64] F32
    DeviceBuffer d_attn_out_q8_;   // [kPrefillT, 128] BlockQ8_1 (4096 floats)

    DeviceBuffer d_k_in_;          // [kPrefillT, 512] F32
    DeviceBuffer d_v_in_;          // [kPrefillT, 512] F32
    DeviceBuffer d_idx_q_;         // [kPrefillT, 512] F32
    DeviceBuffer d_idx_k_;         // [kPrefillT, 128] F32
    DeviceBuffer d_idx_scores_;    // [kIdxBatch, max_ctx/4 + 64] uint16_t FP16
    DeviceBuffer d_idx_sel_;       // [kPrefillT, 512] int32_t

    // Aliased view helpers (fixed addresses -> 100% hipGraph-safe, saves 53 MiB VRAM!)
    float * ptr_qkvz()      { return d_pool_a_.as<float>(); }
    float * ptr_q_full()    { return d_pool_a_.as<float>(); }
    float * ptr_ple_key()   { return d_pool_a_.as<float>(); }
    float * ptr_hc_gate()   { return d_pool_a_.as<float>(); }
    float * ptr_mtp_h_in()  { return d_pool_a_.as<float>(); }
    float * ptr_qkv_conv()  { return d_pool_b_.as<float>(); }
    float * ptr_q_rot()     { return d_pool_b_.as<float>(); }
    float * ptr_q_gate()    { return d_pool_b_.as<float>() + (size_t)kPrefillT * 4096; }
    float * ptr_mtp_hnorm() { return d_pool_b_.as<float>(); }
    float * ptr_ple_val()   { return d_cur_f32_.as<float>(); }
    float * ptr_mtp_enorm() { return d_cur_f32_.as<float>(); }
    BlockQ8_1 * ptr_mtp_eh_q8() { return d_hc_xn_f32_.as<BlockQ8_1>(); }

    // MoE scratch
    DeviceBuffer d_router_logits_; // [kPrefillT, 256] F32
    DeviceBuffer d_router_ids_;    // [kPrefillT, 8] int32_t
    DeviceBuffer d_router_ews_;    // [kPrefillT, 8] F32
    DeviceBuffer d_shexp_mid_f32_; // [kMaxT, 512] F32
    DeviceBuffer d_shexp_mid_q8_;  // [kPrefillT, 16] BlockQ8_1
    DeviceBuffer d_shexp_out_;     // [kPrefillT, 2048] F32
    DeviceBuffer d_shexp_scale_;   // [kMaxT] F32 (fused into router_logits_f16 + shexp_down!)
    DeviceBuffer d_moe_act_q8_;    // [kPrefillT * 8, 16] BlockQ8_1
    DeviceBuffer d_exp_counts_;    // [256] int32_t (GPU MoE prefill grouping)
    DeviceBuffer d_exp_offsets_;   // [256] int32_t
    DeviceBuffer d_grouped_slots_; // [kPrefillT * 8] int32_t

    // Output logits, argmax & stochastic candidate filter buffers
    static constexpr int kMaxCands = 4096;
    int          logits_max_rows_ = 4;
    DeviceBuffer d_logits_;        // [logits_max_rows_, 248320] F32
    DeviceBuffer d_argmax_id_;     // [kMaxT] int32_t
    DeviceBuffer d_max_val_;       // [kMaxT] float
    DeviceBuffer d_cands_;         // [kMaxT, kMaxCands] LogitCandidate
    DeviceBuffer d_cand_cnts_;     // [kMaxT] uint32_t
    PinnedBuffer h_max_val_pin_;   // [kMaxT] float
    PinnedBuffer h_cands_pin_;     // [kMaxT, kMaxCands] LogitCandidate
    PinnedBuffer h_cand_cnts_pin_; // [kMaxT] uint32_t

    // Helper: prefill a slice of tokens starting at current pos_
    void prefill_range(const int32_t * tokens, int N);

    // Sequence state
    int pos_ = 0;
    int mtp_pos_ = 0;
    std::vector<int32_t> token_history_;
    bool use_hip_graph_ = false;
    bool profile_enabled_ = false;
    ProfileBreakdown prof_;
};

} // namespace qwen4
