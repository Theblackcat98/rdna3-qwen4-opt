#pragma once

#include "qwen4/types.hpp"
#include <hip/hip_runtime.h>
#include <cstdint>

namespace qwen4 {

// ============================================================================
// Activation Quantization & Fused Norms / Hyper-Connections / Routing
// ============================================================================

// Quantize F32 [T, K] (K % 32 == 0) -> BlockQ8_1 [T, K/32]
// Supports strided input (x_stride_floats >= K) and optional fused SiLU before quantization!
void launch_quantize_q8_1(
    const float * x, BlockQ8_1 * out, int K, int T, hipStream_t stream,
    int x_stride_floats = 0, bool pre_silu = false);

// Fused RMSNorm(x) * w -> F32 out (optional) AND BlockQ8_1 out_q8 (optional).
// Supports grouped norms: n_groups vectors of length D per token (e.g. D=2048, n_groups=4 -> 8192).
// If w has length D*n_groups, w_stride = D; if shared across groups, w_stride = 0.
void launch_rmsnorm_q8_1(
    const float * x, const float * w,
    float * out_f32, BlockQ8_1 * out_q8,
    int D, int n_groups, int T, float eps, int w_group_stride,
    hipStream_t stream);

// Exact Qwen4 4-stream Hyper-Connection PRE (matches ggml_dsv4_hc_pre_gated):
//   xn:   [T, C, H] (grouped RMSNorm output)
//   gate: [T, C, H] (hc_up @ silu(lo))
//   Produces: x_out[t, i] = (1/C) * sum_{c=0..C-1} xn[t, c, i] * sigmoid(gate[t, c, i])
//   Writes BOTH F32 x_out (optional) AND BlockQ8_1 x_out_q8 (optional) in one kernel!
void launch_hc_pre_gated(
    const float * xn, const float * gate,
    float * x_out, BlockQ8_1 * x_out_q8,
    int H, int C, int T, hipStream_t stream);

// Exact Qwen4 4-stream Hyper-Connection POST combine (matches ggml_dsv4_hc_post):
//   res_hc[t, c, i] += block_out[t, i] * (2.0f * sigmoid(lo_inject[t * lo_stride + inject_off + c]))
void launch_hc_post_combine(
    float * res_hc, const float * block_out, const float * lo_inject,
    int lo_stride, int inject_off, int H, int C, int T, hipStream_t stream);

// Fused HC Post-Combine + optional h_nextn_copy + Next RMSNorm->Q8_1 (eliminates 79 launches & global res_hc reloads!)
void launch_hc_post_combine_rmsnorm_q8_1(
    float * res_hc, const float * block_out, const float * lo_inject,
    int lo_stride, int inject_off,
    const float * next_w_norm, float * out_xn_f32, BlockQ8_1 * out_xn_q8,
    float * h_nextn_copy,
    int H, int C, int T, float eps, hipStream_t stream);

// Fused Q6_K Short-K256 (+SiLU) HC-Up + HC-Pre-Gated -> (x_out_f32, x_out_q8) (eliminates 80 launches & ptr_hc_gate!)
void launch_hc_up_q6_k_pre_gated(
    const BlockQ6_K * W_up, const float * lo_inject, const float * xn_f32,
    float * x_out_f32, BlockQ8_1 * x_out_q8,
    int H, int C, int T, int lo_stride, hipStream_t stream);

// Shared-expert sigmoid gate: shexp_out[t, :] *= sigmoid(dot(w_gate_inp, x[t]))
void launch_shexp_gate_scale(
    const float * w_gate_inp, const float * x, float * shexp_out,
    int H, int T, hipStream_t stream);

// Replicate embedding [T, H] -> [T, C, H] (initial res_hc)
void launch_hc_init(
    const float * embd, float * res_hc, int H, int C, int T, hipStream_t stream);

// MTP eh_proj input prep: concat(enorm[t, H], hnorm[t, c, H]) -> BlockQ8_1[T * C, 2*H / 32]
void launch_mtp_eh_concat_q8(
    const float * e_norm, const float * h_norm, BlockQ8_1 * eh_q8,
    int H, int C, int T, hipStream_t stream);

// Fused MoE Router: logits = W_router[256, 2048] * x[T, 2048], Softmax(256) -> Top-8 (renormalized).
// Uses caller-supplied scratch buffer (>= T * n_expert floats) so it is 100% hipGraph-safe!
// Optional coherent pinned host_out_ids + host_ready_flag bypass D2H copy & hipEventSynchronize!
void launch_moe_router_topk8(
    const float * w_router, const float * x,
    float * logits_scratch, int32_t * out_ids, float * out_weights,
    int K, int n_expert, int T, hipStream_t stream,
    int32_t * host_out_ids = nullptr, uint32_t * host_ready_flag = nullptr);

void launch_moe_router_topk8_f16(
    const uint16_t * w_router_f16, const float * x,
    float * logits_scratch, int32_t * out_ids, float * out_weights,
    int K, int n_expert, int T, hipStream_t stream,
    int32_t * host_out_ids = nullptr, uint32_t * host_ready_flag = nullptr,
    const float * w_shexp_gate = nullptr, float * out_shexp_scale = nullptr);

// ============================================================================
// RDNA3 Wave32 v_dot4_i32_i8 Quantized GEMV (T = 1..4 batched in registers)
// ============================================================================

// Dense GEMV: y[T, M] = scale * (W[M, K] * x_q8[T, K/32])
void launch_gemv_q8_0(
    const BlockQ8_0 * W, const BlockQ8_1 * x, float * y,
    int M, int K, int T, float scale_const, hipStream_t stream,
    const float * scale_per_tok = nullptr);

void launch_gemv_q5_k(
    const BlockQ5_K * W, const BlockQ8_1 * x, float * y,
    int M, int K, int T, float scale_const, hipStream_t stream);

void launch_gemv_q6_k(
    const BlockQ6_K * W, const BlockQ8_1 * x, float * y,
    int M, int K, int T, float scale_const, hipStream_t stream);

// Pre-allocate quant argmax scratch (must be called before hipGraph capture!)
void init_quant_scratch();

// Fused Q6_K LM Head + Per-WG Argmax (K == 2048, T = 1..8): ZERO logits VRAM write!
// Optional id_map[M] remaps local draft row index -> global vocab ID on GPU.
// Optional host_out_ids + host_ready_flag write winners directly to coherent host RAM (~1 us zero-syscall poll!).
void launch_gemv_q6_k_argmax(
    const BlockQ6_K * W, const BlockQ8_1 * x, int32_t * out_ids,
    const int32_t * id_map, int M, int K, int T, hipStream_t stream,
    int32_t * host_out_ids = nullptr, uint32_t * host_ready_flag = nullptr);

// Q4_0 x Q8_1 Dense GEMV (K == 2048, T = 1..4) — used for 70K Infinity-Cache draft head!
void launch_gemv_q4_0(
    const BlockQ4_0 * W, const BlockQ8_1 * x, float * y,
    int M, int K, int T, float scale_const, hipStream_t stream);

// Fused Q4_0 Draft Head + Per-WG Argmax + GPU ID Remap (K == 2048, T = 1..4): ZERO logits VRAM write!
void launch_gemv_q4_0_argmax(
    const BlockQ4_0 * W, const BlockQ8_1 * x, int32_t * out_ids,
    const int32_t * id_map, int M, int K, int T, hipStream_t stream,
    int32_t * host_out_ids = nullptr, uint32_t * host_ready_flag = nullptr);

// ============================================================================
// Universal Dynamic-Quant RDNA3 Kernels (supports IQ3_XXS, IQ3_S, Q3_K, Q2_K,
// IQ4_XS, IQ4_NL, Q4_K, Q4_0, Q5_K, Q6_K, Q8_0, F16, BF16; T = 1..512!)
// ============================================================================
void init_dyn_quant_tables();

void launch_gemv_dyn(
    GgmlType type, const void * W, const BlockQ8_1 * x, float * y,
    int M, int K, int T, float scale_const, hipStream_t stream);

void launch_gemv_swiglu_dyn(
    GgmlType type, const void * W_gate, const void * W_up, const BlockQ8_1 * x,
    float * y_f32, BlockQ8_1 * y_q8, int M, int K, int T, hipStream_t stream);

void launch_lm_head_argmax_dyn(
    GgmlType type, const void * W, const BlockQ8_1 * x,
    int32_t * out_ids, const int32_t * id_map,
    int M, int K, int T, hipStream_t stream,
    int32_t * host_out_ids = nullptr, uint32_t * host_ready_flag = nullptr);

void launch_moe_swiglu_q8_dyn(
    GgmlType type, const void * W_gate, const void * W_up,
    const BlockQ8_1 * x, const int32_t * expert_ids,
    BlockQ8_1 * act_q8_out, int M, int K, int n_used, int T, hipStream_t stream);

void launch_moe_swiglu_q8_ptrs_dyn(
    GgmlType type, const void * const * gate_ptrs, const void * const * up_ptrs,
    const BlockQ8_1 * x, BlockQ8_1 * act_q8_out,
    int M, int K, int n_used, int T, hipStream_t stream);

void launch_moe_down_reduce_dyn(
    GgmlType type, const void * W_down, const BlockQ8_1 * act_q8,
    const int32_t * expert_ids, const float * expert_weights,
    const float * shared_out, float * out,
    int M, int K, int n_used, int T, hipStream_t stream);

void launch_moe_down_reduce_ptrs_dyn(
    GgmlType type, const void * const * down_ptrs, const BlockQ8_1 * act_q8,
    const float * expert_weights, const float * shared_out, float * out,
    int M, int K, int n_used, int T, hipStream_t stream);

void launch_moe_prefill_grouped_dyn(
    GgmlType gate_type, GgmlType down_type,
    const void * W_gate, const void * W_up, const void * W_down,
    const BlockQ8_1 * x_q8, const int32_t * expert_ids, const float * expert_weights,
    const float * shared_out, BlockQ8_1 * act_q8_tmp, float * out,
    int32_t * d_exp_counts, int32_t * d_exp_offsets, int32_t * d_grouped_slots,
    int M_ff, int H, int n_expert, int n_used, int T, hipStream_t stream,
    size_t exp_byte_stride = 0);

// Wave32 Short-K Q6_K x F32 (K == 256, 100% active lanes, optional fused PRE_SILU, strided x)
void launch_gemv_q6_k_shortk256(
    const BlockQ6_K * W, const float * x, float * y,
    int M, int T, int x_stride_floats, bool pre_silu, hipStream_t stream);

// Fused Dense Gate + Up + SwiGLU (Q8_0 or Q5_K):
//   y[T, M] = silu(W_gate * x) * (W_up * x) -> also optionally quantizes directly to BlockQ8_1!
void launch_gemv_q8_0_swiglu(
    const BlockQ8_0 * W_gate, const BlockQ8_0 * W_up, const BlockQ8_1 * x,
    float * y_f32, BlockQ8_1 * y_q8,
    int M, int K, int T, hipStream_t stream);

void launch_gemv_q5_k_swiglu(
    const BlockQ5_K * W_gate, const BlockQ5_K * W_up, const BlockQ8_1 * x,
    float * y_f32, BlockQ8_1 * y_q8,
    int M, int K, int T, hipStream_t stream);

// Dense BF16 x F32 GEMV (indexer.q_proj/k_proj, ple_key/value)
void launch_gemv_bf16(
    const uint16_t * W, const float * x, float * y,
    int M, int K, int T, hipStream_t stream);

// ============================================================================
// MoE Fused Kernels (T = 1..4, Single-Launch Batched & Expert-Deduplicated)
// ============================================================================

// Fused MoE Gate + Up + SwiGLU -> directly outputs BlockQ8_1[T * n_used, M/32] for down_proj!
//   W_gate, W_up: [n_expert, M, K/256] (IQ4_XS for blk.0..39, Q5_K for blk.40)
//   expert_ids:   [T, n_used] (or mapped cache slot IDs; -1 skips)
void launch_moe_iq4_xs_swiglu_q8(
    const BlockIQ4_XS * W_gate, const BlockIQ4_XS * W_up,
    const BlockQ8_1 * x, const int32_t * expert_ids,
    BlockQ8_1 * act_q8_out,
    int M, int K, int n_used, int T, hipStream_t stream);

void launch_moe_q5_k_swiglu_q8(
    const BlockQ5_K * W_gate, const BlockQ5_K * W_up,
    const BlockQ8_1 * x, const int32_t * expert_ids,
    BlockQ8_1 * act_q8_out,
    int M, int K, int n_used, int T, hipStream_t stream);

void launch_moe_q4_0_swiglu_q8(
    const BlockQ4_0 * W_gate, const BlockQ4_0 * W_up,
    const BlockQ8_1 * x, const int32_t * expert_ids,
    BlockQ8_1 * act_q8_out,
    int M, int K, int n_used, int T, hipStream_t stream);

// Fused MoE Down + Routing-Weight Scale + Sum across n_used experts (+ optional shared_out add)!
//   W_down: [n_expert, M, K/256] (Q4_K for blk.0..39, Q5_K/Q4_0 for blk.40)
//   act_q8: [T, n_used, K/32]
//   out:    [T, M] = sum_{e=0..n_used-1} weights[t,e] * (W_down[ids[t,e]] * act_q8[t,e]) + (shared_out ? shared_out[t] : 0)
void launch_moe_q4_k_down_reduce(
    const BlockQ4_K * W_down, const BlockQ8_1 * act_q8,
    const int32_t * expert_ids, const float * expert_weights,
    const float * shared_out, float * out,
    int M, int K, int n_used, int T, hipStream_t stream);

void launch_moe_q5_k_down_reduce(
    const BlockQ5_K * W_down, const BlockQ8_1 * act_q8,
    const int32_t * expert_ids, const float * expert_weights,
    const float * shared_out, float * out,
    int M, int K, int n_used, int T, hipStream_t stream);

void launch_moe_q4_0_down_reduce(
    const BlockQ4_0 * W_down, const BlockQ8_1 * act_q8,
    const int32_t * expert_ids, const float * expert_weights,
    const float * shared_out, float * out,
    int M, int K, int n_used, int T, hipStream_t stream);

// Expert-deduplicated MoE Gate+Up+SwiGLU for T=2..4 verify passes:
//   Groups (token, slot) pairs sharing the same expert ID on GPU so each unique expert's
//   IQ4_XS weights are read from VRAM ONCE across all tokens that selected it!
void launch_moe_iq4_xs_swiglu_q8_dedup(
    const BlockIQ4_XS * W_gate, const BlockIQ4_XS * W_up,
    const BlockQ8_1 * x, const int32_t * expert_ids,
    BlockQ8_1 * act_q8_out,
    int M, int K, int n_used, int T, hipStream_t stream);

// Expert-grouped MoE prefill (T > 4, up to T=512):
//   Groups all (tok, slot) pairs by expert_id on GPU so each active expert's IQ4_XS Gate+Up
//   and Q4_K Down weights are read from VRAM ONCE across all tokens routed to it (~8-16x BW cut!).
//   exp_byte_stride == 0 uses tight per-tensor strides; non-zero steps each expert by slab_bytes!
void launch_moe_prefill_grouped(
    const BlockIQ4_XS * W_gate, const BlockIQ4_XS * W_up, const BlockQ4_K * W_down,
    const BlockQ8_1 * x_q8, const int32_t * expert_ids, const float * expert_weights,
    const float * shared_out, BlockQ8_1 * act_q8_tmp, float * out,
    int32_t * d_exp_counts, int32_t * d_exp_offsets, int32_t * d_grouped_slots,
    int M_ff, int H, int n_expert, int n_used, int T, hipStream_t stream,
    size_t exp_byte_stride = 0);

// Generic MoE pointer-table kernels for GPU-cached (non-resident) MoE layers:
//   exp_ptrs[slot] points directly to the expert's weights in VRAM cache OR pinned host memory!
void launch_moe_iq4_xs_swiglu_q8_ptrs(
    const BlockIQ4_XS * const * gate_ptrs, const BlockIQ4_XS * const * up_ptrs,
    const BlockQ8_1 * x, BlockQ8_1 * act_q8_out,
    int M, int K, int n_used, int T, hipStream_t stream);

void launch_moe_q4_k_down_reduce_ptrs(
    const BlockQ4_K * const * down_ptrs, const BlockQ8_1 * act_q8,
    const float * expert_weights, const float * shared_out, float * out,
    int M, int K, int n_used, int T, hipStream_t stream);

// VRAM-table-indexed MoE kernels for Single-Graph Zero-Copy / VRAM-cache layers!
//   slab_table: [256] const uint8_t* in VRAM (VRAM cache slot OR Non-Coherent Zero-Copy host slab)
void launch_moe_iq4_xs_swiglu_q8_table(
    const uint8_t * const * slab_table, size_t up_off_bytes,
    const BlockQ8_1 * x, const int32_t * expert_ids,
    BlockQ8_1 * act_q8_out,
    int M, int K, int n_used, int T, hipStream_t stream);

void launch_moe_q4_k_down_reduce_table(
    const uint8_t * const * slab_table, size_t down_off_bytes,
    const BlockQ8_1 * act_q8, const int32_t * expert_ids,
    const float * expert_weights, const float * shared_out, float * out,
    int M, int K, int n_used, int T, hipStream_t stream);

void launch_moe_swiglu_q8_table_dyn(
    GgmlType type, const uint8_t * const * slab_table, size_t up_off_bytes,
    const BlockQ8_1 * x, const int32_t * expert_ids,
    BlockQ8_1 * act_q8_out,
    int M, int K, int n_used, int T, hipStream_t stream);

void launch_moe_down_reduce_table_dyn(
    GgmlType type, const uint8_t * const * slab_table, size_t down_off_bytes,
    const BlockQ8_1 * act_q8, const int32_t * expert_ids,
    const float * expert_weights, const float * shared_out, float * out,
    int M, int K, int n_used, int T, hipStream_t stream);

// ============================================================================
// Qwen4 Sequence Mixers: GDN (30 layers), QSA + Lightning Indexer (10+1), PLE (Layer 1)
// ============================================================================

enum class KvQuantType : int {
    Q8_0 = 0, // 272 bytes/head-token (256 dims) -> 3.4 GiB at 256K across 10 layers
    Q4_0 = 1, // 144 bytes/head-token (256 dims) -> 1.8 GiB at 256K across 10 layers
};

// GDN Step 1: Causal 4-tap depthwise Conv1D + SiLU + L2-norm(Q, K)
//   Optional conv_snaps: [3, 3, 8192] F32 (legacy path when d_state_slots == nullptr)
//   Optional d_state_slots: [1 + T] int32_t {in_slot, out_slot_0..out_slot_{T-1}} indexing unified ring buffer (zero-copy rollback!)
void launch_gdn_conv1d_silu_l2(
    const float * qkvz, float * conv_state, const float * conv_w,
    float * qkv_out, int T, float eps, hipStream_t stream,
    float * conv_snaps = nullptr, const int32_t * d_state_slots = nullptr);

// GDN Step 2: Fused DeltaNet recurrent step + RMSNorm + Sigmoid(Z) gate -> BlockQ8_1[T, 128]
//   Optional ssm_snaps: [3, 32, 128, 128] F32 (legacy path when d_state_slots == nullptr)
//   Optional d_state_slots: [1 + T] int32_t {in_slot, out_slot_0..out_slot_{T-1}} indexing unified ring buffer (zero-copy rollback!)
void launch_gdn_delta_step_norm_gate(
    const float * qkv_conv, const float * qkvz, const float * ba,
    const float * ssm_dt, const float * ssm_a, const float * ssm_norm,
    float * ssm_state, BlockQ8_1 * out_q8,
    int T, float eps, hipStream_t stream,
    float * ssm_snaps = nullptr, const int32_t * d_state_slots = nullptr,
    float * raw_out_scratch = nullptr);

// BF16-stored GDN DeltaNet ring state (full FP32 compute in registers; halves VRAM & state BW!)
void launch_gdn_delta_step_norm_gate_bf16(
    const float * qkv_conv, const float * qkvz, const float * ba,
    const float * ssm_dt, const float * ssm_a, const float * ssm_norm,
    uint16_t * ssm_ring_bf16, BlockQ8_1 * out_q8,
    int T, float eps, hipStream_t stream,
    const int32_t * d_state_slots, float * raw_out_scratch);

// QSA Step 1: Split Q_full[T, 16*512] -> Q_rot[T, 16, 256] (RMSNorm+IMRoPE) & gate[T, 4096];
//             RMSNorm+IMRoPE on K[T, 2, 256]; quantize K & V into KV cache at pos[t] = pos0 + t!
//             If d_pos0 != nullptr, reads pos0 from GPU memory (100% hipGraph-capturable!).
void launch_qsa_qkv_prep_store(
    const float * q_full, const float * k_in, const float * v_in,
    const float * q_norm_w, const float * k_norm_w,
    float * q_rot_out, float * gate_out,
    void * k_cache, void * v_cache, KvQuantType kv_type,
    int pos0, int T, int max_ctx, float rope_base, float eps, hipStream_t stream,
    const int32_t * d_pos0 = nullptr);

// QSA Step 2: Lightning Indexer (block-4 INT8 k-pool + sdot4 T-batched scoring + top-512 radix selection)
//   k_pooled_q: [max_ctx/4, 128] int8_t (128-byte aligned, 8 MiB/layer @ 256K)
//   k_pooled_d: [max_ctx/4]      uint16_t FP16 scales (128 KiB/layer @ 256K -> saves 87 MiB VRAM!)
//   If d_pos0 != nullptr, reads pos0 from GPU memory & uses static max_ctx grid (hipGraph-capturable!).
void launch_qsa_indexer_update_and_select(
    const float * k_raw_in, const float * q_in,
    const float * k_norm_w, const float * q_norm_w,
    uint16_t * k_raw_ring, int8_t * k_pooled_q, uint16_t * k_pooled_d,
    float * scores_buf, int32_t * sel_blocks,
    int pos0, int T, int top_k_blocks, float rope_base, float eps, hipStream_t stream,
    const int32_t * d_pos0 = nullptr, int max_ctx_for_graph = 0);

// QSA Step 3: TRUE SPARSE BLOCK-GATHER Flash Attention + Sigmoid(gate) -> BlockQ8_1[T, 128]!
void launch_qsa_sparse_flash_attn_gate_q8(
    const float * q_rot, const float * gate,
    const void * k_cache, const void * v_cache, KvQuantType kv_type,
    const int32_t * sel_blocks,
    BlockQ8_1 * out_q8,
    int pos0, int T, int max_ctx, int top_k_blocks, hipStream_t stream,
    const int32_t * d_pos0 = nullptr);

// Layer-1 PLE N-gram Injection (exact match to qwen4exp.cpp lines 1442-1514):
//   Optional conv_snaps: [3, 9, 8192] F32 (legacy path when d_state_slots == nullptr)
//   Optional d_state_slots: [1 + T] int32_t {in_slot, out_slot_0..out_slot_{T-1}} indexing unified ring buffer (zero-copy rollback!)
void launch_ple_inject(
    const float * key, const float * value,
    const float * norm_key_w, const float * norm_query_w, const float * norm_conv_w,
    const uint16_t * conv_w_f16,
    float * conv_hist, float * res_hc,
    int T, float eps, hipStream_t stream,
    float * conv_snaps = nullptr, const int32_t * d_state_slots = nullptr,
    float * scratch_gated = nullptr, float * scratch_norm = nullptr);

// Pre-allocate small internal scratch buffers before any hipGraph capture
void init_attn_gdn_scratch();

// Fast Argmax on GPU logits [V] -> int32_t token ID (1 WG, ~2 us for V=32K, ~12 us for V=248K!)
void launch_argmax_f32(
    const float * logits, int32_t * out_id, float * out_val, int V, hipStream_t stream);

struct LogitCandidate {
    int32_t id;
    float   logit;
};

// Fast GPU logit candidate filter for stochastic sampling (top-k/top-p/min-p/penalties):
//   Finds max logit for each of T rows, then collects all (id, logit) within `margin` of max
//   into `out_cands[t * max_cands + ...]` and exact count (possibly > max_cands on overflow) into `out_counts[t]`.
void launch_logit_candidates_f32(
    const float * logits, int V, int T, float margin, int max_cands,
    int32_t * out_argmax, float * out_max_val,
    LogitCandidate * out_cands, uint32_t * out_counts, hipStream_t stream);

} // namespace qwen4
