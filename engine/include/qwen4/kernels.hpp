#pragma once

#include "qwen4/types.hpp"
#include <hip/hip_runtime.h>
#include <cstdint>

namespace qwen4 {

// ============================================================================
// Activation Quantization & Fused Norms / Hyper-Connections / Routing
// ============================================================================

// Quantize F32 [T, K] (K % 32 == 0) -> BlockQ8_1 [T, K/32]
void launch_quantize_q8_1(
    const float * x, BlockQ8_1 * out, int K, int T, hipStream_t stream);

// Fused RMSNorm(x) * w -> F32 out (optional) AND BlockQ8_1 out_q8 (optional).
// Supports grouped norms: n_groups vectors of length D per token (e.g. D=2048, n_groups=4 -> 8192).
// If w has length D*n_groups, w_stride = D; if shared across groups, w_stride = 0.
void launch_rmsnorm_q8_1(
    const float * x, const float * w,
    float * out_f32, BlockQ8_1 * out_q8,
    int D, int n_groups, int T, float eps, int w_group_stride,
    hipStream_t stream);

// Qwen4 4-stream Hyper-Connection PRE:
//   h_in: [T, 4, 2048], hc_proj: [T, 260] (first 4 = alpha_pre, next 256 = lo)
//   Produces: x_in [T, 2048] = sum_s softmax/sigmoid_scaled(alpha[s]) * h_in[s]
//   (exact match to ggml_dsv4_hc_pre — implemented in Milestone 2; here we provide
//    generalized weighted stream collapse & residual inject).
void launch_hc_pre(
    const float * h_stream, const float * alpha_pre,
    float * x_out, BlockQ8_1 * x_out_q8,
    int H, int C, int T, hipStream_t stream);

// Qwen4 4-stream Hyper-Connection POST + residual add:
//   h_stream [T, 4, 2048] += gate_post[T, 4] * y_branch[T, 2048] + hc_up[T, 4, 2048]
void launch_hc_post_add(
    float * h_stream, const float * y_branch, const float * hc_up, const float * beta_raw,
    int H, int C, int T, hipStream_t stream);

// Fused MoE Router: logits = W_router[256, 2048] * x[T, 2048], Softmax(256) -> Top-8 (renormalized).
void launch_moe_router_topk8(
    const float * w_router, const float * x,
    int32_t * out_ids, float * out_weights,
    int K, int n_expert, int T, hipStream_t stream);

// ============================================================================
// RDNA3 Wave32 v_dot4_i32_i8 Quantized GEMV (T = 1..4 batched in registers)
// ============================================================================

// Dense GEMV: y[T, M] = scale * (W[M, K] * x_q8[T, K/32])
void launch_gemv_q8_0(
    const BlockQ8_0 * W, const BlockQ8_1 * x, float * y,
    int M, int K, int T, float scale_const, hipStream_t stream);

void launch_gemv_q5_k(
    const BlockQ5_K * W, const BlockQ8_1 * x, float * y,
    int M, int K, int T, float scale_const, hipStream_t stream);

void launch_gemv_q6_k(
    const BlockQ6_K * W, const BlockQ8_1 * x, float * y,
    int M, int K, int T, float scale_const, hipStream_t stream);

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

// Fused MoE Down + Routing-Weight Scale + Sum across n_used experts (+ optional shared_out add)!
//   W_down: [n_expert, M, K/256] (Q4_K for blk.0..39, Q5_K for blk.40)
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

// Expert-deduplicated MoE Gate+Up+SwiGLU for T=2..4 verify passes:
//   Groups (token, slot) pairs sharing the same expert ID on GPU so each unique expert's
//   IQ4_XS weights are read from VRAM ONCE across all tokens that selected it!
void launch_moe_iq4_xs_swiglu_q8_dedup(
    const BlockIQ4_XS * W_gate, const BlockIQ4_XS * W_up,
    const BlockQ8_1 * x, const int32_t * expert_ids,
    BlockQ8_1 * act_q8_out,
    int M, int K, int n_used, int T, hipStream_t stream);

} // namespace qwen4
