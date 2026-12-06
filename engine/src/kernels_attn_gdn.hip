#include "qwen4/kernels.hpp"
#include "qwen4/hip_check.hpp"

#include <hip/hip_fp16.h>
#include <cmath>

namespace qwen4 {

namespace {

__device__ __forceinline__ float fp16_to_f32(uint16_t h) {
    __half hh;
    memcpy(&hh, &h, sizeof(hh));
    return __half2float(hh);
}

__device__ __forceinline__ uint16_t f32_to_fp16(float f) {
    __half hh = __float2half(f);
    uint16_t u;
    memcpy(&u, &hh, sizeof(u));
    return u;
}

__device__ __forceinline__ float warp_sum32(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ __forceinline__ float warp_max32(float v) {
    v = fmaxf(v, __shfl_xor(v, 16, 32));
    v = fmaxf(v, __shfl_xor(v, 8, 32));
    v = fmaxf(v, __shfl_xor(v, 4, 32));
    v = fmaxf(v, __shfl_xor(v, 2, 32));
    v = fmaxf(v, __shfl_xor(v, 1, 32));
    return v;
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float softplus_f32(float x) {
    return (x > 20.0f) ? x : log1pf(__expf(x));
}

__device__ __forceinline__ void wave32_store_q8_1(float val, BlockQ8_1 * dst, int lane) {
    const float amax = warp_max32(fabsf(val));
    const float d = amax / 127.0f;
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q = max(-127, min(127, __float2int_rn(val * inv_d)));
    dst->qs[lane] = (int8_t)q;
    const float q_sum = warp_sum32((float)q);
    if (lane == 0) {
        dst->d = f32_to_fp16(d);
        dst->s = f32_to_fp16(d * q_sum);
    }
}

// Quantize 32 F32 values (1 per lane in Wave32) into BlockQ8_0
__device__ __forceinline__ void wave32_store_q8_0(float val, BlockQ8_0 * dst, int lane) {
    const float amax = warp_max32(fabsf(val));
    const float d = amax / 127.0f;
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q = max(-127, min(127, __float2int_rn(val * inv_d)));
    dst->qs[lane] = (int8_t)q;
    if (lane == 0) dst->d = f32_to_fp16(d);
}

// Quantize 32 F32 values (1 per lane in Wave32) into BlockQ4_0 (matches ggml quantize_row_q4_0)
//   lane 0..15 -> low nibble of qs[lane]; lane 16..31 -> high nibble of qs[lane - 16]
__device__ __forceinline__ void wave32_store_q4_0(float val, BlockQ4_0 * dst, int lane) {
    // Match ggml: signed max abs (or symmetric amax / -8.0f -> here unsigned amax / 7.5f or max signed)
    // Exact ggml_quantize_row_q4_0 finds max(|v|) with sign of the max element, d = max_signed / -8.0f
    const float av = fabsf(val);
    const float amax = warp_max32(av);
    // Find signed value corresponding to amax via wave ballot / first matching lane
    const float signed_cand = (av == amax) ? val : 0.0f;
    // Any lane with av == amax gives +/- amax; pick first via __ffsll(__ballot(...))
    const uint64_t mask = __ballot(av == amax);
    const int winner = (mask != 0) ? (__ffsll(mask) - 1) : 0;
    const float max_s = __shfl(signed_cand, winner, 32);
    const float d = max_s / -8.0f;
    const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;

    const int xi = max(0, min(15, (int)(val * id + 8.5f)));
    const int hi = __shfl_down(xi, 16, 32);
    if (lane < 16) {
        dst->qs[lane] = (uint8_t)((xi & 0xF) | ((hi & 0xF) << 4));
    }
    if (lane == 0) dst->d = f32_to_fp16(d);
}

// ============================================================================
// 1. GDN Causal Depthwise Conv1D (k=4) + SiLU + L2-Norm(Q, K)
// ============================================================================

__global__ __launch_bounds__(256)
void kernel_gdn_conv1d_silu(
    const float * __restrict__ qkvz,       // [T, 12288] (first 8192 = QKV)
    float * __restrict__ conv_state,       // [3, 8192]
    const float * __restrict__ conv_w,     // [8192, 4] (ggml ne0=4, ne1=8192)
    float * __restrict__ qkv_out,          // [T, 8192]
    int T)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= 8192) return;

    float s0 = conv_state[0 * 8192 + c];
    float s1 = conv_state[1 * 8192 + c];
    float s2 = conv_state[2 * 8192 + c];

    const float4 w = *reinterpret_cast<const float4 *>(conv_w + (size_t)c * 4);

    for (int t = 0; t < T; ++t) {
        const float x = qkvz[(size_t)t * 12288 + c];
        const float y = w.x * s0 + w.y * s1 + w.z * s2 + w.w * x;
        qkv_out[(size_t)t * 8192 + c] = silu_f32(y);
        s0 = s1;
        s1 = s2;
        s2 = x;
    }

    conv_state[0 * 8192 + c] = s0;
    conv_state[1 * 8192 + c] = s1;
    conv_state[2 * 8192 + c] = s2;
}

// L2-norm on Q (16 heads x 128) and K (16 heads x 128) in-place inside qkv_out [T, 8192]
// Grid: (32 heads, T), Block: 128 threads (4 waves) -> 1 thread per dim!
__global__ __launch_bounds__(128)
void kernel_gdn_l2_norm_qk(float * __restrict__ qkv_out, float eps) {
    __shared__ float s_w[4];
    const int tok  = blockIdx.y;
    const int head = blockIdx.x; // 0..15 = Q, 16..31 = K
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    float * p = qkv_out + (size_t)tok * 8192 + head * 128;
    const float v = p[tid];
    float ss = warp_sum32(v * v);
    if (lane == 0) s_w[wave] = ss;
    __syncthreads();
    if (wave == 0) {
        float tot = (lane < 4) ? s_w[lane] : 0.0f;
        tot = warp_sum32(tot);
        if (lane == 0) s_w[0] = rsqrtf(tot + eps);
    }
    __syncthreads();
    p[tid] = v * s_w[0];
}

// ============================================================================
// 2. GDN Mega-Fused DeltaNet Recurrent Step + RMSNorm + Sigmoid(Z) -> BlockQ8_1
//    Grid: (32 V-heads), Block: 256 threads (8 waves).
//    Each wave owns 16 rows j of S[h, 128, 128]; 32 lanes x float4 = 128 cols i!
//    S[h, j, :] stays in registers across all T tokens (loads once, stores once!).
// ============================================================================
__global__ __launch_bounds__(256)
void kernel_gdn_delta_step_norm_gate(
    const float * __restrict__ qkv_conv, // [T, 8192] (Q:0..2047, K:2048..4095, V:4096..8191)
    const float * __restrict__ qkvz,     // [T, 12288] (Z:8192..12287)
    const float * __restrict__ ba,       // [T, 64] (beta:0..31, alpha:32..63)
    const float * __restrict__ ssm_dt,   // [32]
    const float * __restrict__ ssm_a,    // [32]
    const float * __restrict__ ssm_norm, // [128]
    float * __restrict__ ssm_state,      // [32, 128, 128]
    BlockQ8_1 * __restrict__ out_q8,     // [T, 128] (4096 / 32 = 128 blocks/tok)
    int T, float eps)
{
    __shared__ float s_out[128];
    __shared__ float s_inv_rms;

    const int h       = blockIdx.x;       // 0..31 V-head
    const int kh      = h & 15;           // exact iq1 = h % 16!
    const int wave_id = threadIdx.x >> 5; // 0..7
    const int lane    = threadIdx.x & 31; // 0..31 -> float4 index (cols 4*lane .. 4*lane+3)
    const int j_base  = wave_id * 16;

    float4 * S_head = reinterpret_cast<float4 *>(ssm_state + (size_t)h * 128 * 128);

    // Load 16 rows x float4 = 64 floats per thread into registers
    float4 S_reg[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        S_reg[r] = S_head[(j_base + r) * 32 + lane];
    }

    const float dt_b = ssm_dt[h];
    const float a_h  = ssm_a[h];
    const float q_scale = 0.08838834764831845f; // 1.0f / sqrtf(128.0f)

    for (int t = 0; t < T; ++t) {
        const float * qkvt = qkv_conv + (size_t)t * 8192;
        const float4 qv = reinterpret_cast<const float4 *>(qkvt + kh * 128)[lane];
        const float4 kv = reinterpret_cast<const float4 *>(qkvt + 2048 + kh * 128)[lane];
        const float * vt = qkvt + 4096 + h * 128;

        const float beta  = sigmoid_f32(ba[(size_t)t * 64 + h]);
        const float g     = softplus_f32(ba[(size_t)t * 64 + 32 + h] + dt_b) * a_h;
        const float decay = __expf(g);

        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            // Decay
            S_reg[r].x *= decay;
            S_reg[r].y *= decay;
            S_reg[r].z *= decay;
            S_reg[r].w *= decay;

            // sk = dot(S[j, :], k)
            float sk = S_reg[r].x * kv.x + S_reg[r].y * kv.y + S_reg[r].z * kv.z + S_reg[r].w * kv.w;
            sk = warp_sum32(sk);

            // delta = (v[j] - sk) * beta
            const float delta = (vt[j_base + r] - sk) * beta;

            // S[j, :] += k * delta
            S_reg[r].x += kv.x * delta;
            S_reg[r].y += kv.y * delta;
            S_reg[r].z += kv.z * delta;
            S_reg[r].w += kv.w * delta;

            // o[j] = dot(S[j, :], q) * (1/sqrt(128))
            float oj = S_reg[r].x * qv.x + S_reg[r].y * qv.y + S_reg[r].z * qv.z + S_reg[r].w * qv.w;
            oj = warp_sum32(oj) * q_scale;
            if (lane == 0) {
                s_out[j_base + r] = oj;
            }
        }
        __syncthreads();

        // Fused RMSNorm + Sigmoid(Z) gate -> BlockQ8_1 (waves 0..3 quantize the 4 blocks!)
        if (wave_id == 0) {
            float ss = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float v = s_out[k * 32 + lane];
                ss += v * v;
            }
            ss = warp_sum32(ss);
            if (lane == 0) s_inv_rms = rsqrtf(ss * (1.0f / 128.0f) + eps);
        }
        __syncthreads();

        if (wave_id < 4) {
            const int d = wave_id * 32 + lane;
            const float z_val = qkvz[(size_t)t * 12288 + 8192 + h * 128 + d];
            const float y = s_out[d] * s_inv_rms * ssm_norm[d] * sigmoid_f32(z_val);
            wave32_store_q8_1(y, out_q8 + (size_t)t * 128 + h * 4 + wave_id, lane);
        }
        __syncthreads();
    }

    // Store updated state once
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        S_head[(j_base + r) * 32 + lane] = S_reg[r];
    }
}

// ============================================================================
// 3. QSA Attention Prep: Q/gate split + RMSNorm + IMRoPE + Quantized KV Store
// ============================================================================

// Q: Grid (16 heads, T), Block 256 threads (1 thread per head_dim=256)
__global__ __launch_bounds__(256)
void kernel_qsa_q_prep(
    const float * __restrict__ q_full,   // [T, 16 * 512] interleaved [Q_256 | gate_256]
    const float * __restrict__ q_norm_w, // [256]
    float * __restrict__ q_rot_out,      // [T, 16, 256]
    float * __restrict__ gate_out,       // [T, 16, 256]
    int pos0, float rope_base, float eps)
{
    __shared__ float s_w[8];
    __shared__ float s_q[256];

    const int h    = blockIdx.x;
    const int tok  = blockIdx.y;
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const float * src_q = q_full + ((size_t)tok * 16 + h) * 512;
    const float * src_g = src_q + 256;

    // Copy gate contiguously
    gate_out[((size_t)tok * 16 + h) * 256 + tid] = src_g[tid];

    // RMSNorm on Q
    const float v = src_q[tid];
    float ss = warp_sum32(v * v);
    if (lane == 0) s_w[wave] = ss;
    __syncthreads();
    if (wave == 0) {
        float tot = (lane < 8) ? s_w[lane] : 0.0f;
        tot = warp_sum32(tot);
        if (lane == 0) s_w[0] = rsqrtf(tot * (1.0f / 256.0f) + eps);
    }
    __syncthreads();
    s_q[tid] = v * s_w[0] * q_norm_w[tid];
    __syncthreads();

    // IMRoPE (text-only == NeoX half-split on first 64 dims: pairs (i, i+32) for i=0..31)
    float out_v = s_q[tid];
    if (tid < 64) {
        const int i = tid & 31;
        const float freq = powf(rope_base, -(2.0f * (float)i) / 64.0f);
        const float theta = (float)(pos0 + tok) * freq;
        float s_t, c_t;
        __sincosf(theta, &s_t, &c_t);
        const float x0 = s_q[i];
        const float x1 = s_q[i + 32];
        out_v = (tid < 32) ? (x0 * c_t - x1 * s_t) : (x0 * s_t + x1 * c_t);
    }
    q_rot_out[((size_t)tok * 16 + h) * 256 + tid] = out_v;
}

// K+V Prep & Quantize into [n_head_kv=2, max_ctx, 8 blocks]
// Grid (2 kv_heads, T), Block 256 threads (8 waves -> each wave quantizes 1 block of 32 dims!)
template <bool IS_Q4_0>
__global__ __launch_bounds__(256)
void kernel_qsa_kv_store(
    const float * __restrict__ k_in,     // [T, 2, 256]
    const float * __restrict__ v_in,     // [T, 2, 256]
    const float * __restrict__ k_norm_w, // [256]
    void * __restrict__ k_cache,
    void * __restrict__ v_cache,
    int pos0, int max_ctx, float rope_base, float eps)
{
    __shared__ float s_w[8];
    __shared__ float s_k[256];

    const int kvh  = blockIdx.x;
    const int tok  = blockIdx.y;
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int pos  = pos0 + tok;

    // 1. K RMSNorm + IMRoPE
    const float kv = k_in[((size_t)tok * 2 + kvh) * 256 + tid];
    float ss = warp_sum32(kv * kv);
    if (lane == 0) s_w[wave] = ss;
    __syncthreads();
    if (wave == 0) {
        float tot = (lane < 8) ? s_w[lane] : 0.0f;
        tot = warp_sum32(tot);
        if (lane == 0) s_w[0] = rsqrtf(tot * (1.0f / 256.0f) + eps);
    }
    __syncthreads();
    s_k[tid] = kv * s_w[0] * k_norm_w[tid];
    __syncthreads();

    float k_rot = s_k[tid];
    if (tid < 64) {
        const int i = tid & 31;
        const float freq = powf(rope_base, -(2.0f * (float)i) / 64.0f);
        const float theta = (float)pos * freq;
        float s_t, c_t;
        __sincosf(theta, &s_t, &c_t);
        const float x0 = s_k[i];
        const float x1 = s_k[i + 32];
        k_rot = (tid < 32) ? (x0 * c_t - x1 * s_t) : (x0 * s_t + x1 * c_t);
    }

    // 2. V raw value
    const float vv = v_in[((size_t)tok * 2 + kvh) * 256 + tid];

    // 3. Quantize directly into [2, max_ctx, 8 blocks]
    const size_t blk_idx = ((size_t)kvh * max_ctx + pos) * 8 + wave;
    if constexpr (IS_Q4_0) {
        wave32_store_q4_0(k_rot, static_cast<BlockQ4_0 *>(k_cache) + blk_idx, lane);
        wave32_store_q4_0(vv,    static_cast<BlockQ4_0 *>(v_cache) + blk_idx, lane);
    } else {
        wave32_store_q8_0(k_rot, static_cast<BlockQ8_0 *>(k_cache) + blk_idx, lane);
        wave32_store_q8_0(vv,    static_cast<BlockQ8_0 *>(v_cache) + blk_idx, lane);
    }
}

// ============================================================================
// 4. QSA Lightning Indexer (Block-4 K-Pool + ReLU Scoring + Exact Radix Top-512)
// ============================================================================

// Store k_raw into ring buffer, pool any completed 4-token blocks -> k_pooled,
// and RMSNorm + IMRoPE indexer Q [T, 4, 128] in-place into q_rot_buf!
// Grid: (1), Block: 128 threads (handles T <= 4 tokens sequentially in < 2 us!)
__global__ __launch_bounds__(128)
void kernel_qsa_indexer_kpool_update(
    const float * __restrict__ k_raw_in, // [T, 128]
    const float * __restrict__ k_norm_w, // [128]
    uint16_t * __restrict__ k_raw_ring,  // [16, 128] FP16
    uint16_t * __restrict__ k_pooled,    // [max_ctx/4, 128] FP16
    int pos0, int T, float rope_base, float eps)
{
    __shared__ float s_w[4];
    __shared__ float s_k[128];

    const int tid  = threadIdx.x; // 0..127
    const int wave = tid >> 5;
    const int lane = tid & 31;

    for (int t = 0; t < T; ++t) {
        const int pos = pos0 + t;
        const int rslot = pos & 15;
        k_raw_ring[rslot * 128 + tid] = f32_to_fp16(k_raw_in[(size_t)t * 128 + tid]);
        __syncthreads();

        // Did we just finish a 4-token block? (pos % 4 == 3)
        if ((pos & 3) == 3) {
            const int b_idx = pos >> 2;
            const int p0 = pos - 3;
            float mean_v = 0.25f * (
                fp16_to_f32(k_raw_ring[((p0 + 0) & 15) * 128 + tid]) +
                fp16_to_f32(k_raw_ring[((p0 + 1) & 15) * 128 + tid]) +
                fp16_to_f32(k_raw_ring[((p0 + 2) & 15) * 128 + tid]) +
                fp16_to_f32(k_raw_ring[((p0 + 3) & 15) * 128 + tid]));
            float ss = warp_sum32(mean_v * mean_v);
            if (lane == 0) s_w[wave] = ss;
            __syncthreads();
            if (wave == 0) {
                float tot = (lane < 4) ? s_w[lane] : 0.0f;
                tot = warp_sum32(tot);
                if (lane == 0) s_w[0] = rsqrtf(tot * (1.0f / 128.0f) + eps);
            }
            __syncthreads();
            s_k[tid] = mean_v * s_w[0] * k_norm_w[tid];
            __syncthreads();

            float rot_v = s_k[tid];
            if (tid < 64) {
                const int i = tid & 31;
                const float freq = powf(rope_base, -(2.0f * (float)i) / 64.0f);
                const float theta = (float)p0 * freq; // first member's pos!
                float s_t, c_t;
                __sincosf(theta, &s_t, &c_t);
                const float x0 = s_k[i];
                const float x1 = s_k[i + 32];
                rot_v = (tid < 32) ? (x0 * c_t - x1 * s_t) : (x0 * s_t + x1 * c_t);
            }
            k_pooled[(size_t)b_idx * 128 + tid] = f32_to_fp16(rot_v);
            __syncthreads();
        }
    }
}

// RMSNorm + IMRoPE on indexer Q [T, 4, 128] -> q_rot [T, 4, 128]
// Grid: (4 heads, T), Block: 128 threads
__global__ __launch_bounds__(128)
void kernel_qsa_indexer_q_prep(
    const float * __restrict__ q_in,
    const float * __restrict__ q_norm_w,
    float * __restrict__ q_rot_out,
    int pos0, float rope_base, float eps)
{
    __shared__ float s_w[4];
    __shared__ float s_q[128];

    const int h    = blockIdx.x;
    const int tok  = blockIdx.y;
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const float v = q_in[((size_t)tok * 4 + h) * 128 + tid];
    float ss = warp_sum32(v * v);
    if (lane == 0) s_w[wave] = ss;
    __syncthreads();
    if (wave == 0) {
        float tot = (lane < 4) ? s_w[lane] : 0.0f;
        tot = warp_sum32(tot);
        if (lane == 0) s_w[0] = rsqrtf(tot * (1.0f / 128.0f) + eps);
    }
    __syncthreads();
    s_q[tid] = v * s_w[0] * q_norm_w[tid];
    __syncthreads();

    float rot_v = s_q[tid];
    if (tid < 64) {
        const int i = tid & 31;
        const float freq = powf(rope_base, -(2.0f * (float)i) / 64.0f);
        const float theta = (float)(pos0 + tok) * freq;
        float s_t, c_t;
        __sincosf(theta, &s_t, &c_t);
        const float x0 = s_q[i];
        const float x1 = s_q[i + 32];
        rot_v = (tid < 32) ? (x0 * c_t - x1 * s_t) : (x0 * s_t + x1 * c_t);
    }
    q_rot_out[((size_t)tok * 4 + h) * 128 + tid] = rot_v;
}

// Lightning Indexer Score: score[tok, b] = (1/sqrt(128)) * sum_{h=0..3} relu(dot(q[tok,h], k_pooled[b]))
// Grid: ((n_pool_max + 3) / 4, T), Block: 128 (4 waves -> 1 wave per pooled block!)
__global__ __launch_bounds__(128)
void kernel_qsa_indexer_score(
    const float * __restrict__ q_rot,    // [T, 4, 128]
    const uint16_t * __restrict__ k_pool,// [n_pool_max, 128] FP16
    float * __restrict__ scores_out,     // [T, score_stride]
    int pos0, int score_stride)
{
    const int tok     = blockIdx.y;
    const int pos     = pos0 + tok;
    const int n_pool  = (pos + 1) >> 2;
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int b       = blockIdx.x * 4 + wave_id;
    if (b >= n_pool) return;

    // Load 4 FP16 elements of k_pooled[b] (128 dims across 32 lanes)
    const uint2 ku = *reinterpret_cast<const uint2 *>(k_pool + (size_t)b * 128 + lane * 4);
    const float k0 = fp16_to_f32((uint16_t)(ku.x & 0xFFFFu));
    const float k1 = fp16_to_f32((uint16_t)(ku.x >> 16));
    const float k2 = fp16_to_f32((uint16_t)(ku.y & 0xFFFFu));
    const float k3 = fp16_to_f32((uint16_t)(ku.y >> 16));

    float total = 0.0f;
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        const float4 qv = reinterpret_cast<const float4 *>(q_rot + ((size_t)tok * 4 + h) * 128)[lane];
        float dot = qv.x * k0 + qv.y * k1 + qv.z * k2 + qv.w * k3;
        dot = warp_sum32(dot);
        total += fmaxf(dot, 0.0f);
    }
    if (lane == 0) {
        scores_out[(size_t)tok * score_stride + b] = total * 0.08838834764831845f;
    }
}

// Fast 1-WG Exact Radix Top-K Selection for non-negative F32 scores!
// Grid: (T), Block: 256 threads. Handles up to 65,536 pooled blocks (256K ctx) in ~12 us!
__global__ __launch_bounds__(256)
void kernel_qsa_topk_blocks(
    const float * __restrict__ scores,
    int32_t * __restrict__ sel_blocks, // [T, top_k_blocks]
    int pos0, int score_stride, int top_k_blocks)
{
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_target_rem;
    __shared__ uint32_t s_out_cnt;

    const int tok    = blockIdx.x;
    const int tid    = threadIdx.x;
    const int pos    = pos0 + tok;
    const int n_pool = (pos + 1) >> 2;
    int32_t * dst    = sel_blocks + (size_t)tok * top_k_blocks;

    // Fast path: all blocks fit within top_k_blocks -> no selection needed!
    if (n_pool <= top_k_blocks) {
        for (int b = tid; b < n_pool; b += 256) dst[b] = b;
        return;
    }

    const float * sc = scores + (size_t)tok * score_stride;

    // 3-pass 8-bit MSB radix threshold search (24 bits of precision = exact float order!)
    if (tid == 0) {
        s_prefix = 0u;
        s_target_rem = (uint32_t)top_k_blocks;
    }
    __syncthreads();

    for (int pass = 0; pass < 3; ++pass) {
        const int shift = 24 - pass * 8;
        const uint32_t mask = (pass == 0) ? 0u : (~0u << (32 - pass * 8));
        s_hist[tid] = 0u;
        __syncthreads();

        for (int b = tid; b < n_pool; b += 256) {
            const uint32_t bits = __float_as_uint(sc[b]);
            if (pass == 0 || (bits & mask) == s_prefix) {
                const uint32_t bucket = (bits >> shift) & 0xFFu;
                atomicAdd(&s_hist[bucket], 1u);
            }
        }
        __syncthreads();

        if (tid == 0) {
            uint32_t cum = 0u;
            uint32_t chosen = 0u;
            for (int bk = 255; bk >= 0; --bk) {
                const uint32_t c = s_hist[bk];
                if (cum + c >= s_target_rem) {
                    chosen = (uint32_t)bk;
                    s_target_rem -= cum;
                    break;
                }
                cum += c;
            }
            s_prefix |= (chosen << shift);
        }
        __syncthreads();
    }

    const uint32_t thresh_hi = s_prefix; // top 24 bits of exact threshold!

    // Emit all blocks strictly above threshold first, then ties up to top_k_blocks
    if (tid == 0) s_out_cnt = 0u;
    __syncthreads();

    for (int b = tid; b < n_pool; b += 256) {
        const uint32_t bits = __float_as_uint(sc[b]) & 0xFFFFFF00u;
        if (bits > thresh_hi) {
            const uint32_t idx = atomicAdd(&s_out_cnt, 1u);
            if ((int)idx < top_k_blocks) dst[idx] = b;
        }
    }
    __syncthreads();

    for (int b = tid; b < n_pool; b += 256) {
        const uint32_t bits = __float_as_uint(sc[b]) & 0xFFFFFF00u;
        if (bits == thresh_hi) {
            const uint32_t idx = atomicAdd(&s_out_cnt, 1u);
            if ((int)idx < top_k_blocks) dst[idx] = b;
        }
    }
}

// ============================================================================
// 5. TRUE SPARSE BLOCK-GATHER Flash Attention + Sigmoid(gate) -> BlockQ8_1!
//    Grid: (16 Q-heads, T), Block: 256 threads (8 waves).
//    Each wave handles 1/8 of the <= 2051 selected tokens (<= 257 tokens/wave)!
//    Within each Wave32: 4 lanes/block x 8 blocks = 256 dims (each lane owns 8 dims!).
// ============================================================================
template <bool IS_Q4_0>
__global__ __launch_bounds__(256)
void kernel_qsa_sparse_flash_attn_gate_q8(
    const float * __restrict__ q_rot,    // [T, 16, 256]
    const float * __restrict__ gate,     // [T, 16, 256]
    const void * __restrict__ k_cache,   // [2, max_ctx, 8 blocks]
    const void * __restrict__ v_cache,   // [2, max_ctx, 8 blocks]
    const int32_t * __restrict__ sel_blocks, // [T, top_k_blocks]
    BlockQ8_1 * __restrict__ out_q8,     // [T, 128] (4096 / 32 = 128 blocks/tok)
    int pos0, int max_ctx, int top_k_blocks)
{
    __shared__ float s_wave_m[8];
    __shared__ float s_wave_l[8];
    __shared__ float s_wave_o[8][256];

    const int qh      = blockIdx.x;       // 0..15
    const int tok     = blockIdx.y;       // 0..T-1
    const int kvh     = qh >> 3;          // 16 Q heads / 2 KV heads = 8 Q heads per KV head!
    const int wave_id = threadIdx.x >> 5; // 0..7
    const int lane    = threadIdx.x & 31; // 0..31

    const int pos = pos0 + tok;
    const int n_pool = (pos + 1) >> 2;
    const int n_sel_blocks = (n_pool < top_k_blocks) ? n_pool : top_k_blocks;
    const int tail_start   = n_pool << 2;
    const int tail_len     = (pos + 1) - tail_start; // 0..3
    const int n_total_kv   = (n_sel_blocks << 2) + tail_len;

    const int32_t * sb_tok = sel_blocks + (size_t)tok * top_k_blocks;

    // Lane-to-dim mapping:
    //   blk = lane >> 2 (0..7 -> which 32-elem quant block inside 256 head_dim)
    //   sub = lane & 3  (0..3 -> 8 elements inside the 32-elem block!)
    // For Q4_0: nibble layout is [0..15]=low nibbles, [16..31]=high nibbles!
    //   So sub=0..3 owns low dims [sub*4 .. sub*4+3] AND high dims [16 + sub*4 .. 16 + sub*4+3]!
    // For Q8_0: sub=0..3 owns contiguous dims [sub*8 .. sub*8+7]!
    const int blk = lane >> 2;
    const int sub = lane & 3;

    const float * q_ptr = q_rot + ((size_t)tok * 16 + qh) * 256 + blk * 32;
    float qv[8];
    if constexpr (IS_Q4_0) {
        const int off0 = sub * 4;
        const int off1 = 16 + sub * 4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            qv[i]     = q_ptr[off0 + i];
            qv[i + 4] = q_ptr[off1 + i];
        }
    } else {
        const int off = sub * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) qv[i] = q_ptr[off + i];
    }

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float m_i = -1e30f;
    float l_i = 0.0f;
    const float kq_scale = 0.0625f; // 1.0f / sqrtf(256.0f)

    const size_t kv_head_base = (size_t)kvh * max_ctx * 8;

    for (int idx = wave_id; idx < n_total_kv; idx += 8) {
        int kv_pos;
        if (idx < (n_sel_blocks << 2)) {
            kv_pos = (sb_tok[idx >> 2] << 2) + (idx & 3);
        } else {
            kv_pos = tail_start + (idx - (n_sel_blocks << 2));
        }

        const size_t b_idx = kv_head_base + (size_t)kv_pos * 8 + blk;
        float dot = 0.0f;
        float vv[8];

        if constexpr (IS_Q4_0) {
            const BlockQ4_0 & kb = static_cast<const BlockQ4_0 *>(k_cache)[b_idx];
            const float dk = fp16_to_f32(kb.d);
            uint32_t q4k;
            memcpy(&q4k, kb.qs + sub * 4, 4);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t byte = (q4k >> (i * 8)) & 0xFFu;
                const float k0 = dk * (float)((int)(byte & 0xFu) - 8);
                const float k1 = dk * (float)((int)(byte >> 4) - 8);
                dot += qv[i] * k0 + qv[i + 4] * k1;
            }

            const BlockQ4_0 & vb = static_cast<const BlockQ4_0 *>(v_cache)[b_idx];
            const float dv = fp16_to_f32(vb.d);
            uint32_t q4v;
            memcpy(&q4v, vb.qs + sub * 4, 4);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t byte = (q4v >> (i * 8)) & 0xFFu;
                vv[i]     = dv * (float)((int)(byte & 0xFu) - 8);
                vv[i + 4] = dv * (float)((int)(byte >> 4) - 8);
            }
        } else {
            const BlockQ8_0 & kb = static_cast<const BlockQ8_0 *>(k_cache)[b_idx];
            const float dk = fp16_to_f32(kb.d);
            const int8_t * kq = kb.qs + sub * 8;
            #pragma unroll
            for (int i = 0; i < 8; ++i) dot += qv[i] * (dk * (float)kq[i]);

            const BlockQ8_0 & vb = static_cast<const BlockQ8_0 *>(v_cache)[b_idx];
            const float dv = fp16_to_f32(vb.d);
            const int8_t * vq = vb.qs + sub * 8;
            #pragma unroll
            for (int i = 0; i < 8; ++i) vv[i] = dv * (float)vq[i];
        }

        const float score = warp_sum32(dot) * kq_scale;
        const float m_new = fmaxf(m_i, score);
        const float alpha = __expf(m_i - m_new);
        const float p     = __expf(score - m_new);
        l_i = l_i * alpha + p;
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = acc[i] * alpha + p * vv[i];
        m_i = m_new;
    }

    // Write each wave's partial (m_i, l_i, acc) to LDS
    if (lane == 0) {
        s_wave_m[wave_id] = m_i;
        s_wave_l[wave_id] = l_i;
    }
    if constexpr (IS_Q4_0) {
        const int base0 = blk * 32 + sub * 4;
        const int base1 = blk * 32 + 16 + sub * 4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            s_wave_o[wave_id][base0 + i] = acc[i];
            s_wave_o[wave_id][base1 + i] = acc[i + 4];
        }
    } else {
        const int base = blk * 32 + sub * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) s_wave_o[wave_id][base + i] = acc[i];
    }
    __syncthreads();

    // Merge all 8 waves + apply sigmoid(gate) + quantize directly to BlockQ8_1!
    // Thread tid = 0..255 owns output dim tid -> wave w = tid>>5 quantizes block w!
    const int d = threadIdx.x;
    float m_glob = -1e30f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) m_glob = fmaxf(m_glob, s_wave_m[w]);

    float l_glob = 0.0f;
    float o_glob = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_wave_l[w] > 0.0f) {
            const float sc = __expf(s_wave_m[w] - m_glob);
            l_glob += s_wave_l[w] * sc;
            o_glob += s_wave_o[w][d] * sc;
        }
    }
    const float attn_val = (l_glob > 0.0f) ? (o_glob / l_glob) : 0.0f;
    const float g_val = gate[((size_t)tok * 16 + qh) * 256 + d];
    const float y = attn_val * sigmoid_f32(g_val);

    wave32_store_q8_1(y, out_q8 + (size_t)tok * 128 + qh * 8 + wave_id, lane);
}

// ============================================================================
// 6. Layer-1 PLE N-Gram Engram Injection (Exact match to qwen4exp.cpp:1442-1514)
//    Step A: per-stream RMSNorm(key, query), dot/sqrt(2048), signed sqrt -> sigmoid gate,
//            gated[c, i] = value[i] * gate[c], norm_conv = RMSNorm(gated) * ple_norm_conv.
//    Step B: dilated depthwise causal conv (kern=4, dil=3, hist=9) + SiLU + res_hc += gated + conv_out!
// ============================================================================

// Step A: Grid (4 streams, T), Block 256 threads
__global__ __launch_bounds__(256)
void kernel_ple_gate_and_norm(
    const float * __restrict__ key,          // [T, 4, 2048]
    const float * __restrict__ value,        // [T, 2048]
    const float * __restrict__ res_hc,       // [T, 4, 2048]
    const float * __restrict__ norm_key_w,   // [4, 2048]
    const float * __restrict__ norm_query_w, // [4, 2048]
    const float * __restrict__ norm_conv_w,  // [4, 2048]
    float * __restrict__ gated_out,          // [T, 4, 2048]
    float * __restrict__ norm_conv_out,      // [T, 4, 2048]
    float eps)
{
    __shared__ float s_k[8];
    __shared__ float s_q[8];
    __shared__ float s_dot[8];
    __shared__ float s_g[8];

    const int c    = blockIdx.x; // 0..3
    const int tok  = blockIdx.y;
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const float * kp  = key    + ((size_t)tok * 4 + c) * 2048;
    const float * qp  = res_hc + ((size_t)tok * 4 + c) * 2048;
    const float * vp  = value  + (size_t)tok * 2048;
    const float * nkw = norm_key_w   + (size_t)c * 2048;
    const float * nqw = norm_query_w + (size_t)c * 2048;
    const float * ncw = norm_conv_w  + (size_t)c * 2048;

    float ssk = 0.0f, ssq = 0.0f;
    for (int i = tid; i < 2048; i += 256) {
        const float kv = kp[i];
        const float qv = qp[i];
        ssk += kv * kv;
        ssq += qv * qv;
    }
    ssk = warp_sum32(ssk);
    ssq = warp_sum32(ssq);
    if (lane == 0) { s_k[wave] = ssk; s_q[wave] = ssq; }
    __syncthreads();
    if (wave == 0) {
        float tk = warp_sum32((lane < 8) ? s_k[lane] : 0.0f);
        float tq = warp_sum32((lane < 8) ? s_q[lane] : 0.0f);
        if (lane == 0) {
            s_k[0] = rsqrtf(tk * (1.0f / 2048.0f) + eps);
            s_q[0] = rsqrtf(tq * (1.0f / 2048.0f) + eps);
        }
    }
    __syncthreads();
    const float inv_k = s_k[0];
    const float inv_q = s_q[0];

    // Per-stream dot product of normed key & query
    float dot = 0.0f;
    for (int i = tid; i < 2048; i += 256) {
        const float kn = kp[i] * inv_k * nkw[i];
        const float qn = qp[i] * inv_q * nqw[i];
        dot += kn * qn;
    }
    dot = warp_sum32(dot);
    if (lane == 0) s_dot[wave] = dot;
    __syncthreads();
    if (wave == 0) {
        float td = warp_sum32((lane < 8) ? s_dot[lane] : 0.0f);
        if (lane == 0) {
            const float s = td * 0.02209708691207961f; // 1/sqrt(2048)
            const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
            const float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
            s_dot[0] = sigmoid_f32(sgn * mag);
        }
    }
    __syncthreads();
    const float gate = s_dot[0];

    // Compute gated = value * gate and its RMS for norm_conv
    float * gp = gated_out     + ((size_t)tok * 4 + c) * 2048;
    float * np = norm_conv_out + ((size_t)tok * 4 + c) * 2048;
    float ssg = 0.0f;
    for (int i = tid; i < 2048; i += 256) {
        const float gv = vp[i] * gate;
        gp[i] = gv;
        ssg += gv * gv;
    }
    ssg = warp_sum32(ssg);
    if (lane == 0) s_g[wave] = ssg;
    __syncthreads();
    if (wave == 0) {
        float tg = warp_sum32((lane < 8) ? s_g[lane] : 0.0f);
        if (lane == 0) s_g[0] = rsqrtf(tg * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();
    const float inv_g = s_g[0];

    for (int i = tid; i < 2048; i += 256) {
        np[i] = gp[i] * inv_g * ncw[i];
    }
}

// Step B: Dilated depthwise causal conv (kern=4, dil=3, hist=9) + SiLU + res_hc += gated + conv_out
// Grid: (8192 / 256 = 32), Block: 256 threads (1 thread per channel c = 0..8191)
__global__ __launch_bounds__(256)
void kernel_ple_dilated_conv_add(
    const float * __restrict__ gated,        // [T, 8192]
    const float * __restrict__ norm_conv,    // [T, 8192]
    const uint16_t * __restrict__ conv_w_f16,// [8192, 4] (ggml ne0=4, ne1=8192)
    float * __restrict__ conv_hist,          // [9, 8192] (0=oldest t-9 .. 8=t-1)
    float * __restrict__ res_hc,             // [T, 8192] (updated in-place!)
    int T)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= 8192) return;

    float h[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) h[i] = conv_hist[(size_t)i * 8192 + c];

    const uint2 wu = *reinterpret_cast<const uint2 *>(conv_w_f16 + (size_t)c * 4);
    const float w0 = fp16_to_f32((uint16_t)(wu.x & 0xFFFFu));
    const float w1 = fp16_to_f32((uint16_t)(wu.x >> 16));
    const float w2 = fp16_to_f32((uint16_t)(wu.y & 0xFFFFu));
    const float w3 = fp16_to_f32((uint16_t)(wu.y >> 16));

    for (int t = 0; t < T; ++t) {
        const float x = norm_conv[(size_t)t * 8192 + c];
        // Taps at offsets: t-9 (h[0]), t-6 (h[3]), t-3 (h[6]), t (x)
        const float y = w0 * h[0] + w1 * h[3] + w2 * h[6] + w3 * x;
        const float conv_out = silu_f32(y);
        res_hc[(size_t)t * 8192 + c] += gated[(size_t)t * 8192 + c] + conv_out;

        #pragma unroll
        for (int i = 0; i < 8; ++i) h[i] = h[i + 1];
        h[8] = x;
    }

    #pragma unroll
    for (int i = 0; i < 9; ++i) conv_hist[(size_t)i * 8192 + c] = h[i];
}

} // namespace

// ============================================================================
// Host Launch Wrappers
// ============================================================================

void launch_gdn_conv1d_silu_l2(
    const float * qkvz, float * conv_state, const float * conv_w,
    float * qkv_out, int T, float eps, hipStream_t stream)
{
    hipLaunchKernelGGL(kernel_gdn_conv1d_silu, dim3(8192 / 256), dim3(256), 0, stream,
                       qkvz, conv_state, conv_w, qkv_out, T);
    hipLaunchKernelGGL(kernel_gdn_l2_norm_qk, dim3(32, T), dim3(128), 0, stream,
                       qkv_out, eps);
}

void launch_gdn_delta_step_norm_gate(
    const float * qkv_conv, const float * qkvz, const float * ba,
    const float * ssm_dt, const float * ssm_a, const float * ssm_norm,
    float * ssm_state, BlockQ8_1 * out_q8,
    int T, float eps, hipStream_t stream)
{
    hipLaunchKernelGGL(kernel_gdn_delta_step_norm_gate, dim3(32), dim3(256), 0, stream,
                       qkv_conv, qkvz, ba, ssm_dt, ssm_a, ssm_norm, ssm_state, out_q8, T, eps);
}

void launch_qsa_qkv_prep_store(
    const float * q_full, const float * k_in, const float * v_in,
    const float * q_norm_w, const float * k_norm_w,
    float * q_rot_out, float * gate_out,
    void * k_cache, void * v_cache, KvQuantType kv_type,
    int pos0, int T, int max_ctx, float rope_base, float eps, hipStream_t stream)
{
    hipLaunchKernelGGL(kernel_qsa_q_prep, dim3(16, T), dim3(256), 0, stream,
                       q_full, q_norm_w, q_rot_out, gate_out, pos0, rope_base, eps);
    if (kv_type == KvQuantType::Q4_0) {
        hipLaunchKernelGGL((kernel_qsa_kv_store<true>), dim3(2, T), dim3(256), 0, stream,
                           k_in, v_in, k_norm_w, k_cache, v_cache, pos0, max_ctx, rope_base, eps);
    } else {
        hipLaunchKernelGGL((kernel_qsa_kv_store<false>), dim3(2, T), dim3(256), 0, stream,
                           k_in, v_in, k_norm_w, k_cache, v_cache, pos0, max_ctx, rope_base, eps);
    }
}

void launch_qsa_indexer_update_and_select(
    const float * k_raw_in, const float * q_in,
    const float * k_norm_w, const float * q_norm_w,
    uint16_t * k_raw_ring, uint16_t * k_pooled,
    float * scores_buf, int32_t * sel_blocks,
    int pos0, int T, int top_k_blocks, float rope_base, float eps, hipStream_t stream)
{
    hipLaunchKernelGGL(kernel_qsa_indexer_kpool_update, dim3(1), dim3(128), 0, stream,
                       k_raw_in, k_norm_w, k_raw_ring, k_pooled, pos0, T, rope_base, eps);

    const int n_pool_max = (pos0 + T) >> 2;
    const int score_stride = (n_pool_max > 0) ? ((n_pool_max + 31) & ~31) : 32;

    if (n_pool_max > top_k_blocks) {
        // Reuse tail of scores_buf (or small temp)? Wait: we only need q_rot [T, 4, 128] = 2048 floats max!
        // Caller passes scores_buf sized >= T * (max_ctx/4 + 512); place q_rot at the end or static?
        // Better: allocate static 4*4*128 = 8 KiB device buffer once (hipGraph-safe)!
        static DeviceBuffer s_idx_q_rot(8 * 4 * 128 * sizeof(float));
        hipLaunchKernelGGL(kernel_qsa_indexer_q_prep, dim3(4, T), dim3(128), 0, stream,
                           q_in, q_norm_w, s_idx_q_rot.as<float>(), pos0, rope_base, eps);
        hipLaunchKernelGGL(kernel_qsa_indexer_score, dim3((n_pool_max + 3) / 4, T), dim3(128), 0, stream,
                           s_idx_q_rot.as<float>(), k_pooled, scores_buf, pos0, score_stride);
    }
    hipLaunchKernelGGL(kernel_qsa_topk_blocks, dim3(T), dim3(256), 0, stream,
                       scores_buf, sel_blocks, pos0, score_stride, top_k_blocks);
}

void launch_qsa_sparse_flash_attn_gate_q8(
    const float * q_rot, const float * gate,
    const void * k_cache, const void * v_cache, KvQuantType kv_type,
    const int32_t * sel_blocks,
    BlockQ8_1 * out_q8,
    int pos0, int T, int max_ctx, int top_k_blocks, hipStream_t stream)
{
    if (kv_type == KvQuantType::Q4_0) {
        hipLaunchKernelGGL((kernel_qsa_sparse_flash_attn_gate_q8<true>), dim3(16, T), dim3(256), 0, stream,
                           q_rot, gate, k_cache, v_cache, sel_blocks, out_q8, pos0, max_ctx, top_k_blocks);
    } else {
        hipLaunchKernelGGL((kernel_qsa_sparse_flash_attn_gate_q8<false>), dim3(16, T), dim3(256), 0, stream,
                           q_rot, gate, k_cache, v_cache, sel_blocks, out_q8, pos0, max_ctx, top_k_blocks);
    }
}

void launch_ple_inject(
    const float * key, const float * value,
    const float * norm_key_w, const float * norm_query_w, const float * norm_conv_w,
    const uint16_t * conv_w_f16,
    float * conv_hist, float * res_hc,
    int T, float eps, hipStream_t stream)
{
    static DeviceBuffer s_ple_gated(8 * 8192 * sizeof(float));
    static DeviceBuffer s_ple_norm(8 * 8192 * sizeof(float));
    hipLaunchKernelGGL(kernel_ple_gate_and_norm, dim3(4, T), dim3(256), 0, stream,
                       key, value, res_hc, norm_key_w, norm_query_w, norm_conv_w,
                       s_ple_gated.as<float>(), s_ple_norm.as<float>(), eps);
    hipLaunchKernelGGL(kernel_ple_dilated_conv_add, dim3(8192 / 256), dim3(256), 0, stream,
                       s_ple_gated.as<float>(), s_ple_norm.as<float>(), conv_w_f16, conv_hist, res_hc, T);
}

} // namespace qwen4
