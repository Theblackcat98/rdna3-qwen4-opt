#include "qwen4/kernels.hpp"
#include "qwen4/hip_check.hpp"

#include <hip/hip_fp16.h>
#include <cmath>

namespace qwen4 {

namespace {

__device__ __forceinline__ int sdot4(int a, int b, int c) {
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
}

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

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __uint_as_float((uint32_t)b << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

__device__ __forceinline__ float4 load_fp16x4(const uint2 & v) {
    __half2 h0, h1;
    memcpy(&h0, &v.x, sizeof(h0));
    memcpy(&h1, &v.y, sizeof(h1));
    const float2 f0 = __half22float2(h0);
    const float2 f1 = __half22float2(h1);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

__device__ __forceinline__ uint2 pack_fp16x4(const float4 & f) {
    const __half2 h0 = __float22half2_rn(make_float2(f.x, f.y));
    const __half2 h1 = __float22half2_rn(make_float2(f.z, f.w));
    uint2 r;
    memcpy(&r.x, &h0, sizeof(h0));
    memcpy(&r.y, &h1, sizeof(h1));
    return r;
}

__device__ __forceinline__ float warp_sum32(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ __forceinline__ int warp_sum32_i32(int v) {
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

// Fused GDN Causal Depthwise Conv1D (k=4) + SiLU + In-Register L2-Norm(Q, K)
// Grid: (64 heads = 8192/128), Block: 128 (4 waves -> 1 thread/dim).
// Eliminates 30 separate kernel_gdn_l2_norm_qk launches & 30x [T,4096] global Q/K reloads!
__global__ __launch_bounds__(128)
void kernel_gdn_conv1d_silu_l2(
    const float * __restrict__ qkvz,       // [T, 12288] (first 8192 = QKV)
    float * __restrict__ conv_state,       // [n_slots, 3, 8192] (or [3, 8192] when d_state_slots == nullptr)
    const float * __restrict__ conv_w,     // [8192, 4] (ggml ne0=4, ne1=8192)
    float * __restrict__ qkv_out,          // [T, 8192]
    float * __restrict__ conv_snaps,       // optional legacy [3, 3, 8192]
    const int32_t * __restrict__ d_state_slots, // optional [1 + T]: {in_slot, out_slot_0..out_slot_{T-1}}
    int T, float eps)
{
    __shared__ float s_w[4];
    const int head = blockIdx.x;   // 0..15 = Q, 16..31 = K, 32..63 = V
    const int tid  = threadIdx.x;  // 0..127
    const int wave = tid >> 5;     // 0..3
    const int lane = tid & 31;
    const int c    = head * 128 + tid;
    const bool do_l2 = (head < 32);

    const int in_slot = d_state_slots ? d_state_slots[0] : 0;
    const float * st_in = conv_state + (size_t)in_slot * 3 * 8192;
    float s0 = st_in[0 * 8192 + c];
    float s1 = st_in[1 * 8192 + c];
    float s2 = st_in[2 * 8192 + c];

    const float4 w = *reinterpret_cast<const float4 *>(conv_w + (size_t)c * 4);

    for (int t = 0; t < T; ++t) {
        const float x = qkvz[(size_t)t * 12288 + c];
        const float y = w.x * s0 + w.y * s1 + w.z * s2 + w.w * x;
        float v = silu_f32(y);
        if (do_l2) {
            const float ss = warp_sum32(v * v);
            if (lane == 0) s_w[wave] = ss;
            __syncthreads();
            if (wave == 0) {
                float tot = (lane < 4) ? s_w[lane] : 0.0f;
                tot = warp_sum32(tot);
                if (lane == 0) s_w[0] = rsqrtf(tot + eps);
            }
            __syncthreads();
            const float inv_n = s_w[0];
            if (t + 1 < T) __syncthreads(); // protect s_w before next iteration writes s_w[wave]
            v *= inv_n;
        }
        qkv_out[(size_t)t * 8192 + c] = v;
        s0 = s1;
        s1 = s2;
        s2 = x;
        if (d_state_slots) {
            const int oslot = d_state_slots[1 + t];
            float * sn = conv_state + (size_t)oslot * 3 * 8192;
            sn[0 * 8192 + c] = s0;
            sn[1 * 8192 + c] = s1;
            sn[2 * 8192 + c] = s2;
        } else if (conv_snaps && t < T - 1) {
            float * sn = conv_snaps + (size_t)t * 3 * 8192;
            sn[0 * 8192 + c] = s0;
            sn[1 * 8192 + c] = s1;
            sn[2 * 8192 + c] = s2;
        }
    }

    if (!d_state_slots) {
        conv_state[0 * 8192 + c] = s0;
        conv_state[1 * 8192 + c] = s1;
        conv_state[2 * 8192 + c] = s2;
    }
}

// High-Occupancy 128-WG GDN DeltaNet Step (4 WGs/head x 32 heads = 128 WGs across 42 WGPs!)
// Each wave owns 8 rows j (32 VGPRs -> 2x wave occupancy vs 64 VGPRs!), saturating GDDR6!
__global__ __launch_bounds__(128)
void kernel_gdn_delta_step_128wg(
    const float * __restrict__ qkv_conv, // [T, 8192]
    const float * __restrict__ ba,       // [T, 64]
    const float * __restrict__ ssm_dt,   // [32]
    const float * __restrict__ ssm_a,    // [32]
    float * __restrict__ ssm_state,      // [n_slots, 32, 128, 128] (or [32, 128, 128])
    float * __restrict__ raw_out,        // [T, 32, 128] (tiny <= 64 KiB, stays in L2!)
    float * __restrict__ ssm_snaps,      // optional legacy [3, 32, 128, 128]
    const int32_t * __restrict__ d_state_slots, // optional [1 + T] ring slot map
    int T)
{
    const int h       = blockIdx.x;       // 0..31 V-head
    const int chunk   = blockIdx.y;       // 0..3 (32 rows per WG)
    const int kh      = h & 15;           // exact iq1 = h % 16
    const int wave_id = threadIdx.x >> 5; // 0..3
    const int lane    = threadIdx.x & 31; // 0..31 -> float4 index
    const int j_base  = chunk * 32 + wave_id * 8;

    const int in_slot = d_state_slots ? d_state_slots[0] : 0;
    float4 * S_head = reinterpret_cast<float4 *>(
        ssm_state + ((size_t)in_slot * 32 + h) * 128 * 128);

    float4 S_reg[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        S_reg[r] = S_head[(j_base + r) * 32 + lane];
    }

    const float dt_b = ssm_dt[h];
    const float a_h  = ssm_a[h];
    const float q_scale = 0.08838834764831845f;

    for (int t = 0; t < T; ++t) {
        const float * qkvt = qkv_conv + (size_t)t * 8192;
        const float4 qv = reinterpret_cast<const float4 *>(qkvt + kh * 128)[lane];
        const float4 kv = reinterpret_cast<const float4 *>(qkvt + 2048 + kh * 128)[lane];
        const float * vt = qkvt + 4096 + h * 128;

        const float beta  = sigmoid_f32(ba[(size_t)t * 64 + h]);
        const float g     = softplus_f32(ba[(size_t)t * 64 + 32 + h] + dt_b) * a_h;
        const float decay = __expf(g);

        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            S_reg[r].x *= decay;
            S_reg[r].y *= decay;
            S_reg[r].z *= decay;
            S_reg[r].w *= decay;

            float sk = S_reg[r].x * kv.x + S_reg[r].y * kv.y + S_reg[r].z * kv.z + S_reg[r].w * kv.w;
            sk = warp_sum32(sk);

            const float delta = (vt[j_base + r] - sk) * beta;

            S_reg[r].x += kv.x * delta;
            S_reg[r].y += kv.y * delta;
            S_reg[r].z += kv.z * delta;
            S_reg[r].w += kv.w * delta;

            float oj = S_reg[r].x * qv.x + S_reg[r].y * qv.y + S_reg[r].z * qv.z + S_reg[r].w * qv.w;
            oj = warp_sum32(oj) * q_scale;
            if (lane == 0) {
                raw_out[((size_t)t * 32 + h) * 128 + j_base + r] = oj;
            }
        }
        if (d_state_slots) {
            const int oslot = d_state_slots[1 + t];
            float4 * S_dst = reinterpret_cast<float4 *>(
                ssm_state + ((size_t)oslot * 32 + h) * 128 * 128);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                S_dst[(j_base + r) * 32 + lane] = S_reg[r];
            }
        } else if (ssm_snaps && t < T - 1) {
            float4 * S_snap = reinterpret_cast<float4 *>(
                ssm_snaps + ((size_t)t * 32 + h) * 128 * 128);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                S_snap[(j_base + r) * 32 + lane] = S_reg[r];
            }
        }
    }

    if (!d_state_slots) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            S_head[(j_base + r) * 32 + lane] = S_reg[r];
        }
    }
}

// BF16-stored GDN DeltaNet 128-WG Step: FULL FP32 compute in registers, BF16 storage (halves VRAM & state BW!)
__global__ __launch_bounds__(128)
void kernel_gdn_delta_step_128wg_bf16(
    const float * __restrict__ qkv_conv, // [T, 8192]
    const float * __restrict__ ba,       // [T, 64]
    const float * __restrict__ ssm_dt,   // [32]
    const float * __restrict__ ssm_a,    // [32]
    uint16_t * __restrict__ ssm_ring,    // [n_slots, 32, 128, 128] BF16
    float * __restrict__ raw_out,        // [T, 32, 128]
    const int32_t * __restrict__ d_state_slots, // optional [1 + T] ring slot map
    int T)
{
    const int h       = blockIdx.x;
    const int chunk   = blockIdx.y;
    const int kh      = h & 15;
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int j_base  = chunk * 32 + wave_id * 8;

    const int in_slot = d_state_slots ? d_state_slots[0] : 0;
    uint2 * S_head = reinterpret_cast<uint2 *>(
        ssm_ring + ((size_t)in_slot * 32 + h) * 128 * 128);

    float4 S_reg[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        S_reg[r] = load_fp16x4(S_head[(j_base + r) * 32 + lane]);
    }

    const float dt_b = ssm_dt[h];
    const float a_h  = ssm_a[h];
    const float q_scale = 0.08838834764831845f;

    for (int t = 0; t < T; ++t) {
        const float * qkvt = qkv_conv + (size_t)t * 8192;
        const float4 qv = reinterpret_cast<const float4 *>(qkvt + kh * 128)[lane];
        const float4 kv = reinterpret_cast<const float4 *>(qkvt + 2048 + kh * 128)[lane];
        const float * vt = qkvt + 4096 + h * 128;

        const float beta  = sigmoid_f32(ba[(size_t)t * 64 + h]);
        const float g     = softplus_f32(ba[(size_t)t * 64 + 32 + h] + dt_b) * a_h;
        const float decay = __expf(g);

        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            S_reg[r].x *= decay;
            S_reg[r].y *= decay;
            S_reg[r].z *= decay;
            S_reg[r].w *= decay;

            float sk = S_reg[r].x * kv.x + S_reg[r].y * kv.y + S_reg[r].z * kv.z + S_reg[r].w * kv.w;
            sk = warp_sum32(sk);

            const float delta = (vt[j_base + r] - sk) * beta;

            S_reg[r].x += kv.x * delta;
            S_reg[r].y += kv.y * delta;
            S_reg[r].z += kv.z * delta;
            S_reg[r].w += kv.w * delta;

            float oj = S_reg[r].x * qv.x + S_reg[r].y * qv.y + S_reg[r].z * qv.z + S_reg[r].w * qv.w;
            oj = warp_sum32(oj) * q_scale;
            if (lane == 0) {
                raw_out[((size_t)t * 32 + h) * 128 + j_base + r] = oj;
            }
        }
        if (d_state_slots) {
            const int oslot = d_state_slots[1 + t];
            uint2 * S_dst = reinterpret_cast<uint2 *>(
                ssm_ring + ((size_t)oslot * 32 + h) * 128 * 128);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                S_dst[(j_base + r) * 32 + lane] = pack_fp16x4(S_reg[r]);
            }
        }
    }

    if (!d_state_slots) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            S_head[(j_base + r) * 32 + lane] = pack_fp16x4(S_reg[r]);
        }
    }
}

// Stage 2: RMSNorm + Sigmoid(Z) -> BlockQ8_1 (Grid: (32 heads, T), Block: 128 threads -> ~2 us from L2!)
__global__ __launch_bounds__(128)
void kernel_gdn_norm_gate_q8(
    const float * __restrict__ raw_out,  // [T, 32, 128]
    const float * __restrict__ qkvz,     // [T, 12288] (Z at +8192)
    const float * __restrict__ ssm_norm, // [128]
    BlockQ8_1 * __restrict__ out_q8,     // [T, 128]
    float eps)
{
    __shared__ float s_w[4];
    const int h    = blockIdx.x;
    const int tok  = blockIdx.y;
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const float v = raw_out[((size_t)tok * 32 + h) * 128 + tid];
    float ss = warp_sum32(v * v);
    if (lane == 0) s_w[wave] = ss;
    __syncthreads();
    if (wave == 0) {
        float tot = warp_sum32((lane < 4) ? s_w[lane] : 0.0f);
        if (lane == 0) s_w[0] = rsqrtf(tot * (1.0f / 128.0f) + eps);
    }
    __syncthreads();

    const float z_val = qkvz[(size_t)tok * 12288 + 8192 + h * 128 + tid];
    const float y = v * s_w[0] * ssm_norm[tid] * sigmoid_f32(z_val);
    wave32_store_q8_1(y, out_q8 + (size_t)tok * 128 + h * 4 + wave, lane);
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
    float * __restrict__ ssm_snaps,      // optional [3, 32, 128, 128]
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
            S_reg[r].x *= decay;
            S_reg[r].y *= decay;
            S_reg[r].z *= decay;
            S_reg[r].w *= decay;

            float sk = S_reg[r].x * kv.x + S_reg[r].y * kv.y + S_reg[r].z * kv.z + S_reg[r].w * kv.w;
            sk = warp_sum32(sk);

            const float delta = (vt[j_base + r] - sk) * beta;

            S_reg[r].x += kv.x * delta;
            S_reg[r].y += kv.y * delta;
            S_reg[r].z += kv.z * delta;
            S_reg[r].w += kv.w * delta;

            float oj = S_reg[r].x * qv.x + S_reg[r].y * qv.y + S_reg[r].z * qv.z + S_reg[r].w * qv.w;
            oj = warp_sum32(oj) * q_scale;
            if (lane == 0) {
                s_out[j_base + r] = oj;
            }
        }
        // Save per-token state snapshot for zero-replay MTP rollback!
        if (ssm_snaps && t < T - 1) {
            float4 * S_snap = reinterpret_cast<float4 *>(
                ssm_snaps + ((size_t)t * 32 + h) * 128 * 128);
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                S_snap[(j_base + r) * 32 + lane] = S_reg[r];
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
    int pos0_arg, const int32_t * __restrict__ d_pos0, float rope_base, float eps)
{
    __shared__ float s_w[8];
    __shared__ float s_q[256];

    const int pos0 = d_pos0 ? *d_pos0 : pos0_arg;
    const int h    = blockIdx.x;
    const int tok  = blockIdx.y;
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const float * src_q = q_full + ((size_t)tok * 16 + h) * 512;
    const float * src_g = src_q + 256;

    gate_out[((size_t)tok * 16 + h) * 256 + tid] = src_g[tid];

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
template <bool IS_Q4_0>
__global__ __launch_bounds__(256)
void kernel_qsa_kv_store(
    const float * __restrict__ k_in,     // [T, 2, 256]
    const float * __restrict__ v_in,     // [T, 2, 256]
    const float * __restrict__ k_norm_w, // [256]
    void * __restrict__ k_cache,
    void * __restrict__ v_cache,
    int pos0_arg, const int32_t * __restrict__ d_pos0, int max_ctx, float rope_base, float eps)
{
    __shared__ float s_w[8];
    __shared__ float s_k[256];

    const int pos0 = d_pos0 ? *d_pos0 : pos0_arg;
    const int kvh  = blockIdx.x;
    const int tok  = blockIdx.y;
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int pos  = pos0 + tok;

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

    const float vv = v_in[((size_t)tok * 2 + kvh) * 256 + tid];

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
// 4. QSA Lightning Indexer (Block-4 K-Pool + ReLU Scoring + 32-WG Parallel Radix Top-512)
// ============================================================================

__global__ __launch_bounds__(128)
void kernel_qsa_indexer_kpool_update(
    const float * __restrict__ k_raw_in, // [T, 128]
    const float * __restrict__ k_norm_w, // [128]
    uint16_t * __restrict__ k_raw_ring,  // [16, 128] FP16
    int8_t * __restrict__ k_pooled_q,    // [max_ctx/4, 128] INT8 (128-byte aligned!)
    uint16_t * __restrict__ k_pooled_d,  // [max_ctx/4] FP16 scale
    int pos0_arg, const int32_t * __restrict__ d_pos0, int T, float rope_base, float eps)
{
    __shared__ float s_w[4];
    __shared__ float s_k[128];

    const int pos0 = d_pos0 ? *d_pos0 : pos0_arg;
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    for (int t = 0; t < T; ++t) {
        const int pos = pos0 + t;
        const int rslot = pos & 15;
        k_raw_ring[rslot * 128 + tid] = f32_to_fp16(k_raw_in[(size_t)t * 128 + tid]);
        __syncthreads();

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
                const float theta = (float)p0 * freq;
                float s_t, c_t;
                __sincosf(theta, &s_t, &c_t);
                const float x0 = s_k[i];
                const float x1 = s_k[i + 32];
                rot_v = (tid < 32) ? (x0 * c_t - x1 * s_t) : (x0 * s_t + x1 * c_t);
            }
            // Symmetric INT8 quantization over all 128 dims (halves 256K pool VRAM & bandwidth!)
            float wmax = warp_max32(fabsf(rot_v));
            if (lane == 0) s_w[wave] = wmax;
            __syncthreads();
            if (wave == 0) {
                float amax = warp_max32((lane < 4) ? s_w[lane] : 0.0f);
                if (lane == 0) {
                    s_w[0] = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                    k_pooled_d[b_idx] = f32_to_fp16(amax / 127.0f);
                }
            }
            __syncthreads();
            const int q = max(-127, min(127, __float2int_rn(rot_v * s_w[0])));
            k_pooled_q[(size_t)b_idx * 128 + tid] = (int8_t)q;
            __syncthreads();
        }
    }
}

__global__ __launch_bounds__(128)
void kernel_qsa_indexer_q_prep_int8(
    const float * __restrict__ q_in,
    const float * __restrict__ q_norm_w,
    int8_t * __restrict__ q_rot_q,
    float * __restrict__ q_rot_d,
    int32_t * __restrict__ sel_blocks,
    uint32_t * __restrict__ g_hist,
    uint32_t * __restrict__ g_state,
    int pos0_arg, const int32_t * __restrict__ d_pos0, int top_k_blocks, float rope_base, float eps)
{
    __shared__ float s_w[4];
    __shared__ float s_q[128];

    const int pos0   = d_pos0 ? *d_pos0 : pos0_arg;
    const int tok    = blockIdx.y;
    const int h      = blockIdx.x;
    const int tid    = threadIdx.x;
    const int n_pool = (pos0 + tok + 1) >> 2;

    // Fused top-k state init + trivial short-context block emit (eliminates 1 kernel launch!)
    if (h == 0) {
        g_hist[(size_t)tok * 256 + tid]       = 0u;
        g_hist[(size_t)tok * 256 + tid + 128] = 0u;
        if (tid == 0) {
            g_state[tok * 4 + 0] = 0u;
            g_state[tok * 4 + 1] = (uint32_t)top_k_blocks;
            g_state[tok * 4 + 2] = 0u;
            g_state[tok * 4 + 3] = 0u;
        }
        if (n_pool <= top_k_blocks) {
            int32_t * dst = sel_blocks + (size_t)tok * top_k_blocks;
            for (int b = tid; b < n_pool; b += 128) dst[b] = b;
        }
    }
    if (n_pool <= top_k_blocks) return;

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

    float wmax = warp_max32(fabsf(rot_v));
    if (lane == 0) s_w[wave] = wmax;
    __syncthreads();
    if (wave == 0) {
        float amax = warp_max32((lane < 4) ? s_w[lane] : 0.0f);
        if (lane == 0) {
            s_w[0] = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            q_rot_d[(size_t)tok * 4 + h] = (amax / 127.0f) * 0.08838834764831845f; // pre-baked 1/sqrt(128)!
        }
    }
    __syncthreads();
    const int q = max(-127, min(127, __float2int_rn(rot_v * s_w[0])));
    q_rot_q[((size_t)tok * 4 + h) * 128 + tid] = (int8_t)q;
}

// Lightning Indexer Score (INT8 int4 8-lanes/block sdot4, T=1..4 batched) + FUSED Pass-0 Radix Histogram!
// Each Wave32 processes 4 consecutive 128B blocks (512B coalesced global_load_dwordx4) with only 3 shuffles!
template <int T_COLS>
__global__ __launch_bounds__(256)
void kernel_qsa_indexer_score_int8_batched(
    const int8_t * __restrict__ q_rot_q,   // [T, 4, 128] INT8
    const float * __restrict__ q_rot_d,    // [T, 4] pre-scaled by 1/sqrt(128)
    const int8_t * __restrict__ k_pool_q,  // [max_ctx/4, 128] INT8 (128B aligned!)
    const uint16_t * __restrict__ k_pool_d,// [max_ctx/4] FP16
    uint16_t * __restrict__ scores_out,    // [T, score_stride] FP16
    uint32_t * __restrict__ g_hist,        // [T, 256] pass-0 histogram
    int pos0_arg, const int32_t * __restrict__ d_pos0, int score_stride, int top_k_blocks)
{
    __shared__ int4     s_qq[T_COLS][4][8];
    __shared__ float    s_qd[T_COLS][4];
    __shared__ uint32_t s_hist[T_COLS][256];

    const int pos0       = d_pos0 ? *d_pos0 : pos0_arg;
    const int n_pool_max = (pos0 + T_COLS) >> 2;
    if (n_pool_max <= top_k_blocks) return;

    const int tid     = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane    = tid & 31;
    const int sub     = lane >> 3; // 0..3 -> 4 consecutive blocks per wave!
    const int g       = lane & 7;  // 0..7 -> 16B (int4) slice of 128B block!

    #pragma unroll
    for (int t = 0; t < T_COLS; ++t) s_hist[t][tid] = 0u;
    for (int idx = tid; idx < T_COLS * 32; idx += 256) {
        const int t  = idx >> 5;
        const int h  = (idx >> 3) & 3;
        const int gi = idx & 7;
        s_qq[t][h][gi] = reinterpret_cast<const int4 *>(q_rot_q + ((size_t)t * 4 + h) * 128)[gi];
    }
    if (tid < T_COLS * 4) {
        s_qd[tid >> 2][tid & 3] = q_rot_d[tid];
    }
    __syncthreads();

    int n_pool_t[T_COLS];
    #pragma unroll
    for (int t = 0; t < T_COLS; ++t) {
        n_pool_t[t] = (pos0 + t + 1) >> 2;
    }

    const int b_start = (blockIdx.x * 8 + wave_id) * 4;
    const int b_step  = gridDim.x * 32;

    for (int b_base = b_start; b_base < n_pool_max; b_base += b_step) {
        const int b = b_base + sub;
        const bool valid_b = (b < n_pool_max);
        const int4 kv = valid_b
            ? reinterpret_cast<const int4 *>(k_pool_q + (size_t)b * 128)[g]
            : make_int4(0, 0, 0, 0);
        const float dk = (g == 0 && valid_b) ? fp16_to_f32(k_pool_d[b]) : 0.0f;

        #pragma unroll
        for (int t = 0; t < T_COLS; ++t) {
            if (n_pool_t[t] > top_k_blocks) {
                const int4 q0 = s_qq[t][0][g];
                const int4 q1 = s_qq[t][1][g];
                const int4 q2 = s_qq[t][2][g];
                const int4 q3 = s_qq[t][3][g];
                int d0 = sdot4(q0.w, kv.w, sdot4(q0.z, kv.z, sdot4(q0.y, kv.y, sdot4(q0.x, kv.x, 0))));
                int d1 = sdot4(q1.w, kv.w, sdot4(q1.z, kv.z, sdot4(q1.y, kv.y, sdot4(q1.x, kv.x, 0))));
                int d2 = sdot4(q2.w, kv.w, sdot4(q2.z, kv.z, sdot4(q2.y, kv.y, sdot4(q2.x, kv.x, 0))));
                int d3 = sdot4(q3.w, kv.w, sdot4(q3.z, kv.z, sdot4(q3.y, kv.y, sdot4(q3.x, kv.x, 0))));
                // 8-lane reduction: only 3 shuffles!
                d0 += __shfl_xor(d0, 4, 32); d0 += __shfl_xor(d0, 2, 32); d0 += __shfl_xor(d0, 1, 32);
                d1 += __shfl_xor(d1, 4, 32); d1 += __shfl_xor(d1, 2, 32); d1 += __shfl_xor(d1, 1, 32);
                d2 += __shfl_xor(d2, 4, 32); d2 += __shfl_xor(d2, 2, 32); d2 += __shfl_xor(d2, 1, 32);
                d3 += __shfl_xor(d3, 4, 32); d3 += __shfl_xor(d3, 2, 32); d3 += __shfl_xor(d3, 1, 32);
                if (g == 0 && b < n_pool_t[t]) {
                    const float tot = (fmaxf((float)d0 * s_qd[t][0], 0.0f)
                                     + fmaxf((float)d1 * s_qd[t][1], 0.0f)
                                     + fmaxf((float)d2 * s_qd[t][2], 0.0f)
                                     + fmaxf((float)d3 * s_qd[t][3], 0.0f)) * dk;
                    const uint16_t sc16 = f32_to_fp16(fminf(tot, 65504.0f));
                    scores_out[(size_t)t * score_stride + b] = sc16;
                    atomicAdd(&s_hist[t][sc16 >> 8], 1u);
                }
            }
        }
    }
    __syncthreads();

    #pragma unroll
    for (int t = 0; t < T_COLS; ++t) {
        const uint32_t c = s_hist[t][tid];
        if (c > 0u) atomicAdd(&g_hist[(size_t)t * 256 + tid], c);
    }
}

// Generic INT8 int4 8-lanes/block scorer for prefill (T > 4, grid(168, T))
__global__ __launch_bounds__(256)
void kernel_qsa_indexer_score_int8_generic(
    const int8_t * __restrict__ q_rot_q,
    const float * __restrict__ q_rot_d,
    const int8_t * __restrict__ k_pool_q,
    const uint16_t * __restrict__ k_pool_d,
    uint16_t * __restrict__ scores_out,
    int pos0_arg, const int32_t * __restrict__ d_pos0, int score_stride, int top_k_blocks)
{
    const int pos0   = d_pos0 ? *d_pos0 : pos0_arg;
    const int tok    = blockIdx.y;
    const int n_pool = (pos0 + tok + 1) >> 2;
    if (n_pool <= top_k_blocks) return;

    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int sub     = lane >> 3;
    const int g       = lane & 7;
    const int b_start = (blockIdx.x * 8 + wave_id) * 4;
    const int b_step  = gridDim.x * 32;

    const int4  q0  = reinterpret_cast<const int4 *>(q_rot_q + ((size_t)tok * 4 + 0) * 128)[g];
    const int4  q1  = reinterpret_cast<const int4 *>(q_rot_q + ((size_t)tok * 4 + 1) * 128)[g];
    const int4  q2  = reinterpret_cast<const int4 *>(q_rot_q + ((size_t)tok * 4 + 2) * 128)[g];
    const int4  q3  = reinterpret_cast<const int4 *>(q_rot_q + ((size_t)tok * 4 + 3) * 128)[g];
    const float d0s = q_rot_d[(size_t)tok * 4 + 0];
    const float d1s = q_rot_d[(size_t)tok * 4 + 1];
    const float d2s = q_rot_d[(size_t)tok * 4 + 2];
    const float d3s = q_rot_d[(size_t)tok * 4 + 3];

    for (int b_base = b_start; b_base < n_pool; b_base += b_step) {
        const int b = b_base + sub;
        const bool valid_b = (b < n_pool);
        const int4 kv = valid_b
            ? reinterpret_cast<const int4 *>(k_pool_q + (size_t)b * 128)[g]
            : make_int4(0, 0, 0, 0);
        const float dk = (g == 0 && valid_b) ? fp16_to_f32(k_pool_d[b]) : 0.0f;
        int s0 = sdot4(q0.w, kv.w, sdot4(q0.z, kv.z, sdot4(q0.y, kv.y, sdot4(q0.x, kv.x, 0))));
        int s1 = sdot4(q1.w, kv.w, sdot4(q1.z, kv.z, sdot4(q1.y, kv.y, sdot4(q1.x, kv.x, 0))));
        int s2 = sdot4(q2.w, kv.w, sdot4(q2.z, kv.z, sdot4(q2.y, kv.y, sdot4(q2.x, kv.x, 0))));
        int s3 = sdot4(q3.w, kv.w, sdot4(q3.z, kv.z, sdot4(q3.y, kv.y, sdot4(q3.x, kv.x, 0))));
        s0 += __shfl_xor(s0, 4, 32); s0 += __shfl_xor(s0, 2, 32); s0 += __shfl_xor(s0, 1, 32);
        s1 += __shfl_xor(s1, 4, 32); s1 += __shfl_xor(s1, 2, 32); s1 += __shfl_xor(s1, 1, 32);
        s2 += __shfl_xor(s2, 4, 32); s2 += __shfl_xor(s2, 2, 32); s2 += __shfl_xor(s2, 1, 32);
        s3 += __shfl_xor(s3, 4, 32); s3 += __shfl_xor(s3, 2, 32); s3 += __shfl_xor(s3, 1, 32);
        if (g == 0 && valid_b) {
            const float tot = (fmaxf((float)s0 * d0s, 0.0f)
                             + fmaxf((float)s1 * d1s, 0.0f)
                             + fmaxf((float)s2 * d2s, 0.0f)
                             + fmaxf((float)s3 * d3s, 0.0f)) * dk;
            scores_out[(size_t)tok * score_stride + b] = f32_to_fp16(fminf(tot, 65504.0f));
        }
    }
}

// ============================================================================
// 4b. 64-WG Parallel Exact 2-Pass FP16 Radix Top-512 + Single-Pass Emit!
//     Uses tiny global scratch: hist[T, 256], state[T, 4] = {thresh, rem, gt_cnt, eq_cnt}
// ============================================================================
__global__ __launch_bounds__(256)
void kernel_topk_init_or_trivial(
    int32_t * __restrict__ sel_blocks,
    uint32_t * __restrict__ g_hist,
    uint32_t * __restrict__ g_state,
    int pos0_arg, const int32_t * __restrict__ d_pos0, int top_k_blocks)
{
    const int pos0   = d_pos0 ? *d_pos0 : pos0_arg;
    const int tok    = blockIdx.x;
    const int tid    = threadIdx.x;
    const int n_pool = (pos0 + tok + 1) >> 2;

    g_hist[(size_t)tok * 256 + tid] = 0u;
    if (tid == 0) {
        g_state[tok * 4 + 0] = 0u;
        g_state[tok * 4 + 1] = (uint32_t)top_k_blocks;
        g_state[tok * 4 + 2] = 0u;
        g_state[tok * 4 + 3] = 0u;
    }
    if (n_pool <= top_k_blocks) {
        int32_t * dst = sel_blocks + (size_t)tok * top_k_blocks;
        for (int b = tid; b < n_pool; b += 256) dst[b] = b;
    }
}

__global__ __launch_bounds__(256)
void kernel_topk_hist_pass_fp16(
    const uint16_t * __restrict__ scores,
    uint32_t * __restrict__ g_hist,
    const uint32_t * __restrict__ g_state,
    int pos0_arg, const int32_t * __restrict__ d_pos0,
    int score_stride, int top_k_blocks, int pass)
{
    __shared__ uint32_t s_hist[256];
    const int pos0   = d_pos0 ? *d_pos0 : pos0_arg;
    const int tok    = blockIdx.y;
    const int n_pool = (pos0 + tok + 1) >> 2;
    if (n_pool <= top_k_blocks) return;

    const int tid = threadIdx.x;
    s_hist[tid] = 0u;
    __syncthreads();

    const uint16_t * sc = scores + (size_t)tok * score_stride;
    const uint32_t prefix = g_state[tok * 4 + 0];

    const int n_vec  = n_pool >> 2;
    const int start4 = blockIdx.x * 256 + tid;
    const int step4  = gridDim.x * 256;
    const uint2 * sc4 = reinterpret_cast<const uint2 *>(sc);

    if (pass == 0) {
        for (int b4 = start4; b4 < n_vec; b4 += step4) {
            const uint2 v = sc4[b4];
            atomicAdd(&s_hist[(v.x & 0xFFFFu) >> 8], 1u);
            atomicAdd(&s_hist[v.x >> 24], 1u);
            atomicAdd(&s_hist[(v.y & 0xFFFFu) >> 8], 1u);
            atomicAdd(&s_hist[v.y >> 24], 1u);
        }
        if (blockIdx.x == 0) {
            for (int b = (n_vec << 2) + tid; b < n_pool; b += 256) {
                atomicAdd(&s_hist[sc[b] >> 8], 1u);
            }
        }
    } else {
        for (int b4 = start4; b4 < n_vec; b4 += step4) {
            const uint2 v = sc4[b4];
            const uint32_t s0 = v.x & 0xFFFFu;
            const uint32_t s1 = v.x >> 16;
            const uint32_t s2 = v.y & 0xFFFFu;
            const uint32_t s3 = v.y >> 16;
            if ((s0 & 0xFF00u) == prefix) atomicAdd(&s_hist[s0 & 0xFFu], 1u);
            if ((s1 & 0xFF00u) == prefix) atomicAdd(&s_hist[s1 & 0xFFu], 1u);
            if ((s2 & 0xFF00u) == prefix) atomicAdd(&s_hist[s2 & 0xFFu], 1u);
            if ((s3 & 0xFF00u) == prefix) atomicAdd(&s_hist[s3 & 0xFFu], 1u);
        }
        if (blockIdx.x == 0) {
            for (int b = (n_vec << 2) + tid; b < n_pool; b += 256) {
                const uint32_t v = sc[b];
                if ((v & 0xFF00u) == prefix) atomicAdd(&s_hist[v & 0xFFu], 1u);
            }
        }
    }
    __syncthreads();

    const uint32_t c = s_hist[tid];
    if (c > 0u) atomicAdd(&g_hist[(size_t)tok * 256 + tid], c);
}

__global__ __launch_bounds__(256)
void kernel_topk_scan_pass_fp16(
    uint32_t * __restrict__ g_hist,
    uint32_t * __restrict__ g_state,
    int pos0_arg, const int32_t * __restrict__ d_pos0, int top_k_blocks, int pass)
{
    const int pos0   = d_pos0 ? *d_pos0 : pos0_arg;
    const int tok    = blockIdx.x;
    const int tid    = threadIdx.x;
    const int n_pool = (pos0 + tok + 1) >> 2;
    if (n_pool <= top_k_blocks) return;

    __shared__ uint32_t s_h[256];
    s_h[tid] = g_hist[(size_t)tok * 256 + tid];
    g_hist[(size_t)tok * 256 + tid] = 0u; // reset for next pass!
    __syncthreads();

    // Wave32 parallel prefix scan over 32 groups of 8 buckets (descending 255..0)
    if (tid < 32) {
        const int base = (31 - tid) * 8;
        uint32_t grp = s_h[base + 7] + s_h[base + 6] + s_h[base + 5] + s_h[base + 4]
                     + s_h[base + 3] + s_h[base + 2] + s_h[base + 1] + s_h[base + 0];
        uint32_t pref = grp;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t up = __shfl_up(pref, off, 32);
            if (tid >= off) pref += up;
        }
        const uint32_t prev = pref - grp;
        uint32_t rem = g_state[tok * 4 + 1];
        if ((prev < rem && pref >= rem) || (tid == 31 && pref < rem)) {
            uint32_t cum = prev;
            uint32_t chosen = 0u;
            for (int k = 7; k >= 0; --k) {
                const uint32_t c = s_h[base + k];
                if (cum + c >= rem) {
                    chosen = (uint32_t)(base + k);
                    rem -= cum;
                    break;
                }
                cum += c;
            }
            g_state[tok * 4 + 0] |= (chosen << (8 - pass * 8));
            g_state[tok * 4 + 1]  = rem;
        }
    }
}

__global__ __launch_bounds__(256)
void kernel_topk_emit_fp16(
    const uint16_t * __restrict__ scores,
    int32_t * __restrict__ sel_blocks,
    uint32_t * __restrict__ g_state,
    int pos0_arg, const int32_t * __restrict__ d_pos0,
    int score_stride, int top_k_blocks)
{
    const int pos0   = d_pos0 ? *d_pos0 : pos0_arg;
    const int tok    = blockIdx.y;
    const int n_pool = (pos0 + tok + 1) >> 2;
    if (n_pool <= top_k_blocks) return;

    const uint16_t * sc = scores + (size_t)tok * score_stride;
    int32_t * dst       = sel_blocks + (size_t)tok * top_k_blocks;
    const uint32_t thresh = g_state[tok * 4 + 0];
    const uint32_t n_gt   = (uint32_t)top_k_blocks - g_state[tok * 4 + 1];

    const int n_vec  = n_pool >> 2;
    const int start4 = blockIdx.x * 256 + threadIdx.x;
    const int step4  = gridDim.x * 256;
    const uint2 * sc4 = reinterpret_cast<const uint2 *>(sc);

    auto emit_one = [&](uint32_t v, int b) {
        if (v > thresh) {
            const uint32_t idx = atomicAdd(&g_state[tok * 4 + 2], 1u);
            if (idx < n_gt) dst[idx] = b;
        } else if (v == thresh) {
            const uint32_t eq = atomicAdd(&g_state[tok * 4 + 3], 1u);
            if (n_gt + eq < (uint32_t)top_k_blocks) dst[n_gt + eq] = b;
        }
    };

    for (int b4 = start4; b4 < n_vec; b4 += step4) {
        const uint2 v = sc4[b4];
        const int base = b4 << 2;
        emit_one(v.x & 0xFFFFu, base + 0);
        emit_one(v.x >> 16,     base + 1);
        emit_one(v.y & 0xFFFFu, base + 2);
        emit_one(v.y >> 16,     base + 3);
    }
    if (blockIdx.x == 0) {
        for (int b = (n_vec << 2) + threadIdx.x; b < n_pool; b += 256) {
            emit_one(sc[b], b);
        }
    }
}

// ============================================================================
// 5. TRUE SPARSE BLOCK-GATHER Flash Attention + Sigmoid(gate) -> BlockQ8_1!
// ============================================================================
template <bool IS_Q4_0>
__global__ __launch_bounds__(256)
void kernel_qsa_sparse_flash_attn_gate_q8(
    const float * __restrict__ q_rot,    // [T, 16, 256]
    const float * __restrict__ gate,     // [T, 16, 256]
    const void * __restrict__ k_cache,   // [2, max_ctx, 8 blocks]
    const void * __restrict__ v_cache,   // [2, max_ctx, 8 blocks]
    const int32_t * __restrict__ sel_blocks, // [T, top_k_blocks]
    BlockQ8_1 * __restrict__ out_q8,     // [T, 128]
    int pos0_arg, const int32_t * __restrict__ d_pos0, int max_ctx, int top_k_blocks)
{
    __shared__ float s_wave_m[8];
    __shared__ float s_wave_l[8];
    __shared__ float s_wave_o[8][256];

    const int pos0    = d_pos0 ? *d_pos0 : pos0_arg;
    const int qh      = blockIdx.x;
    const int tok     = blockIdx.y;
    const int kvh     = qh >> 3;
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;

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
    const float kq_scale = 0.0625f; // 1.0f / sqrtf(256.0f) — pre-scaled into qv[] ONCE!
    float qv[8];
    if constexpr (IS_Q4_0) {
        const int off0 = sub * 4;
        const int off1 = 16 + sub * 4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            qv[i]     = q_ptr[off0 + i] * kq_scale;
            qv[i + 4] = q_ptr[off1 + i] * kq_scale;
        }
    } else {
        const int off = sub * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) qv[i] = q_ptr[off + i] * kq_scale;
    }

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float m_i = -1e30f;
    float l_i = 0.0f;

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
            float dot_raw = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t byte = (q4k >> (i * 8)) & 0xFFu;
                dot_raw += qv[i]     * (float)((int)(byte & 0xFu) - 8)
                         + qv[i + 4] * (float)((int)(byte >> 4)   - 8);
            }
            dot = dk * dot_raw;

            const BlockQ4_0 & vb = static_cast<const BlockQ4_0 *>(v_cache)[b_idx];
            const float dv = fp16_to_f32(vb.d);
            uint32_t q4v;
            memcpy(&q4v, vb.qs + sub * 4, 4);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t byte = (q4v >> (i * 8)) & 0xFFu;
                vv[i]     = dv * (float)((int)(byte & 0xFu) - 8);
                vv[i + 4] = dv * (float)((int)(byte >> 4)   - 8);
            }
        } else {
            const BlockQ8_0 & kb = static_cast<const BlockQ8_0 *>(k_cache)[b_idx];
            const float dk = fp16_to_f32(kb.d);
            const int8_t * kq = kb.qs + sub * 8;
            float dot_raw = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) dot_raw += qv[i] * (float)kq[i];
            dot = dk * dot_raw;

            const BlockQ8_0 & vb = static_cast<const BlockQ8_0 *>(v_cache)[b_idx];
            const float dv = fp16_to_f32(vb.d);
            const int8_t * vq = vb.qs + sub * 8;
            #pragma unroll
            for (int i = 0; i < 8; ++i) vv[i] = dv * (float)vq[i];
        }

        const float score = warp_sum32(dot);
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
// 5b. High-Speed GQA-8:1 Shared-KV + sdot4 + half2 + 32-Way Split-K Sparse FA!
//     Grid: (2 KV-heads, SPLIT_K=32, T) -> 64 WGs @ T=1, 192 WGs @ T=3!
//     Each BlockQ4_0/Q8_0 K & V is loaded ONCE into 2.7 KiB LDS for ALL 8 Q-heads!
// ============================================================================
template <bool IS_Q4_0, int SPLIT_K>
__global__ __launch_bounds__(256)
void kernel_qsa_sparse_fa_splitk(
    const float * __restrict__ q_rot,        // [T, 16, 256]
    const void * __restrict__ k_cache,       // [2, max_ctx, 8 blocks]
    const void * __restrict__ v_cache,       // [2, max_ctx, 8 blocks]
    const int32_t * __restrict__ sel_blocks, // [T, top_k_blocks]
    float * __restrict__ part_o,             // [T, 16, SPLIT_K, 256]
    float2 * __restrict__ part_ml,           // [T, 16, SPLIT_K] = (m_i, l_i)
    int pos0_arg, const int32_t * __restrict__ d_pos0, int max_ctx, int top_k_blocks)
{
    __shared__ uint32_t s_kq4[4][32];
    __shared__ int2     s_kq8[4][32];
    __shared__ float    s_kd[4][8];
    __shared__ __half2  s_v[4][32][4];

    const int pos0    = d_pos0 ? *d_pos0 : pos0_arg;
    const int kvh     = blockIdx.x; // 0..1
    const int sp      = blockIdx.y; // 0..SPLIT_K-1
    const int tok     = blockIdx.z; // 0..T-1
    const int tid     = threadIdx.x;
    const int wave_id = tid >> 5;   // 0..7 -> Q-head inside this KV-head group!
    const int lane    = tid & 31;
    const int qh      = kvh * 8 + wave_id;

    const int pos          = pos0 + tok;
    const int n_pool       = (pos + 1) >> 2;
    const int n_sel_blocks = (n_pool < top_k_blocks) ? n_pool : top_k_blocks;
    const int tail_start   = n_pool << 2;
    const int tail_len     = (pos + 1) - tail_start; // 0..3
    const int n_total_blks = n_sel_blocks + (tail_len > 0 ? 1 : 0);

    const size_t part_idx = ((size_t)tok * 16 + qh) * SPLIT_K + sp;
    if (sp >= n_total_blks) {
        if (lane == 0) part_ml[part_idx] = make_float2(-1e30f, 0.0f);
        return;
    }

    const int blk = lane >> 2; // 0..7
    const int sub = lane & 3;  // 0..3

    // Pre-quantize Q-head (8 blocks x 32 dims) to int8 in registers ONCE for sdot4 K-dots!
    const float * q_ptr = q_rot + ((size_t)tok * 16 + qh) * 256 + blk * 32;
    const float kq_scale = 0.0625f;
    float qf[8];
    if constexpr (IS_Q4_0) {
        const int off0 = sub * 4;
        const int off1 = 16 + sub * 4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            qf[i]     = q_ptr[off0 + i] * kq_scale;
            qf[i + 4] = q_ptr[off1 + i] * kq_scale;
        }
    } else {
        const int off = sub * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) qf[i] = q_ptr[off + i] * kq_scale;
    }

    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(qf[i]));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
    const float dq    = amax / 127.0f;
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    int qi[8];
    int qsum = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        qi[i] = max(-127, min(127, __float2int_rn(qf[i] * inv_d)));
        qsum += qi[i];
    }
    const int q0_i32 = (int)(((uint32_t)(uint8_t)(int8_t)qi[0])
                           | ((uint32_t)(uint8_t)(int8_t)qi[1] << 8)
                           | ((uint32_t)(uint8_t)(int8_t)qi[2] << 16)
                           | ((uint32_t)(uint8_t)(int8_t)qi[3] << 24));
    const int q1_i32 = (int)(((uint32_t)(uint8_t)(int8_t)qi[4])
                           | ((uint32_t)(uint8_t)(int8_t)qi[5] << 8)
                           | ((uint32_t)(uint8_t)(int8_t)qi[6] << 16)
                           | ((uint32_t)(uint8_t)(int8_t)qi[7] << 24));
    const float q_bias = 8.0f * dq * (float)qsum;

    const int32_t * sb_tok = sel_blocks + (size_t)tok * top_k_blocks;
    const size_t kv_head_base = (size_t)kvh * max_ctx * 8;

    const int is_v   = tid >> 7;        // 0 = K loader (4 waves), 1 = V loader (4 waves)
    const int p_ld   = (tid >> 5) & 3;  // 0..3 KV pos inside 4-token block
    const int l_ld   = tid & 31;
    const int blk_ld = l_ld >> 2;
    const int sub_ld = l_ld & 3;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float m_i = -1e30f;
    float l_i = 0.0f;

    for (int bi = sp; bi < n_total_blks; bi += SPLIT_K) {
        const bool is_tail = (bi == n_sel_blocks);
        const int base_pos = is_tail ? tail_start : (sb_tok[bi] << 2);
        const int p_cnt    = is_tail ? tail_len : 4;

        // Cooperative parallel load of 4 K vectors + 4 V vectors ONCE for all 8 Q-heads!
        if (p_ld < p_cnt) {
            const size_t b_idx = kv_head_base + (size_t)(base_pos + p_ld) * 8 + blk_ld;
            if (!is_v) {
                if constexpr (IS_Q4_0) {
                    const BlockQ4_0 & kb = static_cast<const BlockQ4_0 *>(k_cache)[b_idx];
                    uint32_t q4k;
                    memcpy(&q4k, kb.qs + sub_ld * 4, 4);
                    s_kq4[p_ld][l_ld] = q4k;
                    if (sub_ld == 0) s_kd[p_ld][blk_ld] = fp16_to_f32(kb.d);
                } else {
                    const BlockQ8_0 & kb = static_cast<const BlockQ8_0 *>(k_cache)[b_idx];
                    int2 k8;
                    memcpy(&k8, kb.qs + sub_ld * 8, 8);
                    s_kq8[p_ld][l_ld] = k8;
                    if (sub_ld == 0) s_kd[p_ld][blk_ld] = fp16_to_f32(kb.d);
                }
            } else {
                if constexpr (IS_Q4_0) {
                    const BlockQ4_0 & vb = static_cast<const BlockQ4_0 *>(v_cache)[b_idx];
                    const float dv = fp16_to_f32(vb.d);
                    uint32_t q4v;
                    memcpy(&q4v, vb.qs + sub_ld * 4, 4);
                    const float v0 = dv * (float)((int)((q4v >>  0) & 0xFu) - 8);
                    const float v1 = dv * (float)((int)((q4v >>  8) & 0xFu) - 8);
                    const float v2 = dv * (float)((int)((q4v >> 16) & 0xFu) - 8);
                    const float v3 = dv * (float)((int)((q4v >> 24) & 0xFu) - 8);
                    const float v4 = dv * (float)((int)((q4v >>  4) & 0xFu) - 8);
                    const float v5 = dv * (float)((int)((q4v >> 12) & 0xFu) - 8);
                    const float v6 = dv * (float)((int)((q4v >> 20) & 0xFu) - 8);
                    const float v7 = dv * (float)((int)((q4v >> 28) & 0xFu) - 8);
                    s_v[p_ld][l_ld][0] = __floats2half2_rn(v0, v1);
                    s_v[p_ld][l_ld][1] = __floats2half2_rn(v2, v3);
                    s_v[p_ld][l_ld][2] = __floats2half2_rn(v4, v5);
                    s_v[p_ld][l_ld][3] = __floats2half2_rn(v6, v7);
                } else {
                    const BlockQ8_0 & vb = static_cast<const BlockQ8_0 *>(v_cache)[b_idx];
                    const float dv = fp16_to_f32(vb.d);
                    const int8_t * vq = vb.qs + sub_ld * 8;
                    s_v[p_ld][l_ld][0] = __floats2half2_rn(dv * (float)vq[0], dv * (float)vq[1]);
                    s_v[p_ld][l_ld][1] = __floats2half2_rn(dv * (float)vq[2], dv * (float)vq[3]);
                    s_v[p_ld][l_ld][2] = __floats2half2_rn(dv * (float)vq[4], dv * (float)vq[5]);
                    s_v[p_ld][l_ld][3] = __floats2half2_rn(dv * (float)vq[6], dv * (float)vq[7]);
                }
            }
        }
        __syncthreads();

        for (int p = 0; p < p_cnt; ++p) {
            const float dk = s_kd[p][blk];
            float dot;
            if constexpr (IS_Q4_0) {
                const uint32_t q4k = s_kq4[p][lane];
                const int k0 = (int)(q4k & 0x0F0F0F0Fu);
                const int k1 = (int)((q4k >> 4) & 0x0F0F0F0Fu);
                dot = dk * (dq * (float)sdot4(k1, q1_i32, sdot4(k0, q0_i32, 0)) - q_bias);
            } else {
                const int2 k8 = s_kq8[p][lane];
                dot = (dk * dq) * (float)sdot4(k8.y, q1_i32, sdot4(k8.x, q0_i32, 0));
            }
            const float score = warp_sum32(dot);
            const float m_new = fmaxf(m_i, score);
            const float alpha = __expf(m_i - m_new);
            const float prob  = __expf(score - m_new);
            l_i = l_i * alpha + prob;

            const float2 f01 = __half22float2(s_v[p][lane][0]);
            const float2 f23 = __half22float2(s_v[p][lane][1]);
            const float2 f45 = __half22float2(s_v[p][lane][2]);
            const float2 f67 = __half22float2(s_v[p][lane][3]);
            acc[0] = acc[0] * alpha + prob * f01.x;
            acc[1] = acc[1] * alpha + prob * f01.y;
            acc[2] = acc[2] * alpha + prob * f23.x;
            acc[3] = acc[3] * alpha + prob * f23.y;
            acc[4] = acc[4] * alpha + prob * f45.x;
            acc[5] = acc[5] * alpha + prob * f45.y;
            acc[6] = acc[6] * alpha + prob * f67.x;
            acc[7] = acc[7] * alpha + prob * f67.y;
            m_i = m_new;
        }
        __syncthreads();
    }

    if (lane == 0) part_ml[part_idx] = make_float2(m_i, l_i);
    float * dst = part_o + part_idx * 256;
    if constexpr (IS_Q4_0) {
        const int base0 = blk * 32 + sub * 4;
        const int base1 = blk * 32 + 16 + sub * 4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            dst[base0 + i] = acc[i];
            dst[base1 + i] = acc[i + 4];
        }
    } else {
        const int base = blk * 32 + sub * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) dst[base + i] = acc[i];
    }
}

template <int SPLIT_K>
__global__ __launch_bounds__(256)
void kernel_qsa_sparse_fa_merge(
    const float * __restrict__ part_o,   // [T, 16, SPLIT_K, 256]
    const float2 * __restrict__ part_ml, // [T, 16, SPLIT_K]
    const float * __restrict__ gate,     // [T, 16, 256]
    BlockQ8_1 * __restrict__ out_q8)     // [T, 128]
{
    __shared__ float s_sc[SPLIT_K];
    __shared__ float s_inv_l;

    const int qh      = blockIdx.x;
    const int tok     = blockIdx.y;
    const int d       = threadIdx.x; // 0..255
    const int wave_id = d >> 5;
    const int lane    = d & 31;

    const size_t head_base = ((size_t)tok * 16 + qh) * SPLIT_K;
    if (d < SPLIT_K) {
        const float2 ml = part_ml[head_base + d];
        const float m_v = ml.x;
        const float l_v = ml.y;
        const float m_glob = warp_max32(m_v);
        const float sc = (l_v > 0.0f) ? __expf(m_v - m_glob) : 0.0f;
        const float l_glob = warp_sum32(l_v * sc);
        s_sc[d] = sc;
        if (d == 0) s_inv_l = (l_glob > 0.0f) ? (1.0f / l_glob) : 0.0f;
    }
    __syncthreads();

    float o_glob = 0.0f;
    const float * po = part_o + head_base * 256 + d;
    #pragma unroll 4
    for (int sp = 0; sp < SPLIT_K; ++sp) {
        const float sc = s_sc[sp];
        if (sc > 0.0f) {
            o_glob += po[(size_t)sp * 256] * sc;
        }
    }
    const float attn_val = o_glob * s_inv_l;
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
    float * __restrict__ conv_hist,          // [n_slots, 9, 8192] (or [9, 8192])
    float * __restrict__ res_hc,             // [T, 8192] (updated in-place!)
    float * __restrict__ conv_snaps,         // optional legacy [3, 9, 8192]
    const int32_t * __restrict__ d_state_slots, // optional [1 + T] ring slot map
    int T)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= 8192) return;

    const int in_slot = d_state_slots ? d_state_slots[0] : 0;
    const float * h_in = conv_hist + (size_t)in_slot * 9 * 8192;

    float h[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) h[i] = h_in[(size_t)i * 8192 + c];

    const uint2 wu = *reinterpret_cast<const uint2 *>(conv_w_f16 + (size_t)c * 4);
    const float w0 = fp16_to_f32((uint16_t)(wu.x & 0xFFFFu));
    const float w1 = fp16_to_f32((uint16_t)(wu.x >> 16));
    const float w2 = fp16_to_f32((uint16_t)(wu.y & 0xFFFFu));
    const float w3 = fp16_to_f32((uint16_t)(wu.y >> 16));

    for (int t = 0; t < T; ++t) {
        const float x = norm_conv[(size_t)t * 8192 + c];
        const float y = w0 * h[0] + w1 * h[3] + w2 * h[6] + w3 * x;
        const float conv_out = silu_f32(y);
        res_hc[(size_t)t * 8192 + c] += gated[(size_t)t * 8192 + c] + conv_out;

        #pragma unroll
        for (int i = 0; i < 8; ++i) h[i] = h[i + 1];
        h[8] = x;

        if (d_state_slots) {
            const int oslot = d_state_slots[1 + t];
            float * sn = conv_hist + (size_t)oslot * 9 * 8192;
            #pragma unroll
            for (int i = 0; i < 9; ++i) sn[(size_t)i * 8192 + c] = h[i];
        } else if (conv_snaps && t < T - 1) {
            float * sn = conv_snaps + (size_t)t * 9 * 8192;
            #pragma unroll
            for (int i = 0; i < 9; ++i) sn[(size_t)i * 8192 + c] = h[i];
        }
    }

    if (!d_state_slots) {
        #pragma unroll
        for (int i = 0; i < 9; ++i) conv_hist[(size_t)i * 8192 + c] = h[i];
    }
}

struct AttnGdnScratch {
    DeviceBuffer idx_q_q;    // [64, 4, 128] int8_t
    DeviceBuffer idx_q_d;    // [64, 4] float
    DeviceBuffer topk_hist;
    DeviceBuffer topk_state;
    DeviceBuffer ple_gated;  // lazily allocated ONLY when unit tests pass nullptr! (saves 32 MiB VRAM!)
    DeviceBuffer ple_norm;
    DeviceBuffer fa_part_o;  // [8, 16, 32, 256] F32 = 4.0 MiB (Split-K Sparse FA!)
    DeviceBuffer fa_part_ml; // [8, 16, 32] float2 = 32 KiB
    bool ready = false;
    bool ple_fallback_ready = false;
    void ensure() {
        if (!ready) {
            idx_q_q.alloc(64 * 4 * 128 * sizeof(int8_t));
            idx_q_d.alloc(64 * 4 * sizeof(float));
            topk_hist.alloc(64 * 256 * sizeof(uint32_t));
            topk_state.alloc(64 * 4 * sizeof(uint32_t));
            fa_part_o.alloc((size_t)8 * 16 * 32 * 256 * sizeof(float));
            fa_part_ml.alloc((size_t)8 * 16 * 32 * sizeof(float2));
            ready = true;
        }
    }
    void ensure_ple_fallback() {
        ensure();
        if (!ple_fallback_ready) {
            ple_gated.alloc(512 * 8192 * sizeof(float));
            ple_norm.alloc(512 * 8192 * sizeof(float));
            ple_fallback_ready = true;
        }
    }
};
AttnGdnScratch g_scratch;

} // namespace

void init_attn_gdn_scratch() {
    g_scratch.ensure();
}

// ============================================================================
// Host Launch Wrappers
// ============================================================================

void launch_gdn_conv1d_silu_l2(
    const float * qkvz, float * conv_state, const float * conv_w,
    float * qkv_out, int T, float eps, hipStream_t stream, float * conv_snaps,
    const int32_t * d_state_slots)
{
    hipLaunchKernelGGL(kernel_gdn_conv1d_silu_l2, dim3(64), dim3(128), 0, stream,
                       qkvz, conv_state, conv_w, qkv_out, conv_snaps, d_state_slots, T, eps);
}

void launch_gdn_delta_step_norm_gate(
    const float * qkv_conv, const float * qkvz, const float * ba,
    const float * ssm_dt, const float * ssm_a, const float * ssm_norm,
    float * ssm_state, BlockQ8_1 * out_q8,
    int T, float eps, hipStream_t stream, float * ssm_snaps,
    const int32_t * d_state_slots, float * raw_out_scratch)
{
    if (!raw_out_scratch) {
        g_scratch.ensure_ple_fallback();
        raw_out_scratch = g_scratch.ple_gated.as<float>();
    }
    hipLaunchKernelGGL(kernel_gdn_delta_step_128wg, dim3(32, 4), dim3(128), 0, stream,
                       qkv_conv, ba, ssm_dt, ssm_a, ssm_state,
                       raw_out_scratch, ssm_snaps, d_state_slots, T);
    hipLaunchKernelGGL(kernel_gdn_norm_gate_q8, dim3(32, T), dim3(128), 0, stream,
                       raw_out_scratch, qkvz, ssm_norm, out_q8, eps);
}

void launch_gdn_delta_step_norm_gate_bf16(
    const float * qkv_conv, const float * qkvz, const float * ba,
    const float * ssm_dt, const float * ssm_a, const float * ssm_norm,
    uint16_t * ssm_ring_bf16, BlockQ8_1 * out_q8,
    int T, float eps, hipStream_t stream,
    const int32_t * d_state_slots, float * raw_out_scratch)
{
    hipLaunchKernelGGL(kernel_gdn_delta_step_128wg_bf16, dim3(32, 4), dim3(128), 0, stream,
                       qkv_conv, ba, ssm_dt, ssm_a, ssm_ring_bf16,
                       raw_out_scratch, d_state_slots, T);
    hipLaunchKernelGGL(kernel_gdn_norm_gate_q8, dim3(32, T), dim3(128), 0, stream,
                       raw_out_scratch, qkvz, ssm_norm, out_q8, eps);
}

void launch_qsa_qkv_prep_store(
    const float * q_full, const float * k_in, const float * v_in,
    const float * q_norm_w, const float * k_norm_w,
    float * q_rot_out, float * gate_out,
    void * k_cache, void * v_cache, KvQuantType kv_type,
    int pos0, int T, int max_ctx, float rope_base, float eps, hipStream_t stream,
    const int32_t * d_pos0)
{
    hipLaunchKernelGGL(kernel_qsa_q_prep, dim3(16, T), dim3(256), 0, stream,
                       q_full, q_norm_w, q_rot_out, gate_out, pos0, d_pos0, rope_base, eps);
    if (kv_type == KvQuantType::Q4_0) {
        hipLaunchKernelGGL((kernel_qsa_kv_store<true>), dim3(2, T), dim3(256), 0, stream,
                           k_in, v_in, k_norm_w, k_cache, v_cache, pos0, d_pos0, max_ctx, rope_base, eps);
    } else {
        hipLaunchKernelGGL((kernel_qsa_kv_store<false>), dim3(2, T), dim3(256), 0, stream,
                           k_in, v_in, k_norm_w, k_cache, v_cache, pos0, d_pos0, max_ctx, rope_base, eps);
    }
}

void launch_qsa_indexer_update_and_select(
    const float * k_raw_in, const float * q_in,
    const float * k_norm_w, const float * q_norm_w,
    uint16_t * k_raw_ring, int8_t * k_pooled_q, uint16_t * k_pooled_d,
    float * scores_buf, int32_t * sel_blocks,
    int pos0, int T, int top_k_blocks, float rope_base, float eps, hipStream_t stream,
    const int32_t * d_pos0, int max_ctx_for_graph)
{
    g_scratch.ensure();

    hipLaunchKernelGGL(kernel_qsa_indexer_kpool_update, dim3(1), dim3(128), 0, stream,
                       k_raw_in, k_norm_w, k_raw_ring, k_pooled_q, k_pooled_d, pos0, d_pos0, T, rope_base, eps);

    const int n_pool_ref = (d_pos0 != nullptr && max_ctx_for_graph > 0)
        ? (max_ctx_for_graph >> 2)
        : ((pos0 + T) >> 2);
    const int score_stride = (n_pool_ref > 0) ? ((n_pool_ref + 31) & ~31) : 32;

    hipLaunchKernelGGL(kernel_qsa_indexer_q_prep_int8, dim3(4, T), dim3(128), 0, stream,
                       q_in, q_norm_w, g_scratch.idx_q_q.as<int8_t>(), g_scratch.idx_q_d.as<float>(),
                       sel_blocks, g_scratch.topk_hist.as<uint32_t>(), g_scratch.topk_state.as<uint32_t>(),
                       pos0, d_pos0, top_k_blocks, rope_base, eps);

    if (d_pos0 != nullptr || n_pool_ref > top_k_blocks) {
        uint16_t * scores_fp16 = reinterpret_cast<uint16_t *>(scores_buf);
        bool fused_pass0 = false;
        switch (T) {
            case 1:
                hipLaunchKernelGGL((kernel_qsa_indexer_score_int8_batched<1>), dim3(168), dim3(256), 0, stream,
                                   g_scratch.idx_q_q.as<int8_t>(), g_scratch.idx_q_d.as<float>(),
                                   k_pooled_q, k_pooled_d, scores_fp16, g_scratch.topk_hist.as<uint32_t>(),
                                   pos0, d_pos0, score_stride, top_k_blocks);
                fused_pass0 = true;
                break;
            case 2:
                hipLaunchKernelGGL((kernel_qsa_indexer_score_int8_batched<2>), dim3(168), dim3(256), 0, stream,
                                   g_scratch.idx_q_q.as<int8_t>(), g_scratch.idx_q_d.as<float>(),
                                   k_pooled_q, k_pooled_d, scores_fp16, g_scratch.topk_hist.as<uint32_t>(),
                                   pos0, d_pos0, score_stride, top_k_blocks);
                fused_pass0 = true;
                break;
            case 3:
                hipLaunchKernelGGL((kernel_qsa_indexer_score_int8_batched<3>), dim3(168), dim3(256), 0, stream,
                                   g_scratch.idx_q_q.as<int8_t>(), g_scratch.idx_q_d.as<float>(),
                                   k_pooled_q, k_pooled_d, scores_fp16, g_scratch.topk_hist.as<uint32_t>(),
                                   pos0, d_pos0, score_stride, top_k_blocks);
                fused_pass0 = true;
                break;
            case 4:
                hipLaunchKernelGGL((kernel_qsa_indexer_score_int8_batched<4>), dim3(168), dim3(256), 0, stream,
                                   g_scratch.idx_q_q.as<int8_t>(), g_scratch.idx_q_d.as<float>(),
                                   k_pooled_q, k_pooled_d, scores_fp16, g_scratch.topk_hist.as<uint32_t>(),
                                   pos0, d_pos0, score_stride, top_k_blocks);
                fused_pass0 = true;
                break;
            default:
                hipLaunchKernelGGL(kernel_qsa_indexer_score_int8_generic, dim3(168, T), dim3(256), 0, stream,
                                   g_scratch.idx_q_q.as<int8_t>(), g_scratch.idx_q_d.as<float>(),
                                   k_pooled_q, k_pooled_d, scores_fp16, pos0, d_pos0, score_stride, top_k_blocks);
                break;
        }

        const int kHistWGs = 32; // vectorized uint2 (4 FP16/thread) -> 32 WGs saturate 256K scores!
        for (int pass = 0; pass < 2; ++pass) {
            if (!(pass == 0 && fused_pass0)) {
                hipLaunchKernelGGL(kernel_topk_hist_pass_fp16, dim3(kHistWGs, T), dim3(256), 0, stream,
                                   scores_fp16, g_scratch.topk_hist.as<uint32_t>(), g_scratch.topk_state.as<uint32_t>(),
                                   pos0, d_pos0, score_stride, top_k_blocks, pass);
            }
            hipLaunchKernelGGL(kernel_topk_scan_pass_fp16, dim3(T), dim3(256), 0, stream,
                               g_scratch.topk_hist.as<uint32_t>(), g_scratch.topk_state.as<uint32_t>(),
                               pos0, d_pos0, top_k_blocks, pass);
        }
        hipLaunchKernelGGL(kernel_topk_emit_fp16, dim3(kHistWGs, T), dim3(256), 0, stream,
                           scores_fp16, sel_blocks, g_scratch.topk_state.as<uint32_t>(),
                           pos0, d_pos0, score_stride, top_k_blocks);
    }
}

void launch_qsa_sparse_flash_attn_gate_q8(
    const float * q_rot, const float * gate,
    const void * k_cache, const void * v_cache, KvQuantType kv_type,
    const int32_t * sel_blocks,
    BlockQ8_1 * out_q8,
    int pos0, int T, int max_ctx, int top_k_blocks, hipStream_t stream,
    const int32_t * d_pos0)
{
    if (T <= 8) {
        g_scratch.ensure();
        constexpr int kSplitK = 32;
        if (kv_type == KvQuantType::Q4_0) {
            hipLaunchKernelGGL((kernel_qsa_sparse_fa_splitk<true, kSplitK>), dim3(2, kSplitK, T), dim3(256), 0, stream,
                               q_rot, k_cache, v_cache, sel_blocks,
                               g_scratch.fa_part_o.as<float>(), g_scratch.fa_part_ml.as<float2>(),
                               pos0, d_pos0, max_ctx, top_k_blocks);
        } else {
            hipLaunchKernelGGL((kernel_qsa_sparse_fa_splitk<false, kSplitK>), dim3(2, kSplitK, T), dim3(256), 0, stream,
                               q_rot, k_cache, v_cache, sel_blocks,
                               g_scratch.fa_part_o.as<float>(), g_scratch.fa_part_ml.as<float2>(),
                               pos0, d_pos0, max_ctx, top_k_blocks);
        }
        hipLaunchKernelGGL((kernel_qsa_sparse_fa_merge<kSplitK>), dim3(16, T), dim3(256), 0, stream,
                           g_scratch.fa_part_o.as<float>(), g_scratch.fa_part_ml.as<float2>(),
                           gate, out_q8);
        return;
    }
    if (kv_type == KvQuantType::Q4_0) {
        hipLaunchKernelGGL((kernel_qsa_sparse_flash_attn_gate_q8<true>), dim3(16, T), dim3(256), 0, stream,
                           q_rot, gate, k_cache, v_cache, sel_blocks, out_q8, pos0, d_pos0, max_ctx, top_k_blocks);
    } else {
        hipLaunchKernelGGL((kernel_qsa_sparse_flash_attn_gate_q8<false>), dim3(16, T), dim3(256), 0, stream,
                           q_rot, gate, k_cache, v_cache, sel_blocks, out_q8, pos0, d_pos0, max_ctx, top_k_blocks);
    }
}

void launch_ple_inject(
    const float * key, const float * value,
    const float * norm_key_w, const float * norm_query_w, const float * norm_conv_w,
    const uint16_t * conv_w_f16,
    float * conv_hist, float * res_hc,
    int T, float eps, hipStream_t stream, float * conv_snaps,
    const int32_t * d_state_slots, float * scratch_gated, float * scratch_norm)
{
    if (!scratch_gated || !scratch_norm) {
        g_scratch.ensure_ple_fallback();
        scratch_gated = g_scratch.ple_gated.as<float>();
        scratch_norm  = g_scratch.ple_norm.as<float>();
    }
    hipLaunchKernelGGL(kernel_ple_gate_and_norm, dim3(4, T), dim3(256), 0, stream,
                       key, value, res_hc, norm_key_w, norm_query_w, norm_conv_w,
                       scratch_gated, scratch_norm, eps);
    hipLaunchKernelGGL(kernel_ple_dilated_conv_add, dim3(8192 / 256), dim3(256), 0, stream,
                       scratch_gated, scratch_norm, conv_w_f16, conv_hist, res_hc, conv_snaps, d_state_slots, T);
}

} // namespace qwen4
