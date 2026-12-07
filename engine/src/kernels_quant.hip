#include "qwen4/kernels.hpp"
#include "qwen4/hip_check.hpp"

#include <hip/hip_fp16.h>
#include <cmath>

namespace qwen4 {

namespace {

// RDNA3 (gfx1100) Wave32 hardware integer dot-product: v_dot4_i32_i8 (sudot4 with both signed)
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
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + __expf(-x));
}

// Wave32 butterfly reduction (all 32 lanes)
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

// Helper: quantize 32 F32 values (1 per lane in Wave32) into a BlockQ8_1
__device__ __forceinline__ void wave32_store_q8_1(float val, BlockQ8_1 * dst, int lane) {
    const float amax = warp_max32(fabsf(val));
    const float d = amax / 127.0f;
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q = __float2int_rn(val * inv_d);
    const int q_clamped = max(-127, min(127, q));
    dst->qs[lane] = (int8_t)q_clamped;
    const float q_sum = warp_sum32((float)q_clamped);
    if (lane == 0) {
        dst->d = f32_to_fp16(d);
        dst->s = f32_to_fp16(d * q_sum);
    }
}

__device__ __forceinline__ int load_i32_aligned(const void * p) {
    return *reinterpret_cast<const int *>(p);
}

__device__ __forceinline__ uint32_t load_u32_aligned(const void * p) {
    return *reinterpret_cast<const uint32_t *>(p);
}

__device__ __forceinline__ int load_i32_unaligned(const void * p) {
    int v;
    memcpy(&v, p, sizeof(int));
    return v;
}

__device__ __forceinline__ uint32_t load_u32_unaligned(const void * p) {
    uint32_t v;
    memcpy(&v, p, sizeof(uint32_t));
    return v;
}

__device__ __forceinline__ uint16_t load_u16_unaligned(const void * p) {
    uint16_t v;
    memcpy(&v, p, sizeof(uint16_t));
    return v;
}

__device__ __forceinline__ void get_scale_min_k4_dev(int j, const uint8_t * q, uint8_t & d, uint8_t & m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)  | ((q[j - 0] >> 6) << 4);
    }
}

__constant__ int8_t c_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

// Hardware RDNA3 v_perm_b32 register-only IQ4_NL 8-nibble LUT decode (ZERO LDS traffic & ZERO bank conflicts!)
__device__ __forceinline__ void decode_iq4nl_u32(uint32_t q4, int & b0, int & b1) {
    constexpr uint32_t L0 = 0xBFAD9881u; // c_iq4nl[0..3]:  -127, -104, -83, -65
    constexpr uint32_t L1 = 0xF6EADDCFu; // c_iq4nl[4..7]:   -49,  -35, -22, -10
    constexpr uint32_t L2 = 0x26190D01u; // c_iq4nl[8..11]:    1,   13,  25,  38
    constexpr uint32_t L3 = 0x71594535u; // c_iq4nl[12..15]:  53,   69,  89, 113

    const uint32_t sel0  = q4 & 0x07070707u;
    const uint32_t lo0   = __builtin_amdgcn_perm(L1, L0, sel0);
    const uint32_t hi0   = __builtin_amdgcn_perm(L3, L2, sel0);
    const uint32_t mask0 = ((q4 >> 3) & 0x01010101u) * 0xFFu;
    b0 = (int)((hi0 & mask0) | (lo0 & ~mask0));

    const uint32_t q4h   = q4 >> 4;
    const uint32_t sel1  = q4h & 0x07070707u;
    const uint32_t lo1   = __builtin_amdgcn_perm(L1, L0, sel1);
    const uint32_t hi1   = __builtin_amdgcn_perm(L3, L2, sel1);
    const uint32_t mask1 = ((q4h >> 3) & 0x01010101u) * 0xFFu;
    b1 = (int)((hi1 & mask1) | (lo1 & ~mask1));
}

// High-occupancy 1-WG-per-row Q8_0 GEMV for small-M, large-K projections!
// (hc_attn_down_inject / hc_ffn_down_inject: M=260 K=8192; ssm_beta_alpha: M=64 K=2048; attn_k/v: M=512 K=2048)
// 8 waves/WG (256 threads) collaborate across K -> 260 WGs saturate all 42 WGPs (~4 us instead of 25 us!)
template <int T_COLS>
__global__ __launch_bounds__(256)
void kernel_gemv_q8_0_smallm(
    const BlockQ8_0 * __restrict__ W,
    const BlockQ8_1 * __restrict__ X,
    float * __restrict__ Y,
    int M, int K, float scale_const)
{
    __shared__ float s_wave[T_COLS][8];
    const int row = blockIdx.x;
    if (row >= M) return;

    const int nb      = K >> 5;
    const int wave_id = threadIdx.x >> 5; // 0..7
    const int lane    = threadIdx.x & 31;
    const int b_off   = wave_id * 8 + (lane >> 2); // 64 blocks per WG step across 8 waves!
    const int q_off   = (lane & 3) * 8;

    const BlockQ8_0 * wr = W + (size_t)row * nb;
    float acc[T_COLS];
    #pragma unroll
    for (int t = 0; t < T_COLS; ++t) acc[t] = 0.0f;

    for (int b = b_off; b < nb; b += 64) {
        const float d0 = fp16_to_f32(wr[b].d);
        const int a0 = load_i32_unaligned(wr[b].qs + q_off);
        const int a1 = load_i32_unaligned(wr[b].qs + q_off + 4);
        #pragma unroll
        for (int t = 0; t < T_COLS; ++t) {
            const BlockQ8_1 & xb = X[(size_t)t * nb + b];
            const float dx = fp16_to_f32(xb.d);
            const int x0 = load_i32_aligned(xb.qs + q_off);
            const int x1 = load_i32_aligned(xb.qs + q_off + 4);
            acc[t] += (d0 * dx) * (float)sdot4(a1, x1, sdot4(a0, x0, 0));
        }
    }

    #pragma unroll
    for (int t = 0; t < T_COLS; ++t) {
        const float sw = warp_sum32(acc[t]);
        if (lane == 0) s_wave[t][wave_id] = sw;
    }
    __syncthreads();

    if (wave_id == 0) {
        #pragma unroll
        for (int t = 0; t < T_COLS; ++t) {
            float tot = (lane < 8) ? s_wave[t][lane] : 0.0f;
            tot = warp_sum32(tot) * scale_const;
            if (lane == 0) Y[(size_t)t * M + row] = tot;
        }
    }
}

// ============================================================================
// 1. Q8_0 x Q8_1 Dense GEMV (Wave32: 4 lanes/block = 8 blocks/wave-step, R=2 rows/wave)
// ============================================================================
template <int T_COLS>
__global__ __launch_bounds__(128)
void kernel_gemv_q8_0(
    const BlockQ8_0 * __restrict__ W,
    const BlockQ8_1 * __restrict__ X,
    float * __restrict__ Y,
    int M, int K, float scale_const,
    const float * __restrict__ scale_per_tok)
{
    const int nb = K >> 5; // K / 32
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row0    = (blockIdx.x * 4 + wave_id) * 2;
    if (row0 >= M) return;
    const bool has_r1 = (row0 + 1) < M;

    const BlockQ8_0 * w0 = W + (size_t)row0 * nb;
    const BlockQ8_0 * w1 = has_r1 ? (w0 + nb) : w0;

    // 4 lanes per 32-elem block (each lane reads 8 int8s = 2 x int32 -> 2 sdot4)
    const int b_off = lane >> 2;  // 0..7 blocks per step
    const int q_off = (lane & 3) * 8; // byte offset inside qs[32]

    float acc0[T_COLS];
    float acc1[T_COLS];
    #pragma unroll
    for (int t = 0; t < T_COLS; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

    for (int b = b_off; b < nb; b += 8) {
        const float d0 = fp16_to_f32(w0[b].d);
        const int a0_0 = load_i32_unaligned(w0[b].qs + q_off);
        const int a0_1 = load_i32_unaligned(w0[b].qs + q_off + 4);

        const float d1 = has_r1 ? fp16_to_f32(w1[b].d) : 0.0f;
        const int a1_0 = has_r1 ? load_i32_unaligned(w1[b].qs + q_off) : 0;
        const int a1_1 = has_r1 ? load_i32_unaligned(w1[b].qs + q_off + 4) : 0;

        #pragma unroll
        for (int t = 0; t < T_COLS; ++t) {
            const BlockQ8_1 & xb = X[(size_t)t * nb + b];
            const float dx = fp16_to_f32(xb.d);
            const int x_0 = load_i32_aligned(xb.qs + q_off);
            const int x_1 = load_i32_aligned(xb.qs + q_off + 4);

            const int p0 = sdot4(a0_1, x_1, sdot4(a0_0, x_0, 0));
            acc0[t] += (d0 * dx) * (float)p0;
            if (has_r1) {
                const int p1 = sdot4(a1_1, x_1, sdot4(a1_0, x_0, 0));
                acc1[t] += (d1 * dx) * (float)p1;
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < T_COLS; ++t) {
        const float sc = scale_per_tok ? scale_per_tok[t] : scale_const;
        const float s0 = warp_sum32(acc0[t]) * sc;
        const float s1 = has_r1 ? (warp_sum32(acc1[t]) * sc) : 0.0f;
        if (lane == 0) {
            Y[(size_t)t * M + row0] = s0;
            if (has_r1) Y[(size_t)t * M + row0 + 1] = s1;
        }
    }
}

// 1b. Bank-Free 256-Thread LDS-Cached Q8_0 GEMV (T=2..4, R=2 rows/wave = 16 rows/WG)
//     Caches 32-block (1024-elem) K-tiles of X in LDS so 16 rows share 1 X load with 0 global X reloads!
template <int T_COLS>
__global__ __launch_bounds__(256)
void kernel_gemv_q8_0_lds(
    const BlockQ8_0 * __restrict__ W,
    const BlockQ8_1 * __restrict__ X,
    float * __restrict__ Y,
    int M, int K, float scale_const,
    const float * __restrict__ scale_per_tok)
{
    __shared__ int2  s_xq[T_COLS][32][4];
    __shared__ float s_xd[T_COLS][32];

    const int tid     = threadIdx.x; // 0..255
    const int wave_id = tid >> 5;    // 0..7
    const int lane    = tid & 31;
    const int row0    = (blockIdx.x * 8 + wave_id) * 2;
    const bool has_r0 = (row0 < M);
    const bool has_r1 = (row0 + 1) < M;
    const int nb      = K >> 5;

    const int b_ld    = (tid & 127) >> 2; // 0..31
    const int q_ld    = tid & 3;          // 0..3
    const int t_start = tid >> 7;         // 0 or 1

    const int b_off   = lane >> 2;        // 0..7
    const int q_idx   = lane & 3;         // 0..3
    const int q_off   = q_idx * 8;

    const BlockQ8_0 * w0 = has_r0 ? (W + (size_t)row0 * nb) : W;
    const BlockQ8_0 * w1 = has_r1 ? (w0 + nb) : W;

    float acc0[T_COLS], acc1[T_COLS];
    #pragma unroll
    for (int t = 0; t < T_COLS; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

    for (int b0 = 0; b0 < nb; b0 += 32) {
        const int tile_nb = min(32, nb - b0);
        for (int t = t_start; t < T_COLS; t += 2) {
            if (b_ld < tile_nb) {
                const BlockQ8_1 & xb = X[(size_t)t * nb + b0 + b_ld];
                int2 v;
                v.x = load_i32_aligned(xb.qs + q_ld * 8);
                v.y = load_i32_aligned(xb.qs + q_ld * 8 + 4);
                s_xq[t][b_ld][q_ld] = v;
                if (q_ld == 0) s_xd[t][b_ld] = fp16_to_f32(xb.d);
            }
        }
        __syncthreads();

        if (has_r0) {
            for (int b_loc = b_off; b_loc < tile_nb; b_loc += 8) {
                const BlockQ8_0 & wb0 = w0[b0 + b_loc];
                const float dw0 = fp16_to_f32(wb0.d);
                const int a0_0 = load_i32_unaligned(wb0.qs + q_off);
                const int a0_1 = load_i32_unaligned(wb0.qs + q_off + 4);

                const float dw1 = has_r1 ? fp16_to_f32(w1[b0 + b_loc].d) : 0.0f;
                const int a1_0  = has_r1 ? load_i32_unaligned(w1[b0 + b_loc].qs + q_off) : 0;
                const int a1_1  = has_r1 ? load_i32_unaligned(w1[b0 + b_loc].qs + q_off + 4) : 0;

                #pragma unroll
                for (int t = 0; t < T_COLS; ++t) {
                    const int2 xv = s_xq[t][b_loc][q_idx];
                    const float dx = s_xd[t][b_loc];
                    acc0[t] += (dw0 * dx) * (float)sdot4(a0_1, xv.y, sdot4(a0_0, xv.x, 0));
                    if (has_r1) {
                        acc1[t] += (dw1 * dx) * (float)sdot4(a1_1, xv.y, sdot4(a1_0, xv.x, 0));
                    }
                }
            }
        }
        __syncthreads();
    }

    if (has_r0) {
        #pragma unroll
        for (int t = 0; t < T_COLS; ++t) {
            const float sc = scale_per_tok ? scale_per_tok[t] : scale_const;
            const float s0 = warp_sum32(acc0[t]) * sc;
            const float s1 = has_r1 ? (warp_sum32(acc1[t]) * sc) : 0.0f;
            if (lane == 0) {
                Y[(size_t)t * M + row0] = s0;
                if (has_r1) Y[(size_t)t * M + row0 + 1] = s1;
            }
        }
    }
}

// ============================================================================
// 2. Q8_0 Fused Gate + Up + SwiGLU -> BlockQ8_1 (shared experts: M=512, K=2048)
// ============================================================================
__global__ __launch_bounds__(256)
void kernel_gemv_q8_0_swiglu_q8(
    const BlockQ8_0 * __restrict__ W_gate,
    const BlockQ8_0 * __restrict__ W_up,
    const BlockQ8_1 * __restrict__ X,
    float * __restrict__ Y_f32,
    BlockQ8_1 * __restrict__ Y_q8,
    int M, int K)
{
    __shared__ float s_out[32];
    const int nb      = K >> 5;
    const int nb_out  = M >> 5;
    const int out_blk = blockIdx.x;
    const int tok     = blockIdx.y;
    const int wave_id = threadIdx.x >> 5; // 0..7
    const int lane    = threadIdx.x & 31;
    const int b_off   = lane >> 2;
    const int q_off   = (lane & 3) * 8;
    const BlockQ8_1 * xt = X + (size_t)tok * nb;

    #pragma unroll
    for (int r_it = 0; r_it < 4; ++r_it) {
        const int r_loc = r_it * 8 + wave_id;
        const int row   = out_blk * 32 + r_loc;
        const BlockQ8_0 * wg = W_gate + (size_t)row * nb;
        const BlockQ8_0 * wu = W_up   + (size_t)row * nb;
        float ag = 0.0f, au = 0.0f;
        for (int b = b_off; b < nb; b += 8) {
            const float dg = fp16_to_f32(wg[b].d);
            const int g0 = load_i32_unaligned(wg[b].qs + q_off);
            const int g1 = load_i32_unaligned(wg[b].qs + q_off + 4);
            const float du = fp16_to_f32(wu[b].d);
            const int u0 = load_i32_unaligned(wu[b].qs + q_off);
            const int u1 = load_i32_unaligned(wu[b].qs + q_off + 4);

            const BlockQ8_1 & xb = xt[b];
            const float dx = fp16_to_f32(xb.d);
            const int x0 = load_i32_aligned(xb.qs + q_off);
            const int x1 = load_i32_aligned(xb.qs + q_off + 4);
            ag += (dg * dx) * (float)sdot4(g1, x1, sdot4(g0, x0, 0));
            au += (du * dx) * (float)sdot4(u1, x1, sdot4(u0, x0, 0));
        }
        const float sg = warp_sum32(ag);
        const float su = warp_sum32(au);
        if (lane == 0) s_out[r_loc] = silu_f32(sg) * su;
    }
    __syncthreads();

    if (wave_id == 0) {
        const float v = s_out[lane];
        if (Y_f32) Y_f32[(size_t)tok * M + out_blk * 32 + lane] = v;
        wave32_store_q8_1(v, Y_q8 + (size_t)tok * nb_out + out_blk, lane);
    }
}

// Batched Q8_0 Gate+Up+SwiGLU -> BlockQ8_1 (T=2..8): reads W_gate & W_up ONCE across all T tokens!
// Cuts DFlash2 FFN + Trunk Shared-Expert DRAM bandwidth by 3x-8x!
template <int T_COLS>
__global__ __launch_bounds__(256)
void kernel_gemv_q8_0_swiglu_q8_batched(
    const BlockQ8_0 * __restrict__ W_gate,
    const BlockQ8_0 * __restrict__ W_up,
    const BlockQ8_1 * __restrict__ X,
    float * __restrict__ Y_f32,
    BlockQ8_1 * __restrict__ Y_q8,
    int M, int K)
{
    __shared__ float s_out[T_COLS][32];
    const int nb      = K >> 5;
    const int nb_out  = M >> 5;
    const int out_blk = blockIdx.x;
    const int wave_id = threadIdx.x >> 5; // 0..7
    const int lane    = threadIdx.x & 31;
    const int b_off   = lane >> 2;
    const int q_off   = (lane & 3) * 8;

    #pragma unroll
    for (int r_it = 0; r_it < 4; ++r_it) {
        const int r_loc = r_it * 8 + wave_id;
        const int row   = out_blk * 32 + r_loc;
        const BlockQ8_0 * wg = W_gate + (size_t)row * nb;
        const BlockQ8_0 * wu = W_up   + (size_t)row * nb;
        float ag[T_COLS], au[T_COLS];
        #pragma unroll
        for (int t = 0; t < T_COLS; ++t) { ag[t] = 0.0f; au[t] = 0.0f; }

        for (int b = b_off; b < nb; b += 8) {
            const float dg = fp16_to_f32(wg[b].d);
            const int g0 = load_i32_unaligned(wg[b].qs + q_off);
            const int g1 = load_i32_unaligned(wg[b].qs + q_off + 4);
            const float du = fp16_to_f32(wu[b].d);
            const int u0 = load_i32_unaligned(wu[b].qs + q_off);
            const int u1 = load_i32_unaligned(wu[b].qs + q_off + 4);

            #pragma unroll
            for (int t = 0; t < T_COLS; ++t) {
                const BlockQ8_1 & xb = X[(size_t)t * nb + b];
                const float dx = fp16_to_f32(xb.d);
                const int x0 = load_i32_aligned(xb.qs + q_off);
                const int x1 = load_i32_aligned(xb.qs + q_off + 4);
                ag[t] += (dg * dx) * (float)sdot4(g1, x1, sdot4(g0, x0, 0));
                au[t] += (du * dx) * (float)sdot4(u1, x1, sdot4(u0, x0, 0));
            }
        }
        #pragma unroll
        for (int t = 0; t < T_COLS; ++t) {
            const float sg = warp_sum32(ag[t]);
            const float su = warp_sum32(au[t]);
            if (lane == 0) s_out[t][r_loc] = silu_f32(sg) * su;
        }
    }
    __syncthreads();

    if (wave_id < T_COLS) {
        const float v = s_out[wave_id][lane];
        if (Y_f32) Y_f32[(size_t)wave_id * M + out_blk * 32 + lane] = v;
        wave32_store_q8_1(v, Y_q8 + (size_t)wave_id * nb_out + out_blk, lane);
    }
}

template <int T_COLS>
__global__ __launch_bounds__(128)
void kernel_gemv_q8_0_swiglu(
    const BlockQ8_0 * __restrict__ W_gate,
    const BlockQ8_0 * __restrict__ W_up,
    const BlockQ8_1 * __restrict__ X,
    float * __restrict__ Y_f32,
    BlockQ8_1 * __restrict__ Y_q8,
    int M, int K)
{
    (void)Y_q8;
    const int nb = K >> 5;
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 4 + wave_id;
    if (row >= M) return;

    const BlockQ8_0 * wg = W_gate + (size_t)row * nb;
    const BlockQ8_0 * wu = W_up   + (size_t)row * nb;
    const int b_off = lane >> 2;
    const int q_off = (lane & 3) * 8;

    float ag[T_COLS], au[T_COLS];
    #pragma unroll
    for (int t = 0; t < T_COLS; ++t) { ag[t] = 0.0f; au[t] = 0.0f; }

    for (int b = b_off; b < nb; b += 8) {
        const float dg = fp16_to_f32(wg[b].d);
        const int g0 = load_i32_unaligned(wg[b].qs + q_off);
        const int g1 = load_i32_unaligned(wg[b].qs + q_off + 4);
        const float du = fp16_to_f32(wu[b].d);
        const int u0 = load_i32_unaligned(wu[b].qs + q_off);
        const int u1 = load_i32_unaligned(wu[b].qs + q_off + 4);

        #pragma unroll
        for (int t = 0; t < T_COLS; ++t) {
            const BlockQ8_1 & xb = X[(size_t)t * nb + b];
            const float dx = fp16_to_f32(xb.d);
            const int x0 = load_i32_aligned(xb.qs + q_off);
            const int x1 = load_i32_aligned(xb.qs + q_off + 4);
            ag[t] += (dg * dx) * (float)sdot4(g1, x1, sdot4(g0, x0, 0));
            au[t] += (du * dx) * (float)sdot4(u1, x1, sdot4(u0, x0, 0));
        }
    }

    #pragma unroll
    for (int t = 0; t < T_COLS; ++t) {
        const float sg = warp_sum32(ag[t]);
        const float su = warp_sum32(au[t]);
        if (lane == 0 && Y_f32) {
            Y_f32[(size_t)t * M + row] = silu_f32(sg) * su;
        }
    }
}

// ============================================================================
// 3. Q5_K x Q8_1 Dense GEMV (attn_qkv_gate M=12288 K=2048, blk.40 weights)
//    Wave32: 1 superblock (256 elems) per wave step!
// ============================================================================
// Branchless aligned 32-bit scale+min unpack for Q4_K / Q5_K (zero warp divergence!)
__device__ __forceinline__ void unpack_k4_scales_pair(
    const uint8_t * scales, int pair, uint32_t & sc0, uint32_t & m0, uint32_t & sc1, uint32_t & m1)
{
    const uint32_t s0 = load_u32_aligned(scales + 0);
    const uint32_t s1 = load_u32_aligned(scales + 4);
    const uint32_t s2 = load_u32_aligned(scales + 8);
    const uint32_t sh = (pair & 1) * 16;

    const uint32_t lo_sc0 = (s0 >> sh) & 63u;
    const uint32_t lo_sc1 = (s0 >> (sh + 8)) & 63u;
    const uint32_t lo_m0  = (s1 >> sh) & 63u;
    const uint32_t lo_m1  = (s1 >> (sh + 8)) & 63u;

    const uint32_t t2_0   = (s2 >> sh) & 0xFFu;
    const uint32_t t2_1   = (s2 >> (sh + 8)) & 0xFFu;
    const uint32_t hi_sc0 = (t2_0 & 0xFu) | (((s0 >> (sh + 6)) & 3u) << 4);
    const uint32_t hi_m0  = (t2_0 >> 4)   | (((s1 >> (sh + 6)) & 3u) << 4);
    const uint32_t hi_sc1 = (t2_1 & 0xFu) | (((s0 >> (sh + 14)) & 3u) << 4);
    const uint32_t hi_m1  = (t2_1 >> 4)   | (((s1 >> (sh + 14)) & 3u) << 4);

    const bool hi = (pair >= 2);
    sc0 = hi ? hi_sc0 : lo_sc0;
    sc1 = hi ? hi_sc1 : lo_sc1;
    m0  = hi ? hi_m0  : lo_m0;
    m1  = hi ? hi_m1  : lo_m1;
}

__device__ __forceinline__ void unpack_q5_k_lane(
    const BlockQ5_K & blk, int pair, int q,
    int & w0, int & w1, float & ds0, float & ds1, float & dm0, float & dm1)
{
    const uint32_t dd = load_u32_aligned(&blk.d);
    const float d    = fp16_to_f32((uint16_t)(dd & 0xFFFFu));
    const float dmin = fp16_to_f32((uint16_t)(dd >> 16));
    uint32_t sc0, m0, sc1, m1;
    unpack_k4_scales_pair(blk.scales, pair, sc0, m0, sc1, m1);
    ds0 = d * (float)sc0;
    ds1 = d * (float)sc1;
    dm0 = dmin * (float)m0;
    dm1 = dmin * (float)m1;

    const uint32_t ql4 = load_u32_aligned(blk.qs + pair * 32 + q * 4);
    const uint32_t qh4 = load_u32_aligned(blk.qh + q * 4);
    const uint32_t sh0 = pair * 2;
    const uint32_t sh1 = sh0 + 1;

    w0 = (int)((ql4 & 0x0F0F0F0Fu) | (((qh4 >> sh0) & 0x01010101u) << 4));
    w1 = (int)(((ql4 >> 4) & 0x0F0F0F0Fu) | (((qh4 >> sh1) & 0x01010101u) << 4));
}

// Ultra-fast 16-lanes/superblock (2 superblocks/step, uint2 64-bit loads, chained 2x sdot4!) Q5_K GEMV
// for K == 2048 (attn_qkv_gate across all 30 GDN layers!). Cuts scale unpacks & FP32 FMAs in HALF!
template <int T_COLS, int R_PAIRS>
__global__ __launch_bounds__(256)
void kernel_gemv_q5_k_k2048_lds(
    const BlockQ5_K * __restrict__ W,
    const BlockQ8_1 * __restrict__ X,
    float * __restrict__ Y,
    int M, float scale_const)
{
    // Split s_xd (loaded by all lanes) & s_xs (loaded ONLY by q4==0!) -> cuts LDS scale traffic by 37.5%!
    // Processing 2 rows simultaneously inside the b-loop shares ALL s_xq/s_xd/s_xs loads -> -50% LDS traffic!
    __shared__ int2  s_xq[2][T_COLS][8][16];
    __shared__ float s_xd[2][T_COLS][8][4];
    __shared__ float s_xs[2][T_COLS][8][4];

    const int tid     = threadIdx.x; // 0..255
    const int blk_idx = tid >> 2;    // 0..63
    const int q4_ld   = tid & 3;     // 0..3 -> 8 bytes (int2)
    const int b_ld    = blk_idx >> 3;
    const int pair_ld = (blk_idx >> 1) & 3;
    const int odd_ld  = blk_idx & 1;

    #pragma unroll
    for (int t = 0; t < T_COLS; ++t) {
        const BlockQ8_1 & xb = X[(size_t)t * 64 + blk_idx];
        int2 x2;
        x2.x = load_i32_aligned(xb.qs + q4_ld * 8 + 0);
        x2.y = load_i32_aligned(xb.qs + q4_ld * 8 + 4);
        s_xq[odd_ld][t][b_ld][pair_ld * 4 + q4_ld] = x2;
        if (q4_ld == 0) {
            const uint32_t xds = load_u32_aligned(&xb.d);
            s_xd[odd_ld][t][b_ld][pair_ld] = fp16_to_f32((uint16_t)(xds & 0xFFFFu));
            s_xs[odd_ld][t][b_ld][pair_ld] = fp16_to_f32((uint16_t)(xds >> 16));
        }
    }
    __syncthreads();

    const int wave_id  = tid >> 5;
    const int lane     = tid & 31;
    const int b_half   = lane >> 4;          // 0 or 1 (2 superblocks in parallel per wave!)
    const int pair     = (lane >> 2) & 3;    // 0..3
    const int q4       = lane & 3;           // 0..3 -> 8 elems
    const int pq_idx   = pair * 4 + q4;
    const uint32_t sh0 = pair * 2;
    const uint32_t sh1 = sh0 + 1;

    if constexpr (R_PAIRS == 0) {
        // T=1 fast path: 1 row/wave (8 rows/WG) for maximum DRAM bandwidth (>740 GB/s!)
        const int row = blockIdx.x * 8 + wave_id;
        if (row >= M) return;
        const BlockQ5_K * w0 = W + (size_t)row * 8;
        float acc = 0.0f;
        #pragma unroll 1
        for (int b = 0; b < 8; b += 2) {
            const int bi = b + b_half;
            const BlockQ5_K & blk = w0[bi];
            const uint32_t dd = load_u32_aligned(&blk.d);
            const float d     = fp16_to_f32((uint16_t)(dd & 0xFFFFu));
            const float dmin  = fp16_to_f32((uint16_t)(dd >> 16));
            uint32_t sc0, m0, sc1, m1;
            unpack_k4_scales_pair(blk.scales, pair, sc0, m0, sc1, m1);
            const uint2 ql = *reinterpret_cast<const uint2 *>(blk.qs + pair * 32 + q4 * 8);
            const uint2 qh = *reinterpret_cast<const uint2 *>(blk.qh + q4 * 8);
            const int a0_lo = (int)((ql.x & 0x0F0F0F0Fu) | (((qh.x >> sh0) & 0x01010101u) << 4));
            const int a0_hi = (int)((ql.y & 0x0F0F0F0Fu) | (((qh.y >> sh0) & 0x01010101u) << 4));
            const int a1_lo = (int)(((ql.x >> 4) & 0x0F0F0F0Fu) | (((qh.x >> sh1) & 0x01010101u) << 4));
            const int a1_hi = (int)(((ql.y >> 4) & 0x0F0F0F0Fu) | (((qh.y >> sh1) & 0x01010101u) << 4));

            const int2 xv0 = s_xq[0][0][bi][pq_idx];
            const int2 xv1 = s_xq[1][0][bi][pq_idx];
            const int p0 = sdot4(a0_hi, xv0.y, sdot4(a0_lo, xv0.x, 0));
            const int p1 = sdot4(a1_hi, xv1.y, sdot4(a1_lo, xv1.x, 0));
            const float q0_m = (q4 == 0) ? 1.0f : 0.0f;
            acc += (d * (float)sc0 * s_xd[0][0][bi][pair]) * (float)p0
                 + (d * (float)sc1 * s_xd[1][0][bi][pair]) * (float)p1
                 - (dmin * q0_m) * ((float)m0 * s_xs[0][0][bi][pair] + (float)m1 * s_xs[1][0][bi][pair]);
        }
        const float s0 = warp_sum32(acc) * scale_const;
        if (lane == 0) Y[row] = s0;
        return;
    }

    // T>=2 path: R_PAIRS pairs of 2 simultaneous rows/wave (16*R_PAIRS rows/WG) sharing LDS loads 2x!
    const int row_base = blockIdx.x * (16 * R_PAIRS) + wave_id * 2;

    #pragma unroll 1
    for (int rp = 0; rp < R_PAIRS; ++rp) {
        const int row0 = row_base + rp * 16;
        if (row0 >= M) break;
        const bool has_r1 = (row0 + 1) < M;
        const BlockQ5_K * w0 = W + (size_t)row0 * 8;
        const BlockQ5_K * w1 = has_r1 ? (w0 + 8) : w0;

        float acc0[T_COLS], acc1[T_COLS];
        #pragma unroll
        for (int t = 0; t < T_COLS; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

        #pragma unroll 1
        for (int b = 0; b < 8; b += 2) {
            const int bi = b + b_half;

            // Unpack row 0
            const BlockQ5_K & blk0 = w0[bi];
            const uint32_t dd0 = load_u32_aligned(&blk0.d);
            const float d0     = fp16_to_f32((uint16_t)(dd0 & 0xFFFFu));
            const float dmin0  = fp16_to_f32((uint16_t)(dd0 >> 16));
            uint32_t sc00, m00, sc01, m01;
            unpack_k4_scales_pair(blk0.scales, pair, sc00, m00, sc01, m01);
            const float ds00 = d0 * (float)sc00, ds01 = d0 * (float)sc01;
            const float dm00 = dmin0 * (float)m00, dm01 = dmin0 * (float)m01;
            const uint2 ql0 = *reinterpret_cast<const uint2 *>(blk0.qs + pair * 32 + q4 * 8);
            const uint2 qh0 = *reinterpret_cast<const uint2 *>(blk0.qh + q4 * 8);
            const int a00_lo = (int)((ql0.x & 0x0F0F0F0Fu) | (((qh0.x >> sh0) & 0x01010101u) << 4));
            const int a00_hi = (int)((ql0.y & 0x0F0F0F0Fu) | (((qh0.y >> sh0) & 0x01010101u) << 4));
            const int a01_lo = (int)(((ql0.x >> 4) & 0x0F0F0F0Fu) | (((qh0.x >> sh1) & 0x01010101u) << 4));
            const int a01_hi = (int)(((ql0.y >> 4) & 0x0F0F0F0Fu) | (((qh0.y >> sh1) & 0x01010101u) << 4));

            // Unpack row 1
            const BlockQ5_K & blk1 = w1[bi];
            const uint32_t dd1 = load_u32_aligned(&blk1.d);
            const float d1     = fp16_to_f32((uint16_t)(dd1 & 0xFFFFu));
            const float dmin1  = fp16_to_f32((uint16_t)(dd1 >> 16));
            uint32_t sc10, m10, sc11, m11;
            unpack_k4_scales_pair(blk1.scales, pair, sc10, m10, sc11, m11);
            const float ds10 = d1 * (float)sc10, ds11 = d1 * (float)sc11;
            const float dm10 = dmin1 * (float)m10, dm11 = dmin1 * (float)m11;
            const uint2 ql1 = *reinterpret_cast<const uint2 *>(blk1.qs + pair * 32 + q4 * 8);
            const uint2 qh1 = *reinterpret_cast<const uint2 *>(blk1.qh + q4 * 8);
            const int a10_lo = (int)((ql1.x & 0x0F0F0F0Fu) | (((qh1.x >> sh0) & 0x01010101u) << 4));
            const int a10_hi = (int)((ql1.y & 0x0F0F0F0Fu) | (((qh1.y >> sh0) & 0x01010101u) << 4));
            const int a11_lo = (int)(((ql1.x >> 4) & 0x0F0F0F0Fu) | (((qh1.x >> sh1) & 0x01010101u) << 4));
            const int a11_hi = (int)(((ql1.y >> 4) & 0x0F0F0F0Fu) | (((qh1.y >> sh1) & 0x01010101u) << 4));

            #pragma unroll
            for (int t = 0; t < T_COLS; ++t) {
                const int2  xv0 = s_xq[0][t][bi][pq_idx];
                const int2  xv1 = s_xq[1][t][bi][pq_idx];
                const float xd0 = s_xd[0][t][bi][pair];
                const float xd1 = s_xd[1][t][bi][pair];

                const int p00 = sdot4(a00_hi, xv0.y, sdot4(a00_lo, xv0.x, 0));
                const int p01 = sdot4(a01_hi, xv1.y, sdot4(a01_lo, xv1.x, 0));
                acc0[t] += (ds00 * xd0) * (float)p00 + (ds01 * xd1) * (float)p01;

                const int p10 = sdot4(a10_hi, xv0.y, sdot4(a10_lo, xv0.x, 0));
                const int p11 = sdot4(a11_hi, xv1.y, sdot4(a11_lo, xv1.x, 0));
                acc1[t] += (ds10 * xd0) * (float)p10 + (ds11 * xd1) * (float)p11;

                if (q4 == 0) {
                    const float xs0 = s_xs[0][t][bi][pair];
                    const float xs1 = s_xs[1][t][bi][pair];
                    acc0[t] -= (dm00 * xs0 + dm01 * xs1);
                    acc1[t] -= (dm10 * xs0 + dm11 * xs1);
                }
            }
        }

        #pragma unroll
        for (int t = 0; t < T_COLS; ++t) {
            const float s0 = warp_sum32(acc0[t]) * scale_const;
            const float s1 = has_r1 ? (warp_sum32(acc1[t]) * scale_const) : 0.0f;
            if (lane == 0) {
                Y[(size_t)t * M + row0] = s0;
                if (has_r1) Y[(size_t)t * M + row0 + 1] = s1;
            }
        }
    }
}

__device__ __forceinline__ float dot_q5_k_block_lane(
    const BlockQ5_K & blk, const BlockQ8_1 * xb_base, int lane)
{
    const int pair = lane >> 3;
    const int q    = lane & 7;
    const int sb0  = pair * 2;
    const int sb1  = sb0 + 1;
    int w0, w1;
    float ds0, ds1, dm0, dm1;
    unpack_q5_k_lane(blk, pair, q, w0, w1, ds0, ds1, dm0, dm1);
    const BlockQ8_1 & x0 = xb_base[sb0];
    const BlockQ8_1 & x1 = xb_base[sb1];
    const uint32_t xds0 = load_u32_aligned(&x0.d);
    const uint32_t xds1 = load_u32_aligned(&x1.d);
    float sum = (ds0 * fp16_to_f32((uint16_t)(xds0 & 0xFFFFu))) * (float)sdot4(w0, load_i32_aligned(x0.qs + q * 4), 0)
              + (ds1 * fp16_to_f32((uint16_t)(xds1 & 0xFFFFu))) * (float)sdot4(w1, load_i32_aligned(x1.qs + q * 4), 0);
    if (q == 0) sum -= dm0 * fp16_to_f32((uint16_t)(xds0 >> 16)) + dm1 * fp16_to_f32((uint16_t)(xds1 >> 16));
    return sum;
}

// R=1 row/wave for T >= 2 halves VGPR pressure on RDNA3 (2x occupancy for Q5_K T=2..4!)
template <int T_COLS>
__global__ __launch_bounds__(128)
void kernel_gemv_q5_k_r1(
    const BlockQ5_K * __restrict__ W,
    const BlockQ8_1 * __restrict__ X,
    float * __restrict__ Y,
    int M, int K, float scale_const)
{
    const int nb_k    = K >> 8;
    const int nb_q8   = K >> 5;
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 4 + wave_id;
    if (row >= M) return;

    const int pair = lane >> 3;
    const int q    = lane & 7;
    const int sb0  = pair * 2;
    const int sb1  = sb0 + 1;

    const BlockQ5_K * w0 = W + (size_t)row * nb_k;
    float acc[T_COLS];
    #pragma unroll
    for (int t = 0; t < T_COLS; ++t) acc[t] = 0.0f;

    #pragma unroll 4
    for (int b = 0; b < nb_k; ++b) {
        int a0, a1;
        float ds0, ds1, dm0, dm1;
        unpack_q5_k_lane(w0[b], pair, q, a0, a1, ds0, ds1, dm0, dm1);

        #pragma unroll
        for (int t = 0; t < T_COLS; ++t) {
            const BlockQ8_1 & x0 = X[(size_t)t * nb_q8 + b * 8 + sb0];
            const BlockQ8_1 & x1 = X[(size_t)t * nb_q8 + b * 8 + sb1];
            const int xv0 = load_i32_aligned(x0.qs + q * 4);
            const int xv1 = load_i32_aligned(x1.qs + q * 4);
            const uint32_t xds0 = load_u32_aligned(&x0.d);
            const uint32_t xds1 = load_u32_aligned(&x1.d);
            const float dx0 = fp16_to_f32((uint16_t)(xds0 & 0xFFFFu));
            const float dx1 = fp16_to_f32((uint16_t)(xds1 & 0xFFFFu));
            acc[t] += (ds0 * dx0) * (float)sdot4(a0, xv0, 0) + (ds1 * dx1) * (float)sdot4(a1, xv1, 0);
            if (q == 0) {
                acc[t] -= dm0 * fp16_to_f32((uint16_t)(xds0 >> 16))
                        + dm1 * fp16_to_f32((uint16_t)(xds1 >> 16));
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < T_COLS; ++t) {
        const float s0 = warp_sum32(acc[t]) * scale_const;
        if (lane == 0) Y[(size_t)t * M + row] = s0;
    }
}

template <int T_COLS>
__global__ __launch_bounds__(128)
void kernel_gemv_q5_k(
    const BlockQ5_K * __restrict__ W,
    const BlockQ8_1 * __restrict__ X,
    float * __restrict__ Y,
    int M, int K, float scale_const)
{
    const int nb_k  = K >> 8;
    const int nb_q8 = K >> 5;
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row0    = (blockIdx.x * 4 + wave_id) * 2;
    if (row0 >= M) return;
    const bool has_r1 = (row0 + 1) < M;

    const int pair = lane >> 3;
    const int q    = lane & 7;
    const int sb0  = pair * 2;
    const int sb1  = sb0 + 1;

    const BlockQ5_K * w0 = W + (size_t)row0 * nb_k;
    const BlockQ5_K * w1 = has_r1 ? (w0 + nb_k) : w0;

    float acc0[T_COLS], acc1[T_COLS];
    #pragma unroll
    for (int t = 0; t < T_COLS; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

    for (int b = 0; b < nb_k; ++b) {
        int a0_0, a0_1, a1_0 = 0, a1_1 = 0;
        float ds0_0, ds0_1, dm0_0, dm0_1, ds1_0 = 0, ds1_1 = 0, dm1_0 = 0, dm1_1 = 0;
        unpack_q5_k_lane(w0[b], pair, q, a0_0, a0_1, ds0_0, ds0_1, dm0_0, dm0_1);
        if (has_r1) unpack_q5_k_lane(w1[b], pair, q, a1_0, a1_1, ds1_0, ds1_1, dm1_0, dm1_1);

        #pragma unroll
        for (int t = 0; t < T_COLS; ++t) {
            const BlockQ8_1 & x0 = X[(size_t)t * nb_q8 + b * 8 + sb0];
            const BlockQ8_1 & x1 = X[(size_t)t * nb_q8 + b * 8 + sb1];
            const int xv0 = load_i32_aligned(x0.qs + q * 4);
            const int xv1 = load_i32_aligned(x1.qs + q * 4);
            const uint32_t xds0 = load_u32_aligned(&x0.d);
            const uint32_t xds1 = load_u32_aligned(&x1.d);
            const float dx0 = fp16_to_f32((uint16_t)(xds0 & 0xFFFFu));
            const float dx1 = fp16_to_f32((uint16_t)(xds1 & 0xFFFFu));
            const float xs0 = fp16_to_f32((uint16_t)(xds0 >> 16));
            const float xs1 = fp16_to_f32((uint16_t)(xds1 >> 16));
            acc0[t] += (ds0_0 * dx0) * (float)sdot4(a0_0, xv0, 0) + (ds0_1 * dx1) * (float)sdot4(a0_1, xv1, 0);
            if (q == 0) acc0[t] -= dm0_0 * xs0 + dm0_1 * xs1;
            if (has_r1) {
                acc1[t] += (ds1_0 * dx0) * (float)sdot4(a1_0, xv0, 0) + (ds1_1 * dx1) * (float)sdot4(a1_1, xv1, 0);
                if (q == 0) acc1[t] -= dm1_0 * xs0 + dm1_1 * xs1;
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < T_COLS; ++t) {
        const float s0 = warp_sum32(acc0[t]) * scale_const;
        const float s1 = has_r1 ? (warp_sum32(acc1[t]) * scale_const) : 0.0f;
        if (lane == 0) {
            Y[(size_t)t * M + row0] = s0;
            if (has_r1) Y[(size_t)t * M + row0 + 1] = s1;
        }
    }
}

template <int T_COLS>
__global__ __launch_bounds__(128)
void kernel_gemv_q5_k_swiglu(
    const BlockQ5_K * __restrict__ W_gate,
    const BlockQ5_K * __restrict__ W_up,
    const BlockQ8_1 * __restrict__ X,
    float * __restrict__ Y_f32,
    int M, int K)
{
    const int nb_k  = K >> 8;
    const int nb_q8 = K >> 5;
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 4 + wave_id;
    if (row >= M) return;

    const BlockQ5_K * wg = W_gate + (size_t)row * nb_k;
    const BlockQ5_K * wu = W_up   + (size_t)row * nb_k;
    float ag[T_COLS], au[T_COLS];
    #pragma unroll
    for (int t = 0; t < T_COLS; ++t) { ag[t] = 0.0f; au[t] = 0.0f; }

    for (int b = 0; b < nb_k; ++b) {
        #pragma unroll
        for (int t = 0; t < T_COLS; ++t) {
            const BlockQ8_1 * xb = X + (size_t)t * nb_q8 + b * 8;
            ag[t] += dot_q5_k_block_lane(wg[b], xb, lane);
            au[t] += dot_q5_k_block_lane(wu[b], xb, lane);
        }
    }
    #pragma unroll
    for (int t = 0; t < T_COLS; ++t) {
        const float sg = warp_sum32(ag[t]);
        const float su = warp_sum32(au[t]);
        if (lane == 0) Y_f32[(size_t)t * M + row] = silu_f32(sg) * su;
    }
}

// ============================================================================
// 4. Q6_K x Q8_1 Dense GEMV (output.weight M=248320 K=2048 + 32K Infinity-Cache draft head!)
//    Wave32: 1 superblock (256 elems) per wave step:
//      half = lane >> 4 (0..1 -> 128 elems), l4 = (lane & 15) * 2 (actually 8 lanes x 4 elems per 32-elem sub-half!)
//      Specifically: half = lane >> 4 (0..1), seg = (lane >> 3) & 1 (0..1 -> 0..15 vs 16..31),
//      sub = (lane & 7) -> 4 elems? Even cleaner:
//      half = lane >> 4 (0..1 -> n=0 or n=128)
//      group4 = (lane >> 3) & 1 (0..1 -> q1/q2 vs q3/q4? Wait: 16 lanes per half = 8 elems/lane!)
//      Let l0 = (lane & 7) * 4 (0,4,8,12,16,20,24,28 inside [0..31]):
//      quad = (lane >> 3) & 1 (0 -> q1 & q2 [offsets 0, 32], 1 -> q3 & q4 [offsets 64, 96])!
//      Each lane handles 4+4 = 8 contiguous elements -> 2 x sdot4! 100% coalesced!
// ============================================================================
template <int T_COLS>
__global__ __launch_bounds__(128)
void kernel_gemv_q6_k(
    const BlockQ6_K * __restrict__ W,
    const BlockQ8_1 * __restrict__ X,
    float * __restrict__ Y,
    int M, int K, float scale_const)
{
    const int nb_k  = K >> 8;
    const int nb_q8 = K >> 5;
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row0    = (blockIdx.x * 4 + wave_id) * 2;
    if (row0 >= M) return;
    const bool has_r1 = (row0 + 1) < M;

    const int half = lane >> 4;          // 0 or 1 (128-elem half)
    const int quad = (lane >> 3) & 1;    // 0 -> (q1,q2) low nibbles; 1 -> (q3,q4) high nibbles
    const int l    = (lane & 7) * 4;     // 0,4,8,12,16,20,24,28
    const int is   = l >> 4;             // 0 or 1 (16-elem scale half)
    const int sb_a = half * 4 + quad * 2;     // Q8_1 block index for first 4 elems (0,2,4,6)
    const int sb_b = sb_a + 1;                // Q8_1 block index for second 4 elems (1,3,5,7)
    const int sc_a_idx = half * 8 + quad * 4 + is;
    const int sc_b_idx = sc_a_idx + 2;
    const int ql_shift = quad * 4;
    const int qh_sh_a  = quad * 4;
    const int qh_sh_b  = quad * 4 + 2;

    const BlockQ6_K * w0 = W + (size_t)row0 * nb_k;
    const BlockQ6_K * w1 = has_r1 ? (w0 + nb_k) : w0;

    float acc0[T_COLS], acc1[T_COLS];
    #pragma unroll
    for (int t = 0; t < T_COLS; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

    auto unpack_q6k_pair = [&](const BlockQ6_K & blk, int & wa, int & wb, float & da, float & db) {
        const uint32_t qla = load_u32_unaligned(blk.ql + half * 64 + l);
        const uint32_t qlb = load_u32_unaligned(blk.ql + half * 64 + 32 + l);
        const uint32_t qh  = load_u32_unaligned(blk.qh + half * 32 + l);
        const uint32_t va  = ((qla >> ql_shift) & 0x0F0F0F0Fu) | (((qh >> qh_sh_a) & 0x03030303u) << 4);
        const uint32_t vb  = ((qlb >> ql_shift) & 0x0F0F0F0Fu) | (((qh >> qh_sh_b) & 0x03030303u) << 4);
        // Signed subtract 32 per byte: ((v ^ 0x80808080) - 0x20202020) ^ 0x80808080
        wa = (int)(((va ^ 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        wb = (int)(((vb ^ 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        const float d = fp16_to_f32(load_u16_unaligned(&blk.d));
        da = d * (float)blk.scales[sc_a_idx];
        db = d * (float)blk.scales[sc_b_idx];
    };

    for (int b = 0; b < nb_k; ++b) {
        int wa0, wb0, wa1 = 0, wb1 = 0;
        float da0, db0, da1 = 0.0f, db1 = 0.0f;
        unpack_q6k_pair(w0[b], wa0, wb0, da0, db0);
        if (has_r1) unpack_q6k_pair(w1[b], wa1, wb1, da1, db1);

        #pragma unroll
        for (int t = 0; t < T_COLS; ++t) {
            const BlockQ8_1 & xa = X[(size_t)t * nb_q8 + b * 8 + sb_a];
            const BlockQ8_1 & xb = X[(size_t)t * nb_q8 + b * 8 + sb_b];
            const int xva = load_i32_unaligned(xa.qs + l);
            const int xvb = load_i32_unaligned(xb.qs + l);
            const float dxa = fp16_to_f32(xa.d);
            const float dxb = fp16_to_f32(xb.d);

            acc0[t] += (da0 * dxa) * (float)sdot4(wa0, xva, 0) + (db0 * dxb) * (float)sdot4(wb0, xvb, 0);
            if (has_r1) {
                acc1[t] += (da1 * dxa) * (float)sdot4(wa1, xva, 0) + (db1 * dxb) * (float)sdot4(wb1, xvb, 0);
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < T_COLS; ++t) {
        const float s0 = warp_sum32(acc0[t]) * scale_const;
        const float s1 = has_r1 ? (warp_sum32(acc1[t]) * scale_const) : 0.0f;
        if (lane == 0) {
            Y[(size_t)t * M + row0] = s0;
            if (has_r1) Y[(size_t)t * M + row0 + 1] = s1;
        }
    }
}

// 4b. Bank-Free 256-Thread LDS-Cached Q6_K GEMV (K == 2048, T=1..4, R_ROWS sequential rows/wave)
//     R_ROWS=1 at T=1 maximizes CU occupancy (735 GB/s); R_ROWS=4 at T=2..4 cuts L2 X reloads by 4x!
template <int T_COLS, bool FUSED_ARGMAX, int R_ROWS>
__global__ __launch_bounds__(256)
void kernel_gemv_q6_k_k2048_lds(
    const BlockQ6_K * __restrict__ W,
    const BlockQ8_1 * __restrict__ X,
    float * __restrict__ Y,
    float * __restrict__ part_val,
    int32_t * __restrict__ part_id,
    int M, float scale_const)
{
    __shared__ int     s_xq[T_COLS][64][8];
    __shared__ float   s_xd[T_COLS][64];
    __shared__ float   s_v[T_COLS][8];
    __shared__ int32_t s_i[T_COLS][8];

    const int tid = threadIdx.x;
    #pragma unroll
    for (int t = 0; t < T_COLS; ++t) {
        #pragma unroll
        for (int i = tid; i < 512; i += 256) {
            const int blk = i >> 3;
            const int w   = i & 7;
            const BlockQ8_1 & xb = X[(size_t)t * 64 + blk];
            s_xq[t][blk][w] = load_i32_aligned(xb.qs + w * 4);
            if (w == 0) s_xd[t][blk] = fp16_to_f32(xb.d);
        }
    }
    __syncthreads();

    const int wave_id  = tid >> 5;
    const int lane     = tid & 31;
    const int row_base = blockIdx.x * (8 * R_ROWS) + wave_id;

    const int half     = lane >> 4;
    const int quad     = (lane >> 3) & 1;
    const int l4       = lane & 7;
    const int l        = l4 * 4;
    const int is       = l >> 4;
    const int sb_a     = half * 4 + quad * 2;
    const int sb_b     = sb_a + 1;
    const int sc_a_idx = half * 8 + quad * 4 + is;
    const int sc_b_idx = sc_a_idx + 2;
    const int ql_shift = quad * 4;
    const int qh_sh_a  = quad * 4;
    const int qh_sh_b  = quad * 4 + 2;

    float   best_v[T_COLS];
    int32_t best_i[T_COLS];
    #pragma unroll
    for (int t = 0; t < T_COLS; ++t) { best_v[t] = -1e38f; best_i[t] = 0; }

    #pragma unroll 1
    for (int r_it = 0; r_it < R_ROWS; ++r_it) {
        const int row = row_base + r_it * 8;
        if (row >= M) break;

        float acc[T_COLS];
        #pragma unroll
        for (int t = 0; t < T_COLS; ++t) acc[t] = 0.0f;

        const BlockQ6_K * w0 = W + (size_t)row * 8;
        #pragma unroll 1
        for (int b = 0; b < 8; ++b) {
            const BlockQ6_K & blk = w0[b];
            const uint32_t qla = load_u32_unaligned(blk.ql + half * 64 + l);
            const uint32_t qlb = load_u32_unaligned(blk.ql + half * 64 + 32 + l);
            const uint32_t qh  = load_u32_unaligned(blk.qh + half * 32 + l);
            const uint32_t va  = ((qla >> ql_shift) & 0x0F0F0F0Fu) | (((qh >> qh_sh_a) & 0x03030303u) << 4);
            const uint32_t vb  = ((qlb >> ql_shift) & 0x0F0F0F0Fu) | (((qh >> qh_sh_b) & 0x03030303u) << 4);
            const int wa = (int)(((va ^ 0x80808080u) - 0x20202020u) ^ 0x80808080u);
            const int wb = (int)(((vb ^ 0x80808080u) - 0x20202020u) ^ 0x80808080u);
            const float d  = fp16_to_f32(load_u16_unaligned(&blk.d));
            const float da = d * (float)blk.scales[sc_a_idx];
            const float db = d * (float)blk.scales[sc_b_idx];

            const int ba = b * 8 + sb_a;
            const int bb = b * 8 + sb_b;
            #pragma unroll
            for (int t = 0; t < T_COLS; ++t) {
                const int xva = s_xq[t][ba][l4];
                const int xvb = s_xq[t][bb][l4];
                const float dxa = s_xd[t][ba];
                const float dxb = s_xd[t][bb];
                acc[t] += (da * dxa) * (float)sdot4(wa, xva, 0) + (db * dxb) * (float)sdot4(wb, xvb, 0);
            }
        }

        #pragma unroll
        for (int t = 0; t < T_COLS; ++t) {
            const float s0 = warp_sum32(acc[t]) * scale_const;
            if (lane == 0) {
                if constexpr (!FUSED_ARGMAX) {
                    Y[(size_t)t * M + row] = s0;
                } else {
                    if (s0 > best_v[t] || (s0 == best_v[t] && row < best_i[t])) {
                        best_v[t] = s0;
                        best_i[t] = row;
                    }
                }
            }
        }
    }

    if constexpr (FUSED_ARGMAX) {
        if (lane == 0) {
            #pragma unroll
            for (int t = 0; t < T_COLS; ++t) {
                s_v[t][wave_id] = best_v[t];
                s_i[t][wave_id] = best_i[t];
            }
        }
        __syncthreads();
        if (wave_id == 0 && lane < 8) {
            #pragma unroll
            for (int t = 0; t < T_COLS; ++t) {
                float   bv = s_v[t][lane];
                int32_t bi = s_i[t][lane];
                #pragma unroll
                for (int off = 4; off >= 1; off >>= 1) {
                    const float   ov = __shfl_xor(bv, off, 32);
                    const int32_t oi = __shfl_xor(bi, off, 32);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                if (lane == 0) {
                    part_val[(size_t)t * gridDim.x + blockIdx.x] = bv;
                    part_id[(size_t)t * gridDim.x + blockIdx.x]  = bi;
                }
            }
        }
    }
}

// 4c. Bank-Free 256-Thread LDS-Cached Q4_0 GEMV (K == 2048, T=1..4) + Optional FUSED Argmax!
//     Powers the 70K (71,680-token) Smart Infinity-Cache Draft Head (78.75 MiB = 100% Infinity Cache hit!)
template <int T_COLS, bool FUSED_ARGMAX>
__global__ __launch_bounds__(256)
void kernel_gemv_q4_0_k2048_lds(
    const BlockQ4_0 * __restrict__ W,
    const BlockQ8_1 * __restrict__ X,
    float * __restrict__ Y,
    float * __restrict__ part_val,
    int32_t * __restrict__ part_id,
    int M, float scale_const)
{
    __shared__ int    s_xq[T_COLS][64][8];
    __shared__ float2 s_xds[T_COLS][64];
    __shared__ float  s_v[T_COLS][8];

    const int tid = threadIdx.x;
    #pragma unroll
    for (int t = 0; t < T_COLS; ++t) {
        #pragma unroll
        for (int i = tid; i < 512; i += 256) {
            const int blk = i >> 3;
            const int w   = i & 7;
            const BlockQ8_1 & xb = X[(size_t)t * 64 + blk];
            s_xq[t][blk][w] = load_i32_aligned(xb.qs + w * 4);
            if (w == 0) {
                const uint32_t xds = load_u32_aligned(&xb.d);
                s_xds[t][blk] = make_float2(
                    fp16_to_f32((uint16_t)(xds & 0xFFFFu)),
                    fp16_to_f32((uint16_t)(xds >> 16)));
            }
        }
    }
    __syncthreads();

    const int wave_id = tid >> 5;
    const int lane    = tid & 31;
    const int row     = blockIdx.x * 8 + wave_id;
    const bool valid  = (row < M);

    const int b_off   = lane >> 2;
    const int q4      = lane & 3;
    const float q0_m  = (q4 == 0) ? 8.0f : 0.0f;

    float acc[T_COLS];
    #pragma unroll
    for (int t = 0; t < T_COLS; ++t) acc[t] = 0.0f;

    if (valid) {
        const BlockQ4_0 * w0 = W + (size_t)row * 64;
        #pragma unroll 1
        for (int b = b_off; b < 64; b += 8) {
            const BlockQ4_0 & blk = w0[b];
            const float dw = fp16_to_f32(load_u16_unaligned(&blk.d));
            const uint32_t q4b = load_u32_unaligned(blk.qs + q4 * 4);
            const int w_lo = (int)(q4b & 0x0F0F0F0Fu);
            const int w_hi = (int)((q4b >> 4) & 0x0F0F0F0Fu);
            #pragma unroll
            for (int t = 0; t < T_COLS; ++t) {
                const int xv_lo = s_xq[t][b][q4];
                const int xv_hi = s_xq[t][b][q4 + 4];
                const float2 xds = s_xds[t][b];
                const int dp = sdot4(w_hi, xv_hi, sdot4(w_lo, xv_lo, 0));
                acc[t] += dw * (xds.x * (float)dp - q0_m * xds.y);
            }
        }
    }

    if constexpr (!FUSED_ARGMAX) {
        if (valid) {
            #pragma unroll
            for (int t = 0; t < T_COLS; ++t) {
                const float s0 = warp_sum32(acc[t]) * scale_const;
                if (lane == 0) Y[(size_t)t * M + row] = s0;
            }
        }
    } else {
        #pragma unroll
        for (int t = 0; t < T_COLS; ++t) {
            const float s0 = valid ? (warp_sum32(acc[t]) * scale_const) : -1e38f;
            if (lane == 0) s_v[t][wave_id] = s0;
        }
        __syncthreads();
        if (wave_id == 0 && lane < 8) {
            #pragma unroll
            for (int t = 0; t < T_COLS; ++t) {
                float bv = s_v[t][lane];
                int   bi = blockIdx.x * 8 + lane;
                #pragma unroll
                for (int off = 4; off >= 1; off >>= 1) {
                    const float ov = __shfl_xor(bv, off, 32);
                    const int   oi = __shfl_xor(bi, off, 32);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                if (lane == 0) {
                    part_val[(size_t)t * gridDim.x + blockIdx.x] = bv;
                    part_id[(size_t)t * gridDim.x + blockIdx.x]  = bi;
                }
            }
        }
    }
}

// Stage-2 finalizer for fused LM-head argmax (grid(T), block(256)) + optional GPU vocab ID remap + coherent host wakeup!
__global__ __launch_bounds__(256)
void kernel_argmax_part_finalize(
    const float * __restrict__ part_val,
    const int32_t * __restrict__ part_id,
    int32_t * __restrict__ out_ids,
    const int32_t * __restrict__ id_map,
    int n_parts,
    int32_t * __restrict__ host_out_ids,
    uint32_t * __restrict__ host_ready_flag)
{
    __shared__ float   s_v[8];
    __shared__ int32_t s_i[8];

    const int t       = blockIdx.x;
    const int tid     = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane    = tid & 31;

    const float   * pv = part_val + (size_t)t * n_parts;
    const int32_t * pi = part_id  + (size_t)t * n_parts;

    float   bv = -1e38f;
    int32_t bi = 0;
    for (int i = tid; i < n_parts; i += 256) {
        const float   v  = pv[i];
        const int32_t id = pi[i];
        if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        const float   ov = __shfl_xor(bv, off, 32);
        const int32_t oi = __shfl_xor(bi, off, 32);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { s_v[wave_id] = bv; s_i[wave_id] = bi; }
    __syncthreads();

    if (wave_id == 0) {
        bv = (lane < 8) ? s_v[lane] : -1e38f;
        bi = (lane < 8) ? s_i[lane] : 0;
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) {
            const float   ov = __shfl_xor(bv, off, 32);
            const int32_t oi = __shfl_xor(bi, off, 32);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            const int32_t win = (id_map != nullptr) ? id_map[bi] : bi;
            out_ids[t] = win;
            if (host_out_ids) host_out_ids[t] = win;
            if (host_ready_flag) {
                __threadfence_system();
                __hip_atomic_fetch_add(host_ready_flag, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            }
        }
    }
}

struct QuantArgmaxScratch {
    DeviceBuffer part_val;
    DeviceBuffer part_id;
    bool ready = false;
    void ensure() {
        if (!ready) {
            part_val.alloc((size_t)8 * 32768 * sizeof(float));
            part_id.alloc((size_t)8 * 32768 * sizeof(int32_t));
            ready = true;
        }
    }
};
QuantArgmaxScratch g_qargmax_scratch;

// ============================================================================
// 5. Wave32 Short-K Q6_K x F32 (K == 256: hc_attn_up / hc_ffn_up, fused PRE_SILU)
//    256 threads cooperatively compute silu(X[0..T-1][0..255]) ONCE in LDS (16x-32x fewer
//    transcendentals!), then 8 waves x 4 rows/wave (= 32 rows/WG) stream W_up at peak BW!
// ============================================================================
template <int T_COLS, bool PRE_SILU>
__global__ __launch_bounds__(256)
void kernel_gemv_q6_k_shortk256(
    const BlockQ6_K * __restrict__ W,
    const float * __restrict__ X,
    float * __restrict__ Y,
    int M, int x_stride_floats)
{
    __shared__ float s_x[T_COLS][256];

    const int tid = threadIdx.x; // 0..255
    #pragma unroll
    for (int t = 0; t < T_COLS; ++t) {
        float v = X[(size_t)t * x_stride_floats + tid];
        if constexpr (PRE_SILU) v = silu_f32(v);
        s_x[t][tid] = v;
    }
    __syncthreads();

    const int wave_id  = tid >> 5; // 0..7
    const int lane     = tid & 31;
    const int row_base = blockIdx.x * 32 + wave_id;
    if (row_base >= M) return;

    const int half = lane >> 4;
    const int quad = (lane >> 3) & 1;
    const int l    = (lane & 7) * 4;
    const int is   = l >> 4;
    const int off_a = half * 128 + quad * 64 + l;
    const int off_b = off_a + 32;
    const int sc_a_idx = half * 8 + quad * 4 + is;
    const int sc_b_idx = sc_a_idx + 2;
    const int ql_shift = quad * 4;
    const int qh_sh_a  = quad * 4;
    const int qh_sh_b  = quad * 4 + 2;

    // For T <= 4 preload from LDS into registers once (zero LDS traffic across 4 rows/wave!)
    float4 xa_r[T_COLS <= 4 ? T_COLS : 1], xb_r[T_COLS <= 4 ? T_COLS : 1];
    if constexpr (T_COLS <= 4) {
        #pragma unroll
        for (int t = 0; t < T_COLS; ++t) {
            xa_r[t] = *reinterpret_cast<const float4 *>(&s_x[t][off_a]);
            xb_r[t] = *reinterpret_cast<const float4 *>(&s_x[t][off_b]);
        }
    }

    #pragma unroll
    for (int r_it = 0; r_it < 4; ++r_it) {
        const int r = row_base + r_it * 8;
        if (r >= M) break;

        const BlockQ6_K & blk = W[r];
        const uint32_t qla = load_u32_unaligned(blk.ql + half * 64 + l);
        const uint32_t qlb = load_u32_unaligned(blk.ql + half * 64 + 32 + l);
        const uint32_t qh  = load_u32_unaligned(blk.qh + half * 32 + l);
        const uint32_t va  = ((qla >> ql_shift) & 0x0F0F0F0Fu) | (((qh >> qh_sh_a) & 0x03030303u) << 4);
        const uint32_t vb  = ((qlb >> ql_shift) & 0x0F0F0F0Fu) | (((qh >> qh_sh_b) & 0x03030303u) << 4);
        const float d  = fp16_to_f32(load_u16_unaligned(&blk.d));
        const float da = d * (float)blk.scales[sc_a_idx];
        const float db = d * (float)blk.scales[sc_b_idx];

        const float wa0 = (float)((int)(va & 0xFFu) - 32);
        const float wa1 = (float)((int)((va >> 8) & 0xFFu) - 32);
        const float wa2 = (float)((int)((va >> 16) & 0xFFu) - 32);
        const float wa3 = (float)((int)((va >> 24) & 0xFFu) - 32);
        const float wb0 = (float)((int)(vb & 0xFFu) - 32);
        const float wb1 = (float)((int)((vb >> 8) & 0xFFu) - 32);
        const float wb2 = (float)((int)((vb >> 16) & 0xFFu) - 32);
        const float wb3 = (float)((int)((vb >> 24) & 0xFFu) - 32);

        #pragma unroll
        for (int t = 0; t < T_COLS; ++t) {
            float4 xa, xb;
            if constexpr (T_COLS <= 4) {
                xa = xa_r[t];
                xb = xb_r[t];
            } else {
                xa = *reinterpret_cast<const float4 *>(&s_x[t][off_a]);
                xb = *reinterpret_cast<const float4 *>(&s_x[t][off_b]);
            }
            float acc = da * (wa0 * xa.x + wa1 * xa.y + wa2 * xa.z + wa3 * xa.w)
                      + db * (wb0 * xb.x + wb1 * xb.y + wb2 * xb.z + wb3 * xb.w);
            acc = warp_sum32(acc);
            if (lane == 0) Y[(size_t)t * M + r] = acc;
        }
    }
}

// 5b. MEGA-FUSED Q6_K Short-K256 (+SiLU) HC-Up + HC-Pre-Gated -> (x_out_f32, x_out_q8)!
//     Grid: (H / 32 = 64, T), Block: 256 (8 waves) -> 192 WGs @ T=3 (saturates all 84 CUs!), minimal VGPRs!
//     W_up (1.72 MiB) hits 100% in 6 MiB L2 across tokens; eliminates 80 kernel launches & ptr_hc_gate R+W!
__global__ __launch_bounds__(256)
void kernel_hc_up_q6_k_pre_gated(
    const BlockQ6_K * __restrict__ W_up,
    const float * __restrict__ lo_inject,
    const float * __restrict__ xn_f32,
    float * __restrict__ x_out_f32,
    BlockQ8_1 * __restrict__ x_out_q8,
    int H, int C, int lo_stride)
{
    __shared__ float s_mixed[32];

    const int out_blk = blockIdx.x;
    const int tok     = blockIdx.y;
    const int wave_id = threadIdx.x >> 5; // 0..7
    const int lane    = threadIdx.x & 31;
    const int i_base  = out_blk * 32;
    const int nb      = H >> 5;

    const int half = lane >> 4;
    const int quad = (lane >> 3) & 1;
    const int l    = (lane & 7) * 4;
    const int is   = l >> 4;
    const int off_a = half * 128 + quad * 64 + l;
    const int off_b = off_a + 32;
    const int sc_a_idx = half * 8 + quad * 4 + is;
    const int sc_b_idx = sc_a_idx + 2;
    const int ql_shift = quad * 4;
    const int qh_sh_a  = quad * 4;
    const int qh_sh_b  = quad * 4 + 2;

    // Preload silu(lo[tok]) ONCE per lane (only 8 VGPRs!) and reuse across all 16 rows (4 r_it x 4 streams)!
    const float * xt = lo_inject + (size_t)tok * lo_stride;
    float4 xa = *reinterpret_cast<const float4 *>(xt + off_a);
    float4 xb = *reinterpret_cast<const float4 *>(xt + off_b);
    xa.x = silu_f32(xa.x); xa.y = silu_f32(xa.y); xa.z = silu_f32(xa.z); xa.w = silu_f32(xa.w);
    xb.x = silu_f32(xb.x); xb.y = silu_f32(xb.y); xb.z = silu_f32(xb.z); xb.w = silu_f32(xb.w);

    const float inv_c = 1.0f / (float)C;
    const float * xn_tok = xn_f32 + (size_t)tok * C * H;

    #pragma unroll
    for (int r_it = 0; r_it < 4; ++r_it) {
        const int r_loc = r_it * 8 + wave_id;
        const int feat  = i_base + r_loc;
        float mixed = 0.0f;

        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (c >= C) break;
            const BlockQ6_K & blk = W_up[(size_t)c * H + feat];
            const uint32_t qla = load_u32_unaligned(blk.ql + half * 64 + l);
            const uint32_t qlb = load_u32_unaligned(blk.ql + half * 64 + 32 + l);
            const uint32_t qh  = load_u32_unaligned(blk.qh + half * 32 + l);
            const uint32_t va  = ((qla >> ql_shift) & 0x0F0F0F0Fu) | (((qh >> qh_sh_a) & 0x03030303u) << 4);
            const uint32_t vb  = ((qlb >> ql_shift) & 0x0F0F0F0Fu) | (((qh >> qh_sh_b) & 0x03030303u) << 4);
            const float d  = fp16_to_f32(load_u16_unaligned(&blk.d));
            const float da = d * (float)blk.scales[sc_a_idx];
            const float db = d * (float)blk.scales[sc_b_idx];

            const float wa0 = (float)((int)(va & 0xFFu) - 32);
            const float wa1 = (float)((int)((va >> 8) & 0xFFu) - 32);
            const float wa2 = (float)((int)((va >> 16) & 0xFFu) - 32);
            const float wa3 = (float)((int)((va >> 24) & 0xFFu) - 32);
            const float wb0 = (float)((int)(vb & 0xFFu) - 32);
            const float wb1 = (float)((int)((vb >> 8) & 0xFFu) - 32);
            const float wb2 = (float)((int)((vb >> 16) & 0xFFu) - 32);
            const float wb3 = (float)((int)((vb >> 24) & 0xFFu) - 32);

            float acc = da * (wa0 * xa.x + wa1 * xa.y + wa2 * xa.z + wa3 * xa.w)
                      + db * (wb0 * xb.x + wb1 * xb.y + wb2 * xb.z + wb3 * xb.w);
            acc = warp_sum32(acc);
            if (lane == 0) {
                const float sig = 1.0f / (1.0f + __expf(-acc));
                mixed += xn_tok[(size_t)c * H + feat] * sig;
            }
        }
        if (lane == 0) {
            const float mv = mixed * inv_c;
            if (x_out_f32) x_out_f32[(size_t)tok * H + feat] = mv;
            s_mixed[r_loc] = mv;
        }
    }
    __syncthreads();

    if (x_out_q8 && wave_id == 0) {
        wave32_store_q8_1(s_mixed[lane], x_out_q8 + (size_t)tok * nb + out_blk, lane);
    }
}

// ============================================================================
// 6. BF16 x F32 Dense GEMV
// ============================================================================
template <int T_COLS>
__global__ __launch_bounds__(128)
void kernel_gemv_bf16(
    const uint16_t * __restrict__ W,
    const float * __restrict__ X,
    float * __restrict__ Y,
    int M, int K)
{
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 4 + wave_id;
    if (row >= M) return;

    const uint16_t * wr = W + (size_t)row * K;
    float acc[T_COLS];
    #pragma unroll
    for (int t = 0; t < T_COLS; ++t) acc[t] = 0.0f;

    for (int k = lane * 4; k < K; k += 128) {
        const uint2 wu = *reinterpret_cast<const uint2 *>(wr + k);
        const float w0 = bf16_to_f32(wu.x & 0xFFFFu);
        const float w1 = bf16_to_f32(wu.x >> 16);
        const float w2 = bf16_to_f32(wu.y & 0xFFFFu);
        const float w3 = bf16_to_f32(wu.y >> 16);
        #pragma unroll
        for (int t = 0; t < T_COLS; ++t) {
            const float4 xv = *reinterpret_cast<const float4 *>(X + (size_t)t * K + k);
            acc[t] += w0 * xv.x + w1 * xv.y + w2 * xv.z + w3 * xv.w;
        }
    }
    #pragma unroll
    for (int t = 0; t < T_COLS; ++t) {
        const float s = warp_sum32(acc[t]);
        if (lane == 0) Y[(size_t)t * M + row] = s;
    }
}

// ============================================================================
// 7. MoE Fused IQ4_XS Gate + Up + SwiGLU -> BlockQ8_1 (blk.0..39, M=512, K=2048)
//    Grid: x = M / 32 (16 blocks -> each WG computes 32 output rows = 1 Q8_1 block directly in LDS!)
//          y = n_used * T (single batched dispatch for ALL tokens & slots!)
//    Each WG has 4 waves (128 threads), looping 8 iterations of 4 rows = 32 rows,
//    then 1 Wave32 quantizes all 32 SwiGLU outputs directly into 1 BlockQ8_1! ZERO intermediate F32 write!
// ============================================================================
__device__ __forceinline__ float dot_iq4_xs_block_lane(
    const BlockIQ4_XS & blk, const BlockQ8_1 * xb_base, int lane, const int8_t * /*lut*/)
{
    // 32 lanes = 8 subblocks of 32 x 4 lanes per subblock
    const int sb = lane >> 2;         // 0..7
    const int q  = (lane & 3) * 4;    // 0,4,8,12 inside 16-byte qs[sb]
    const uint32_t dsh = load_u32_aligned(&blk.d);
    const uint32_t sl4 = load_u32_aligned(blk.scales_l);
    const uint32_t sh  = dsh >> 16;
    const int ls = (int)(((sl4 >> (4 * sb)) & 0xFu) | (((sh >> (2 * sb)) & 3u) << 4));
    const float dl = fp16_to_f32((uint16_t)(dsh & 0xFFFFu)) * (float)(ls - 32);

    const uint32_t q4 = load_u32_aligned(blk.qs + sb * 16 + q);
    int b0, b1;
    decode_iq4nl_u32(q4, b0, b1);

    const BlockQ8_1 & xb = xb_base[sb];
    const int x0 = load_i32_aligned(xb.qs + q);
    const int x1 = load_i32_aligned(xb.qs + q + 16);
    const int dp = sdot4(b1, x1, sdot4(b0, x0, 0));
    return (dl * fp16_to_f32(xb.d)) * (float)dp;
}

__global__ __launch_bounds__(256)
void kernel_moe_iq4_xs_swiglu_q8(
    const BlockIQ4_XS * __restrict__ W_gate,
    const BlockIQ4_XS * __restrict__ W_up,
    const BlockQ8_1 * __restrict__ X,
    const int32_t * __restrict__ expert_ids,
    BlockQ8_1 * __restrict__ act_q8_out,
    int M, int K, int n_used)
{
    __shared__ int   s_xq0[64][4];
    __shared__ int   s_xq1[64][4];
    __shared__ float s_xd[64];
    __shared__ float s_out[32];

    const int tid         = threadIdx.x;
    const int slot_global = blockIdx.y; // 0 .. T*n_used - 1
    const int tok         = slot_global / n_used;
    const int expert      = expert_ids[slot_global];
    const int out_blk     = blockIdx.x; // 0 .. M/32 - 1
    const int row_base    = out_blk * 32;
    const int nb_out      = M >> 5;

    if (expert < 0) {
        if (tid < 32) {
            BlockQ8_1 * dst = act_q8_out + (size_t)slot_global * nb_out + out_blk;
            dst->qs[tid] = 0;
            if (tid == 0) { dst->d = 0; dst->s = 0; }
        }
        return;
    }

    const int nb_k  = K >> 8;
    const int nb_q8 = K >> 5;
    const size_t exp_stride = (size_t)M * nb_k;
    const BlockIQ4_XS * wg_exp = W_gate + (size_t)expert * exp_stride;
    const BlockIQ4_XS * wu_exp = W_up   + (size_t)expert * exp_stride;
    const BlockQ8_1   * xt     = X      + (size_t)tok * nb_q8;

    const int wave_id = tid >> 5; // 0..7
    const int lane    = tid & 31;
    const int sb      = lane >> 2;
    const int q4      = lane & 3;
    const int q       = q4 * 4;

    if (K == 2048) {
        // Single-pass 0-bank-conflict cooperative load of all 64 Q8_1 blocks into LDS!
        const int l_blk = tid >> 2;
        const int l_q4  = tid & 3;
        const BlockQ8_1 & xbl = xt[l_blk];
        s_xq0[l_blk][l_q4] = load_i32_aligned(xbl.qs + l_q4 * 4);
        s_xq1[l_blk][l_q4] = load_i32_aligned(xbl.qs + l_q4 * 4 + 16);
        if (l_q4 == 0) s_xd[l_blk] = fp16_to_f32(xbl.d);
        __syncthreads();

        #pragma unroll 1
        for (int r_it = 0; r_it < 4; ++r_it) {
            const int r_loc = r_it * 8 + wave_id;
            const int row   = row_base + r_loc;
            const BlockIQ4_XS * wg = wg_exp + (size_t)row * 8;
            const BlockIQ4_XS * wu = wu_exp + (size_t)row * 8;
            float ag = 0.0f, au = 0.0f;
            #pragma unroll 2
            for (int b = 0; b < 8; ++b) {
                const int blk_idx = b * 8 + sb;
                const int x0 = s_xq0[blk_idx][q4];
                const int x1 = s_xq1[blk_idx][q4];
                const float dx = s_xd[blk_idx];

                const BlockIQ4_XS & bg = wg[b];
                const uint32_t dshg = load_u32_aligned(&bg.d);
                const uint32_t slg  = load_u32_aligned(bg.scales_l);
                const int lsg = (int)(((slg >> (4 * sb)) & 0xFu) | ((((dshg >> 16) >> (2 * sb)) & 3u) << 4));
                const float dlg = fp16_to_f32((uint16_t)(dshg & 0xFFFFu)) * (float)(lsg - 32);
                int g0, g1;
                decode_iq4nl_u32(load_u32_aligned(bg.qs + sb * 16 + q), g0, g1);
                ag += (dlg * dx) * (float)sdot4(g1, x1, sdot4(g0, x0, 0));

                const BlockIQ4_XS & bu = wu[b];
                const uint32_t dshu = load_u32_aligned(&bu.d);
                const uint32_t slu  = load_u32_aligned(bu.scales_l);
                const int lsu = (int)(((slu >> (4 * sb)) & 0xFu) | ((((dshu >> 16) >> (2 * sb)) & 3u) << 4));
                const float dlu = fp16_to_f32((uint16_t)(dshu & 0xFFFFu)) * (float)(lsu - 32);
                int u0, u1;
                decode_iq4nl_u32(load_u32_aligned(bu.qs + sb * 16 + q), u0, u1);
                au += (dlu * dx) * (float)sdot4(u1, x1, sdot4(u0, x0, 0));
            }
            const float sg = warp_sum32(ag);
            const float su = warp_sum32(au);
            if (lane == 0) s_out[r_loc] = silu_f32(sg) * su;
        }
    } else {
        #pragma unroll
        for (int r_it = 0; r_it < 4; ++r_it) {
            const int r_loc = r_it * 8 + wave_id;
            const int row   = row_base + r_loc;
            const BlockIQ4_XS * wg = wg_exp + (size_t)row * nb_k;
            const BlockIQ4_XS * wu = wu_exp + (size_t)row * nb_k;
            float ag = 0.0f, au = 0.0f;
            for (int b = 0; b < nb_k; ++b) {
                const BlockQ8_1 * xb = xt + b * 8;
                ag += dot_iq4_xs_block_lane(wg[b], xb, lane, nullptr);
                au += dot_iq4_xs_block_lane(wu[b], xb, lane, nullptr);
            }
            const float sg = warp_sum32(ag);
            const float su = warp_sum32(au);
            if (lane == 0) s_out[r_loc] = silu_f32(sg) * su;
        }
    }
    __syncthreads();

    if (wave_id == 0) {
        wave32_store_q8_1(s_out[lane], act_q8_out + (size_t)slot_global * nb_out + out_blk, lane);
    }
}

// ============================================================================
// 7b. Expert-Deduplicated MoE IQ4_XS Gate+Up+SwiGLU for T=2..8 verify passes!
//     Uses v_perm_b32 LUT decode (0 LDS LUT reads), bank-free LDS-cached X for
//     the matched tokens (<=3), and specialized n_match=1/2/3 scalar VGPR loops!
// ============================================================================
template <int MAX_T>
__global__ __launch_bounds__(256)
void kernel_moe_iq4_xs_swiglu_q8_dedup(
    const BlockIQ4_XS * __restrict__ W_gate,
    const BlockIQ4_XS * __restrict__ W_up,
    const BlockQ8_1 * __restrict__ X,
    const int32_t * __restrict__ expert_ids,
    BlockQ8_1 * __restrict__ act_q8_out,
    int M, int K, int n_used, int T)
{
    __shared__ int     s_xq0[3][64][4];
    __shared__ int     s_xq1[3][64][4];
    __shared__ float   s_xd[3][64];
    __shared__ float   s_out[MAX_T][32];
    __shared__ int32_t s_match_slots[MAX_T];
    __shared__ int32_t s_match_toks[MAX_T];
    __shared__ int32_t s_n_match;

    const int tid         = threadIdx.x;
    const int my_slot     = blockIdx.y; // 0 .. T*n_used - 1
    const int total_slots = T * n_used;
    const int expert      = expert_ids[my_slot];

    if (tid == 0) {
        int nm = 0;
        if (expert >= 0) {
            bool is_first = true;
            for (int s = 0; s < my_slot; ++s) {
                if (expert_ids[s] == expert) { is_first = false; break; }
            }
            if (is_first) {
                for (int s = my_slot; s < total_slots && nm < MAX_T; ++s) {
                    if (expert_ids[s] == expert) {
                        s_match_slots[nm] = s;
                        s_match_toks[nm]  = s / n_used;
                        nm++;
                    }
                }
            }
        }
        s_n_match = nm;
    }
    __syncthreads();

    const int out_blk = blockIdx.x;
    const int nb_out  = M >> 5;
    if (expert < 0) {
        if (tid < 32) {
            BlockQ8_1 * dst = act_q8_out + (size_t)my_slot * nb_out + out_blk;
            dst->qs[tid] = 0;
            if (tid == 0) { dst->d = 0; dst->s = 0; }
        }
        return;
    }
    const int n_match = s_n_match;
    if (n_match == 0) return;

    const int nb_k  = K >> 8;
    const int nb_q8 = K >> 5;
    const size_t exp_stride = (size_t)M * nb_k;
    const BlockIQ4_XS * wg_exp = W_gate + (size_t)expert * exp_stride;
    const BlockIQ4_XS * wu_exp = W_up   + (size_t)expert * exp_stride;

    const int wave_id  = tid >> 5; // 0..7
    const int lane     = tid & 31;
    const int row_base = out_blk * 32;
    const int sb       = lane >> 2;
    const int q4       = lane & 3;
    const int q        = q4 * 4;

    if (K == 2048 && n_match <= 3) {
        const int l_blk = tid >> 2;
        const int l_q4  = tid & 3;
        for (int m = 0; m < n_match; ++m) {
            const BlockQ8_1 & xbl = X[(size_t)s_match_toks[m] * 64 + l_blk];
            s_xq0[m][l_blk][l_q4] = load_i32_aligned(xbl.qs + l_q4 * 4);
            s_xq1[m][l_blk][l_q4] = load_i32_aligned(xbl.qs + l_q4 * 4 + 16);
            if (l_q4 == 0) s_xd[m][l_blk] = fp16_to_f32(xbl.d);
        }
        __syncthreads();

        if (n_match == 1) {
            #pragma unroll 1
            for (int r_it = 0; r_it < 4; ++r_it) {
                const int r_loc = r_it * 8 + wave_id;
                const int row   = row_base + r_loc;
                const BlockIQ4_XS * wg = wg_exp + (size_t)row * 8;
                const BlockIQ4_XS * wu = wu_exp + (size_t)row * 8;
                float ag0 = 0.0f, au0 = 0.0f;
                #pragma unroll 2
                for (int b = 0; b < 8; ++b) {
                    const int blk_idx = b * 8 + sb;
                    const int x0 = s_xq0[0][blk_idx][q4], x1 = s_xq1[0][blk_idx][q4];
                    const float dx = s_xd[0][blk_idx];
                    const BlockIQ4_XS & bg = wg[b];
                    const uint32_t dshg = load_u32_aligned(&bg.d);
                    const uint32_t slg  = load_u32_aligned(bg.scales_l);
                    const int lsg = (int)(((slg >> (4 * sb)) & 0xFu) | ((((dshg >> 16) >> (2 * sb)) & 3u) << 4));
                    const float dlg = fp16_to_f32((uint16_t)(dshg & 0xFFFFu)) * (float)(lsg - 32);
                    int g0, g1; decode_iq4nl_u32(load_u32_aligned(bg.qs + sb * 16 + q), g0, g1);
                    ag0 += (dlg * dx) * (float)sdot4(g1, x1, sdot4(g0, x0, 0));

                    const BlockIQ4_XS & bu = wu[b];
                    const uint32_t dshu = load_u32_aligned(&bu.d);
                    const uint32_t slu  = load_u32_aligned(bu.scales_l);
                    const int lsu = (int)(((slu >> (4 * sb)) & 0xFu) | ((((dshu >> 16) >> (2 * sb)) & 3u) << 4));
                    const float dlu = fp16_to_f32((uint16_t)(dshu & 0xFFFFu)) * (float)(lsu - 32);
                    int u0, u1; decode_iq4nl_u32(load_u32_aligned(bu.qs + sb * 16 + q), u0, u1);
                    au0 += (dlu * dx) * (float)sdot4(u1, x1, sdot4(u0, x0, 0));
                }
                const float sg = warp_sum32(ag0), su = warp_sum32(au0);
                if (lane == 0) s_out[0][r_loc] = silu_f32(sg) * su;
            }
        } else if (n_match == 2) {
            #pragma unroll 1
            for (int r_it = 0; r_it < 4; ++r_it) {
                const int r_loc = r_it * 8 + wave_id;
                const int row   = row_base + r_loc;
                const BlockIQ4_XS * wg = wg_exp + (size_t)row * 8;
                const BlockIQ4_XS * wu = wu_exp + (size_t)row * 8;
                float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
                #pragma unroll 2
                for (int b = 0; b < 8; ++b) {
                    const int blk_idx = b * 8 + sb;
                    const BlockIQ4_XS & bg = wg[b];
                    const uint32_t dshg = load_u32_aligned(&bg.d);
                    const uint32_t slg  = load_u32_aligned(bg.scales_l);
                    const int lsg = (int)(((slg >> (4 * sb)) & 0xFu) | ((((dshg >> 16) >> (2 * sb)) & 3u) << 4));
                    const float dlg = fp16_to_f32((uint16_t)(dshg & 0xFFFFu)) * (float)(lsg - 32);
                    int g0, g1; decode_iq4nl_u32(load_u32_aligned(bg.qs + sb * 16 + q), g0, g1);

                    const BlockIQ4_XS & bu = wu[b];
                    const uint32_t dshu = load_u32_aligned(&bu.d);
                    const uint32_t slu  = load_u32_aligned(bu.scales_l);
                    const int lsu = (int)(((slu >> (4 * sb)) & 0xFu) | ((((dshu >> 16) >> (2 * sb)) & 3u) << 4));
                    const float dlu = fp16_to_f32((uint16_t)(dshu & 0xFFFFu)) * (float)(lsu - 32);
                    int u0, u1; decode_iq4nl_u32(load_u32_aligned(bu.qs + sb * 16 + q), u0, u1);

                    { const int x0 = s_xq0[0][blk_idx][q4], x1 = s_xq1[0][blk_idx][q4]; const float dx = s_xd[0][blk_idx];
                      ag0 += (dlg * dx) * (float)sdot4(g1, x1, sdot4(g0, x0, 0));
                      au0 += (dlu * dx) * (float)sdot4(u1, x1, sdot4(u0, x0, 0)); }
                    { const int x0 = s_xq0[1][blk_idx][q4], x1 = s_xq1[1][blk_idx][q4]; const float dx = s_xd[1][blk_idx];
                      ag1 += (dlg * dx) * (float)sdot4(g1, x1, sdot4(g0, x0, 0));
                      au1 += (dlu * dx) * (float)sdot4(u1, x1, sdot4(u0, x0, 0)); }
                }
                const float sg0 = warp_sum32(ag0), su0 = warp_sum32(au0);
                const float sg1 = warp_sum32(ag1), su1 = warp_sum32(au1);
                if (lane == 0) {
                    s_out[0][r_loc] = silu_f32(sg0) * su0;
                    s_out[1][r_loc] = silu_f32(sg1) * su1;
                }
            }
        } else { // n_match == 3
            #pragma unroll 1
            for (int r_it = 0; r_it < 4; ++r_it) {
                const int r_loc = r_it * 8 + wave_id;
                const int row   = row_base + r_loc;
                const BlockIQ4_XS * wg = wg_exp + (size_t)row * 8;
                const BlockIQ4_XS * wu = wu_exp + (size_t)row * 8;
                float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f, ag2 = 0.0f, au2 = 0.0f;
                #pragma unroll 2
                for (int b = 0; b < 8; ++b) {
                    const int blk_idx = b * 8 + sb;
                    const BlockIQ4_XS & bg = wg[b];
                    const uint32_t dshg = load_u32_aligned(&bg.d);
                    const uint32_t slg  = load_u32_aligned(bg.scales_l);
                    const int lsg = (int)(((slg >> (4 * sb)) & 0xFu) | ((((dshg >> 16) >> (2 * sb)) & 3u) << 4));
                    const float dlg = fp16_to_f32((uint16_t)(dshg & 0xFFFFu)) * (float)(lsg - 32);
                    int g0, g1; decode_iq4nl_u32(load_u32_aligned(bg.qs + sb * 16 + q), g0, g1);

                    const BlockIQ4_XS & bu = wu[b];
                    const uint32_t dshu = load_u32_aligned(&bu.d);
                    const uint32_t slu  = load_u32_aligned(bu.scales_l);
                    const int lsu = (int)(((slu >> (4 * sb)) & 0xFu) | ((((dshu >> 16) >> (2 * sb)) & 3u) << 4));
                    const float dlu = fp16_to_f32((uint16_t)(dshu & 0xFFFFu)) * (float)(lsu - 32);
                    int u0, u1; decode_iq4nl_u32(load_u32_aligned(bu.qs + sb * 16 + q), u0, u1);

                    { const int x0 = s_xq0[0][blk_idx][q4], x1 = s_xq1[0][blk_idx][q4]; const float dx = s_xd[0][blk_idx];
                      ag0 += (dlg * dx) * (float)sdot4(g1, x1, sdot4(g0, x0, 0));
                      au0 += (dlu * dx) * (float)sdot4(u1, x1, sdot4(u0, x0, 0)); }
                    { const int x0 = s_xq0[1][blk_idx][q4], x1 = s_xq1[1][blk_idx][q4]; const float dx = s_xd[1][blk_idx];
                      ag1 += (dlg * dx) * (float)sdot4(g1, x1, sdot4(g0, x0, 0));
                      au1 += (dlu * dx) * (float)sdot4(u1, x1, sdot4(u0, x0, 0)); }
                    { const int x0 = s_xq0[2][blk_idx][q4], x1 = s_xq1[2][blk_idx][q4]; const float dx = s_xd[2][blk_idx];
                      ag2 += (dlg * dx) * (float)sdot4(g1, x1, sdot4(g0, x0, 0));
                      au2 += (dlu * dx) * (float)sdot4(u1, x1, sdot4(u0, x0, 0)); }
                }
                const float sg0 = warp_sum32(ag0), su0 = warp_sum32(au0);
                const float sg1 = warp_sum32(ag1), su1 = warp_sum32(au1);
                const float sg2 = warp_sum32(ag2), su2 = warp_sum32(au2);
                if (lane == 0) {
                    s_out[0][r_loc] = silu_f32(sg0) * su0;
                    s_out[1][r_loc] = silu_f32(sg1) * su1;
                    s_out[2][r_loc] = silu_f32(sg2) * su2;
                }
            }
        }
    } else {
        #pragma unroll
        for (int r_it = 0; r_it < 4; ++r_it) {
            const int r_loc = r_it * 8 + wave_id;
            const int row   = row_base + r_loc;
            const BlockIQ4_XS * wg = wg_exp + (size_t)row * nb_k;
            const BlockIQ4_XS * wu = wu_exp + (size_t)row * nb_k;

            float ag[MAX_T], au[MAX_T];
            #pragma unroll
            for (int m = 0; m < MAX_T; ++m) { ag[m] = 0.0f; au[m] = 0.0f; }

            for (int b = 0; b < nb_k; ++b) {
                const BlockIQ4_XS & bg = wg[b];
                const uint32_t dshg = load_u32_aligned(&bg.d);
                const uint32_t slg  = load_u32_aligned(bg.scales_l);
                const int lsg = (int)(((slg >> (4 * sb)) & 0xFu) | ((((dshg >> 16) >> (2 * sb)) & 3u) << 4));
                const float dlg = fp16_to_f32((uint16_t)(dshg & 0xFFFFu)) * (float)(lsg - 32);
                int g0, g1; decode_iq4nl_u32(load_u32_aligned(bg.qs + sb * 16 + q), g0, g1);

                const BlockIQ4_XS & bu = wu[b];
                const uint32_t dshu = load_u32_aligned(&bu.d);
                const uint32_t slu  = load_u32_aligned(bu.scales_l);
                const int lsu = (int)(((slu >> (4 * sb)) & 0xFu) | ((((dshu >> 16) >> (2 * sb)) & 3u) << 4));
                const float dlu = fp16_to_f32((uint16_t)(dshu & 0xFFFFu)) * (float)(lsu - 32);
                int u0, u1; decode_iq4nl_u32(load_u32_aligned(bu.qs + sb * 16 + q), u0, u1);

                for (int m = 0; m < n_match; ++m) {
                    const BlockQ8_1 & xb = X[(size_t)s_match_toks[m] * nb_q8 + b * 8 + sb];
                    const float dx = fp16_to_f32(xb.d);
                    const int x0 = load_i32_aligned(xb.qs + q);
                    const int x1 = load_i32_aligned(xb.qs + q + 16);
                    ag[m] += (dlg * dx) * (float)sdot4(g1, x1, sdot4(g0, x0, 0));
                    au[m] += (dlu * dx) * (float)sdot4(u1, x1, sdot4(u0, x0, 0));
                }
            }

            for (int m = 0; m < n_match; ++m) {
                const float sg = warp_sum32(ag[m]);
                const float su = warp_sum32(au[m]);
                if (lane == 0) s_out[m][r_loc] = silu_f32(sg) * su;
            }
        }
    }
    __syncthreads();

    if (wave_id < n_match) {
        wave32_store_q8_1(s_out[wave_id][lane], act_q8_out + (size_t)s_match_slots[wave_id] * nb_out + out_blk, lane);
    }
}

// ============================================================================
// 8. MoE Fused Q5_K Gate + Up + SwiGLU -> BlockQ8_1 (blk.40 MTP head)
// ============================================================================
__global__ __launch_bounds__(128)
void kernel_moe_q5_k_swiglu_q8(
    const BlockQ5_K * __restrict__ W_gate,
    const BlockQ5_K * __restrict__ W_up,
    const BlockQ8_1 * __restrict__ X,
    const int32_t * __restrict__ expert_ids,
    BlockQ8_1 * __restrict__ act_q8_out,
    int M, int K, int n_used)
{
    __shared__ float s_out[32];
    const int slot_global = blockIdx.y;
    const int tok         = slot_global / n_used;
    const int expert      = expert_ids[slot_global];
    const int out_blk     = blockIdx.x;
    const int row_base    = out_blk * 32;
    const int nb_out      = M >> 5;

    if (expert < 0) {
        if (threadIdx.x < 32) {
            BlockQ8_1 * dst = act_q8_out + (size_t)slot_global * nb_out + out_blk;
            dst->qs[threadIdx.x] = 0;
            if (threadIdx.x == 0) { dst->d = 0; dst->s = 0; }
        }
        return;
    }

    const int nb_k  = K >> 8;
    const int nb_q8 = K >> 5;
    const size_t exp_stride = (size_t)M * nb_k;
    const BlockQ5_K * wg_exp = W_gate + (size_t)expert * exp_stride;
    const BlockQ5_K * wu_exp = W_up   + (size_t)expert * exp_stride;
    const BlockQ8_1 * xt     = X      + (size_t)tok * nb_q8;

    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;

    #pragma unroll
    for (int r_it = 0; r_it < 8; ++r_it) {
        const int r_loc = r_it * 4 + wave_id;
        const int row   = row_base + r_loc;
        const BlockQ5_K * wg = wg_exp + (size_t)row * nb_k;
        const BlockQ5_K * wu = wu_exp + (size_t)row * nb_k;
        float ag = 0.0f, au = 0.0f;
        for (int b = 0; b < nb_k; ++b) {
            const BlockQ8_1 * xb = xt + b * 8;
            ag += dot_q5_k_block_lane(wg[b], xb, lane);
            au += dot_q5_k_block_lane(wu[b], xb, lane);
        }
        const float sg = warp_sum32(ag);
        const float su = warp_sum32(au);
        if (lane == 0) s_out[r_loc] = silu_f32(sg) * su;
    }
    __syncthreads();

    if (wave_id == 0) {
        wave32_store_q8_1(s_out[lane], act_q8_out + (size_t)slot_global * nb_out + out_blk, lane);
    }
}

// Fast Wave32 Q4_0 MoE Gate+Up+SwiGLU -> BlockQ8_1 (powers blk.40 drafter: 2.5x faster than Q5_K & saves 96 MiB VRAM!)
__global__ __launch_bounds__(256)
void kernel_moe_q4_0_swiglu_q8(
    const BlockQ4_0 * __restrict__ W_gate,
    const BlockQ4_0 * __restrict__ W_up,
    const BlockQ8_1 * __restrict__ X,
    const int32_t * __restrict__ expert_ids,
    BlockQ8_1 * __restrict__ act_q8_out,
    int M, int K, int n_used)
{
    __shared__ float s_out[32];
    const int slot_global = blockIdx.y;
    const int tok         = slot_global / n_used;
    const int expert      = expert_ids[slot_global];
    const int out_blk     = blockIdx.x;
    const int row_base    = out_blk * 32;
    const int nb_out      = M >> 5;
    const int nb          = K >> 5;

    if (expert < 0) {
        if (threadIdx.x < 32) {
            BlockQ8_1 * dst = act_q8_out + (size_t)slot_global * nb_out + out_blk;
            dst->qs[threadIdx.x] = 0;
            if (threadIdx.x == 0) { dst->d = 0; dst->s = 0; }
        }
        return;
    }

    const size_t exp_stride = (size_t)M * nb;
    const BlockQ4_0 * wg_exp = W_gate + (size_t)expert * exp_stride;
    const BlockQ4_0 * wu_exp = W_up   + (size_t)expert * exp_stride;
    const BlockQ8_1 * xt     = X      + (size_t)tok * nb;

    const int wave_id = threadIdx.x >> 5; // 0..7
    const int lane    = threadIdx.x & 31;
    const int b_off   = lane >> 2;        // 0..7
    const int q4      = lane & 3;         // 0..3 -> 4 bytes (8 nibbles)
    const float q0_m  = (q4 == 0) ? 8.0f : 0.0f;

    #pragma unroll
    for (int r_it = 0; r_it < 4; ++r_it) {
        const int r_loc = r_it * 8 + wave_id;
        const int row   = row_base + r_loc;
        const BlockQ4_0 * wg = wg_exp + (size_t)row * nb;
        const BlockQ4_0 * wu = wu_exp + (size_t)row * nb;
        float ag = 0.0f, au = 0.0f;
        for (int b = b_off; b < nb; b += 8) {
            const BlockQ8_1 & xb = xt[b];
            const uint32_t xds = load_u32_aligned(&xb.d);
            const float dx = fp16_to_f32((uint16_t)(xds & 0xFFFFu));
            const float xs = fp16_to_f32((uint16_t)(xds >> 16)) * q0_m;
            const int xv_lo = load_i32_aligned(xb.qs + q4 * 4);
            const int xv_hi = load_i32_aligned(xb.qs + 16 + q4 * 4);

            const BlockQ4_0 & bg = wg[b];
            const float dg = fp16_to_f32(load_u16_unaligned(&bg.d));
            const uint32_t qg = load_u32_unaligned(bg.qs + q4 * 4);
            const int pg = sdot4((int)((qg >> 4) & 0x0F0F0F0Fu), xv_hi, sdot4((int)(qg & 0x0F0F0F0Fu), xv_lo, 0));
            ag += dg * (dx * (float)pg - xs);

            const BlockQ4_0 & bu = wu[b];
            const float du = fp16_to_f32(load_u16_unaligned(&bu.d));
            const uint32_t qu = load_u32_unaligned(bu.qs + q4 * 4);
            const int pu = sdot4((int)((qu >> 4) & 0x0F0F0F0Fu), xv_hi, sdot4((int)(qu & 0x0F0F0F0Fu), xv_lo, 0));
            au += du * (dx * (float)pu - xs);
        }
        const float sg = warp_sum32(ag);
        const float su = warp_sum32(au);
        if (lane == 0) s_out[r_loc] = silu_f32(sg) * su;
    }
    __syncthreads();

    if (wave_id == 0) {
        wave32_store_q8_1(s_out[lane], act_q8_out + (size_t)slot_global * nb_out + out_blk, lane);
    }
}

// ============================================================================
// 9. Fused MoE Down + Routing-Weight Scale + Reduce across n_used (+ shared_out add!)
//    Eliminates intermediate [M, 8, T] tensor, MUL, SUM_ROWS, and ADD dispatches!
//    Grid: x = M / 4 (4 waves/WG = 4 rows/WG), y = T
// ============================================================================
__device__ __forceinline__ float dot_q4_k_block_lane(
    const BlockQ4_K & blk, const BlockQ8_1 * xb_base, int lane)
{
    const int pair = lane >> 3; // 0..3
    const int q    = lane & 7;  // 0..7
    const int sb0  = pair * 2;
    const int sb1  = sb0 + 1;

    const uint32_t dd = load_u32_aligned(&blk.d);
    const float d    = fp16_to_f32((uint16_t)(dd & 0xFFFFu));
    const float dmin = fp16_to_f32((uint16_t)(dd >> 16));
    uint32_t sc0, m0, sc1, m1;
    unpack_k4_scales_pair(blk.scales, pair, sc0, m0, sc1, m1);

    const uint32_t ql4 = load_u32_aligned(blk.qs + pair * 32 + q * 4);
    const int w0 = (int)(ql4 & 0x0F0F0F0Fu);
    const int w1 = (int)((ql4 >> 4) & 0x0F0F0F0Fu);

    const BlockQ8_1 & x0 = xb_base[sb0];
    const BlockQ8_1 & x1 = xb_base[sb1];
    const uint32_t xds0 = load_u32_aligned(&x0.d);
    const uint32_t xds1 = load_u32_aligned(&x1.d);
    const int xv0 = load_i32_aligned(x0.qs + q * 4);
    const int xv1 = load_i32_aligned(x1.qs + q * 4);

    float sum = (d * (float)sc0 * fp16_to_f32((uint16_t)(xds0 & 0xFFFFu))) * (float)sdot4(w0, xv0, 0)
              + (d * (float)sc1 * fp16_to_f32((uint16_t)(xds1 & 0xFFFFu))) * (float)sdot4(w1, xv1, 0);
    if (q == 0) {
        sum -= dmin * ((float)m0 * fp16_to_f32((uint16_t)(xds0 >> 16)) + (float)m1 * fp16_to_f32((uint16_t)(xds1 >> 16)));
    }
    return sum;
}

// Expert-Deduplicated Q4_K Down + Reduce for T=2..4:
//   Reads each unique expert's Q4_K row ONCE across all T tokens in the batch (saves ~40% Down VRAM BW)!
template <int T_COLS>
__global__ __launch_bounds__(128)
void kernel_moe_q4_k_down_reduce_dedup(
    const BlockQ4_K * __restrict__ W_down,
    const BlockQ8_1 * __restrict__ act_q8,
    const int32_t * __restrict__ expert_ids,
    const float * __restrict__ expert_weights,
    const float * __restrict__ shared_out,
    float * __restrict__ out,
    int M, int K, int n_used)
{
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 4 + wave_id;
    if (row >= M) return;

    const int total_slots = T_COLS * n_used;
    const int nb_k  = K >> 8; // 2
    const int nb_q8 = K >> 5; // 16
    const size_t exp_stride = (size_t)M * nb_k;
    const int pair = lane >> 3;
    const int q    = lane & 7;
    const int sb0  = pair * 2;
    const int sb1  = sb0 + 1;

    // Cache unique expert table in LDS once per WG (<= 32 slots -> 256 bytes!)
    __shared__ int32_t s_ids[32];
    __shared__ float   s_ews[32];
    if (threadIdx.x < total_slots) {
        s_ids[threadIdx.x] = expert_ids[threadIdx.x];
        s_ews[threadIdx.x] = expert_weights[threadIdx.x];
    }
    __syncthreads();

    float total[T_COLS];
    #pragma unroll
    for (int t = 0; t < T_COLS; ++t) total[t] = 0.0f;

    for (int s = 0; s < total_slots; ++s) {
        const int exp_id = s_ids[s];
        if (exp_id < 0) continue;
        // Skip if already processed by an earlier slot!
        bool seen = false;
        for (int p = 0; p < s; ++p) {
            if (s_ids[p] == exp_id) { seen = true; break; }
        }
        if (seen) continue;

        const BlockQ4_K * wr = W_down + (size_t)exp_id * exp_stride + (size_t)row * nb_k;

        for (int b = 0; b < nb_k; ++b) {
            const BlockQ4_K & blk = wr[b];
            const uint32_t dd = load_u32_aligned(&blk.d);
            const float d    = fp16_to_f32((uint16_t)(dd & 0xFFFFu));
            const float dmin = fp16_to_f32((uint16_t)(dd >> 16));
            uint32_t sc0, m0, sc1, m1;
            unpack_k4_scales_pair(blk.scales, pair, sc0, m0, sc1, m1);
            const float ds0 = d * (float)sc0, ds1 = d * (float)sc1;
            const float dm0 = dmin * (float)m0, dm1 = dmin * (float)m1;
            const uint32_t ql4 = load_u32_aligned(blk.qs + pair * 32 + q * 4);
            const int w0 = (int)(ql4 & 0x0F0F0F0Fu);
            const int w1 = (int)((ql4 >> 4) & 0x0F0F0F0Fu);

            // Dot this unpacked block against every matching (tok, slot) sharing exp_id!
            for (int m = s; m < total_slots; ++m) {
                if (s_ids[m] == exp_id) {
                    const int tok = m / n_used;
                    const BlockQ8_1 * xb = act_q8 + (size_t)m * nb_q8 + b * 8;
                    const BlockQ8_1 & x0 = xb[sb0];
                    const BlockQ8_1 & x1 = xb[sb1];
                    const uint32_t xds0 = load_u32_aligned(&x0.d);
                    const uint32_t xds1 = load_u32_aligned(&x1.d);
                    float sum = (ds0 * fp16_to_f32((uint16_t)(xds0 & 0xFFFFu))) * (float)sdot4(w0, load_i32_aligned(x0.qs + q * 4), 0)
                              + (ds1 * fp16_to_f32((uint16_t)(xds1 & 0xFFFFu))) * (float)sdot4(w1, load_i32_aligned(x1.qs + q * 4), 0);
                    if (q == 0) {
                        sum -= dm0 * fp16_to_f32((uint16_t)(xds0 >> 16))
                             + dm1 * fp16_to_f32((uint16_t)(xds1 >> 16));
                    }
                    total[tok] += s_ews[m] * sum;
                }
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < T_COLS; ++t) {
        const float s = warp_sum32(total[t]);
        if (lane == 0) {
            const float sh = shared_out ? shared_out[(size_t)t * M + row] : 0.0f;
            out[(size_t)t * M + row] = s + sh;
        }
    }
}

// Ultra-fast 16-lanes/superblock Q4_K dot for K == 512 (2 superblocks in parallel, ZERO loop, 2x chained sdot4!)
__device__ __forceinline__ float dot_q4_k_512_lane(
    const BlockQ4_K * wr, const BlockQ8_1 * xt, int lane)
{
    const int b_half = lane >> 4;          // 0 or 1
    const int pair   = (lane >> 2) & 3;    // 0..3
    const int q4     = lane & 3;           // 0..3 -> 8 bytes (uint2)
    const int sb0    = b_half * 8 + pair * 2;
    const int sb1    = sb0 + 1;

    const BlockQ4_K & blk = wr[b_half];
    const uint32_t dd = load_u32_aligned(&blk.d);
    const float d     = fp16_to_f32((uint16_t)(dd & 0xFFFFu));
    const float dmin  = fp16_to_f32((uint16_t)(dd >> 16));
    uint32_t sc0, m0, sc1, m1;
    unpack_k4_scales_pair(blk.scales, pair, sc0, m0, sc1, m1);

    const uint2 ql = *reinterpret_cast<const uint2 *>(blk.qs + pair * 32 + q4 * 8);
    const int w0_lo = (int)(ql.x & 0x0F0F0F0Fu);
    const int w0_hi = (int)(ql.y & 0x0F0F0F0Fu);
    const int w1_lo = (int)((ql.x >> 4) & 0x0F0F0F0Fu);
    const int w1_hi = (int)((ql.y >> 4) & 0x0F0F0F0Fu);

    const BlockQ8_1 & x0 = xt[sb0];
    const BlockQ8_1 & x1 = xt[sb1];
    const uint32_t xds0 = load_u32_aligned(&x0.d);
    const uint32_t xds1 = load_u32_aligned(&x1.d);
    const int xv0_lo = load_i32_aligned(x0.qs + q4 * 8 + 0);
    const int xv0_hi = load_i32_aligned(x0.qs + q4 * 8 + 4);
    const int xv1_lo = load_i32_aligned(x1.qs + q4 * 8 + 0);
    const int xv1_hi = load_i32_aligned(x1.qs + q4 * 8 + 4);

    const int p0 = sdot4(w0_hi, xv0_hi, sdot4(w0_lo, xv0_lo, 0));
    const int p1 = sdot4(w1_hi, xv1_hi, sdot4(w1_lo, xv1_lo, 0));
    float sum = (d * (float)sc0 * fp16_to_f32((uint16_t)(xds0 & 0xFFFFu))) * (float)p0
              + (d * (float)sc1 * fp16_to_f32((uint16_t)(xds1 & 0xFFFFu))) * (float)p1;
    if (q4 == 0) {
        sum -= dmin * ((float)m0 * fp16_to_f32((uint16_t)(xds0 >> 16))
                     + (float)m1 * fp16_to_f32((uint16_t)(xds1 >> 16)));
    }
    return sum;
}

// Ultra-fast 16-lane zero-loop DEDUPLICATED Q4_K Down+Reduce for RESIDENT layers (K == 512, T = 2..8):
//   1-warp parallel dedup builds compact (s_uexp, s_umask) in LDS; 8 waves/WG read each unique expert ONCE!
template <int T_COLS>
__global__ __launch_bounds__(256)
void kernel_moe_q4_k_down_reduce_dedup512(
    const BlockQ4_K * __restrict__ W_down,
    const BlockQ8_1 * __restrict__ act_q8,
    const int32_t * __restrict__ expert_ids,
    const float * __restrict__ expert_weights,
    const float * __restrict__ shared_out,
    float * __restrict__ out,
    int M, int n_used)
{
    const int tid     = threadIdx.x;
    const int wave_id = tid >> 5; // 0..7
    const int lane    = tid & 31;
    const int row     = blockIdx.x * 8 + wave_id;

    const int total_slots = T_COLS * n_used;
    __shared__ int32_t  s_ids[64];
    __shared__ float    s_ews[64];
    __shared__ int32_t  s_uexp[64];
    __shared__ uint64_t s_umask[64];
    __shared__ int32_t  s_n_uniq;

    if (tid < total_slots) {
        s_ids[tid] = expert_ids[tid];
        s_ews[tid] = expert_weights[tid];
    }
    __syncthreads();

    if constexpr (T_COLS <= 4) {
        // 1-warp parallel dedup (<= 32 slots, ~20 cycles, ZERO serial loop!)
        if (wave_id == 0) {
            const int my_exp = (lane < total_slots) ? s_ids[lane] : -1;
            uint32_t mm = 0;
            if (my_exp >= 0) {
                for (int j = 0; j < total_slots; ++j) {
                    if (s_ids[j] == my_exp) mm |= (1u << j);
                }
            }
            const bool is_first = (my_exp >= 0) && ((mm & ((1u << lane) - 1u)) == 0);
            const uint32_t fmask = (uint32_t)__ballot(is_first);
            if (is_first) {
                const int uidx = __popc(fmask & ((1u << lane) - 1u));
                s_uexp[uidx]  = my_exp;
                s_umask[uidx] = (uint64_t)mm;
            }
            if (lane == 0) s_n_uniq = __popc(fmask);
        }
    } else {
        if (tid == 0) {
            int nu = 0;
            for (int s = 0; s < total_slots; ++s) {
                const int e = s_ids[s];
                if (e < 0) continue;
                bool seen = false;
                for (int p = 0; p < s; ++p) {
                    if (s_ids[p] == e) { seen = true; break; }
                }
                if (seen) continue;
                uint64_t mm = 0;
                for (int m = s; m < total_slots; ++m) {
                    if (s_ids[m] == e) mm |= (1ull << m);
                }
                s_uexp[nu]  = e;
                s_umask[nu] = mm;
                nu++;
            }
            s_n_uniq = nu;
        }
    }
    __syncthreads();

    if (row >= M) return;

    const int n_uniq = s_n_uniq;
    const size_t exp_stride = (size_t)M * 2;
    const int b_half = lane >> 4;        // 0 or 1
    const int pair   = (lane >> 2) & 3;  // 0..3
    const int q4     = lane & 3;         // 0..3 -> 8 bytes (uint2)
    const int sb0    = b_half * 8 + pair * 2;
    const int sb1    = sb0 + 1;

    float total[T_COLS];
    #pragma unroll
    for (int t = 0; t < T_COLS; ++t) total[t] = 0.0f;

    for (int u = 0; u < n_uniq; ++u) {
        const int exp_id = s_uexp[u];
        const BlockQ4_K & blk = W_down[(size_t)exp_id * exp_stride + (size_t)row * 2 + b_half];
        const uint32_t dd = load_u32_aligned(&blk.d);
        const float d     = fp16_to_f32((uint16_t)(dd & 0xFFFFu));
        const float dmin  = fp16_to_f32((uint16_t)(dd >> 16));
        uint32_t sc0, m0, sc1, m1;
        unpack_k4_scales_pair(blk.scales, pair, sc0, m0, sc1, m1);
        const float ds0 = d * (float)sc0, ds1 = d * (float)sc1;
        const float dm0 = dmin * (float)m0, dm1 = dmin * (float)m1;

        const uint2 ql = *reinterpret_cast<const uint2 *>(blk.qs + pair * 32 + q4 * 8);
        const int w0_lo = (int)(ql.x & 0x0F0F0F0Fu);
        const int w0_hi = (int)(ql.y & 0x0F0F0F0Fu);
        const int w1_lo = (int)((ql.x >> 4) & 0x0F0F0F0Fu);
        const int w1_hi = (int)((ql.y >> 4) & 0x0F0F0F0Fu);

        uint64_t mask = s_umask[u];
        while (mask) {
            const int m = __ffsll((long long)mask) - 1;
            mask &= (mask - 1ull);
            const int tok = (n_used == 8) ? (m >> 3) : (m / n_used);
            const BlockQ8_1 * xt = act_q8 + (size_t)m * 16;
            const BlockQ8_1 & x0 = xt[sb0];
            const BlockQ8_1 & x1 = xt[sb1];
            const uint32_t xds0 = load_u32_aligned(&x0.d);
            const uint32_t xds1 = load_u32_aligned(&x1.d);
            const int xv0_lo = load_i32_aligned(x0.qs + q4 * 8 + 0);
            const int xv0_hi = load_i32_aligned(x0.qs + q4 * 8 + 4);
            const int xv1_lo = load_i32_aligned(x1.qs + q4 * 8 + 0);
            const int xv1_hi = load_i32_aligned(x1.qs + q4 * 8 + 4);

            const int p0 = sdot4(w0_hi, xv0_hi, sdot4(w0_lo, xv0_lo, 0));
            const int p1 = sdot4(w1_hi, xv1_hi, sdot4(w1_lo, xv1_lo, 0));
            float sum = (ds0 * fp16_to_f32((uint16_t)(xds0 & 0xFFFFu))) * (float)p0
                      + (ds1 * fp16_to_f32((uint16_t)(xds1 & 0xFFFFu))) * (float)p1;
            if (q4 == 0) {
                sum -= dm0 * fp16_to_f32((uint16_t)(xds0 >> 16))
                     + dm1 * fp16_to_f32((uint16_t)(xds1 >> 16));
            }
            const float val = s_ews[m] * sum;
            if constexpr (T_COLS == 2) {
                if (tok == 0) total[0] += val; else total[1] += val;
            } else if constexpr (T_COLS == 3) {
                if (tok == 0) total[0] += val; else if (tok == 1) total[1] += val; else total[2] += val;
            } else if constexpr (T_COLS == 4) {
                if (tok == 0) total[0] += val; else if (tok == 1) total[1] += val;
                else if (tok == 2) total[2] += val; else total[3] += val;
            } else {
                total[tok] += val;
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < T_COLS; ++t) {
        const float s = warp_sum32(total[t]);
        if (lane == 0) {
            const float sh = shared_out ? shared_out[(size_t)t * M + row] : 0.0f;
            out[(size_t)t * M + row] = s + sh;
        }
    }
}

__global__ __launch_bounds__(128)
void kernel_moe_q4_k_down_reduce(
    const BlockQ4_K * __restrict__ W_down,
    const BlockQ8_1 * __restrict__ act_q8,
    const int32_t * __restrict__ expert_ids,
    const float * __restrict__ expert_weights,
    const float * __restrict__ shared_out,
    float * __restrict__ out,
    int M, int K, int n_used)
{
    const int tok     = blockIdx.y;
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 4 + wave_id;
    if (row >= M) return;

    const int nb_k  = K >> 8; // 2 for K=512
    const int nb_q8 = K >> 5; // 16 for K=512
    const size_t exp_stride = (size_t)M * nb_k;

    float total = 0.0f;
    for (int e = 0; e < n_used; ++e) {
        const int slot = tok * n_used + e;
        const int exp_id = expert_ids[slot];
        if (exp_id < 0) continue;
        const float ew = expert_weights[slot];
        const BlockQ4_K * wr = W_down + (size_t)exp_id * exp_stride + (size_t)row * nb_k;
        const BlockQ8_1 * xt = act_q8 + (size_t)slot * nb_q8;

        if (nb_k == 2) {
            total += ew * dot_q4_k_512_lane(wr, xt, lane);
        } else {
            float acc = 0.0f;
            for (int b = 0; b < nb_k; ++b) {
                acc += dot_q4_k_block_lane(wr[b], xt + b * 8, lane);
            }
            total += ew * acc;
        }
    }

    const float s = warp_sum32(total);
    if (lane == 0) {
        const float sh = shared_out ? shared_out[(size_t)tok * M + row] : 0.0f;
        out[(size_t)tok * M + row] = s + sh;
    }
}

__global__ __launch_bounds__(128)
void kernel_moe_q5_k_down_reduce(
    const BlockQ5_K * __restrict__ W_down,
    const BlockQ8_1 * __restrict__ act_q8,
    const int32_t * __restrict__ expert_ids,
    const float * __restrict__ expert_weights,
    const float * __restrict__ shared_out,
    float * __restrict__ out,
    int M, int K, int n_used)
{
    const int tok     = blockIdx.y;
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 4 + wave_id;
    if (row >= M) return;

    const int nb_k  = K >> 8;
    const int nb_q8 = K >> 5;
    const size_t exp_stride = (size_t)M * nb_k;

    float total = 0.0f;
    for (int e = 0; e < n_used; ++e) {
        const int slot = tok * n_used + e;
        const int exp_id = expert_ids[slot];
        if (exp_id < 0) continue;
        const float ew = expert_weights[slot];
        const BlockQ5_K * wr = W_down + (size_t)exp_id * exp_stride + (size_t)row * nb_k;
        const BlockQ8_1 * xt = act_q8 + (size_t)slot * nb_q8;

        float acc = 0.0f;
        for (int b = 0; b < nb_k; ++b) {
            acc += dot_q5_k_block_lane(wr[b], xt + b * 8, lane);
        }
        total += ew * acc;
    }

    const float s = warp_sum32(total);
    if (lane == 0) {
        const float sh = shared_out ? shared_out[(size_t)tok * M + row] : 0.0f;
        out[(size_t)tok * M + row] = s + sh;
    }
}

__global__ __launch_bounds__(128)
void kernel_moe_q4_0_down_reduce(
    const BlockQ4_0 * __restrict__ W_down,
    const BlockQ8_1 * __restrict__ act_q8,
    const int32_t * __restrict__ expert_ids,
    const float * __restrict__ expert_weights,
    const float * __restrict__ shared_out,
    float * __restrict__ out,
    int M, int K, int n_used)
{
    const int tok     = blockIdx.y;
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 4 + wave_id;
    if (row >= M) return;

    const int nb = K >> 5; // 16 for K=512
    const size_t exp_stride = (size_t)M * nb;
    const int b_off = lane >> 1;    // 0..15 (ALL 16 blocks in parallel for K=512 -> ZERO loop!)
    const int q8    = lane & 1;     // 0 or 1 -> 8 bytes (2x u32 = 16 nibbles)
    const float q0_m = (q8 == 0) ? 8.0f : 0.0f;

    float total = 0.0f;
    for (int e = 0; e < n_used; ++e) {
        const int slot = tok * n_used + e;
        const int exp_id = expert_ids[slot];
        if (exp_id < 0) continue;
        const float ew = expert_weights[slot];
        const BlockQ4_0 * wr = W_down + (size_t)exp_id * exp_stride + (size_t)row * nb;
        const BlockQ8_1 * xt = act_q8 + (size_t)slot * nb;

        float acc = 0.0f;
        for (int b = b_off; b < nb; b += 16) {
            const BlockQ4_0 & blk = wr[b];
            const float dw = fp16_to_f32(load_u16_unaligned(&blk.d));
            const uint32_t q_a = load_u32_unaligned(blk.qs + q8 * 8 + 0);
            const uint32_t q_b = load_u32_unaligned(blk.qs + q8 * 8 + 4);

            const BlockQ8_1 & xb = xt[b];
            const uint32_t xds = load_u32_aligned(&xb.d);
            const float dx = fp16_to_f32((uint16_t)(xds & 0xFFFFu));
            const float xs = fp16_to_f32((uint16_t)(xds >> 16)) * q0_m;

            const int x_lo0 = load_i32_aligned(xb.qs + q8 * 8 + 0);
            const int x_lo1 = load_i32_aligned(xb.qs + q8 * 8 + 4);
            const int x_hi0 = load_i32_aligned(xb.qs + 16 + q8 * 8 + 0);
            const int x_hi1 = load_i32_aligned(xb.qs + 16 + q8 * 8 + 4);

            int p = sdot4((int)(q_a & 0x0F0F0F0Fu), x_lo0, 0);
            p = sdot4((int)((q_a >> 4) & 0x0F0F0F0Fu), x_hi0, p);
            p = sdot4((int)(q_b & 0x0F0F0F0Fu), x_lo1, p);
            p = sdot4((int)((q_b >> 4) & 0x0F0F0F0Fu), x_hi1, p);
            acc += dw * (dx * (float)p - xs);
        }
        total += ew * acc;
    }

    const float s = warp_sum32(total);
    if (lane == 0) {
        const float sh = shared_out ? shared_out[(size_t)tok * M + row] : 0.0f;
        out[(size_t)tok * M + row] = s + sh;
    }
}

// Pointer-table Expert-Deduplicated Gate+Up+SwiGLU for cached MoE layers (T=2..4)!
template <int MAX_T>
__global__ __launch_bounds__(256)
void kernel_moe_iq4_xs_swiglu_q8_ptrs_dedup(
    const BlockIQ4_XS * const * __restrict__ gate_ptrs,
    const BlockIQ4_XS * const * __restrict__ up_ptrs,
    const BlockQ8_1 * __restrict__ X,
    BlockQ8_1 * __restrict__ act_q8_out,
    int M, int K, int n_used, int T)
{
    __shared__ int8_t  s_lut[16];
    __shared__ float   s_out[MAX_T][32];
    __shared__ int32_t s_match_slots[MAX_T];
    __shared__ int32_t s_match_toks[MAX_T];
    __shared__ int32_t s_n_match;

    const int my_slot = blockIdx.y;
    const int total_slots = T * n_used;
    const BlockIQ4_XS * wg_exp = gate_ptrs[my_slot];
    const BlockIQ4_XS * wu_exp = up_ptrs[my_slot];

    if (threadIdx.x < 16) s_lut[threadIdx.x] = c_iq4nl[threadIdx.x];

    if (threadIdx.x == 0) {
        int nm = 0;
        if (wg_exp && wu_exp) {
            bool is_first = true;
            for (int s = 0; s < my_slot; ++s) {
                if (gate_ptrs[s] == wg_exp) { is_first = false; break; }
            }
            if (is_first) {
                for (int s = my_slot; s < total_slots && nm < MAX_T; ++s) {
                    if (gate_ptrs[s] == wg_exp) {
                        s_match_slots[nm] = s;
                        s_match_toks[nm]  = s / n_used;
                        nm++;
                    }
                }
            }
        }
        s_n_match = nm;
    }
    __syncthreads();

    const int out_blk = blockIdx.x;
    const int nb_out  = M >> 5;
    if (!wg_exp || !wu_exp) {
        if (threadIdx.x < 32) {
            BlockQ8_1 * dst = act_q8_out + (size_t)my_slot * nb_out + out_blk;
            dst->qs[threadIdx.x] = 0;
            if (threadIdx.x == 0) { dst->d = 0; dst->s = 0; }
        }
        return;
    }
    const int n_match = s_n_match;
    if (n_match == 0) return;

    const int nb_k  = K >> 8;
    const int nb_q8 = K >> 5;
    const int wave_id  = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int row_base = out_blk * 32;
    const int sb       = lane >> 2;
    const int q        = (lane & 3) * 4;

    #pragma unroll
    for (int r_it = 0; r_it < 4; ++r_it) {
        const int r_loc = r_it * 8 + wave_id;
        const int row   = row_base + r_loc;
        const BlockIQ4_XS * wg = wg_exp + (size_t)row * nb_k;
        const BlockIQ4_XS * wu = wu_exp + (size_t)row * nb_k;

        float ag[MAX_T], au[MAX_T];
        #pragma unroll
        for (int m = 0; m < MAX_T; ++m) { ag[m] = 0.0f; au[m] = 0.0f; }

        for (int b = 0; b < nb_k; ++b) {
            const BlockIQ4_XS & bg = wg[b];
            const uint32_t dshg = load_u32_aligned(&bg.d);
            const uint32_t slg  = load_u32_aligned(bg.scales_l);
            const int lsg = (int)(((slg >> (4 * sb)) & 0xFu) | ((((dshg >> 16) >> (2 * sb)) & 3u) << 4));
            const float dlg = fp16_to_f32((uint16_t)(dshg & 0xFFFFu)) * (float)(lsg - 32);
            const uint32_t qg = load_u32_aligned(bg.qs + sb * 16 + q);
            const int g0 = (int)((uint8_t)s_lut[qg & 0xFu]
                         | ((uint32_t)(uint8_t)s_lut[(qg >> 8)  & 0xFu] << 8)
                         | ((uint32_t)(uint8_t)s_lut[(qg >> 16) & 0xFu] << 16)
                         | ((uint32_t)(uint8_t)s_lut[(qg >> 24) & 0xFu] << 24));
            const int g1 = (int)((uint8_t)s_lut[(qg >> 4)  & 0xFu]
                         | ((uint32_t)(uint8_t)s_lut[(qg >> 12) & 0xFu] << 8)
                         | ((uint32_t)(uint8_t)s_lut[(qg >> 20) & 0xFu] << 16)
                         | ((uint32_t)(uint8_t)s_lut[(qg >> 28) & 0xFu] << 24));

            const BlockIQ4_XS & bu = wu[b];
            const uint32_t dshu = load_u32_aligned(&bu.d);
            const uint32_t slu  = load_u32_aligned(bu.scales_l);
            const int lsu = (int)(((slu >> (4 * sb)) & 0xFu) | ((((dshu >> 16) >> (2 * sb)) & 3u) << 4));
            const float dlu = fp16_to_f32((uint16_t)(dshu & 0xFFFFu)) * (float)(lsu - 32);
            const uint32_t qu = load_u32_aligned(bu.qs + sb * 16 + q);
            const int u0 = (int)((uint8_t)s_lut[qu & 0xFu]
                         | ((uint32_t)(uint8_t)s_lut[(qu >> 8)  & 0xFu] << 8)
                         | ((uint32_t)(uint8_t)s_lut[(qu >> 16) & 0xFu] << 16)
                         | ((uint32_t)(uint8_t)s_lut[(qu >> 24) & 0xFu] << 24));
            const int u1 = (int)((uint8_t)s_lut[(qu >> 4)  & 0xFu]
                         | ((uint32_t)(uint8_t)s_lut[(qu >> 12) & 0xFu] << 8)
                         | ((uint32_t)(uint8_t)s_lut[(qu >> 20) & 0xFu] << 16)
                         | ((uint32_t)(uint8_t)s_lut[(qu >> 28) & 0xFu] << 24));

            for (int m = 0; m < n_match; ++m) {
                const BlockQ8_1 & xb = X[(size_t)s_match_toks[m] * nb_q8 + b * 8 + sb];
                const float dx = fp16_to_f32(xb.d);
                const int x0 = load_i32_aligned(xb.qs + q);
                const int x1 = load_i32_aligned(xb.qs + q + 16);
                ag[m] += (dlg * dx) * (float)sdot4(g1, x1, sdot4(g0, x0, 0));
                au[m] += (dlu * dx) * (float)sdot4(u1, x1, sdot4(u0, x0, 0));
            }
        }

        for (int m = 0; m < n_match; ++m) {
            const float sg = warp_sum32(ag[m]);
            const float su = warp_sum32(au[m]);
            if (lane == 0) s_out[m][r_loc] = silu_f32(sg) * su;
        }
    }
    __syncthreads();

    if (wave_id < n_match) {
        wave32_store_q8_1(s_out[wave_id][lane], act_q8_out + (size_t)s_match_slots[wave_id] * nb_out + out_blk, lane);
    }
}

// ============================================================================
// VRAM-Table-Indexed MoE Kernels (Single-Graph VRAM-Cache + Non-Coherent Zero-Copy!)
//   slab_table[exp_id] lives in 80 KiB VRAM (100% L1/L2 hit) and points to EITHER
//   a VRAM cache slot OR an immutable Non-Coherent Zero-Copy host slab!
// ============================================================================
__global__ __launch_bounds__(256)
void kernel_moe_iq4_xs_swiglu_q8_table_t1(
    const uint8_t * const * __restrict__ slab_table,
    size_t up_off_bytes,
    const BlockQ8_1 * __restrict__ X,
    const int32_t * __restrict__ expert_ids,
    BlockQ8_1 * __restrict__ act_q8_out,
    int M, int K, int n_used)
{
    __shared__ int   s_xq0[64][4];
    __shared__ int   s_xq1[64][4];
    __shared__ float s_xd[64];
    __shared__ float s_out[32];

    const int tid         = threadIdx.x;
    const int slot_global = blockIdx.y;
    const int tok         = slot_global / n_used;
    const int exp_id      = expert_ids[slot_global];
    const int out_blk     = blockIdx.x;
    const int nb_out      = M >> 5;

    if (exp_id < 0) {
        if (tid < 32) {
            BlockQ8_1 * dst = act_q8_out + (size_t)slot_global * nb_out + out_blk;
            dst->qs[tid] = 0;
            if (tid == 0) { dst->d = 0; dst->s = 0; }
        }
        return;
    }

    const uint8_t * base = slab_table[exp_id];
    const BlockIQ4_XS * wg_exp = reinterpret_cast<const BlockIQ4_XS *>(base);
    const BlockIQ4_XS * wu_exp = reinterpret_cast<const BlockIQ4_XS *>(base + up_off_bytes);

    const int nb_k     = K >> 8;
    const int nb_q8    = K >> 5;
    const int wave_id  = tid >> 5; // 0..7
    const int lane     = tid & 31;
    const int row_base = out_blk * 32;
    const int sb       = lane >> 2;
    const int q4       = lane & 3;
    const int q        = q4 * 4;
    const BlockQ8_1 * xt = X + (size_t)tok * nb_q8;

    if (K == 2048) {
        const int l_blk = tid >> 2;
        const int l_q4  = tid & 3;
        const BlockQ8_1 & xbl = xt[l_blk];
        s_xq0[l_blk][l_q4] = load_i32_aligned(xbl.qs + l_q4 * 4);
        s_xq1[l_blk][l_q4] = load_i32_aligned(xbl.qs + l_q4 * 4 + 16);
        if (l_q4 == 0) s_xd[l_blk] = fp16_to_f32(xbl.d);
        __syncthreads();

        #pragma unroll 1
        for (int r_it = 0; r_it < 4; ++r_it) {
            const int r_loc = r_it * 8 + wave_id;
            const int row   = row_base + r_loc;
            const BlockIQ4_XS * wg = wg_exp + (size_t)row * 8;
            const BlockIQ4_XS * wu = wu_exp + (size_t)row * 8;
            float ag = 0.0f, au = 0.0f;

            #pragma unroll 2
            for (int b = 0; b < 8; ++b) {
                const int blk_idx = b * 8 + sb;
                const int x0 = s_xq0[blk_idx][q4];
                const int x1 = s_xq1[blk_idx][q4];
                const float dx = s_xd[blk_idx];

                const BlockIQ4_XS & bg = wg[b];
                const uint32_t dshg = load_u32_aligned(&bg.d);
                const uint32_t slg  = load_u32_aligned(bg.scales_l);
                const int lsg = (int)(((slg >> (4 * sb)) & 0xFu) | ((((dshg >> 16) >> (2 * sb)) & 3u) << 4));
                const float dlg = fp16_to_f32((uint16_t)(dshg & 0xFFFFu)) * (float)(lsg - 32);
                int g0, g1; decode_iq4nl_u32(load_u32_aligned(bg.qs + sb * 16 + q), g0, g1);
                ag += (dlg * dx) * (float)sdot4(g1, x1, sdot4(g0, x0, 0));

                const BlockIQ4_XS & bu = wu[b];
                const uint32_t dshu = load_u32_aligned(&bu.d);
                const uint32_t slu  = load_u32_aligned(bu.scales_l);
                const int lsu = (int)(((slu >> (4 * sb)) & 0xFu) | ((((dshu >> 16) >> (2 * sb)) & 3u) << 4));
                const float dlu = fp16_to_f32((uint16_t)(dshu & 0xFFFFu)) * (float)(lsu - 32);
                int u0, u1; decode_iq4nl_u32(load_u32_aligned(bu.qs + sb * 16 + q), u0, u1);
                au += (dlu * dx) * (float)sdot4(u1, x1, sdot4(u0, x0, 0));
            }
            const float sg = warp_sum32(ag);
            const float su = warp_sum32(au);
            if (lane == 0) s_out[r_loc] = silu_f32(sg) * su;
        }
    } else {
        #pragma unroll
        for (int r_it = 0; r_it < 4; ++r_it) {
            const int r_loc = r_it * 8 + wave_id;
            const int row   = row_base + r_loc;
            const BlockIQ4_XS * wg = wg_exp + (size_t)row * nb_k;
            const BlockIQ4_XS * wu = wu_exp + (size_t)row * nb_k;
            float ag = 0.0f, au = 0.0f;

            for (int b = 0; b < nb_k; ++b) {
                const BlockQ8_1 & xb = xt[b * 8 + sb];
                const float dx = fp16_to_f32(xb.d);
                const int x0 = load_i32_aligned(xb.qs + q);
                const int x1 = load_i32_aligned(xb.qs + q + 16);

                const BlockIQ4_XS & bg = wg[b];
                const uint32_t dshg = load_u32_aligned(&bg.d);
                const uint32_t slg  = load_u32_aligned(bg.scales_l);
                const int lsg = (int)(((slg >> (4 * sb)) & 0xFu) | ((((dshg >> 16) >> (2 * sb)) & 3u) << 4));
                const float dlg = fp16_to_f32((uint16_t)(dshg & 0xFFFFu)) * (float)(lsg - 32);
                int g0, g1; decode_iq4nl_u32(load_u32_aligned(bg.qs + sb * 16 + q), g0, g1);
                ag += (dlg * dx) * (float)sdot4(g1, x1, sdot4(g0, x0, 0));

                const BlockIQ4_XS & bu = wu[b];
                const uint32_t dshu = load_u32_aligned(&bu.d);
                const uint32_t slu  = load_u32_aligned(bu.scales_l);
                const int lsu = (int)(((slu >> (4 * sb)) & 0xFu) | ((((dshu >> 16) >> (2 * sb)) & 3u) << 4));
                const float dlu = fp16_to_f32((uint16_t)(dshu & 0xFFFFu)) * (float)(lsu - 32);
                int u0, u1; decode_iq4nl_u32(load_u32_aligned(bu.qs + sb * 16 + q), u0, u1);
                au += (dlu * dx) * (float)sdot4(u1, x1, sdot4(u0, x0, 0));
            }
            const float sg = warp_sum32(ag);
            const float su = warp_sum32(au);
            if (lane == 0) s_out[r_loc] = silu_f32(sg) * su;
        }
    }
    __syncthreads();

    if (wave_id == 0) {
        wave32_store_q8_1(s_out[lane], act_q8_out + (size_t)slot_global * nb_out + out_blk, lane);
    }
}

template <int MAX_T>
__global__ __launch_bounds__(256)
void kernel_moe_iq4_xs_swiglu_q8_table_dedup(
    const uint8_t * const * __restrict__ slab_table,
    size_t up_off_bytes,
    const BlockQ8_1 * __restrict__ X,
    const int32_t * __restrict__ expert_ids,
    BlockQ8_1 * __restrict__ act_q8_out,
    int M, int K, int n_used, int T)
{
    __shared__ int     s_xq0[3][64][4];
    __shared__ int     s_xq1[3][64][4];
    __shared__ float   s_xd[3][64];
    __shared__ float   s_out[MAX_T][32];
    __shared__ int32_t s_match_slots[MAX_T];
    __shared__ int32_t s_match_toks[MAX_T];
    __shared__ int32_t s_n_match;

    const int tid         = threadIdx.x;
    const int my_slot     = blockIdx.y;
    const int total_slots = T * n_used;
    const int my_exp      = expert_ids[my_slot];

    if (tid == 0) {
        int nm = 0;
        if (my_exp >= 0) {
            bool is_first = true;
            for (int s = 0; s < my_slot; ++s) {
                if (expert_ids[s] == my_exp) { is_first = false; break; }
            }
            if (is_first) {
                for (int s = my_slot; s < total_slots && nm < MAX_T; ++s) {
                    if (expert_ids[s] == my_exp) {
                        s_match_slots[nm] = s;
                        s_match_toks[nm]  = s / n_used;
                        nm++;
                    }
                }
            }
        }
        s_n_match = nm;
    }
    __syncthreads();

    const int out_blk = blockIdx.x;
    const int nb_out  = M >> 5;
    if (my_exp < 0) {
        if (tid < 32) {
            BlockQ8_1 * dst = act_q8_out + (size_t)my_slot * nb_out + out_blk;
            dst->qs[tid] = 0;
            if (tid == 0) { dst->d = 0; dst->s = 0; }
        }
        return;
    }
    const int n_match = s_n_match;
    if (n_match == 0) return;

    const uint8_t * base = slab_table[my_exp];
    const BlockIQ4_XS * wg_exp = reinterpret_cast<const BlockIQ4_XS *>(base);
    const BlockIQ4_XS * wu_exp = reinterpret_cast<const BlockIQ4_XS *>(base + up_off_bytes);

    const int nb_k     = K >> 8;
    const int nb_q8    = K >> 5;
    const int wave_id  = tid >> 5;
    const int lane     = tid & 31;
    const int row_base = out_blk * 32;
    const int sb       = lane >> 2;
    const int q4       = lane & 3;
    const int q        = q4 * 4;

    if (K == 2048 && n_match <= 3) {
        const int l_blk = tid >> 2;
        const int l_q4  = tid & 3;
        for (int m = 0; m < n_match; ++m) {
            const BlockQ8_1 & xbl = X[(size_t)s_match_toks[m] * 64 + l_blk];
            s_xq0[m][l_blk][l_q4] = load_i32_aligned(xbl.qs + l_q4 * 4);
            s_xq1[m][l_blk][l_q4] = load_i32_aligned(xbl.qs + l_q4 * 4 + 16);
            if (l_q4 == 0) s_xd[m][l_blk] = fp16_to_f32(xbl.d);
        }
        __syncthreads();

        if (n_match == 1) {
            #pragma unroll 1
            for (int r_it = 0; r_it < 4; ++r_it) {
                const int r_loc = r_it * 8 + wave_id;
                const int row   = row_base + r_loc;
                const BlockIQ4_XS * wg = wg_exp + (size_t)row * 8;
                const BlockIQ4_XS * wu = wu_exp + (size_t)row * 8;
                float ag0 = 0.0f, au0 = 0.0f;
                #pragma unroll 2
                for (int b = 0; b < 8; ++b) {
                    const int blk_idx = b * 8 + sb;
                    const int x0 = s_xq0[0][blk_idx][q4], x1 = s_xq1[0][blk_idx][q4];
                    const float dx = s_xd[0][blk_idx];
                    const BlockIQ4_XS & bg = wg[b];
                    const uint32_t dshg = load_u32_aligned(&bg.d);
                    const uint32_t slg  = load_u32_aligned(bg.scales_l);
                    const int lsg = (int)(((slg >> (4 * sb)) & 0xFu) | ((((dshg >> 16) >> (2 * sb)) & 3u) << 4));
                    const float dlg = fp16_to_f32((uint16_t)(dshg & 0xFFFFu)) * (float)(lsg - 32);
                    int g0, g1; decode_iq4nl_u32(load_u32_aligned(bg.qs + sb * 16 + q), g0, g1);
                    ag0 += (dlg * dx) * (float)sdot4(g1, x1, sdot4(g0, x0, 0));

                    const BlockIQ4_XS & bu = wu[b];
                    const uint32_t dshu = load_u32_aligned(&bu.d);
                    const uint32_t slu  = load_u32_aligned(bu.scales_l);
                    const int lsu = (int)(((slu >> (4 * sb)) & 0xFu) | ((((dshu >> 16) >> (2 * sb)) & 3u) << 4));
                    const float dlu = fp16_to_f32((uint16_t)(dshu & 0xFFFFu)) * (float)(lsu - 32);
                    int u0, u1; decode_iq4nl_u32(load_u32_aligned(bu.qs + sb * 16 + q), u0, u1);
                    au0 += (dlu * dx) * (float)sdot4(u1, x1, sdot4(u0, x0, 0));
                }
                const float sg = warp_sum32(ag0), su = warp_sum32(au0);
                if (lane == 0) s_out[0][r_loc] = silu_f32(sg) * su;
            }
        } else if (n_match == 2) {
            #pragma unroll 1
            for (int r_it = 0; r_it < 4; ++r_it) {
                const int r_loc = r_it * 8 + wave_id;
                const int row   = row_base + r_loc;
                const BlockIQ4_XS * wg = wg_exp + (size_t)row * 8;
                const BlockIQ4_XS * wu = wu_exp + (size_t)row * 8;
                float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
                #pragma unroll 2
                for (int b = 0; b < 8; ++b) {
                    const int blk_idx = b * 8 + sb;
                    const BlockIQ4_XS & bg = wg[b];
                    const uint32_t dshg = load_u32_aligned(&bg.d);
                    const uint32_t slg  = load_u32_aligned(bg.scales_l);
                    const int lsg = (int)(((slg >> (4 * sb)) & 0xFu) | ((((dshg >> 16) >> (2 * sb)) & 3u) << 4));
                    const float dlg = fp16_to_f32((uint16_t)(dshg & 0xFFFFu)) * (float)(lsg - 32);
                    int g0, g1; decode_iq4nl_u32(load_u32_aligned(bg.qs + sb * 16 + q), g0, g1);

                    const BlockIQ4_XS & bu = wu[b];
                    const uint32_t dshu = load_u32_aligned(&bu.d);
                    const uint32_t slu  = load_u32_aligned(bu.scales_l);
                    const int lsu = (int)(((slu >> (4 * sb)) & 0xFu) | ((((dshu >> 16) >> (2 * sb)) & 3u) << 4));
                    const float dlu = fp16_to_f32((uint16_t)(dshu & 0xFFFFu)) * (float)(lsu - 32);
                    int u0, u1; decode_iq4nl_u32(load_u32_aligned(bu.qs + sb * 16 + q), u0, u1);

                    { const int x0 = s_xq0[0][blk_idx][q4], x1 = s_xq1[0][blk_idx][q4]; const float dx = s_xd[0][blk_idx];
                      ag0 += (dlg * dx) * (float)sdot4(g1, x1, sdot4(g0, x0, 0));
                      au0 += (dlu * dx) * (float)sdot4(u1, x1, sdot4(u0, x0, 0)); }
                    { const int x0 = s_xq0[1][blk_idx][q4], x1 = s_xq1[1][blk_idx][q4]; const float dx = s_xd[1][blk_idx];
                      ag1 += (dlg * dx) * (float)sdot4(g1, x1, sdot4(g0, x0, 0));
                      au1 += (dlu * dx) * (float)sdot4(u1, x1, sdot4(u0, x0, 0)); }
                }
                const float sg0 = warp_sum32(ag0), su0 = warp_sum32(au0);
                const float sg1 = warp_sum32(ag1), su1 = warp_sum32(au1);
                if (lane == 0) {
                    s_out[0][r_loc] = silu_f32(sg0) * su0;
                    s_out[1][r_loc] = silu_f32(sg1) * su1;
                }
            }
        } else { // n_match == 3
            #pragma unroll 1
            for (int r_it = 0; r_it < 4; ++r_it) {
                const int r_loc = r_it * 8 + wave_id;
                const int row   = row_base + r_loc;
                const BlockIQ4_XS * wg = wg_exp + (size_t)row * 8;
                const BlockIQ4_XS * wu = wu_exp + (size_t)row * 8;
                float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f, ag2 = 0.0f, au2 = 0.0f;
                #pragma unroll 2
                for (int b = 0; b < 8; ++b) {
                    const int blk_idx = b * 8 + sb;
                    const BlockIQ4_XS & bg = wg[b];
                    const uint32_t dshg = load_u32_aligned(&bg.d);
                    const uint32_t slg  = load_u32_aligned(bg.scales_l);
                    const int lsg = (int)(((slg >> (4 * sb)) & 0xFu) | ((((dshg >> 16) >> (2 * sb)) & 3u) << 4));
                    const float dlg = fp16_to_f32((uint16_t)(dshg & 0xFFFFu)) * (float)(lsg - 32);
                    int g0, g1; decode_iq4nl_u32(load_u32_aligned(bg.qs + sb * 16 + q), g0, g1);

                    const BlockIQ4_XS & bu = wu[b];
                    const uint32_t dshu = load_u32_aligned(&bu.d);
                    const uint32_t slu  = load_u32_aligned(bu.scales_l);
                    const int lsu = (int)(((slu >> (4 * sb)) & 0xFu) | ((((dshu >> 16) >> (2 * sb)) & 3u) << 4));
                    const float dlu = fp16_to_f32((uint16_t)(dshu & 0xFFFFu)) * (float)(lsu - 32);
                    int u0, u1; decode_iq4nl_u32(load_u32_aligned(bu.qs + sb * 16 + q), u0, u1);

                    { const int x0 = s_xq0[0][blk_idx][q4], x1 = s_xq1[0][blk_idx][q4]; const float dx = s_xd[0][blk_idx];
                      ag0 += (dlg * dx) * (float)sdot4(g1, x1, sdot4(g0, x0, 0));
                      au0 += (dlu * dx) * (float)sdot4(u1, x1, sdot4(u0, x0, 0)); }
                    { const int x0 = s_xq0[1][blk_idx][q4], x1 = s_xq1[1][blk_idx][q4]; const float dx = s_xd[1][blk_idx];
                      ag1 += (dlg * dx) * (float)sdot4(g1, x1, sdot4(g0, x0, 0));
                      au1 += (dlu * dx) * (float)sdot4(u1, x1, sdot4(u0, x0, 0)); }
                    { const int x0 = s_xq0[2][blk_idx][q4], x1 = s_xq1[2][blk_idx][q4]; const float dx = s_xd[2][blk_idx];
                      ag2 += (dlg * dx) * (float)sdot4(g1, x1, sdot4(g0, x0, 0));
                      au2 += (dlu * dx) * (float)sdot4(u1, x1, sdot4(u0, x0, 0)); }
                }
                const float sg0 = warp_sum32(ag0), su0 = warp_sum32(au0);
                const float sg1 = warp_sum32(ag1), su1 = warp_sum32(au1);
                const float sg2 = warp_sum32(ag2), su2 = warp_sum32(au2);
                if (lane == 0) {
                    s_out[0][r_loc] = silu_f32(sg0) * su0;
                    s_out[1][r_loc] = silu_f32(sg1) * su1;
                    s_out[2][r_loc] = silu_f32(sg2) * su2;
                }
            }
        }
    } else {
        #pragma unroll
        for (int r_it = 0; r_it < 4; ++r_it) {
            const int r_loc = r_it * 8 + wave_id;
            const int row   = row_base + r_loc;
            const BlockIQ4_XS * wg = wg_exp + (size_t)row * nb_k;
            const BlockIQ4_XS * wu = wu_exp + (size_t)row * nb_k;

            float ag[MAX_T], au[MAX_T];
            #pragma unroll
            for (int m = 0; m < MAX_T; ++m) { ag[m] = 0.0f; au[m] = 0.0f; }

            for (int b = 0; b < nb_k; ++b) {
                const BlockIQ4_XS & bg = wg[b];
                const uint32_t dshg = load_u32_aligned(&bg.d);
                const uint32_t slg  = load_u32_aligned(bg.scales_l);
                const int lsg = (int)(((slg >> (4 * sb)) & 0xFu) | ((((dshg >> 16) >> (2 * sb)) & 3u) << 4));
                const float dlg = fp16_to_f32((uint16_t)(dshg & 0xFFFFu)) * (float)(lsg - 32);
                int g0, g1; decode_iq4nl_u32(load_u32_aligned(bg.qs + sb * 16 + q), g0, g1);

                const BlockIQ4_XS & bu = wu[b];
                const uint32_t dshu = load_u32_aligned(&bu.d);
                const uint32_t slu  = load_u32_aligned(bu.scales_l);
                const int lsu = (int)(((slu >> (4 * sb)) & 0xFu) | ((((dshu >> 16) >> (2 * sb)) & 3u) << 4));
                const float dlu = fp16_to_f32((uint16_t)(dshu & 0xFFFFu)) * (float)(lsu - 32);
                int u0, u1; decode_iq4nl_u32(load_u32_aligned(bu.qs + sb * 16 + q), u0, u1);

                for (int m = 0; m < n_match; ++m) {
                    const BlockQ8_1 & xb = X[(size_t)s_match_toks[m] * nb_q8 + b * 8 + sb];
                    const float dx = fp16_to_f32(xb.d);
                    const int x0 = load_i32_aligned(xb.qs + q);
                    const int x1 = load_i32_aligned(xb.qs + q + 16);
                    ag[m] += (dlg * dx) * (float)sdot4(g1, x1, sdot4(g0, x0, 0));
                    au[m] += (dlu * dx) * (float)sdot4(u1, x1, sdot4(u0, x0, 0));
                }
            }

            for (int m = 0; m < n_match; ++m) {
                const float sg = warp_sum32(ag[m]);
                const float su = warp_sum32(au[m]);
                if (lane == 0) s_out[m][r_loc] = silu_f32(sg) * su;
            }
        }
    }
    __syncthreads();

    if (wave_id < n_match) {
        wave32_store_q8_1(s_out[wave_id][lane], act_q8_out + (size_t)s_match_slots[wave_id] * nb_out + out_blk, lane);
    }
}

__global__ __launch_bounds__(128)
void kernel_moe_q4_k_down_reduce_table(
    const uint8_t * const * __restrict__ slab_table,
    size_t down_off_bytes,
    const BlockQ8_1 * __restrict__ act_q8,
    const int32_t * __restrict__ expert_ids,
    const float * __restrict__ expert_weights,
    const float * __restrict__ shared_out,
    float * __restrict__ out,
    int M, int K, int n_used)
{
    const int tok     = blockIdx.y;
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 4 + wave_id;
    if (row >= M) return;

    const int nb_k  = K >> 8;
    const int nb_q8 = K >> 5;
    float total = 0.0f;

    if (K == 512) {
        for (int e = 0; e < n_used; ++e) {
            const int slot = tok * n_used + e;
            const int exp_id = expert_ids[slot];
            if (exp_id < 0) continue;
            const float ew = expert_weights[slot];
            const BlockQ4_K * wr = reinterpret_cast<const BlockQ4_K *>(slab_table[exp_id] + down_off_bytes) + (size_t)row * 2;
            const BlockQ8_1 * xt = act_q8 + (size_t)slot * 16;
            total += ew * dot_q4_k_512_lane(wr, xt, lane);
        }
    } else {
        for (int e = 0; e < n_used; ++e) {
            const int slot = tok * n_used + e;
            const int exp_id = expert_ids[slot];
            if (exp_id < 0) continue;
            const float ew = expert_weights[slot];
            const BlockQ4_K * wr = reinterpret_cast<const BlockQ4_K *>(slab_table[exp_id] + down_off_bytes) + (size_t)row * nb_k;
            const BlockQ8_1 * xt = act_q8 + (size_t)slot * nb_q8;
            float acc = 0.0f;
            for (int b = 0; b < nb_k; ++b) {
                acc += dot_q4_k_block_lane(wr[b], xt + b * 8, lane);
            }
            total += ew * acc;
        }
    }

    const float s = warp_sum32(total);
    if (lane == 0) {
        const float sh = shared_out ? shared_out[(size_t)tok * M + row] : 0.0f;
        out[(size_t)tok * M + row] = s + sh;
    }
}

// Ultra-fast 16-lane zero-loop DEDUPLICATED Q4_K Down+Reduce (K == 512, T = 2..8):
//   1-warp parallel dedup builds compact (s_uexp, s_umask) in LDS; 8 waves/WG read each unique expert ONCE!
template <int T_COLS>
__global__ __launch_bounds__(256)
void kernel_moe_q4_k_down_reduce_table_dedup512(
    const uint8_t * const * __restrict__ slab_table,
    size_t down_off_bytes,
    const BlockQ8_1 * __restrict__ act_q8,
    const int32_t * __restrict__ expert_ids,
    const float * __restrict__ expert_weights,
    const float * __restrict__ shared_out,
    float * __restrict__ out,
    int M, int n_used)
{
    const int tid     = threadIdx.x;
    const int wave_id = tid >> 5; // 0..7
    const int lane    = tid & 31;
    const int row     = blockIdx.x * 8 + wave_id;

    const int total_slots = T_COLS * n_used;
    __shared__ int32_t  s_ids[64];
    __shared__ float    s_ews[64];
    __shared__ int32_t  s_uexp[64];
    __shared__ uint64_t s_umask[64];
    __shared__ int32_t  s_n_uniq;

    if (tid < total_slots) {
        s_ids[tid] = expert_ids[tid];
        s_ews[tid] = expert_weights[tid];
    }
    __syncthreads();

    if constexpr (T_COLS <= 4) {
        if (wave_id == 0) {
            const int my_exp = (lane < total_slots) ? s_ids[lane] : -1;
            uint32_t mm = 0;
            if (my_exp >= 0) {
                for (int j = 0; j < total_slots; ++j) {
                    if (s_ids[j] == my_exp) mm |= (1u << j);
                }
            }
            const bool is_first = (my_exp >= 0) && ((mm & ((1u << lane) - 1u)) == 0);
            const uint32_t fmask = (uint32_t)__ballot(is_first);
            if (is_first) {
                const int uidx = __popc(fmask & ((1u << lane) - 1u));
                s_uexp[uidx]  = my_exp;
                s_umask[uidx] = (uint64_t)mm;
            }
            if (lane == 0) s_n_uniq = __popc(fmask);
        }
    } else {
        if (tid == 0) {
            int nu = 0;
            for (int s = 0; s < total_slots; ++s) {
                const int e = s_ids[s];
                if (e < 0) continue;
                bool seen = false;
                for (int p = 0; p < s; ++p) {
                    if (s_ids[p] == e) { seen = true; break; }
                }
                if (seen) continue;
                uint64_t mm = 0;
                for (int m = s; m < total_slots; ++m) {
                    if (s_ids[m] == e) mm |= (1ull << m);
                }
                s_uexp[nu]  = e;
                s_umask[nu] = mm;
                nu++;
            }
            s_n_uniq = nu;
        }
    }
    __syncthreads();

    if (row >= M) return;

    const int n_uniq = s_n_uniq;
    const int b_half = lane >> 4;
    const int pair   = (lane >> 2) & 3;
    const int q4     = lane & 3;
    const int sb0    = b_half * 8 + pair * 2;
    const int sb1    = sb0 + 1;

    float total[T_COLS];
    #pragma unroll
    for (int t = 0; t < T_COLS; ++t) total[t] = 0.0f;

    for (int u = 0; u < n_uniq; ++u) {
        const int exp_id = s_uexp[u];
        const BlockQ4_K * wr = reinterpret_cast<const BlockQ4_K *>(slab_table[exp_id] + down_off_bytes) + (size_t)row * 2;
        const BlockQ4_K & blk = wr[b_half];
        const uint32_t dd = load_u32_aligned(&blk.d);
        const float d     = fp16_to_f32((uint16_t)(dd & 0xFFFFu));
        const float dmin  = fp16_to_f32((uint16_t)(dd >> 16));
        uint32_t sc0, m0, sc1, m1;
        unpack_k4_scales_pair(blk.scales, pair, sc0, m0, sc1, m1);
        const float ds0 = d * (float)sc0, ds1 = d * (float)sc1;
        const float dm0 = dmin * (float)m0, dm1 = dmin * (float)m1;

        const uint2 ql = *reinterpret_cast<const uint2 *>(blk.qs + pair * 32 + q4 * 8);
        const int w0_lo = (int)(ql.x & 0x0F0F0F0Fu);
        const int w0_hi = (int)(ql.y & 0x0F0F0F0Fu);
        const int w1_lo = (int)((ql.x >> 4) & 0x0F0F0F0Fu);
        const int w1_hi = (int)((ql.y >> 4) & 0x0F0F0F0Fu);

        uint64_t mask = s_umask[u];
        while (mask) {
            const int m = __ffsll((long long)mask) - 1;
            mask &= (mask - 1ull);
            const int tok = (n_used == 8) ? (m >> 3) : (m / n_used);
            const BlockQ8_1 * xt = act_q8 + (size_t)m * 16;
            const BlockQ8_1 & x0 = xt[sb0];
            const BlockQ8_1 & x1 = xt[sb1];
            const uint32_t xds0 = load_u32_aligned(&x0.d);
            const uint32_t xds1 = load_u32_aligned(&x1.d);
            const int xv0_lo = load_i32_aligned(x0.qs + q4 * 8 + 0);
            const int xv0_hi = load_i32_aligned(x0.qs + q4 * 8 + 4);
            const int xv1_lo = load_i32_aligned(x1.qs + q4 * 8 + 0);
            const int xv1_hi = load_i32_aligned(x1.qs + q4 * 8 + 4);

            const int p0 = sdot4(w0_hi, xv0_hi, sdot4(w0_lo, xv0_lo, 0));
            const int p1 = sdot4(w1_hi, xv1_hi, sdot4(w1_lo, xv1_lo, 0));
            float sum = (ds0 * fp16_to_f32((uint16_t)(xds0 & 0xFFFFu))) * (float)p0
                      + (ds1 * fp16_to_f32((uint16_t)(xds1 & 0xFFFFu))) * (float)p1;
            if (q4 == 0) {
                sum -= dm0 * fp16_to_f32((uint16_t)(xds0 >> 16))
                     + dm1 * fp16_to_f32((uint16_t)(xds1 >> 16));
            }
            const float val = s_ews[m] * sum;
            if constexpr (T_COLS == 2) {
                if (tok == 0) total[0] += val; else total[1] += val;
            } else if constexpr (T_COLS == 3) {
                if (tok == 0) total[0] += val; else if (tok == 1) total[1] += val; else total[2] += val;
            } else if constexpr (T_COLS == 4) {
                if (tok == 0) total[0] += val; else if (tok == 1) total[1] += val;
                else if (tok == 2) total[2] += val; else total[3] += val;
            } else {
                total[tok] += val;
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < T_COLS; ++t) {
        const float s = warp_sum32(total[t]);
        if (lane == 0) {
            const float sh = shared_out ? shared_out[(size_t)t * M + row] : 0.0f;
            out[(size_t)t * M + row] = s + sh;
        }
    }
}

template <int T_COLS>
__global__ __launch_bounds__(128)
void kernel_moe_q4_k_down_reduce_ptrs_dedup(
    const BlockQ4_K * const * __restrict__ down_ptrs,
    const BlockQ8_1 * __restrict__ act_q8,
    const float * __restrict__ expert_weights,
    const float * __restrict__ shared_out,
    float * __restrict__ out,
    int M, int K, int n_used)
{
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 4 + wave_id;
    if (row >= M) return;

    const int total_slots = T_COLS * n_used;
    const int nb_k  = K >> 8;
    const int nb_q8 = K >> 5;
    const int pair = lane >> 3;
    const int q    = lane & 7;
    const int sb0  = pair * 2;
    const int sb1  = sb0 + 1;

    __shared__ const BlockQ4_K * s_ptrs[32];
    __shared__ float             s_ews[32];
    if (threadIdx.x < total_slots) {
        s_ptrs[threadIdx.x] = down_ptrs[threadIdx.x];
        s_ews[threadIdx.x]  = expert_weights[threadIdx.x];
    }
    __syncthreads();

    float total[T_COLS];
    #pragma unroll
    for (int t = 0; t < T_COLS; ++t) total[t] = 0.0f;

    for (int s = 0; s < total_slots; ++s) {
        const BlockQ4_K * w_exp = s_ptrs[s];
        if (!w_exp) continue;
        bool seen = false;
        for (int p = 0; p < s; ++p) {
            if (s_ptrs[p] == w_exp) { seen = true; break; }
        }
        if (seen) continue;

        const BlockQ4_K * wr = w_exp + (size_t)row * nb_k;
        for (int b = 0; b < nb_k; ++b) {
            const BlockQ4_K & blk = wr[b];
            const uint32_t dd = load_u32_aligned(&blk.d);
            const float d    = fp16_to_f32((uint16_t)(dd & 0xFFFFu));
            const float dmin = fp16_to_f32((uint16_t)(dd >> 16));
            uint32_t sc0, m0, sc1, m1;
            unpack_k4_scales_pair(blk.scales, pair, sc0, m0, sc1, m1);
            const float ds0 = d * (float)sc0, ds1 = d * (float)sc1;
            const float dm0 = dmin * (float)m0, dm1 = dmin * (float)m1;
            const uint32_t ql4 = load_u32_aligned(blk.qs + pair * 32 + q * 4);
            const int w0 = (int)(ql4 & 0x0F0F0F0Fu);
            const int w1 = (int)((ql4 >> 4) & 0x0F0F0F0Fu);

            for (int m = s; m < total_slots; ++m) {
                if (s_ptrs[m] == w_exp) {
                    const int tok = m / n_used;
                    const BlockQ8_1 * xb = act_q8 + (size_t)m * nb_q8 + b * 8;
                    const BlockQ8_1 & x0 = xb[sb0];
                    const BlockQ8_1 & x1 = xb[sb1];
                    const uint32_t xds0 = load_u32_aligned(&x0.d);
                    const uint32_t xds1 = load_u32_aligned(&x1.d);
                    float sum = (ds0 * fp16_to_f32((uint16_t)(xds0 & 0xFFFFu))) * (float)sdot4(w0, load_i32_aligned(x0.qs + q * 4), 0)
                              + (ds1 * fp16_to_f32((uint16_t)(xds1 & 0xFFFFu))) * (float)sdot4(w1, load_i32_aligned(x1.qs + q * 4), 0);
                    if (q == 0) {
                        sum -= dm0 * fp16_to_f32((uint16_t)(xds0 >> 16))
                             + dm1 * fp16_to_f32((uint16_t)(xds1 >> 16));
                    }
                    total[tok] += s_ews[m] * sum;
                }
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < T_COLS; ++t) {
        const float s = warp_sum32(total[t]);
        if (lane == 0) {
            const float sh = shared_out ? shared_out[(size_t)t * M + row] : 0.0f;
            out[(size_t)t * M + row] = s + sh;
        }
    }
}

__global__ __launch_bounds__(128)
void kernel_moe_iq4_xs_swiglu_q8_ptrs(
    const BlockIQ4_XS * const * __restrict__ gate_ptrs,
    const BlockIQ4_XS * const * __restrict__ up_ptrs,
    const BlockQ8_1 * __restrict__ X,
    BlockQ8_1 * __restrict__ act_q8_out,
    int M, int K, int n_used)
{
    __shared__ int8_t s_lut[16];
    __shared__ float  s_out[32];
    if (threadIdx.x < 16) s_lut[threadIdx.x] = c_iq4nl[threadIdx.x];
    __syncthreads();

    const int slot_global = blockIdx.y;
    const int tok         = slot_global / n_used;
    const BlockIQ4_XS * wg_exp = gate_ptrs[slot_global];
    const BlockIQ4_XS * wu_exp = up_ptrs[slot_global];
    const int out_blk     = blockIdx.x;
    const int row_base    = out_blk * 32;
    const int nb_out      = M >> 5;

    if (!wg_exp || !wu_exp) {
        if (threadIdx.x < 32) {
            BlockQ8_1 * dst = act_q8_out + (size_t)slot_global * nb_out + out_blk;
            dst->qs[threadIdx.x] = 0;
            if (threadIdx.x == 0) { dst->d = 0; dst->s = 0; }
        }
        return;
    }

    const int nb_k  = K >> 8;
    const int nb_q8 = K >> 5;
    const BlockQ8_1 * xt = X + (size_t)tok * nb_q8;

    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;

    #pragma unroll
    for (int r_it = 0; r_it < 8; ++r_it) {
        const int r_loc = r_it * 4 + wave_id;
        const int row   = row_base + r_loc;
        const BlockIQ4_XS * wg = wg_exp + (size_t)row * nb_k;
        const BlockIQ4_XS * wu = wu_exp + (size_t)row * nb_k;
        float ag = 0.0f, au = 0.0f;
        for (int b = 0; b < nb_k; ++b) {
            const BlockQ8_1 * xb = xt + b * 8;
            ag += dot_iq4_xs_block_lane(wg[b], xb, lane, s_lut);
            au += dot_iq4_xs_block_lane(wu[b], xb, lane, s_lut);
        }
        const float sg = warp_sum32(ag);
        const float su = warp_sum32(au);
        if (lane == 0) s_out[r_loc] = silu_f32(sg) * su;
    }
    __syncthreads();

    if (wave_id == 0) {
        wave32_store_q8_1(s_out[lane], act_q8_out + (size_t)slot_global * nb_out + out_blk, lane);
    }
}

__global__ __launch_bounds__(128)
void kernel_moe_q4_k_down_reduce_ptrs(
    const BlockQ4_K * const * __restrict__ down_ptrs,
    const BlockQ8_1 * __restrict__ act_q8,
    const float * __restrict__ expert_weights,
    const float * __restrict__ shared_out,
    float * __restrict__ out,
    int M, int K, int n_used)
{
    const int tok     = blockIdx.y;
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 4 + wave_id;
    if (row >= M) return;

    const int nb_k  = K >> 8;
    const int nb_q8 = K >> 5;

    float total = 0.0f;
    for (int e = 0; e < n_used; ++e) {
        const int slot = tok * n_used + e;
        const BlockQ4_K * w_exp = down_ptrs[slot];
        if (!w_exp) continue;
        const float ew = expert_weights[slot];
        const BlockQ4_K * wr = w_exp + (size_t)row * nb_k;
        const BlockQ8_1 * xt = act_q8 + (size_t)slot * nb_q8;

        if (nb_k == 2) {
            total += ew * dot_q4_k_512_lane(wr, xt, lane);
        } else {
            float acc = 0.0f;
            for (int b = 0; b < nb_k; ++b) {
                acc += dot_q4_k_block_lane(wr[b], xt + b * 8, lane);
            }
            total += ew * acc;
        }
    }

    const float s = warp_sum32(total);
    if (lane == 0) {
        const float sh = shared_out ? shared_out[(size_t)tok * M + row] : 0.0f;
        out[(size_t)tok * M + row] = s + sh;
    }
}

// ============================================================================
// 11. Batched Prefill Tiled GEMM Kernels (T > 4, up to T = 256+)
//     Reads each weight row ONCE per 16 tokens (16x weight reuse!) with bank-free LDS X!
// ============================================================================

__global__ __launch_bounds__(256)
void kernel_gemm_q8_0_batched(
    const BlockQ8_0 * __restrict__ W,
    const BlockQ8_1 * __restrict__ X,
    float * __restrict__ Y,
    int M, int K, int T, float scale_const)
{
    __shared__ int   s_xq[16][8][8]; // [t_loc][b_loc][i32_idx] = 4 KiB
    __shared__ float s_xd[16][8];    // [t_loc][b_loc]          = 512 B

    const int tid     = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane    = tid & 31;
    const int row     = blockIdx.x * 8 + wave_id;
    const int t0      = blockIdx.y * 16;
    const int t_cnt   = min(16, T - t0);
    if (t_cnt <= 0) return;

    const int nb    = K >> 5;
    const int b_loc = lane >> 2;        // 0..7
    const int q_i32 = (lane & 3) * 2;   // 0, 2, 4, 6
    const int q_off = (lane & 3) * 8;

    const BlockQ8_0 * wr = (row < M) ? (W + (size_t)row * nb) : W;
    float acc[16];
    #pragma unroll
    for (int t = 0; t < 16; ++t) acc[t] = 0.0f;

    // Loader thread decomposition: 256 threads = 16 tokens x 8 blocks x 2 halves (4 int32s each)
    const int ld_t    = tid >> 4;        // 0..15
    const int ld_b    = (tid >> 1) & 7;  // 0..7
    const int ld_half = tid & 1;         // 0..1

    for (int b0 = 0; b0 < nb; b0 += 8) {
        if (ld_t < t_cnt && (b0 + ld_b) < nb) {
            const BlockQ8_1 & xb = X[(size_t)(t0 + ld_t) * nb + b0 + ld_b];
            const int base_i = ld_half * 4;
            s_xq[ld_t][ld_b][base_i + 0] = load_i32_aligned(xb.qs + base_i * 4 + 0);
            s_xq[ld_t][ld_b][base_i + 1] = load_i32_aligned(xb.qs + base_i * 4 + 4);
            s_xq[ld_t][ld_b][base_i + 2] = load_i32_aligned(xb.qs + base_i * 4 + 8);
            s_xq[ld_t][ld_b][base_i + 3] = load_i32_aligned(xb.qs + base_i * 4 + 12);
            if (ld_half == 0) s_xd[ld_t][ld_b] = fp16_to_f32(xb.d);
        } else {
            const int base_i = ld_half * 4;
            s_xq[ld_t][ld_b][base_i + 0] = 0;
            s_xq[ld_t][ld_b][base_i + 1] = 0;
            s_xq[ld_t][ld_b][base_i + 2] = 0;
            s_xq[ld_t][ld_b][base_i + 3] = 0;
            if (ld_half == 0) s_xd[ld_t][ld_b] = 0.0f;
        }
        __syncthreads();

        if (row < M && (b0 + b_loc) < nb) {
            const BlockQ8_0 & wb = wr[b0 + b_loc];
            const float d0 = fp16_to_f32(wb.d);
            const int a0 = load_i32_unaligned(wb.qs + q_off);
            const int a1 = load_i32_unaligned(wb.qs + q_off + 4);

            #pragma unroll
            for (int t = 0; t < 16; ++t) {
                const int x0 = s_xq[t][b_loc][q_i32 + 0];
                const int x1 = s_xq[t][b_loc][q_i32 + 1];
                acc[t] += (d0 * s_xd[t][b_loc]) * (float)sdot4(a1, x1, sdot4(a0, x0, 0));
            }
        }
        __syncthreads();
    }

    if (row < M) {
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
            if (t < t_cnt) {
                const float s = warp_sum32(acc[t]) * scale_const;
                if (lane == 0) Y[(size_t)(t0 + t) * M + row] = s;
            }
        }
    }
}

__global__ __launch_bounds__(256)
void kernel_gemm_q5_k_batched(
    const BlockQ5_K * __restrict__ W,
    const BlockQ8_1 * __restrict__ X,
    float * __restrict__ Y,
    int M, int K, int T, float scale_const)
{
    __shared__ int    s_xq[2][16][32];  // [odd][t_loc][lane] = 4 KiB
    __shared__ float2 s_xds[2][16][4];  // [odd][t_loc][pair] = 1 KiB

    const int tid     = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane    = tid & 31;
    const int row     = blockIdx.x * 8 + wave_id;
    const int t0      = blockIdx.y * 16;
    const int t_cnt   = min(16, T - t0);
    if (t_cnt <= 0) return;

    const int nb_k  = K >> 8;
    const int nb_q8 = K >> 5;
    const int pair  = lane >> 3;
    const int q     = lane & 7;
    const float q0_mask = (q == 0) ? 1.0f : 0.0f;

    const BlockQ5_K * wr = (row < M) ? (W + (size_t)row * nb_k) : W;
    float acc[16];
    #pragma unroll
    for (int t = 0; t < 16; ++t) acc[t] = 0.0f;

    const int ld_t    = tid >> 4;        // 0..15
    const int ld_sb   = (tid >> 1) & 7;  // 0..7
    const int ld_half = tid & 1;         // 0..1
    const int ld_pair = ld_sb >> 1;      // 0..3
    const int ld_odd  = ld_sb & 1;       // 0..1

    for (int b = 0; b < nb_k; ++b) {
        const int base_q = ld_pair * 8 + ld_half * 4;
        if (ld_t < t_cnt) {
            const BlockQ8_1 & xb = X[(size_t)(t0 + ld_t) * nb_q8 + b * 8 + ld_sb];
            s_xq[ld_odd][ld_t][base_q + 0] = load_i32_aligned(xb.qs + ld_half * 16 + 0);
            s_xq[ld_odd][ld_t][base_q + 1] = load_i32_aligned(xb.qs + ld_half * 16 + 4);
            s_xq[ld_odd][ld_t][base_q + 2] = load_i32_aligned(xb.qs + ld_half * 16 + 8);
            s_xq[ld_odd][ld_t][base_q + 3] = load_i32_aligned(xb.qs + ld_half * 16 + 12);
            if (ld_half == 0) {
                const uint32_t xds = load_u32_aligned(&xb.d);
                s_xds[ld_odd][ld_t][ld_pair] = make_float2(
                    fp16_to_f32((uint16_t)(xds & 0xFFFFu)),
                    fp16_to_f32((uint16_t)(xds >> 16)));
            }
        } else {
            s_xq[ld_odd][ld_t][base_q + 0] = 0;
            s_xq[ld_odd][ld_t][base_q + 1] = 0;
            s_xq[ld_odd][ld_t][base_q + 2] = 0;
            s_xq[ld_odd][ld_t][base_q + 3] = 0;
            if (ld_half == 0) s_xds[ld_odd][ld_t][ld_pair] = make_float2(0.0f, 0.0f);
        }
        __syncthreads();

        if (row < M) {
            int a0, a1;
            float ds0, ds1, dm0, dm1;
            unpack_q5_k_lane(wr[b], pair, q, a0, a1, ds0, ds1, dm0, dm1);
            dm0 *= q0_mask;
            dm1 *= q0_mask;

            #pragma unroll
            for (int t = 0; t < 16; ++t) {
                const int    xv0  = s_xq[0][t][lane];
                const int    xv1  = s_xq[1][t][lane];
                const float2 xds0 = s_xds[0][t][pair];
                const float2 xds1 = s_xds[1][t][pair];
                acc[t] += (ds0 * xds0.x) * (float)sdot4(a0, xv0, 0)
                        + (ds1 * xds1.x) * (float)sdot4(a1, xv1, 0)
                        - (dm0 * xds0.y + dm1 * xds1.y);
            }
        }
        __syncthreads();
    }

    if (row < M) {
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
            if (t < t_cnt) {
                const float s = warp_sum32(acc[t]) * scale_const;
                if (lane == 0) Y[(size_t)(t0 + t) * M + row] = s;
            }
        }
    }
}

__global__ __launch_bounds__(256)
void kernel_gemm_q6_k_batched(
    const BlockQ6_K * __restrict__ W,
    const BlockQ8_1 * __restrict__ X,
    float * __restrict__ Y,
    int M, int K, int T, float scale_const)
{
    __shared__ int   s_xq[16][8][8]; // [t_loc][sb][l_i32] = 4 KiB
    __shared__ float s_xd[16][8];

    const int tid     = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane    = tid & 31;
    const int row     = blockIdx.x * 8 + wave_id;
    const int t0      = blockIdx.y * 16;
    const int t_cnt   = min(16, T - t0);
    if (t_cnt <= 0) return;

    const int nb_k  = K >> 8;
    const int nb_q8 = K >> 5;
    const int half  = lane >> 4;
    const int quad  = (lane >> 3) & 1;
    const int l_i32 = lane & 7;
    const int l     = l_i32 * 4;
    const int is    = l >> 4;
    const int sb_a  = half * 4 + quad * 2;
    const int sb_b  = sb_a + 1;
    const int sc_a_idx = half * 8 + quad * 4 + is;
    const int sc_b_idx = sc_a_idx + 2;
    const int ql_shift = quad * 4;
    const int qh_sh_a  = quad * 4;
    const int qh_sh_b  = quad * 4 + 2;

    const BlockQ6_K * wr = (row < M) ? (W + (size_t)row * nb_k) : W;
    float acc[16];
    #pragma unroll
    for (int t = 0; t < 16; ++t) acc[t] = 0.0f;

    const int ld_t    = tid >> 4;
    const int ld_sb   = (tid >> 1) & 7;
    const int ld_half = tid & 1;

    for (int b = 0; b < nb_k; ++b) {
        const int base_i = ld_half * 4;
        if (ld_t < t_cnt) {
            const BlockQ8_1 & xb = X[(size_t)(t0 + ld_t) * nb_q8 + b * 8 + ld_sb];
            s_xq[ld_t][ld_sb][base_i + 0] = load_i32_aligned(xb.qs + base_i * 4 + 0);
            s_xq[ld_t][ld_sb][base_i + 1] = load_i32_aligned(xb.qs + base_i * 4 + 4);
            s_xq[ld_t][ld_sb][base_i + 2] = load_i32_aligned(xb.qs + base_i * 4 + 8);
            s_xq[ld_t][ld_sb][base_i + 3] = load_i32_aligned(xb.qs + base_i * 4 + 12);
            if (ld_half == 0) s_xd[ld_t][ld_sb] = fp16_to_f32(xb.d);
        } else {
            s_xq[ld_t][ld_sb][base_i + 0] = 0;
            s_xq[ld_t][ld_sb][base_i + 1] = 0;
            s_xq[ld_t][ld_sb][base_i + 2] = 0;
            s_xq[ld_t][ld_sb][base_i + 3] = 0;
            if (ld_half == 0) s_xd[ld_t][ld_sb] = 0.0f;
        }
        __syncthreads();

        if (row < M) {
            const BlockQ6_K & blk = wr[b];
            const uint32_t qla = load_u32_unaligned(blk.ql + half * 64 + l);
            const uint32_t qlb = load_u32_unaligned(blk.ql + half * 64 + 32 + l);
            const uint32_t qh  = load_u32_unaligned(blk.qh + half * 32 + l);
            const uint32_t va  = ((qla >> ql_shift) & 0x0F0F0F0Fu) | (((qh >> qh_sh_a) & 0x03030303u) << 4);
            const uint32_t vb  = ((qlb >> ql_shift) & 0x0F0F0F0Fu) | (((qh >> qh_sh_b) & 0x03030303u) << 4);
            const int wa = (int)(((va ^ 0x80808080u) - 0x20202020u) ^ 0x80808080u);
            const int wb = (int)(((vb ^ 0x80808080u) - 0x20202020u) ^ 0x80808080u);
            const float d  = fp16_to_f32(load_u16_unaligned(&blk.d));
            const float da = d * (float)blk.scales[sc_a_idx];
            const float db = d * (float)blk.scales[sc_b_idx];

            #pragma unroll
            for (int t = 0; t < 16; ++t) {
                const int xva = s_xq[t][sb_a][l_i32];
                const int xvb = s_xq[t][sb_b][l_i32];
                acc[t] += (da * s_xd[t][sb_a]) * (float)sdot4(wa, xva, 0)
                        + (db * s_xd[t][sb_b]) * (float)sdot4(wb, xvb, 0);
            }
        }
        __syncthreads();
    }

    if (row < M) {
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
            if (t < t_cnt) {
                const float s = warp_sum32(acc[t]) * scale_const;
                if (lane == 0) Y[(size_t)(t0 + t) * M + row] = s;
            }
        }
    }
}

template <bool PRE_SILU>
__global__ __launch_bounds__(256)
void kernel_gemm_q6_k_shortk256_batched(
    const BlockQ6_K * __restrict__ W,
    const float * __restrict__ X,
    float * __restrict__ Y,
    int M, int T, int x_stride_floats)
{
    __shared__ float s_x[8][256]; // 8 KiB -> 2x occupancy!

    const int tid     = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane    = tid & 31;
    const int row     = blockIdx.x * 8 + wave_id;
    const int t0      = blockIdx.y * 8;
    const int t_cnt   = min(8, T - t0);
    if (t_cnt <= 0) return;

    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (t < t_cnt) {
            float v = X[(size_t)(t0 + t) * x_stride_floats + tid];
            if constexpr (PRE_SILU) v = silu_f32(v);
            s_x[t][tid] = v;
        }
    }
    __syncthreads();

    if (row >= M) return;

    const int half = lane >> 4;
    const int quad = (lane >> 3) & 1;
    const int l    = (lane & 7) * 4;
    const int is   = l >> 4;
    const int off_a = half * 128 + quad * 64 + l;
    const int off_b = off_a + 32;
    const int sc_a_idx = half * 8 + quad * 4 + is;
    const int sc_b_idx = sc_a_idx + 2;
    const int ql_shift = quad * 4;
    const int qh_sh_a  = quad * 4;
    const int qh_sh_b  = quad * 4 + 2;

    const BlockQ6_K & blk = W[row];
    const uint32_t qla = load_u32_unaligned(blk.ql + half * 64 + l);
    const uint32_t qlb = load_u32_unaligned(blk.ql + half * 64 + 32 + l);
    const uint32_t qh  = load_u32_unaligned(blk.qh + half * 32 + l);
    const uint32_t va  = ((qla >> ql_shift) & 0x0F0F0F0Fu) | (((qh >> qh_sh_a) & 0x03030303u) << 4);
    const uint32_t vb  = ((qlb >> ql_shift) & 0x0F0F0F0Fu) | (((qh >> qh_sh_b) & 0x03030303u) << 4);
    const float d  = fp16_to_f32(load_u16_unaligned(&blk.d));
    const float da = d * (float)blk.scales[sc_a_idx];
    const float db = d * (float)blk.scales[sc_b_idx];

    const float wa0 = (float)((int)(va & 0xFFu) - 32);
    const float wa1 = (float)((int)((va >> 8) & 0xFFu) - 32);
    const float wa2 = (float)((int)((va >> 16) & 0xFFu) - 32);
    const float wa3 = (float)((int)((va >> 24) & 0xFFu) - 32);
    const float wb0 = (float)((int)(vb & 0xFFu) - 32);
    const float wb1 = (float)((int)((vb >> 8) & 0xFFu) - 32);
    const float wb2 = (float)((int)((vb >> 16) & 0xFFu) - 32);
    const float wb3 = (float)((int)((vb >> 24) & 0xFFu) - 32);

    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (t < t_cnt) {
            const float4 xa = *reinterpret_cast<const float4 *>(&s_x[t][off_a]);
            const float4 xb = *reinterpret_cast<const float4 *>(&s_x[t][off_b]);
            float acc = da * (wa0 * xa.x + wa1 * xa.y + wa2 * xa.z + wa3 * xa.w)
                      + db * (wb0 * xb.x + wb1 * xb.y + wb2 * xb.z + wb3 * xb.w);
            acc = warp_sum32(acc);
            if (lane == 0) Y[(size_t)(t0 + t) * M + row] = acc;
        }
    }
}

__global__ __launch_bounds__(256)
void kernel_gemm_bf16_batched(
    const uint16_t * __restrict__ W,
    const float * __restrict__ X,
    float * __restrict__ Y,
    int M, int K, int T)
{
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 8 + wave_id;
    const int t0      = blockIdx.y * 8;
    const int t_cnt   = min(8, T - t0);
    if (row >= M || t_cnt <= 0) return;

    const uint16_t * wr = W + (size_t)row * K;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int k = lane * 4; k < K; k += 128) {
        const uint2 wu = *reinterpret_cast<const uint2 *>(wr + k);
        const float w0 = bf16_to_f32(wu.x & 0xFFFFu);
        const float w1 = bf16_to_f32(wu.x >> 16);
        const float w2 = bf16_to_f32(wu.y & 0xFFFFu);
        const float w3 = bf16_to_f32(wu.y >> 16);
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t < t_cnt) {
                const float4 xv = *reinterpret_cast<const float4 *>(X + (size_t)(t0 + t) * K + k);
                acc[t] += w0 * xv.x + w1 * xv.y + w2 * xv.z + w3 * xv.w;
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (t < t_cnt) {
            const float s = warp_sum32(acc[t]);
            if (lane == 0) Y[(size_t)(t0 + t) * M + row] = s;
        }
    }
}

__global__ __launch_bounds__(256)
void kernel_gemv_q5_k_swiglu_q8(
    const BlockQ5_K * __restrict__ W_gate,
    const BlockQ5_K * __restrict__ W_up,
    const BlockQ8_1 * __restrict__ X,
    float * __restrict__ Y_f32,
    BlockQ8_1 * __restrict__ Y_q8,
    int M, int K)
{
    __shared__ float s_out[32];
    const int nb_k    = K >> 8;
    const int nb_q8   = K >> 5;
    const int nb_out  = M >> 5;
    const int out_blk = blockIdx.x;
    const int tok     = blockIdx.y;
    const int wave_id = threadIdx.x >> 5; // 0..7
    const int lane    = threadIdx.x & 31;
    const BlockQ8_1 * xt = X + (size_t)tok * nb_q8;

    #pragma unroll
    for (int r_it = 0; r_it < 4; ++r_it) {
        const int r_loc = r_it * 8 + wave_id;
        const int row   = out_blk * 32 + r_loc;
        const BlockQ5_K * wg = W_gate + (size_t)row * nb_k;
        const BlockQ5_K * wu = W_up   + (size_t)row * nb_k;
        float ag = 0.0f, au = 0.0f;
        for (int b = 0; b < nb_k; ++b) {
            const BlockQ8_1 * xb = xt + b * 8;
            ag += dot_q5_k_block_lane(wg[b], xb, lane);
            au += dot_q5_k_block_lane(wu[b], xb, lane);
        }
        const float sg = warp_sum32(ag);
        const float su = warp_sum32(au);
        if (lane == 0) s_out[r_loc] = silu_f32(sg) * su;
    }
    __syncthreads();

    if (wave_id == 0) {
        const float v = s_out[lane];
        if (Y_f32) Y_f32[(size_t)tok * M + out_blk * 32 + lane] = v;
        wave32_store_q8_1(v, Y_q8 + (size_t)tok * nb_out + out_blk, lane);
    }
}

// ============================================================================
// 12. Expert-Grouped MoE Prefill Kernels (T > 4, up to T = 256!)
// ============================================================================

__global__ __launch_bounds__(256)
void kernel_moe_group_experts(
    const int32_t * __restrict__ expert_ids, // [T * n_used]
    int32_t * __restrict__ exp_counts,       // [256]
    int32_t * __restrict__ exp_offsets,      // [256]
    int32_t * __restrict__ grouped_slots,    // [T * n_used]
    int total_slots, int n_expert)
{
    __shared__ int32_t s_cnt[256];
    __shared__ int32_t s_off[256];
    __shared__ int32_t s_cur[256];
    const int tid = threadIdx.x;

    s_cnt[tid] = 0;
    __syncthreads();

    for (int s = tid; s < total_slots; s += 256) {
        const int e = expert_ids[s];
        if (e >= 0 && e < n_expert) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int32_t sum = 0;
        for (int e = 0; e < n_expert; ++e) {
            s_off[e] = sum;
            s_cur[e] = sum;
            sum += s_cnt[e];
        }
    }
    __syncthreads();

    if (tid < n_expert) {
        exp_counts[tid]  = s_cnt[tid];
        exp_offsets[tid] = s_off[tid];
    }

    for (int s = tid; s < total_slots; s += 256) {
        const int e = expert_ids[s];
        if (e >= 0 && e < n_expert) {
            const int dst = atomicAdd(&s_cur[e], 1);
            grouped_slots[dst] = s;
        }
    }
}

__global__ __launch_bounds__(256)
void kernel_moe_iq4_xs_swiglu_q8_grouped(
    const BlockIQ4_XS * __restrict__ W_gate,
    const BlockIQ4_XS * __restrict__ W_up,
    const BlockQ8_1 * __restrict__ X,
    const int32_t * __restrict__ exp_counts,
    const int32_t * __restrict__ exp_offsets,
    const int32_t * __restrict__ grouped_slots,
    BlockQ8_1 * __restrict__ act_q8_out,
    int M, int K, int n_used, size_t exp_byte_stride)
{
    const int exp_id = blockIdx.y;
    const int cnt = exp_counts[exp_id];
    if (cnt <= 0) return;

    __shared__ int8_t  s_lut[16];
    __shared__ int32_t s_slots[8];
    __shared__ int32_t s_toks[8];
    __shared__ float   s_out[8][32];

    const int tid = threadIdx.x;
    if (tid < 16) s_lut[tid] = c_iq4nl[tid];

    const int off      = exp_offsets[exp_id];
    const int out_blk  = blockIdx.x;
    const int row_base = out_blk * 32;
    const int nb_out   = M >> 5;
    const int nb_k     = K >> 8;
    const int nb_q8    = K >> 5;
    const size_t stride_b = exp_byte_stride ? exp_byte_stride : ((size_t)M * nb_k * sizeof(BlockIQ4_XS));
    const BlockIQ4_XS * wg_exp = reinterpret_cast<const BlockIQ4_XS *>(reinterpret_cast<const uint8_t *>(W_gate) + (size_t)exp_id * stride_b);
    const BlockIQ4_XS * wu_exp = reinterpret_cast<const BlockIQ4_XS *>(reinterpret_cast<const uint8_t *>(W_up)   + (size_t)exp_id * stride_b);

    const int wave_id = tid >> 5; // 0..7
    const int lane    = tid & 31;
    const int sb      = lane >> 2;
    const int q       = (lane & 3) * 4;

    for (int m0 = 0; m0 < cnt; m0 += 8) {
        const int nm = min(8, cnt - m0);
        if (tid < 8) {
            const int idx = min(m0 + tid, cnt - 1);
            const int sl = grouped_slots[off + idx];
            s_slots[tid] = sl;
            s_toks[tid]  = sl / n_used;
        }
        __syncthreads();

        #pragma unroll
        for (int r_it = 0; r_it < 4; ++r_it) {
            const int r_loc = r_it * 8 + wave_id;
            const int row   = row_base + r_loc;
            const BlockIQ4_XS * wg = wg_exp + (size_t)row * nb_k;
            const BlockIQ4_XS * wu = wu_exp + (size_t)row * nb_k;

            float ag[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            float au[8] = {0, 0, 0, 0, 0, 0, 0, 0};

            for (int b = 0; b < nb_k; ++b) {
                const BlockIQ4_XS & bg = wg[b];
                const uint32_t dshg = load_u32_aligned(&bg.d);
                const uint32_t slg  = load_u32_aligned(bg.scales_l);
                const int lsg = (int)(((slg >> (4 * sb)) & 0xFu) | ((((dshg >> 16) >> (2 * sb)) & 3u) << 4));
                const float dlg = fp16_to_f32((uint16_t)(dshg & 0xFFFFu)) * (float)(lsg - 32);
                int g0, g1; decode_iq4nl_u32(load_u32_aligned(bg.qs + sb * 16 + q), g0, g1);

                const BlockIQ4_XS & bu = wu[b];
                const uint32_t dshu = load_u32_aligned(&bu.d);
                const uint32_t slu  = load_u32_aligned(bu.scales_l);
                const int lsu = (int)(((slu >> (4 * sb)) & 0xFu) | ((((dshu >> 16) >> (2 * sb)) & 3u) << 4));
                const float dlu = fp16_to_f32((uint16_t)(dshu & 0xFFFFu)) * (float)(lsu - 32);
                int u0, u1; decode_iq4nl_u32(load_u32_aligned(bu.qs + sb * 16 + q), u0, u1);

                #pragma unroll
                for (int m = 0; m < 8; ++m) {
                    if (m < nm) {
                        const BlockQ8_1 & xb = X[(size_t)s_toks[m] * nb_q8 + b * 8 + sb];
                        const float dx = fp16_to_f32(xb.d);
                        const int x0 = load_i32_aligned(xb.qs + q);
                        const int x1 = load_i32_aligned(xb.qs + q + 16);
                        ag[m] += (dlg * dx) * (float)sdot4(g1, x1, sdot4(g0, x0, 0));
                        au[m] += (dlu * dx) * (float)sdot4(u1, x1, sdot4(u0, x0, 0));
                    }
                }
            }

            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m < nm) {
                    const float sg = warp_sum32(ag[m]);
                    const float su = warp_sum32(au[m]);
                    if (lane == 0) s_out[m][r_loc] = silu_f32(sg) * su;
                }
            }
        }
        __syncthreads();

        if (wave_id < nm) {
            wave32_store_q8_1(s_out[wave_id][lane],
                              act_q8_out + (size_t)s_slots[wave_id] * nb_out + out_blk, lane);
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(256)
void kernel_moe_q4_k_down_grouped_atomic(
    const BlockQ4_K * __restrict__ W_down,
    const BlockQ8_1 * __restrict__ act_q8,
    const int32_t * __restrict__ exp_counts,
    const int32_t * __restrict__ exp_offsets,
    const int32_t * __restrict__ grouped_slots,
    const float * __restrict__ expert_weights,
    float * __restrict__ out, // pre-initialized to shared_out!
    int H, int K, int n_used, size_t exp_byte_stride)
{
    const int exp_id = blockIdx.y;
    const int cnt = exp_counts[exp_id];
    if (cnt <= 0) return;

    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 8 + wave_id;
    if (row >= H) return;

    const int off    = exp_offsets[exp_id];
    const int nb_k   = K >> 8; // 2 for K=512
    const int nb_q8  = K >> 5; // 16
    const int b_half = lane >> 4;
    const int pair   = (lane >> 2) & 3;
    const int q4     = lane & 3;
    const int sb0    = b_half * 8 + pair * 2;
    const int sb1    = sb0 + 1;
    const float q0_mask = (q4 == 0) ? 1.0f : 0.0f;

    // Unpack W_down[exp_id, row] (2 superblocks = full K=512) ONCE across ALL tokens routed to exp_id!
    const size_t stride_b = exp_byte_stride ? exp_byte_stride : ((size_t)H * nb_k * sizeof(BlockQ4_K));
    const BlockQ4_K * wd_exp = reinterpret_cast<const BlockQ4_K *>(reinterpret_cast<const uint8_t *>(W_down) + (size_t)exp_id * stride_b);
    const BlockQ4_K & blk = wd_exp[(size_t)row * nb_k + b_half];
    const uint32_t dd = load_u32_aligned(&blk.d);
    const float d     = fp16_to_f32((uint16_t)(dd & 0xFFFFu));
    const float dmin  = fp16_to_f32((uint16_t)(dd >> 16));
    uint32_t sc0, m0, sc1, m1;
    unpack_k4_scales_pair(blk.scales, pair, sc0, m0, sc1, m1);
    const float ds0 = d * (float)sc0;
    const float ds1 = d * (float)sc1;
    const float dm0 = (dmin * (float)m0) * q0_mask;
    const float dm1 = (dmin * (float)m1) * q0_mask;

    const uint2 ql = *reinterpret_cast<const uint2 *>(blk.qs + pair * 32 + q4 * 8);
    const int w0_lo = (int)(ql.x & 0x0F0F0F0Fu);
    const int w0_hi = (int)(ql.y & 0x0F0F0F0Fu);
    const int w1_lo = (int)((ql.x >> 4) & 0x0F0F0F0Fu);
    const int w1_hi = (int)((ql.y >> 4) & 0x0F0F0F0Fu);

    for (int m = 0; m < cnt; ++m) {
        const int slot = grouped_slots[off + m];
        const int tok  = slot / n_used;
        const float ew = expert_weights[slot];
        const BlockQ8_1 * xt = act_q8 + (size_t)slot * nb_q8;

        const BlockQ8_1 & x0 = xt[sb0];
        const BlockQ8_1 & x1 = xt[sb1];
        const uint32_t xds0 = load_u32_aligned(&x0.d);
        const uint32_t xds1 = load_u32_aligned(&x1.d);
        const int xv0_lo = load_i32_aligned(x0.qs + q4 * 8 + 0);
        const int xv0_hi = load_i32_aligned(x0.qs + q4 * 8 + 4);
        const int xv1_lo = load_i32_aligned(x1.qs + q4 * 8 + 0);
        const int xv1_hi = load_i32_aligned(x1.qs + q4 * 8 + 4);

        const int p0 = sdot4(w0_hi, xv0_hi, sdot4(w0_lo, xv0_lo, 0));
        const int p1 = sdot4(w1_hi, xv1_hi, sdot4(w1_lo, xv1_lo, 0));
        float sum = (ds0 * fp16_to_f32((uint16_t)(xds0 & 0xFFFFu))) * (float)p0
                  + (ds1 * fp16_to_f32((uint16_t)(xds1 & 0xFFFFu))) * (float)p1
                  - (dm0 * fp16_to_f32((uint16_t)(xds0 >> 16))
                   + dm1 * fp16_to_f32((uint16_t)(xds1 >> 16)));
        const float val = warp_sum32(sum) * ew;
        if (lane == 0) atomicAdd(&out[(size_t)tok * H + row], val);
    }
}

// ============================================================================
// 13. RDNA3 (gfx1100) Hardware FP16 WMMA Prefill GEMM Kernels (T >= 16)
//     64(M) x 64(T) x 32(K) tiles using __builtin_amdgcn_wmma_f32_16x16x16_f16_w32
//     (~80-100 TFLOPS, 10 KiB bank-free LDS, 64x weight reuse, zero extra VRAM!)
// ============================================================================

using wmma_half16_t = __attribute__((ext_vector_type(16))) _Float16;
using wmma_float8_t = __attribute__((ext_vector_type(8))) float;

__device__ __forceinline__ void wmma_load_x_q8_tile(
    const BlockQ8_1 * __restrict__ X,
    _Float16 s_X[64][40],
    int t0, int T, int nb_q8, int k_blk, int tid)
{
    const int tx = tid >> 2;        // 0..63
    const int kx = (tid & 3) * 8;   // 0, 8, 16, 24
    if (t0 + tx < T && k_blk < nb_q8) {
        const BlockQ8_1 & xb = X[(size_t)(t0 + tx) * nb_q8 + k_blk];
        const float dx = fp16_to_f32(xb.d);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            s_X[tx][kx + i] = (_Float16)(dx * (float)xb.qs[kx + i]);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) s_X[tx][kx + i] = (_Float16)0.0f;
    }
}

__device__ __forceinline__ void wmma_mma_64x64x32(
    const _Float16 s_W[64][40],
    const _Float16 s_X[64][40],
    wmma_float8_t & c0, wmma_float8_t & c1,
    int wm, int wt, int lane)
{
    const int m_row = wm * 16 + (lane & 15);
    const int t_r0  = wt * 32 + (lane & 15);
    const int t_r1  = t_r0 + 16;

    #pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
        const int ko = kh * 16;
        wmma_half16_t a_frag, b0_frag, b1_frag;
        memcpy(&a_frag,  &s_W[m_row][ko], 32);
        memcpy(&b0_frag, &s_X[t_r0][ko],  32);
        memcpy(&b1_frag, &s_X[t_r1][ko],  32);
        c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(b0_frag, a_frag, c0);
        c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(b1_frag, a_frag, c1);
    }
}

__device__ __forceinline__ void wmma_store_64x64(
    float * __restrict__ Y,
    const wmma_float8_t & c0, const wmma_float8_t & c1,
    int m0, int t0, int M, int T, int wm, int wt, int lane, float scale_const)
{
    const int row = m0 + wm * 16 + (lane & 15);
    if (row >= M) return;
    const int t_base = t0 + wt * 32 + (lane >> 4);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int tc0 = t_base + 2 * i;
        if (tc0 < T) Y[(size_t)tc0 * M + row] = c0[i] * scale_const;
        const int tc1 = t_base + 16 + 2 * i;
        if (tc1 < T) Y[(size_t)tc1 * M + row] = c1[i] * scale_const;
    }
}

__global__ __launch_bounds__(256)
void kernel_wmma_q8_0(
    const BlockQ8_0 * __restrict__ W,
    const BlockQ8_1 * __restrict__ X,
    float * __restrict__ Y,
    int M, int K, int T, float scale_const)
{
    __shared__ _Float16 s_W[64][40];
    __shared__ _Float16 s_X[64][40];

    const int tid     = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane    = tid & 31;
    const int wm      = wave_id >> 1; // 0..3
    const int wt      = wave_id & 1;  // 0..1
    const int m0      = blockIdx.x * 64;
    const int t0      = blockIdx.y * 64;
    const int nb      = K >> 5;

    const int rw = tid >> 2;        // 0..63
    const int kw = (tid & 3) * 8;   // 0, 8, 16, 24

    wmma_float8_t c0 = {0, 0, 0, 0, 0, 0, 0, 0};
    wmma_float8_t c1 = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int kb = 0; kb < nb; ++kb) {
        if (m0 + rw < M) {
            const BlockQ8_0 & wb = W[(size_t)(m0 + rw) * nb + kb];
            const float dw = fp16_to_f32(wb.d);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                s_W[rw][kw + i] = (_Float16)(dw * (float)wb.qs[kw + i]);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) s_W[rw][kw + i] = (_Float16)0.0f;
        }
        wmma_load_x_q8_tile(X, s_X, t0, T, nb, kb, tid);
        __syncthreads();

        wmma_mma_64x64x32(s_W, s_X, c0, c1, wm, wt, lane);
        __syncthreads();
    }

    wmma_store_64x64(Y, c0, c1, m0, t0, M, T, wm, wt, lane, scale_const);
}

__global__ __launch_bounds__(256)
void kernel_wmma_q5_k(
    const BlockQ5_K * __restrict__ W,
    const BlockQ8_1 * __restrict__ X,
    float * __restrict__ Y,
    int M, int K, int T, float scale_const)
{
    __shared__ _Float16 s_W[64][40];
    __shared__ _Float16 s_X[64][40];

    const int tid     = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane    = tid & 31;
    const int wm      = wave_id >> 1;
    const int wt      = wave_id & 1;
    const int m0      = blockIdx.x * 64;
    const int t0      = blockIdx.y * 64;
    const int nb_k    = K >> 8;
    const int nb_q8   = K >> 5;

    const int rw = tid >> 2;
    const int kw = (tid & 3) * 8;

    wmma_float8_t c0 = {0, 0, 0, 0, 0, 0, 0, 0};
    wmma_float8_t c1 = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int b = 0; b < nb_k; ++b) {
        const bool valid_row = (m0 + rw) < M;
        const BlockQ5_K * bp = valid_row ? &W[(size_t)(m0 + rw) * nb_k + b] : &W[0];
        const float d_blk    = valid_row ? fp16_to_f32(bp->d)    : 0.0f;
        const float dmin_blk = valid_row ? fp16_to_f32(bp->dmin) : 0.0f;

        #pragma unroll 1
        for (int sb = 0; sb < 8; ++sb) {
            if (valid_row) {
                const int pair = sb >> 1;
                const int odd  = sb & 1;
                uint32_t sc0, m0s, sc1, m1s;
                unpack_k4_scales_pair(bp->scales, pair, sc0, m0s, sc1, m1s);
                const float ds = d_blk    * (float)(odd ? sc1 : sc0);
                const float dm = dmin_blk * (float)(odd ? m1s : m0s);
                const uint32_t qh_bit = 1u << sb;
                const uint8_t * qs_p = bp->qs + pair * 32 + kw;
                const uint8_t * qh_p = bp->qh + kw;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t qb = qs_p[i];
                    const int q4 = (int)(odd ? (qb >> 4) : (qb & 0xFu));
                    const int q5 = q4 + ((qh_p[i] & qh_bit) ? 16 : 0);
                    s_W[rw][kw + i] = (_Float16)(ds * (float)q5 - dm);
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) s_W[rw][kw + i] = (_Float16)0.0f;
            }
            wmma_load_x_q8_tile(X, s_X, t0, T, nb_q8, b * 8 + sb, tid);
            __syncthreads();

            wmma_mma_64x64x32(s_W, s_X, c0, c1, wm, wt, lane);
            __syncthreads();
        }
    }

    wmma_store_64x64(Y, c0, c1, m0, t0, M, T, wm, wt, lane, scale_const);
}

__global__ __launch_bounds__(256)
void kernel_wmma_q6_k(
    const BlockQ6_K * __restrict__ W,
    const BlockQ8_1 * __restrict__ X,
    float * __restrict__ Y,
    int M, int K, int T, float scale_const)
{
    __shared__ _Float16 s_W[64][40];
    __shared__ _Float16 s_X[64][40];

    const int tid     = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane    = tid & 31;
    const int wm      = wave_id >> 1;
    const int wt      = wave_id & 1;
    const int m0      = blockIdx.x * 64;
    const int t0      = blockIdx.y * 64;
    const int nb_k    = K >> 8;
    const int nb_q8   = K >> 5;

    const int rw = tid >> 2;
    const int kw = (tid & 3) * 8;
    const int is_hi = (kw >= 16) ? 1 : 0;

    wmma_float8_t c0 = {0, 0, 0, 0, 0, 0, 0, 0};
    wmma_float8_t c1 = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int b = 0; b < nb_k; ++b) {
        const bool valid_row = (m0 + rw) < M;
        const BlockQ6_K * bp = valid_row ? &W[(size_t)(m0 + rw) * nb_k + b] : &W[0];
        const float d_blk    = valid_row ? fp16_to_f32(load_u16_unaligned(&bp->d)) : 0.0f;

        #pragma unroll 1
        for (int sb = 0; sb < 8; ++sb) {
            if (valid_row) {
                const int half    = sb >> 2;
                const int sub     = sb & 3;
                const int ql_base = half * 64 + (sub & 1) * 32 + kw;
                const int ql_sh   = (sub >> 1) * 4;
                const int qh_sh   = sub * 2;
                const int sc_idx  = half * 8 + sub * 2 + is_hi;
                const float dl    = d_blk * (float)bp->scales[sc_idx];
                const uint8_t * ql_p = bp->ql + ql_base;
                const uint8_t * qh_p = bp->qh + half * 32 + kw;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int q6 = (int)(((ql_p[i] >> ql_sh) & 0xFu) | (((qh_p[i] >> qh_sh) & 3u) << 4)) - 32;
                    s_W[rw][kw + i] = (_Float16)(dl * (float)q6);
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) s_W[rw][kw + i] = (_Float16)0.0f;
            }
            wmma_load_x_q8_tile(X, s_X, t0, T, nb_q8, b * 8 + sb, tid);
            __syncthreads();

            wmma_mma_64x64x32(s_W, s_X, c0, c1, wm, wt, lane);
            __syncthreads();
        }
    }

    wmma_store_64x64(Y, c0, c1, m0, t0, M, T, wm, wt, lane, scale_const);
}

template <bool PRE_SILU>
__global__ __launch_bounds__(256)
void kernel_wmma_q6_k_shortk256(
    const BlockQ6_K * __restrict__ W,
    const float * __restrict__ X,
    float * __restrict__ Y,
    int M, int T, int x_stride_floats)
{
    __shared__ _Float16 s_W[64][40];
    __shared__ _Float16 s_X[64][40];

    const int tid     = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane    = tid & 31;
    const int wm      = wave_id >> 1;
    const int wt      = wave_id & 1;
    const int m0      = blockIdx.x * 64;
    const int t0      = blockIdx.y * 64;

    const int rw = tid >> 2;
    const int kw = (tid & 3) * 8;
    const int is_hi = (kw >= 16) ? 1 : 0;

    wmma_float8_t c0 = {0, 0, 0, 0, 0, 0, 0, 0};
    wmma_float8_t c1 = {0, 0, 0, 0, 0, 0, 0, 0};

    const bool valid_row = (m0 + rw) < M;
    const BlockQ6_K * bp = valid_row ? &W[m0 + rw] : &W[0];
    const float d_blk    = valid_row ? fp16_to_f32(load_u16_unaligned(&bp->d)) : 0.0f;

    #pragma unroll 1
    for (int sb = 0; sb < 8; ++sb) {
        if (valid_row) {
            const int half    = sb >> 2;
            const int sub     = sb & 3;
            const int ql_base = half * 64 + (sub & 1) * 32 + kw;
            const int ql_sh   = (sub >> 1) * 4;
            const int qh_sh   = sub * 2;
            const int sc_idx  = half * 8 + sub * 2 + is_hi;
            const float dl    = d_blk * (float)bp->scales[sc_idx];
            const uint8_t * ql_p = bp->ql + ql_base;
            const uint8_t * qh_p = bp->qh + half * 32 + kw;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int q6 = (int)(((ql_p[i] >> ql_sh) & 0xFu) | (((qh_p[i] >> qh_sh) & 3u) << 4)) - 32;
                s_W[rw][kw + i] = (_Float16)(dl * (float)q6);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) s_W[rw][kw + i] = (_Float16)0.0f;
        }

        if (t0 + rw < T) {
            const float * xp = X + (size_t)(t0 + rw) * x_stride_floats + sb * 32 + kw;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float v = xp[i];
                if constexpr (PRE_SILU) v = silu_f32(v);
                s_X[rw][kw + i] = (_Float16)v;
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) s_X[rw][kw + i] = (_Float16)0.0f;
        }
        __syncthreads();

        wmma_mma_64x64x32(s_W, s_X, c0, c1, wm, wt, lane);
        __syncthreads();
    }

    wmma_store_64x64(Y, c0, c1, m0, t0, M, T, wm, wt, lane, 1.0f);
}

__global__ __launch_bounds__(256)
void kernel_wmma_bf16(
    const uint16_t * __restrict__ W,
    const float * __restrict__ X,
    float * __restrict__ Y,
    int M, int K, int T)
{
    __shared__ _Float16 s_W[64][40];
    __shared__ _Float16 s_X[64][40];

    const int tid     = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane    = tid & 31;
    const int wm      = wave_id >> 1;
    const int wt      = wave_id & 1;
    const int m0      = blockIdx.x * 64;
    const int t0      = blockIdx.y * 64;

    const int rw = tid >> 2;
    const int kw = (tid & 3) * 8;

    wmma_float8_t c0 = {0, 0, 0, 0, 0, 0, 0, 0};
    wmma_float8_t c1 = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int k0 = 0; k0 < K; k0 += 32) {
        if (m0 + rw < M) {
            const uint16_t * wp = W + (size_t)(m0 + rw) * K + k0 + kw;
            #pragma unroll
            for (int i = 0; i < 8; ++i) s_W[rw][kw + i] = (_Float16)bf16_to_f32(wp[i]);
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) s_W[rw][kw + i] = (_Float16)0.0f;
        }
        if (t0 + rw < T) {
            const float * xp = X + (size_t)(t0 + rw) * K + k0 + kw;
            #pragma unroll
            for (int i = 0; i < 8; ++i) s_X[rw][kw + i] = (_Float16)xp[i];
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) s_X[rw][kw + i] = (_Float16)0.0f;
        }
        __syncthreads();

        wmma_mma_64x64x32(s_W, s_X, c0, c1, wm, wt, lane);
        __syncthreads();
    }

    wmma_store_64x64(Y, c0, c1, m0, t0, M, T, wm, wt, lane, 1.0f);
}

// Hardware WMMA Q8_0 Fused Gate+Up+SwiGLU -> BlockQ8_1 (Shared Expert for T >= 16!)
// Grid: (M/32, (T+15)/16), Block: 128 threads (4 waves: 0..1=Gate, 2..3=Up)
__global__ __launch_bounds__(128)
void kernel_wmma_q8_0_swiglu_q8(
    const BlockQ8_0 * __restrict__ W_gate,
    const BlockQ8_0 * __restrict__ W_up,
    const BlockQ8_1 * __restrict__ X,
    BlockQ8_1 * __restrict__ Y_q8,
    int M, int K, int T)
{
    __shared__ _Float16 s_Wg[32][40];
    __shared__ _Float16 s_Wu[32][40];
    __shared__ _Float16 s_X[16][40];
    __shared__ float    s_g[16][32];
    __shared__ float    s_u[16][32];

    const int tid     = threadIdx.x;
    const int wave_id = tid >> 5;   // 0..3
    const int lane    = tid & 31;
    const int out_blk = blockIdx.x; // M / 32
    const int m0      = out_blk * 32;
    const int t0      = blockIdx.y * 16;
    const int nm      = min(16, T - t0);
    if (nm <= 0) return;

    const int nb     = K >> 5;
    const int nb_out = M >> 5;
    const int rw     = tid >> 2;        // 0..31
    const int kw     = (tid & 3) * 8;   // 0, 8, 16, 24
    const int tx     = tid >> 3;        // 0..15
    const int kx     = (tid & 7) * 4;   // 0..28

    const bool is_up = (wave_id >= 2);
    const int m_row  = (wave_id & 1) * 16 + (lane & 15);
    const int t_row  = lane & 15;

    wmma_float8_t acc = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int kb = 0; kb < nb; ++kb) {
        const BlockQ8_0 & bg = W_gate[(size_t)(m0 + rw) * nb + kb];
        const float dg = fp16_to_f32(bg.d);
        const BlockQ8_0 & bu = W_up[(size_t)(m0 + rw) * nb + kb];
        const float du = fp16_to_f32(bu.d);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            s_Wg[rw][kw + i] = (_Float16)(dg * (float)bg.qs[kw + i]);
            s_Wu[rw][kw + i] = (_Float16)(du * (float)bu.qs[kw + i]);
        }

        if (tx < nm) {
            const BlockQ8_1 & xb = X[(size_t)(t0 + tx) * nb + kb];
            const float dx = fp16_to_f32(xb.d);
            #pragma unroll
            for (int i = 0; i < 4; ++i) s_X[tx][kx + i] = (_Float16)(dx * (float)xb.qs[kx + i]);
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) s_X[tx][kx + i] = (_Float16)0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            const int ko = kh * 16;
            wmma_half16_t a_frag, b_frag;
            memcpy(&a_frag, is_up ? &s_Wu[m_row][ko] : &s_Wg[m_row][ko], 32);
            memcpy(&b_frag, &s_X[t_row][ko], 32);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(b_frag, a_frag, acc);
        }
        __syncthreads();
    }

    const int t_half = lane >> 4;
    if (!is_up) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) s_g[2 * i + t_half][m_row] = acc[i];
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) s_u[2 * i + t_half][m_row] = acc[i];
    }
    __syncthreads();

    for (int m = wave_id; m < nm; m += 4) {
        const float v = silu_f32(s_g[m][lane]) * s_u[m][lane];
        wave32_store_q8_1(v, Y_q8 + (size_t)(t0 + m) * nb_out + out_blk, lane);
    }
}

// Hardware WMMA Expert-Grouped IQ4_XS MoE Gate+Up+SwiGLU -> BlockQ8_1 (16 tokens/pass!)
// Grid: (M/32, n_expert), Block: 128 threads (4 waves: 0..1=Gate, 2..3=Up)
__global__ __launch_bounds__(128)
void kernel_moe_wmma_iq4_xs_swiglu_q8_grouped(
    const BlockIQ4_XS * __restrict__ W_gate,
    const BlockIQ4_XS * __restrict__ W_up,
    const BlockQ8_1 * __restrict__ X,
    const int32_t * __restrict__ exp_counts,
    const int32_t * __restrict__ exp_offsets,
    const int32_t * __restrict__ grouped_slots,
    BlockQ8_1 * __restrict__ act_q8_out,
    int M, int K, int n_used, size_t exp_byte_stride)
{
    const int exp_id = blockIdx.y;
    const int cnt = exp_counts[exp_id];
    if (cnt <= 0) return;

    __shared__ int8_t   s_lut[16];
    __shared__ int32_t  s_slots[16];
    __shared__ int32_t  s_toks[16];
    __shared__ _Float16 s_Wg[32][40];
    __shared__ _Float16 s_Wu[32][40];
    __shared__ _Float16 s_X[16][40];
    __shared__ float    s_g[16][32];
    __shared__ float    s_u[16][32];

    const int tid = threadIdx.x;
    if (tid < 16) s_lut[tid] = c_iq4nl[tid];

    const int off      = exp_offsets[exp_id];
    const int out_blk  = blockIdx.x;
    const int row_base = out_blk * 32;
    const int nb_out   = M >> 5;
    const int nb_k     = K >> 8;
    const int nb_q8    = K >> 5;
    const size_t stride_b = exp_byte_stride ? exp_byte_stride : ((size_t)M * nb_k * sizeof(BlockIQ4_XS));
    const BlockIQ4_XS * wg_exp = reinterpret_cast<const BlockIQ4_XS *>(reinterpret_cast<const uint8_t *>(W_gate) + (size_t)exp_id * stride_b);
    const BlockIQ4_XS * wu_exp = reinterpret_cast<const BlockIQ4_XS *>(reinterpret_cast<const uint8_t *>(W_up)   + (size_t)exp_id * stride_b);

    const int wave_id = tid >> 5;   // 0..3
    const int lane    = tid & 31;
    const int rw      = tid >> 2;        // 0..31
    const int is_hi   = (tid >> 1) & 1;  // 0..1 (low vs high nibble -> +0 vs +16)
    const int kw_b    = (tid & 1) * 8;   // 0 or 8 bytes inside 16-byte sub-block
    const int tx      = tid >> 3;        // 0..15
    const int kx      = (tid & 7) * 4;   // 0..28

    const bool is_up = (wave_id >= 2);
    const int m_row  = (wave_id & 1) * 16 + (lane & 15);
    const int t_row  = lane & 15;
    const int t_half = lane >> 4;

    for (int m0 = 0; m0 < cnt; m0 += 16) {
        const int nm = min(16, cnt - m0);
        if (tid < 16) {
            const int idx = min(m0 + tid, cnt - 1);
            const int sl  = grouped_slots[off + idx];
            s_slots[tid]  = sl;
            s_toks[tid]   = sl / n_used;
        }
        __syncthreads();

        wmma_float8_t acc = {0, 0, 0, 0, 0, 0, 0, 0};

        for (int b = 0; b < nb_k; ++b) {
            const BlockIQ4_XS & bg = wg_exp[(size_t)(row_base + rw) * nb_k + b];
            const BlockIQ4_XS & bu = wu_exp[(size_t)(row_base + rw) * nb_k + b];
            const uint32_t dshg = load_u32_aligned(&bg.d);
            const uint32_t slg  = load_u32_aligned(bg.scales_l);
            const float dg_blk  = fp16_to_f32((uint16_t)(dshg & 0xFFFFu));
            const uint32_t shg  = dshg >> 16;

            const uint32_t dshu = load_u32_aligned(&bu.d);
            const uint32_t slu  = load_u32_aligned(bu.scales_l);
            const float du_blk  = fp16_to_f32((uint16_t)(dshu & 0xFFFFu));
            const uint32_t shu  = dshu >> 16;

            #pragma unroll 1
            for (int sb = 0; sb < 8; ++sb) {
                const int lsg = (int)(((slg >> (4 * sb)) & 0xFu) | (((shg >> (2 * sb)) & 3u) << 4));
                const float dlg = dg_blk * (float)(lsg - 32);
                const int lsu = (int)(((slu >> (4 * sb)) & 0xFu) | (((shu >> (2 * sb)) & 3u) << 4));
                const float dlu = du_blk * (float)(lsu - 32);

                const uint8_t * qg_p = bg.qs + sb * 16 + kw_b;
                const uint8_t * qu_p = bu.qs + sb * 16 + kw_b;
                const int dst_k = is_hi * 16 + kw_b;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t qg = qg_p[i];
                    const uint32_t qu = qu_p[i];
                    const int ng = is_hi ? (qg >> 4) : (qg & 0xFu);
                    const int nu = is_hi ? (qu >> 4) : (qu & 0xFu);
                    s_Wg[rw][dst_k + i] = (_Float16)(dlg * (float)s_lut[ng]);
                    s_Wu[rw][dst_k + i] = (_Float16)(dlu * (float)s_lut[nu]);
                }

                if (tx < nm) {
                    const BlockQ8_1 & xb = X[(size_t)s_toks[tx] * nb_q8 + b * 8 + sb];
                    const float dx = fp16_to_f32(xb.d);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) s_X[tx][kx + i] = (_Float16)(dx * (float)xb.qs[kx + i]);
                } else {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) s_X[tx][kx + i] = (_Float16)0.0f;
                }
                __syncthreads();

                #pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    const int ko = kh * 16;
                    wmma_half16_t a_frag, b_frag;
                    memcpy(&a_frag, is_up ? &s_Wu[m_row][ko] : &s_Wg[m_row][ko], 32);
                    memcpy(&b_frag, &s_X[t_row][ko], 32);
                    acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(b_frag, a_frag, acc);
                }
                __syncthreads();
            }
        }

        if (!is_up) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) s_g[2 * i + t_half][m_row] = acc[i];
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) s_u[2 * i + t_half][m_row] = acc[i];
        }
        __syncthreads();

        for (int m = wave_id; m < nm; m += 4) {
            const float v = silu_f32(s_g[m][lane]) * s_u[m][lane];
            wave32_store_q8_1(v, act_q8_out + (size_t)s_slots[m] * nb_out + out_blk, lane);
        }
        __syncthreads();
    }
}

} // namespace

// ============================================================================
// Host Launch Wrappers
// ============================================================================

#define DISPATCH_T(T, FN, ...)                                     \
    switch (T) {                                                   \
        case 1: FN<1>(__VA_ARGS__); break;                         \
        case 2: FN<2>(__VA_ARGS__); break;                         \
        case 3: FN<3>(__VA_ARGS__); break;                         \
        case 4: FN<4>(__VA_ARGS__); break;                         \
        default: throw std::runtime_error("Unsupported T > 4");    \
    }

void launch_gemv_q8_0(const BlockQ8_0 * W, const BlockQ8_1 * x, float * y,
                      int M, int K, int T, float scale_const, hipStream_t stream,
                      const float * scale_per_tok) {
    if (T >= 16 && scale_per_tok == nullptr) {
        dim3 grid((M + 63) / 64, (T + 63) / 64), block(256);
        hipLaunchKernelGGL(kernel_wmma_q8_0, grid, block, 0, stream, W, x, y, M, K, T, scale_const);
        return;
    }
    // Use 1-WG-per-row 8-wave kernel when M <= 512 and K >= 2048 so all 42 WGPs stay saturated (T=1..8)!
    if (T <= 8 && M <= 512 && K >= 2048 && scale_per_tok == nullptr) {
        dim3 grid(M), block(256);
        switch (T) {
            case 1: hipLaunchKernelGGL(kernel_gemv_q8_0_smallm<1>, grid, block, 0, stream, W, x, y, M, K, scale_const); break;
            case 2: hipLaunchKernelGGL(kernel_gemv_q8_0_smallm<2>, grid, block, 0, stream, W, x, y, M, K, scale_const); break;
            case 3: hipLaunchKernelGGL(kernel_gemv_q8_0_smallm<3>, grid, block, 0, stream, W, x, y, M, K, scale_const); break;
            case 4: hipLaunchKernelGGL(kernel_gemv_q8_0_smallm<4>, grid, block, 0, stream, W, x, y, M, K, scale_const); break;
            case 5: hipLaunchKernelGGL(kernel_gemv_q8_0_smallm<5>, grid, block, 0, stream, W, x, y, M, K, scale_const); break;
            case 6: hipLaunchKernelGGL(kernel_gemv_q8_0_smallm<6>, grid, block, 0, stream, W, x, y, M, K, scale_const); break;
            case 7: hipLaunchKernelGGL(kernel_gemv_q8_0_smallm<7>, grid, block, 0, stream, W, x, y, M, K, scale_const); break;
            case 8: hipLaunchKernelGGL(kernel_gemv_q8_0_smallm<8>, grid, block, 0, stream, W, x, y, M, K, scale_const); break;
            default: throw std::runtime_error("launch_gemv_q8_0: invalid T");
        }
        return;
    }
    if (T >= 2 && T <= 8 && (K & 31) == 0) {
        dim3 grid((M + 15) / 16), block(256);
        switch (T) {
            case 2: hipLaunchKernelGGL(kernel_gemv_q8_0_lds<2>, grid, block, 0, stream, W, x, y, M, K, scale_const, scale_per_tok); break;
            case 3: hipLaunchKernelGGL(kernel_gemv_q8_0_lds<3>, grid, block, 0, stream, W, x, y, M, K, scale_const, scale_per_tok); break;
            case 4: hipLaunchKernelGGL(kernel_gemv_q8_0_lds<4>, grid, block, 0, stream, W, x, y, M, K, scale_const, scale_per_tok); break;
            case 5: hipLaunchKernelGGL(kernel_gemv_q8_0_lds<5>, grid, block, 0, stream, W, x, y, M, K, scale_const, scale_per_tok); break;
            case 6: hipLaunchKernelGGL(kernel_gemv_q8_0_lds<6>, grid, block, 0, stream, W, x, y, M, K, scale_const, scale_per_tok); break;
            case 7: hipLaunchKernelGGL(kernel_gemv_q8_0_lds<7>, grid, block, 0, stream, W, x, y, M, K, scale_const, scale_per_tok); break;
            case 8: hipLaunchKernelGGL(kernel_gemv_q8_0_lds<8>, grid, block, 0, stream, W, x, y, M, K, scale_const, scale_per_tok); break;
            default: break;
        }
        return;
    }
    if (T > 4) {
        dim3 grid((M + 7) / 8, (T + 15) / 16), block(256);
        hipLaunchKernelGGL(kernel_gemm_q8_0_batched, grid, block, 0, stream, W, x, y, M, K, T, scale_const);
        return;
    }
    dim3 grid((M + 7) / 8), block(128);
    switch (T) {
        case 1: hipLaunchKernelGGL(kernel_gemv_q8_0<1>, grid, block, 0, stream, W, x, y, M, K, scale_const, scale_per_tok); break;
        case 2: hipLaunchKernelGGL(kernel_gemv_q8_0<2>, grid, block, 0, stream, W, x, y, M, K, scale_const, scale_per_tok); break;
        case 3: hipLaunchKernelGGL(kernel_gemv_q8_0<3>, grid, block, 0, stream, W, x, y, M, K, scale_const, scale_per_tok); break;
        case 4: hipLaunchKernelGGL(kernel_gemv_q8_0<4>, grid, block, 0, stream, W, x, y, M, K, scale_const, scale_per_tok); break;
        default: throw std::runtime_error("launch_gemv_q8_0: invalid T");
    }
}

void launch_hc_up_q6_k_pre_gated(
    const BlockQ6_K * W_up, const float * lo_inject, const float * xn_f32,
    float * x_out_f32, BlockQ8_1 * x_out_q8,
    int H, int C, int T, int lo_stride, hipStream_t stream) {
    dim3 grid(H / 32, T), block(256);
    hipLaunchKernelGGL(kernel_hc_up_q6_k_pre_gated, grid, block, 0, stream,
                       W_up, lo_inject, xn_f32, x_out_f32, x_out_q8, H, C, lo_stride);
}

void launch_gemv_q5_k(const BlockQ5_K * W, const BlockQ8_1 * x, float * y,
                      int M, int K, int T, float scale_const, hipStream_t stream) {
    if (T >= 16) {
        dim3 grid((M + 63) / 64, (T + 63) / 64), block(256);
        hipLaunchKernelGGL(kernel_wmma_q5_k, grid, block, 0, stream, W, x, y, M, K, T, scale_const);
        return;
    }
    if (T <= 8 && K == 2048 && M >= 256) {
        if (T == 1) {
            dim3 grid((M + 7) / 8), block(256);
            hipLaunchKernelGGL((kernel_gemv_q5_k_k2048_lds<1, 0>), grid, block, 0, stream, W, x, y, M, scale_const);
            return;
        }
        dim3 grid((M + 31) / 32), block(256);
        switch (T) {
            case 2: hipLaunchKernelGGL((kernel_gemv_q5_k_k2048_lds<2, 2>), grid, block, 0, stream, W, x, y, M, scale_const); break;
            case 3: hipLaunchKernelGGL((kernel_gemv_q5_k_k2048_lds<3, 2>), grid, block, 0, stream, W, x, y, M, scale_const); break;
            case 4: hipLaunchKernelGGL((kernel_gemv_q5_k_k2048_lds<4, 2>), grid, block, 0, stream, W, x, y, M, scale_const); break;
            case 5: hipLaunchKernelGGL((kernel_gemv_q5_k_k2048_lds<5, 2>), grid, block, 0, stream, W, x, y, M, scale_const); break;
            case 6: hipLaunchKernelGGL((kernel_gemv_q5_k_k2048_lds<6, 2>), grid, block, 0, stream, W, x, y, M, scale_const); break;
            case 7: hipLaunchKernelGGL((kernel_gemv_q5_k_k2048_lds<7, 2>), grid, block, 0, stream, W, x, y, M, scale_const); break;
            case 8: hipLaunchKernelGGL((kernel_gemv_q5_k_k2048_lds<8, 2>), grid, block, 0, stream, W, x, y, M, scale_const); break;
            default: throw std::runtime_error("launch_gemv_q5_k: invalid T");
        }
        return;
    }
    if (T > 4) {
        dim3 grid((M + 7) / 8, (T + 15) / 16), block(256);
        hipLaunchKernelGGL(kernel_gemm_q5_k_batched, grid, block, 0, stream, W, x, y, M, K, T, scale_const);
        return;
    }
    dim3 block(128);
    switch (T) {
        case 1: hipLaunchKernelGGL(kernel_gemv_q5_k_r1<1>, dim3((M + 3) / 4), block, 0, stream, W, x, y, M, K, scale_const); break;
        case 2: hipLaunchKernelGGL(kernel_gemv_q5_k<2>,    dim3((M + 7) / 8), block, 0, stream, W, x, y, M, K, scale_const); break;
        case 3: hipLaunchKernelGGL(kernel_gemv_q5_k<3>,    dim3((M + 7) / 8), block, 0, stream, W, x, y, M, K, scale_const); break;
        case 4: hipLaunchKernelGGL(kernel_gemv_q5_k<4>,    dim3((M + 7) / 8), block, 0, stream, W, x, y, M, K, scale_const); break;
        default: throw std::runtime_error("launch_gemv_q5_k: invalid T");
    }
}

void init_quant_scratch() {
    g_qargmax_scratch.ensure();
}

void launch_gemv_q6_k(const BlockQ6_K * W, const BlockQ8_1 * x, float * y,
                      int M, int K, int T, float scale_const, hipStream_t stream) {
    if (T >= 16) {
        dim3 grid((M + 63) / 64, (T + 63) / 64), block(256);
        hipLaunchKernelGGL(kernel_wmma_q6_k, grid, block, 0, stream, W, x, y, M, K, T, scale_const);
        return;
    }
    if (T <= 8 && K == 2048 && M >= 256) {
        dim3 block(256);
        switch (T) {
            case 1: hipLaunchKernelGGL((kernel_gemv_q6_k_k2048_lds<1, false, 1>), dim3((M + 7) / 8),   block, 0, stream, W, x, y, nullptr, nullptr, M, scale_const); break;
            case 2: hipLaunchKernelGGL((kernel_gemv_q6_k_k2048_lds<2, false, 4>), dim3((M + 31) / 32), block, 0, stream, W, x, y, nullptr, nullptr, M, scale_const); break;
            case 3: hipLaunchKernelGGL((kernel_gemv_q6_k_k2048_lds<3, false, 4>), dim3((M + 31) / 32), block, 0, stream, W, x, y, nullptr, nullptr, M, scale_const); break;
            case 4: hipLaunchKernelGGL((kernel_gemv_q6_k_k2048_lds<4, false, 4>), dim3((M + 31) / 32), block, 0, stream, W, x, y, nullptr, nullptr, M, scale_const); break;
            case 5: hipLaunchKernelGGL((kernel_gemv_q6_k_k2048_lds<5, false, 4>), dim3((M + 31) / 32), block, 0, stream, W, x, y, nullptr, nullptr, M, scale_const); break;
            case 6: hipLaunchKernelGGL((kernel_gemv_q6_k_k2048_lds<6, false, 4>), dim3((M + 31) / 32), block, 0, stream, W, x, y, nullptr, nullptr, M, scale_const); break;
            case 7: hipLaunchKernelGGL((kernel_gemv_q6_k_k2048_lds<7, false, 4>), dim3((M + 31) / 32), block, 0, stream, W, x, y, nullptr, nullptr, M, scale_const); break;
            case 8: hipLaunchKernelGGL((kernel_gemv_q6_k_k2048_lds<8, false, 4>), dim3((M + 31) / 32), block, 0, stream, W, x, y, nullptr, nullptr, M, scale_const); break;
            default: throw std::runtime_error("launch_gemv_q6_k: invalid T");
        }
        return;
    }
    if (T > 4) {
        dim3 grid((M + 7) / 8, (T + 15) / 16), block(256);
        hipLaunchKernelGGL(kernel_gemm_q6_k_batched, grid, block, 0, stream, W, x, y, M, K, T, scale_const);
        return;
    }
    dim3 grid((M + 7) / 8), block(128);
    switch (T) {
        case 1: hipLaunchKernelGGL(kernel_gemv_q6_k<1>, grid, block, 0, stream, W, x, y, M, K, scale_const); break;
        case 2: hipLaunchKernelGGL(kernel_gemv_q6_k<2>, grid, block, 0, stream, W, x, y, M, K, scale_const); break;
        case 3: hipLaunchKernelGGL(kernel_gemv_q6_k<3>, grid, block, 0, stream, W, x, y, M, K, scale_const); break;
        case 4: hipLaunchKernelGGL(kernel_gemv_q6_k<4>, grid, block, 0, stream, W, x, y, M, K, scale_const); break;
        default: throw std::runtime_error("launch_gemv_q6_k: invalid T");
    }
}

void launch_gemv_q6_k_argmax(const BlockQ6_K * W, const BlockQ8_1 * x, int32_t * out_ids,
                             const int32_t * id_map, int M, int K, int T, hipStream_t stream,
                             int32_t * host_out_ids, uint32_t * host_ready_flag) {
    if (K != 2048 || T < 1 || T > 8) throw std::runtime_error("launch_gemv_q6_k_argmax: requires K==2048 and 1<=T<=8");
    g_qargmax_scratch.ensure();
    const int n_parts = (T == 1) ? ((M + 7) / 8) : ((M + 31) / 32);
    dim3 grid(n_parts), block(256);
    float   * pv = g_qargmax_scratch.part_val.as<float>();
    int32_t * pi = g_qargmax_scratch.part_id.as<int32_t>();
    switch (T) {
        case 1: hipLaunchKernelGGL((kernel_gemv_q6_k_k2048_lds<1, true, 1>), grid, block, 0, stream, W, x, nullptr, pv, pi, M, 1.0f); break;
        case 2: hipLaunchKernelGGL((kernel_gemv_q6_k_k2048_lds<2, true, 4>), grid, block, 0, stream, W, x, nullptr, pv, pi, M, 1.0f); break;
        case 3: hipLaunchKernelGGL((kernel_gemv_q6_k_k2048_lds<3, true, 4>), grid, block, 0, stream, W, x, nullptr, pv, pi, M, 1.0f); break;
        case 4: hipLaunchKernelGGL((kernel_gemv_q6_k_k2048_lds<4, true, 4>), grid, block, 0, stream, W, x, nullptr, pv, pi, M, 1.0f); break;
        case 5: hipLaunchKernelGGL((kernel_gemv_q6_k_k2048_lds<5, true, 4>), grid, block, 0, stream, W, x, nullptr, pv, pi, M, 1.0f); break;
        case 6: hipLaunchKernelGGL((kernel_gemv_q6_k_k2048_lds<6, true, 4>), grid, block, 0, stream, W, x, nullptr, pv, pi, M, 1.0f); break;
        case 7: hipLaunchKernelGGL((kernel_gemv_q6_k_k2048_lds<7, true, 4>), grid, block, 0, stream, W, x, nullptr, pv, pi, M, 1.0f); break;
        case 8: hipLaunchKernelGGL((kernel_gemv_q6_k_k2048_lds<8, true, 4>), grid, block, 0, stream, W, x, nullptr, pv, pi, M, 1.0f); break;
        default: break;
    }
    hipLaunchKernelGGL(kernel_argmax_part_finalize, dim3(T), dim3(256), 0, stream,
                       pv, pi, out_ids, id_map, n_parts, host_out_ids, host_ready_flag);
}

void launch_gemv_q4_0(const BlockQ4_0 * W, const BlockQ8_1 * x, float * y,
                      int M, int K, int T, float scale_const, hipStream_t stream) {
    if (K != 2048 || T < 1 || T > 4) throw std::runtime_error("launch_gemv_q4_0: requires K==2048 and 1<=T<=4");
    dim3 grid((M + 7) / 8), block(256);
    switch (T) {
        case 1: hipLaunchKernelGGL((kernel_gemv_q4_0_k2048_lds<1, false>), grid, block, 0, stream, W, x, y, nullptr, nullptr, M, scale_const); break;
        case 2: hipLaunchKernelGGL((kernel_gemv_q4_0_k2048_lds<2, false>), grid, block, 0, stream, W, x, y, nullptr, nullptr, M, scale_const); break;
        case 3: hipLaunchKernelGGL((kernel_gemv_q4_0_k2048_lds<3, false>), grid, block, 0, stream, W, x, y, nullptr, nullptr, M, scale_const); break;
        case 4: hipLaunchKernelGGL((kernel_gemv_q4_0_k2048_lds<4, false>), grid, block, 0, stream, W, x, y, nullptr, nullptr, M, scale_const); break;
        default: break;
    }
}

void launch_gemv_q4_0_argmax(const BlockQ4_0 * W, const BlockQ8_1 * x, int32_t * out_ids,
                             const int32_t * id_map, int M, int K, int T, hipStream_t stream,
                             int32_t * host_out_ids, uint32_t * host_ready_flag) {
    if (K != 2048 || T < 1 || T > 4) throw std::runtime_error("launch_gemv_q4_0_argmax: requires K==2048 and 1<=T<=4");
    g_qargmax_scratch.ensure();
    const int n_parts = (M + 7) / 8;
    dim3 grid(n_parts), block(256);
    float   * pv = g_qargmax_scratch.part_val.as<float>();
    int32_t * pi = g_qargmax_scratch.part_id.as<int32_t>();
    switch (T) {
        case 1: hipLaunchKernelGGL((kernel_gemv_q4_0_k2048_lds<1, true>), grid, block, 0, stream, W, x, nullptr, pv, pi, M, 1.0f); break;
        case 2: hipLaunchKernelGGL((kernel_gemv_q4_0_k2048_lds<2, true>), grid, block, 0, stream, W, x, nullptr, pv, pi, M, 1.0f); break;
        case 3: hipLaunchKernelGGL((kernel_gemv_q4_0_k2048_lds<3, true>), grid, block, 0, stream, W, x, nullptr, pv, pi, M, 1.0f); break;
        case 4: hipLaunchKernelGGL((kernel_gemv_q4_0_k2048_lds<4, true>), grid, block, 0, stream, W, x, nullptr, pv, pi, M, 1.0f); break;
        default: break;
    }
    hipLaunchKernelGGL(kernel_argmax_part_finalize, dim3(T), dim3(256), 0, stream,
                       pv, pi, out_ids, id_map, n_parts, host_out_ids, host_ready_flag);
}

void launch_gemv_q6_k_shortk256(const BlockQ6_K * W, const float * x, float * y,
                                int M, int T, int x_stride_floats, bool pre_silu, hipStream_t stream) {
    if (T >= 16) {
        dim3 grid((M + 63) / 64, (T + 63) / 64), block(256);
        if (pre_silu) {
            hipLaunchKernelGGL((kernel_wmma_q6_k_shortk256<true>), grid, block, 0, stream, W, x, y, M, T, x_stride_floats);
        } else {
            hipLaunchKernelGGL((kernel_wmma_q6_k_shortk256<false>), grid, block, 0, stream, W, x, y, M, T, x_stride_floats);
        }
        return;
    }
    if (T > 8) {
        dim3 grid((M + 7) / 8, (T + 7) / 8), block(256);
        if (pre_silu) {
            hipLaunchKernelGGL((kernel_gemm_q6_k_shortk256_batched<true>), grid, block, 0, stream, W, x, y, M, T, x_stride_floats);
        } else {
            hipLaunchKernelGGL((kernel_gemm_q6_k_shortk256_batched<false>), grid, block, 0, stream, W, x, y, M, T, x_stride_floats);
        }
        return;
    }
    dim3 grid((M + 31) / 32), block(256);
    if (pre_silu) {
        switch (T) {
            case 1: hipLaunchKernelGGL((kernel_gemv_q6_k_shortk256<1, true>), grid, block, 0, stream, W, x, y, M, x_stride_floats); break;
            case 2: hipLaunchKernelGGL((kernel_gemv_q6_k_shortk256<2, true>), grid, block, 0, stream, W, x, y, M, x_stride_floats); break;
            case 3: hipLaunchKernelGGL((kernel_gemv_q6_k_shortk256<3, true>), grid, block, 0, stream, W, x, y, M, x_stride_floats); break;
            case 4: hipLaunchKernelGGL((kernel_gemv_q6_k_shortk256<4, true>), grid, block, 0, stream, W, x, y, M, x_stride_floats); break;
            case 5: hipLaunchKernelGGL((kernel_gemv_q6_k_shortk256<5, true>), grid, block, 0, stream, W, x, y, M, x_stride_floats); break;
            case 6: hipLaunchKernelGGL((kernel_gemv_q6_k_shortk256<6, true>), grid, block, 0, stream, W, x, y, M, x_stride_floats); break;
            case 7: hipLaunchKernelGGL((kernel_gemv_q6_k_shortk256<7, true>), grid, block, 0, stream, W, x, y, M, x_stride_floats); break;
            case 8: hipLaunchKernelGGL((kernel_gemv_q6_k_shortk256<8, true>), grid, block, 0, stream, W, x, y, M, x_stride_floats); break;
            default: throw std::runtime_error("launch_gemv_q6_k_shortk256: invalid T");
        }
    } else {
        switch (T) {
            case 1: hipLaunchKernelGGL((kernel_gemv_q6_k_shortk256<1, false>), grid, block, 0, stream, W, x, y, M, x_stride_floats); break;
            case 2: hipLaunchKernelGGL((kernel_gemv_q6_k_shortk256<2, false>), grid, block, 0, stream, W, x, y, M, x_stride_floats); break;
            case 3: hipLaunchKernelGGL((kernel_gemv_q6_k_shortk256<3, false>), grid, block, 0, stream, W, x, y, M, x_stride_floats); break;
            case 4: hipLaunchKernelGGL((kernel_gemv_q6_k_shortk256<4, false>), grid, block, 0, stream, W, x, y, M, x_stride_floats); break;
            case 5: hipLaunchKernelGGL((kernel_gemv_q6_k_shortk256<5, false>), grid, block, 0, stream, W, x, y, M, x_stride_floats); break;
            case 6: hipLaunchKernelGGL((kernel_gemv_q6_k_shortk256<6, false>), grid, block, 0, stream, W, x, y, M, x_stride_floats); break;
            case 7: hipLaunchKernelGGL((kernel_gemv_q6_k_shortk256<7, false>), grid, block, 0, stream, W, x, y, M, x_stride_floats); break;
            case 8: hipLaunchKernelGGL((kernel_gemv_q6_k_shortk256<8, false>), grid, block, 0, stream, W, x, y, M, x_stride_floats); break;
            default: throw std::runtime_error("launch_gemv_q6_k_shortk256: invalid T");
        }
    }
}

void launch_gemv_q8_0_swiglu(const BlockQ8_0 * W_gate, const BlockQ8_0 * W_up, const BlockQ8_1 * x,
                             float * y_f32, BlockQ8_1 * y_q8, int M, int K, int T, hipStream_t stream) {
    if (y_q8 != nullptr && y_f32 == nullptr && T >= 16 && (M % 32) == 0) {
        dim3 grid(M / 32, (T + 15) / 16), block(128);
        hipLaunchKernelGGL(kernel_wmma_q8_0_swiglu_q8, grid, block, 0, stream,
                           W_gate, W_up, x, y_q8, M, K, T);
        return;
    }
    if (y_q8 != nullptr && (M % 32) == 0) {
        if (T >= 2 && T <= 8) {
            dim3 grid(M / 32), block(256);
            switch (T) {
                case 2: hipLaunchKernelGGL(kernel_gemv_q8_0_swiglu_q8_batched<2>, grid, block, 0, stream, W_gate, W_up, x, y_f32, y_q8, M, K); break;
                case 3: hipLaunchKernelGGL(kernel_gemv_q8_0_swiglu_q8_batched<3>, grid, block, 0, stream, W_gate, W_up, x, y_f32, y_q8, M, K); break;
                case 4: hipLaunchKernelGGL(kernel_gemv_q8_0_swiglu_q8_batched<4>, grid, block, 0, stream, W_gate, W_up, x, y_f32, y_q8, M, K); break;
                case 5: hipLaunchKernelGGL(kernel_gemv_q8_0_swiglu_q8_batched<5>, grid, block, 0, stream, W_gate, W_up, x, y_f32, y_q8, M, K); break;
                case 6: hipLaunchKernelGGL(kernel_gemv_q8_0_swiglu_q8_batched<6>, grid, block, 0, stream, W_gate, W_up, x, y_f32, y_q8, M, K); break;
                case 7: hipLaunchKernelGGL(kernel_gemv_q8_0_swiglu_q8_batched<7>, grid, block, 0, stream, W_gate, W_up, x, y_f32, y_q8, M, K); break;
                case 8: hipLaunchKernelGGL(kernel_gemv_q8_0_swiglu_q8_batched<8>, grid, block, 0, stream, W_gate, W_up, x, y_f32, y_q8, M, K); break;
                default: break;
            }
            return;
        }
        dim3 grid(M / 32, T), block(256);
        hipLaunchKernelGGL(kernel_gemv_q8_0_swiglu_q8, grid, block, 0, stream,
                           W_gate, W_up, x, y_f32, y_q8, M, K);
        return;
    }
    dim3 grid((M + 3) / 4), block(128);
    switch (T) {
        case 1: hipLaunchKernelGGL(kernel_gemv_q8_0_swiglu<1>, grid, block, 0, stream, W_gate, W_up, x, y_f32, y_q8, M, K); break;
        case 2: hipLaunchKernelGGL(kernel_gemv_q8_0_swiglu<2>, grid, block, 0, stream, W_gate, W_up, x, y_f32, y_q8, M, K); break;
        case 3: hipLaunchKernelGGL(kernel_gemv_q8_0_swiglu<3>, grid, block, 0, stream, W_gate, W_up, x, y_f32, y_q8, M, K); break;
        case 4: hipLaunchKernelGGL(kernel_gemv_q8_0_swiglu<4>, grid, block, 0, stream, W_gate, W_up, x, y_f32, y_q8, M, K); break;
        default: throw std::runtime_error("launch_gemv_q8_0_swiglu: invalid T");
    }
    if (y_q8 != nullptr && y_f32 != nullptr) {
        launch_quantize_q8_1(y_f32, y_q8, M, T, stream);
    }
}

void launch_gemv_q5_k_swiglu(const BlockQ5_K * W_gate, const BlockQ5_K * W_up, const BlockQ8_1 * x,
                             float * y_f32, BlockQ8_1 * y_q8, int M, int K, int T, hipStream_t stream) {
    if (y_q8 != nullptr && (M % 32) == 0) {
        dim3 grid(M / 32, T), block(256);
        hipLaunchKernelGGL(kernel_gemv_q5_k_swiglu_q8, grid, block, 0, stream,
                           W_gate, W_up, x, y_f32, y_q8, M, K);
        return;
    }
    dim3 grid((M + 3) / 4), block(128);
    switch (T) {
        case 1: hipLaunchKernelGGL(kernel_gemv_q5_k_swiglu<1>, grid, block, 0, stream, W_gate, W_up, x, y_f32, M, K); break;
        case 2: hipLaunchKernelGGL(kernel_gemv_q5_k_swiglu<2>, grid, block, 0, stream, W_gate, W_up, x, y_f32, M, K); break;
        case 3: hipLaunchKernelGGL(kernel_gemv_q5_k_swiglu<3>, grid, block, 0, stream, W_gate, W_up, x, y_f32, M, K); break;
        case 4: hipLaunchKernelGGL(kernel_gemv_q5_k_swiglu<4>, grid, block, 0, stream, W_gate, W_up, x, y_f32, M, K); break;
        default: throw std::runtime_error("launch_gemv_q5_k_swiglu: invalid T");
    }
    if (y_q8 != nullptr && y_f32 != nullptr) {
        launch_quantize_q8_1(y_f32, y_q8, M, T, stream);
    }
}

void launch_gemv_bf16(const uint16_t * W, const float * x, float * y,
                      int M, int K, int T, hipStream_t stream) {
    if (T >= 16) {
        dim3 grid((M + 63) / 64, (T + 63) / 64), block(256);
        hipLaunchKernelGGL(kernel_wmma_bf16, grid, block, 0, stream, W, x, y, M, K, T);
        return;
    }
    if (T > 4) {
        dim3 grid((M + 7) / 8, (T + 7) / 8), block(256);
        hipLaunchKernelGGL(kernel_gemm_bf16_batched, grid, block, 0, stream, W, x, y, M, K, T);
        return;
    }
    dim3 grid((M + 3) / 4), block(128);
    switch (T) {
        case 1: hipLaunchKernelGGL(kernel_gemv_bf16<1>, grid, block, 0, stream, W, x, y, M, K); break;
        case 2: hipLaunchKernelGGL(kernel_gemv_bf16<2>, grid, block, 0, stream, W, x, y, M, K); break;
        case 3: hipLaunchKernelGGL(kernel_gemv_bf16<3>, grid, block, 0, stream, W, x, y, M, K); break;
        case 4: hipLaunchKernelGGL(kernel_gemv_bf16<4>, grid, block, 0, stream, W, x, y, M, K); break;
        default: throw std::runtime_error("launch_gemv_bf16: invalid T");
    }
}

void launch_moe_iq4_xs_swiglu_q8(
    const BlockIQ4_XS * W_gate, const BlockIQ4_XS * W_up,
    const BlockQ8_1 * x, const int32_t * expert_ids,
    BlockQ8_1 * act_q8_out, int M, int K, int n_used, int T, hipStream_t stream) {
    dim3 grid(M / 32, n_used * T), block(256);
    hipLaunchKernelGGL(kernel_moe_iq4_xs_swiglu_q8, grid, block, 0, stream,
                       W_gate, W_up, x, expert_ids, act_q8_out, M, K, n_used);
}

void launch_moe_iq4_xs_swiglu_q8_dedup(
    const BlockIQ4_XS * W_gate, const BlockIQ4_XS * W_up,
    const BlockQ8_1 * x, const int32_t * expert_ids,
    BlockQ8_1 * act_q8_out, int M, int K, int n_used, int T, hipStream_t stream) {
    if (T == 1) {
        launch_moe_iq4_xs_swiglu_q8(W_gate, W_up, x, expert_ids, act_q8_out, M, K, n_used, 1, stream);
        return;
    }
    dim3 grid(M / 32, n_used * T), block(256);
    if (T <= 4) {
        hipLaunchKernelGGL(kernel_moe_iq4_xs_swiglu_q8_dedup<4>, grid, block, 0, stream,
                           W_gate, W_up, x, expert_ids, act_q8_out, M, K, n_used, T);
    } else if (T == 5) {
        hipLaunchKernelGGL(kernel_moe_iq4_xs_swiglu_q8_dedup<5>, grid, block, 0, stream,
                           W_gate, W_up, x, expert_ids, act_q8_out, M, K, n_used, T);
    } else {
        hipLaunchKernelGGL(kernel_moe_iq4_xs_swiglu_q8_dedup<8>, grid, block, 0, stream,
                           W_gate, W_up, x, expert_ids, act_q8_out, M, K, n_used, T);
    }
}

void launch_moe_q5_k_swiglu_q8(
    const BlockQ5_K * W_gate, const BlockQ5_K * W_up,
    const BlockQ8_1 * x, const int32_t * expert_ids,
    BlockQ8_1 * act_q8_out, int M, int K, int n_used, int T, hipStream_t stream) {
    dim3 grid(M / 32, n_used * T), block(128);
    hipLaunchKernelGGL(kernel_moe_q5_k_swiglu_q8, grid, block, 0, stream,
                       W_gate, W_up, x, expert_ids, act_q8_out, M, K, n_used);
}

void launch_moe_q4_0_swiglu_q8(
    const BlockQ4_0 * W_gate, const BlockQ4_0 * W_up,
    const BlockQ8_1 * x, const int32_t * expert_ids,
    BlockQ8_1 * act_q8_out, int M, int K, int n_used, int T, hipStream_t stream) {
    dim3 grid(M / 32, n_used * T), block(256);
    hipLaunchKernelGGL(kernel_moe_q4_0_swiglu_q8, grid, block, 0, stream,
                       W_gate, W_up, x, expert_ids, act_q8_out, M, K, n_used);
}

void launch_moe_q4_k_down_reduce(
    const BlockQ4_K * W_down, const BlockQ8_1 * act_q8,
    const int32_t * expert_ids, const float * expert_weights,
    const float * shared_out, float * out,
    int M, int K, int n_used, int T, hipStream_t stream) {
    if (K == 512 && T >= 2 && T <= 8 && T * n_used <= 64) {
        dim3 grid((M + 7) / 8), block(256);
        switch (T) {
            case 2: hipLaunchKernelGGL(kernel_moe_q4_k_down_reduce_dedup512<2>, grid, block, 0, stream, W_down, act_q8, expert_ids, expert_weights, shared_out, out, M, n_used); return;
            case 3: hipLaunchKernelGGL(kernel_moe_q4_k_down_reduce_dedup512<3>, grid, block, 0, stream, W_down, act_q8, expert_ids, expert_weights, shared_out, out, M, n_used); return;
            case 4: hipLaunchKernelGGL(kernel_moe_q4_k_down_reduce_dedup512<4>, grid, block, 0, stream, W_down, act_q8, expert_ids, expert_weights, shared_out, out, M, n_used); return;
            case 5: hipLaunchKernelGGL(kernel_moe_q4_k_down_reduce_dedup512<5>, grid, block, 0, stream, W_down, act_q8, expert_ids, expert_weights, shared_out, out, M, n_used); return;
            case 6: hipLaunchKernelGGL(kernel_moe_q4_k_down_reduce_dedup512<6>, grid, block, 0, stream, W_down, act_q8, expert_ids, expert_weights, shared_out, out, M, n_used); return;
            case 7: hipLaunchKernelGGL(kernel_moe_q4_k_down_reduce_dedup512<7>, grid, block, 0, stream, W_down, act_q8, expert_ids, expert_weights, shared_out, out, M, n_used); return;
            case 8: hipLaunchKernelGGL(kernel_moe_q4_k_down_reduce_dedup512<8>, grid, block, 0, stream, W_down, act_q8, expert_ids, expert_weights, shared_out, out, M, n_used); return;
            default: break;
        }
    }
    dim3 grid((M + 3) / 4, T), block(128);
    hipLaunchKernelGGL(kernel_moe_q4_k_down_reduce, grid, block, 0, stream,
                       W_down, act_q8, expert_ids, expert_weights, shared_out, out, M, K, n_used);
}

void launch_moe_q5_k_down_reduce(
    const BlockQ5_K * W_down, const BlockQ8_1 * act_q8,
    const int32_t * expert_ids, const float * expert_weights,
    const float * shared_out, float * out,
    int M, int K, int n_used, int T, hipStream_t stream) {
    dim3 grid((M + 3) / 4, T), block(128);
    hipLaunchKernelGGL(kernel_moe_q5_k_down_reduce, grid, block, 0, stream,
                       W_down, act_q8, expert_ids, expert_weights, shared_out, out, M, K, n_used);
}

void launch_moe_q4_0_down_reduce(
    const BlockQ4_0 * W_down, const BlockQ8_1 * act_q8,
    const int32_t * expert_ids, const float * expert_weights,
    const float * shared_out, float * out,
    int M, int K, int n_used, int T, hipStream_t stream) {
    dim3 grid((M + 3) / 4, T), block(128);
    hipLaunchKernelGGL(kernel_moe_q4_0_down_reduce, grid, block, 0, stream,
                       W_down, act_q8, expert_ids, expert_weights, shared_out, out, M, K, n_used);
}

void launch_moe_prefill_grouped(
    const BlockIQ4_XS * W_gate, const BlockIQ4_XS * W_up, const BlockQ4_K * W_down,
    const BlockQ8_1 * x_q8, const int32_t * expert_ids, const float * expert_weights,
    const float * shared_out, BlockQ8_1 * act_q8_tmp, float * out,
    int32_t * d_exp_counts, int32_t * d_exp_offsets, int32_t * d_grouped_slots,
    int M_ff, int H, int n_expert, int n_used, int T, hipStream_t stream,
    size_t exp_byte_stride)
{
    const int total_slots = T * n_used;
    // 1. Group (tok, slot) indices by expert_id on GPU (1 WG, <5 us)
    hipLaunchKernelGGL(kernel_moe_group_experts, dim3(1), dim3(256), 0, stream,
                       expert_ids, d_exp_counts, d_exp_offsets, d_grouped_slots,
                       total_slots, n_expert);
    // 2. Expert-grouped IQ4_XS Gate + Up + SwiGLU -> Q8_1 (WMMA 16-tok/pass for T >= 64!)
    if (T >= 64) {
        hipLaunchKernelGGL(kernel_moe_wmma_iq4_xs_swiglu_q8_grouped,
                           dim3(M_ff / 32, n_expert), dim3(128), 0, stream,
                           W_gate, W_up, x_q8, d_exp_counts, d_exp_offsets, d_grouped_slots,
                           act_q8_tmp, M_ff, H, n_used, exp_byte_stride);
    } else {
        hipLaunchKernelGGL(kernel_moe_iq4_xs_swiglu_q8_grouped,
                           dim3(M_ff / 32, n_expert), dim3(256), 0, stream,
                           W_gate, W_up, x_q8, d_exp_counts, d_exp_offsets, d_grouped_slots,
                           act_q8_tmp, M_ff, H, n_used, exp_byte_stride);
    }
    // 3. Initialize output from shared_out (or zeros), then atomicAdd expert-grouped Q4_K Down!
    if (shared_out != nullptr) {
        HIP_CHECK(hipMemcpyAsync(out, shared_out, (size_t)T * H * sizeof(float),
                                 hipMemcpyDeviceToDevice, stream));
    } else {
        HIP_CHECK(hipMemsetAsync(out, 0, (size_t)T * H * sizeof(float), stream));
    }
    hipLaunchKernelGGL(kernel_moe_q4_k_down_grouped_atomic,
                       dim3((H + 7) / 8, n_expert), dim3(256), 0, stream,
                       W_down, act_q8_tmp, d_exp_counts, d_exp_offsets, d_grouped_slots,
                       expert_weights, out, H, M_ff, n_used, exp_byte_stride);
}

void launch_moe_iq4_xs_swiglu_q8_ptrs(
    const BlockIQ4_XS * const * gate_ptrs, const BlockIQ4_XS * const * up_ptrs,
    const BlockQ8_1 * x, BlockQ8_1 * act_q8_out,
    int M, int K, int n_used, int T, hipStream_t stream) {
    if (T == 1 || T > 8) {
        dim3 grid(M / 32, n_used * T), block(128);
        hipLaunchKernelGGL(kernel_moe_iq4_xs_swiglu_q8_ptrs, grid, block, 0, stream,
                           gate_ptrs, up_ptrs, x, act_q8_out, M, K, n_used);
    } else if (T <= 4) {
        dim3 grid(M / 32, n_used * T), block(256);
        hipLaunchKernelGGL(kernel_moe_iq4_xs_swiglu_q8_ptrs_dedup<4>, grid, block, 0, stream,
                           gate_ptrs, up_ptrs, x, act_q8_out, M, K, n_used, T);
    } else if (T == 5) {
        dim3 grid(M / 32, n_used * T), block(256);
        hipLaunchKernelGGL(kernel_moe_iq4_xs_swiglu_q8_ptrs_dedup<5>, grid, block, 0, stream,
                           gate_ptrs, up_ptrs, x, act_q8_out, M, K, n_used, T);
    } else {
        dim3 grid(M / 32, n_used * T), block(256);
        hipLaunchKernelGGL(kernel_moe_iq4_xs_swiglu_q8_ptrs_dedup<8>, grid, block, 0, stream,
                           gate_ptrs, up_ptrs, x, act_q8_out, M, K, n_used, T);
    }
}

void launch_moe_q4_k_down_reduce_ptrs(
    const BlockQ4_K * const * down_ptrs, const BlockQ8_1 * act_q8,
    const float * expert_weights, const float * shared_out, float * out,
    int M, int K, int n_used, int T, hipStream_t stream) {
    dim3 grid((M + 3) / 4, T), block(128);
    hipLaunchKernelGGL(kernel_moe_q4_k_down_reduce_ptrs, grid, block, 0, stream,
                       down_ptrs, act_q8, expert_weights, shared_out, out, M, K, n_used);
}

void launch_moe_iq4_xs_swiglu_q8_table(
    const uint8_t * const * slab_table, size_t up_off_bytes,
    const BlockQ8_1 * x, const int32_t * expert_ids,
    BlockQ8_1 * act_q8_out,
    int M, int K, int n_used, int T, hipStream_t stream) {
    dim3 grid(M / 32, n_used * T), block(256);
    if (T == 1 || T > 8) {
        hipLaunchKernelGGL(kernel_moe_iq4_xs_swiglu_q8_table_t1, grid, block, 0, stream,
                           slab_table, up_off_bytes, x, expert_ids, act_q8_out, M, K, n_used);
    } else if (T <= 4) {
        hipLaunchKernelGGL(kernel_moe_iq4_xs_swiglu_q8_table_dedup<4>, grid, block, 0, stream,
                           slab_table, up_off_bytes, x, expert_ids, act_q8_out, M, K, n_used, T);
    } else if (T == 5) {
        hipLaunchKernelGGL(kernel_moe_iq4_xs_swiglu_q8_table_dedup<5>, grid, block, 0, stream,
                           slab_table, up_off_bytes, x, expert_ids, act_q8_out, M, K, n_used, T);
    } else {
        hipLaunchKernelGGL(kernel_moe_iq4_xs_swiglu_q8_table_dedup<8>, grid, block, 0, stream,
                           slab_table, up_off_bytes, x, expert_ids, act_q8_out, M, K, n_used, T);
    }
}

void launch_moe_q4_k_down_reduce_table(
    const uint8_t * const * slab_table, size_t down_off_bytes,
    const BlockQ8_1 * act_q8, const int32_t * expert_ids,
    const float * expert_weights, const float * shared_out, float * out,
    int M, int K, int n_used, int T, hipStream_t stream) {
    if (K == 512 && T >= 2 && T <= 8 && T * n_used <= 64) {
        dim3 grid((M + 7) / 8), block(256);
        switch (T) {
            case 2: hipLaunchKernelGGL(kernel_moe_q4_k_down_reduce_table_dedup512<2>, grid, block, 0, stream, slab_table, down_off_bytes, act_q8, expert_ids, expert_weights, shared_out, out, M, n_used); return;
            case 3: hipLaunchKernelGGL(kernel_moe_q4_k_down_reduce_table_dedup512<3>, grid, block, 0, stream, slab_table, down_off_bytes, act_q8, expert_ids, expert_weights, shared_out, out, M, n_used); return;
            case 4: hipLaunchKernelGGL(kernel_moe_q4_k_down_reduce_table_dedup512<4>, grid, block, 0, stream, slab_table, down_off_bytes, act_q8, expert_ids, expert_weights, shared_out, out, M, n_used); return;
            case 5: hipLaunchKernelGGL(kernel_moe_q4_k_down_reduce_table_dedup512<5>, grid, block, 0, stream, slab_table, down_off_bytes, act_q8, expert_ids, expert_weights, shared_out, out, M, n_used); return;
            case 6: hipLaunchKernelGGL(kernel_moe_q4_k_down_reduce_table_dedup512<6>, grid, block, 0, stream, slab_table, down_off_bytes, act_q8, expert_ids, expert_weights, shared_out, out, M, n_used); return;
            case 7: hipLaunchKernelGGL(kernel_moe_q4_k_down_reduce_table_dedup512<7>, grid, block, 0, stream, slab_table, down_off_bytes, act_q8, expert_ids, expert_weights, shared_out, out, M, n_used); return;
            case 8: hipLaunchKernelGGL(kernel_moe_q4_k_down_reduce_table_dedup512<8>, grid, block, 0, stream, slab_table, down_off_bytes, act_q8, expert_ids, expert_weights, shared_out, out, M, n_used); return;
            default: break;
        }
    }
    dim3 grid((M + 3) / 4, T), block(128);
    hipLaunchKernelGGL(kernel_moe_q4_k_down_reduce_table, grid, block, 0, stream,
                       slab_table, down_off_bytes, act_q8, expert_ids, expert_weights, shared_out, out, M, K, n_used);
}

} // namespace qwen4
