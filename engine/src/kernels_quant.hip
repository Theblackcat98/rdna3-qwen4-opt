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
    int M, int K, float scale_const)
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
        const float s0 = warp_sum32(acc0[t]) * scale_const;
        const float s1 = has_r1 ? (warp_sum32(acc1[t]) * scale_const) : 0.0f;
        if (lane == 0) {
            Y[(size_t)t * M + row0] = s0;
            if (has_r1) Y[(size_t)t * M + row0 + 1] = s1;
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
template <int T_COLS>
__global__ __launch_bounds__(256)
void kernel_gemv_q5_k_k2048_lds(
    const BlockQ5_K * __restrict__ W,
    const BlockQ8_1 * __restrict__ X,
    float * __restrict__ Y,
    int M, float scale_const)
{
    // 16 int2s per (odd, t, b): indexed by (pair * 4 + q4) -> 100% bank-conflict-free ds_load_b64!
    __shared__ int2   s_xq[2][T_COLS][8][16];
    __shared__ float2 s_xds[2][T_COLS][8][4];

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
            s_xds[odd_ld][t][b_ld][pair_ld] = make_float2(
                fp16_to_f32((uint16_t)(xds & 0xFFFFu)),
                fp16_to_f32((uint16_t)(xds >> 16)));
        }
    }
    __syncthreads();

    const int wave_id = tid >> 5;
    const int lane    = tid & 31;
    const int row     = blockIdx.x * 8 + wave_id;
    if (row >= M) return;

    const int b_half = lane >> 4;          // 0 or 1 (2 superblocks in parallel per wave!)
    const int pair   = (lane >> 2) & 3;    // 0..3
    const int q4     = lane & 3;           // 0..3 -> 8 elems
    const int pq_idx = pair * 4 + q4;
    const uint32_t sh0 = pair * 2;
    const uint32_t sh1 = sh0 + 1;
    const float q0_mask = (q4 == 0) ? 1.0f : 0.0f;

    const BlockQ5_K * w0 = W + (size_t)row * 8;

    float acc[T_COLS];
    #pragma unroll
    for (int t = 0; t < T_COLS; ++t) acc[t] = 0.0f;

    #pragma unroll 1
    for (int b = 0; b < 8; b += 2) {
        const int bi = b + b_half;
        const BlockQ5_K & blk = w0[bi];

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
        const uint2 qh = *reinterpret_cast<const uint2 *>(blk.qh + q4 * 8);

        const int a0_lo = (int)((ql.x & 0x0F0F0F0Fu) | (((qh.x >> sh0) & 0x01010101u) << 4));
        const int a0_hi = (int)((ql.y & 0x0F0F0F0Fu) | (((qh.y >> sh0) & 0x01010101u) << 4));
        const int a1_lo = (int)(((ql.x >> 4) & 0x0F0F0F0Fu) | (((qh.x >> sh1) & 0x01010101u) << 4));
        const int a1_hi = (int)(((ql.y >> 4) & 0x0F0F0F0Fu) | (((qh.y >> sh1) & 0x01010101u) << 4));

        #pragma unroll
        for (int t = 0; t < T_COLS; ++t) {
            const int2   xv0  = s_xq[0][t][bi][pq_idx];
            const int2   xv1  = s_xq[1][t][bi][pq_idx];
            const float2 xds0 = s_xds[0][t][bi][pair];
            const float2 xds1 = s_xds[1][t][bi][pair];
            const int p0 = sdot4(a0_hi, xv0.y, sdot4(a0_lo, xv0.x, 0));
            const int p1 = sdot4(a1_hi, xv1.y, sdot4(a1_lo, xv1.x, 0));
            acc[t] += (ds0 * xds0.x) * (float)p0
                    + (ds1 * xds1.x) * (float)p1
                    - (dm0 * xds0.y + dm1 * xds1.y);
        }
    }

    #pragma unroll
    for (int t = 0; t < T_COLS; ++t) {
        const float s0 = warp_sum32(acc[t]) * scale_const;
        if (lane == 0) Y[(size_t)t * M + row] = s0;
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

// ============================================================================
// 5. Wave32 Short-K Q6_K x F32 (K == 256: hc_attn_up / hc_ffn_up, fused PRE_SILU)
//    32 lanes = 1 full 256-element superblock! Zero loop, 4 rows/wave (16 rows/WG)!
// ============================================================================
template <int T_COLS, bool PRE_SILU>
__global__ __launch_bounds__(128)
void kernel_gemv_q6_k_shortk256(
    const BlockQ6_K * __restrict__ W,
    const float * __restrict__ X,
    float * __restrict__ Y,
    int M, int x_stride_floats)
{
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row0    = (blockIdx.x * 4 + wave_id) * 2;
    if (row0 >= M) return;
    const bool has_r1 = (row0 + 1) < M;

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

    // Preload X[t] into registers once (with optional PRE_SILU!)
    float4 xa[T_COLS], xb[T_COLS];
    #pragma unroll
    for (int t = 0; t < T_COLS; ++t) {
        const float * xt = X + (size_t)t * x_stride_floats;
        xa[t] = *reinterpret_cast<const float4 *>(xt + off_a);
        xb[t] = *reinterpret_cast<const float4 *>(xt + off_b);
        if constexpr (PRE_SILU) {
            xa[t].x = silu_f32(xa[t].x); xa[t].y = silu_f32(xa[t].y);
            xa[t].z = silu_f32(xa[t].z); xa[t].w = silu_f32(xa[t].w);
            xb[t].x = silu_f32(xb[t].x); xb[t].y = silu_f32(xb[t].y);
            xb[t].z = silu_f32(xb[t].z); xb[t].w = silu_f32(xb[t].w);
        }
    }

    auto dot_row = [&](int r) {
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
            float acc = da * (wa0 * xa[t].x + wa1 * xa[t].y + wa2 * xa[t].z + wa3 * xa[t].w)
                      + db * (wb0 * xb[t].x + wb1 * xb[t].y + wb2 * xb[t].z + wb3 * xb[t].w);
            acc = warp_sum32(acc);
            if (lane == 0) Y[(size_t)t * M + r] = acc;
        }
    };

    dot_row(row0);
    if (has_r1) dot_row(row0 + 1);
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
    const BlockIQ4_XS & blk, const BlockQ8_1 * xb_base, int lane, const int8_t * lut)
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
    const uint32_t b0 = (uint8_t)lut[q4 & 0xFu]
                      | ((uint32_t)(uint8_t)lut[(q4 >> 8)  & 0xFu] << 8)
                      | ((uint32_t)(uint8_t)lut[(q4 >> 16) & 0xFu] << 16)
                      | ((uint32_t)(uint8_t)lut[(q4 >> 24) & 0xFu] << 24);
    const uint32_t b1 = (uint8_t)lut[(q4 >> 4)  & 0xFu]
                      | ((uint32_t)(uint8_t)lut[(q4 >> 12) & 0xFu] << 8)
                      | ((uint32_t)(uint8_t)lut[(q4 >> 20) & 0xFu] << 16)
                      | ((uint32_t)(uint8_t)lut[(q4 >> 28) & 0xFu] << 24);

    const BlockQ8_1 & xb = xb_base[sb];
    const int x0 = load_i32_aligned(xb.qs + q);
    const int x1 = load_i32_aligned(xb.qs + q + 16);
    const int dp = sdot4((int)b1, x1, sdot4((int)b0, x0, 0));
    return (dl * fp16_to_f32(xb.d)) * (float)dp;
}

__global__ __launch_bounds__(128)
void kernel_moe_iq4_xs_swiglu_q8(
    const BlockIQ4_XS * __restrict__ W_gate,
    const BlockIQ4_XS * __restrict__ W_up,
    const BlockQ8_1 * __restrict__ X,
    const int32_t * __restrict__ expert_ids,
    BlockQ8_1 * __restrict__ act_q8_out,
    int M, int K, int n_used)
{
    __shared__ int8_t s_lut[16];
    __shared__ float  s_out[32];
    if (threadIdx.x < 16) s_lut[threadIdx.x] = c_iq4nl[threadIdx.x];
    __syncthreads();

    const int slot_global = blockIdx.y; // 0 .. T*n_used - 1
    const int tok         = slot_global / n_used;
    const int expert      = expert_ids[slot_global];
    const int out_blk     = blockIdx.x; // 0 .. M/32 - 1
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
    const BlockIQ4_XS * wg_exp = W_gate + (size_t)expert * exp_stride;
    const BlockIQ4_XS * wu_exp = W_up   + (size_t)expert * exp_stride;
    const BlockQ8_1   * xt     = X      + (size_t)tok * nb_q8;

    const int wave_id = threadIdx.x >> 5; // 0..3
    const int lane    = threadIdx.x & 31;

    // 4 waves compute 32 rows (8 rows per wave)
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

    // Wave 0 quantizes all 32 SwiGLU outputs directly to BlockQ8_1!
    if (wave_id == 0) {
        wave32_store_q8_1(s_out[lane], act_q8_out + (size_t)slot_global * nb_out + out_blk, lane);
    }
}

// ============================================================================
// 7b. Expert-Deduplicated MoE IQ4_XS Gate+Up+SwiGLU for T=2..4 verify passes!
//     Loads each unique expert's W_gate & W_up ONCE and dots against all matching
//     tokens in registers! On T=4 with ~30-50% expert overlap, saves ~30-45% MoE BW!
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
    __shared__ int8_t  s_lut[16];
    __shared__ float   s_out[MAX_T][32];
    __shared__ int32_t s_match_slots[MAX_T];
    __shared__ int32_t s_match_toks[MAX_T];
    __shared__ int32_t s_n_match;

    const int my_slot = blockIdx.y; // 0 .. T*n_used - 1
    const int total_slots = T * n_used;
    const int expert = expert_ids[my_slot];

    if (threadIdx.x < 16) s_lut[threadIdx.x] = c_iq4nl[threadIdx.x];

    if (threadIdx.x == 0) {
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
    const size_t exp_stride = (size_t)M * nb_k;
    const BlockIQ4_XS * wg_exp = W_gate + (size_t)expert * exp_stride;
    const BlockIQ4_XS * wu_exp = W_up   + (size_t)expert * exp_stride;

    const int wave_id  = threadIdx.x >> 5; // 0..7 (8 waves/WG!)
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
                      int M, int K, int T, float scale_const, hipStream_t stream) {
    // Use 1-WG-per-row 8-wave kernel when M <= 512 and K >= 2048 so all 42 WGPs stay saturated!
    if (M <= 512 && K >= 2048) {
        dim3 grid(M), block(256);
        switch (T) {
            case 1: hipLaunchKernelGGL(kernel_gemv_q8_0_smallm<1>, grid, block, 0, stream, W, x, y, M, K, scale_const); break;
            case 2: hipLaunchKernelGGL(kernel_gemv_q8_0_smallm<2>, grid, block, 0, stream, W, x, y, M, K, scale_const); break;
            case 3: hipLaunchKernelGGL(kernel_gemv_q8_0_smallm<3>, grid, block, 0, stream, W, x, y, M, K, scale_const); break;
            case 4: hipLaunchKernelGGL(kernel_gemv_q8_0_smallm<4>, grid, block, 0, stream, W, x, y, M, K, scale_const); break;
            default: throw std::runtime_error("launch_gemv_q8_0: T must be 1..4");
        }
        return;
    }
    dim3 grid((M + 7) / 8), block(128);
    switch (T) {
        case 1: hipLaunchKernelGGL(kernel_gemv_q8_0<1>, grid, block, 0, stream, W, x, y, M, K, scale_const); break;
        case 2: hipLaunchKernelGGL(kernel_gemv_q8_0<2>, grid, block, 0, stream, W, x, y, M, K, scale_const); break;
        case 3: hipLaunchKernelGGL(kernel_gemv_q8_0<3>, grid, block, 0, stream, W, x, y, M, K, scale_const); break;
        case 4: hipLaunchKernelGGL(kernel_gemv_q8_0<4>, grid, block, 0, stream, W, x, y, M, K, scale_const); break;
        default: throw std::runtime_error("launch_gemv_q8_0: T must be 1..4");
    }
}

void launch_gemv_q5_k(const BlockQ5_K * W, const BlockQ8_1 * x, float * y,
                      int M, int K, int T, float scale_const, hipStream_t stream) {
    if (K == 2048 && M >= 256) {
        dim3 grid((M + 7) / 8), block(256);
        switch (T) {
            case 1: hipLaunchKernelGGL(kernel_gemv_q5_k_k2048_lds<1>, grid, block, 0, stream, W, x, y, M, scale_const); break;
            case 2: hipLaunchKernelGGL(kernel_gemv_q5_k_k2048_lds<2>, grid, block, 0, stream, W, x, y, M, scale_const); break;
            case 3: hipLaunchKernelGGL(kernel_gemv_q5_k_k2048_lds<3>, grid, block, 0, stream, W, x, y, M, scale_const); break;
            case 4: hipLaunchKernelGGL(kernel_gemv_q5_k_k2048_lds<4>, grid, block, 0, stream, W, x, y, M, scale_const); break;
            default: throw std::runtime_error("launch_gemv_q5_k: T must be 1..4");
        }
        return;
    }
    dim3 block(128);
    switch (T) {
        case 1: hipLaunchKernelGGL(kernel_gemv_q5_k_r1<1>, dim3((M + 3) / 4), block, 0, stream, W, x, y, M, K, scale_const); break;
        case 2: hipLaunchKernelGGL(kernel_gemv_q5_k<2>,    dim3((M + 7) / 8), block, 0, stream, W, x, y, M, K, scale_const); break;
        case 3: hipLaunchKernelGGL(kernel_gemv_q5_k<3>,    dim3((M + 7) / 8), block, 0, stream, W, x, y, M, K, scale_const); break;
        case 4: hipLaunchKernelGGL(kernel_gemv_q5_k<4>,    dim3((M + 7) / 8), block, 0, stream, W, x, y, M, K, scale_const); break;
        default: throw std::runtime_error("launch_gemv_q5_k: T must be 1..4");
    }
}

void launch_gemv_q6_k(const BlockQ6_K * W, const BlockQ8_1 * x, float * y,
                      int M, int K, int T, float scale_const, hipStream_t stream) {
    dim3 grid((M + 7) / 8), block(128);
    switch (T) {
        case 1: hipLaunchKernelGGL(kernel_gemv_q6_k<1>, grid, block, 0, stream, W, x, y, M, K, scale_const); break;
        case 2: hipLaunchKernelGGL(kernel_gemv_q6_k<2>, grid, block, 0, stream, W, x, y, M, K, scale_const); break;
        case 3: hipLaunchKernelGGL(kernel_gemv_q6_k<3>, grid, block, 0, stream, W, x, y, M, K, scale_const); break;
        case 4: hipLaunchKernelGGL(kernel_gemv_q6_k<4>, grid, block, 0, stream, W, x, y, M, K, scale_const); break;
        default: throw std::runtime_error("launch_gemv_q6_k: T must be 1..4");
    }
}

void launch_gemv_q6_k_shortk256(const BlockQ6_K * W, const float * x, float * y,
                                int M, int T, int x_stride_floats, bool pre_silu, hipStream_t stream) {
    dim3 grid((M + 7) / 8), block(128);
    if (pre_silu) {
        switch (T) {
            case 1: hipLaunchKernelGGL((kernel_gemv_q6_k_shortk256<1, true>), grid, block, 0, stream, W, x, y, M, x_stride_floats); break;
            case 2: hipLaunchKernelGGL((kernel_gemv_q6_k_shortk256<2, true>), grid, block, 0, stream, W, x, y, M, x_stride_floats); break;
            case 3: hipLaunchKernelGGL((kernel_gemv_q6_k_shortk256<3, true>), grid, block, 0, stream, W, x, y, M, x_stride_floats); break;
            case 4: hipLaunchKernelGGL((kernel_gemv_q6_k_shortk256<4, true>), grid, block, 0, stream, W, x, y, M, x_stride_floats); break;
            default: throw std::runtime_error("launch_gemv_q6_k_shortk256: T must be 1..4");
        }
    } else {
        switch (T) {
            case 1: hipLaunchKernelGGL((kernel_gemv_q6_k_shortk256<1, false>), grid, block, 0, stream, W, x, y, M, x_stride_floats); break;
            case 2: hipLaunchKernelGGL((kernel_gemv_q6_k_shortk256<2, false>), grid, block, 0, stream, W, x, y, M, x_stride_floats); break;
            case 3: hipLaunchKernelGGL((kernel_gemv_q6_k_shortk256<3, false>), grid, block, 0, stream, W, x, y, M, x_stride_floats); break;
            case 4: hipLaunchKernelGGL((kernel_gemv_q6_k_shortk256<4, false>), grid, block, 0, stream, W, x, y, M, x_stride_floats); break;
            default: throw std::runtime_error("launch_gemv_q6_k_shortk256: T must be 1..4");
        }
    }
}

void launch_gemv_q8_0_swiglu(const BlockQ8_0 * W_gate, const BlockQ8_0 * W_up, const BlockQ8_1 * x,
                             float * y_f32, BlockQ8_1 * y_q8, int M, int K, int T, hipStream_t stream) {
    if (y_q8 != nullptr && (M % 32) == 0) {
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
        default: throw std::runtime_error("launch_gemv_q8_0_swiglu: T must be 1..4");
    }
    if (y_q8 != nullptr && y_f32 != nullptr) {
        launch_quantize_q8_1(y_f32, y_q8, M, T, stream);
    }
}

void launch_gemv_q5_k_swiglu(const BlockQ5_K * W_gate, const BlockQ5_K * W_up, const BlockQ8_1 * x,
                             float * y_f32, BlockQ8_1 * y_q8, int M, int K, int T, hipStream_t stream) {
    dim3 grid((M + 3) / 4), block(128);
    switch (T) {
        case 1: hipLaunchKernelGGL(kernel_gemv_q5_k_swiglu<1>, grid, block, 0, stream, W_gate, W_up, x, y_f32, M, K); break;
        case 2: hipLaunchKernelGGL(kernel_gemv_q5_k_swiglu<2>, grid, block, 0, stream, W_gate, W_up, x, y_f32, M, K); break;
        case 3: hipLaunchKernelGGL(kernel_gemv_q5_k_swiglu<3>, grid, block, 0, stream, W_gate, W_up, x, y_f32, M, K); break;
        case 4: hipLaunchKernelGGL(kernel_gemv_q5_k_swiglu<4>, grid, block, 0, stream, W_gate, W_up, x, y_f32, M, K); break;
        default: throw std::runtime_error("launch_gemv_q5_k_swiglu: T must be 1..4");
    }
    if (y_q8 != nullptr && y_f32 != nullptr) {
        launch_quantize_q8_1(y_f32, y_q8, M, T, stream);
    }
}

void launch_gemv_bf16(const uint16_t * W, const float * x, float * y,
                      int M, int K, int T, hipStream_t stream) {
    dim3 grid((M + 3) / 4), block(128);
    switch (T) {
        case 1: hipLaunchKernelGGL(kernel_gemv_bf16<1>, grid, block, 0, stream, W, x, y, M, K); break;
        case 2: hipLaunchKernelGGL(kernel_gemv_bf16<2>, grid, block, 0, stream, W, x, y, M, K); break;
        case 3: hipLaunchKernelGGL(kernel_gemv_bf16<3>, grid, block, 0, stream, W, x, y, M, K); break;
        case 4: hipLaunchKernelGGL(kernel_gemv_bf16<4>, grid, block, 0, stream, W, x, y, M, K); break;
        default: throw std::runtime_error("launch_gemv_bf16: T must be 1..4");
    }
}

void launch_moe_iq4_xs_swiglu_q8(
    const BlockIQ4_XS * W_gate, const BlockIQ4_XS * W_up,
    const BlockQ8_1 * x, const int32_t * expert_ids,
    BlockQ8_1 * act_q8_out, int M, int K, int n_used, int T, hipStream_t stream) {
    dim3 grid(M / 32, n_used * T), block(128);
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
    hipLaunchKernelGGL(kernel_moe_iq4_xs_swiglu_q8_dedup<4>, grid, block, 0, stream,
                       W_gate, W_up, x, expert_ids, act_q8_out, M, K, n_used, T);
}

void launch_moe_q5_k_swiglu_q8(
    const BlockQ5_K * W_gate, const BlockQ5_K * W_up,
    const BlockQ8_1 * x, const int32_t * expert_ids,
    BlockQ8_1 * act_q8_out, int M, int K, int n_used, int T, hipStream_t stream) {
    dim3 grid(M / 32, n_used * T), block(128);
    hipLaunchKernelGGL(kernel_moe_q5_k_swiglu_q8, grid, block, 0, stream,
                       W_gate, W_up, x, expert_ids, act_q8_out, M, K, n_used);
}

void launch_moe_q4_k_down_reduce(
    const BlockQ4_K * W_down, const BlockQ8_1 * act_q8,
    const int32_t * expert_ids, const float * expert_weights,
    const float * shared_out, float * out,
    int M, int K, int n_used, int T, hipStream_t stream) {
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

void launch_moe_iq4_xs_swiglu_q8_ptrs(
    const BlockIQ4_XS * const * gate_ptrs, const BlockIQ4_XS * const * up_ptrs,
    const BlockQ8_1 * x, BlockQ8_1 * act_q8_out,
    int M, int K, int n_used, int T, hipStream_t stream) {
    if (T == 1) {
        dim3 grid(M / 32, n_used), block(128);
        hipLaunchKernelGGL(kernel_moe_iq4_xs_swiglu_q8_ptrs, grid, block, 0, stream,
                           gate_ptrs, up_ptrs, x, act_q8_out, M, K, n_used);
    } else {
        dim3 grid(M / 32, n_used * T), block(256);
        hipLaunchKernelGGL(kernel_moe_iq4_xs_swiglu_q8_ptrs_dedup<4>, grid, block, 0, stream,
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

} // namespace qwen4
