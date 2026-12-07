#include "qwen4/dflash2.hpp"
#include "qwen4/hip_check.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstdint>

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
    v += __shfl_xor(v, 8,  32);
    v += __shfl_xor(v, 4,  32);
    v += __shfl_xor(v, 2,  32);
    v += __shfl_xor(v, 1,  32);
    return v;
}

__device__ __forceinline__ float warp_max32(float v) {
    v = fmaxf(v, __shfl_xor(v, 16, 32));
    v = fmaxf(v, __shfl_xor(v, 8,  32));
    v = fmaxf(v, __shfl_xor(v, 4,  32));
    v = fmaxf(v, __shfl_xor(v, 2,  32));
    v = fmaxf(v, __shfl_xor(v, 1,  32));
    return v;
}

__device__ __forceinline__ void wave32_store_q8_1(float v, BlockQ8_1 * dst, int lane) {
    const float amax = warp_max32(fabsf(v));
    const float d    = amax * (1.0f / 127.0f);
    const float id   = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q      = max(-127, min(127, __float2int_rn(v * id)));
    dst->qs[lane]    = (int8_t)q;
    const float s    = warp_sum32((float)q) * d;
    if (lane == 0) {
        dst->d = f32_to_fp16(d);
        dst->s = f32_to_fp16(s);
    }
}

// 1. Capture Qwen4 HC stream mean: 0.25 * sum_{c=0..3} res_hc[t, c, h] -> taps[t, tap_idx, h]
__global__ __launch_bounds__(256)
void kernel_hc_stream_mean(
    const float * __restrict__ res_hc,
    float * __restrict__ taps_out,
    int H, int n_taps, int tap_idx)
{
    const int h = blockIdx.x * 256 + threadIdx.x;
    const int t = blockIdx.y;
    if (h >= H) return;
    const float * src = res_hc + (size_t)t * 4 * H + h;
    const float mean = 0.25f * (src[0] + src[H] + src[2 * H] + src[3 * H]);
    taps_out[((size_t)t * n_taps + tap_idx) * H + h] = mean;
}

// 2. DFlash2 Grouped Dynamic Causal Conv (exact match to dflash2.cpp::build_dflash2_conv):
//    out[t, c] = sum_{tap=0..min(kernel_size-1, t)} (dyn[t, side, tap, c/group_size] + base[side, tap, c]) * hidden[t-tap, c]
//    Optionally adds residual[t, c] (for side==1) and/or fuses BlockQ8_1 quantization (for side==0)!
//    Grid: (H / 128, B), Block: 128 (4 Wave32s, 1 wave per 32-element BlockQ8_1!)
__global__ __launch_bounds__(128)
void kernel_dflash2_conv(
    const float * __restrict__ hidden,
    const float * __restrict__ dyn,
    const float * __restrict__ base,
    const float * __restrict__ residual,
    float * __restrict__ out_f32,
    BlockQ8_1 * __restrict__ out_q8,
    int B, int H, int kernel_size, int group_size, int side)
{
    const int wave_id = threadIdx.x >> 5; // 0..3
    const int lane    = threadIdx.x & 31;
    const int blk32   = blockIdx.x * 4 + wave_id;
    const int c       = blk32 * 32 + lane;
    const int t       = blockIdx.y;
    if (c >= H || t >= B) return;

    const int n_groups = H / group_size;
    const int grp      = c / group_size;
    const int n_taps   = min(kernel_size, t + 1);

    float acc = 0.0f;
    for (int tap = 0; tap < n_taps; ++tap) {
        const size_t dyn_idx  = (((size_t)t * 2 + side) * kernel_size + tap) * n_groups + grp;
        const size_t base_idx = ((size_t)side * kernel_size + tap) * H + c;
        const float w = dyn[dyn_idx] + base[base_idx];
        acc += w * hidden[(size_t)(t - tap) * H + c];
    }
    if (residual != nullptr) {
        acc += residual[(size_t)t * H + c];
    }
    if (out_f32 != nullptr) {
        out_f32[(size_t)t * H + c] = acc;
    }
    if (out_q8 != nullptr) {
        wave32_store_q8_1(acc, out_q8 + (size_t)t * (H >> 5) + blk32, lane);
    }
}

// Helper: 128-thread per-head RMSNorm + NeoX RoPE (head_dim == 128, rope_dim == 128)
__device__ __forceinline__ void rmsnorm_rope_neox_128(
    const float * __restrict__ in_head,
    const float * __restrict__ norm_w,
    float * __restrict__ s_buf, // [128] shared
    int tid, int pos, float rope_base, float eps)
{
    const float x = in_head[tid];
    const int wave = tid >> 5;
    const int lane = tid & 31;

    float wsum = warp_sum32(x * x);
    __shared__ float s_part[4];
    if (lane == 0) s_part[wave] = wsum;
    __syncthreads();

    const float ss = s_part[0] + s_part[1] + s_part[2] + s_part[3];
    const float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + eps);
    s_buf[tid] = x * inv_rms * norm_w[tid];
    __syncthreads();

    if (tid < 64) {
        const float freq = __powf(rope_base, -(2.0f * (float)tid) * (1.0f / 128.0f));
        const float ang  = (float)pos * freq;
        float s, c;
        __sincosf(ang, &s, &c);
        const float x0 = s_buf[tid];
        const float x1 = s_buf[tid + 64];
        s_buf[tid]      = x0 * c - x1 * s;
        s_buf[tid + 64] = x0 * s + x1 * c;
    }
    __syncthreads();
}

// 3. KV Inject Prep & Store into FP16 SWA Ring Buffer:
//    Grid: (n_head_kv, T), Block: 128
__global__ __launch_bounds__(128)
void kernel_dflash2_kv_prep_store(
    const float * __restrict__ k_in,
    const float * __restrict__ v_in,
    const float * __restrict__ k_norm_w,
    uint16_t * __restrict__ k_ring_f16,
    uint16_t * __restrict__ v_ring_f16,
    int pos0, int n_head_kv, int swa_window, float rope_base, float eps)
{
    __shared__ float s_k[128];
    const int h   = blockIdx.x;
    const int t   = blockIdx.y;
    const int tid = threadIdx.x; // 0..127

    const int pos  = pos0 + t;
    const int slot = pos % swa_window;
    const size_t in_off  = ((size_t)t * n_head_kv + h) * 128;
    const size_t dst_off = ((size_t)slot * n_head_kv + h) * 128 + tid;

    rmsnorm_rope_neox_128(k_in + in_off, k_norm_w, s_k, tid, pos, rope_base, eps);
    k_ring_f16[dst_off] = f32_to_fp16(s_k[tid]);
    v_ring_f16[dst_off] = f32_to_fp16(v_in[in_off + tid]);
}

// 4. Block Q & K RMSNorm + NeoX RoPE in-place:
//    Grid: (n_head + n_head_kv, B), Block: 128
__global__ __launch_bounds__(128)
void kernel_dflash2_qkv_prep(
    float * __restrict__ q_io,
    float * __restrict__ k_io,
    const float * __restrict__ q_norm_w,
    const float * __restrict__ k_norm_w,
    int pos0, int n_head, int n_head_kv, float rope_base, float eps)
{
    __shared__ float s_buf[128];
    const int bh  = blockIdx.x;
    const int t   = blockIdx.y;
    const int tid = threadIdx.x;
    const int pos = pos0 + t;

    if (bh < n_head) {
        float * ptr = q_io + ((size_t)t * n_head + bh) * 128;
        rmsnorm_rope_neox_128(ptr, q_norm_w, s_buf, tid, pos, rope_base, eps);
        ptr[tid] = s_buf[tid];
    } else {
        const int kh = bh - n_head;
        float * ptr = k_io + ((size_t)t * n_head_kv + kh) * 128;
        rmsnorm_rope_neox_128(ptr, k_norm_w, s_buf, tid, pos, rope_base, eps);
        ptr[tid] = s_buf[tid];
    }
}

// 5. DFlash2 Causal/Non-Causal SWA-2048 Flash Attention -> BlockQ8_1[B, n_head * 4]:
//    Attends over ring KV [max(kv_valid_start, q_pos - swa_window + 1) .. pos0 - 1] + current block [0 .. s_end]!
//    Grid: (n_head, B), Block: 128 (4 Wave32s -> 1 thread per head_dim d=0..127 -> direct wave32_store_q8_1!)
__global__ __launch_bounds__(128)
void kernel_dflash2_causal_swa_attn(
    const float * __restrict__ q_blk,
    const float * __restrict__ k_blk,
    const float * __restrict__ v_blk,
    const uint16_t * __restrict__ k_ring_f16,
    const uint16_t * __restrict__ v_ring_f16,
    BlockQ8_1 * __restrict__ out_q8,
    int pos0, int kv_valid_start, int B,
    int n_head, int n_head_kv, int swa_window, int causal)
{
    __shared__ float s_part[4];
    const int h     = blockIdx.x;       // 0..15
    const int t     = blockIdx.y;       // 0..B-1
    const int tid   = threadIdx.x;      // 0..127 (head_dim)
    const int wave  = tid >> 5;         // 0..3
    const int lane  = tid & 31;         // 0..31
    const int gqa   = n_head / n_head_kv;
    const int kh    = h / gqa;          // 0..1

    const float scale = 0.08838834764831845f; // 1.0f / sqrtf(128.0f)
    const float qv    = q_blk[((size_t)t * n_head + h) * 128 + tid] * scale;

    const int q_pos = pos0 + t;
    const int k_min = max(kv_valid_start, max(0, q_pos - swa_window + 1));
    const int k_end = pos0; // exclusive upper bound in ring KV

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    float o_acc = 0.0f;

    // A. Injected context K/V in FP16 ring buffer
    for (int kp = k_min; kp < k_end; ++kp) {
        const int slot = kp % swa_window;
        const size_t koff = ((size_t)slot * n_head_kv + kh) * 128 + tid;
        const float kv = fp16_to_f32(k_ring_f16[koff]);
        float psum = warp_sum32(qv * kv);
        if (lane == 0) s_part[wave] = psum;
        __syncthreads();
        const float score = s_part[0] + s_part[1] + s_part[2] + s_part[3];
        __syncthreads();

        const float m_new = fmaxf(m_max, score);
        const float exp_old = (m_max == -FLT_MAX) ? 0.0f : __expf(m_max - m_new);
        const float exp_cur = __expf(score - m_new);
        const float vv = fp16_to_f32(v_ring_f16[koff]);
        o_acc = o_acc * exp_old + exp_cur * vv;
        l_sum = l_sum * exp_old + exp_cur;
        m_max = m_new;
    }

    // B. Current noise block K/V (causal: 0..t, non-causal: 0..B-1)
    const int s_end = causal ? (t + 1) : B;
    for (int s = 0; s < s_end; ++s) {
        const size_t boff = ((size_t)s * n_head_kv + kh) * 128 + tid;
        const float kv = k_blk[boff];
        float psum = warp_sum32(qv * kv);
        if (lane == 0) s_part[wave] = psum;
        __syncthreads();
        const float score = s_part[0] + s_part[1] + s_part[2] + s_part[3];
        __syncthreads();

        const float m_new = fmaxf(m_max, score);
        const float exp_old = (m_max == -FLT_MAX) ? 0.0f : __expf(m_max - m_new);
        const float exp_cur = __expf(score - m_new);
        const float vv = v_blk[boff];
        o_acc = o_acc * exp_old + exp_cur * vv;
        l_sum = l_sum * exp_old + exp_cur;
        m_max = m_new;
    }

    const float out_val = (l_sum > 0.0f) ? (o_acc / l_sum) : 0.0f;
    wave32_store_q8_1(out_val, out_q8 + ((size_t)t * n_head + h) * 4 + wave, lane);
}

// 6. 100% Exact 2-Stage Top-16 Extraction on Logits [M_pred, V] (~12 us for V=248320!)
//    Stage 1: Grid (64, M_pred), Block 256 -> each WG finds exact top-16 in its V/64 chunk.
__global__ __launch_bounds__(256)
void kernel_top16_stage1(
    const float * __restrict__ logits,
    int V,
    float * __restrict__ s1_vals,
    int32_t * __restrict__ s1_ids)
{
    __shared__ float   sh_v[8];
    __shared__ int32_t sh_i[8];

    const int row   = blockIdx.y;
    const int blk   = blockIdx.x; // 0..63
    const int tid   = threadIdx.x;
    const int wave  = tid >> 5;
    const int lane  = tid & 31;

    const float * rptr = logits + (size_t)row * V;
    const int stride = 64 * 256; // 16384
    const int start  = blk * 256 + tid;

    // Load <= 16 elements into registers (248320 / 16384 = 15.16 -> max 16 elements/thread!)
    float   lv[16];
    int32_t li[16];
    int n_loc = 0;
    for (int idx = start; idx < V && n_loc < 16; idx += stride) {
        lv[n_loc] = rptr[idx];
        li[n_loc] = idx;
        ++n_loc;
    }

    float * out_v   = s1_vals + ((size_t)row * 64 + blk) * 16;
    int32_t * out_i = s1_ids  + ((size_t)row * 64 + blk) * 16;

    for (int k = 0; k < 16; ++k) {
        float   bv = -FLT_MAX;
        int32_t bi = -1;
        int     bj = -1;
        for (int j = 0; j < n_loc; ++j) {
            if (lv[j] > bv || (lv[j] == bv && li[j] > bi)) {
                bv = lv[j];
                bi = li[j];
                bj = j;
            }
        }
        // Warp-level argmax
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   ov = __shfl_xor(bv, off, 32);
            const int32_t oi = __shfl_xor(bi, off, 32);
            if (ov > bv || (ov == bv && oi > bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            sh_v[wave] = bv;
            sh_i[wave] = bi;
        }
        __syncthreads();

        float   wv = -FLT_MAX;
        int32_t wi = -1;
        if (tid < 8) { wv = sh_v[tid]; wi = sh_i[tid]; }
        if (wave == 0) {
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float   ov = __shfl_xor(wv, off, 32);
                const int32_t oi = __shfl_xor(wi, off, 32);
                if (ov > wv || (ov == wv && oi > wi)) { wv = ov; wi = oi; }
            }
            if (lane == 0) {
                sh_v[0] = wv;
                sh_i[0] = wi;
                out_v[k] = wv;
                out_i[k] = wi;
            }
        }
        __syncthreads();

        const int32_t winner = sh_i[0];
        if (bj >= 0 && li[bj] == winner) {
            lv[bj] = -FLT_MAX;
        }
        __syncthreads();
    }
}

// Stage 2: Grid (1, M_pred), Block 256 -> exact global Top-16 from 64*16 = 1024 candidates (4/thread)
__global__ __launch_bounds__(256)
void kernel_top16_stage2(
    const float * __restrict__ s1_vals,
    const int32_t * __restrict__ s1_ids,
    const int32_t * __restrict__ id_map,
    int32_t * __restrict__ out_ids,
    float * __restrict__ out_vals)
{
    __shared__ float   sh_v[8];
    __shared__ int32_t sh_i[8];

    const int row  = blockIdx.y;
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const float *   sv = s1_vals + (size_t)row * 1024;
    const int32_t * si = s1_ids  + (size_t)row * 1024;

    float   lv[4];
    int32_t li[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        lv[j] = sv[tid + j * 256];
        li[j] = si[tid + j * 256];
    }

    int32_t * dst_i = out_ids  + (size_t)row * 16;
    float *   dst_v = out_vals + (size_t)row * 16;

    for (int k = 0; k < 16; ++k) {
        float   bv = -FLT_MAX;
        int32_t bi = -1;
        int     bj = -1;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (lv[j] > bv || (lv[j] == bv && li[j] > bi)) {
                bv = lv[j];
                bi = li[j];
                bj = j;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   ov = __shfl_xor(bv, off, 32);
            const int32_t oi = __shfl_xor(bi, off, 32);
            if (ov > bv || (ov == bv && oi > bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { sh_v[wave] = bv; sh_i[wave] = bi; }
        __syncthreads();

        float   wv = -FLT_MAX;
        int32_t wi = -1;
        if (tid < 8) { wv = sh_v[tid]; wi = sh_i[tid]; }
        if (wave == 0) {
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float   ov = __shfl_xor(wv, off, 32);
                const int32_t oi = __shfl_xor(wi, off, 32);
                if (ov > wv || (ov == wv && oi > wi)) { wv = ov; wi = oi; }
            }
            if (lane == 0) {
                sh_v[0] = wv;
                sh_i[0] = wi;
                dst_v[k] = wv;
                dst_i[k] = (id_map && wi >= 0) ? id_map[wi] : wi;
            }
        }
        __syncthreads();

        const int32_t winner = sh_i[0];
        if (bj >= 0 && li[bj] == winner) {
            lv[bj] = -FLT_MAX;
        }
        __syncthreads();
    }
}

} // namespace

void launch_hc_stream_mean(
    const float * res_hc, float * taps_out,
    int T, int H, int n_taps, int tap_idx, hipStream_t stream)
{
    hipLaunchKernelGGL(kernel_hc_stream_mean, dim3((H + 255) / 256, T), dim3(256), 0, stream,
                       res_hc, taps_out, H, n_taps, tap_idx);
}

void launch_dflash2_conv(
    const float * hidden, const float * dyn, const float * base,
    const float * residual, float * out_f32, BlockQ8_1 * out_q8,
    int B, int H, int kernel_size, int group_size, int side, hipStream_t stream)
{
    hipLaunchKernelGGL(kernel_dflash2_conv, dim3((H + 127) / 128, B), dim3(128), 0, stream,
                       hidden, dyn, base, residual, out_f32, out_q8, B, H, kernel_size, group_size, side);
}

void launch_dflash2_kv_prep_store(
    const float * k_in, const float * v_in, const float * k_norm_w,
    uint16_t * k_ring_f16, uint16_t * v_ring_f16,
    int pos0, int T, int n_head_kv, int /*head_dim*/, int swa_window,
    float rope_base, float eps, hipStream_t stream)
{
    hipLaunchKernelGGL(kernel_dflash2_kv_prep_store, dim3(n_head_kv, T), dim3(128), 0, stream,
                       k_in, v_in, k_norm_w, k_ring_f16, v_ring_f16, pos0, n_head_kv, swa_window, rope_base, eps);
}

void launch_dflash2_qkv_prep(
    float * q_io, float * k_io,
    const float * q_norm_w, const float * k_norm_w,
    int pos0, int B, int n_head, int n_head_kv, int /*head_dim*/,
    float rope_base, float eps, hipStream_t stream)
{
    hipLaunchKernelGGL(kernel_dflash2_qkv_prep, dim3(n_head + n_head_kv, B), dim3(128), 0, stream,
                       q_io, k_io, q_norm_w, k_norm_w, pos0, n_head, n_head_kv, rope_base, eps);
}

void launch_dflash2_causal_swa_attn(
    const float * q_blk, const float * k_blk, const float * v_blk,
    const uint16_t * k_ring_f16, const uint16_t * v_ring_f16,
    BlockQ8_1 * out_q8,
    int pos0, int kv_valid_start, int B,
    int n_head, int n_head_kv, int /*head_dim*/, int swa_window, bool causal,
    hipStream_t stream)
{
    hipLaunchKernelGGL(kernel_dflash2_causal_swa_attn, dim3(n_head, B), dim3(128), 0, stream,
                       q_blk, k_blk, v_blk, k_ring_f16, v_ring_f16, out_q8,
                       pos0, kv_valid_start, B, n_head, n_head_kv, swa_window, causal ? 1 : 0);
}

void launch_dflash2_top16_logits(
    const float * logits, int V, int M_pred, const int32_t * id_map,
    float * stage1_vals, int32_t * stage1_ids,
    int32_t * out_ids, float * out_vals, hipStream_t stream)
{
    hipLaunchKernelGGL(kernel_top16_stage1, dim3(64, M_pred), dim3(256), 0, stream,
                       logits, V, stage1_vals, stage1_ids);
    hipLaunchKernelGGL(kernel_top16_stage2, dim3(1, M_pred), dim3(256), 0, stream,
                       stage1_vals, stage1_ids, id_map, out_ids, out_vals);
}

} // namespace qwen4
