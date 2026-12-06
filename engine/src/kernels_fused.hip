#include "qwen4/kernels.hpp"
#include "qwen4/hip_check.hpp"

#include <hip/hip_fp16.h>
#include <cmath>

namespace qwen4 {

namespace {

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

__global__ __launch_bounds__(128)
void kernel_quantize_q8_1(const float * __restrict__ x, BlockQ8_1 * __restrict__ out, int n_blocks) {
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int b       = blockIdx.x * 4 + wave_id;
    if (b >= n_blocks) return;

    const float v = x[(size_t)b * 32 + lane];
    const float amax = warp_max32(fabsf(v));
    const float d = amax / 127.0f;
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q = max(-127, min(127, __float2int_rn(v * inv_d)));
    out[b].qs[lane] = (int8_t)q;
    const float q_sum = warp_sum32((float)q);
    if (lane == 0) {
        out[b].d = f32_to_fp16(d);
        out[b].s = f32_to_fp16(d * q_sum);
    }
}

// Fused RMSNorm + Weight + Optional BlockQ8_1 output (256 threads = 8 waves per row)
// Each wave handles D/8 elements (e.g. D=2048 -> 256 elems/wave = 8 Q8_1 blocks/wave, zero LDS spill!)
__global__ __launch_bounds__(256)
void kernel_rmsnorm_q8_1(
    const float * __restrict__ x,
    const float * __restrict__ w,
    float * __restrict__ out_f32,
    BlockQ8_1 * __restrict__ out_q8,
    int D, int n_groups, float eps, int w_group_stride)
{
    __shared__ float s_wave_ss[8];
    const int g   = blockIdx.x % n_groups;
    const int tok = blockIdx.x / n_groups;
    const int row_idx = tok * n_groups + g;

    const float * xr = x + (size_t)row_idx * D;
    const float * wr = w + (size_t)g * w_group_stride;

    const int wave_id = threadIdx.x >> 5; // 0..7
    const int lane    = threadIdx.x & 31;

    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += 256) {
        const float v = xr[i];
        ss += v * v;
    }
    ss = warp_sum32(ss);
    if (lane == 0) s_wave_ss[wave_id] = ss;
    __syncthreads();

    float tot_ss = 0.0f;
    if (wave_id == 0) {
        tot_ss = (lane < 8) ? s_wave_ss[lane] : 0.0f;
        tot_ss = warp_sum32(tot_ss);
        if (lane == 0) s_wave_ss[0] = rsqrtf(tot_ss / (float)D + eps);
    }
    __syncthreads();
    const float inv_rms = s_wave_ss[0];

    const int nb = D >> 5; // D / 32
    float * of = out_f32 ? (out_f32 + (size_t)row_idx * D) : nullptr;
    BlockQ8_1 * oq = out_q8 ? (out_q8 + (size_t)row_idx * nb) : nullptr;

    // Each wave quantizes its strided 32-element blocks directly!
    for (int b = wave_id; b < nb; b += 8) {
        const int idx = b * 32 + lane;
        const float y = xr[idx] * inv_rms * wr[idx];
        if (of) of[idx] = y;
        if (oq) {
            const float amax = warp_max32(fabsf(y));
            const float d = amax / 127.0f;
            const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            const int q = max(-127, min(127, __float2int_rn(y * inv_d)));
            oq[b].qs[lane] = (int8_t)q;
            const float q_sum = warp_sum32((float)q);
            if (lane == 0) {
                oq[b].d = f32_to_fp16(d);
                oq[b].s = f32_to_fp16(d * q_sum);
            }
        }
    }
}

// Fast 2-pass MoE Router:
//   Pass 1: 32 WGs x 4 waves = 128 waves (2 rows/wave = 256 experts) across all 42 WGPs! (~4 us)
//   Pass 2: 1 WG (256 threads) softmax + Top-8 renormalize (~2 us)
__global__ __launch_bounds__(128)
void kernel_router_logits(
    const float * __restrict__ W_router,
    const float * __restrict__ x,
    float * __restrict__ logits,
    int K, int n_expert)
{
    const int tok     = blockIdx.y;
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int e0      = (blockIdx.x * 4 + wave_id) * 2;
    if (e0 >= n_expert) return;
    const bool has_e1 = (e0 + 1) < n_expert;

    const float4 * x4  = reinterpret_cast<const float4 *>(x + (size_t)tok * K);
    const float4 * w0  = reinterpret_cast<const float4 *>(W_router + (size_t)e0 * K);
    const float4 * w1  = has_e1 ? reinterpret_cast<const float4 *>(W_router + (size_t)(e0 + 1) * K) : w0;
    const int K4 = K >> 2;

    float a0 = 0.0f, a1 = 0.0f;
    for (int i = lane; i < K4; i += 32) {
        const float4 xv = x4[i];
        const float4 v0 = w0[i];
        a0 += v0.x * xv.x + v0.y * xv.y + v0.z * xv.z + v0.w * xv.w;
        if (has_e1) {
            const float4 v1 = w1[i];
            a1 += v1.x * xv.x + v1.y * xv.y + v1.z * xv.z + v1.w * xv.w;
        }
    }
    a0 = warp_sum32(a0);
    if (has_e1) a1 = warp_sum32(a1);
    if (lane == 0) {
        logits[(size_t)tok * n_expert + e0] = a0;
        if (has_e1) logits[(size_t)tok * n_expert + e0 + 1] = a1;
    }
}

__global__ __launch_bounds__(256)
void kernel_router_softmax_topk8(
    const float * __restrict__ logits_in,
    int32_t * __restrict__ out_ids,
    float * __restrict__ out_weights,
    int n_expert)
{
    __shared__ float s_logits[256];
    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    const float * lt = logits_in + (size_t)tok * n_expert;

    s_logits[tid] = (tid < n_expert) ? lt[tid] : -1e30f;
    __syncthreads();

    if (tid < 32) {
        float lmax = -1e30f;
        for (int i = tid; i < n_expert; i += 32) lmax = fmaxf(lmax, s_logits[i]);
        lmax = warp_max32(lmax);

        float lsum = 0.0f;
        for (int i = tid; i < n_expert; i += 32) {
            const float p = __expf(s_logits[i] - lmax);
            s_logits[i] = p;
            lsum += p;
        }
        lsum = warp_sum32(lsum);
        const float inv_sum = 1.0f / lsum;
        for (int i = tid; i < n_expert; i += 32) s_logits[i] *= inv_sum;
    }
    __syncthreads();

    if (tid == 0) {
        int32_t top_id[8];
        float   top_w[8];
        float   w_sum = 0.0f;
        for (int k = 0; k < 8; ++k) {
            int best_i = 0;
            float best_v = -1.0f;
            for (int i = 0; i < n_expert; ++i) {
                if (s_logits[i] > best_v) { best_v = s_logits[i]; best_i = i; }
            }
            top_id[k] = best_i;
            top_w[k]  = best_v;
            w_sum    += best_v;
            s_logits[best_i] = -2.0f;
        }
        const float inv_w = (w_sum > 0.0f) ? (1.0f / w_sum) : 0.125f;
        for (int k = 0; k < 8; ++k) {
            out_ids[tok * 8 + k]     = top_id[k];
            out_weights[tok * 8 + k] = top_w[k] * inv_w;
        }
    }
}

__global__ __launch_bounds__(256)
void kernel_hc_pre(
    const float * __restrict__ h_stream,
    const float * __restrict__ alpha_pre,
    float * __restrict__ x_out,
    BlockQ8_1 * __restrict__ x_out_q8,
    int H, int C)
{
    const int tok = blockIdx.y;
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int b       = blockIdx.x * 8 + wave_id;
    const int nb      = H >> 5;
    if (b >= nb) return;

    const int idx = b * 32 + lane;
    const float * hs = h_stream + (size_t)tok * C * H;
    const float * ap = alpha_pre + (size_t)tok * C;

    float sum = 0.0f;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        if (c < C) sum += ap[c] * hs[(size_t)c * H + idx];
    }
    if (x_out) x_out[(size_t)tok * H + idx] = sum;
    if (x_out_q8) {
        const float amax = warp_max32(fabsf(sum));
        const float d = amax / 127.0f;
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q = max(-127, min(127, __float2int_rn(sum * inv_d)));
        BlockQ8_1 * dst = x_out_q8 + (size_t)tok * nb + b;
        dst->qs[lane] = (int8_t)q;
        const float q_sum = warp_sum32((float)q);
        if (lane == 0) {
            dst->d = f32_to_fp16(d);
            dst->s = f32_to_fp16(d * q_sum);
        }
    }
}

__global__ __launch_bounds__(256)
void kernel_hc_post_add(
    float * __restrict__ h_stream,
    const float * __restrict__ y_branch,
    const float * __restrict__ hc_up,
    const float * __restrict__ beta_raw,
    int H, int C)
{
    const int tok = blockIdx.y;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= H) return;

    const float yb = y_branch[(size_t)tok * H + idx];
    float * hs = h_stream + (size_t)tok * C * H;
    const float * hu = hc_up + (size_t)tok * C * H;
    const float * br = beta_raw + (size_t)tok * C;

    for (int c = 0; c < C; ++c) {
        const float gate = 2.0f / (1.0f + __expf(-br[c]));
        hs[(size_t)c * H + idx] += gate * yb + hu[(size_t)c * H + idx];
    }
}

} // namespace

void launch_quantize_q8_1(const float * x, BlockQ8_1 * out, int K, int T, hipStream_t stream) {
    const int n_blocks = (K >> 5) * T;
    dim3 grid((n_blocks + 3) / 4), block(128);
    hipLaunchKernelGGL(kernel_quantize_q8_1, grid, block, 0, stream, x, out, n_blocks);
}

void launch_rmsnorm_q8_1(
    const float * x, const float * w,
    float * out_f32, BlockQ8_1 * out_q8,
    int D, int n_groups, int T, float eps, int w_group_stride, hipStream_t stream) {
    dim3 grid(n_groups * T), block(256);
    hipLaunchKernelGGL(kernel_rmsnorm_q8_1, grid, block, 0, stream,
                       x, w, out_f32, out_q8, D, n_groups, eps, w_group_stride);
}

void launch_hc_pre(
    const float * h_stream, const float * alpha_pre,
    float * x_out, BlockQ8_1 * x_out_q8, int H, int C, int T, hipStream_t stream) {
    const int nb = H >> 5;
    dim3 grid((nb + 7) / 8, T), block(256);
    hipLaunchKernelGGL(kernel_hc_pre, grid, block, 0, stream, h_stream, alpha_pre, x_out, x_out_q8, H, C);
}

void launch_hc_post_add(
    float * h_stream, const float * y_branch, const float * hc_up, const float * beta_raw,
    int H, int C, int T, hipStream_t stream) {
    dim3 grid((H + 255) / 256, T), block(256);
    hipLaunchKernelGGL(kernel_hc_post_add, grid, block, 0, stream, h_stream, y_branch, hc_up, beta_raw, H, C);
}

void launch_moe_router_topk8(
    const float * w_router, const float * x,
    int32_t * out_ids, float * out_weights,
    int K, int n_expert, int T, hipStream_t stream) {
    // Scratch logits buffer (static device alloc of 256 * 8 floats = 8 KB; graph-capture safe!)
    static DeviceBuffer s_logits(256 * 8 * sizeof(float));
    dim3 g1((n_expert + 7) / 8, T), b1(128);
    hipLaunchKernelGGL(kernel_router_logits, g1, b1, 0, stream, w_router, x, s_logits.as<float>(), K, n_expert);
    dim3 g2(T), b2(256);
    hipLaunchKernelGGL(kernel_router_softmax_topk8, g2, b2, 0, stream, s_logits.as<float>(), out_ids, out_weights, n_expert);
}

} // namespace qwen4
