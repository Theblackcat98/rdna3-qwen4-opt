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
void kernel_quantize_q8_1(
    const float * __restrict__ x, BlockQ8_1 * __restrict__ out,
    int K, int T, int x_stride_floats, bool pre_silu)
{
    const int nb_tok  = K >> 5;
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int b_glob  = blockIdx.x * 4 + wave_id;
    if (b_glob >= nb_tok * T) return;

    const int tok = b_glob / nb_tok;
    const int b   = b_glob - tok * nb_tok;
    float v = x[(size_t)tok * x_stride_floats + b * 32 + lane];
    if (pre_silu) {
        v = v / (1.0f + __expf(-v));
    }
    const float amax = warp_max32(fabsf(v));
    const float d = amax / 127.0f;
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q = max(-127, min(127, __float2int_rn(v * inv_d)));
    out[b_glob].qs[lane] = (int8_t)q;
    const float q_sum = warp_sum32((float)q);
    if (lane == 0) {
        out[b_glob].d = f32_to_fp16(d);
        out[b_glob].s = f32_to_fp16(d * q_sum);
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

__global__ __launch_bounds__(128)
void kernel_router_logits_f16(
    const uint16_t * __restrict__ W_router,
    const float * __restrict__ x,
    float * __restrict__ logits,
    int K, int n_expert,
    const float * __restrict__ w_shexp_gate,
    float * __restrict__ out_shexp_scale)
{
    const int tok     = blockIdx.y;
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int n_rblks = (n_expert + 7) >> 3;

    // Optional extra WG (blockIdx.x == n_rblks): computes sigmoid(dot(w_shexp_gate, x[tok])) in parallel
    // with the 32 router WGs (0.00 us extra latency -> eliminates 40 launch_shexp_gate_scale kernels!)
    if (blockIdx.x == n_rblks) {
        if (!w_shexp_gate || !out_shexp_scale) return;
        __shared__ float s_w[4];
        const float4 * x4 = reinterpret_cast<const float4 *>(x + (size_t)tok * K);
        const float4 * w4 = reinterpret_cast<const float4 *>(w_shexp_gate);
        const int K4 = K >> 2;
        float acc = 0.0f;
        for (int i = threadIdx.x; i < K4; i += 128) {
            const float4 xv = x4[i];
            const float4 wv = w4[i];
            acc += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
        }
        acc = warp_sum32(acc);
        if (lane == 0) s_w[wave_id] = acc;
        __syncthreads();
        if (threadIdx.x == 0) {
            const float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3];
            out_shexp_scale[tok] = 1.0f / (1.0f + __expf(-tot));
        }
        return;
    }

    const int e0      = (blockIdx.x * 4 + wave_id) * 2;
    if (e0 >= n_expert) return;
    const bool has_e1 = (e0 + 1) < n_expert;

    const float4 * x4 = reinterpret_cast<const float4 *>(x + (size_t)tok * K);
    const uint4 * w0  = reinterpret_cast<const uint4 *>(W_router + (size_t)e0 * K);
    const uint4 * w1  = has_e1 ? reinterpret_cast<const uint4 *>(W_router + (size_t)(e0 + 1) * K) : w0;
    const int K8 = K >> 3;

    float a0 = 0.0f, a1 = 0.0f;
    for (int i = lane; i < K8; i += 32) {
        const float4 xa = x4[i * 2 + 0];
        const float4 xb = x4[i * 2 + 1];
        const uint4  u0 = w0[i];
        __half2 h00, h01, h02, h03;
        memcpy(&h00, &u0.x, 4); memcpy(&h01, &u0.y, 4);
        memcpy(&h02, &u0.z, 4); memcpy(&h03, &u0.w, 4);
        const float2 f00 = __half22float2(h00), f01 = __half22float2(h01);
        const float2 f02 = __half22float2(h02), f03 = __half22float2(h03);
        a0 += f00.x * xa.x + f00.y * xa.y + f01.x * xa.z + f01.y * xa.w
            + f02.x * xb.x + f02.y * xb.y + f03.x * xb.z + f03.y * xb.w;
        if (has_e1) {
            const uint4 u1 = w1[i];
            __half2 h10, h11, h12, h13;
            memcpy(&h10, &u1.x, 4); memcpy(&h11, &u1.y, 4);
            memcpy(&h12, &u1.z, 4); memcpy(&h13, &u1.w, 4);
            const float2 f10 = __half22float2(h10), f11 = __half22float2(h11);
            const float2 f12 = __half22float2(h12), f13 = __half22float2(h13);
            a1 += f10.x * xa.x + f10.y * xa.y + f11.x * xa.z + f11.y * xa.w
                + f12.x * xb.x + f12.y * xb.y + f13.x * xb.z + f13.y * xb.w;
        }
    }
    a0 = warp_sum32(a0);
    if (has_e1) a1 = warp_sum32(a1);
    if (lane == 0) {
        logits[(size_t)tok * n_expert + e0] = a0;
        if (has_e1) logits[(size_t)tok * n_expert + e0 + 1] = a1;
    }
}

// Warp-parallel Softmax + Top-8 over 256 experts (1 Wave32 = 8 experts/lane -> ~3 us instead of 28 us!)
__global__ __launch_bounds__(32)
void kernel_router_softmax_topk8(
    const float * __restrict__ logits_in,
    int32_t * __restrict__ out_ids,
    float * __restrict__ out_weights,
    int n_expert,
    int32_t * __restrict__ host_out_ids,
    uint32_t * __restrict__ host_ready_flag)
{
    const int tok  = blockIdx.x;
    const int lane = threadIdx.x; // 0..31
    const float * lt = logits_in + (size_t)tok * n_expert;

    // Each lane holds 8 contiguous experts (32 * 8 = 256) in registers!
    float v[8];
    float lmax = -1e30f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int idx = lane * 8 + i;
        v[i] = (idx < n_expert) ? lt[idx] : -1e30f;
        lmax = fmaxf(lmax, v[i]);
    }
    lmax = warp_max32(lmax);

    float lsum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int idx = lane * 8 + i;
        v[i] = (idx < n_expert) ? __expf(v[i] - lmax) : 0.0f;
        lsum += v[i];
    }
    lsum = warp_sum32(lsum);
    const float inv_sum = 1.0f / lsum;
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= inv_sum;

    // 8 rounds of warp-parallel argmax (only 8 iterations x 5 shuffles = 40 instructions total!)
    int32_t top_id[8];
    float   top_w[8];
    float   w_sum = 0.0f;

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float best_v = -1.0f;
        int   best_i = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (v[i] > best_v) {
                best_v = v[i];
                best_i = lane * 8 + i;
            }
        }
        // Warp-wide argmax across 32 lanes
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor(best_v, off, 32);
            const int   oi = __shfl_xor(best_i, off, 32);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        top_id[k] = best_i;
        top_w[k]  = best_v;
        w_sum    += best_v;

        // Mask out winning expert in its owning lane
        if ((best_i >> 3) == lane) {
            v[best_i & 7] = -2.0f;
        }
    }

    if (lane < 8) {
        const float inv_w = (w_sum > 0.0f) ? (1.0f / w_sum) : 0.125f;
        out_ids[tok * 8 + lane]     = top_id[lane];
        out_weights[tok * 8 + lane] = top_w[lane] * inv_w;
        if (host_out_ids) {
            host_out_ids[tok * 8 + lane] = top_id[lane];
        }
    }
    if (host_ready_flag) {
        __threadfence_system();
        if (lane == 0) {
            __hip_atomic_fetch_add(host_ready_flag, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }
}

// Exact Qwen4 HC pre_gated: mixed[t, i] = (1/C) * sum_c xn[t, c, i] * sigmoid(gate[t, c, i])
__global__ __launch_bounds__(256)
void kernel_hc_pre_gated(
    const float * __restrict__ xn,
    const float * __restrict__ gate,
    float * __restrict__ x_out,
    BlockQ8_1 * __restrict__ x_out_q8,
    int H, int C)
{
    const int tok     = blockIdx.y;
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int b       = blockIdx.x * 8 + wave_id;
    const int nb      = H >> 5;
    if (b >= nb) return;

    const int idx = b * 32 + lane;
    const float * xt = xn   + (size_t)tok * C * H;
    const float * gt = gate + (size_t)tok * C * H;

    float sum = 0.0f;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        if (c < C) {
            const float g = gt[(size_t)c * H + idx];
            const float sig = 1.0f / (1.0f + __expf(-g));
            sum += xt[(size_t)c * H + idx] * sig;
        }
    }
    sum *= (1.0f / (float)C);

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

// Exact Qwen4 HC post combine: res_hc[t, c, i] += block_out[t, i] * (2 * sigmoid(inject[t, c]))
__global__ __launch_bounds__(256)
void kernel_hc_post_combine(
    float * __restrict__ res_hc,
    const float * __restrict__ block_out,
    const float * __restrict__ lo_inject,
    int lo_stride, int inject_off, int H, int C)
{
    const int tok = blockIdx.y;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= H) return;

    const float yb = block_out[(size_t)tok * H + idx];
    float * hs = res_hc + (size_t)tok * C * H;
    const float * inj = lo_inject + (size_t)tok * lo_stride + inject_off;

    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        if (c < C) {
            const float w = 2.0f / (1.0f + __expf(-inj[c]));
            hs[(size_t)c * H + idx] += yb * w;
        }
    }
}

// Fused HC Post-Combine + optional h_nextn_copy + Next Grouped RMSNorm -> (out_xn_f32, out_xn_q8)!
// Grid: (C, T), Block: 256 (8 waves x 32 lanes). Keeps updated res_hc in registers (v[8]) -> ZERO global reload!
__global__ __launch_bounds__(256)
void kernel_hc_post_combine_rmsnorm_q8_1(
    float * __restrict__ res_hc,
    const float * __restrict__ block_out,
    const float * __restrict__ lo_inject,
    int lo_stride, int inject_off,
    const float * __restrict__ next_w_norm,
    float * __restrict__ out_xn_f32,
    BlockQ8_1 * __restrict__ out_xn_q8,
    float * __restrict__ h_nextn_copy,
    int H, int C, float eps)
{
    __shared__ float s_wave_ss[8];
    const int c       = blockIdx.x;
    const int tok     = blockIdx.y;
    const int wave_id = threadIdx.x >> 5; // 0..7
    const int lane    = threadIdx.x & 31;

    const float inj_w = 2.0f / (1.0f + __expf(-lo_inject[(size_t)tok * lo_stride + inject_off + c]));
    const size_t row_idx = (size_t)tok * C + c;
    float * hr = res_hc + row_idx * H;
    float * hn = h_nextn_copy ? (h_nextn_copy + row_idx * H) : nullptr;
    const float * yb = block_out + (size_t)tok * H;
    const int nb = H >> 5; // 64 for H=2048

    if (H == 2048) {
        float v[8];
        float ss = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int b   = r * 8 + wave_id;
            const int idx = b * 32 + lane;
            const float val = hr[idx] + yb[idx] * inj_w;
            v[r] = val;
            hr[idx] = val;
            if (hn) hn[idx] = val;
            ss += val * val;
        }
        ss = warp_sum32(ss);
        if (lane == 0) s_wave_ss[wave_id] = ss;
        __syncthreads();

        if (wave_id == 0) {
            float tot = (lane < 8) ? s_wave_ss[lane] : 0.0f;
            tot = warp_sum32(tot);
            if (lane == 0) s_wave_ss[0] = rsqrtf(tot / 2048.0f + eps);
        }
        __syncthreads();
        const float inv_rms = s_wave_ss[0];

        const float * wr = next_w_norm + (size_t)c * 2048;
        float * of = out_xn_f32 + row_idx * 2048;
        BlockQ8_1 * oq = out_xn_q8 + row_idx * 64;

        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int b   = r * 8 + wave_id;
            const int idx = b * 32 + lane;
            const float y = v[r] * inv_rms * wr[idx];
            of[idx] = y;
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
        return;
    }

    // Generic fallback for any H != 2048
    float ss = 0.0f;
    for (int i = threadIdx.x; i < H; i += 256) {
        const float val = hr[i] + yb[i] * inj_w;
        hr[i] = val;
        if (hn) hn[i] = val;
        ss += val * val;
    }
    ss = warp_sum32(ss);
    if (lane == 0) s_wave_ss[wave_id] = ss;
    __syncthreads();
    if (wave_id == 0) {
        float tot = (lane < 8) ? s_wave_ss[lane] : 0.0f;
        tot = warp_sum32(tot);
        if (lane == 0) s_wave_ss[0] = rsqrtf(tot / (float)H + eps);
    }
    __syncthreads();
    const float inv_rms = s_wave_ss[0];
    const float * wr = next_w_norm + (size_t)c * H;
    float * of = out_xn_f32 + row_idx * H;
    BlockQ8_1 * oq = out_xn_q8 + row_idx * nb;
    for (int b = wave_id; b < nb; b += 8) {
        const int idx = b * 32 + lane;
        const float y = hr[idx] * inv_rms * wr[idx];
        of[idx] = y;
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

// Shared-expert sigmoid gate: shexp_out[t, i] *= sigmoid(dot(w, x[t]))
__global__ __launch_bounds__(256)
void kernel_shexp_gate_scale(
    const float * __restrict__ w,
    const float * __restrict__ x,
    float * __restrict__ shexp_out,
    int H)
{
    __shared__ float s_wave[8];
    const int tok     = blockIdx.x;
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;

    const float * xt = x + (size_t)tok * H;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < H; i += 256) {
        acc += w[i] * xt[i];
    }
    acc = warp_sum32(acc);
    if (lane == 0) s_wave[wave_id] = acc;
    __syncthreads();

    if (wave_id == 0) {
        float tot = (lane < 8) ? s_wave[lane] : 0.0f;
        tot = warp_sum32(tot);
        if (lane == 0) s_wave[0] = 1.0f / (1.0f + __expf(-tot));
    }
    __syncthreads();
    const float g = s_wave[0];

    float * yt = shexp_out + (size_t)tok * H;
    for (int i = threadIdx.x; i < H; i += 256) {
        yt[i] *= g;
    }
}

__global__ __launch_bounds__(256)
void kernel_hc_init(const float * __restrict__ embd, float * __restrict__ res_hc, int H, int C) {
    const int tok = blockIdx.y;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= H) return;
    const float v = embd[(size_t)tok * H + idx];
    float * dst = res_hc + (size_t)tok * C * H;
    for (int c = 0; c < C; ++c) dst[(size_t)c * H + idx] = v;
}

__global__ __launch_bounds__(128)
void kernel_mtp_eh_concat_q8(
    const float * __restrict__ e_norm,
    const float * __restrict__ h_norm,
    BlockQ8_1 * __restrict__ eh_q8,
    int H, int C, int T)
{
    const int nb_vec  = (2 * H) >> 5;
    const int nb_half = H >> 5;
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int b_glob  = blockIdx.x * 4 + wave_id;
    if (b_glob >= T * C * nb_vec) return;

    const int vec = b_glob / nb_vec;
    const int b   = b_glob - vec * nb_vec;
    const int tok = vec / C;
    const int c   = vec - tok * C;

    float v;
    if (b < nb_half) {
        v = e_norm[(size_t)tok * H + b * 32 + lane];
    } else {
        v = h_norm[((size_t)tok * C + c) * H + (b - nb_half) * 32 + lane];
    }
    const float amax = warp_max32(fabsf(v));
    const float d = amax / 127.0f;
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q = max(-127, min(127, __float2int_rn(v * inv_d)));
    eh_q8[b_glob].qs[lane] = (int8_t)q;
    const float q_sum = warp_sum32((float)q);
    if (lane == 0) {
        eh_q8[b_glob].d = f32_to_fp16(d);
        eh_q8[b_glob].s = f32_to_fp16(d * q_sum);
    }
}

__global__ __launch_bounds__(256)
void kernel_argmax_f32(
    const float * __restrict__ logits,
    int32_t * __restrict__ out_id,
    float * __restrict__ out_val,
    int V)
{
    __shared__ float   s_val[256];
    __shared__ int32_t s_idx[256];
    const int tid = threadIdx.x;
    float best_v = -1e30f;
    int32_t best_i = 0;
    for (int i = tid; i < V; i += 256) {
        const float v = logits[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride && s_val[tid + stride] > s_val[tid]) {
            s_val[tid] = s_val[tid + stride];
            s_idx[tid] = s_idx[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        *out_id = s_idx[0];
        if (out_val) *out_val = s_val[0];
    }
}

__global__ __launch_bounds__(256)
void kernel_argmax_batch_reset_f32(
    const float * __restrict__ logits,
    int32_t * __restrict__ out_ids,
    float * __restrict__ out_vals,
    uint32_t * __restrict__ out_counts,
    int V)
{
    __shared__ float   s_val[256];
    __shared__ int32_t s_idx[256];
    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    const float * row = logits + (size_t)tok * V;

    float best_v = -1e30f;
    int32_t best_i = 0;
    for (int i = tid; i < V; i += 256) {
        const float v = row[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride && s_val[tid + stride] > s_val[tid]) {
            s_val[tid] = s_val[tid + stride];
            s_idx[tid] = s_idx[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        out_ids[tok]    = s_idx[0];
        out_vals[tok]   = s_val[0];
        out_counts[tok] = 0u;
    }
}

__global__ __launch_bounds__(256)
void kernel_collect_logit_candidates_f32(
    const float * __restrict__ logits,
    const float * __restrict__ max_vals,
    LogitCandidate * __restrict__ out_cands,
    uint32_t * __restrict__ out_counts,
    int V, float margin, int max_cands)
{
    const int tok = blockIdx.y;
    const float thresh = max_vals[tok] - margin;
    const float * row = logits + (size_t)tok * V;
    LogitCandidate * dst = out_cands + (size_t)tok * max_cands;

    const int start = blockIdx.x * 256 + threadIdx.x;
    const int step  = gridDim.x * 256;
    for (int i = start; i < V; i += step) {
        const float v = row[i];
        if (v >= thresh) {
            const uint32_t slot = atomicAdd(&out_counts[tok], 1u);
            if ((int)slot < max_cands) {
                dst[slot].id    = i;
                dst[slot].logit = v;
            }
        }
    }
}

} // namespace

void launch_quantize_q8_1(
    const float * x, BlockQ8_1 * out, int K, int T, hipStream_t stream,
    int x_stride_floats, bool pre_silu)
{
    if (x_stride_floats <= 0) x_stride_floats = K;
    const int n_blocks = (K >> 5) * T;
    dim3 grid((n_blocks + 3) / 4), block(128);
    hipLaunchKernelGGL(kernel_quantize_q8_1, grid, block, 0, stream,
                       x, out, K, T, x_stride_floats, pre_silu);
}

void launch_rmsnorm_q8_1(
    const float * x, const float * w,
    float * out_f32, BlockQ8_1 * out_q8,
    int D, int n_groups, int T, float eps, int w_group_stride, hipStream_t stream) {
    dim3 grid(n_groups * T), block(256);
    hipLaunchKernelGGL(kernel_rmsnorm_q8_1, grid, block, 0, stream,
                       x, w, out_f32, out_q8, D, n_groups, eps, w_group_stride);
}

void launch_hc_pre_gated(
    const float * xn, const float * gate,
    float * x_out, BlockQ8_1 * x_out_q8, int H, int C, int T, hipStream_t stream) {
    const int nb = H >> 5;
    dim3 grid((nb + 7) / 8, T), block(256);
    hipLaunchKernelGGL(kernel_hc_pre_gated, grid, block, 0, stream, xn, gate, x_out, x_out_q8, H, C);
}

void launch_hc_post_combine(
    float * res_hc, const float * block_out, const float * lo_inject,
    int lo_stride, int inject_off, int H, int C, int T, hipStream_t stream) {
    dim3 grid((H + 255) / 256, T), block(256);
    hipLaunchKernelGGL(kernel_hc_post_combine, grid, block, 0, stream,
                       res_hc, block_out, lo_inject, lo_stride, inject_off, H, C);
}

void launch_hc_post_combine_rmsnorm_q8_1(
    float * res_hc, const float * block_out, const float * lo_inject,
    int lo_stride, int inject_off,
    const float * next_w_norm, float * out_xn_f32, BlockQ8_1 * out_xn_q8,
    float * h_nextn_copy,
    int H, int C, int T, float eps, hipStream_t stream) {
    dim3 grid(C, T), block(256);
    hipLaunchKernelGGL(kernel_hc_post_combine_rmsnorm_q8_1, grid, block, 0, stream,
                       res_hc, block_out, lo_inject, lo_stride, inject_off,
                       next_w_norm, out_xn_f32, out_xn_q8, h_nextn_copy, H, C, eps);
}

void launch_shexp_gate_scale(
    const float * w_gate_inp, const float * x, float * shexp_out,
    int H, int T, hipStream_t stream) {
    dim3 grid(T), block(256);
    hipLaunchKernelGGL(kernel_shexp_gate_scale, grid, block, 0, stream, w_gate_inp, x, shexp_out, H);
}

void launch_hc_init(const float * embd, float * res_hc, int H, int C, int T, hipStream_t stream) {
    dim3 grid((H + 255) / 256, T), block(256);
    hipLaunchKernelGGL(kernel_hc_init, grid, block, 0, stream, embd, res_hc, H, C);
}

void launch_mtp_eh_concat_q8(
    const float * e_norm, const float * h_norm, BlockQ8_1 * eh_q8,
    int H, int C, int T, hipStream_t stream) {
    const int n_blocks = ((2 * H) >> 5) * C * T;
    dim3 grid((n_blocks + 3) / 4), block(128);
    hipLaunchKernelGGL(kernel_mtp_eh_concat_q8, grid, block, 0, stream, e_norm, h_norm, eh_q8, H, C, T);
}

void launch_moe_router_topk8(
    const float * w_router, const float * x,
    float * logits_scratch, int32_t * out_ids, float * out_weights,
    int K, int n_expert, int T, hipStream_t stream,
    int32_t * host_out_ids, uint32_t * host_ready_flag) {
    dim3 g1((n_expert + 7) / 8, T), b1(128);
    hipLaunchKernelGGL(kernel_router_logits, g1, b1, 0, stream,
                       w_router, x, logits_scratch, K, n_expert);
    dim3 g2(T), b2(32);
    hipLaunchKernelGGL(kernel_router_softmax_topk8, g2, b2, 0, stream,
                       logits_scratch, out_ids, out_weights, n_expert, host_out_ids, host_ready_flag);
}

void launch_moe_router_topk8_f16(
    const uint16_t * w_router_f16, const float * x,
    float * logits_scratch, int32_t * out_ids, float * out_weights,
    int K, int n_expert, int T, hipStream_t stream,
    int32_t * host_out_ids, uint32_t * host_ready_flag,
    const float * w_shexp_gate, float * out_shexp_scale) {
    const int n_rblks = (n_expert + 7) / 8;
    dim3 g1(n_rblks + (w_shexp_gate && out_shexp_scale ? 1 : 0), T), b1(128);
    hipLaunchKernelGGL(kernel_router_logits_f16, g1, b1, 0, stream,
                       w_router_f16, x, logits_scratch, K, n_expert,
                       w_shexp_gate, out_shexp_scale);
    dim3 g2(T), b2(32);
    hipLaunchKernelGGL(kernel_router_softmax_topk8, g2, b2, 0, stream,
                       logits_scratch, out_ids, out_weights, n_expert, host_out_ids, host_ready_flag);
}

void launch_argmax_f32(
    const float * logits, int32_t * out_id, float * out_val, int V, hipStream_t stream) {
    hipLaunchKernelGGL(kernel_argmax_f32, dim3(1), dim3(256), 0, stream, logits, out_id, out_val, V);
}

void launch_logit_candidates_f32(
    const float * logits, int V, int T, float margin, int max_cands,
    int32_t * out_argmax, float * out_max_val,
    LogitCandidate * out_cands, uint32_t * out_counts, hipStream_t stream) {
    hipLaunchKernelGGL(kernel_argmax_batch_reset_f32, dim3(T), dim3(256), 0, stream,
                       logits, out_argmax, out_max_val, out_counts, V);
    hipLaunchKernelGGL(kernel_collect_logit_candidates_f32, dim3(64, T), dim3(256), 0, stream,
                       logits, out_max_val, out_cands, out_counts, V, margin, max_cands);
}

} // namespace qwen4
