#include "qwen4/kernels.hpp"
#include "qwen4/hip_check.hpp"
#include "qwen4/iq_tables.hpp"

#include <hip/hip_fp16.h>
#include <cmath>
#include <stdexcept>
#include <string>

namespace qwen4 {

namespace {

__constant__ uint8_t  c_ksigns_iq2xs[128] = {
    0, 129, 130,   3, 132,   5,   6, 135, 136,   9,  10, 139,  12, 141, 142,  15,
  144,  17,  18, 147,  20, 149, 150,  23,  24, 153, 154,  27, 156,  29,  30, 159,
  160,  33,  34, 163,  36, 165, 166,  39,  40, 169, 170,  43, 172,  45,  46, 175,
   48, 177, 178,  51, 180,  53,  54, 183, 184,  57,  58, 187,  60, 189, 190,  63,
  192,  65,  66, 195,  68, 197, 198,  71,  72, 201, 202,  75, 204,  77,  78, 207,
   80, 209, 210,  83, 212,  85,  86, 215, 216,  89,  90, 219,  92, 221, 222,  95,
   96, 225, 226,  99, 228, 101, 102, 231, 232, 105, 106, 235, 108, 237, 238, 111,
  240, 113, 114, 243, 116, 245, 246, 119, 120, 249, 250, 123, 252, 125, 126, 255
};

__constant__ int8_t c_iq4nl_dyn[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

// Device copies of IQ3XXS_GRID[256] and IQ3S_GRID[512] (uploaded once in init_dyn_quant_tables())
struct DynQuantTables {
    DeviceBuffer d_iq3xxs_grid;
    DeviceBuffer d_iq3s_grid;
    DeviceBuffer d_part_val; // [8, 32768] float for fused argmax up to T=8
    DeviceBuffer d_part_id;  // [8, 32768] int32
    bool ready = false;
    void ensure() {
        if (!ready) {
            d_iq3xxs_grid.alloc(sizeof(IQ3XXS_GRID));
            HIP_CHECK(hipMemcpy(d_iq3xxs_grid.ptr, IQ3XXS_GRID, sizeof(IQ3XXS_GRID), hipMemcpyHostToDevice));
            d_iq3s_grid.alloc(sizeof(IQ3S_GRID));
            HIP_CHECK(hipMemcpy(d_iq3s_grid.ptr, IQ3S_GRID, sizeof(IQ3S_GRID), hipMemcpyHostToDevice));
            d_part_val.alloc((size_t)8 * 32768 * sizeof(float));
            d_part_id.alloc((size_t)8 * 32768 * sizeof(int32_t));
            ready = true;
        }
    }
};
DynQuantTables g_dyn_tables;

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

__device__ __forceinline__ uint16_t load_u16_unaligned(const void * p) {
    uint16_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

__device__ __forceinline__ uint32_t load_u32_unaligned(const void * p) {
    uint32_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

__device__ __forceinline__ int load_i32_unaligned(const void * p) {
    int v;
    memcpy(&v, p, sizeof(v));
    return v;
}

__device__ __forceinline__ int load_i32_aligned(const void * p) {
    return *reinterpret_cast<const int *>(p);
}

__device__ __forceinline__ uint32_t load_u32_aligned(const void * p) {
    return *reinterpret_cast<const uint32_t *>(p);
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

// Negate selected positive bytes (1..62) in a packed uint32_t using sign4 bits [0..3]
__device__ __forceinline__ int apply_signs4(uint32_t grid4, uint32_t sign4) {
    const uint32_t mask = ((sign4 & 1u) ? 0x000000FFu : 0u)
                        | ((sign4 & 2u) ? 0x0000FF00u : 0u)
                        | ((sign4 & 4u) ? 0x00FF0000u : 0u)
                        | ((sign4 & 8u) ? 0xFF000000u : 0u);
    const uint32_t add1 = ((sign4 & 1u) ? 0x00000001u : 0u)
                        | ((sign4 & 2u) ? 0x00000100u : 0u)
                        | ((sign4 & 4u) ? 0x00010000u : 0u)
                        | ((sign4 & 8u) ? 0x01000000u : 0u);
    return (int)((grid4 ^ mask) + add1);
}

__device__ __forceinline__ void unpack_k4_scales_pair_u(
    const uint8_t * scales, int pair, uint32_t & sc0, uint32_t & m0, uint32_t & sc1, uint32_t & m1)
{
    const uint32_t s0 = load_u32_unaligned(scales + 0);
    const uint32_t s1 = load_u32_unaligned(scales + 4);
    const uint32_t s2 = load_u32_unaligned(scales + 8);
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

// ============================================================================
// Universal 256-Element Superblock Wave32 Dot Products (lane 0..31 -> 8 elems)
// ============================================================================

template <GgmlType QT>
__device__ __forceinline__ float dot_256_lane(
    const uint8_t * row_ptr, int blk256_idx,
    const BlockQ8_1 * xb_base, int lane,
    const uint32_t * iq3xxs_grid, const uint32_t * iq3s_grid);

template <>
__device__ __forceinline__ float dot_256_lane<GgmlType::IQ3_XXS>(
    const uint8_t * row_ptr, int blk256_idx,
    const BlockQ8_1 * xb_base, int lane,
    const uint32_t * iq3xxs_grid, const uint32_t *)
{
    const BlockIQ3_XXS & blk = reinterpret_cast<const BlockIQ3_XXS *>(row_ptr)[blk256_idx];
    const int ib32 = lane >> 2;
    const int l    = lane & 3;
    const uint8_t * qs = blk.qs + ib32 * 8;
    const uint32_t aux32 = load_u32_unaligned(blk.qs + 64 + ib32 * 4);
    const float db = fp16_to_f32(load_u16_unaligned(&blk.d)) * (0.5f + (float)(aux32 >> 28)) * 0.5f;
    const uint8_t sgn = c_ksigns_iq2xs[(aux32 >> (7 * l)) & 127u];
    const int w1 = apply_signs4(iq3xxs_grid[qs[2 * l + 0]], sgn & 0xFu);
    const int w2 = apply_signs4(iq3xxs_grid[qs[2 * l + 1]], sgn >> 4);
    const BlockQ8_1 & xb = xb_base[ib32];
    const int x0 = load_i32_aligned(xb.qs + l * 8 + 0);
    const int x1 = load_i32_aligned(xb.qs + l * 8 + 4);
    return (db * fp16_to_f32(xb.d)) * (float)sdot4(w2, x1, sdot4(w1, x0, 0));
}

template <>
__device__ __forceinline__ float dot_256_lane<GgmlType::IQ3_S>(
    const uint8_t * row_ptr, int blk256_idx,
    const BlockQ8_1 * xb_base, int lane,
    const uint32_t *, const uint32_t * iq3s_grid)
{
    const BlockIQ3_S & blk = reinterpret_cast<const BlockIQ3_S *>(row_ptr)[blk256_idx];
    const int ib32 = lane >> 2;
    const int l    = lane & 3;
    const uint8_t sc_b = blk.scales[ib32 >> 1];
    const int sc4 = (ib32 & 1) ? (sc_b >> 4) : (sc_b & 0xFu);
    const float db = fp16_to_f32(load_u16_unaligned(&blk.d)) * (float)(1 + 2 * sc4);
    const uint8_t qh = blk.qh[ib32];
    const uint8_t * qs = blk.qs + ib32 * 8;
    const uint32_t idx1 = (uint32_t)qs[2 * l + 0] | (((uint32_t)qh << (8 - 2 * l)) & 256u);
    const uint32_t idx2 = (uint32_t)qs[2 * l + 1] | (((uint32_t)qh << (7 - 2 * l)) & 256u);
    const uint8_t sgn = blk.signs[ib32 * 4 + l];
    const int w1 = apply_signs4(iq3s_grid[idx1], sgn & 0xFu);
    const int w2 = apply_signs4(iq3s_grid[idx2], sgn >> 4);
    const BlockQ8_1 & xb = xb_base[ib32];
    const int x0 = load_i32_aligned(xb.qs + l * 8 + 0);
    const int x1 = load_i32_aligned(xb.qs + l * 8 + 4);
    return (db * fp16_to_f32(xb.d)) * (float)sdot4(w2, x1, sdot4(w1, x0, 0));
}

template <>
__device__ __forceinline__ float dot_256_lane<GgmlType::Q3_K>(
    const uint8_t * row_ptr, int blk256_idx,
    const BlockQ8_1 * xb_base, int lane,
    const uint32_t *, const uint32_t *)
{
    const BlockQ3_K & blk = reinterpret_cast<const BlockQ3_K *>(row_ptr)[blk256_idx];
    const int half = lane >> 4;
    const int j    = (lane >> 2) & 3;
    const int q    = lane & 3;
    const int sh   = j * 2;
    const uint8_t m = (uint8_t)(1u << (half * 4 + j));

    const uint32_t a0 = load_u32_unaligned(blk.scales + 0);
    const uint32_t a1 = load_u32_unaligned(blk.scales + 4);
    const uint32_t a2 = load_u32_unaligned(blk.scales + 8);
    uint32_t sc_w[4];
    sc_w[0] = (a0 & 0x0F0F0F0Fu) | (((a2 >> 0) & 0x03030303u) << 4);
    sc_w[1] = (a1 & 0x0F0F0F0Fu) | (((a2 >> 2) & 0x03030303u) << 4);
    sc_w[2] = ((a0 >> 4) & 0x0F0F0F0Fu) | (((a2 >> 4) & 0x03030303u) << 4);
    sc_w[3] = ((a1 >> 4) & 0x0F0F0F0Fu) | (((a2 >> 6) & 0x03030303u) << 4);

    const int is0 = half * 8 + j * 2;
    const int is1 = is0 + 1;
    const int sc0 = (int)((sc_w[is0 >> 2] >> ((is0 & 3) * 8)) & 0xFFu) - 32;
    const int sc1 = (int)((sc_w[is1 >> 2] >> ((is1 & 3) * 8)) & 0xFFu) - 32;
    const float d_all = fp16_to_f32(load_u16_unaligned(&blk.d));

    const uint32_t ql0 = load_u32_unaligned(blk.qs + half * 32 + q * 4);
    const uint32_t ql1 = load_u32_unaligned(blk.qs + half * 32 + 16 + q * 4);
    const uint32_t hm0 = load_u32_unaligned(blk.hmask + q * 4);
    const uint32_t hm1 = load_u32_unaligned(blk.hmask + 16 + q * 4);

    auto pack_q3 = [&](uint32_t ql, uint32_t hm) -> int {
        int r = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int v2 = (int)((ql >> (i * 8 + sh)) & 3u);
            const int hb = ((hm >> (i * 8)) & m) ? 0 : 4;
            r |= ((v2 - hb) & 0xFF) << (i * 8);
        }
        return r;
    };
    const int w0 = pack_q3(ql0, hm0);
    const int w1 = pack_q3(ql1, hm1);
    const BlockQ8_1 & xb = xb_base[half * 4 + j];
    const int x0 = load_i32_aligned(xb.qs + q * 4);
    const int x1 = load_i32_aligned(xb.qs + 16 + q * 4);
    const float dx = fp16_to_f32(xb.d);
    return (d_all * dx) * ((float)(sc0 * sdot4(w0, x0, 0) + sc1 * sdot4(w1, x1, 0)));
}

template <>
__device__ __forceinline__ float dot_256_lane<GgmlType::Q2_K>(
    const uint8_t * row_ptr, int blk256_idx,
    const BlockQ8_1 * xb_base, int lane,
    const uint32_t *, const uint32_t *)
{
    const BlockQ2_K & blk = reinterpret_cast<const BlockQ2_K *>(row_ptr)[blk256_idx];
    const int half = lane >> 4;
    const int j    = (lane >> 2) & 3;
    const int q    = lane & 3;
    const int sh   = j * 2;

    const float d    = fp16_to_f32(load_u16_unaligned(&blk.d));
    const float dmin = fp16_to_f32(load_u16_unaligned(&blk.dmin));
    const uint8_t sc0 = blk.scales[half * 8 + j * 2 + 0];
    const uint8_t sc1 = blk.scales[half * 8 + j * 2 + 1];
    const float dl0 = d * (float)(sc0 & 0xFu), ml0 = dmin * (float)(sc0 >> 4);
    const float dl1 = d * (float)(sc1 & 0xFu), ml1 = dmin * (float)(sc1 >> 4);

    const uint32_t ql0 = load_u32_unaligned(blk.qs + half * 32 + q * 4);
    const uint32_t ql1 = load_u32_unaligned(blk.qs + half * 32 + 16 + q * 4);
    const int w0 = (int)((ql0 >> sh) & 0x03030303u);
    const int w1 = (int)((ql1 >> sh) & 0x03030303u);

    const BlockQ8_1 & xb = xb_base[half * 4 + j];
    const int x0 = load_i32_aligned(xb.qs + q * 4);
    const int x1 = load_i32_aligned(xb.qs + 16 + q * 4);
    const float dx = fp16_to_f32(xb.d);
    const int sx0 = sdot4(0x01010101, x0, 0);
    const int sx1 = sdot4(0x01010101, x1, 0);
    return dx * (dl0 * (float)sdot4(w0, x0, 0) - ml0 * (float)sx0
               + dl1 * (float)sdot4(w1, x1, 0) - ml1 * (float)sx1);
}

template <>
__device__ __forceinline__ float dot_256_lane<GgmlType::IQ4_XS>(
    const uint8_t * row_ptr, int blk256_idx,
    const BlockQ8_1 * xb_base, int lane,
    const uint32_t *, const uint32_t *)
{
    const BlockIQ4_XS & blk = reinterpret_cast<const BlockIQ4_XS *>(row_ptr)[blk256_idx];
    const int sb = lane >> 2;
    const int q  = (lane & 3) * 4;
    const uint32_t dsh = load_u32_unaligned(&blk.d);
    const uint32_t sl4 = load_u32_unaligned(blk.scales_l);
    const uint32_t sh  = dsh >> 16;
    const int ls = (int)(((sl4 >> (4 * sb)) & 0xFu) | (((sh >> (2 * sb)) & 3u) << 4));
    const float dl = fp16_to_f32((uint16_t)(dsh & 0xFFFFu)) * (float)(ls - 32);

    const uint32_t q4 = load_u32_unaligned(blk.qs + sb * 16 + q);
    const uint32_t b0 = (uint8_t)c_iq4nl_dyn[q4 & 0xFu]
                      | ((uint32_t)(uint8_t)c_iq4nl_dyn[(q4 >> 8)  & 0xFu] << 8)
                      | ((uint32_t)(uint8_t)c_iq4nl_dyn[(q4 >> 16) & 0xFu] << 16)
                      | ((uint32_t)(uint8_t)c_iq4nl_dyn[(q4 >> 24) & 0xFu] << 24);
    const uint32_t b1 = (uint8_t)c_iq4nl_dyn[(q4 >> 4)  & 0xFu]
                      | ((uint32_t)(uint8_t)c_iq4nl_dyn[(q4 >> 12) & 0xFu] << 8)
                      | ((uint32_t)(uint8_t)c_iq4nl_dyn[(q4 >> 20) & 0xFu] << 16)
                      | ((uint32_t)(uint8_t)c_iq4nl_dyn[(q4 >> 28) & 0xFu] << 24);
    const BlockQ8_1 & xb = xb_base[sb];
    const int x0 = load_i32_aligned(xb.qs + q);
    const int x1 = load_i32_aligned(xb.qs + q + 16);
    return (dl * fp16_to_f32(xb.d)) * (float)sdot4((int)b1, x1, sdot4((int)b0, x0, 0));
}

template <>
__device__ __forceinline__ float dot_256_lane<GgmlType::Q4_K>(
    const uint8_t * row_ptr, int blk256_idx,
    const BlockQ8_1 * xb_base, int lane,
    const uint32_t *, const uint32_t *)
{
    const BlockQ4_K & blk = reinterpret_cast<const BlockQ4_K *>(row_ptr)[blk256_idx];
    const int pair = lane >> 3;
    const int q    = lane & 7;
    const uint32_t dd = load_u32_unaligned(&blk.d);
    const float d    = fp16_to_f32((uint16_t)(dd & 0xFFFFu));
    const float dmin = fp16_to_f32((uint16_t)(dd >> 16));
    uint32_t sc0, m0, sc1, m1;
    unpack_k4_scales_pair_u(blk.scales, pair, sc0, m0, sc1, m1);

    const uint32_t q4 = load_u32_unaligned(blk.qs + pair * 32 + q * 4);
    const int w0 = (int)(q4 & 0x0F0F0F0Fu);
    const int w1 = (int)((q4 >> 4) & 0x0F0F0F0Fu);

    const BlockQ8_1 & x0 = xb_base[pair * 2 + 0];
    const BlockQ8_1 & x1 = xb_base[pair * 2 + 1];
    const uint32_t xds0 = load_u32_aligned(&x0.d);
    const uint32_t xds1 = load_u32_aligned(&x1.d);
    float sum = (d * (float)sc0 * fp16_to_f32((uint16_t)(xds0 & 0xFFFFu))) * (float)sdot4(w0, load_i32_aligned(x0.qs + q * 4), 0)
              + (d * (float)sc1 * fp16_to_f32((uint16_t)(xds1 & 0xFFFFu))) * (float)sdot4(w1, load_i32_aligned(x1.qs + q * 4), 0);
    if (q == 0) {
        sum -= dmin * ((float)m0 * fp16_to_f32((uint16_t)(xds0 >> 16))
                     + (float)m1 * fp16_to_f32((uint16_t)(xds1 >> 16)));
    }
    return sum;
}

template <>
__device__ __forceinline__ float dot_256_lane<GgmlType::Q5_K>(
    const uint8_t * row_ptr, int blk256_idx,
    const BlockQ8_1 * xb_base, int lane,
    const uint32_t *, const uint32_t *)
{
    const BlockQ5_K & blk = reinterpret_cast<const BlockQ5_K *>(row_ptr)[blk256_idx];
    const int pair = lane >> 3;
    const int q    = lane & 7;
    const uint32_t dd = load_u32_unaligned(&blk.d);
    const float d    = fp16_to_f32((uint16_t)(dd & 0xFFFFu));
    const float dmin = fp16_to_f32((uint16_t)(dd >> 16));
    uint32_t sc0, m0, sc1, m1;
    unpack_k4_scales_pair_u(blk.scales, pair, sc0, m0, sc1, m1);

    const uint32_t ql4 = load_u32_unaligned(blk.qs + pair * 32 + q * 4);
    const uint32_t qh4 = load_u32_unaligned(blk.qh + q * 4);
    const uint32_t sh0 = pair * 2;
    const int w0 = (int)((ql4 & 0x0F0F0F0Fu) | (((qh4 >> sh0) & 0x01010101u) << 4));
    const int w1 = (int)(((ql4 >> 4) & 0x0F0F0F0Fu) | (((qh4 >> (sh0 + 1)) & 0x01010101u) << 4));

    const BlockQ8_1 & x0 = xb_base[pair * 2 + 0];
    const BlockQ8_1 & x1 = xb_base[pair * 2 + 1];
    const uint32_t xds0 = load_u32_aligned(&x0.d);
    const uint32_t xds1 = load_u32_aligned(&x1.d);
    float sum = (d * (float)sc0 * fp16_to_f32((uint16_t)(xds0 & 0xFFFFu))) * (float)sdot4(w0, load_i32_aligned(x0.qs + q * 4), 0)
              + (d * (float)sc1 * fp16_to_f32((uint16_t)(xds1 & 0xFFFFu))) * (float)sdot4(w1, load_i32_aligned(x1.qs + q * 4), 0);
    if (q == 0) {
        sum -= dmin * ((float)m0 * fp16_to_f32((uint16_t)(xds0 >> 16))
                     + (float)m1 * fp16_to_f32((uint16_t)(xds1 >> 16)));
    }
    return sum;
}

template <>
__device__ __forceinline__ float dot_256_lane<GgmlType::Q6_K>(
    const uint8_t * row_ptr, int blk256_idx,
    const BlockQ8_1 * xb_base, int lane,
    const uint32_t *, const uint32_t *)
{
    const BlockQ6_K & blk = reinterpret_cast<const BlockQ6_K *>(row_ptr)[blk256_idx];
    const int half = lane >> 4;
    const int quad = (lane >> 3) & 1;
    const int l    = (lane & 7) * 4;
    const int is   = l >> 4;
    const int sb_a = half * 4 + quad * 2;
    const int sb_b = sb_a + 1;
    const int sc_a = half * 8 + quad * 4 + is;
    const int sc_b = sc_a + 2;
    const uint32_t qla = load_u32_unaligned(blk.ql + half * 64 + l);
    const uint32_t qlb = load_u32_unaligned(blk.ql + half * 64 + 32 + l);
    const uint32_t qh  = load_u32_unaligned(blk.qh + half * 32 + l);
    const uint32_t va  = ((qla >> (quad * 4)) & 0x0F0F0F0Fu) | (((qh >> (quad * 4)) & 0x03030303u) << 4);
    const uint32_t vb  = ((qlb >> (quad * 4)) & 0x0F0F0F0Fu) | (((qh >> (quad * 4 + 2)) & 0x03030303u) << 4);
    const int wa = (int)(((va ^ 0x80808080u) - 0x20202020u) ^ 0x80808080u);
    const int wb = (int)(((vb ^ 0x80808080u) - 0x20202020u) ^ 0x80808080u);
    const float d = fp16_to_f32(load_u16_unaligned(&blk.d));
    const BlockQ8_1 & xa = xb_base[sb_a];
    const BlockQ8_1 & xb = xb_base[sb_b];
    return (d * (float)blk.scales[sc_a] * fp16_to_f32(xa.d)) * (float)sdot4(wa, load_i32_aligned(xa.qs + l), 0)
         + (d * (float)blk.scales[sc_b] * fp16_to_f32(xb.d)) * (float)sdot4(wb, load_i32_aligned(xb.qs + l), 0);
}

template <>
__device__ __forceinline__ float dot_256_lane<GgmlType::Q8_0>(
    const uint8_t * row_ptr, int blk256_idx,
    const BlockQ8_1 * xb_base, int lane,
    const uint32_t *, const uint32_t *)
{
    const BlockQ8_0 * w8 = reinterpret_cast<const BlockQ8_0 *>(row_ptr) + blk256_idx * 8;
    const int sb = lane >> 2;
    const int q  = (lane & 3) * 8;
    const BlockQ8_0 & wb = w8[sb];
    const BlockQ8_1 & xb = xb_base[sb];
    const int a0 = load_i32_unaligned(wb.qs + q);
    const int a1 = load_i32_unaligned(wb.qs + q + 4);
    const int x0 = load_i32_aligned(xb.qs + q);
    const int x1 = load_i32_aligned(xb.qs + q + 4);
    return (fp16_to_f32(load_u16_unaligned(&wb.d)) * fp16_to_f32(xb.d)) * (float)sdot4(a1, x1, sdot4(a0, x0, 0));
}

template <>
__device__ __forceinline__ float dot_256_lane<GgmlType::Q4_0>(
    const uint8_t * row_ptr, int blk256_idx,
    const BlockQ8_1 * xb_base, int lane,
    const uint32_t *, const uint32_t *)
{
    const BlockQ4_0 * w4 = reinterpret_cast<const BlockQ4_0 *>(row_ptr) + blk256_idx * 8;
    const int sb = lane >> 2;
    const int q  = lane & 3;
    const BlockQ4_0 & wb = w4[sb];
    const BlockQ8_1 & xb = xb_base[sb];
    const float dw = fp16_to_f32(load_u16_unaligned(&wb.d));
    const uint32_t q4 = load_u32_unaligned(wb.qs + q * 4);
    const int wl = (int)(q4 & 0x0F0F0F0Fu);
    const int wh = (int)((q4 >> 4) & 0x0F0F0F0Fu);
    const int xl = load_i32_aligned(xb.qs + q * 4);
    const int xh = load_i32_aligned(xb.qs + 16 + q * 4);
    const uint32_t xds = load_u32_aligned(&xb.d);
    const float dx = fp16_to_f32((uint16_t)(xds & 0xFFFFu));
    const float xs = fp16_to_f32((uint16_t)(xds >> 16));
    return dw * (dx * (float)sdot4(wh, xh, sdot4(wl, xl, 0)) - (q == 0 ? 8.0f * xs : 0.0f));
}

template <>
__device__ __forceinline__ float dot_256_lane<GgmlType::Q5_0>(
    const uint8_t * row_ptr, int blk256_idx,
    const BlockQ8_1 * xb_base, int lane,
    const uint32_t *, const uint32_t *)
{
    const BlockQ5_0 * w5 = reinterpret_cast<const BlockQ5_0 *>(row_ptr) + blk256_idx * 8;
    const int sb = lane >> 2;
    const int q  = lane & 3;
    const BlockQ5_0 & wb = w5[sb];
    const BlockQ8_1 & xb = xb_base[sb];
    const float dw = fp16_to_f32(load_u16_unaligned(&wb.d));
    const uint32_t qh = load_u32_unaligned(wb.qh);
    const uint32_t q4 = load_u32_unaligned(wb.qs + q * 4);
    const uint32_t hl = (qh >> (q * 4)) & 0xFu;
    const uint32_t hh = (qh >> (16 + q * 4)) & 0xFu;
    const uint32_t hl4 = ((hl & 1u) << 4) | (((hl >> 1) & 1u) << 12) | (((hl >> 2) & 1u) << 20) | (((hl >> 3) & 1u) << 28);
    const uint32_t hh4 = ((hh & 1u) << 4) | (((hh >> 1) & 1u) << 12) | (((hh >> 2) & 1u) << 20) | (((hh >> 3) & 1u) << 28);
    const int wl = (int)((q4 & 0x0F0F0F0Fu) | hl4);
    const int wh = (int)(((q4 >> 4) & 0x0F0F0F0Fu) | hh4);
    const int xl = load_i32_aligned(xb.qs + q * 4);
    const int xh = load_i32_aligned(xb.qs + 16 + q * 4);
    const uint32_t xds = load_u32_aligned(&xb.d);
    const float dx = fp16_to_f32((uint16_t)(xds & 0xFFFFu));
    const float xs = fp16_to_f32((uint16_t)(xds >> 16));
    return dw * (dx * (float)sdot4(wh, xh, sdot4(wl, xl, 0)) - (q == 0 ? 16.0f * xs : 0.0f));
}

template <>
__device__ __forceinline__ float dot_256_lane<GgmlType::IQ4_NL>(
    const uint8_t * row_ptr, int blk256_idx,
    const BlockQ8_1 * xb_base, int lane,
    const uint32_t *, const uint32_t *)
{
    const BlockIQ4_NL * wn = reinterpret_cast<const BlockIQ4_NL *>(row_ptr) + blk256_idx * 8;
    const int sb = lane >> 2;
    const int q  = (lane & 3) * 4;
    const BlockIQ4_NL & wb = wn[sb];
    const BlockQ8_1 & xb   = xb_base[sb];
    const uint32_t q4 = load_u32_unaligned(wb.qs + q);
    const uint32_t b0 = (uint8_t)c_iq4nl_dyn[q4 & 0xFu]
                      | ((uint32_t)(uint8_t)c_iq4nl_dyn[(q4 >> 8)  & 0xFu] << 8)
                      | ((uint32_t)(uint8_t)c_iq4nl_dyn[(q4 >> 16) & 0xFu] << 16)
                      | ((uint32_t)(uint8_t)c_iq4nl_dyn[(q4 >> 24) & 0xFu] << 24);
    const uint32_t b1 = (uint8_t)c_iq4nl_dyn[(q4 >> 4)  & 0xFu]
                      | ((uint32_t)(uint8_t)c_iq4nl_dyn[(q4 >> 12) & 0xFu] << 8)
                      | ((uint32_t)(uint8_t)c_iq4nl_dyn[(q4 >> 20) & 0xFu] << 16)
                      | ((uint32_t)(uint8_t)c_iq4nl_dyn[(q4 >> 28) & 0xFu] << 24);
    const int x0 = load_i32_aligned(xb.qs + q);
    const int x1 = load_i32_aligned(xb.qs + q + 16);
    return (fp16_to_f32(load_u16_unaligned(&wb.d)) * fp16_to_f32(xb.d)) * (float)sdot4((int)b1, x1, sdot4((int)b0, x0, 0));
}

template <>
__device__ __forceinline__ float dot_256_lane<GgmlType::F16>(
    const uint8_t * row_ptr, int blk256_idx,
    const BlockQ8_1 * xb_base, int lane,
    const uint32_t *, const uint32_t *)
{
    const uint16_t * wf = reinterpret_cast<const uint16_t *>(row_ptr) + blk256_idx * 256;
    const int sb = lane >> 2;
    const int q  = (lane & 3) * 8;
    const BlockQ8_1 & xb = xb_base[sb];
    const float dx = fp16_to_f32(xb.d);
    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc += fp16_to_f32(wf[sb * 32 + q + i]) * (float)xb.qs[q + i];
    }
    return acc * dx;
}

template <>
__device__ __forceinline__ float dot_256_lane<GgmlType::BF16>(
    const uint8_t * row_ptr, int blk256_idx,
    const BlockQ8_1 * xb_base, int lane,
    const uint32_t *, const uint32_t *)
{
    const uint16_t * wf = reinterpret_cast<const uint16_t *>(row_ptr) + blk256_idx * 256;
    const int sb = lane >> 2;
    const int q  = (lane & 3) * 8;
    const BlockQ8_1 & xb = xb_base[sb];
    const float dx = fp16_to_f32(xb.d);
    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc += bf16_to_f32(wf[sb * 32 + q + i]) * (float)xb.qs[q + i];
    }
    return acc * dx;
}

// ============================================================================
// 1. Universal Dense GEMV / Batched GEMM (T = 1..512, K % 256 == 0)
// ============================================================================
template <GgmlType QT, int T_TILE>
__global__ __launch_bounds__(256)
void kernel_gemv_dyn_generic(
    const uint8_t * __restrict__ W,
    const BlockQ8_1 * __restrict__ X,
    float * __restrict__ Y,
    const uint32_t * __restrict__ iq3xxs_grid,
    const uint32_t * __restrict__ iq3s_grid,
    int M, int K, int T, size_t row_bytes, float scale_const)
{
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 8 + wave_id;
    const int t0      = blockIdx.y * T_TILE;
    if (row >= M || t0 >= T) return;

    const int nt    = min(T_TILE, T - t0);
    const int nb256 = K >> 8;
    const int nb_q8 = K >> 5;
    const uint8_t * wrow = W + (size_t)row * row_bytes;

    float acc[T_TILE];
    #pragma unroll
    for (int t = 0; t < T_TILE; ++t) acc[t] = 0.0f;

    for (int b = 0; b < nb256; ++b) {
        #pragma unroll
        for (int t = 0; t < T_TILE; ++t) {
            if (t < nt) {
                acc[t] += dot_256_lane<QT>(wrow, b, X + (size_t)(t0 + t) * nb_q8 + b * 8, lane, iq3xxs_grid, iq3s_grid);
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < T_TILE; ++t) {
        if (t < nt) {
            const float s = warp_sum32(acc[t]) * scale_const;
            if (lane == 0) Y[(size_t)(t0 + t) * M + row] = s;
        }
    }
}

// Universal Dense Gate + Up + SwiGLU -> BlockQ8_1 (optional F32 output)
template <GgmlType QT>
__global__ __launch_bounds__(256)
void kernel_gemv_swiglu_q8_dyn(
    const uint8_t * __restrict__ W_gate,
    const uint8_t * __restrict__ W_up,
    const BlockQ8_1 * __restrict__ X,
    float * __restrict__ Y_f32,
    BlockQ8_1 * __restrict__ Y_q8,
    const uint32_t * __restrict__ iq3xxs_grid,
    const uint32_t * __restrict__ iq3s_grid,
    int M, int K, size_t row_bytes)
{
    __shared__ float s_out[32];
    const int nb256   = K >> 8;
    const int nb_q8   = K >> 5;
    const int nb_out  = M >> 5;
    const int out_blk = blockIdx.x;
    const int tok     = blockIdx.y;
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const BlockQ8_1 * xt = X + (size_t)tok * nb_q8;

    #pragma unroll
    for (int r_it = 0; r_it < 4; ++r_it) {
        const int r_loc = r_it * 8 + wave_id;
        const int row   = out_blk * 32 + r_loc;
        const uint8_t * wg = W_gate + (size_t)row * row_bytes;
        const uint8_t * wu = W_up   + (size_t)row * row_bytes;
        float ag = 0.0f, au = 0.0f;
        for (int b = 0; b < nb256; ++b) {
            ag += dot_256_lane<QT>(wg, b, xt + b * 8, lane, iq3xxs_grid, iq3s_grid);
            au += dot_256_lane<QT>(wu, b, xt + b * 8, lane, iq3xxs_grid, iq3s_grid);
        }
        const float sg = warp_sum32(ag);
        const float su = warp_sum32(au);
        if (lane == 0) s_out[r_loc] = silu_f32(sg) * su;
    }
    __syncthreads();

    if (wave_id == 0) {
        const float v = s_out[lane];
        if (Y_f32) Y_f32[(size_t)tok * M + out_blk * 32 + lane] = v;
        if (Y_q8)  wave32_store_q8_1(v, Y_q8 + (size_t)tok * nb_out + out_blk, lane);
    }
}

// Universal Fused LM-Head + Per-WG Argmax (supports T = 1..8 and ANY quant type!)
template <GgmlType QT>
__global__ __launch_bounds__(256)
void kernel_lm_head_argmax_dyn(
    const uint8_t * __restrict__ W,
    const BlockQ8_1 * __restrict__ X,
    float * __restrict__ part_val,
    int32_t * __restrict__ part_id,
    const uint32_t * __restrict__ iq3xxs_grid,
    const uint32_t * __restrict__ iq3s_grid,
    int M, int K, int T, size_t row_bytes)
{
    __shared__ float   s_v[8][8];
    __shared__ int32_t s_i[8][8];

    const int wave_id  = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int row_base = blockIdx.x * 32 + wave_id;
    const int nb256    = K >> 8;
    const int nb_q8    = K >> 5;

    float   best_v[8];
    int32_t best_i[8];
    for (int t = 0; t < T; ++t) { best_v[t] = -1e38f; best_i[t] = 0; }

    for (int r_it = 0; r_it < 4; ++r_it) {
        const int row = row_base + r_it * 8;
        if (row >= M) break;
        const uint8_t * wrow = W + (size_t)row * row_bytes;
        float acc[8];
        for (int t = 0; t < T; ++t) acc[t] = 0.0f;
        for (int b = 0; b < nb256; ++b) {
            for (int t = 0; t < T; ++t) {
                acc[t] += dot_256_lane<QT>(wrow, b, X + (size_t)t * nb_q8 + b * 8, lane, iq3xxs_grid, iq3s_grid);
            }
        }
        for (int t = 0; t < T; ++t) {
            const float s0 = warp_sum32(acc[t]);
            if (lane == 0 && (s0 > best_v[t] || (s0 == best_v[t] && row < best_i[t]))) {
                best_v[t] = s0;
                best_i[t] = row;
            }
        }
    }

    if (lane == 0) {
        for (int t = 0; t < T; ++t) {
            s_v[t][wave_id] = best_v[t];
            s_i[t][wave_id] = best_i[t];
        }
    }
    __syncthreads();

    if (wave_id == 0 && lane < 8) {
        for (int t = 0; t < T; ++t) {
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

__global__ __launch_bounds__(256)
void kernel_argmax_part_finalize_dyn(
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

// ============================================================================
// 2. Universal MoE Gate + Up + SwiGLU -> BlockQ8_1 (Resident & Pointer-Table!)
//    Supports expert deduplication for T = 2..8 so duplicate experts read weights ONCE!
// ============================================================================
template <GgmlType QT, bool USE_PTRS>
__global__ __launch_bounds__(256)
void kernel_moe_swiglu_q8_dyn(
    const uint8_t * __restrict__ W_gate_base,
    const uint8_t * __restrict__ W_up_base,
    const void * const * __restrict__ gate_ptrs,
    const void * const * __restrict__ up_ptrs,
    const BlockQ8_1 * __restrict__ X,
    const int32_t * __restrict__ expert_ids,
    BlockQ8_1 * __restrict__ act_q8_out,
    const uint32_t * __restrict__ iq3xxs_grid,
    const uint32_t * __restrict__ iq3s_grid,
    int M, int K, int n_used, int T, size_t row_bytes, size_t exp_bytes)
{
    __shared__ float s_out[8][32];

    const int slot_global = blockIdx.y; // 0 .. T * n_used - 1
    const int total_slots = T * n_used;

    const uint8_t * wg_exp = nullptr;
    const uint8_t * wu_exp = nullptr;
    int match_slots[8];
    int match_toks[8];
    int n_match = 0;

    if constexpr (!USE_PTRS) {
        const int eid = expert_ids[slot_global];
        if (eid < 0) return;
        for (int s = 0; s < slot_global; ++s) {
            if (expert_ids[s] == eid) return; // handled by earlier representative slot!
        }
        for (int s = slot_global; s < total_slots && n_match < 8; ++s) {
            if (expert_ids[s] == eid) {
                match_slots[n_match] = s;
                match_toks[n_match]  = s / n_used;
                ++n_match;
            }
        }
        wg_exp = W_gate_base + (size_t)eid * exp_bytes;
        wu_exp = W_up_base   + (size_t)eid * exp_bytes;
    } else {
        const void * gp = gate_ptrs[slot_global];
        if (gp == nullptr) return;
        for (int s = 0; s < slot_global; ++s) {
            if (gate_ptrs[s] == gp) return;
        }
        for (int s = slot_global; s < total_slots && n_match < 8; ++s) {
            if (gate_ptrs[s] == gp) {
                match_slots[n_match] = s;
                match_toks[n_match]  = s / n_used;
                ++n_match;
            }
        }
        wg_exp = reinterpret_cast<const uint8_t *>(gp);
        wu_exp = reinterpret_cast<const uint8_t *>(up_ptrs[slot_global]);
    }

    const int out_blk = blockIdx.x;
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int nb256   = K >> 8;
    const int nb_q8   = K >> 5;
    const int nb_out  = M >> 5;

    #pragma unroll
    for (int r_it = 0; r_it < 4; ++r_it) {
        const int r_loc = r_it * 8 + wave_id;
        const int row   = out_blk * 32 + r_loc;
        const uint8_t * wg = wg_exp + (size_t)row * row_bytes;
        const uint8_t * wu = wu_exp + (size_t)row * row_bytes;
        float ag[8], au[8];
        for (int m = 0; m < n_match; ++m) { ag[m] = 0.0f; au[m] = 0.0f; }

        for (int b = 0; b < nb256; ++b) {
            for (int m = 0; m < n_match; ++m) {
                const BlockQ8_1 * xb = X + (size_t)match_toks[m] * nb_q8 + b * 8;
                ag[m] += dot_256_lane<QT>(wg, b, xb, lane, iq3xxs_grid, iq3s_grid);
                au[m] += dot_256_lane<QT>(wu, b, xb, lane, iq3xxs_grid, iq3s_grid);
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
        const float v = s_out[wave_id][lane];
        wave32_store_q8_1(v, act_q8_out + (size_t)match_slots[wave_id] * nb_out + out_blk, lane);
    }
}

// ============================================================================
// 3. Universal MoE Down + Routing-Weight Scale + Reduce (Resident & Pointer-Table!)
// ============================================================================
template <GgmlType QT, bool USE_PTRS>
__global__ __launch_bounds__(128)
void kernel_moe_down_reduce_dyn(
    const uint8_t * __restrict__ W_down_base,
    const void * const * __restrict__ down_ptrs,
    const BlockQ8_1 * __restrict__ act_q8,
    const int32_t * __restrict__ expert_ids,
    const float * __restrict__ expert_weights,
    const float * __restrict__ shared_out,
    float * __restrict__ out,
    const uint32_t * __restrict__ iq3xxs_grid,
    const uint32_t * __restrict__ iq3s_grid,
    int M, int K, int n_used, size_t row_bytes, size_t exp_bytes)
{
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 4 + wave_id;
    const int tok     = blockIdx.y;
    if (row >= M) return;

    const int nb256 = K >> 8;
    const int nb_q8 = K >> 5;
    float total = 0.0f;

    for (int e = 0; e < n_used; ++e) {
        const int slot = tok * n_used + e;
        const uint8_t * wd = nullptr;
        if constexpr (!USE_PTRS) {
            const int eid = expert_ids[slot];
            if (eid < 0) continue;
            wd = W_down_base + (size_t)eid * exp_bytes + (size_t)row * row_bytes;
        } else {
            const void * dp = down_ptrs[slot];
            if (dp == nullptr) continue;
            wd = reinterpret_cast<const uint8_t *>(dp) + (size_t)row * row_bytes;
        }
        const float wgt = expert_weights[slot];
        const BlockQ8_1 * xb = act_q8 + (size_t)slot * nb_q8;
        float acc = 0.0f;
        for (int b = 0; b < nb256; ++b) {
            acc += dot_256_lane<QT>(wd, b, xb + b * 8, lane, iq3xxs_grid, iq3s_grid);
        }
        total += wgt * warp_sum32(acc);
    }

    if (lane == 0) {
        if (shared_out) total += shared_out[(size_t)tok * M + row];
        out[(size_t)tok * M + row] = total;
    }
}

template <GgmlType QT>
__global__ __launch_bounds__(256)
void kernel_moe_swiglu_q8_table_dyn(
    const uint8_t * const * __restrict__ slab_table,
    size_t up_off_bytes,
    const BlockQ8_1 * __restrict__ X,
    const int32_t * __restrict__ expert_ids,
    BlockQ8_1 * __restrict__ act_q8_out,
    const uint32_t * __restrict__ iq3xxs_grid,
    const uint32_t * __restrict__ iq3s_grid,
    int M, int K, int n_used, int T, size_t row_bytes)
{
    __shared__ float s_out[8][32];
    const int slot_global = blockIdx.y;
    const int total_slots = T * n_used;
    const int eid = expert_ids[slot_global];
    if (eid < 0) return;

    int match_slots[8];
    int match_toks[8];
    int n_match = 0;
    if (T <= 8) {
        for (int s = 0; s < slot_global; ++s) {
            if (expert_ids[s] == eid) return;
        }
        for (int s = slot_global; s < total_slots && n_match < 8; ++s) {
            if (expert_ids[s] == eid) {
                match_slots[n_match] = s;
                match_toks[n_match]  = s / n_used;
                ++n_match;
            }
        }
    } else {
        match_slots[0] = slot_global;
        match_toks[0]  = slot_global / n_used;
        n_match = 1;
    }
    const uint8_t * base   = slab_table[eid];
    const uint8_t * wg_exp = base;
    const uint8_t * wu_exp = base + up_off_bytes;

    const int out_blk = blockIdx.x;
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int nb256   = K >> 8;
    const int nb_q8   = K >> 5;
    const int nb_out  = M >> 5;

    #pragma unroll
    for (int r_it = 0; r_it < 4; ++r_it) {
        const int r_loc = r_it * 8 + wave_id;
        const int row   = out_blk * 32 + r_loc;
        const uint8_t * wg = wg_exp + (size_t)row * row_bytes;
        const uint8_t * wu = wu_exp + (size_t)row * row_bytes;
        float ag[8], au[8];
        for (int m = 0; m < n_match; ++m) { ag[m] = 0.0f; au[m] = 0.0f; }

        for (int b = 0; b < nb256; ++b) {
            for (int m = 0; m < n_match; ++m) {
                const BlockQ8_1 * xb = X + (size_t)match_toks[m] * nb_q8 + b * 8;
                ag[m] += dot_256_lane<QT>(wg, b, xb, lane, iq3xxs_grid, iq3s_grid);
                au[m] += dot_256_lane<QT>(wu, b, xb, lane, iq3xxs_grid, iq3s_grid);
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
        const float v = s_out[wave_id][lane];
        wave32_store_q8_1(v, act_q8_out + (size_t)match_slots[wave_id] * nb_out + out_blk, lane);
    }
}

template <GgmlType QT>
__global__ __launch_bounds__(128)
void kernel_moe_down_reduce_table_dyn(
    const uint8_t * const * __restrict__ slab_table,
    size_t down_off_bytes,
    const BlockQ8_1 * __restrict__ act_q8,
    const int32_t * __restrict__ expert_ids,
    const float * __restrict__ expert_weights,
    const float * __restrict__ shared_out,
    float * __restrict__ out,
    const uint32_t * __restrict__ iq3xxs_grid,
    const uint32_t * __restrict__ iq3s_grid,
    int M, int K, int n_used, size_t row_bytes)
{
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 4 + wave_id;
    const int tok     = blockIdx.y;
    if (row >= M) return;

    const int nb256 = K >> 8;
    const int nb_q8 = K >> 5;
    float total = 0.0f;

    for (int e = 0; e < n_used; ++e) {
        const int slot = tok * n_used + e;
        const int eid = expert_ids[slot];
        if (eid < 0) continue;
        const uint8_t * wd = slab_table[eid] + down_off_bytes + (size_t)row * row_bytes;
        const float wgt = expert_weights[slot];
        const BlockQ8_1 * xb = act_q8 + (size_t)slot * nb_q8;
        float acc = 0.0f;
        for (int b = 0; b < nb256; ++b) {
            acc += dot_256_lane<QT>(wd, b, xb + b * 8, lane, iq3xxs_grid, iq3s_grid);
        }
        total += wgt * warp_sum32(acc);
    }

    if (lane == 0) {
        if (shared_out) total += shared_out[(size_t)tok * M + row];
        out[(size_t)tok * M + row] = total;
    }
}

// ============================================================================
// 4. Universal Expert-Grouped MoE Prefill (ANY Gate/Up + Down quant combination!)
// ============================================================================
__global__ __launch_bounds__(256)
void kernel_moe_group_experts_dyn(
    const int32_t * __restrict__ expert_ids,
    int32_t * __restrict__ exp_counts,
    int32_t * __restrict__ exp_offsets,
    int32_t * __restrict__ grouped_slots,
    int total_slots, int n_expert)
{
    __shared__ int32_t s_cnt[256];
    __shared__ int32_t s_off[256];
    const int tid = threadIdx.x;
    if (tid < n_expert) s_cnt[tid] = 0;
    __syncthreads();

    for (int s = tid; s < total_slots; s += 256) {
        const int e = expert_ids[s];
        if (e >= 0 && e < n_expert) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int sum = 0;
        for (int e = 0; e < n_expert; ++e) {
            s_off[e] = sum;
            exp_offsets[e] = sum;
            exp_counts[e]  = s_cnt[e];
            sum += s_cnt[e];
        }
    }
    __syncthreads();

    for (int s = tid; s < total_slots; s += 256) {
        const int e = expert_ids[s];
        if (e >= 0 && e < n_expert) {
            const int dst = atomicAdd(&s_off[e], 1);
            grouped_slots[dst] = s;
        }
    }
}

template <GgmlType QT>
__global__ __launch_bounds__(256)
void kernel_moe_swiglu_q8_grouped_dyn(
    const uint8_t * __restrict__ W_gate,
    const uint8_t * __restrict__ W_up,
    const BlockQ8_1 * __restrict__ X,
    const int32_t * __restrict__ exp_counts,
    const int32_t * __restrict__ exp_offsets,
    const int32_t * __restrict__ grouped_slots,
    BlockQ8_1 * __restrict__ act_q8_out,
    const uint32_t * __restrict__ iq3xxs_grid,
    const uint32_t * __restrict__ iq3s_grid,
    int M, int K, int n_used, size_t row_bytes, size_t exp_stride_bytes)
{
    const int eid = blockIdx.y;
    const int cnt = exp_counts[eid];
    if (cnt == 0) return;
    const int off = exp_offsets[eid];

    __shared__ float s_out[8][32];
    const int out_blk = blockIdx.x;
    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int nb256   = K >> 8;
    const int nb_q8   = K >> 5;
    const int nb_out  = M >> 5;

    const uint8_t * wg_exp = W_gate + (size_t)eid * exp_stride_bytes;
    const uint8_t * wu_exp = W_up   + (size_t)eid * exp_stride_bytes;

    for (int base = 0; base < cnt; base += 8) {
        const int nm = min(8, cnt - base);
        int slots[8], toks[8];
        for (int m = 0; m < nm; ++m) {
            slots[m] = grouped_slots[off + base + m];
            toks[m]  = slots[m] / n_used;
        }
        #pragma unroll
        for (int r_it = 0; r_it < 4; ++r_it) {
            const int r_loc = r_it * 8 + wave_id;
            const int row   = out_blk * 32 + r_loc;
            const uint8_t * wg = wg_exp + (size_t)row * row_bytes;
            const uint8_t * wu = wu_exp + (size_t)row * row_bytes;
            float ag[8], au[8];
            for (int m = 0; m < nm; ++m) { ag[m] = 0.0f; au[m] = 0.0f; }
            for (int b = 0; b < nb256; ++b) {
                for (int m = 0; m < nm; ++m) {
                    const BlockQ8_1 * xb = X + (size_t)toks[m] * nb_q8 + b * 8;
                    ag[m] += dot_256_lane<QT>(wg, b, xb, lane, iq3xxs_grid, iq3s_grid);
                    au[m] += dot_256_lane<QT>(wu, b, xb, lane, iq3xxs_grid, iq3s_grid);
                }
            }
            for (int m = 0; m < nm; ++m) {
                const float sg = warp_sum32(ag[m]);
                const float su = warp_sum32(au[m]);
                if (lane == 0) s_out[m][r_loc] = silu_f32(sg) * su;
            }
        }
        __syncthreads();
        if (wave_id < nm) {
            const float v = s_out[wave_id][lane];
            wave32_store_q8_1(v, act_q8_out + (size_t)slots[wave_id] * nb_out + out_blk, lane);
        }
        __syncthreads();
    }
}

template <GgmlType QT>
__global__ __launch_bounds__(256)
void kernel_moe_down_grouped_atomic_dyn(
    const uint8_t * __restrict__ W_down,
    const BlockQ8_1 * __restrict__ act_q8,
    const int32_t * __restrict__ exp_counts,
    const int32_t * __restrict__ exp_offsets,
    const int32_t * __restrict__ grouped_slots,
    const float * __restrict__ expert_weights,
    float * __restrict__ out,
    const uint32_t * __restrict__ iq3xxs_grid,
    const uint32_t * __restrict__ iq3s_grid,
    int M, int K, int n_used, size_t row_bytes, size_t exp_stride_bytes)
{
    const int eid = blockIdx.y;
    const int cnt = exp_counts[eid];
    if (cnt == 0) return;
    const int off = exp_offsets[eid];

    const int wave_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 8 + wave_id;
    if (row >= M) return;

    const int nb256 = K >> 8;
    const int nb_q8 = K >> 5;
    const uint8_t * wd = W_down + (size_t)eid * exp_stride_bytes + (size_t)row * row_bytes;

    for (int base = 0; base < cnt; base += 8) {
        const int nm = min(8, cnt - base);
        int   slots[8], toks[8];
        float wgts[8], acc[8];
        for (int m = 0; m < nm; ++m) {
            slots[m] = grouped_slots[off + base + m];
            toks[m]  = slots[m] / n_used;
            wgts[m]  = expert_weights[slots[m]];
            acc[m]   = 0.0f;
        }
        for (int b = 0; b < nb256; ++b) {
            for (int m = 0; m < nm; ++m) {
                acc[m] += dot_256_lane<QT>(wd, b, act_q8 + (size_t)slots[m] * nb_q8 + b * 8, lane, iq3xxs_grid, iq3s_grid);
            }
        }
        for (int m = 0; m < nm; ++m) {
            const float s = warp_sum32(acc[m]) * wgts[m];
            if (lane == 0) atomicAdd(&out[(size_t)toks[m] * M + row], s);
        }
    }
}

#define DISPATCH_DYN_QT(QT_VAR, MACRO_CALL) \
    switch (QT_VAR) { \
        case GgmlType::IQ3_XXS: MACRO_CALL(GgmlType::IQ3_XXS); break; \
        case GgmlType::IQ3_S:   MACRO_CALL(GgmlType::IQ3_S);   break; \
        case GgmlType::Q3_K:    MACRO_CALL(GgmlType::Q3_K);    break; \
        case GgmlType::Q2_K:    MACRO_CALL(GgmlType::Q2_K);    break; \
        case GgmlType::IQ4_XS:  MACRO_CALL(GgmlType::IQ4_XS);  break; \
        case GgmlType::IQ4_NL:  MACRO_CALL(GgmlType::IQ4_NL);  break; \
        case GgmlType::Q4_K:    MACRO_CALL(GgmlType::Q4_K);    break; \
        case GgmlType::Q5_K:    MACRO_CALL(GgmlType::Q5_K);    break; \
        case GgmlType::Q6_K:    MACRO_CALL(GgmlType::Q6_K);    break; \
        case GgmlType::Q8_0:    MACRO_CALL(GgmlType::Q8_0);    break; \
        case GgmlType::Q4_0:    MACRO_CALL(GgmlType::Q4_0);    break; \
        case GgmlType::Q5_0:    MACRO_CALL(GgmlType::Q5_0);    break; \
        case GgmlType::F16:     MACRO_CALL(GgmlType::F16);     break; \
        case GgmlType::BF16:    MACRO_CALL(GgmlType::BF16);    break; \
        default: throw std::runtime_error(std::string("Unsupported GgmlType in dynamic HIP kernel: ") + ggml_type_info(QT_VAR).name); \
    }

} // namespace

void init_dyn_quant_tables() {
    g_dyn_tables.ensure();
}

void launch_gemv_dyn(
    GgmlType type, const void * W, const BlockQ8_1 * x, float * y,
    int M, int K, int T, float scale_const, hipStream_t stream)
{
    // Route to hyper-tuned existing fast paths first (zero regression on UD-IQ4_XS!)
    if (type == GgmlType::Q8_0) {
        launch_gemv_q8_0(static_cast<const BlockQ8_0 *>(W), x, y, M, K, T, scale_const, stream);
        return;
    }
    if (type == GgmlType::Q5_K) {
        launch_gemv_q5_k(static_cast<const BlockQ5_K *>(W), x, y, M, K, T, scale_const, stream);
        return;
    }
    if (type == GgmlType::Q6_K) {
        launch_gemv_q6_k(static_cast<const BlockQ6_K *>(W), x, y, M, K, T, scale_const, stream);
        return;
    }
    if (type == GgmlType::Q4_0 && K == 2048 && T <= 4) {
        launch_gemv_q4_0(static_cast<const BlockQ4_0 *>(W), x, y, M, K, T, scale_const, stream);
        return;
    }

    g_dyn_tables.ensure();
    const size_t rb = ggml_row_bytes(type, (uint64_t)K);
    const auto * g3x = g_dyn_tables.d_iq3xxs_grid.as<uint32_t>();
    const auto * g3s = g_dyn_tables.d_iq3s_grid.as<uint32_t>();
    const auto * w8  = static_cast<const uint8_t *>(W);

    if (T <= 4) {
        dim3 grid((M + 7) / 8, 1), block(256);
        #define RUN_GEMV_4(QT) hipLaunchKernelGGL((kernel_gemv_dyn_generic<QT, 4>), grid, block, 0, stream, w8, x, y, g3x, g3s, M, K, T, rb, scale_const)
        DISPATCH_DYN_QT(type, RUN_GEMV_4)
        #undef RUN_GEMV_4
    } else {
        dim3 grid((M + 7) / 8, (T + 7) / 8), block(256);
        #define RUN_GEMV_8(QT) hipLaunchKernelGGL((kernel_gemv_dyn_generic<QT, 8>), grid, block, 0, stream, w8, x, y, g3x, g3s, M, K, T, rb, scale_const)
        DISPATCH_DYN_QT(type, RUN_GEMV_8)
        #undef RUN_GEMV_8
    }
}

void launch_gemv_swiglu_dyn(
    GgmlType type, const void * W_gate, const void * W_up, const BlockQ8_1 * x,
    float * y_f32, BlockQ8_1 * y_q8, int M, int K, int T, hipStream_t stream)
{
    if (type == GgmlType::Q8_0) {
        launch_gemv_q8_0_swiglu(static_cast<const BlockQ8_0 *>(W_gate), static_cast<const BlockQ8_0 *>(W_up),
                                x, y_f32, y_q8, M, K, T, stream);
        return;
    }
    if (type == GgmlType::Q5_K) {
        launch_gemv_q5_k_swiglu(static_cast<const BlockQ5_K *>(W_gate), static_cast<const BlockQ5_K *>(W_up),
                                x, y_f32, y_q8, M, K, T, stream);
        return;
    }
    g_dyn_tables.ensure();
    const size_t rb = ggml_row_bytes(type, (uint64_t)K);
    const auto * g3x = g_dyn_tables.d_iq3xxs_grid.as<uint32_t>();
    const auto * g3s = g_dyn_tables.d_iq3s_grid.as<uint32_t>();
    dim3 grid(M / 32, T), block(256);
    #define RUN_SWIGLU(QT) hipLaunchKernelGGL((kernel_gemv_swiglu_q8_dyn<QT>), grid, block, 0, stream, \
        static_cast<const uint8_t *>(W_gate), static_cast<const uint8_t *>(W_up), x, y_f32, y_q8, g3x, g3s, M, K, rb)
    DISPATCH_DYN_QT(type, RUN_SWIGLU)
    #undef RUN_SWIGLU
}

void launch_lm_head_argmax_dyn(
    GgmlType type, const void * W, const BlockQ8_1 * x,
    int32_t * out_ids, const int32_t * id_map,
    int M, int K, int T, hipStream_t stream,
    int32_t * host_out_ids, uint32_t * host_ready_flag)
{
    if (type == GgmlType::Q6_K && K == 2048 && T <= 8) {
        launch_gemv_q6_k_argmax(static_cast<const BlockQ6_K *>(W), x, out_ids, id_map, M, K, T, stream,
                                host_out_ids, host_ready_flag);
        return;
    }
    if (type == GgmlType::Q4_0 && K == 2048 && T <= 4) {
        launch_gemv_q4_0_argmax(static_cast<const BlockQ4_0 *>(W), x, out_ids, id_map, M, K, T, stream,
                                host_out_ids, host_ready_flag);
        return;
    }
    if (T < 1 || T > 8) throw std::runtime_error("launch_lm_head_argmax_dyn: T must be 1..8");
    g_dyn_tables.ensure();
    const int n_parts = (M + 31) / 32;
    const size_t rb   = ggml_row_bytes(type, (uint64_t)K);
    const auto * g3x  = g_dyn_tables.d_iq3xxs_grid.as<uint32_t>();
    const auto * g3s  = g_dyn_tables.d_iq3s_grid.as<uint32_t>();
    float   * pv      = g_dyn_tables.d_part_val.as<float>();
    int32_t * pi      = g_dyn_tables.d_part_id.as<int32_t>();
    dim3 grid(n_parts), block(256);
    #define RUN_HEAD_AM(QT) hipLaunchKernelGGL((kernel_lm_head_argmax_dyn<QT>), grid, block, 0, stream, \
        static_cast<const uint8_t *>(W), x, pv, pi, g3x, g3s, M, K, T, rb)
    DISPATCH_DYN_QT(type, RUN_HEAD_AM)
    #undef RUN_HEAD_AM
    hipLaunchKernelGGL(kernel_argmax_part_finalize_dyn, dim3(T), dim3(256), 0, stream,
                       pv, pi, out_ids, id_map, n_parts, host_out_ids, host_ready_flag);
}

void launch_moe_swiglu_q8_dyn(
    GgmlType type, const void * W_gate, const void * W_up,
    const BlockQ8_1 * x, const int32_t * expert_ids,
    BlockQ8_1 * act_q8_out, int M, int K, int n_used, int T, hipStream_t stream)
{
    if (type == GgmlType::IQ4_XS && T <= 8) {
        if (T == 1) {
            launch_moe_iq4_xs_swiglu_q8(static_cast<const BlockIQ4_XS *>(W_gate),
                                        static_cast<const BlockIQ4_XS *>(W_up),
                                        x, expert_ids, act_q8_out, M, K, n_used, 1, stream);
        } else {
            launch_moe_iq4_xs_swiglu_q8_dedup(static_cast<const BlockIQ4_XS *>(W_gate),
                                              static_cast<const BlockIQ4_XS *>(W_up),
                                              x, expert_ids, act_q8_out, M, K, n_used, T, stream);
        }
        return;
    }
    if (type == GgmlType::Q5_K && T <= 8) {
        launch_moe_q5_k_swiglu_q8(static_cast<const BlockQ5_K *>(W_gate),
                                  static_cast<const BlockQ5_K *>(W_up),
                                  x, expert_ids, act_q8_out, M, K, n_used, T, stream);
        return;
    }
    if (type == GgmlType::Q4_0 && T <= 8) {
        launch_moe_q4_0_swiglu_q8(static_cast<const BlockQ4_0 *>(W_gate),
                                  static_cast<const BlockQ4_0 *>(W_up),
                                  x, expert_ids, act_q8_out, M, K, n_used, T, stream);
        return;
    }
    g_dyn_tables.ensure();
    const size_t rb  = ggml_row_bytes(type, (uint64_t)K);
    const size_t eb  = rb * (size_t)M;
    const auto * g3x = g_dyn_tables.d_iq3xxs_grid.as<uint32_t>();
    const auto * g3s = g_dyn_tables.d_iq3s_grid.as<uint32_t>();
    dim3 grid(M / 32, n_used * T), block(256);
    #define RUN_MOE_GU(QT) hipLaunchKernelGGL((kernel_moe_swiglu_q8_dyn<QT, false>), grid, block, 0, stream, \
        static_cast<const uint8_t *>(W_gate), static_cast<const uint8_t *>(W_up), nullptr, nullptr, \
        x, expert_ids, act_q8_out, g3x, g3s, M, K, n_used, T, rb, eb)
    DISPATCH_DYN_QT(type, RUN_MOE_GU)
    #undef RUN_MOE_GU
}

void launch_moe_swiglu_q8_ptrs_dyn(
    GgmlType type, const void * const * gate_ptrs, const void * const * up_ptrs,
    const BlockQ8_1 * x, BlockQ8_1 * act_q8_out,
    int M, int K, int n_used, int T, hipStream_t stream)
{
    if (type == GgmlType::IQ4_XS && T <= 8) {
        launch_moe_iq4_xs_swiglu_q8_ptrs(reinterpret_cast<const BlockIQ4_XS * const *>(gate_ptrs),
                                         reinterpret_cast<const BlockIQ4_XS * const *>(up_ptrs),
                                         x, act_q8_out, M, K, n_used, T, stream);
        return;
    }
    g_dyn_tables.ensure();
    const size_t rb  = ggml_row_bytes(type, (uint64_t)K);
    const size_t eb  = rb * (size_t)M;
    const auto * g3x = g_dyn_tables.d_iq3xxs_grid.as<uint32_t>();
    const auto * g3s = g_dyn_tables.d_iq3s_grid.as<uint32_t>();
    dim3 grid(M / 32, n_used * T), block(256);
    #define RUN_MOE_GUP(QT) hipLaunchKernelGGL((kernel_moe_swiglu_q8_dyn<QT, true>), grid, block, 0, stream, \
        nullptr, nullptr, gate_ptrs, up_ptrs, x, nullptr, act_q8_out, g3x, g3s, M, K, n_used, T, rb, eb)
    DISPATCH_DYN_QT(type, RUN_MOE_GUP)
    #undef RUN_MOE_GUP
}

void launch_moe_down_reduce_dyn(
    GgmlType type, const void * W_down, const BlockQ8_1 * act_q8,
    const int32_t * expert_ids, const float * expert_weights,
    const float * shared_out, float * out,
    int M, int K, int n_used, int T, hipStream_t stream)
{
    if (type == GgmlType::Q4_K) {
        launch_moe_q4_k_down_reduce(static_cast<const BlockQ4_K *>(W_down), act_q8,
                                    expert_ids, expert_weights, shared_out, out, M, K, n_used, T, stream);
        return;
    }
    if (type == GgmlType::Q5_K) {
        launch_moe_q5_k_down_reduce(static_cast<const BlockQ5_K *>(W_down), act_q8,
                                    expert_ids, expert_weights, shared_out, out, M, K, n_used, T, stream);
        return;
    }
    if (type == GgmlType::Q4_0) {
        launch_moe_q4_0_down_reduce(static_cast<const BlockQ4_0 *>(W_down), act_q8,
                                    expert_ids, expert_weights, shared_out, out, M, K, n_used, T, stream);
        return;
    }
    g_dyn_tables.ensure();
    const size_t rb  = ggml_row_bytes(type, (uint64_t)K);
    const size_t eb  = rb * (size_t)M;
    const auto * g3x = g_dyn_tables.d_iq3xxs_grid.as<uint32_t>();
    const auto * g3s = g_dyn_tables.d_iq3s_grid.as<uint32_t>();
    dim3 grid((M + 3) / 4, T), block(128);
    #define RUN_MOE_DN(QT) hipLaunchKernelGGL((kernel_moe_down_reduce_dyn<QT, false>), grid, block, 0, stream, \
        static_cast<const uint8_t *>(W_down), nullptr, act_q8, expert_ids, expert_weights, shared_out, out, \
        g3x, g3s, M, K, n_used, rb, eb)
    DISPATCH_DYN_QT(type, RUN_MOE_DN)
    #undef RUN_MOE_DN
}

void launch_moe_down_reduce_ptrs_dyn(
    GgmlType type, const void * const * down_ptrs, const BlockQ8_1 * act_q8,
    const float * expert_weights, const float * shared_out, float * out,
    int M, int K, int n_used, int T, hipStream_t stream)
{
    if (type == GgmlType::Q4_K) {
        launch_moe_q4_k_down_reduce_ptrs(reinterpret_cast<const BlockQ4_K * const *>(down_ptrs), act_q8,
                                         expert_weights, shared_out, out, M, K, n_used, T, stream);
        return;
    }
    g_dyn_tables.ensure();
    const size_t rb  = ggml_row_bytes(type, (uint64_t)K);
    const size_t eb  = rb * (size_t)M;
    const auto * g3x = g_dyn_tables.d_iq3xxs_grid.as<uint32_t>();
    const auto * g3s = g_dyn_tables.d_iq3s_grid.as<uint32_t>();
    dim3 grid((M + 3) / 4, T), block(128);
    #define RUN_MOE_DNP(QT) hipLaunchKernelGGL((kernel_moe_down_reduce_dyn<QT, true>), grid, block, 0, stream, \
        nullptr, down_ptrs, act_q8, nullptr, expert_weights, shared_out, out, g3x, g3s, M, K, n_used, rb, eb)
    DISPATCH_DYN_QT(type, RUN_MOE_DNP)
    #undef RUN_MOE_DNP
}

void launch_moe_prefill_grouped_dyn(
    GgmlType gate_type, GgmlType down_type,
    const void * W_gate, const void * W_up, const void * W_down,
    const BlockQ8_1 * x_q8, const int32_t * expert_ids, const float * expert_weights,
    const float * shared_out, BlockQ8_1 * act_q8_tmp, float * out,
    int32_t * d_exp_counts, int32_t * d_exp_offsets, int32_t * d_grouped_slots,
    int M_ff, int H, int n_expert, int n_used, int T, hipStream_t stream,
    size_t exp_byte_stride)
{
    // Keep our hyper-tuned WMMA IQ4_XS + Q4_K fast path!
    if (gate_type == GgmlType::IQ4_XS && down_type == GgmlType::Q4_K) {
        launch_moe_prefill_grouped(static_cast<const BlockIQ4_XS *>(W_gate),
                                   static_cast<const BlockIQ4_XS *>(W_up),
                                   static_cast<const BlockQ4_K *>(W_down),
                                   x_q8, expert_ids, expert_weights, shared_out, act_q8_tmp, out,
                                   d_exp_counts, d_exp_offsets, d_grouped_slots,
                                   M_ff, H, n_expert, n_used, T, stream, exp_byte_stride);
        return;
    }
    g_dyn_tables.ensure();
    const int total_slots = T * n_used;
    hipLaunchKernelGGL(kernel_moe_group_experts_dyn, dim3(1), dim3(256), 0, stream,
                       expert_ids, d_exp_counts, d_exp_offsets, d_grouped_slots, total_slots, n_expert);

    const auto * g3x = g_dyn_tables.d_iq3xxs_grid.as<uint32_t>();
    const auto * g3s = g_dyn_tables.d_iq3s_grid.as<uint32_t>();
    const size_t gate_rb = ggml_row_bytes(gate_type, (uint64_t)H);
    const size_t gate_eb = (exp_byte_stride > 0) ? exp_byte_stride : (gate_rb * (size_t)M_ff);
    #define RUN_GRP_GU(QT) hipLaunchKernelGGL((kernel_moe_swiglu_q8_grouped_dyn<QT>), \
        dim3(M_ff / 32, n_expert), dim3(256), 0, stream, \
        static_cast<const uint8_t *>(W_gate), static_cast<const uint8_t *>(W_up), x_q8, \
        d_exp_counts, d_exp_offsets, d_grouped_slots, act_q8_tmp, g3x, g3s, M_ff, H, n_used, gate_rb, gate_eb)
    DISPATCH_DYN_QT(gate_type, RUN_GRP_GU)
    #undef RUN_GRP_GU

    if (shared_out != nullptr) {
        HIP_CHECK(hipMemcpyAsync(out, shared_out, (size_t)T * H * sizeof(float), hipMemcpyDeviceToDevice, stream));
    } else {
        HIP_CHECK(hipMemsetAsync(out, 0, (size_t)T * H * sizeof(float), stream));
    }
    const size_t down_rb = ggml_row_bytes(down_type, (uint64_t)M_ff);
    const size_t down_eb = (exp_byte_stride > 0) ? exp_byte_stride : (down_rb * (size_t)H);
    #define RUN_GRP_DN(QT) hipLaunchKernelGGL((kernel_moe_down_grouped_atomic_dyn<QT>), \
        dim3((H + 7) / 8, n_expert), dim3(256), 0, stream, \
        static_cast<const uint8_t *>(W_down), act_q8_tmp, d_exp_counts, d_exp_offsets, d_grouped_slots, \
        expert_weights, out, g3x, g3s, H, M_ff, n_used, down_rb, down_eb)
    DISPATCH_DYN_QT(down_type, RUN_GRP_DN)
    #undef RUN_GRP_DN
}

void launch_moe_swiglu_q8_table_dyn(
    GgmlType type, const uint8_t * const * slab_table, size_t up_off_bytes,
    const BlockQ8_1 * x, const int32_t * expert_ids,
    BlockQ8_1 * act_q8_out,
    int M, int K, int n_used, int T, hipStream_t stream)
{
    if (type == GgmlType::IQ4_XS) {
        launch_moe_iq4_xs_swiglu_q8_table(slab_table, up_off_bytes, x, expert_ids, act_q8_out,
                                          M, K, n_used, T, stream);
        return;
    }
    g_dyn_tables.ensure();
    const size_t rb  = ggml_row_bytes(type, (uint64_t)K);
    const auto * g3x = g_dyn_tables.d_iq3xxs_grid.as<uint32_t>();
    const auto * g3s = g_dyn_tables.d_iq3s_grid.as<uint32_t>();
    dim3 grid(M / 32, n_used * T), block(256);
    #define RUN_MOE_TGU(QT) hipLaunchKernelGGL((kernel_moe_swiglu_q8_table_dyn<QT>), grid, block, 0, stream, \
        slab_table, up_off_bytes, x, expert_ids, act_q8_out, g3x, g3s, M, K, n_used, T, rb)
    DISPATCH_DYN_QT(type, RUN_MOE_TGU)
    #undef RUN_MOE_TGU
}

void launch_moe_down_reduce_table_dyn(
    GgmlType type, const uint8_t * const * slab_table, size_t down_off_bytes,
    const BlockQ8_1 * act_q8, const int32_t * expert_ids,
    const float * expert_weights, const float * shared_out, float * out,
    int M, int K, int n_used, int T, hipStream_t stream)
{
    if (type == GgmlType::Q4_K) {
        launch_moe_q4_k_down_reduce_table(slab_table, down_off_bytes, act_q8, expert_ids,
                                          expert_weights, shared_out, out, M, K, n_used, T, stream);
        return;
    }
    g_dyn_tables.ensure();
    const size_t rb  = ggml_row_bytes(type, (uint64_t)K);
    const auto * g3x = g_dyn_tables.d_iq3xxs_grid.as<uint32_t>();
    const auto * g3s = g_dyn_tables.d_iq3s_grid.as<uint32_t>();
    dim3 grid((M + 3) / 4, T), block(128);
    #define RUN_MOE_TDN(QT) hipLaunchKernelGGL((kernel_moe_down_reduce_table_dyn<QT>), grid, block, 0, stream, \
        slab_table, down_off_bytes, act_q8, expert_ids, expert_weights, shared_out, out, g3x, g3s, M, K, n_used, rb)
    DISPATCH_DYN_QT(type, RUN_MOE_TDN)
    #undef RUN_MOE_TDN
}

} // namespace qwen4
