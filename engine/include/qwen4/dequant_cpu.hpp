#pragma once

#include "qwen4/iq_tables.hpp"
#include "qwen4/types.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

namespace qwen4 {

inline float fp16_to_f32_cpu(uint16_t h) {
    uint32_t s = (h >> 15) & 1u;
    uint32_t e = (h >> 10) & 31u;
    uint32_t m = h & 1023u;
    if (e == 0) return (m == 0) ? (s ? -0.0f : 0.0f) : std::ldexp((s ? -1.0f : 1.0f) * (float)m, -24);
    if (e == 31) return 0.0f;
    uint32_t f = (s << 31) | ((e + 112) << 23) | (m << 13);
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

inline float bf16_to_f32_cpu(uint16_t b) {
    uint32_t f = (uint32_t)b << 16;
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

inline uint16_t f32_to_fp16_cpu(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x00800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t round_bit = 1u << (shift - 1);
        return (uint16_t)(sign | ((mant + round_bit) >> shift));
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
    mant += 0x00001000u;
    if (mant & 0x00800000u) { mant = 0; ++exp; if (exp >= 31) return (uint16_t)(sign | 0x7BFFu); }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

inline void quantize_row_q4_0_cpu(const float * src, BlockQ4_0 * dst, int n) {
    const int nb = n >> 5;
    for (int b = 0; b < nb; ++b) {
        const float * x = src + b * 32;
        float amax = 0.0f;
        float max_s = 0.0f;
        for (int i = 0; i < 32; ++i) {
            const float av = std::fabs(x[i]);
            if (av > amax) { amax = av; max_s = x[i]; }
        }
        const float d  = max_s / -8.0f;
        const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        dst[b].d = f32_to_fp16_cpu(d);
        for (int i = 0; i < 16; ++i) {
            int x0 = (int)(x[i]      * id + 8.5f);
            int x1 = (int)(x[i + 16] * id + 8.5f);
            if (x0 < 0) x0 = 0; else if (x0 > 15) x0 = 15;
            if (x1 < 0) x1 = 0; else if (x1 > 15) x1 = 15;
            dst[b].qs[i] = (uint8_t)((x0 & 0xF) | ((x1 & 0xF) << 4));
        }
    }
}

inline void get_scale_min_k4_cpu_u(int j, const uint8_t * q, uint8_t & d, uint8_t & m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)  | ((q[j - 0] >> 6) << 4);
    }
}

// Universal GGML row dequantizer (binary-exact match to ggml-quants.c)
inline void dequant_row_cpu(GgmlType type, const void * src, float * dst, int n) {
    switch (type) {
        case GgmlType::F32:
            std::memcpy(dst, src, (size_t)n * sizeof(float));
            return;

        case GgmlType::F16: {
            const auto * p = static_cast<const uint16_t *>(src);
            for (int i = 0; i < n; ++i) dst[i] = fp16_to_f32_cpu(p[i]);
            return;
        }

        case GgmlType::BF16: {
            const auto * p = static_cast<const uint16_t *>(src);
            for (int i = 0; i < n; ++i) dst[i] = bf16_to_f32_cpu(p[i]);
            return;
        }

        case GgmlType::Q4_0: {
            const auto * blk = static_cast<const BlockQ4_0 *>(src);
            const int nb = n / 32;
            for (int b = 0; b < nb; ++b) {
                const float d = fp16_to_f32_cpu(blk[b].d);
                for (int j = 0; j < 16; ++j) {
                    dst[b * 32 + j]      = d * (float)((int)(blk[b].qs[j] & 0xF) - 8);
                    dst[b * 32 + 16 + j] = d * (float)((int)(blk[b].qs[j] >> 4)  - 8);
                }
            }
            return;
        }

        case GgmlType::Q4_1: {
            const auto * blk = static_cast<const BlockQ4_1 *>(src);
            const int nb = n / 32;
            for (int b = 0; b < nb; ++b) {
                const float d = fp16_to_f32_cpu(blk[b].d);
                const float m = fp16_to_f32_cpu(blk[b].m);
                for (int j = 0; j < 16; ++j) {
                    dst[b * 32 + j]      = d * (float)(blk[b].qs[j] & 0xF) + m;
                    dst[b * 32 + 16 + j] = d * (float)(blk[b].qs[j] >> 4)  + m;
                }
            }
            return;
        }

        case GgmlType::Q5_0: {
            const auto * blk = static_cast<const BlockQ5_0 *>(src);
            const int nb = n / 32;
            for (int b = 0; b < nb; ++b) {
                const float d = fp16_to_f32_cpu(blk[b].d);
                uint32_t qh = 0;
                std::memcpy(&qh, blk[b].qh, 4);
                for (int j = 0; j < 16; ++j) {
                    const int xh0 = ((qh >> j) & 1u) << 4;
                    const int xh1 = ((qh >> (j + 16)) & 1u) << 4;
                    dst[b * 32 + j]      = d * (float)(((int)(blk[b].qs[j] & 0xF) | xh0) - 16);
                    dst[b * 32 + 16 + j] = d * (float)(((int)(blk[b].qs[j] >> 4)  | xh1) - 16);
                }
            }
            return;
        }

        case GgmlType::Q8_0: {
            const auto * blk = static_cast<const BlockQ8_0 *>(src);
            const int nb = n / 32;
            for (int b = 0; b < nb; ++b) {
                const float d = fp16_to_f32_cpu(blk[b].d);
                for (int j = 0; j < 32; ++j) dst[b * 32 + j] = d * (float)blk[b].qs[j];
            }
            return;
        }

        case GgmlType::IQ4_NL: {
            const auto * blk = static_cast<const BlockIQ4_NL *>(src);
            const int nb = n / 32;
            for (int b = 0; b < nb; ++b) {
                const float d = fp16_to_f32_cpu(blk[b].d);
                for (int j = 0; j < 16; ++j) {
                    dst[b * 32 + j]      = d * (float)KVALUES_IQ4NL[blk[b].qs[j] & 0xF];
                    dst[b * 32 + 16 + j] = d * (float)KVALUES_IQ4NL[blk[b].qs[j] >> 4];
                }
            }
            return;
        }

        case GgmlType::IQ4_XS: {
            const auto * blk = static_cast<const BlockIQ4_XS *>(src);
            const int nb = n / 256;
            for (int b = 0; b < nb; ++b) {
                const float d = fp16_to_f32_cpu(blk[b].d);
                const uint8_t * qs = blk[b].qs;
                for (int ib = 0; ib < 8; ++ib) {
                    const int ls = ((blk[b].scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF)
                                 | (((blk[b].scales_h >> (2 * ib)) & 3) << 4);
                    const float dl = d * (float)(ls - 32);
                    for (int j = 0; j < 16; ++j) {
                        dst[b * 256 + ib * 32 + j]      = dl * (float)KVALUES_IQ4NL[qs[j] & 0xF];
                        dst[b * 256 + ib * 32 + 16 + j] = dl * (float)KVALUES_IQ4NL[qs[j] >> 4];
                    }
                    qs += 16;
                }
            }
            return;
        }

        case GgmlType::Q2_K: {
            const auto * blk = static_cast<const BlockQ2_K *>(src);
            const int nb = n / 256;
            float * y = dst;
            for (int b = 0; b < nb; ++b) {
                const float d = fp16_to_f32_cpu(blk[b].d);
                const float mn = fp16_to_f32_cpu(blk[b].dmin);
                const uint8_t * q = blk[b].qs;
                int is = 0;
                for (int half = 0; half < 2; ++half) {
                    int shift = 0;
                    for (int j = 0; j < 4; ++j) {
                        uint8_t sc = blk[b].scales[is++];
                        float dl = d * (sc & 0xF), ml = mn * (sc >> 4);
                        for (int l = 0; l < 16; ++l) *y++ = dl * (float)((q[l] >> shift) & 3) - ml;
                        sc = blk[b].scales[is++];
                        dl = d * (sc & 0xF); ml = mn * (sc >> 4);
                        for (int l = 0; l < 16; ++l) *y++ = dl * (float)((q[l + 16] >> shift) & 3) - ml;
                        shift += 2;
                    }
                    q += 32;
                }
            }
            return;
        }

        case GgmlType::Q3_K: {
            const auto * blk = static_cast<const BlockQ3_K *>(src);
            const int nb = n / 256;
            float * y = dst;
            for (int b = 0; b < nb; ++b) {
                const float d_all = fp16_to_f32_cpu(blk[b].d);
                const uint8_t * q  = blk[b].qs;
                const uint8_t * hm = blk[b].hmask;
                uint32_t aux[4] = {};
                std::memcpy(aux, blk[b].scales, 12);
                const uint32_t tmp = aux[2];
                aux[2] = ((aux[0] >> 4) & 0x0F0F0F0Fu) | (((tmp >> 4) & 0x03030303u) << 4);
                aux[3] = ((aux[1] >> 4) & 0x0F0F0F0Fu) | (((tmp >> 6) & 0x03030303u) << 4);
                aux[0] = (aux[0] & 0x0F0F0F0Fu) | (((tmp >> 0) & 0x03030303u) << 4);
                aux[1] = (aux[1] & 0x0F0F0F0Fu) | (((tmp >> 2) & 0x03030303u) << 4);
                const int8_t * scales = reinterpret_cast<const int8_t *>(aux);
                uint8_t m = 1;
                int is = 0;
                for (int half = 0; half < 2; ++half) {
                    int shift = 0;
                    for (int j = 0; j < 4; ++j) {
                        float dl = d_all * (float)(scales[is++] - 32);
                        for (int l = 0; l < 16; ++l)
                            *y++ = dl * (float)((int)((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4));
                        dl = d_all * (float)(scales[is++] - 32);
                        for (int l = 0; l < 16; ++l)
                            *y++ = dl * (float)((int)((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4));
                        shift += 2;
                        m <<= 1;
                    }
                    q += 32;
                }
            }
            return;
        }

        case GgmlType::Q4_K: {
            const auto * blk = static_cast<const BlockQ4_K *>(src);
            const int nb = n / 256;
            for (int b = 0; b < nb; ++b) {
                const float d = fp16_to_f32_cpu(blk[b].d), dm = fp16_to_f32_cpu(blk[b].dmin);
                const uint8_t * q = blk[b].qs;
                int is = 0;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc, m;
                    get_scale_min_k4_cpu_u(is + 0, blk[b].scales, sc, m);
                    const float d1 = d * sc, m1 = dm * m;
                    get_scale_min_k4_cpu_u(is + 1, blk[b].scales, sc, m);
                    const float d2 = d * sc, m2 = dm * m;
                    for (int l = 0; l < 32; ++l) dst[b * 256 + j + l]      = d1 * (q[l] & 0xF) - m1;
                    for (int l = 0; l < 32; ++l) dst[b * 256 + j + 32 + l] = d2 * (q[l] >> 4)  - m2;
                    q += 32; is += 2;
                }
            }
            return;
        }

        case GgmlType::Q5_K: {
            const auto * blk = static_cast<const BlockQ5_K *>(src);
            const int nb = n / 256;
            for (int b = 0; b < nb; ++b) {
                const float d = fp16_to_f32_cpu(blk[b].d), dm = fp16_to_f32_cpu(blk[b].dmin);
                const uint8_t * ql = blk[b].qs;
                const uint8_t * qh = blk[b].qh;
                int is = 0;
                uint8_t u1 = 1, u2 = 2;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc, m;
                    get_scale_min_k4_cpu_u(is + 0, blk[b].scales, sc, m);
                    const float d1 = d * sc, m1 = dm * m;
                    get_scale_min_k4_cpu_u(is + 1, blk[b].scales, sc, m);
                    const float d2 = d * sc, m2 = dm * m;
                    for (int l = 0; l < 32; ++l) dst[b * 256 + j + l]      = d1 * ((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - m1;
                    for (int l = 0; l < 32; ++l) dst[b * 256 + j + 32 + l] = d2 * ((ql[l] >> 4)  + ((qh[l] & u2) ? 16 : 0)) - m2;
                    ql += 32; is += 2; u1 <<= 2; u2 <<= 2;
                }
            }
            return;
        }

        case GgmlType::Q6_K: {
            const auto * blk = static_cast<const BlockQ6_K *>(src);
            const int nb = n / 256;
            for (int b = 0; b < nb; ++b) {
                const float d = fp16_to_f32_cpu(blk[b].d);
                const uint8_t * ql = blk[b].ql;
                const uint8_t * qh = blk[b].qh;
                const int8_t  * sc = blk[b].scales;
                float * y = dst + b * 256;
                for (int half = 0; half < 2; ++half) {
                    for (int l = 0; l < 32; ++l) {
                        const int is = l / 16;
                        const int q1 = (int)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                        const int q2 = (int)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        const int q3 = (int)((ql[l +  0] >>  4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                        const int q4 = (int)((ql[l + 32] >>  4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                        y[l +  0] = d * sc[is + 0] * q1;
                        y[l + 32] = d * sc[is + 2] * q2;
                        y[l + 64] = d * sc[is + 4] * q3;
                        y[l + 96] = d * sc[is + 6] * q4;
                    }
                    y += 128; ql += 64; qh += 32; sc += 8;
                }
            }
            return;
        }

        case GgmlType::IQ3_XXS: {
            const auto * blk = static_cast<const BlockIQ3_XXS *>(src);
            const int nb = n / 256;
            float * y = dst;
            for (int b = 0; b < nb; ++b) {
                const float d = fp16_to_f32_cpu(blk[b].d);
                const uint8_t * qs = blk[b].qs;
                const uint8_t * sc_sg = qs + 64;
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    uint32_t aux32 = 0;
                    std::memcpy(&aux32, sc_sg + 4 * ib32, 4);
                    const float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
                    for (int l = 0; l < 4; ++l) {
                        const uint8_t signs = KSIGNS_IQ2XS[(aux32 >> (7 * l)) & 127u];
                        const uint32_t g1 = IQ3XXS_GRID[qs[2 * l + 0]];
                        const uint32_t g2 = IQ3XXS_GRID[qs[2 * l + 1]];
                        for (int j = 0; j < 4; ++j) {
                            y[j + 0] = db * (float)((g1 >> (8 * j)) & 0xFFu) * ((signs & (1u << (j + 0))) ? -1.0f : 1.0f);
                            y[j + 4] = db * (float)((g2 >> (8 * j)) & 0xFFu) * ((signs & (1u << (j + 4))) ? -1.0f : 1.0f);
                        }
                        y += 8;
                    }
                    qs += 8;
                }
            }
            return;
        }

        case GgmlType::IQ3_S: {
            const auto * blk = static_cast<const BlockIQ3_S *>(src);
            const int nb = n / 256;
            float * y = dst;
            for (int b = 0; b < nb; ++b) {
                const float d = fp16_to_f32_cpu(blk[b].d);
                const uint8_t * qs = blk[b].qs;
                const uint8_t * qh = blk[b].qh;
                const uint8_t * signs = blk[b].signs;
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    const uint8_t sc_b = blk[b].scales[ib32 >> 1];
                    const int sc4 = (ib32 & 1) ? (sc_b >> 4) : (sc_b & 0xF);
                    const float db = d * (float)(1 + 2 * sc4);
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t idx1 = qs[2 * l + 0] | (((uint32_t)qh[ib32] << (8 - 2 * l)) & 256u);
                        const uint32_t idx2 = qs[2 * l + 1] | (((uint32_t)qh[ib32] << (7 - 2 * l)) & 256u);
                        const uint32_t g1 = IQ3S_GRID[idx1];
                        const uint32_t g2 = IQ3S_GRID[idx2];
                        const uint8_t sgn = signs[ib32 * 4 + l];
                        for (int j = 0; j < 4; ++j) {
                            y[j + 0] = db * (float)((g1 >> (8 * j)) & 0xFFu) * ((sgn & (1u << (j + 0))) ? -1.0f : 1.0f);
                            y[j + 4] = db * (float)((g2 >> (8 * j)) & 0xFFu) * ((sgn & (1u << (j + 4))) ? -1.0f : 1.0f);
                        }
                        y += 8;
                    }
                    qs += 8;
                }
            }
            return;
        }

        default:
            throw std::runtime_error(std::string("dequant_row_cpu: unsupported GgmlType ") + ggml_type_info(type).name);
    }
}

} // namespace qwen4
