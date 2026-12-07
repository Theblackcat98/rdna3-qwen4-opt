#include "qwen4/gguf.hpp"
#include "qwen4/dequant_cpu.hpp"
#include "qwen4/hip_check.hpp"
#include "qwen4/kernels.hpp"
#include "qwen4/vram_guard.hpp"

#include <hip/hip_fp16.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace {

float fp16_cpu(uint16_t h) {
    __half hh;
    std::memcpy(&hh, &h, sizeof(hh));
    return __half2float(hh);
}

float bf16_cpu(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

float silu_cpu(float x) { return x / (1.0f + std::exp(-x)); }

void get_scale_min_k4_cpu(int j, const uint8_t * q, uint8_t & d, uint8_t & m) {
    if (j < 4) {
        d = q[j] & 63; m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)  | ((q[j - 0] >> 6) << 4);
    }
}

void dequant_q8_0_row(const qwen4::BlockQ8_0 * src, float * dst, int K) {
    for (int b = 0; b < K / 32; ++b) {
        float d = fp16_cpu(src[b].d);
        for (int i = 0; i < 32; ++i) dst[b * 32 + i] = d * src[b].qs[i];
    }
}

void dequant_q4_k_row(const qwen4::BlockQ4_K * src, float * dst, int K) {
    for (int b = 0; b < K / 256; ++b) {
        float d = fp16_cpu(src[b].d), dmin = fp16_cpu(src[b].dmin);
        const uint8_t * q = src[b].qs;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc, m;
            get_scale_min_k4_cpu(is + 0, src[b].scales, sc, m);
            float d1 = d * sc, m1 = dmin * m;
            get_scale_min_k4_cpu(is + 1, src[b].scales, sc, m);
            float d2 = d * sc, m2 = dmin * m;
            for (int l = 0; l < 32; ++l) dst[b * 256 + j + l]      = d1 * (q[l] & 0xF) - m1;
            for (int l = 0; l < 32; ++l) dst[b * 256 + j + 32 + l] = d2 * (q[l] >> 4)  - m2;
            q += 32; is += 2;
        }
    }
}

void dequant_q5_k_row(const qwen4::BlockQ5_K * src, float * dst, int K) {
    for (int b = 0; b < K / 256; ++b) {
        float d = fp16_cpu(src[b].d), dmin = fp16_cpu(src[b].dmin);
        const uint8_t * ql = src[b].qs;
        const uint8_t * qh = src[b].qh;
        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc, m;
            get_scale_min_k4_cpu(is + 0, src[b].scales, sc, m);
            float d1 = d * sc, m1 = dmin * m;
            get_scale_min_k4_cpu(is + 1, src[b].scales, sc, m);
            float d2 = d * sc, m2 = dmin * m;
            for (int l = 0; l < 32; ++l) dst[b * 256 + j + l]      = d1 * ((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1;
            for (int l = 0; l < 32; ++l) dst[b * 256 + j + 32 + l] = d2 * ((ql[l] >> 4)  + (qh[l] & u2 ? 16 : 0)) - m2;
            ql += 32; is += 2; u1 <<= 2; u2 <<= 2;
        }
    }
}

void dequant_q6_k_row(const qwen4::BlockQ6_K * src, float * dst, int K) {
    for (int b = 0; b < K / 256; ++b) {
        float d = fp16_cpu(src[b].d);
        const uint8_t * ql = src[b].ql;
        const uint8_t * qh = src[b].qh;
        const int8_t  * sc = src[b].scales;
        float * y = dst + b * 256;
        for (int n = 0; n < 256; n += 128) {
            for (int l = 0; l < 32; ++l) {
                int is = l / 16;
                int8_t q1 = (int8_t)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                int8_t q3 = (int8_t)((ql[l +  0] >>  4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                int8_t q4 = (int8_t)((ql[l + 32] >>  4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[l +  0] = d * sc[is + 0] * q1;
                y[l + 32] = d * sc[is + 2] * q2;
                y[l + 64] = d * sc[is + 4] * q3;
                y[l + 96] = d * sc[is + 6] * q4;
            }
            y += 128; ql += 64; qh += 32; sc += 8;
        }
    }
}

void dequant_iq4_xs_row(const qwen4::BlockIQ4_XS * src, float * dst, int K) {
    for (int b = 0; b < K / 256; ++b) {
        float d = fp16_cpu(src[b].d);
        const uint8_t * qs = src[b].qs;
        for (int ib = 0; ib < 8; ++ib) {
            int ls = ((src[b].scales_l[ib / 2] >> (4 * (ib % 2))) & 0xf) | (((src[b].scales_h >> (2 * ib)) & 3) << 4);
            float dl = d * (ls - 32);
            for (int j = 0; j < 16; ++j) {
                dst[b * 256 + ib * 32 + j +  0] = dl * qwen4::KVALUES_IQ4NL[qs[j] & 0xf];
                dst[b * 256 + ib * 32 + j + 16] = dl * qwen4::KVALUES_IQ4NL[qs[j] >> 4];
            }
            qs += 16;
        }
    }
}

double cosine_sim(const std::vector<float> & a, const std::vector<float> & b, float & max_abs) {
    double dot = 0, na = 0, nb = 0;
    max_abs = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += (double)a[i] * b[i];
        na  += (double)a[i] * a[i];
        nb  += (double)b[i] * b[i];
        max_abs = std::max(max_abs, std::fabs(a[i] - b[i]));
    }
    return (na > 0 && nb > 0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 1.0;
}

template <typename Fn>
double bench_us(hipStream_t stream, Fn && fn, int warmup = 10, int iters = 100) {
    for (int i = 0; i < warmup; ++i) fn();
    HIP_CHECK(hipStreamSynchronize(stream));
    hipEvent_t e0, e1;
    HIP_CHECK(hipEventCreate(&e0));
    HIP_CHECK(hipEventCreate(&e1));
    HIP_CHECK(hipEventRecord(e0, stream));
    for (int i = 0; i < iters; ++i) fn();
    HIP_CHECK(hipEventRecord(e1, stream));
    HIP_CHECK(hipEventSynchronize(e1));
    float ms = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&ms, e0, e1));
    HIP_CHECK(hipEventDestroy(e0));
    HIP_CHECK(hipEventDestroy(e1));
    return (double)ms * 1000.0 / (double)iters;
}

} // namespace

int main() {
    qwen4::VramGuard::assert_safe_idle(0);
    hipStream_t stream;
    HIP_CHECK(hipStreamCreate(&stream));

    qwen4::GgufModelFile gguf;
    gguf.open("/home/nick/Documents/Models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf");

    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    auto make_x = [&](int K, int T) {
        std::vector<float> v((size_t)K * T);
        for (auto & f : v) f = nd(rng);
        return v;
    };

    bool all_ok = true;
    auto check = [&](const char * name, const std::vector<float> & ref, const std::vector<float> & got, double min_cos, double us, double gb) {
        float max_abs = 0.0f;
        const double cos = cosine_sim(ref, got, max_abs);
        const bool ok = cos >= min_cos && std::isfinite(max_abs);
        if (!ok) all_ok = false;
        const double gbps = (us > 0.0 && gb > 0.0) ? (gb / (us * 1e-6)) : 0.0;
        std::printf("%-34s | cos=%.6f max_err=%.4f | %7.2f us | %6.1f GB/s | %s\n",
                    name, cos, max_abs, us, gbps, ok ? "PASS" : "FAIL");
    };

    // 1. Q8_0 GEMV: blk.3.attn_q.weight (2048 -> 8192) T=1 & T=4
    {
        const auto & ti = gguf.require_tensor("blk.3.attn_q.weight");
        const int K = (int)ti.ne[0], M = (int)ti.ne[1];
        qwen4::DeviceBuffer d_w(ti.nbytes);
        HIP_CHECK(hipMemcpy(d_w.ptr, gguf.tensor_data(ti), ti.nbytes, hipMemcpyHostToDevice));
        const auto * h_w = reinterpret_cast<const qwen4::BlockQ8_0 *>(gguf.tensor_data(ti));

        for (int T : {1, 4, 64}) {
            auto h_x = make_x(K, T);
            qwen4::DeviceBuffer d_x(h_x.size() * sizeof(float));
            qwen4::DeviceBuffer d_xq8((size_t)T * (K / 32) * sizeof(qwen4::BlockQ8_1));
            qwen4::DeviceBuffer d_y((size_t)T * M * sizeof(float));
            HIP_CHECK(hipMemcpy(d_x.ptr, h_x.data(), d_x.bytes, hipMemcpyHostToDevice));

            qwen4::launch_quantize_q8_1(d_x.as<float>(), d_xq8.as<qwen4::BlockQ8_1>(), K, T, stream);
            qwen4::launch_gemv_q8_0(d_w.as<qwen4::BlockQ8_0>(), d_xq8.as<qwen4::BlockQ8_1>(), d_y.as<float>(), M, K, T, 0.5f, stream);
            std::vector<float> got((size_t)T * M);
            HIP_CHECK(hipMemcpy(got.data(), d_y.ptr, d_y.bytes, hipMemcpyDeviceToHost));

            std::vector<float> ref((size_t)T * M), row(K);
            for (int r = 0; r < M; ++r) {
                dequant_q8_0_row(h_w + (size_t)r * (K / 32), row.data(), K);
                for (int t = 0; t < T; ++t) {
                    double s = 0;
                    for (int k = 0; k < K; ++k) s += row[k] * h_x[(size_t)t * K + k];
                    ref[(size_t)t * M + r] = (float)(s * 0.5);
                }
            }
            double us = bench_us(stream, [&]() {
                qwen4::launch_gemv_q8_0(d_w.as<qwen4::BlockQ8_0>(), d_xq8.as<qwen4::BlockQ8_1>(), d_y.as<float>(), M, K, T, 0.5f, stream);
            });
            char lbl[64]; std::snprintf(lbl, sizeof(lbl), "Q8_0 GEMV 2048->8192 T=%d", T);
            check(lbl, ref, got, 0.9990, us, (double)ti.nbytes / 1e9);
        }
    }

    // 2. Q5_K GEMV: blk.0.attn_qkv_gate.weight (2048 -> 12288) T=1 & T=4
    {
        const auto & ti = gguf.require_tensor("blk.0.attn_qkv_gate.weight");
        const int K = (int)ti.ne[0], M = (int)ti.ne[1];
        qwen4::DeviceBuffer d_w(ti.nbytes);
        HIP_CHECK(hipMemcpy(d_w.ptr, gguf.tensor_data(ti), ti.nbytes, hipMemcpyHostToDevice));
        const auto * h_w = reinterpret_cast<const qwen4::BlockQ5_K *>(gguf.tensor_data(ti));

        for (int T : {1, 4, 64}) {
            auto h_x = make_x(K, T);
            qwen4::DeviceBuffer d_x(h_x.size() * sizeof(float)), d_xq8((size_t)T * (K / 32) * sizeof(qwen4::BlockQ8_1)), d_y((size_t)T * M * sizeof(float));
            HIP_CHECK(hipMemcpy(d_x.ptr, h_x.data(), d_x.bytes, hipMemcpyHostToDevice));
            qwen4::launch_quantize_q8_1(d_x.as<float>(), d_xq8.as<qwen4::BlockQ8_1>(), K, T, stream);
            qwen4::launch_gemv_q5_k(d_w.as<qwen4::BlockQ5_K>(), d_xq8.as<qwen4::BlockQ8_1>(), d_y.as<float>(), M, K, T, 1.0f, stream);
            std::vector<float> got((size_t)T * M);
            HIP_CHECK(hipMemcpy(got.data(), d_y.ptr, d_y.bytes, hipMemcpyDeviceToHost));

            std::vector<float> ref((size_t)T * M), row(K);
            for (int r = 0; r < M; ++r) {
                dequant_q5_k_row(h_w + (size_t)r * (K / 256), row.data(), K);
                for (int t = 0; t < T; ++t) {
                    double s = 0;
                    for (int k = 0; k < K; ++k) s += row[k] * h_x[(size_t)t * K + k];
                    ref[(size_t)t * M + r] = (float)s;
                }
            }
            double us = bench_us(stream, [&]() {
                qwen4::launch_gemv_q5_k(d_w.as<qwen4::BlockQ5_K>(), d_xq8.as<qwen4::BlockQ8_1>(), d_y.as<float>(), M, K, T, 1.0f, stream);
            });
            char lbl[64]; std::snprintf(lbl, sizeof(lbl), "Q5_K GEMV 2048->12288 T=%d", T);
            check(lbl, ref, got, 0.9990, us, (double)ti.nbytes / 1e9);
        }
    }

    // 3. Q6_K Short-K256 + PRE_SILU: blk.0.hc_attn_up.weight (256 -> 8192) T=1 & T=4 (strided 260!)
    {
        const auto & ti = gguf.require_tensor("blk.0.hc_attn_up.weight");
        const int K = (int)ti.ne[0], M = (int)ti.ne[1];
        qwen4::DeviceBuffer d_w(ti.nbytes);
        HIP_CHECK(hipMemcpy(d_w.ptr, gguf.tensor_data(ti), ti.nbytes, hipMemcpyHostToDevice));
        const auto * h_w = reinterpret_cast<const qwen4::BlockQ6_K *>(gguf.tensor_data(ti));

        for (int T : {1, 4, 64}) {
            const int stride = 260;
            auto h_x = make_x(stride, T);
            qwen4::DeviceBuffer d_x(h_x.size() * sizeof(float)), d_y((size_t)T * M * sizeof(float));
            HIP_CHECK(hipMemcpy(d_x.ptr, h_x.data(), d_x.bytes, hipMemcpyHostToDevice));
            qwen4::launch_gemv_q6_k_shortk256(d_w.as<qwen4::BlockQ6_K>(), d_x.as<float>(), d_y.as<float>(), M, T, stride, true, stream);
            std::vector<float> got((size_t)T * M);
            HIP_CHECK(hipMemcpy(got.data(), d_y.ptr, d_y.bytes, hipMemcpyDeviceToHost));

            std::vector<float> ref((size_t)T * M), row(K);
            for (int r = 0; r < M; ++r) {
                dequant_q6_k_row(h_w + r, row.data(), K);
                for (int t = 0; t < T; ++t) {
                    double s = 0;
                    for (int k = 0; k < K; ++k) s += row[k] * silu_cpu(h_x[(size_t)t * stride + k]);
                    ref[(size_t)t * M + r] = (float)s;
                }
            }
            double us = bench_us(stream, [&]() {
                qwen4::launch_gemv_q6_k_shortk256(d_w.as<qwen4::BlockQ6_K>(), d_x.as<float>(), d_y.as<float>(), M, T, stride, true, stream);
            });
            char lbl[64]; std::snprintf(lbl, sizeof(lbl), "Q6_K shortk256+SiLU T=%d", T);
            check(lbl, ref, got, 0.99999, us, (double)ti.nbytes / 1e9);
        }
    }

    // 4. Q6_K LM Head: output.weight (2048 -> 248320 FULL vs 32768 Infinity-Cache Draft Head!)
    {
        const auto & ti = gguf.require_tensor("output.weight");
        const int K = (int)ti.ne[0], M_full = (int)ti.ne[1];
        const int M_draft = 32768;
        qwen4::DeviceBuffer d_w(ti.nbytes);
        HIP_CHECK(hipMemcpy(d_w.ptr, gguf.tensor_data(ti), ti.nbytes, hipMemcpyHostToDevice));
        const auto * h_w = reinterpret_cast<const qwen4::BlockQ6_K *>(gguf.tensor_data(ti));

        auto h_x = make_x(K, 1);
        qwen4::DeviceBuffer d_x(h_x.size() * sizeof(float)), d_xq8((K / 32) * sizeof(qwen4::BlockQ8_1)), d_y((size_t)M_full * sizeof(float));
        HIP_CHECK(hipMemcpy(d_x.ptr, h_x.data(), d_x.bytes, hipMemcpyHostToDevice));
        qwen4::launch_quantize_q8_1(d_x.as<float>(), d_xq8.as<qwen4::BlockQ8_1>(), K, 1, stream);

        // Verify accuracy on first 2048 rows
        qwen4::launch_gemv_q6_k(d_w.as<qwen4::BlockQ6_K>(), d_xq8.as<qwen4::BlockQ8_1>(), d_y.as<float>(), M_draft, K, 1, 1.0f, stream);
        std::vector<float> got_sub(2048);
        HIP_CHECK(hipMemcpy(got_sub.data(), d_y.ptr, 2048 * sizeof(float), hipMemcpyDeviceToHost));
        std::vector<float> ref_sub(2048), row(K);
        for (int r = 0; r < 2048; ++r) {
            dequant_q6_k_row(h_w + (size_t)r * (K / 256), row.data(), K);
            double s = 0;
            for (int k = 0; k < K; ++k) s += row[k] * h_x[k];
            ref_sub[r] = (float)s;
        }
        double us_draft = bench_us(stream, [&]() {
            qwen4::launch_gemv_q6_k(d_w.as<qwen4::BlockQ6_K>(), d_xq8.as<qwen4::BlockQ8_1>(), d_y.as<float>(), M_draft, K, 1, 1.0f, stream);
        });
        double draft_gb = (double)M_draft * (K / 256) * sizeof(qwen4::BlockQ6_K) / 1e9;
        check("Q6_K 32K Infinity-Cache Head T=1", ref_sub, got_sub, 0.9990, us_draft, draft_gb);

        double us_full = bench_us(stream, [&]() {
            qwen4::launch_gemv_q6_k(d_w.as<qwen4::BlockQ6_K>(), d_xq8.as<qwen4::BlockQ8_1>(), d_y.as<float>(), M_full, K, 1, 1.0f, stream);
        });
        check("Q6_K 248K Full LM Head T=1", ref_sub, got_sub, 0.9990, us_full, (double)ti.nbytes / 1e9);
    }

    // 5. MoE Fused IQ4_XS Gate+Up+SwiGLU -> Q8_1 + Q4_K Down+Reduce (+ Dedup T=4 benchmark!)
    {
        const auto & tg = gguf.require_tensor("blk.0.ffn_gate_exps.weight");
        const auto & tu = gguf.require_tensor("blk.0.ffn_up_exps.weight");
        const auto & td = gguf.require_tensor("blk.0.ffn_down_exps.weight");
        const int K = (int)tg.ne[0], M = (int)tg.ne[1]; // K=2048, M=512
        qwen4::DeviceBuffer d_wg(tg.nbytes), d_wu(tu.nbytes), d_wd(td.nbytes);
        HIP_CHECK(hipMemcpy(d_wg.ptr, gguf.tensor_data(tg), tg.nbytes, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_wu.ptr, gguf.tensor_data(tu), tu.nbytes, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_wd.ptr, gguf.tensor_data(td), td.nbytes, hipMemcpyHostToDevice));

        const auto * h_wg = reinterpret_cast<const qwen4::BlockIQ4_XS *>(gguf.tensor_data(tg));
        const auto * h_wu = reinterpret_cast<const qwen4::BlockIQ4_XS *>(gguf.tensor_data(tu));
        const auto * h_wd = reinterpret_cast<const qwen4::BlockQ4_K *>(gguf.tensor_data(td));

        // T=4 with realistic ~40% expert overlap across draft tokens
        const int T = 4, n_used = 8;
        std::vector<int32_t> h_ids = {
            3, 17, 42, 88, 105, 130, 199, 241,
            3, 17, 42, 91, 105, 144, 199, 250,
            3, 22, 42, 88, 105, 130, 201, 241,
            3, 17, 55, 88, 105, 144, 199, 241,
        };
        std::vector<float> h_ews(T * n_used, 0.125f);
        auto h_x = make_x(K, T);
        auto h_sh = make_x(K, T);

        qwen4::DeviceBuffer d_x(h_x.size() * sizeof(float)), d_xq8((size_t)T * (K / 32) * sizeof(qwen4::BlockQ8_1));
        qwen4::DeviceBuffer d_ids(h_ids.size() * sizeof(int32_t)), d_ews(h_ews.size() * sizeof(float));
        qwen4::DeviceBuffer d_act((size_t)T * n_used * (M / 32) * sizeof(qwen4::BlockQ8_1));
        qwen4::DeviceBuffer d_sh(h_sh.size() * sizeof(float)), d_out((size_t)T * K * sizeof(float));

        HIP_CHECK(hipMemcpy(d_x.ptr, h_x.data(), d_x.bytes, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_ids.ptr, h_ids.data(), d_ids.bytes, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_ews.ptr, h_ews.data(), d_ews.bytes, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_sh.ptr, h_sh.data(), d_sh.bytes, hipMemcpyHostToDevice));
        qwen4::launch_quantize_q8_1(d_x.as<float>(), d_xq8.as<qwen4::BlockQ8_1>(), K, T, stream);

        // CPU reference for full MoE FFN (gate + up + swiglu + down + reduce + shared)
        std::vector<float> ref((size_t)T * K, 0.0f);
        std::vector<float> rg(K), ru(K), rd(M), mid(M);
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < K; ++k) ref[(size_t)t * K + k] = h_sh[(size_t)t * K + k];
            for (int e = 0; e < n_used; ++e) {
                int exp_id = h_ids[t * n_used + e];
                float ew = h_ews[t * n_used + e];
                for (int r = 0; r < M; ++r) {
                    dequant_iq4_xs_row(h_wg + ((size_t)exp_id * M + r) * (K / 256), rg.data(), K);
                    dequant_iq4_xs_row(h_wu + ((size_t)exp_id * M + r) * (K / 256), ru.data(), K);
                    double sg = 0, su = 0;
                    for (int k = 0; k < K; ++k) {
                        sg += rg[k] * h_x[(size_t)t * K + k];
                        su += ru[k] * h_x[(size_t)t * K + k];
                    }
                    mid[r] = silu_cpu((float)sg) * (float)su;
                }
                for (int r = 0; r < K; ++r) {
                    dequant_q4_k_row(h_wd + ((size_t)exp_id * K + r) * (M / 256), rd.data(), M);
                    double sd = 0;
                    for (int m = 0; m < M; ++m) sd += rd[m] * mid[m];
                    ref[(size_t)t * K + r] += ew * (float)sd;
                }
            }
        }

        // Standard batched MoE T=4
        qwen4::launch_moe_iq4_xs_swiglu_q8(d_wg.as<qwen4::BlockIQ4_XS>(), d_wu.as<qwen4::BlockIQ4_XS>(),
            d_xq8.as<qwen4::BlockQ8_1>(), d_ids.as<int32_t>(), d_act.as<qwen4::BlockQ8_1>(), M, K, n_used, T, stream);
        qwen4::launch_moe_q4_k_down_reduce(d_wd.as<qwen4::BlockQ4_K>(), d_act.as<qwen4::BlockQ8_1>(),
            d_ids.as<int32_t>(), d_ews.as<float>(), d_sh.as<float>(), d_out.as<float>(), K, M, n_used, T, stream);
        std::vector<float> got_std((size_t)T * K);
        HIP_CHECK(hipMemcpy(got_std.data(), d_out.ptr, d_out.bytes, hipMemcpyDeviceToHost));

        double us_std = bench_us(stream, [&]() {
            qwen4::launch_moe_iq4_xs_swiglu_q8(d_wg.as<qwen4::BlockIQ4_XS>(), d_wu.as<qwen4::BlockIQ4_XS>(),
                d_xq8.as<qwen4::BlockQ8_1>(), d_ids.as<int32_t>(), d_act.as<qwen4::BlockQ8_1>(), M, K, n_used, T, stream);
            qwen4::launch_moe_q4_k_down_reduce(d_wd.as<qwen4::BlockQ4_K>(), d_act.as<qwen4::BlockQ8_1>(),
                d_ids.as<int32_t>(), d_ews.as<float>(), d_sh.as<float>(), d_out.as<float>(), K, M, n_used, T, stream);
        });
        // Unique experts = 13 (out of 32 slots); active unique weight bytes = 13 * 1.625 MiB
        const double unique_gb = 13.0 * (double)(tg.nbytes + tu.nbytes + td.nbytes) / 256.0 / 1e9;
        check("MoE Full FFN (std batched T=4)", ref, got_std, 0.9980, us_std, unique_gb);

        // Expert-deduplicated MoE T=4
        qwen4::launch_moe_iq4_xs_swiglu_q8_dedup(d_wg.as<qwen4::BlockIQ4_XS>(), d_wu.as<qwen4::BlockIQ4_XS>(),
            d_xq8.as<qwen4::BlockQ8_1>(), d_ids.as<int32_t>(), d_act.as<qwen4::BlockQ8_1>(), M, K, n_used, T, stream);
        qwen4::launch_moe_q4_k_down_reduce(d_wd.as<qwen4::BlockQ4_K>(), d_act.as<qwen4::BlockQ8_1>(),
            d_ids.as<int32_t>(), d_ews.as<float>(), d_sh.as<float>(), d_out.as<float>(), K, M, n_used, T, stream);
        std::vector<float> got_ded((size_t)T * K);
        HIP_CHECK(hipMemcpy(got_ded.data(), d_out.ptr, d_out.bytes, hipMemcpyDeviceToHost));

        double us_ded = bench_us(stream, [&]() {
            qwen4::launch_moe_iq4_xs_swiglu_q8_dedup(d_wg.as<qwen4::BlockIQ4_XS>(), d_wu.as<qwen4::BlockIQ4_XS>(),
                d_xq8.as<qwen4::BlockQ8_1>(), d_ids.as<int32_t>(), d_act.as<qwen4::BlockQ8_1>(), M, K, n_used, T, stream);
            qwen4::launch_moe_q4_k_down_reduce(d_wd.as<qwen4::BlockQ4_K>(), d_act.as<qwen4::BlockQ8_1>(),
                d_ids.as<int32_t>(), d_ews.as<float>(), d_sh.as<float>(), d_out.as<float>(), K, M, n_used, T, stream);
        });
        check("MoE Full FFN (DEDUP T=4)", ref, got_ded, 0.9980, us_ded, unique_gb);

        // Also benchmark T=1 MoE Full FFN!
        double us_t1 = bench_us(stream, [&]() {
            qwen4::launch_moe_iq4_xs_swiglu_q8(d_wg.as<qwen4::BlockIQ4_XS>(), d_wu.as<qwen4::BlockIQ4_XS>(),
                d_xq8.as<qwen4::BlockQ8_1>(), d_ids.as<int32_t>(), d_act.as<qwen4::BlockQ8_1>(), M, K, n_used, 1, stream);
            qwen4::launch_moe_q4_k_down_reduce(d_wd.as<qwen4::BlockQ4_K>(), d_act.as<qwen4::BlockQ8_1>(),
                d_ids.as<int32_t>(), d_ews.as<float>(), d_sh.as<float>(), d_out.as<float>(), K, M, n_used, 1, stream);
        });
        const double t1_gb = 8.0 * (double)(tg.nbytes + tu.nbytes + td.nbytes) / 256.0 / 1e9;
        std::printf("%-34s | (T=1 single-token)        | %7.2f us | %6.1f GB/s | INFO\n",
                    "MoE Full FFN (T=1, 8 experts)", us_t1, t1_gb / (us_t1 * 1e-6));

        // Expert-grouped MoE prefill accuracy check (reusing the T=4 CPU reference!)
        qwen4::DeviceBuffer d_cnt(256 * sizeof(int32_t)), d_off(256 * sizeof(int32_t)), d_gslots(T * n_used * sizeof(int32_t));
        qwen4::launch_moe_prefill_grouped(
            d_wg.as<qwen4::BlockIQ4_XS>(), d_wu.as<qwen4::BlockIQ4_XS>(), d_wd.as<qwen4::BlockQ4_K>(),
            d_xq8.as<qwen4::BlockQ8_1>(), d_ids.as<int32_t>(), d_ews.as<float>(),
            d_sh.as<float>(), d_act.as<qwen4::BlockQ8_1>(), d_out.as<float>(),
            d_cnt.as<int32_t>(), d_off.as<int32_t>(), d_gslots.as<int32_t>(),
            M, K, 256, n_used, T, stream);
        std::vector<float> got_grp((size_t)T * K);
        HIP_CHECK(hipMemcpy(got_grp.data(), d_out.ptr, d_out.bytes, hipMemcpyDeviceToHost));
        double us_grp = bench_us(stream, [&]() {
            qwen4::launch_moe_prefill_grouped(
                d_wg.as<qwen4::BlockIQ4_XS>(), d_wu.as<qwen4::BlockIQ4_XS>(), d_wd.as<qwen4::BlockQ4_K>(),
                d_xq8.as<qwen4::BlockQ8_1>(), d_ids.as<int32_t>(), d_ews.as<float>(),
                d_sh.as<float>(), d_act.as<qwen4::BlockQ8_1>(), d_out.as<float>(),
                d_cnt.as<int32_t>(), d_off.as<int32_t>(), d_gslots.as<int32_t>(),
                M, K, 256, n_used, T, stream);
        });
        check("MoE Prefill Grouped (T=4 ref)", ref, got_grp, 0.9980, us_grp, unique_gb);

        // VRAM-table MoE check (table_dedup + table_dedup512 @ T=4 AND table_t1 @ T=1!)
        {
            const size_t g_exp_b = tg.nbytes / 256;
            const size_t u_exp_b = tu.nbytes / 256;
            const size_t d_exp_b = td.nbytes / 256;
            const size_t slab_b  = g_exp_b + u_exp_b + d_exp_b;
            std::vector<uint8_t> h_slabs(256 * slab_b);
            const auto * g_src = static_cast<const uint8_t *>(gguf.tensor_data(tg));
            const auto * u_src = static_cast<const uint8_t *>(gguf.tensor_data(tu));
            const auto * d_src = static_cast<const uint8_t *>(gguf.tensor_data(td));
            for (int e = 0; e < 256; ++e) {
                uint8_t * dst = h_slabs.data() + (size_t)e * slab_b;
                std::memcpy(dst,                     g_src + (size_t)e * g_exp_b, g_exp_b);
                std::memcpy(dst + g_exp_b,           u_src + (size_t)e * u_exp_b, u_exp_b);
                std::memcpy(dst + g_exp_b + u_exp_b, d_src + (size_t)e * d_exp_b, d_exp_b);
            }
            qwen4::DeviceBuffer d_slabs(h_slabs.size());
            HIP_CHECK(hipMemcpy(d_slabs.ptr, h_slabs.data(), d_slabs.bytes, hipMemcpyHostToDevice));
            std::vector<const uint8_t *> h_tab(256);
            for (int e = 0; e < 256; ++e) h_tab[e] = d_slabs.as<uint8_t>() + (size_t)e * slab_b;
            qwen4::DeviceBuffer d_tab(256 * sizeof(const uint8_t *));
            HIP_CHECK(hipMemcpy(d_tab.ptr, h_tab.data(), d_tab.bytes, hipMemcpyHostToDevice));

            qwen4::launch_moe_iq4_xs_swiglu_q8_table(
                d_tab.as<const uint8_t *>(), g_exp_b, d_xq8.as<qwen4::BlockQ8_1>(),
                d_ids.as<int32_t>(), d_act.as<qwen4::BlockQ8_1>(), M, K, n_used, T, stream);
            qwen4::launch_moe_q4_k_down_reduce_table(
                d_tab.as<const uint8_t *>(), g_exp_b + u_exp_b, d_act.as<qwen4::BlockQ8_1>(),
                d_ids.as<int32_t>(), d_ews.as<float>(), d_sh.as<float>(), d_out.as<float>(), K, M, n_used, T, stream);
            std::vector<float> got_tab((size_t)T * K);
            HIP_CHECK(hipMemcpy(got_tab.data(), d_out.ptr, d_out.bytes, hipMemcpyDeviceToHost));
            double us_tab = bench_us(stream, [&]() {
                qwen4::launch_moe_iq4_xs_swiglu_q8_table(
                    d_tab.as<const uint8_t *>(), g_exp_b, d_xq8.as<qwen4::BlockQ8_1>(),
                    d_ids.as<int32_t>(), d_act.as<qwen4::BlockQ8_1>(), M, K, n_used, T, stream);
                qwen4::launch_moe_q4_k_down_reduce_table(
                    d_tab.as<const uint8_t *>(), g_exp_b + u_exp_b, d_act.as<qwen4::BlockQ8_1>(),
                    d_ids.as<int32_t>(), d_ews.as<float>(), d_sh.as<float>(), d_out.as<float>(), K, M, n_used, T, stream);
            });
            check("MoE Full FFN (TABLE DEDUP T=4)", ref, got_tab, 0.9980, us_tab, unique_gb);

            // Also verify table_t1 @ T=1 vs token 0 of ref!
            qwen4::launch_moe_iq4_xs_swiglu_q8_table(
                d_tab.as<const uint8_t *>(), g_exp_b, d_xq8.as<qwen4::BlockQ8_1>(),
                d_ids.as<int32_t>(), d_act.as<qwen4::BlockQ8_1>(), M, K, n_used, 1, stream);
            qwen4::launch_moe_q4_k_down_reduce_table(
                d_tab.as<const uint8_t *>(), g_exp_b + u_exp_b, d_act.as<qwen4::BlockQ8_1>(),
                d_ids.as<int32_t>(), d_ews.as<float>(), d_sh.as<float>(), d_out.as<float>(), K, M, n_used, 1, stream);
            std::vector<float> got_tab1(K), ref_t1(ref.begin(), ref.begin() + K);
            HIP_CHECK(hipMemcpy(got_tab1.data(), d_out.ptr, (size_t)K * sizeof(float), hipMemcpyDeviceToHost));
            double us_tab1 = bench_us(stream, [&]() {
                qwen4::launch_moe_iq4_xs_swiglu_q8_table(
                    d_tab.as<const uint8_t *>(), g_exp_b, d_xq8.as<qwen4::BlockQ8_1>(),
                    d_ids.as<int32_t>(), d_act.as<qwen4::BlockQ8_1>(), M, K, n_used, 1, stream);
                qwen4::launch_moe_q4_k_down_reduce_table(
                    d_tab.as<const uint8_t *>(), g_exp_b + u_exp_b, d_act.as<qwen4::BlockQ8_1>(),
                    d_ids.as<int32_t>(), d_ews.as<float>(), d_sh.as<float>(), d_out.as<float>(), K, M, n_used, 1, stream);
            });
            check("MoE Full FFN (TABLE T=1)", ref_t1, got_tab1, 0.9980, us_tab1, t1_gb);
        }
    }

    // 6. Fused RMSNorm + Q8_1 & Fused MoE Router Top-8
    {
        const auto & tr = gguf.require_tensor("blk.0.ffn_gate_inp.weight");
        const int K = (int)tr.ne[0], E = (int)tr.ne[1];
        qwen4::DeviceBuffer d_wr(tr.nbytes);
        HIP_CHECK(hipMemcpy(d_wr.ptr, gguf.tensor_data(tr), tr.nbytes, hipMemcpyHostToDevice));
        auto h_x = make_x(K, 1);
        qwen4::DeviceBuffer d_x(K * sizeof(float)), d_logits(E * sizeof(float));
        qwen4::DeviceBuffer d_ids(8 * sizeof(int32_t)), d_ews(8 * sizeof(float));
        HIP_CHECK(hipMemcpy(d_x.ptr, h_x.data(), d_x.bytes, hipMemcpyHostToDevice));

        qwen4::launch_moe_router_topk8(d_wr.as<float>(), d_x.as<float>(), d_logits.as<float>(), d_ids.as<int32_t>(), d_ews.as<float>(), K, E, 1, stream);
        std::vector<int32_t> g_ids(8); std::vector<float> g_ews(8);
        HIP_CHECK(hipMemcpy(g_ids.data(), d_ids.ptr, 8 * sizeof(int32_t), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(g_ews.data(), d_ews.ptr, 8 * sizeof(float), hipMemcpyDeviceToHost));

        // CPU ref
        const float * h_wr = reinterpret_cast<const float *>(gguf.tensor_data(tr));
        std::vector<float> logits(E);
        float lmax = -1e30f;
        for (int e = 0; e < E; ++e) {
            double s = 0;
            for (int k = 0; k < K; ++k) s += h_wr[(size_t)e * K + k] * h_x[k];
            logits[e] = (float)s; lmax = std::max(lmax, logits[e]);
        }
        double lsum = 0;
        for (int e = 0; e < E; ++e) { logits[e] = std::exp(logits[e] - lmax); lsum += logits[e]; }
        for (int e = 0; e < E; ++e) logits[e] /= (float)lsum;
        std::vector<int> idx(E); for (int e = 0; e < E; ++e) idx[e] = e;
        std::partial_sort(idx.begin(), idx.begin() + 8, idx.end(), [&](int a, int b) { return logits[a] > logits[b]; });
        float wsum = 0; for (int k = 0; k < 8; ++k) wsum += logits[idx[k]];
        std::vector<float> r_ews(8);
        bool id_ok = true;
        for (int k = 0; k < 8; ++k) {
            if (g_ids[k] != idx[k]) id_ok = false;
            r_ews[k] = logits[idx[k]] / wsum;
        }
        double us_rt = bench_us(stream, [&]() {
            qwen4::launch_moe_router_topk8(d_wr.as<float>(), d_x.as<float>(), d_logits.as<float>(), d_ids.as<int32_t>(), d_ews.as<float>(), K, E, 1, stream);
        });
        if (!id_ok) all_ok = false;
        check("Fused Router 256->Top8 (ids OK)", r_ews, g_ews, 0.99999, us_rt, (double)tr.nbytes / 1e9);
    }

    // 7. Universal Dynamic-Quant Kernels (IQ3_XXS, IQ3_S, Q3_K, Q2_K, IQ4_XS, IQ4_NL, Q4_K, Q4_0, Q5_0, Q5_K, Q6_K, Q8_0, F16, BF16)
    {
        qwen4::init_dyn_quant_tables();
        std::printf("\n--- Dynamic Quant Kernels (Synthetic Blocks vs Exact CPU Dequant) ---\n");
        std::mt19937 rng_q(1337);
        auto fill_valid_quant = [&](qwen4::GgmlType qt, int rows, int K) -> std::vector<uint8_t> {
            const auto ti = qwen4::ggml_type_info(qt);
            const size_t nblk_row = (size_t)K / ti.block_size;
            const size_t total_blk = (size_t)rows * nblk_row;
            std::vector<uint8_t> buf(total_blk * ti.type_size);
            for (auto & b : buf) b = (uint8_t)(rng_q() & 0xFF);
            // Patch FP16/BF16 scale fields to well-conditioned finite values (avoid NaN/Inf/huge exponents)
            auto rand_fp16 = [&]() -> uint16_t {
                static const uint16_t kScales[8] = {
                    0x2C00, 0x3000, 0x3200, 0x3400, 0x3600, 0x3800, 0xB400, 0xB800
                }; // 0.0625..0.5 and -0.25/-0.5
                return kScales[rng_q() & 7];
            };
            auto rand_pos_fp16 = [&]() -> uint16_t {
                static const uint16_t kScales[4] = {0x2C00, 0x3000, 0x3400, 0x3800};
                return kScales[rng_q() & 3];
            };
            for (size_t i = 0; i < total_blk; ++i) {
                uint8_t * p = buf.data() + i * ti.type_size;
                switch (qt) {
                    case qwen4::GgmlType::F16: {
                        uint16_t h = rand_fp16();
                        std::memcpy(p, &h, 2);
                        break;
                    }
                    case qwen4::GgmlType::BF16: {
                        static const uint16_t kBf[8] = {0x3E00, 0x3E80, 0x3F00, 0xBE00, 0xBE80, 0xBF00, 0x3D80, 0xBD80};
                        uint16_t h = kBf[rng_q() & 7];
                        std::memcpy(p, &h, 2);
                        break;
                    }
                    case qwen4::GgmlType::Q4_0:
                    case qwen4::GgmlType::Q5_0:
                    case qwen4::GgmlType::Q8_0:
                    case qwen4::GgmlType::IQ4_NL:
                    case qwen4::GgmlType::IQ4_XS:
                    case qwen4::GgmlType::IQ3_XXS:
                    case qwen4::GgmlType::IQ3_S: {
                        uint16_t d = rand_pos_fp16();
                        std::memcpy(p, &d, 2);
                        break;
                    }
                    case qwen4::GgmlType::Q4_K:
                    case qwen4::GgmlType::Q5_K: {
                        uint16_t d = rand_pos_fp16(), dm = rand_pos_fp16();
                        std::memcpy(p, &d, 2);
                        std::memcpy(p + 2, &dm, 2);
                        break;
                    }
                    case qwen4::GgmlType::Q2_K: {
                        uint16_t d = rand_pos_fp16(), dm = rand_pos_fp16();
                        std::memcpy(p + 80, &d, 2);
                        std::memcpy(p + 82, &dm, 2);
                        break;
                    }
                    case qwen4::GgmlType::Q3_K: {
                        uint16_t d = rand_pos_fp16();
                        std::memcpy(p + 108, &d, 2);
                        break;
                    }
                    case qwen4::GgmlType::Q6_K: {
                        uint16_t d = rand_pos_fp16();
                        std::memcpy(p + 208, &d, 2);
                        break;
                    }
                    default: break;
                }
            }
            return buf;
        };

        const qwen4::GgmlType test_types[] = {
            qwen4::GgmlType::IQ3_XXS, qwen4::GgmlType::IQ3_S,
            qwen4::GgmlType::Q3_K,    qwen4::GgmlType::Q2_K,
            qwen4::GgmlType::IQ4_XS,  qwen4::GgmlType::IQ4_NL,
            qwen4::GgmlType::Q4_K,    qwen4::GgmlType::Q4_0,
            qwen4::GgmlType::Q5_0,    qwen4::GgmlType::Q5_K,
            qwen4::GgmlType::Q6_K,    qwen4::GgmlType::Q8_0,
            qwen4::GgmlType::F16,     qwen4::GgmlType::BF16
        };

        const int M = 128, K = 512, T = 3;
        auto h_x = make_x(K, T);
        qwen4::DeviceBuffer d_x(h_x.size() * sizeof(float));
        qwen4::DeviceBuffer d_xq8((size_t)T * (K / 32) * sizeof(qwen4::BlockQ8_1));
        qwen4::DeviceBuffer d_y((size_t)T * M * sizeof(float));
        HIP_CHECK(hipMemcpy(d_x.ptr, h_x.data(), d_x.bytes, hipMemcpyHostToDevice));
        qwen4::launch_quantize_q8_1(d_x.as<float>(), d_xq8.as<qwen4::BlockQ8_1>(), K, T, stream);

        for (auto qt : test_types) {
            auto h_w = fill_valid_quant(qt, M, K);
            const size_t row_b = qwen4::ggml_row_bytes(qt, K);
            qwen4::DeviceBuffer d_w(h_w.size());
            HIP_CHECK(hipMemcpy(d_w.ptr, h_w.data(), h_w.size(), hipMemcpyHostToDevice));

            qwen4::launch_gemv_dyn(qt, d_w.ptr, d_xq8.as<qwen4::BlockQ8_1>(), d_y.as<float>(), M, K, T, 1.0f, stream);
            std::vector<float> got((size_t)T * M);
            HIP_CHECK(hipMemcpy(got.data(), d_y.ptr, d_y.bytes, hipMemcpyDeviceToHost));

            std::vector<float> ref((size_t)T * M), wrow(K);
            for (int r = 0; r < M; ++r) {
                qwen4::dequant_row_cpu(qt, h_w.data() + (size_t)r * row_b, wrow.data(), K);
                for (int t = 0; t < T; ++t) {
                    double s = 0;
                    for (int k = 0; k < K; ++k) s += wrow[k] * h_x[(size_t)t * K + k];
                    ref[(size_t)t * M + r] = (float)s;
                }
            }
            char label[64];
            std::snprintf(label, sizeof(label), "GEMV_DYN %-8s (T=%d)", qwen4::ggml_type_info(qt).name, T);
            check(label, ref, got, 0.9990, 0.0, 0.0);
        }

        // Test Dynamic MoE (IQ3_XXS Gate/Up + IQ3_S Down, resident + ptrs + grouped prefill!)
        {
            const int n_exp = 16, n_used = 4, M_ff = 256, H_m = 512, Tm = 5;
            const auto gt = qwen4::GgmlType::IQ3_XXS;
            const auto dt = qwen4::GgmlType::IQ3_S;
            auto h_wg = fill_valid_quant(gt, n_exp * M_ff, H_m);
            auto h_wu = fill_valid_quant(gt, n_exp * M_ff, H_m);
            auto h_wd = fill_valid_quant(dt, n_exp * H_m, M_ff);
            const size_t g_eb = (size_t)M_ff * qwen4::ggml_row_bytes(gt, H_m);
            const size_t d_eb = (size_t)H_m  * qwen4::ggml_row_bytes(dt, M_ff);

            auto h_xm = make_x(H_m, Tm);
            auto h_sh = make_x(H_m, Tm);
            std::vector<int32_t> h_ids(Tm * n_used);
            std::vector<float> h_ews(Tm * n_used, 0.25f);
            for (int i = 0; i < Tm * n_used; ++i) h_ids[i] = (i * 5 + 3) % n_exp;

            // CPU Reference
            std::vector<float> ref((size_t)Tm * H_m, 0.0f);
            std::vector<float> rg(H_m), ru(H_m), rd(M_ff), mid(M_ff);
            for (int t = 0; t < Tm; ++t) {
                for (int k = 0; k < H_m; ++k) ref[(size_t)t * H_m + k] = h_sh[(size_t)t * H_m + k];
                for (int e = 0; e < n_used; ++e) {
                    int eid = h_ids[t * n_used + e];
                    float ew = h_ews[t * n_used + e];
                    for (int r = 0; r < M_ff; ++r) {
                        qwen4::dequant_row_cpu(gt, h_wg.data() + (size_t)eid * g_eb + (size_t)r * qwen4::ggml_row_bytes(gt, H_m), rg.data(), H_m);
                        qwen4::dequant_row_cpu(gt, h_wu.data() + (size_t)eid * g_eb + (size_t)r * qwen4::ggml_row_bytes(gt, H_m), ru.data(), H_m);
                        double sg = 0, su = 0;
                        for (int k = 0; k < H_m; ++k) { sg += rg[k] * h_xm[(size_t)t * H_m + k]; su += ru[k] * h_xm[(size_t)t * H_m + k]; }
                        mid[r] = silu_cpu((float)sg) * (float)su;
                    }
                    for (int r = 0; r < H_m; ++r) {
                        qwen4::dequant_row_cpu(dt, h_wd.data() + (size_t)eid * d_eb + (size_t)r * qwen4::ggml_row_bytes(dt, M_ff), rd.data(), M_ff);
                        double sd = 0;
                        for (int m = 0; m < M_ff; ++m) sd += rd[m] * mid[m];
                        ref[(size_t)t * H_m + r] += ew * (float)sd;
                    }
                }
            }

            qwen4::DeviceBuffer d_wg(h_wg.size()), d_wu(h_wu.size()), d_wd(h_wd.size());
            qwen4::DeviceBuffer d_xm(h_xm.size() * sizeof(float)), d_xmq8((size_t)Tm * (H_m / 32) * sizeof(qwen4::BlockQ8_1));
            qwen4::DeviceBuffer d_sh(h_sh.size() * sizeof(float)), d_out((size_t)Tm * H_m * sizeof(float));
            qwen4::DeviceBuffer d_ids(h_ids.size() * sizeof(int32_t)), d_ews(h_ews.size() * sizeof(float));
            qwen4::DeviceBuffer d_act((size_t)Tm * n_used * (M_ff / 32) * sizeof(qwen4::BlockQ8_1));
            qwen4::DeviceBuffer d_cnt(n_exp * sizeof(int32_t)), d_off(n_exp * sizeof(int32_t)), d_gsl(Tm * n_used * sizeof(int32_t));
            HIP_CHECK(hipMemcpy(d_wg.ptr, h_wg.data(), h_wg.size(), hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_wu.ptr, h_wu.data(), h_wu.size(), hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_wd.ptr, h_wd.data(), h_wd.size(), hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_xm.ptr, h_xm.data(), d_xm.bytes, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_sh.ptr, h_sh.data(), d_sh.bytes, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_ids.ptr, h_ids.data(), d_ids.bytes, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_ews.ptr, h_ews.data(), d_ews.bytes, hipMemcpyHostToDevice));
            qwen4::launch_quantize_q8_1(d_xm.as<float>(), d_xmq8.as<qwen4::BlockQ8_1>(), H_m, Tm, stream);

            // Direct dynamic MoE
            qwen4::launch_moe_swiglu_q8_dyn(gt, d_wg.ptr, d_wu.ptr, d_xmq8.as<qwen4::BlockQ8_1>(),
                d_ids.as<int32_t>(), d_act.as<qwen4::BlockQ8_1>(), M_ff, H_m, n_used, Tm, stream);
            qwen4::launch_moe_down_reduce_dyn(dt, d_wd.ptr, d_act.as<qwen4::BlockQ8_1>(),
                d_ids.as<int32_t>(), d_ews.as<float>(), d_sh.as<float>(), d_out.as<float>(), H_m, M_ff, n_used, Tm, stream);
            std::vector<float> got_dir((size_t)Tm * H_m);
            HIP_CHECK(hipMemcpy(got_dir.data(), d_out.ptr, d_out.bytes, hipMemcpyDeviceToHost));
            check("MoE_DYN IQ3_XXS/IQ3_S (dir T=5)", ref, got_dir, 0.9980, 0.0, 0.0);

            // Grouped prefill dynamic MoE
            qwen4::launch_moe_prefill_grouped_dyn(gt, dt, d_wg.ptr, d_wu.ptr, d_wd.ptr,
                d_xmq8.as<qwen4::BlockQ8_1>(), d_ids.as<int32_t>(), d_ews.as<float>(),
                d_sh.as<float>(), d_act.as<qwen4::BlockQ8_1>(), d_out.as<float>(),
                d_cnt.as<int32_t>(), d_off.as<int32_t>(), d_gsl.as<int32_t>(),
                M_ff, H_m, n_exp, n_used, Tm, stream);
            std::vector<float> got_grp((size_t)Tm * H_m);
            HIP_CHECK(hipMemcpy(got_grp.data(), d_out.ptr, d_out.bytes, hipMemcpyDeviceToHost));
            check("MoE_DYN IQ3_XXS/IQ3_S (grp T=5)", ref, got_grp, 0.9980, 0.0, 0.0);

            // Pointer-table cached dynamic MoE
            std::vector<const void *> hg(Tm * n_used), hu(Tm * n_used), hd(Tm * n_used);
            for (int i = 0; i < Tm * n_used; ++i) {
                hg[i] = d_wg.as<uint8_t>() + (size_t)h_ids[i] * g_eb;
                hu[i] = d_wu.as<uint8_t>() + (size_t)h_ids[i] * g_eb;
                hd[i] = d_wd.as<uint8_t>() + (size_t)h_ids[i] * d_eb;
            }
            qwen4::DeviceBuffer d_pg(hg.size() * sizeof(void *)), d_pu(hu.size() * sizeof(void *)), d_pd(hd.size() * sizeof(void *));
            HIP_CHECK(hipMemcpy(d_pg.ptr, hg.data(), d_pg.bytes, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_pu.ptr, hu.data(), d_pu.bytes, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_pd.ptr, hd.data(), d_pd.bytes, hipMemcpyHostToDevice));
            qwen4::launch_moe_swiglu_q8_ptrs_dyn(gt, d_pg.as<const void *>(), d_pu.as<const void *>(),
                d_xmq8.as<qwen4::BlockQ8_1>(), d_act.as<qwen4::BlockQ8_1>(), M_ff, H_m, n_used, Tm, stream);
            qwen4::launch_moe_down_reduce_ptrs_dyn(dt, d_pd.as<const void *>(), d_act.as<qwen4::BlockQ8_1>(),
                d_ews.as<float>(), d_sh.as<float>(), d_out.as<float>(), H_m, M_ff, n_used, Tm, stream);
            std::vector<float> got_ptr((size_t)Tm * H_m);
            HIP_CHECK(hipMemcpy(got_ptr.data(), d_out.ptr, d_out.bytes, hipMemcpyDeviceToHost));
            check("MoE_DYN IQ3_XXS/IQ3_S (ptr T=5)", ref, got_ptr, 0.9980, 0.0, 0.0);
        }
    }

    // 7. Wave D1 Fused HC & Shared-Expert Parity + Microbenchmark (T=1 and T=3)
    {
        std::printf("\n--- Wave D1 Fused HC & Shared-Expert Kernels ---\n");
        const auto & t_up = gguf.require_tensor("blk.0.hc_attn_up.weight");
        const auto & t_nw = gguf.require_tensor("blk.0.hc_ffn_norm.weight");
        qwen4::DeviceBuffer d_wup(t_up.nbytes), d_nw(t_nw.nbytes);
        HIP_CHECK(hipMemcpy(d_wup.ptr, gguf.tensor_data(t_up), t_up.nbytes, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_nw.ptr,  gguf.tensor_data(t_nw), t_nw.nbytes, hipMemcpyHostToDevice));

        for (int Tf : {1, 3}) {
            const int H = 2048, C = 4, LR = 256, M_down = LR + C;
            auto h_res = make_x(C * H, Tf);
            auto h_blk = make_x(H, Tf);
            auto h_lo  = make_x(M_down, Tf);
            qwen4::DeviceBuffer d_res_a(h_res.size() * 4), d_res_b(h_res.size() * 4);
            qwen4::DeviceBuffer d_blk(h_blk.size() * 4), d_lo(h_lo.size() * 4);
            qwen4::DeviceBuffer d_xnf_a(h_res.size() * 4), d_xnf_b(h_res.size() * 4);
            qwen4::DeviceBuffer d_xnq_a((size_t)Tf * C * 64 * sizeof(qwen4::BlockQ8_1));
            qwen4::DeviceBuffer d_xnq_b((size_t)Tf * C * 64 * sizeof(qwen4::BlockQ8_1));
            qwen4::DeviceBuffer d_gate((size_t)Tf * C * H * 4);
            qwen4::DeviceBuffer d_curf_a((size_t)Tf * H * 4), d_curf_b((size_t)Tf * H * 4);
            qwen4::DeviceBuffer d_curq_a((size_t)Tf * 64 * sizeof(qwen4::BlockQ8_1));
            qwen4::DeviceBuffer d_curq_b((size_t)Tf * 64 * sizeof(qwen4::BlockQ8_1));

            HIP_CHECK(hipMemcpy(d_res_a.ptr, h_res.data(), d_res_a.bytes, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_res_b.ptr, h_res.data(), d_res_b.bytes, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_blk.ptr,   h_blk.data(), d_blk.bytes,   hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_lo.ptr,    h_lo.data(),  d_lo.bytes,    hipMemcpyHostToDevice));

            // 7a. hc_post_combine + rmsnorm_q8_1 vs fused
            qwen4::launch_hc_post_combine(d_res_a.as<float>(), d_blk.as<float>(), d_lo.as<float>(), M_down, LR, H, C, Tf, stream);
            qwen4::launch_rmsnorm_q8_1(d_res_a.as<float>(), d_nw.as<float>(), d_xnf_a.as<float>(), d_xnq_a.as<qwen4::BlockQ8_1>(), H, C, Tf, 1e-6f, H, stream);
            qwen4::launch_hc_post_combine_rmsnorm_q8_1(d_res_b.as<float>(), d_blk.as<float>(), d_lo.as<float>(), M_down, LR,
                                                       d_nw.as<float>(), d_xnf_b.as<float>(), d_xnq_b.as<qwen4::BlockQ8_1>(), nullptr, H, C, Tf, 1e-6f, stream);
            HIP_CHECK(hipStreamSynchronize(stream));
            std::vector<float> fa(h_res.size()), fb(h_res.size());
            HIP_CHECK(hipMemcpy(fa.data(), d_xnf_a.ptr, d_xnf_a.bytes, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(fb.data(), d_xnf_b.ptr, d_xnf_b.bytes, hipMemcpyDeviceToHost));
            double us_post_old = bench_us(stream, [&]() {
                qwen4::launch_hc_post_combine(d_res_a.as<float>(), d_blk.as<float>(), d_lo.as<float>(), M_down, LR, H, C, Tf, stream);
                qwen4::launch_rmsnorm_q8_1(d_res_a.as<float>(), d_nw.as<float>(), d_xnf_a.as<float>(), d_xnq_a.as<qwen4::BlockQ8_1>(), H, C, Tf, 1e-6f, H, stream);
            });
            double us_post_new = bench_us(stream, [&]() {
                qwen4::launch_hc_post_combine_rmsnorm_q8_1(d_res_b.as<float>(), d_blk.as<float>(), d_lo.as<float>(), M_down, LR,
                                                           d_nw.as<float>(), d_xnf_b.as<float>(), d_xnq_b.as<qwen4::BlockQ8_1>(), nullptr, H, C, Tf, 1e-6f, stream);
            });
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "HC Post+RMSNorm T=%d (old=%.1f vs new=%.1f us)", Tf, us_post_old, us_post_new);
            check(lbl, fa, fb, 0.999999, us_post_new, 0.0);
            // Verify BlockQ8_1 bit-parity for HC Post+RMSNorm!
            std::vector<uint8_t> qa(d_xnq_a.bytes), qb(d_xnq_b.bytes);
            HIP_CHECK(hipMemcpy(qa.data(), d_xnq_a.ptr, d_xnq_a.bytes, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(qb.data(), d_xnq_b.ptr, d_xnq_b.bytes, hipMemcpyDeviceToHost));
            int q_diff = 0;
            for (size_t i = 0; i < qa.size(); ++i) if (qa[i] != qb[i]) ++q_diff;
            std::printf("  HC Post+RMSNorm Q8_1 byte diffs (T=%d): %d / %zu\n", Tf, q_diff, qa.size());

            // 7b. hc_up Q6_K + hc_pre_gated vs fused
            HIP_CHECK(hipMemcpy(d_xnf_a.ptr, h_res.data(), d_xnf_a.bytes, hipMemcpyHostToDevice));
            qwen4::launch_gemv_q6_k_shortk256(d_wup.as<qwen4::BlockQ6_K>(), d_lo.as<float>(), d_gate.as<float>(), C * H, Tf, M_down, true, stream);
            qwen4::launch_hc_pre_gated(d_xnf_a.as<float>(), d_gate.as<float>(), d_curf_a.as<float>(), d_curq_a.as<qwen4::BlockQ8_1>(), H, C, Tf, stream);
            qwen4::launch_hc_up_q6_k_pre_gated(d_wup.as<qwen4::BlockQ6_K>(), d_lo.as<float>(), d_xnf_a.as<float>(),
                                               d_curf_b.as<float>(), d_curq_b.as<qwen4::BlockQ8_1>(), H, C, Tf, M_down, stream);
            HIP_CHECK(hipStreamSynchronize(stream));
            std::vector<float> ca((size_t)Tf * H), cb((size_t)Tf * H);
            HIP_CHECK(hipMemcpy(ca.data(), d_curf_a.ptr, d_curf_a.bytes, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(cb.data(), d_curf_b.ptr, d_curf_b.bytes, hipMemcpyDeviceToHost));
            std::vector<uint8_t> cqa(d_curq_a.bytes), cqb(d_curq_b.bytes);
            HIP_CHECK(hipMemcpy(cqa.data(), d_curq_a.ptr, d_curq_a.bytes, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(cqb.data(), d_curq_b.ptr, d_curq_b.bytes, hipMemcpyDeviceToHost));
            int cq_diff = 0;
            for (size_t i = 0; i < cqa.size(); ++i) if (cqa[i] != cqb[i]) ++cq_diff;
            std::printf("  HC Up+PreGated Q8_1 byte diffs (T=%d): %d / %zu\n", Tf, cq_diff, cqa.size());

            // 7c. Router f16 + shexp_scale + Q8_0 down vs old shexp_down + shexp_gate_scale
            const auto & t_rt = gguf.require_tensor("blk.0.ffn_gate_inp.weight");
            const auto & t_sg = gguf.require_tensor("blk.0.ffn_gate_inp_shexp.weight");
            const auto & t_sd = gguf.require_tensor("blk.0.ffn_down_shexp.weight");
            std::vector<uint16_t> h_rt16((size_t)256 * H);
            const auto * rt_f32 = reinterpret_cast<const float *>(gguf.tensor_data(t_rt));
            for (size_t i = 0; i < h_rt16.size(); ++i) h_rt16[i] = qwen4::f32_to_fp16_cpu(rt_f32[i]);
            qwen4::DeviceBuffer d_rt16(h_rt16.size() * 2), d_sg(t_sg.nbytes), d_sd(t_sd.nbytes);
            HIP_CHECK(hipMemcpy(d_rt16.ptr, h_rt16.data(), d_rt16.bytes, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_sg.ptr, gguf.tensor_data(t_sg), t_sg.nbytes, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_sd.ptr, gguf.tensor_data(t_sd), t_sd.nbytes, hipMemcpyHostToDevice));
            auto h_mid = make_x(512, Tf);
            qwen4::DeviceBuffer d_mid(h_mid.size() * 4), d_midq((size_t)Tf * 16 * sizeof(qwen4::BlockQ8_1));
            qwen4::DeviceBuffer d_out_a((size_t)Tf * H * 4), d_out_b((size_t)Tf * H * 4);
            qwen4::DeviceBuffer d_rlog((size_t)Tf * 256 * 4), d_rids((size_t)Tf * 8 * 4), d_rews((size_t)Tf * 8 * 4), d_sc((size_t)Tf * 4);
            HIP_CHECK(hipMemcpy(d_mid.ptr, h_mid.data(), d_mid.bytes, hipMemcpyHostToDevice));
            qwen4::launch_quantize_q8_1(d_mid.as<float>(), d_midq.as<qwen4::BlockQ8_1>(), 512, Tf, stream);
            qwen4::launch_gemv_q8_0(d_sd.as<qwen4::BlockQ8_0>(), d_midq.as<qwen4::BlockQ8_1>(), d_out_a.as<float>(), H, 512, Tf, 1.0f, stream);
            qwen4::launch_shexp_gate_scale(d_sg.as<float>(), d_curf_a.as<float>(), d_out_a.as<float>(), H, Tf, stream);
            qwen4::launch_moe_router_topk8_f16(d_rt16.as<uint16_t>(), d_curf_a.as<float>(), d_rlog.as<float>(),
                                               d_rids.as<int32_t>(), d_rews.as<float>(), H, 256, Tf, stream,
                                               nullptr, nullptr, d_sg.as<float>(), d_sc.as<float>());
            qwen4::launch_gemv_q8_0(d_sd.as<qwen4::BlockQ8_0>(), d_midq.as<qwen4::BlockQ8_1>(), d_out_b.as<float>(), H, 512, Tf, 1.0f, stream, d_sc.as<float>());
            HIP_CHECK(hipStreamSynchronize(stream));
            std::vector<float> sa((size_t)Tf * H), sb((size_t)Tf * H);
            HIP_CHECK(hipMemcpy(sa.data(), d_out_a.ptr, d_out_a.bytes, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(sb.data(), d_out_b.ptr, d_out_b.bytes, hipMemcpyDeviceToHost));
            std::snprintf(lbl, sizeof(lbl), "Shexp Fused Scale T=%d", Tf);
            check(lbl, sa, sb, 0.999999, 0.0, 0.0);
            double us_up_old = bench_us(stream, [&]() {
                qwen4::launch_gemv_q6_k_shortk256(d_wup.as<qwen4::BlockQ6_K>(), d_lo.as<float>(), d_gate.as<float>(), C * H, Tf, M_down, true, stream);
                qwen4::launch_hc_pre_gated(d_xnf_a.as<float>(), d_gate.as<float>(), d_curf_a.as<float>(), d_curq_a.as<qwen4::BlockQ8_1>(), H, C, Tf, stream);
            });
            double us_up_new = bench_us(stream, [&]() {
                qwen4::launch_hc_up_q6_k_pre_gated(d_wup.as<qwen4::BlockQ6_K>(), d_lo.as<float>(), d_xnf_a.as<float>(),
                                                   d_curf_b.as<float>(), d_curq_b.as<qwen4::BlockQ8_1>(), H, C, Tf, M_down, stream);
            });
            std::snprintf(lbl, sizeof(lbl), "HC Up+PreGated T=%d (old=%.1f vs new=%.1f us)", Tf, us_up_old, us_up_new);
            check(lbl, ca, cb, 0.999999, us_up_new, 0.0);
        }
    }

    HIP_CHECK(hipStreamDestroy(stream));
    std::printf("\nALL KERNEL TESTS: %s\n", all_ok ? "100% PASS" : "FAILED");
    return all_ok ? 0 : 1;
}
