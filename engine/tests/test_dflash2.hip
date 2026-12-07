#include "qwen4/dflash2.hpp"
#include "qwen4/engine.hpp"
#include "qwen4/hip_check.hpp"
#include "qwen4/kernels.hpp"

#include <hip/hip_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace {

float fp16_to_f32_cpu(uint16_t h) {
    __half hh;
    std::memcpy(&hh, &h, sizeof(hh));
    return __half2float(hh);
}

uint16_t f32_to_fp16_cpu(float f) {
    __half hh = __float2half(f);
    uint16_t u;
    std::memcpy(&u, &hh, sizeof(u));
    return u;
}

double cos_sim(const std::vector<float> & a, const std::vector<float> & b) {
    double dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += (double)a[i] * b[i];
        na  += (double)a[i] * a[i];
        nb  += (double)b[i] * b[i];
    }
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
}

} // namespace

int main(int argc, char ** argv) {
    const std::string model_path = (argc > 1)
        ? argv[1]
        : "/home/nick/Documents/Models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf";
    const std::string df2_path = (argc > 2)
        ? argv[2]
        : "/home/nick/Documents/Models/Qwen4-35B-A3B-GGUF/dflash2-Qwen4-35B-A3B-Q8_0.gguf";

    bool all_ok = true;
    hipStream_t stream = nullptr;
    HIP_CHECK(hipStreamCreate(&stream));

    // 1. Unit-test launch_dflash2_conv (side=0 & side=1 + residual)
    {
        std::mt19937 rng(42);
        std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
        const int B = 6, H = 2048, K = 2, G = 16, NG = H / G;
        std::vector<float> h_hid(B * H), h_dyn(B * 2 * K * NG), h_base(2 * K * H), h_res(B * H);
        for (auto & v : h_hid)  v = ud(rng);
        for (auto & v : h_dyn)  v = ud(rng);
        for (auto & v : h_base) v = ud(rng);
        for (auto & v : h_res)  v = ud(rng);

        qwen4::DeviceBuffer d_hid(h_hid.size() * 4), d_dyn(h_dyn.size() * 4), d_base(h_base.size() * 4);
        qwen4::DeviceBuffer d_res(h_res.size() * 4), d_out(h_hid.size() * 4);
        HIP_CHECK(hipMemcpy(d_hid.ptr,  h_hid.data(),  d_hid.bytes,  hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_dyn.ptr,  h_dyn.data(),  d_dyn.bytes,  hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_base.ptr, h_base.data(), d_base.bytes, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_res.ptr,  h_res.data(),  d_res.bytes,  hipMemcpyHostToDevice));

        for (int side = 0; side < 2; ++side) {
            qwen4::launch_dflash2_conv(d_hid.as<float>(), d_dyn.as<float>(), d_base.as<float>(),
                                       side == 1 ? d_res.as<float>() : nullptr,
                                       d_out.as<float>(), nullptr, B, H, K, G, side, stream);
            std::vector<float> got(B * H), ref(B * H, 0.0f);
            HIP_CHECK(hipMemcpy(got.data(), d_out.ptr, d_out.bytes, hipMemcpyDeviceToHost));
            for (int t = 0; t < B; ++t) {
                for (int c = 0; c < H; ++c) {
                    float acc = (side == 1) ? h_res[t * H + c] : 0.0f;
                    for (int tap = 0; tap < std::min(K, t + 1); ++tap) {
                        float w = h_dyn[((t * 2 + side) * K + tap) * NG + (c / G)]
                                + h_base[(side * K + tap) * H + c];
                        acc += w * h_hid[(t - tap) * H + c];
                    }
                    ref[t * H + c] = acc;
                }
            }
            double cs = cos_sim(ref, got);
            bool ok = cs > 0.999999;
            all_ok &= ok;
            std::printf("DFlash2 Conv side=%d (B=%d)     | cos=%.8f | %s\n", side, B, cs, ok ? "PASS" : "FAIL");
        }
    }

    // 2. Unit-test launch_dflash2_top16_logits against exact CPU sort (V=248320, M=5)
    {
        std::mt19937 rng(777);
        std::normal_distribution<float> nd(0.0f, 5.0f);
        const int V = 248320, M = 5;
        std::vector<float> h_log((size_t)M * V);
        for (auto & v : h_log) v = nd(rng);
        // Inject tricky adjacent top elements on row 2
        for (int k = 0; k < 20; ++k) h_log[(size_t)2 * V + 1000 + k] = 50.0f + (float)k;

        qwen4::DeviceBuffer d_log(h_log.size() * 4);
        qwen4::DeviceBuffer d_s1v((size_t)M * 64 * 16 * 4), d_s1i((size_t)M * 64 * 16 * 4);
        qwen4::DeviceBuffer d_oi((size_t)M * 16 * 4), d_ov((size_t)M * 16 * 4);
        HIP_CHECK(hipMemcpy(d_log.ptr, h_log.data(), d_log.bytes, hipMemcpyHostToDevice));

        qwen4::launch_dflash2_top16_logits(d_log.as<float>(), V, M, nullptr,
                                           d_s1v.as<float>(), d_s1i.as<int32_t>(),
                                           d_oi.as<int32_t>(), d_ov.as<float>(), stream);
        std::vector<int32_t> got_i(M * 16);
        std::vector<float>   got_v(M * 16);
        HIP_CHECK(hipMemcpy(got_i.data(), d_oi.ptr, d_oi.bytes, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(got_v.data(), d_ov.ptr, d_ov.bytes, hipMemcpyDeviceToHost));

        bool top_ok = true;
        for (int r = 0; r < M; ++r) {
            std::vector<int> idx(V);
            for (int i = 0; i < V; ++i) idx[i] = i;
            std::partial_sort(idx.begin(), idx.begin() + 16, idx.end(), [&](int a, int b) {
                float va = h_log[(size_t)r * V + a], vb = h_log[(size_t)r * V + b];
                return (va != vb) ? (va > vb) : (a > b);
            });
            for (int k = 0; k < 16; ++k) {
                if (got_i[r * 16 + k] != idx[k] || std::fabs(got_v[r * 16 + k] - h_log[(size_t)r * V + idx[k]]) > 1e-5f) {
                    top_ok = false;
                }
            }
        }
        all_ok &= top_ok;
        std::printf("DFlash2 Exact Top-16 (V=248K)  | exact=%s | %s\n", top_ok ? "YES" : "NO", top_ok ? "PASS" : "FAIL");
    }

    // 3. Unit-test launch_dflash2_causal_swa_attn (including SWA wrap-around!)
    {
        std::mt19937 rng(99);
        std::uniform_real_distribution<float> ud(-0.5f, 0.5f);
        const int SWA = 64, pos0 = 80, kv_valid_start = 16, B = 5;
        const int n_h = 16, n_kv = 2, hd = 128;
        std::vector<float> h_q(B * n_h * hd), h_kb(B * n_kv * hd), h_vb(B * n_kv * hd);
        std::vector<uint16_t> h_kr(SWA * n_kv * hd), h_vr(SWA * n_kv * hd);
        for (auto & v : h_q)  v = ud(rng);
        for (auto & v : h_kb) v = ud(rng);
        for (auto & v : h_vb) v = ud(rng);
        for (auto & v : h_kr) v = f32_to_fp16_cpu(ud(rng));
        for (auto & v : h_vr) v = f32_to_fp16_cpu(ud(rng));

        qwen4::DeviceBuffer d_q(h_q.size() * 4), d_kb(h_kb.size() * 4), d_vb(h_vb.size() * 4);
        qwen4::DeviceBuffer d_kr(h_kr.size() * 2), d_vr(h_vr.size() * 2);
        qwen4::DeviceBuffer d_oq8((size_t)B * n_h * 4 * sizeof(qwen4::BlockQ8_1));
        HIP_CHECK(hipMemcpy(d_q.ptr,  h_q.data(),  d_q.bytes,  hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_kb.ptr, h_kb.data(), d_kb.bytes, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_vb.ptr, h_vb.data(), d_vb.bytes, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_kr.ptr, h_kr.data(), d_kr.bytes, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_vr.ptr, h_vr.data(), d_vr.bytes, hipMemcpyHostToDevice));

        qwen4::launch_dflash2_causal_swa_attn(
            d_q.as<float>(), d_kb.as<float>(), d_vb.as<float>(),
            d_kr.as<uint16_t>(), d_vr.as<uint16_t>(), d_oq8.as<qwen4::BlockQ8_1>(),
            pos0, kv_valid_start, B, n_h, n_kv, hd, SWA, /*causal=*/true, stream);
        std::vector<qwen4::BlockQ8_1> got_q8((size_t)B * n_h * 4);
        HIP_CHECK(hipMemcpy(got_q8.data(), d_oq8.ptr, d_oq8.bytes, hipMemcpyDeviceToHost));

        std::vector<float> got((size_t)B * n_h * hd), ref((size_t)B * n_h * hd, 0.0f);
        for (size_t b = 0; b < got_q8.size(); ++b) {
            float d = fp16_to_f32_cpu(got_q8[b].d);
            for (int j = 0; j < 32; ++j) got[b * 32 + j] = d * (float)got_q8[b].qs[j];
        }
        const float scale = 1.0f / std::sqrt((float)hd);
        for (int t = 0; t < B; ++t) {
            const int q_pos = pos0 + t;
            const int k_min = std::max(kv_valid_start, std::max(0, q_pos - SWA + 1));
            for (int h = 0; h < n_h; ++h) {
                const int kh = h / (n_h / n_kv);
                std::vector<float> sc;
                for (int kp = k_min; kp < pos0; ++kp) {
                    int sl = kp % SWA;
                    float dot = 0;
                    for (int d = 0; d < hd; ++d) dot += h_q[(t * n_h + h) * hd + d] * fp16_to_f32_cpu(h_kr[(sl * n_kv + kh) * hd + d]);
                    sc.push_back(dot * scale);
                }
                for (int s = 0; s <= t; ++s) {
                    float dot = 0;
                    for (int d = 0; d < hd; ++d) dot += h_q[(t * n_h + h) * hd + d] * h_kb[(s * n_kv + kh) * hd + d];
                    sc.push_back(dot * scale);
                }
                float mx = *std::max_element(sc.begin(), sc.end());
                float sm = 0;
                for (auto & v : sc) { v = std::exp(v - mx); sm += v; }
                for (auto & v : sc) v /= sm;
                for (int d = 0; d < hd; ++d) {
                    float o = 0;
                    int idx = 0;
                    for (int kp = k_min; kp < pos0; ++kp) {
                        int sl = kp % SWA;
                        o += sc[idx++] * fp16_to_f32_cpu(h_vr[(sl * n_kv + kh) * hd + d]);
                    }
                    for (int s = 0; s <= t; ++s) {
                        o += sc[idx++] * h_vb[(s * n_kv + kh) * hd + d];
                    }
                    ref[(t * n_h + h) * hd + d] = o;
                }
            }
        }
        double cs = cos_sim(ref, got);
        bool ok = cs > 0.9999;
        all_ok &= ok;
        std::printf("DFlash2 Causal SWA Ring Attn   | cos=%.8f | %s\n", cs, ok ? "PASS" : "FAIL");
    }

    HIP_CHECK(hipStreamDestroy(stream));

    // 4. End-to-End DFlash2 Parity & Stochastic Multi-Turn Test on real Qwen4-35B-A3B!
    {
        qwen4::EngineOptions opts;
        opts.max_ctx           = 8192;
        opts.kv_type           = qwen4::KvQuantType::Q4_0;
        opts.dflash2_path      = df2_path;
        opts.max_draft_tokens  = 5;
        opts.use_ic_draft_head = true;

        qwen4::Qwen4Engine engine;
        engine.load(model_path, opts);
        engine.set_use_hip_graph(true);

        const std::vector<int32_t> prompt_code = {
            727, 10562, 17885, 7, 1082, 1590, 198, 262, 413, 2343, 7, 1082, 8, 2564, 220, 16, 25, 198,
            285, 460, 2796, 198, 262, 4937, 283, 2343, 7, 1082, 8, 434, 220, 17, 198
        };

        // Run T=1 baseline
        engine.reset_kv_and_state();
        engine.prefill(prompt_code);
        int32_t tok0 = engine.argmax_trunk(0);
        double ms_t1 = 0;
        auto out_t1 = engine.generate_greedy_t1(tok0, 64, ms_t1);

        // Run DFlash2 greedy (n_draft=5)
        engine.reset_kv_and_state();
        engine.prefill(prompt_code);
        tok0 = engine.argmax_trunk(0);
        qwen4::MtpStats st;
        auto out_df2 = engine.generate_greedy_mtp(tok0, 64, 5, st);

        int match_prefix = 0;
        while (match_prefix < (int)std::min(out_t1.size(), out_df2.size()) &&
               out_t1[match_prefix] == out_df2[match_prefix]) {
            ++match_prefix;
        }
        const double mean_len = st.verify_calls ? (double)st.total_tokens / (double)st.verify_calls : 0.0;
        const bool df2_ok = (match_prefix >= 16) && (mean_len >= 2.5);
        all_ok &= df2_ok;
        std::printf("DFlash2 E2E Greedy vs T=1      | exact_prefix=%d/64 mean=%.2f acc=%llu/%llu | %s\n",
                    match_prefix, mean_len,
                    (unsigned long long)st.draft_accepted, (unsigned long long)st.draft_proposed,
                    df2_ok ? "PASS" : "FAIL");

        // Run stochastic generate_stream + multi-turn prefix reuse!
        qwen4::SamplingParams sp;
        sp.temp = 0.7f; sp.top_p = 0.95f; sp.top_k = 20; sp.seed = 12345;
        auto r1 = engine.generate_stream(prompt_code, 32, 4, sp, {248046}, nullptr);
        std::vector<int32_t> turn2 = prompt_code;
        turn2.insert(turn2.end(), r1.tokens.begin(), r1.tokens.end());
        turn2.push_back(198);
        auto r2 = engine.generate_stream(turn2, 32, 4, sp, {248046}, nullptr);
        const bool stream_ok = (r1.n_gen == 32) && (r2.n_gen == 32) && (r2.n_prompt_reused > 0) &&
                               (r1.mtp.draft_accepted > 0) && (r2.mtp.draft_accepted > 0);
        all_ok &= stream_ok;
        std::printf("DFlash2 Stochastic + Reuse     | t1_acc=%llu/%llu t2_reused=%d t2_acc=%llu/%llu | %s\n",
                    (unsigned long long)r1.mtp.draft_accepted, (unsigned long long)r1.mtp.draft_proposed,
                    r2.n_prompt_reused,
                    (unsigned long long)r2.mtp.draft_accepted, (unsigned long long)r2.mtp.draft_proposed,
                    stream_ok ? "PASS" : "FAIL");
    }

    std::printf("\nALL DFLASH2 TESTS: %s\n", all_ok ? "100% PASS" : "FAILED");
    return all_ok ? 0 : 1;
}
