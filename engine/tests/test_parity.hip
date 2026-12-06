#include "qwen4/engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

static double cosine_sim(const std::vector<float> & a, const std::vector<float> & b) {
    double dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += (double)a[i] * b[i];
        na  += (double)a[i] * a[i];
        nb  += (double)b[i] * b[i];
    }
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
}

int main(int argc, char ** argv) {
    const std::string model_path = (argc > 1)
        ? argv[1]
        : "/home/nick/Documents/Models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf";

    qwen4::EngineOptions opts;
    opts.max_ctx           = 4096;
    opts.kv_type           = qwen4::KvQuantType::Q8_0;
    opts.enable_mtp        = true;
    opts.use_ic_draft_head = true; // test 32K IC draft head too!

    qwen4::Qwen4Engine engine;
    engine.load(model_path, opts);

    // Real Qwen4 tokens for "The capital of France is"
    std::vector<int32_t> prompt = {760, 6511, 314, 9338, 369};
    if (argc > 2) {
        prompt.clear();
        for (int i = 2; i < argc; ++i) prompt.push_back(std::atoi(argv[i]));
    }

    // 1. Compare T=1 sequential prefill vs T=4 chunked prefill logit parity!
    for (size_t i = 0; i < prompt.size(); ++i) {
        engine.forward_trunk(&prompt[i], 1, i + 1 == prompt.size());
    }
    std::vector<float> logits_t1;
    engine.get_logits(logits_t1, 0);

    engine.reset_kv_and_state();
    engine.prefill(prompt);
    std::vector<float> logits_t4;
    engine.get_logits(logits_t4, ((int)prompt.size() - 1) % 4);

    double cos_t1_t4 = cosine_sim(logits_t1, logits_t4);
    float max_diff = 0.0f;
    for (size_t i = 0; i < logits_t1.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs(logits_t1[i] - logits_t4[i]));
    }
    std::printf("Prefill T=1 vs T=4 Logit Parity: cos=%.8f max_diff=%.6f\n", cos_t1_t4, max_diff);

    std::vector<int> idx(logits_t1.size());
    for (size_t i = 0; i < idx.size(); ++i) idx[i] = (int)i;
    std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(),
                      [&](int a, int b) { return logits_t1[a] > logits_t1[b]; });
    std::printf("Top-5 next tokens:\n");
    for (int k = 0; k < 5; ++k) {
        std::printf("  #%d: id=%d logit_t1=%.4f logit_t4=%.4f\n",
                    k + 1, idx[k], logits_t1[idx[k]], logits_t4[idx[k]]);
    }

    // 2. Warmup pass (16 tokens) so PLE & MoE cache are warm, then benchmark T=1 vs MTP-3 with hipGraph!
    double ms_warm = 0.0;
    auto toks_warm = engine.generate_greedy_t1(idx[0], 16, ms_warm);
    std::printf("\nCold T=1 eager (16 toks): %.2f ms (%.2f t/s) | cache hits=%llu misses=%llu\n",
                ms_warm, 15.0 / (ms_warm * 1e-3),
                (unsigned long long)engine.stats().moe_cache_hits,
                (unsigned long long)engine.stats().moe_cache_misses);

    // Enable hipGraph for all resident trunk layers!
    engine.set_use_hip_graph(true);

    // Re-run warm T=1 with hipGraph (64 tokens!)
    engine.reset_kv_and_state();
    engine.prefill(prompt);
    double ms_t1 = 0.0;
    auto toks_t1 = engine.generate_greedy_t1(idx[0], 64, ms_t1);
    std::printf("Warm T=1 hipGraph (64 toks): %.2f ms (%.2f t/s) | cache hits=%llu misses=%llu (%.1f%% hit)\n ",
                ms_t1, 63.0 / (ms_t1 * 1e-3),
                (unsigned long long)engine.stats().moe_cache_hits,
                (unsigned long long)engine.stats().moe_cache_misses,
                100.0 * (double)engine.stats().moe_cache_hits /
                std::max<double>(1.0, (double)(engine.stats().moe_cache_hits + engine.stats().moe_cache_misses)));
    for (int i = 0; i < 16 && i < (int)toks_t1.size(); ++i) std::printf(" %d", toks_t1[i]);
    std::printf("\n");

    // Re-run warm MTP-3 with hipGraph + 32K IC draft head + Zero-Replay GDN Snapshots (64 tokens!)
    engine.reset_kv_and_state();
    engine.prefill(prompt);
    qwen4::MtpStats ms;
    auto toks_mtp = engine.generate_greedy_mtp(idx[0], 64, 3, ms);
    std::printf("Warm MTP-3 hipGraph+IC32K (64 toks): %.2f ms (%.2f t/s | acc=%llu/%llu = %.1f%% | mean=%.2f | cache %.1f%% hit)\n ",
                ms.decode_ms, (double)ms.total_tokens / (ms.decode_ms * 1e-3),
                (unsigned long long)ms.draft_accepted, (unsigned long long)ms.draft_proposed,
                ms.draft_proposed ? 100.0 * (double)ms.draft_accepted / (double)ms.draft_proposed : 0.0,
                ms.verify_calls ? (double)ms.total_tokens / (double)ms.verify_calls : 0.0,
                100.0 * (double)engine.stats().moe_cache_hits /
                std::max<double>(1.0, (double)(engine.stats().moe_cache_hits + engine.stats().moe_cache_misses)));
    for (int i = 0; i < 16 && i < (int)toks_mtp.size(); ++i) std::printf(" %d", toks_mtp[i]);
    std::printf("\n");

    return (cos_t1_t4 > 0.995) ? 0 : 1;
}
