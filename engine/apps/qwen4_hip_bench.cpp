#include "qwen4/engine.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    std::string model_path = "/home/nick/Documents/Models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf";
    qwen4::EngineOptions opts;
    opts.max_ctx           = 65536;
    opts.kv_type           = qwen4::KvQuantType::Q4_0;
    opts.enable_mtp        = true;
    opts.use_ic_draft_head = true;
    opts.draft_vocab_size  = 65536; // 64K exact Q6_K smart vocab (ALL 276 special + top 65K code/English tokens!)

    int n_gen     = 128;
    int synth_ctx = 0;
    int n_draft   = 3;
    bool use_graph = true;
    bool do_profile = true;
    bool do_prefill_bench = false;
    std::string workload = "both"; // code | prose | both

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--ctx" && i + 1 < argc) opts.max_ctx = std::atoi(argv[++i]);
        else if (a == "--kv" && i + 1 < argc) {
            std::string kv = argv[++i];
            opts.kv_type = (kv == "q8_0") ? qwen4::KvQuantType::Q8_0 : qwen4::KvQuantType::Q4_0;
        } else if (a == "--synth-ctx" && i + 1 < argc) synth_ctx = std::atoi(argv[++i]);
        else if (a == "--n-gen" && i + 1 < argc) n_gen = std::atoi(argv[++i]);
        else if (a == "--mtp" && i + 1 < argc) n_draft = std::atoi(argv[++i]);
        else if (a == "--dflash2" && i + 1 < argc) opts.dflash2_path = argv[++i];
        else if (a == "--ic-head" && i + 1 < argc) opts.use_ic_draft_head = (std::atoi(argv[++i]) != 0);
        else if (a == "--draft-vocab" && i + 1 < argc) opts.draft_vocab_size = std::atoi(argv[++i]);
        else if (a == "--graph" && i + 1 < argc) use_graph = (std::atoi(argv[++i]) != 0);
        else if (a == "--profile" && i + 1 < argc) do_profile = (std::atoi(argv[++i]) != 0);
        else if (a == "--prefill-bench") do_prefill_bench = true;
        else if (a == "--adaptive-draft") opts.adaptive_draft = true;
        else if (a == "--vram-margin" && i + 1 < argc) opts.vram_margin_mib = (size_t)std::atoi(argv[++i]);
        else if (a == "--force-res" && i + 1 < argc) opts.force_resident_moe = std::atoi(argv[++i]);
        else if (a == "--workload" && i + 1 < argc) workload = argv[++i];
    }

    if (n_draft > 0) opts.max_draft_tokens = n_draft;
    qwen4::Qwen4Engine engine;
    engine.load(model_path, opts);
    engine.set_use_hip_graph(use_graph);

    // Real Qwen4 BPE prompts
    const std::vector<int32_t> prompt_code = {
        727, 10562, 17885, 7, 1082, 1590, 198, 262, 413, 2343, 7, 1082, 8, 2564, 220, 16, 25, 198,
        285, 460, 2796, 198, 262, 4937, 283, 2343, 7, 1082, 8, 434, 220, 17, 198
    };
    const std::vector<int32_t> prompt_prose = {
        623, 6278, 6165, 17120, 11, 4779, 32288, 369, 3428, 279, 5839, 84810, 364, 3349, 3992, 1558, 42903, 13
    };
    const std::vector<int32_t> prompt_chatml = {
        248045, 846, 198, 7734, 264, 4101, 12654, 7873, 314, 10562, 17885, 10620, 8, 440, 913,
        29642, 321, 4479, 889, 13, 248046, 198, 248045, 74455, 198, 248068, 198, 248069, 198
    };

    if (do_prefill_bench) {
        std::printf("\n=== Prefill (PP / TTFT) Benchmark (ctx=%d, kv=%s) ===\n",
                    opts.max_ctx, opts.kv_type == qwen4::KvQuantType::Q4_0 ? "Q4_0" : "Q8_0");
        const int lens[] = {64, 256, 512, 1024, 4096};
        // Warmup 256 tokens
        {
            std::vector<int32_t> wp(256);
            for (int i = 0; i < 256; ++i) wp[i] = prompt_code[i % prompt_code.size()];
            engine.reset_kv_and_state();
            engine.prefill(wp);
        }
        for (int L : lens) {
            if (L + 64 >= opts.max_ctx) continue;
            std::vector<int32_t> p(L);
            for (int i = 0; i < L; ++i) p[i] = prompt_code[i % prompt_code.size()];
            engine.reset_kv_and_state();
            engine.set_profile(true);
            auto t0 = std::chrono::steady_clock::now();
            engine.prefill(p);
            int32_t first_tok = engine.argmax_trunk(0);
            auto t1 = std::chrono::steady_clock::now();
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            const auto & pr = engine.profile();
            std::printf("  pp=%4d toks: %7.2f ms | %7.1f t/s | res=%.1f ms cached=%.1f ms head=%.1f ms cpu=%.1f ms | tok0=%d\n",
                        L, ms, (double)L / (ms * 1e-3),
                        pr.resident_ms, pr.cached_ms, pr.head_ms, pr.cpu_gather_ms, first_tok);
        }
        engine.set_profile(false);
    }

    auto run_one = [&](const char * label, const std::vector<int32_t> & prompt) {
        std::printf("\n=== Benchmark: %s (ctx=%d, synth_ctx=%d, kv=%s, graph=%d, ic_head=%d) ===\n",
                    label, opts.max_ctx, synth_ctx,
                    opts.kv_type == qwen4::KvQuantType::Q4_0 ? "Q4_0" : "Q8_0",
                    use_graph ? 1 : 0, opts.use_ic_draft_head ? 1 : 0);

        // Warmup run (32 toks) to prime GPU MoE LRU cache + hipGraph capture + PLE OS page cache
        engine.reset_kv_and_state();
        if (synth_ctx > 0) engine.set_synthetic_context_len(synth_ctx);
        engine.prefill(prompt);
        int32_t first_tok = engine.argmax_trunk(0);
        double warm_ms = 0;
        (void)engine.generate_greedy_t1(first_tok, 32, warm_ms);

        // 1. Timed T=1 Baseline
        engine.reset_kv_and_state();
        if (synth_ctx > 0) engine.set_synthetic_context_len(synth_ctx);
        engine.prefill(prompt);
        first_tok = engine.argmax_trunk(0);
        engine.set_profile(false);
        double t1_ms = 0;
        auto toks_t1 = engine.generate_greedy_t1(first_tok, n_gen, t1_ms);
        const double t1_tps = (double)(toks_t1.size() - 1) / (t1_ms * 1e-3);
        const double t1_hit = 100.0 * (double)engine.stats().moe_cache_hits /
            std::max<double>(1.0, (double)(engine.stats().moe_cache_hits + engine.stats().moe_cache_misses));
        std::printf("  T=1   (%d toks): %7.2f ms | %6.2f t/s | MoE cache %.1f%% hit\n",
                    n_gen, t1_ms, t1_tps, t1_hit);

        // 2. Timed MTP (n_draft=1..3)
        if (n_draft > 0) {
            engine.reset_kv_and_state();
            if (synth_ctx > 0) engine.set_synthetic_context_len(synth_ctx);
            engine.prefill(prompt);
            first_tok = engine.argmax_trunk(0);
            // Warmup hipGraph capture for T=n_draft+1. With --adaptive-draft the
            // controller visits several depths, and each new T captures its trunk
            // graph lazily on first use — run a longer warmup so those captures
            // (and the controller's cost EMAs) settle before the timed run.
            qwen4::MtpStats ms_warm;
            (void)engine.generate_greedy_mtp(first_tok, opts.adaptive_draft ? 64 : 16, n_draft, ms_warm);

            engine.reset_kv_and_state();
            if (synth_ctx > 0) engine.set_synthetic_context_len(synth_ctx);
            engine.prefill(prompt);
            first_tok = engine.argmax_trunk(0);
            engine.set_profile(false);
            qwen4::MtpStats ms;
            auto toks_mtp = engine.generate_greedy_mtp(first_tok, n_gen, n_draft, ms);
            const double mtp_tps = (double)ms.total_tokens / (ms.decode_ms * 1e-3);
            const double acc_pct = ms.draft_proposed ? 100.0 * (double)ms.draft_accepted / (double)ms.draft_proposed : 0.0;
            const double mean_len = ms.verify_calls ? (double)ms.total_tokens / (double)ms.verify_calls : 0.0;
            const double mtp_hit = 100.0 * (double)engine.stats().moe_cache_hits /
                std::max<double>(1.0, (double)(engine.stats().moe_cache_hits + engine.stats().moe_cache_misses));
            const char * spec_name = engine.has_dflash2() ? "DF2" : "MTP";
            std::printf("  %s-%d (%d toks): %7.2f ms | %6.2f t/s | acc=%.1f%% (%llu/%llu) mean=%.2f [",
                        spec_name, n_draft, n_gen, ms.decode_ms, mtp_tps, acc_pct,
                        (unsigned long long)ms.draft_accepted, (unsigned long long)ms.draft_proposed,
                        mean_len);
            for (int s = 0; s < n_draft && s < 8; ++s) {
                std::printf("%ss%d=%.0f%%", s ? " " : "", s,
                            ms.verify_calls ? 100.0 * (double)ms.acc_by_slot[s] / (double)ms.verify_calls : 0.0);
            }
            std::printf("] | MoE cache %.1f%% hit\n", mtp_hit);

            if (do_profile) {
                engine.reset_kv_and_state();
                if (synth_ctx > 0) engine.set_synthetic_context_len(synth_ctx);
                engine.prefill(prompt);
                first_tok = engine.argmax_trunk(0);
                engine.set_profile(true);
                qwen4::MtpStats ms_p;
                (void)engine.generate_greedy_mtp(first_tok, 64, n_draft, ms_p);
                const auto & p = engine.profile();
                const double n_v = std::max<double>(1.0, (double)p.trunk_calls);
                const double n_m = std::max<double>(1.0, (double)p.mtp_calls);
                std::printf("  Profile per verify (T=%d): resident=%.2f ms | cached=%.2f ms (pre+poll=%.2f dma_wait=%.2f post=%.2f) | head=%.2f ms | cpu=%.2f ms | %s=%.2f ms (x%d) | rollback=%.2f ms\n",
                            n_draft + 1, p.resident_ms / n_v, p.cached_ms / n_v,
                            p.cached_pre_ms / n_v, p.cached_dma_ms / n_v, p.cached_post_ms / n_v,
                            p.head_ms / n_v, p.cpu_gather_ms / n_v,
                            engine.has_dflash2() ? "dflash2" : "mtp_step",
                            p.mtp_draft_ms / n_m, engine.has_dflash2() ? 1 : n_draft,
                            p.rollback_ms / n_v);
                if (opts.force_resident_moe == 0) {
                    std::printf("  Per-layer hit rates:");
                    for (int il = 0; il < 40; ++il) {
                        uint64_t tot = p.layer_hits[il] + p.layer_misses[il];
                        if (tot) std::printf(" L%d=%.0f%%", il, 100.0 * p.layer_hits[il] / tot);
                    }
                    std::printf("\n");
                }
            }
        }
    };

    if (workload == "code"   || workload == "both" || workload == "all") run_one("CODE (Python merge_sort)",  prompt_code);
    if (workload == "prose"  || workload == "both" || workload == "all") run_one("PROSE (Technical essay)",    prompt_prose);
    if (workload == "chatml" || workload == "all")                       run_one("CHATML (Assistant Python)", prompt_chatml);

    const auto vs = qwen4::VramGuard::query(0);
    std::printf("\nFinal sysfs VRAM: %zu / %zu MiB (free: %zu MiB)\n",
                vs.sysfs_used_mib, vs.total_mib, vs.sysfs_free_mib);
    return 0;
}
