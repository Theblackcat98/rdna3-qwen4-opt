# rdna3-qwen4-opt

RDNA3 (`gfx1100`, AMD Radeon RX 7900 XT 20 GiB) optimization suite for **`Qwen4-35B-A3B`** (`qwen4exp`, `UD-IQ4_XS`):
1. **Phases 0–3 (`patches/0001`–`0006`)**: Mesa RADV Vulkan kernel fusions, multi-token MTP verify fusions, and `llama_moe_cache` / `fit.cpp` patches for `llama.cpp`.
2. **Phase 4 (`engine/`)**: Standalone **bespoke C++20/HIP (`gfx1100`) inference engine** reading **any** local `Qwen4-35B-A3B` multi-shard GGUF quant (`IQ3_XXS`, `IQ3_S`, `Q3_K`, `Q2_K`, `IQ4_XS`, `IQ4_NL`, `Q4_K`, `Q4_0`, `Q5_0`, `Q5_K`, `Q6_K`, `Q8_0`, `F16`, `BF16`, including mixed per-layer Unsloth UD quants!) directly — Wave32 `sdot4` quantized kernels (LDS-cached `Q8_0`/`Q5_K`/`Q6_K` up to `T=8`, batched `Q8_0` SwiGLU, fused-argmax LM head), hardware RDNA3 FP16 WMMA batched prefill, full `hipGraph` capture (`T=1..8`), **DFlash2 block-diffusion speculative drafter** (`--dflash2`, 5-layer causal SWA-2048 + `GroupedDynamicCausalConv` + CPU-mmapped selector lattice = `0 MiB` VRAM, `mean = 3.5–4.1` tokens/verify!), smart `64K` exact-quant draft head, dynamic per-layer MoE VRAM budgeting (auto-fits `40/40` resident on 3-bit quants!) + contiguous 1-DMA slab GPU MoE LRU cache (`92–97%` hit), zero-replay O(1) rollback (`T=2..8`), and `int4` INT8 `sdot4` 256K Lightning Indexer (`58 µs`) + GQA-8:1 32-way Split-K Sparse Flash Attention (`70 µs`).

## Results Summary (`Qwen4-35B-A3B UD-IQ4_XS` on RX 7900 XT 20 GiB Display GPU)

| Stage / Engine / Profile | Code (`t=0` / `t=0.6`) | Prose (`t=0` / `t=0.6`) | Peak VRAM | vs Stock HIP |
|---|---:|---:|---:|---:|
| Phase 0 Stock `llama.cpp` HIP (`ROCm0`, `64K q8_0`) | — / `59.69` | — / `55.76` | 19,395 MiB | `1.00×` |
| Phase 0 Stock `llama.cpp` Vulkan (`64K q4_0`) | — / `76.04` | — / `74.82` | 19,111 MiB | `+27.4% / +34.2%` |
| Pre-Phase-3 Vulkan MTP3 (`64K q4_0`, `mc=1024`) | `28.39` / — | `24.31` / — | 18,547 MiB | `-52.4% / -56.4%` |
| Phase 3 Patched `llama.cpp` Vulkan `64K q4_0` Non-MTP | `99.42` / `97.01` | `100.19` / `92.34` | 18,922 MiB | `+66.6% / +79.7%` |
| Phase 3 Patched `llama.cpp` Vulkan `64K q4_0` MTP2 | `142.48` / `136.08` | `108.88` / `95.90` | 19,120 MiB | `+138.7% / +95.3%` |
| Phase 3 Patched `llama.cpp` Vulkan `256K q8_0` MTP3 (`ctx=0`) | `113.99` / `113.26` | `92.02` / `92.03` | 19,127 MiB | `+91.0% / +65.0%` |
| Phase 4 Bespoke HIP Engine `64K Q4_0` MTP2 (`1792 MiB` free) | `159.19` / — | `146.61` / — | 18,687 MiB | `+166.7% / +162.9%` (`2.67×`) |
| **Phase 4 Bespoke HIP Engine `64K Q4_0` + DFlash2 (`DF2-4 / DF2-5`)** | **`169.13 / 180.04`** | `94.61` (`DF2-3`) | **18,696 MiB** | **`+201.6%` (`3.02×`!) — `+25–33%` vs MTP-2 same-VRAM (`mean=3.74–4.10`)** |
| Phase 4 Bespoke HIP Engine `256K Q4_0` MTP2 (`synth_ctx=0`) | `154.34` / — | `134.19` / — | 18,676 MiB | `+158.6%` (`+35.4% / +45.8%` vs Vulkan 256K) |
| **Phase 4 Bespoke HIP Engine `256K Q4_0` (`250K` POPULATED!)** | **`144.48` (MTP-2) / `142.28` (DF2-4 @ 22/40 res)** | **`109.98`** / — | **18,686 MiB** | **True 250K KV populated (`+1` extra resident layer w/ DFlash2; `+3%` vs MTP-2 same-VRAM)** |
| Phase 4 Bespoke HIP Engine `256K Q8_0` MTP2 (`0` / `250K` KV) | `127.45` / `106.17` | `102.17` / `99.26` | 18,707 MiB | `+11.8%` vs Vulkan 256K `q8_0` |
| **Wave 2 HIP Engine (`6663c0d`) `64K Q4_0` MTP-2 (Unfilled / 85% Filled)** | **`191.75` / `181.30`** (`T=1: 110.8`) | **`177.95` / `150.63`** (`T=1: 113.4`) | **18,676 MiB** | **`+221%` (`3.21×` vs stock HIP!), `pp512 = 1,369 t/s`** |
| **Wave 2 HIP Engine (`6663c0d`) `256K Q4_0` MTP-2 (Unfilled / 85% = `222.8K`)** | **`193.70` / `191.75`** (`T=1: 108.9 / 104.3`) | **`168.37` / `135.96`**\* (`T=1: 111.0 / 107.6`) | **18,674 MiB** | **`+221%` @ 85%-filled 256K (`T=3 trunk 11.2–11.5 ms`), `pp512 = 1,203 t/s`** |

- **Fast RDNA3 WMMA Chunked Prefill (`pp` / TTFT)**: **`1,412.9 t/s`** (`512` tok) / **`1,382.9 t/s`** (`1,024` tok, `0.74 s` TTFT) / **`1,299.9 t/s`** (`4,096` tok) at `64K` and **`1,285.2 / 1,267.7 / 1,204.9 t/s`** at `256K` (`~10–11×` faster than the original `T=4` prefill!) via hardware `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32` dense & expert-grouped MoE kernels, 2-layer double-buffered `dma_stream_` PCIe streaming for non-resident MoE layers, and single-pass batched `blk.40` MTP KV warmup.
- **Zero desktop crashes** across 120+ runs on a single display-attached RX 7900 XT (`VramGuard` enforces `>= 1.75 GiB` live physical free VRAM via `sysfs`).
- **100% verified**: `test_tokenizer`, `test_gguf_vram`, `test_kernels` (all 14 dynamic GGML formats + dynamic MoE `dir/grp/ptr`), `test_attn_gdn`, `test_parity`, and **`test_dflash2` (`64/64` exact token-for-token greedy parity `T=1` vs `DFlash2`, exact Top-16, stochastic multi-turn KV reuse)** ALL PASS; `llama.cpp` `test-backend-ops` **640/640 PASS**.

## Building & Running the Bespoke HIP Engine & OpenAI Server (`engine/`)

```bash
cmake -S engine -B engine/build -DCMAKE_BUILD_TYPE=Release
cmake --build engine/build -j "$(nproc)"

# Unit tests & end-to-end T=1 vs MTP / DFlash2 parity checks
./engine/build/test_tokenizer
./engine/build/test_gguf_vram
./engine/build/test_kernels
./engine/build/test_attn_gdn
./engine/build/test_parity
./engine/build/test_dflash2

# OpenAI-compatible HTTP/SSE server (64K Q4_0, embedded blk.40 MTP-2 — best all-around across prose, thinking & code!)
./engine/build/qwen4_hip_server \
  -m /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --alias qwen4-35b-a3b -c 65536 --kv q4_0 --mtp 2 --draft-vocab 65536 \
  --vram-margin 1792 --reasoning on --reasoning-preserve --host 0.0.0.0 --port 8080

# 256K long-context OpenAI server (blk.40 MTP-2 default; add --dflash2 /path/to/dflash2.gguf --mtp 2..3 for boilerplate code or 3-bit 40/40 resident quants)
./engine/build/qwen4_hip_server \
  -m /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --alias qwen4-35b-a3b-256k -c 262144 --kv q4_0 --mtp 2 --draft-vocab 65536 \
  --vram-margin 1792 --reasoning on --reasoning-preserve --host 0.0.0.0 --port 8080

# Raw throughput benchmarks (64K & 256K empty / 250K populated)
./engine/build/qwen4_hip_bench --dflash2 /path/to/dflash2-Qwen4-35B-A3B-Q8_0.gguf --ctx 65536  --kv q4_0 --mtp 4 --draft-vocab 65536 --graph 1 --workload all
./engine/build/qwen4_hip_bench --dflash2 /path/to/dflash2-Qwen4-35B-A3B-Q8_0.gguf --ctx 262144 --synth-ctx 250000 --kv q4_0 --mtp 4 --draft-vocab 65536 --graph 1 --workload all
```

### `qwen4_hip_server` Features
- **OpenAI API**: `GET /health`, `GET /v1/models`, `GET /props`, `GET /metrics`, `POST /v1/chat/completions` (SSE `stream: true` & sync), `POST /v1/completions`, `POST /tokenize`, `POST /detokenize`.
- **Native Qwen4 Tool Calling**: Matches Qwen4's GGUF `chat_template` (`# Tools` XML block, `tool_choice`, `tool_call_id` reordering, `<tool_call><function=...><parameter=...>` XML + JSON fallback parser with JSON-schema type coercion for int/number/bool/array/object) emitting standard OpenAI `tool_calls` in both sync and SSE streaming (`finish_reason: "tool_calls"`).
- **Zero-dependency GGUF BPE Tokenizer**: 100% token-for-token parity with `llama-tokenize` (`qwen4` pre-tokenizer, `ignore_merges=true`, anti-injection control-token isolation, streaming UTF-8 multi-byte buffer).
- **Lossless Greedy & Stochastic MTP Sampling**: GPU `launch_logit_candidates_f32` fast filter (`~18 µs`) + exact Leviathan speculative rejection sampling (`temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `repeat_penalty`, `seed`), unlimited default output up to `max_ctx`.
- **Qwen4 Thinking Mode**: Splits `<think>...</think>` into `reasoning_content` + `content` (toggleable via `--reasoning on|off`, `reasoning_effort`, or `chat_template_kwargs.enable_thinking`), plus multi-turn prefix KV reuse and live `VramGuard`.

## Patch Series (Base: `llama.cpp` `e339c7d3`)

| Patch | Summary |
|---|---|
| [`patches/0001-vk-hc-post-short-rmsnorm-scale-mulmat-scale.patch`](patches/0001-vk-hc-post-short-rmsnorm-scale-mulmat-scale.patch) | Fuse `HC_POST_GATE_SHORT`, `RMS_NORM_SCALE`, and `MUL_MAT_SCALE` (`-300` dispatches/tok). |
| [`patches/0002-vk-fused-gate-up-swiglu.patch`](patches/0002-vk-fused-gate-up-swiglu.patch) | Fuse `MUL_MAT_ID_SWIGLU` (MoE) + `MUL_MAT_SWIGLU` (shared experts), reading `q8_1` activations once (`-80` dispatches/tok). |
| [`patches/0003-vk-unary-mul-add-rmsnorm-submit-ramp.patch`](patches/0003-vk-unary-mul-add-rmsnorm-submit-ramp.patch) | Protect `UNARY+MUL` during reorder (`-40`), fuse `SIGMOID_MUL_ADD` (`-40`) + `ADD_SOFTPLUS_MUL` (`-30`), register-cached hybrid Wave64 `RMS_NORM`, and adaptive `nodes_per_submit` ramp (`100→800`). |
| [`patches/0004-vk-shortk-vec-q4k-q6k-silu-mm-fast-opt.patch`](patches/0004-vk-shortk-vec-q4k-q6k-silu-mm-fast-opt.patch) | Vectorized `Q4_K`/`Q6_K` `f32_f32` dot products, Wave64 clustered-subgroup `Q6_K` `shortk2` + fused `SILU_MUL_MAT` (`hc_up + SILU`: `673 → 373.5 µs/tok`), coalesced `Q8_0`/`IQ4_XS` scale loads, and zero-per-node-alloc `ggml_vk_graph_optimize`. |
| [`patches/0005-vk-multi-token-fusions-batched-mul-mat-id.patch`](patches/0005-vk-multi-token-fusions-batched-mul-mat-id.patch) | Batched single-dispatch `MUL_MAT_ID` (`nei0 * nei1` on `WorkGroupID.y`) + enable `MUL_MAT_ID_SWIGLU`, `MUL_MAT_ID_MUL`, `MUL_MAT_SWIGLU` (`NUM_COLS=1..4`), `SILU_MUL_MAT` `Q6_K` `shortk2` (`NUM_COLS=1..4`), and `MUL_MAT_SCALE` for multi-token MTP verify (`-36%` GPU verify time). |
| [`patches/0006-fit-moe-cache-pin-nextn-skip-partial-moe-async-staging.patch`](patches/0006-fit-moe-cache-pin-nextn-skip-partial-moe-async-staging.patch) | Pin active NextN/MTP layers (`blk.40`) on GPU ahead of trunk spill in `common/fit.cpp`, skip uncacheable partial-MoE CPU splits when `--moe-cache-mib > 0`, and use pinned host `slot_map` + async pinned staging buffer in `llama_moe_cache`. |

## Applying & Building

```bash
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
git checkout -b rdna3-qwen4-opt e339c7d3
git am /path/to/rdna3-qwen4-opt/patches/000*.patch

cmake -B build-vulkan -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-vulkan --target llama-server test-backend-ops -j "$(nproc)"
```

## Recommended Launch Command (64K MTP2 — `136–142 t/s` code, `96–109 t/s` prose)

```bash
./build-vulkan/bin/llama-server \
  -m Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  -t 8 -tb 16 --device Vulkan0 --gpu-layers auto --fit on --fit-target 1280 \
  --moe-cache-mib 3072 --load-mode none \
  -c 65536 -fa on -b 2048 -ub 512 -np 1 \
  --cache-type-k q4_0 --cache-type-v q4_0 \
  --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-p-min 0.0 \
  --spec-draft-type-k q4_0 --spec-draft-type-v q4_0 --spec-draft-n-ubatch 64 \
  --jinja --reasoning-preserve --cache-prompt --metrics --slots
```

## Reports, Benchmarks & Roadmap
- [**Wave 2 Optimization Report (180–194 t/s @ 64K & 256K + Physics Bottleneck Analysis)**](results/wave2-optimization-report.md)
- [Complete Engineering Journey (Crash Forensics → Phases 0–3 → Phase 4 Bespoke HIP Engine & Server)](docs/journey.md)
- [TODO Roadmap: 150+ t/s @ Populated 256K & 250+ t/s Paths](docs/TODO-150tps-256k.md)
- [Phase 4 Bespoke C++20/HIP RDNA3 Engine Report](results/phase4-hip-engine-report.md)
- [Phase 0 Baseline & Profiling Report](results/phase0-report.md)
- [Phase 1 & 2 Optimization Report](results/phase1-2-report.md)
- [Phase 3 MTP & MoE Cache/Fit Report](results/phase3-report.md)
- [Hardware & Driver Snapshot](docs/hardware-snapshot.md)
- [Safe VRAM-Guarded Benchmark Harness](scripts/bench_phase0.py)

## Safety Notes (RX 7900 XT as Display GPU)
- Always use `--fit on` with `--fit-target >= 1280` (Vulkan) or `>= 2048` (HIP) when the desktop monitor is attached to the RX 7900 XT, and never pass `-ot` alongside `--fit on` (which disables `--fit` and can trigger `amdgpu` `-ENOMEM` framebuffer pin crashes).
