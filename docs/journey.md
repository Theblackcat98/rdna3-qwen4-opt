# Engineering Journey — `rdna3-qwen4-opt`

A complete chronological record of every step, discovery, optimization, dead end, verification, and commit taken to optimize **`unsloth/Qwen4-35B-A3B-GGUF` (`UD-IQ4_XS`)** on an **AMD Radeon RX 7900 XT 20 GiB (`gfx1100`, display GPU) + Ryzen 7 9700X (60 GiB DDR5)**.

---

## Stage 0 — Desktop Crash Forensics & Hardware Safety Guardrails

### Problem
Running the initial `qwen4-35b-a3b` launcher crashed the entire Linux GNOME Wayland desktop to the login screen multiple times.

### Root Cause
1. The desktop monitor (`card1-DP-3`) is connected directly to the RX 7900 XT, with `gnome-shell` holding `~835–845 MiB` of VRAM.
2. The initial script passed `-ot per_layer_token_embd=CPU` alongside `--fit on`. In `llama.cpp`, passing **any** user `-ot` override causes `common_params_fit_impl` to abort fitting (`model_params::tensor_buft_overrides already set by user, abort`).
3. Without `--fit on`, `llama-server` attempted to allocate `19,221 MiB` weights + KV + compute buffers into `20,464 MiB` total VRAM → `amdgpu` returned `-ENOMEM` on framebuffer pin → `gnome-shell` aborted (`SIGABRT`).

### Permanent Safety Rules Established
- Never pass `-ot` alongside `--fit on` (the 10.73 GiB `per_layer_token_embd.weight` engram table automatically stays in host RAM/mmap without `-ot`).
- Always run `--fit on` with `--fit-target >= 1280` on Vulkan (`>= 2048` on HIP), maintaining `>= 1,250+ MiB` physical free VRAM for GNOME Wayland at all times.
- Created [scripts/bench_phase0.py](file:///home/nick/Documents/Models/rdna3-qwen4-opt/scripts/bench_phase0.py) enforcing pre-launch idle VRAM `< 2,500 MiB`, single-server process-group teardown, and post-exit VRAM leak checks.
- **Result**: **Zero desktop crashes** across 100+ benchmark and profiling runs.

---

## Phase 0 — Baseline, Hardware Snapshot & Op-Level Profiling
- **Commits**: `6432d6e`, `f3bd5be`, `1e542f9`, `32867c4`, `137b330`
- **Artifacts**: [docs/hardware-snapshot.md](file:///home/nick/Documents/Models/rdna3-qwen4-opt/docs/hardware-snapshot.md), [results/phase0-report.md](file:///home/nick/Documents/Models/rdna3-qwen4-opt/results/phase0-report.md), [results/op_perf_hip.md](file:///home/nick/Documents/Models/rdna3-qwen4-opt/results/op_perf_hip.md), [results/op_perf_vulkan.md](file:///home/nick/Documents/Models/rdna3-qwen4-opt/results/op_perf_vulkan.md), [results/hip_graph_debug.md](file:///home/nick/Documents/Models/rdna3-qwen4-opt/results/hip_graph_debug.md)

### Key Findings
1. **HIP (`ROCm0`) baseline (`64K q8_0`)**: **`59.69 t/s` code / `55.76 t/s` prose**.
2. **Vulkan RADV (`Vulkan0`) baseline (`64K q8_0` / `q4_0`)**: **`73.51 / 76.04 t/s` code, `72.16 / 74.82 t/s` prose** (`+27%–34%` faster than HIP out of the box!).
3. **Why Vulkan beat HIP on `llama.cpp` for Qwen4**:
   - `hipGraph` failed to capture the graph whenever `llama_moe_cache` or host-spilled layers introduced graph splits, leaving HIP paying per-kernel launch overhead (`~1,700` dispatches/token).
   - Vulkan RADV's `mul_mat_vecq` Wave64 integer dot-product shaders + `q4_0` KV Flash Attention outperformed ROCm's `llama.cpp` kernels on `gfx1100`.
4. **Full `GGML_VK_PERF_LOGGER=1` X-ray** ([results/vk_perf_logger.log](file:///home/nick/Documents/Models/rdna3-qwen4-opt/results/vk_perf_logger.log)):
   - Identified **`~1,700+` Vulkan dispatches/token** (`12.48 ms` profiled GPU time) dominated by tiny unfused elementwise/gating/scale ops (`HC_POST_GATE`, `RMS_NORM + SCALE`, `MUL_MAT + SCALE`, separate `Gate`/`Up`/`SwiGLU`, `SIGMOID + MUL + ADD`, `ADD + SOFTPLUS + MUL`, `SILU + Q6_K k=256`).

---

## Phase 1 — Vulkan Graph Fusions & Wave64 Elementwise Tuning (Milestones 1–3)
- **Commits (`rdna3-qwen4-opt` / `llama.cpp`)**:
  - **Milestone 1** (`b1305c8` / `5cb61a79`, [0001-vk-hc-post-short-rmsnorm-scale-mulmat-scale.patch](file:///home/nick/Documents/Models/rdna3-qwen4-opt/patches/0001-vk-hc-post-short-rmsnorm-scale-mulmat-scale.patch)):
    - Fused `HC_POST_GATE_SHORT` (4-stream hyper-connection residual gating), `RMS_NORM_SCALE`, and `MUL_MAT_SCALE`.
    - Eliminated `~300` dispatches/token → `64K q4_0` jumped to **`80.5 t/s`**.
  - **Milestone 2** (`883bb9f` / `93511350`, [0002-vk-fused-gate-up-swiglu.patch](file:///home/nick/Documents/Models/rdna3-qwen4-opt/patches/0002-vk-fused-gate-up-swiglu.patch)):
    - Fused `MUL_MAT_ID_SWIGLU` (MoE routed experts `IQ4_XS`) and `MUL_MAT_SWIGLU` (shared experts `Q8_0`), reading `Q8_1` activations once and fusing SiLU × up in registers.
    - Eliminated `80` dispatches/token → `64K q4_0` reached **`81.4 t/s`**, `64K q8_0` **`77.2 t/s`**.
  - **Milestone 3** (`131a1f1` / `a3609e4f`, [0003-vk-unary-mul-add-rmsnorm-submit-ramp.patch](file:///home/nick/Documents/Models/rdna3-qwen4-opt/patches/0003-vk-unary-mul-add-rmsnorm-submit-ramp.patch)):
    - Protected `UNARY+MUL` pairs during `ggml_vk_graph_optimize` reorder (`-40` dispatches).
    - Fused `SIGMOID_MUL_ADD` (`-40` dispatches) and `ADD_SOFTPLUS_MUL` (`-30` dispatches for Gated DeltaNet gating).
    - Register-cached hybrid Wave64 `RMS_NORM` (`64` threads for `ncols <= 256`, `512` for `> 256`).
    - Adaptive `nodes_per_submit` ramp (`100 → 800`) to cut Vulkan command buffer submit stalls.
    - Reached **`84.75 t/s` code / `81.42 t/s` prose**.

---

## Phase 2 — RDNA3 Micro-Kernel & Short-K Vectorization (Milestone 4)
- **Commits**: `06f78bf`, `7b0cd99`, `3ef0a8f` / `ff6457f4`
- **Patch**: [0004-vk-shortk-vec-q4k-q6k-silu-mm-fast-opt.patch](file:///home/nick/Documents/Models/rdna3-qwen4-opt/patches/0004-vk-shortk-vec-q4k-q6k-silu-mm-fast-opt.patch)
- **Report**: [results/phase1-2-report.md](file:///home/nick/Documents/Models/rdna3-qwen4-opt/results/phase1-2-report.md)

### Changes
- Vectorized `Q4_K` and `Q6_K` `f32_f32` dot products (`dot8_q4_k`, `dot8_q6_k`).
- Built a Wave64 clustered-subgroup `Q6_K` `shortk2` kernel (`k = 256`, 100% lane utilization, zero `Q8_1` quantize overhead) + fused `SILU_MUL_MAT` (`PRE_SILU` on strided `lo` views), cutting `hc_up + SILU` from `673 µs → 373.5 µs/token`.
- Coalesced `Q8_0`/`IQ4_XS` scale loads and eliminated per-node heap allocations inside `ggml_vk_graph_optimize`.
- **Result**: **`90.04 t/s` code / `84.15 t/s` prose** on `64K q4_0` (`+50.8%` over HIP baseline), **`82.04 / 80.83 t/s`** on `128K q4_0`, **`66.47 / 68.79 t/s`** on `256K q8_0`.
- **Verified**: `test-backend-ops test -b Vulkan0` 100% PASS + `temp=0` `EXACT_MATCH: True` (`GGML_VK_DISABLE_FUSION=1` `61.25 t/s` vs fused `82.94 t/s`).

### Dead Ends Tested & Reverted (Documented to Avoid Repeating)
1. Direct-FP32 HIP MMVQ (`mmvq-rdna3-f32.cuh`): ALU-bound on `v_cvt_f32_u32` → `-4.5%` regression.
2. Global `RADV_PERFTEST=cswave32`: `-7.5%` regression (RDNA3 prefers Wave64 for memory-bound GEMV).
3. Naive `ROWS=2/4` on `n=1` dense `mul_mat_vecq` + Wave32 for `k <= 512`: regressed `Q5_K`/`Q6_K`/`Q4_K`.
4. `BLOCK_SIZE=256` on `RMS_NORM` `ncols=2048`: `+136 µs/tok` regression (kept `64` for `<= 256`, `512` for `> 256`).
5. Pure-VALU 16-entry `IQ4_XS` register LUT: `+125 µs/tok` slower than LDS `kvalues_iq4nl[16]`.
6. `q8_1` `shortk4`/`shortk2` with `quantize_q8_1_x4` on `k < 2048`: `+3.5 µs` extra quantize dispatch outweighed wins (direct `f32_f32` `shortk2` won by `-143 µs/tok`, `-300 µs/tok` with `SILU` fused).

---

## Phase 3 — MTP Speculative Decoding & MoE Cache/Fit Overhaul (Milestones 5–6)
- **Commits**: `5b5760d` / `6063853f` & `7497d91a`
- **Patches**: [0005-vk-multi-token-fusions-batched-mul-mat-id.patch](file:///home/nick/Documents/Models/rdna3-qwen4-opt/patches/0005-vk-multi-token-fusions-batched-mul-mat-id.patch), [0006-fit-moe-cache-pin-nextn-skip-partial-moe-async-staging.patch](file:///home/nick/Documents/Models/rdna3-qwen4-opt/patches/0006-fit-moe-cache-pin-nextn-skip-partial-moe-async-staging.patch)
- **Report**: [results/phase3-report.md](file:///home/nick/Documents/Models/rdna3-qwen4-opt/results/phase3-report.md)

### Root Causes Found in Pre-Phase-3 MTP (`28.39 t/s` code / `24.31 t/s` prose)
1. **Multi-token verify pass (`n = 2..4`) turned off all 5 key Phase 1–2 fusions** and dispatched `MUL_MAT_ID` in a CPU `for (expert_i1)` loop (`682.3 µs/layer` GPU time).
2. **`common/fit.cpp` spilled `blk.40` (the MTP draft head running 3×/step!) first**, causing massive PCIe thrashing during drafting.
3. **`common/fit.cpp` converted the boundary spilled layer (`blk.32`) into a partial-MoE `UP`/`GATE` split**, which `llama_moe_cache` refused to cache — running `blk.32.ffn_down_exps` (up to 32 experts/step) uncached on CPU every step!
4. **`src/llama-moe-cache.cpp` allocated `slot_map` in unpinned CPU memory and uploaded unpinned `mmap` weights directly**, triggering `270+` synchronous `ggml_vk_synchronize(ctx)` waits per step in `ggml-vulkan`.

### Fixes & Results
- **Patch `0005`**: Batched single-dispatch `MUL_MAT_ID` (`nei0 * nei1` on `gl_WorkGroupID.y`) + multi-token `n=2..4` `MUL_MAT_ID_SWIGLU`, `MUL_MAT_ID_MUL`, `MUL_MAT_SWIGLU`, `Q6_K` `shortk2` + `SILU_MUL_MAT`, and `MUL_MAT_SCALE` (`-36.0%` GPU verify time: `682.3 → 436.4 µs/layer`).
- **Patch `0006`**: Pinned `blk.40` NextN on GPU in `common/fit.cpp`, skipped uncacheable partial-MoE CPU splits when `--moe-cache-mib > 0`, and allocated `slot_map` + an async staging buffer in pinned `Vulkan_Host` RAM.
- **Launch tuning**: Lean MTP draft context (`--spec-draft-type-k/v q4_0 --spec-draft-n-ubatch 64`, saving `~270 MiB` VRAM), constant verify batch (`--spec-draft-p-min 0.0`, avoiding graph reallocs), `--load-mode none`, `--moe-cache-mib 3072`.
- **Headline Results**:
  - `64K q4_0` MTP2: **`142.48 t/s` code / `108.88 t/s` prose** (`2.39×` vs HIP baseline, `5.0×` vs pre-Phase-3 MTP, `19,120 MiB` VRAM).
  - `64K q4_0` Non-MTP: **`99.42–100.19 t/s`** (`18,922 MiB` VRAM).
  - `128K q4_0` MTP3: **`131.81 t/s` code / `106.57 t/s` prose** (`18,915 MiB` VRAM).
  - `256K q8_0` MTP3: **`113.99 t/s` code / `92.03 t/s` prose** (`19,127 MiB` VRAM).
- **Verified**: `test-backend-ops` **640/640 PASS** (`MUL_MAT`, `MUL_MAT_ID`, `SWIGLU`); 5-way FP16 KV `temp=0` cross-backend parity vs `ROCm0` HIP (100% token match, fused max logprob diff `0.159` < unfused `0.202`).

---

## Phase 4 — Bespoke C++20/HIP RDNA3 Inference Engine (`engine/`)

- **Commits**: `fc43c9a` (Milestone 0), `3d975e8` (Milestone 1), `9f561df` (Milestone 2a), `df7a6ef` (Milestone 2b+3a), `25479b4` (Milestone 3b)
- **Report**: [results/phase4-hip-engine-report.md](file:///home/nick/Documents/Models/rdna3-qwen4-opt/results/phase4-hip-engine-report.md)
- **Source**: [engine/](file:///home/nick/Documents/Models/rdna3-qwen4-opt/engine) (standalone CMake/HIP project, zero `llama.cpp` runtime dependency, reads local multi-shard `UD-IQ4_XS` GGUF directly)

### Roofline Motivation (Comparing Against `satellitedown/qwengine`)
- `Qwen4-35B-A3B UD-IQ4_XS` reads `~3.1 GiB` of active weights/state per single decode token (`3.88 ms` theoretical 800 GB/s GDDR6 floor).
- Even after 6 Vulkan patches, `llama.cpp` still paid generic graph/barrier overhead and `moe_cache` sync splits at `256K` (`113.99 / 92.02 t/s`).
- We built a dedicated **C++20 / HIP (`gfx1100`)** engine from scratch tailored exclusively to `Qwen4-35B-A3B` and the RX 7900 XT (42 WGPs, 80 MiB Infinity Cache, 20 GiB display GPU).

### Milestones Implemented
1. **Milestone 0 (`fc43c9a`) — Core GGUF Loader & `VramGuard`**:
   - Multi-shard GGUF v3 `mmap` parser (`4.99 ms` load, 912 tensors across 2 shards) with `MADV_RANDOM` on shard 2 (`per_layer_token_embd.weight`) to prevent 128 KiB Linux readahead disk thrashing (`3.93 → 74.8 t/s` cold!).
   - Hardware-enforced `VramGuard` reading live `/sys/class/drm/card1/device/mem_info_vram_used`, keeping `>= 1,536–1,792 MiB` physical free VRAM for GNOME Wayland at all times.
2. **Milestone 1 (`3d975e8`) — Wave32 RDNA3 (`__builtin_amdgcn_sudot4`) Quantized Kernels**:
   - `Q8_0` (`622 GB/s`), `Q5_K`, `Q6_K` (`702 GB/s` full 248K head, **`970–1,004 GB/s`** 32K Infinity-Cache draft head), zero-loop `Q6_K shortk256 + PRE_SILU` (`10.4 µs`), `BF16`, warp-parallel Top-8 router (`10.7 µs`), fused MoE `IQ4_XS` Gate+Up+SwiGLU→`Q8_1` (`T=2..4` 256-thread expert deduplication) + `Q4_K` Down+Reduce.
3. **Milestone 2a (`9f561df`) — Exact Qwen4 Sequence Mixers (`kernels_attn_gdn.hip`)**:
   - GDN Conv1D + SiLU + L2-Norm + 128-WG state-in-registers DeltaNet + RMSNorm + `sigmoid(Z)`→`Q8_1` (`cos_y=0.999982`, `cos_S=1.000000`, `31.4 / 47.4 µs`).
   - QSA Lightning Indexer (block-4 k-pool + 16-slot raw ring buffer saving `640 MiB` VRAM at 256K) + TRUE sparse block-gather Flash Attention (`Q4_0`/`Q8_0` KV) up to 256K.
   - Layer-1 PLE N-Gram Engram injection + dilated causal conv (`k=4, d=3`, `cos=1.000000`, `14.2 µs`).
4. **Milestone 2b + 3a (`df7a6ef`) — Full 40-Layer + `blk.40` MTP Engine, LRU MoE Cache, `hipGraph`, & Zero-Replay Rollback**:
   - Auto-sized resident MoE layers (`28/40` @ 64K, `24/40` @ 256K `Q4_0`) + GPU MoE LRU Cache (`1,278–1,500` slots, **`93.5–96.8%` VRAM hit rate**) with overlapped Router→Shared Expert→async `dma_stream_`.
   - Zero-replay O(1) GDN/PLE state snapshots (`~85 µs` D2D restore on MTP rejection vs `14 ms` replay) + `48K` Infinity-Cache draft LM head (`0.67 ms/draft`).
   - `hipGraph` capture for all resident trunk layers (`d_pos0_`) and `blk.40` MTP ping-pong steps.
   - Exact end-to-end token parity verified in `test_parity` (`"The capital of France is"` → `" Paris"`, 100% identical 64-token greedy output `T=1` vs `MTP-3`).
5. **Milestone 3b (`25479b4`) — Final RDNA3 Optimization Wave**:
   - **16-lanes/superblock `Q5_K` LDS GEMV & zero-loop `Q4_K` `K=512` MoE Down** (2 superblocks/step, `uint2` 64-bit loads, chained `2× sdot4`, branchless `unpack_k4_scales_pair`, `#pragma unroll 1`): cut `Q5_K T=4` from `90 → 57.7 µs` (`1.74 TMAC/s`!) and `MoE DEDUP T=4` from `81.7 → 74.9 µs`.
   - **Fused `Q8_0` Shared-Expert SwiGLU→`BlockQ8_1`** (eliminates 40 quantize launches/step).
   - **Exact 2-Pass FP16 64-WG Radix Top-512 + Single-Pass Emit** for 256K Lightning Indexer (`173.6 → 115.0 µs` at 250K context).
   - **Cached-layer `hipGraph` capture** (`pre-router` + `shexp` + `post-MoE`) + **zero-barrier cache-hit fast path** (skips `dma_stream_`/`ev_dma_` on zero-miss layers, `+12 t/s`!).

### Final Phase 4 Headline Results (Zero Crashes, `1.5–1.8 GiB` Free VRAM)
- **`64K Q4_0` `MTP-2`**: **`152.70–154.59 t/s` code / `141.98 t/s` prose** (`T=1`: **`95.4–96.3 t/s`**) — beats patched `llama.cpp` Vulkan by **`+8.5%` code / `+30.4%` prose** (`2.59×` over stock HIP!).
- **`256K Q4_0` `MTP-2` (`synth_ctx=0`)**: **`144.50 t/s` code / `136.39 t/s` prose** (`T=1`: **`92.4–94.1 t/s`**) — beats patched `llama.cpp` Vulkan 256K by **`+26.8%` code / `+48.2%` prose**!
- **`256K Q4_0` `MTP-2` (`synth_ctx=250,000` FULL 250K Populated KV!)**: **`116.66 t/s` code / `112.84 t/s` ChatML / `95.13 t/s` prose** (`T=1`: `75.7–77.3 t/s`), with full 62.5K-block indexing + 2,048-token sparse attention adding only `+3.1 ms/verify`.
- **`256K Q8_0` `MTP-2`**: **`127.45 / 102.17 t/s`** (`synth_ctx=0`) and **`106.17 / 99.26 t/s`** (`synth_ctx=250,000` FULL 250K!).

### Milestone 4 — Production OpenAI HTTP/SSE Server (`qwen4_hip_server`)
- Built a standalone zero-external-dependency OpenAI-compatible HTTP/SSE server (`engine/apps/qwen4_hip_server.cpp`) with:
  - **Exact GGUF BPE Tokenizer** (`engine/src/tokenizer.cpp`): 100% token-ID match vs `llama-tokenize` on ChatML, Python, contractions, digits, emojis, and CJK (`51 ms` load time) + streaming UTF-8 byte buffer (`Utf8StreamBuffer`).
  - **Lossless Greedy & Stochastic MTP Rejection Sampling** (`launch_logit_candidates_f32` + Leviathan rejection sampling in `Qwen4Engine::generate_stream`) supporting `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `repeat_penalty`, stop-string holdback, and multi-turn prefix KV reuse.
  - **Full OpenAI API**: `/v1/chat/completions` (streaming SSE & sync, splitting `<think>...</think>` into `reasoning_content` + `content`), `/v1/completions`, `/v1/models`, `/health`, `/metrics`, `/tokenize`, `/detokenize`.
  - **Live Verified**: `145.3 t/s` greedy code, `104.1 t/s` streaming SSE stochastic Thinking Mode (`temp=1.0, top_p=0.95, top_k=20`), `0` leaked VRAM (`850 MiB` idle on exit).
  - **Root Launchers Updated**: `qwen4-35b-a3b.sh` (64K) and `qwen4-35b-a3b-256k.sh` (256K) launch `qwen4_hip_server` directly; `qwen4-35b-a3b-llamacpp.sh` and `qwen4-35b-a3b-llamacpp-256k.sh` launch the 6-patch Vulkan `llama-server` (with BF16 vision `--mmproj`).
- **Milestone 5 — Hardware RDNA3 WMMA Batched Prefill (`pp` / TTFT `~10–11×` Speedup)**:
  - **Root causes of slow `~130 t/s` prefill**: `prefill_range()` chunked at `T=4` (re-reading all weights every 4 tokens), warmed `blk.40` MTP `T=1` with a `hipStreamSynchronize` on every single prompt token, and ran non-resident MoE layers through synchronous per-chunk router D2H + LRU cache evictions.
  - **Implemented**:
    1. **Hardware RDNA3 FP16 WMMA (`__builtin_amdgcn_wmma_f32_16x16x16_f16_w32`) `64×64×32` GEMM kernels** (`Q8_0`, `Q5_K`, `Q6_K`, `Q6_K shortk256+SiLU`, `BF16`, `Q8_0 SwiGLU→Q8_1`) with bank-free 40-half-strided LDS tiles (`Q5_K T=64`: `484 → 171 µs`, `Q6_K shortk256 T=64`: `153 → 30 µs`, `Q8_0 T=64`: `233 → 137 µs`).
    2. **GPU Expert-Grouped MoE Prefill** (`kernel_moe_group_experts` + **WMMA `32×16×32` `IQ4_XS` Gate+Up+SwiGLU→`Q8_1`** reading each active expert once per 16 tokens + expert-grouped `Q4_K` Down `atomicAdd`).
    3. **2-Layer Double-Buffered Whole-Layer PCIe DMA Streaming** for non-resident MoE layers (`T >= 64`, reusing `moe_cache_` slots `0..511` on `dma_stream_` overlapped with `blk.0..n_res-1` and `il-1`, zero router D2H, while keeping `T < 64` on the hot LRU cache path).
    4. **Single-Pass Batched `blk.40` MTP Prefill** (`prefill_mtp_chunk` running all `M` `(h_{p-1}, x_p)` pairs in one shot) + zero-VRAM-overhead `kPrefillT = 512` scratch pool aliasing (`d_pool_a_`/`d_pool_b_`) + `kIdxBatch = 64` QSA indexer sub-chunking + `logits_last_only` LM head.
  - **Measured Prefill Results (`VramGuard` `1,775+ MiB` free, `28/40` resident @ 64K, `24/40` @ 256K)**:
    - **64K `Q4_0`**: **`1,412.9 t/s`** (`512` tok, `362 ms`), **`1,382.9 t/s`** (`1,024` tok, `740 ms`), **`1,299.9 t/s`** (`4,096` tok, `3.15 s`) — **`10.0–10.9×`** faster than `~130 t/s`!
    - **256K `Q4_0`**: **`1,285.2 t/s`** (`512` tok, `398 ms`), **`1,267.7 t/s`** (`1,024` tok, `808 ms`), **`1,204.9 t/s`** (`4,096` tok, `3.40 s`).
    - **Live HTTP E2E (`qwen4_hip_server`, 1,170-tok coding + tool prompt)**: **`1,010.5 t/s` cold `pp`** (`1.16 s` TTFT) with valid OpenAI `tool_calls` output and `0` leaked VRAM (`850.7 MiB` idle).
- **Milestone 6 — Wave 1 Populated-256K & Decode Optimization Suite (`9bf4bc9`..`c47730f`, `+30.0 t/s` @ 250K!)**:
  1. **Wave 1.1 (`9bf4bc9`) — Contiguous 1-DMA Expert Slabs + Zero-Syscall Coherent Atomic Router Poll**: Packed each spilled expert (`gate+up+down`) into a single `1.625 MiB` slab (`1` `hipMemcpyAsync` per miss, `1` `416 MiB` bulk DMA per prefill layer) and replaced `D2H` + `hipEventSynchronize` with direct coherent host writes + `__threadfence_system()` + release atomic spin (`~1–2 µs`) + zero-copy `h_exp_ptrs_coh_` pointer table (`0` HIP calls on zero-miss layers; `-0.5–0.6 ms/verify`).
  2. **Wave 1.2 (`faddb4a`) — GQA-8:1 Shared-KV + `sdot4`/`half2` + 32-Way Split-K Sparse Flash Attention**: 8 waves/WG share 1 KV load in `2.7 KiB` LDS across all 8 query heads with `sdot4` K-dots & `half2` V accumulation; cut 250K Sparse FA **`195.8 → 69.8 µs` (`2.81×` faster!)**, lifting 250K populated `MTP-2` `118.5 → 131.2 t/s` (`-2.16 ms/verify`).
  3. **Wave 1.3 (`2d82b49`) — INT8 `int4` 8-Lanes/Block `sdot4` 256K Indexer + Fused Pass-0 Radix + Principled Cache Sizing**: Quantized `k_pooled` FP16→INT8 (`-86.6 MiB` VRAM), processed 4 blocks/wave via 512B coalesced `global_load_dwordx4` (3 shuffles) with fused pass-0 radix histogram, merged `topk_init` into `q_prep_int8`, and parallelized `scan_pass` to Wave32; cut 250K Indexer **`120.1 → 58.4 µs` (`2.06×` faster!)**, lifting 250K populated `MTP-2` to `141.9 t/s`.
  4. **Wave 1.4 (`c47730f`) — LDS `Q8_0` (`R=2`) + LDS Fused-Argmax `Q6_K` LM Head (`R=1/R=4`) + Smart `64K` Exact-`Q6_K` Draft Vocab**: Bank-free LDS `Q8_0` cut `T=4` `44.3 → 38.3 µs`; LDS `Q6_K` hit **`735.3 GB/s`** (`567.4 µs` @ `T=1`) and `0.67 ms` @ `T=3` with zero `3 MiB` `d_logits_` write/read; smart `64K` exact-`Q6_K` draft vocab includes all `276` special tokens (`<|im_end|>`, `<think>`, `</think>`, `<tool_call>`) + top 65K code/English tokens with zero quantization error.
  - **Post-Wave 1 Measured Results (`VramGuard` `1,771–1,787 MiB` free)**:
    - **`64K Q4_0` `MTP-2`**: **`159.19 t/s`** code / **`146.61 t/s`** prose / **`136.33 t/s`** ChatML (`T=1`: `94.3–98.7 t/s`), `pp=512` **`1,407.3 t/s`**.
    - **`256K Q4_0` Empty `MTP-2`**: **`154.34 t/s`** code / **`147.12 t/s`** ChatML / **`134.19 t/s`** prose (`T=1`: `93.9–95.4 t/s`), `pp=512` **`1,283.2 t/s`**.
    - **`256K Q4_0` FULL 250K Populated `MTP-2`**: **`144.48 t/s`** code (**`+30.0 t/s` / `+26.2%`**!) / **`133.63 t/s`** ChatML / **`109.98 t/s`** prose (`T=1`: **`89.6–92.7 t/s`**) — populated-vs-empty penalty cut to just **`6.4%`**!
    - **Live HTTP E2E (`qwen4_hip_server`)**: Stochastic `temp=0.6`, SSE streaming Thinking Mode (`150.2 t/s`), and OpenAI `tool_calls` all verified; `844 MiB` VRAM idle on exit (`0` stray processes).
- **Next Roadmap (Wave 3)**: See [docs/TODO-150tps-256k.md](file:///home/nick/Documents/Models/rdna3-qwen4-opt/docs/TODO-150tps-256k.md) for Wave 3 options (`IQ3_XXS`/`UD-Q3_K_XL` 40/40 resident or multi-token DFlash2/Eagle-3 drafter for `250–350+ t/s`).
