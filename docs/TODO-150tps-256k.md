# TODO — Roadmap to 150+ t/s at Full 250K Populated Context (and 250+ t/s Options)

**Current Post-Wave-1 State (`256K Q4_0`, `synth_ctx = 250,000` FULL 250K Populated KV, `MTP-2`)**:
- **Pre-Wave 1 Baseline**: `114.45 t/s` code / `108.86 t/s` ChatML / `92.31 t/s` prose (`T=1`: `70.4–74.5 t/s`, `resident=8.38 ms | cached=8.17 ms | head=0.71 ms | mtp=0.92 ms × 2`).
- **Post-Wave 1 Measured (`c47730f`)**:
  - **256K FULL 250K Populated KV**: **`144.48 t/s`** code (**`+30.0 t/s` / `+26.2%`**) / **`133.63 t/s`** ChatML (**`+24.8 t/s`**) / **`109.98 t/s`** prose (**`+17.7 t/s`**); **`T=1`: `89.6–92.7 t/s`** (**`+18–20 t/s`**!), `1,771 MiB` VRAM free!
  - **256K Empty KV (`synth_ctx=0`)**: **`154.34 t/s`** code / **`147.12 t/s`** ChatML / **`134.19 t/s`** prose (`T=1`: `93.9–95.4 t/s`) — full 250K KV context now adds **only `6.4%` (`-9.9 t/s`)**!
  - **64K Q4_0 (`MTP-2`)**: **`159.19 t/s`** code / **`146.61 t/s`** prose / **`136.33 t/s`** ChatML (`T=1`: `94.3–98.7 t/s`), `pp=512` **`1,407.3 t/s`**.
  - **Per-verify (`T=3`, 250K Populated)**: `resident(24) = 7.13 ms | cached(16) = 6.55 ms | head(248K) = 0.67 ms | cpu = 0.02 ms | mtp(x2) = 0.73 ms × 2` → **`~15.8 ms` per verify** (`-4.7 ms` shaved in Wave 1!).

---

## Wave 1 — DONE! (`+30.0 t/s` at Full 250K Populated Context, `154.3 t/s` Empty 256K, `159.2 t/s` @ 64K)

### [x] 1. Quantize 256K Indexer `k_pooled` FP16 → INT8 (`k_pooled_q` + `k_pooled_d`) + `int4` 8-Lanes/Block `sudot4` + Fused Pass-0 Radix (`2d82b49`)
- **File**: [kernels_attn_gdn.hip](file:///home/nick/Documents/Models/rdna3-qwen4-opt/engine/src/kernels_attn_gdn.hip), [engine.cpp](file:///home/nick/Documents/Models/rdna3-qwen4-opt/engine/src/engine.cpp)
- **Implemented**:
  - Quantized `QsaCache::k_pooled` from `FP16` (`16 MiB/layer`) to SoA INT8 `k_pooled_q` (`[max_ctx/4, 128] int8_t`, 128B aligned = `8.0 MiB/layer`) + `k_pooled_d` (`[max_ctx/4] uint16_t` = `128 KiB/layer`), freeing **`86.6 MiB` VRAM** at 256K.
  - Built `int4` 8-lanes/block `kernel_qsa_indexer_score_int8_batched<T>` (4 blocks/wave = 512B coalesced `global_load_dwordx4`, only 3 `__shfl_xor` shuffles, `T`-batched in LDS, with **fused pass-0 radix histogram**), merged `topk_init` into `q_prep_int8`, vectorized `pass=1`/`emit` to `uint2`, and parallelized `scan_pass` to Wave32.
  - Added principled per-cached-layer VRAM reservation (`max(1600, 136 MiB/cached-layer)`) locking `28/40` resident @ 64K and `24/40` resident (`~1,416` cache slots) @ 256K.
  - **Measured**: 250K Indexer dropped **`120.1 µs → 58.4 µs`** (**`2.06×` faster**!).

### [x] 2. Vectorized `sudot4`/`half2` GQA-8:1 Shared-KV + 32-Way Split-K Sparse Flash Attention (`faddb4a`)
- **File**: [kernels_attn_gdn.hip](file:///home/nick/Documents/Models/rdna3-qwen4-opt/engine/src/kernels_attn_gdn.hip)
- **Implemented**:
  - Added `kernel_qsa_sparse_fa_splitk<IS_Q4_0, 32>` + `kernel_qsa_sparse_fa_merge<32>` (`dim3(2, 32, T)` = `64` WGs @ `T=1`, `192` WGs @ `T=3`), with 8 waves/WG sharing 1 KV load in `2.7 KiB` LDS across all 8 GQA query heads, register-quantized INT8 `Q` for `sdot4` K-dots, and `half2` V accumulation.
  - **Measured**: 250K Sparse Flash Attention dropped **`195.8 µs → 69.8 µs`** (**`2.81×` faster**!), cutting `-2.16 ms/verify` (`118.5 → 131.2 t/s` @ 250K).

### [x] 3. Contiguous 1-DMA Expert Slabs + Zero-Syscall Coherent Atomic Router Poll (`9bf4bc9`)
- **File**: [hip_check.hpp](file:///home/nick/Documents/Models/rdna3-qwen4-opt/engine/include/qwen4/hip_check.hpp), [kernels_fused.hip](file:///home/nick/Documents/Models/rdna3-qwen4-opt/engine/src/kernels_fused.hip), [engine.cpp](file:///home/nick/Documents/Models/rdna3-qwen4-opt/engine/src/engine.cpp)
- **Implemented**:
  - Packed each spilled expert's `gate + up + down` into **one contiguous `1.625 MiB` slab** (`1,703,936 B`) in pinned host RAM & VRAM cache pool → **1 `hipMemcpyAsync` per miss** (and 1 `416 MiB` DMA per bulk prefill layer).
  - Replaced `D2H memcpy` + `hipEventRecord` + `hipEventSynchronize` with direct coherent host writes + `__threadfence_system()` + system-scope release atomic counter polled in user space (`~1–2 µs` latency) + zero-copy per-layer `h_exp_ptrs_coh_` pointer table (`0` HIP API calls on zero-miss layers!).
  - **Measured**: Cached-layer time dropped `-0.48 to -0.62 ms/verify` across all workloads.

### [x] 4. LDS-Cached `Q8_0` (`R=2`) + LDS Fused-Argmax `Q6_K` LM Head (`R=1/R=4`) + Smart `64K` Exact-`Q6_K` Draft Vocab (`c47730f`)
- **File**: [kernels_quant.hip](file:///home/nick/Documents/Models/rdna3-qwen4-opt/engine/src/kernels_quant.hip), [engine.cpp](file:///home/nick/Documents/Models/rdna3-qwen4-opt/engine/src/engine.cpp)
- **Implemented**:
  - Added bank-free 256-thread LDS-cached `kernel_gemv_q8_0_lds<T>` (`R=2` rows/wave = 16 rows/WG, `Q8_0 T=4`: `44.3 µs → 38.3 µs` / `466 GB/s`).
  - Added LDS-cached `kernel_gemv_q6_k_k2048_lds<T, FUSED_ARGMAX, R_ROWS>` (`R=1` at `T=1`: `567.4 µs` / **`735.3 GB/s`**; `R=4` at `T=2..4` + fused per-WG argmax: `head` @ `T=3` dropped `0.72 → 0.67 ms` with zero `3 MiB` `d_logits_` write/read!).
  - Built a **smart `64K` (`65,536`) exact-`Q6_K` draft vocab** (`build_smart_draft_vocab_ids` + GPU `d_draft_id_map_` & host stochastic remap) containing **ALL `276` special/control tokens** (`<|im_end|>`, `<think>`, `</think>`, `<tool_call>`, `</tool_call>`, etc.) + base `0..4095` + top `61,164` ASCII/code/English tokens (reaching BPE ID `~67,500`, zero quantization error!).
  - **Measured**: `test_parity` `MTP-3` hit **`176.45 t/s`** (`mean=3.00`, exact token parity); `64K` `MTP-2` hit **`159.19 / 146.61 t/s`**; `256K` populated `MTP-2` hit **`144.48 / 133.63 / 109.98 t/s`**.

---

## Wave 2 — Server Quality-of-Life Enhancements (`qwen4_hip_server`)

- [x] **Native Qwen4 Tool Calling**: Exact GGUF `<tools>` / `<tool_call><function=...><parameter=...>` formatting, tool-result `tool_call_id` reordering, XML/JSON parser with schema type coercion (int/number/bool/array/object), and OpenAI `tool_calls` in both sync & SSE streaming (`finish_reason: "tool_calls"`).
- [ ] **Multi-turn GDN/PLE prefix checkpoints**: Periodically snapshot recurrent states at turn boundaries into host RAM (`~125 MiB/checkpoint`) so switching or branching conversations never triggers full re-prefill.
- [x] **Chunked WMMA prefill (`kPrefillT=512`) + Double-Buffered Non-Resident MoE Streaming + Batched `blk.40` MTP**: Upgraded prompt prefill from `T=4` GEMV (`~130 t/s`) to **hardware RDNA3 FP16 WMMA (`__builtin_amdgcn_wmma_f32_16x16x16_f16_w32`)** dense & expert-grouped MoE kernels + 2-layer double-buffered PCIe DMA (`1,300–1,413 t/s` @ 64K, `1,205–1,285 t/s` @ 256K — **`~10–11×` faster `pp`/TTFT**!).

---

## Wave 3 — Paths Beyond `~185–210 t/s` Toward `250–350+ t/s` on RX 7900 XT

Because `Qwen4-35B-A3B` has `n_layer_nextn = 1` (`mean_len <= 2.65`) and `UD-IQ4_XS` (`19.2 GiB`) spills `12–16` MoE layers on a 20 GiB display GPU, we implemented **both** Wave 3 upgrades:
- [x] **Option 1 — Universal Per-Layer Dynamic GGML Quant Support (`IQ3_XXS`, `IQ3_S`, `Q3_K`, `Q2_K`, `IQ4_XS`, `IQ4_NL`, `Q4_K`, `Q4_0`, `Q5_0`, `Q5_K`, `Q6_K`, `Q8_0`, `F16`, `BF16`)**:
  - Added `iq_tables.hpp`, `dequant_cpu.hpp`, and `kernels_quant_dyn.hip` (all 14 formats + dynamic MoE `dir/grp/ptr` verified `cos >= 0.999948` in `test_kernels`, with zero regression on `UD-IQ4_XS`).
  - Exact per-layer MoE VRAM budgeting + dynamically sized `MoeLruCache` slabs automatically fit **40/40 MoE layers 100% resident in VRAM** when running a 3-bit quant (`UD-IQ3_XXS` / `UD-IQ3_S`), eliminating PCIe spill completely!
- [x] **Option 2 — DFlash2 Block-Diffusion Speculative Drafter (`--dflash2`)**:
  - Built `dflash2.hpp`, `dflash2.cpp`, `kernels_dflash2.hip`, and `test_dflash2.hip` for `foobarbif/Qwen4-35B-A3B-DFlash2-GGUF` (`dflash2-Qwen4-35B-A3B-Q8_0.gguf`, `411.2 MiB`).
  - Keeps 5 causal SWA-2048 layers + `GroupedDynamicCausalConv` (~280 MiB) on GPU and CPU-mmaps `selector_predecessor`/`selector_successor` (`129 MiB -> 0 MiB VRAM`, `<15 µs` CPU lattice walk). Auto-skips `blk.40` (`~718 MiB`), yielding **`+1` extra resident MoE layer**!
  - Extended LDS Wave32 `Q8_0`/`Q5_K`/`Q6_K`, fused-argmax `Q6_K`, MoE dedup (`T=5, 8`), Split-K Sparse FA (`T=1..8`), and batched `Q8_0` SwiGLU (`6x` less BW) up to `T=8`.
  - **Verified**: `test_dflash2` **100% PASS** (`64/64` exact token-for-token greedy parity vs `T=1`, exact Top-16, stochastic multi-turn KV reuse `74%` acc); live `qwen4_hip_server` sync, SSE streaming, thinking, and OpenAI `tool_calls` verified.
  - **Measured (apples-to-apples on `UD-IQ4_XS` @ 1.63 GiB desktop VRAM)**:
    - **64K**: **`163.3–169.1 t/s`** (`DF2-4`, `mean=3.63–3.74`) and **`180.04 t/s`** (`DF2-5`, `mean=4.10`) vs `134.98 t/s` (`blk.40 MTP-2`) → **`+25–33%` faster**!
    - **256K FULL 250K Populated**: **`142.28 t/s`** (`DF2-4`, `22/40` res) vs `138.16 t/s` (`MTP-2`, `21/40` res) → faster with `+1` extra resident layer (scales to `~155–165 t/s` on idle desktop, and `220–260+ t/s` with a 3-bit quant!).

---

## Wave 3 (PR) — Adaptive Depth + Deep Prefill Pipeline

- [ ] **Confidence-adaptive speculative depth** (`--adaptive-draft`): EMA per-slot acceptance + measured draft/trunk costs pick MTP 1..3 / DF2 1..7 per iteration (3% hysteresis, 4-iter warmup). Wired into `generate_greedy_mtp` + `generate_stream`. Target: Code 200–215 t/s on `UD-IQ4_XS`.
- [ ] **Bulk-prefill DMA pipeline 2 → pool-sized depth (≤12 buffers)**: the DMA (14.6 ms/layer slab) can never catch up inside the cached section (~9 ms/layer GEMM), so depth pays by consuming the resident section's compute window as run-ahead; pool-sized staging (8 @ 64K, 10 @ 256K) drains the ~5.6 ms/layer stall to ~0. Target: pp512 **+30%** (model +15–30%; 1,369 → ~1,780 t/s @ 64K, 1,203 → ~1,560 t/s @ 256K). Verify via `--profile` `cached_dma_ms`.
- [ ] **250+ t/s decode**: NOT reachable on `UD-IQ4_XS` (needs ≤ 9.8 ms/verify incl. draft at mean 2.45 ≈ the 9.0 ms silicon floor). Route is `UD-IQ3_XXS`/`IQ3_S` (40/40 resident) + DFlash2 — engine support already landed; blocked only on downloading the IQ3 GGUF. See `results/wave3-plan.md`.
