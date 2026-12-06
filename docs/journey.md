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

## Stage 4 (Next) — Bespoke C++20/HIP RDNA3 Engine (`engine/`)

### Roofline Motivation (Comparing Against `satellitedown/qwengine`)
- `Qwen4-35B-A3B UD-IQ4_XS` reads `~3.16 GB` of active weights per single decode token.
- At `100 t/s` non-MTP (`10.0 ms/tok`), `llama.cpp` Vulkan is utilizing **`~40%` (`~316 GB/s`)** of the RX 7900 XT's `800 GB/s` GDDR6 bandwidth: `~5.3 ms` is actual VRAM streaming and `~4.7 ms` is remaining per-op dispatch/barrier overhead + `moe_cache` sync splits.
- A dedicated **C++20 / HIP (`gfx1100`, ROCm 7.1)** engine specifically for `Qwen4-35B-A3B` removes `llama.cpp`'s generic graph overhead via:
  1. **Direct multi-shard GGUF v3 loading** (reuses local `UD-IQ4_XS` shards — no 46 GB re-download).
  2. **Pre-recorded `hipGraph` decode & verify replay** (near-zero launch overhead across all 40 layers).
  3. **Mega-fused RDNA3 Wave32/Wave64 HIP kernels** (`v_dot4_i32_i8` / `v_dot2_f32_f16`, fused RMSNorm+Q8_1, fused Gate+Up+SwiGLU, fused GDN recurrent step, fused QSA + Lightning Indexer).
  4. **`T=1..8` expert-deduplicated MoE verify kernel** + **80 MiB Infinity-Cache-resident 32K draft LM head** (cuts draft LM head read from `418 MB` → `~55 MB`).
  5. **Overlapped async pinned `hipHostMalloc` MoE cache** for `64K` and `256K` context within the safe `18.3 GiB` display-GPU VRAM budget.
- **Target**: Sustained **`150–200+ t/s` at `256K` context** and **`220–320+ t/s` at `64K` context** (with DFlash2 extensibility toward `~400+ t/s`).
