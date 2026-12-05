# Phase 1 & 2 Report — RDNA3 (`gfx1100`, RX 7900 XT) Vulkan Optimization for `Qwen4-35B-A3B` (`UD-IQ4_XS`)

- **Date**: 2026-12-04
- **Hardware**: AMD Radeon RX 7900 XT (`gfx1100`, 20,464 MiB GDDR6, 800 GB/s peak, Wave64 RADV, display on `card1-DP-3` holding ~840 MiB GNOME VRAM) + Ryzen 7 9700X + 60 GiB DDR5
- **Model**: `Qwen4-35B-A3B-UD-IQ4_XS` (`22.5 GiB` disk; ~2.47 GB active weights read per token)
- **Branches & Traceability**:
  - `llama.cpp` branch `rdna3-qwen4-opt`: `e339c7d3` → **`ff6457f4`** (4 clean, verified commits)
  - `rdna3-qwen4-opt` branch `main`: mirrored patches in `patches/0001-*.patch` through `patches/0004-*.patch`
- **Desktop Safety**: **Zero crashes**, zero OOMs, strict `--fit on --fit-target >= 1280` VRAM guardrails enforced on every run (peak VRAM `<= 19,207 / 20,464 MiB`, idle VRAM `836 MiB`).

---

## 1. Executive Summary — Milestone Progression (`n=1` Decode, No MTP)

| Stage | Commit (`llama.cpp`) | Config (`64K`, `mc=1024`) | Code (t/s) | Prose (t/s) | `t0_code` (det.) | vs HIP Baseline |
|---|---|---|---:|---:|---:|---:|
| Phase 0 HIP baseline | `e339c7d3` | `ROCm0`, `64K q8_0` | `59.69` | `55.76` | — | `1.00×` |
| Phase 0 Vulkan baseline | `e339c7d3` | `Vulkan0`, `64K q8_0` | `73.51` | `72.16` | — | `+23.2% / +29.4%` |
| Phase 0 Vulkan baseline | `e339c7d3` | `Vulkan0`, `64K q4_0` | `76.04` | `74.82` | — | `+27.4% / +34.2%` |
| **Phase 1 — M1** (`HC_POST_GATE_SHORT`, `RMS_NORM_SCALE`, `MUL_MAT_SCALE`) | `5cb61a79` | `Vulkan0`, `64K q4_0` | `80.51` | `76.09` | — | `+34.9% / +36.5%` |
| **Phase 1 — M2** (`MUL_MAT_ID_SWIGLU` + `MUL_MAT_SWIGLU`) | `93511350` | `Vulkan0`, `64K q4_0` | `81.37` | `78.34` | `80.11` | `+36.3% / +40.5%` |
| **Phase 1 — M3** (`SIGMOID_MUL` fix, `SIGMOID_MUL_ADD`, `ADD_SOFTPLUS_MUL`, Wave64 `RMS_NORM`, submit ramp) | `a3609e4f` | `Vulkan0`, `64K q4_0` | `84.75` | `81.42` | `84.74` | `+42.0% / +46.0%` |
| **Phase 2 — M4** (Wave64 `shortk2` `Q6_K+SILU`, vec `Q4_K`/`Q6_K`, coalesced `Q8_0`/`IQ4_XS`, zero-alloc `graph_optimize`) | **`ff6457f4`** | `Vulkan0`, `64K q4_0` | `84.40` | **`85.60`** | **`89.82`** | `+41.4% / +53.5%` |
| **Phase 2 — M4** (`mc=1536`) | **`ff6457f4`** | `Vulkan0`, `64K q4_0` | **`90.04`** | `84.15` | — | **`+50.8% / +50.9%`** |

> **Per-token GPU dispatch & timing impact (`GGML_VK_PERF_LOGGER=1`)**:
> - Eliminated **~490+ GPU kernel dispatches/token**: `-160` `HC_POST_GATE_SHORT`, `-60` `RMS_NORM_SCALE`, `-80` `MUL_MAT_SCALE`, `-80` `SWIGLU` (MoE + shared experts), `-40` `SIGMOID_MUL` (GDN + full-attn gate), `-40` `SIGMOID_MUL_ADD` (shared-expert residual), `-30` `ADD_SOFTPLUS_MUL` (GDN gate), `-80` `SILU_MUL_MAT` (`hc_up`).
> - Total profiled GPU time per token fell from **`12,484.5 µs` (M2)** → **`10,075.1 µs` (M4)** (`-2.41 ms/tok` under profiler timestamps; ~`8.8 ms` unprofiled GPU time).

---

## 2. Final Benchmark Matrix (`ff6457f4`, `Vulkan0` RX 7900 XT)

All measurements from [`results/phase1_2_final.jsonl`](phase1_2_final.jsonl) (`gen=256`, `b=2048`, `ub=512`, `-fa on`, `--fit on`):

| Profile | Context | KV Cache | `--moe-cache-mib` | Spilled MoE Blocks | Peak VRAM (MiB) | Code Decode (t/s) | Prose Decode (t/s) | `t0_code` (t/s) | Prefill (t/s) |
|---|---:|---|---:|---|---:|---:|---:|---:|---:|
| **`64K q4_0` (`mc=1536`)** | 65,536 | `q4_0/q4_0` | 1536 | 7 `[33..39]` | 19,207 | **90.04** | **84.15** | — | 161.9 / 146.5 |
| **`64K q4_0` (`mc=1024`)** | 65,536 | `q4_0/q4_0` | 1024 | 6 `[34..39]` | 19,178 | **84.40** | **85.60** | **89.82** | 166.7 / 152.0 |
| **`64K q8_0` (`mc=1024`)** | 65,536 | `q8_0/q8_0` | 1024 | 7 `[33..39]` | 19,107 | **82.95** | **79.22** | — | 151.6 / 165.9 |
| **`128K q4_0` (`mc=1024`)** | 131,072 | `q4_0/q4_0` | 1024 | 7 `[33..39]` | 19,099 | **82.04** | **80.83** | — | 117.9 / 117.4 |
| **`256K q8_0` (`mc=2048`)** | 262,144 | `q8_0/q8_0` | 2048 | 16 `[24..39]` | 19,171 | **66.47** | **68.79** | — | 88.4 / 83.3 |
| `64K q4_0` + MTP (`n=3`, `fit=2048`) | 65,536 | `q4_0/q4_0` | 1024 | ~10+ (spilled) | 18,539 | 24.13 *(draft 133/362)* | 23.38 *(draft 122/396)* | — | 97.3 / 84.0 |

---

## 3. Summary of Committed Optimizations & Verification

### Patch 1 — [`0001-vk-hc-post-short-rmsnorm-scale-mulmat-scale.patch`](../patches/0001-vk-hc-post-short-rmsnorm-scale-mulmat-scale.patch) (`5cb61a79`)
- **`HC_POST_GATE_SHORT`**: Fused `{ UNARY(SIGMOID), SCALE, DSV4_HC_POST }` (`scale_in = 1.0f`), fixing why upstream `HC_POST_GATE` never fired on `qwen4exp`'s merged `w_down_inject` (`8.77 → 2.89 µs`, `-160` dispatches/tok).
- **`RMS_NORM_SCALE`**: Fused `{ RMS_NORM, SCALE }` via `p.param2` in `rms_norm.comp` (`-60` dispatches/tok in `build_gdn_l2_norm`).
- **`MUL_MAT_SCALE`**: Fused `{ MUL_MAT, SCALE }` via `MAT_VEC_FUSION_FLAGS_SCALE_CONST` (`-80` dispatches/tok in `hc_down_inject`).

### Patch 2 — [`0002-vk-fused-gate-up-swiglu.patch`](../patches/0002-vk-fused-gate-up-swiglu.patch) (`93511350`)
- **`MUL_MAT_ID_SWIGLU` & `MUL_MAT_SWIGLU`**: Dedicated `FUSED_SWIGLU` variants of `mul_mat_vecq.comp` (`q4_0`, `q8_0`, `q4_k`, `iq4_xs`) binding `gate` weights to `binding = 3`, loading `q8_1` activations once for both `up` and `gate`, and computing `up * silu(gate)` in `reduce_result_swiglu`.
- Added interior-node protection in `ggml_vk_graph_optimize` (`match_pattern(j) || match_pattern(j - 1)`) so lookahead never separates `up`/`gate` before `GLU`.
- Eliminated **100% of standalone `GLU` ops** (`40` routed MoE + `40` shared experts).

### Patch 3 — [`0003-vk-unary-mul-add-rmsnorm-submit-ramp.patch`](../patches/0003-vk-unary-mul-add-rmsnorm-submit-ramp.patch) (`a3609e4f`)
- **Reorder protection for `UNARY+MUL`**: Prevented `ggml_vk_graph_optimize` from pulling `SIGMOID` away from `MUL`, fusing `30×` GDN `norm_gated` + `10×` full-attn output gates (`-40` dispatches/tok).
- **`SIGMOID_MUL_ADD` & `ADD_SOFTPLUS_MUL`**: Extended `unary.comp` (`binding = 3` `C`) to fuse all `40×` shared-expert `moe_out + ffn_shexp * sigmoid(shared_gate)` (`-40` `ADD`s) and all `30×` GDN `softplus(alpha + ssm_dt) * ssm_a` (`-30` `ADD`s).
- **Register-cached hybrid Wave64 `RMS_NORM`**: Eliminated first-iter `barrier()` and second global load (`x_cache[8]`) + added barrier-free single-Wave64 (`BLOCK_SIZE = 64`) tier for `ncols <= 256` while preserving `BLOCK_SIZE = 512` for `ncols > 256`.
- **Adaptive `nodes_per_submit` ramp**: Ramps `100 → 200 → 400 → 800` alongside `flops_per_submit` when `GGML_VK_MAX_NODES_PER_SUBMIT` is unset, keeping GPU cold-start instant while slashing `vkQueueSubmit` ioctl count from ~14 → ~4/token.

### Patch 4 — [`0004-vk-shortk-vec-q4k-q6k-silu-mm-fast-opt.patch`](../patches/0004-vk-shortk-vec-q4k-q6k-silu-mm-fast-opt.patch) (`ff6457f4`)
- **Vectorized `Q4_K` & `Q6_K` `f32_f32` dot products (`mul_mat_vec.comp`)**: Replaced 24–28 scalar byte loads/thread in `dequant_funcs.glsl` with coalesced `data_a_packed32` (`Q4_K`) and `data_a_packed16` (`Q6_K`) loads.
- **Wave64 clustered-subgroup `Q6_K` `shortk2` + `SILU_MUL_MAT` fusion**: Packed 2 parallel rows × 2 outer rows (`4` rows/Wave64, `64/64` active lanes, `subgroupClusteredAdd(val, 32)`, zero `quantize_q8_1_x4`, zero LDS/barriers) and fused `{ UNARY(SILU), MUL_MAT(Q6_K, k=256) }` via `MAT_VEC_FUSION_FLAGS_PRE_SILU`. Cut `hc_up + SILU` (`80×/tok`) from **`673 µs` → `373.5 µs/tok`** (**-44.5%**).
- **Descriptor-coalesced scale loads**: Unified `Q8_0` and `IQ4_XS` `.d` reads onto `data_a_packed16` / `data_a_packed32`.
- **Zero-per-node-alloc `ggml_vk_graph_optimize`**: Replaced `std::set<ggml_tensor *>` with a flat open-addressed pointer hash table and hoisted `current_set`, eliminating ~3,500 heap allocations/token.

### Correctness Verification
- `test-backend-ops test -b Vulkan0`: **100% PASS** across `RMS_NORM`, `SIGMOID`, `SOFTPLUS`, `MUL`, `ADD`, `SWIGLU`, `MUL_MAT` (`q6_K`, `q4_K`, `q8_0`, `iq4_xs`), and `MUL_MAT_ID` (`q6_K`, `q4_K`, `q8_0`, `iq4_xs`).
- Deterministic `temp=0` equivalence (`Qwen4-35B-A3B`, `seed=42`): **`EXACT_MATCH: True`** between `GGML_VK_DISABLE_FUSION=1` (`61.25 t/s`) and full fused `ff6457f4` (`82.94 t/s` on short prompt; `89.82 t/s` on 256-token `t0_code`).

---

## 4. Dead Ends Tested & Cleanly Reverted

| Experiment | Measured Result | Why It Lost / Action Taken |
|---|---|---|
| Direct-FP32 HIP MMVQ (`mmvq-rdna3-f32.cuh`) | `31.8–42.4 µs` vs `19.5 µs` DP4A (`-4.5%` end-to-end) | ALU-bound on `v_cvt_f32_u32`; `sdot4` (`v_dot4_i32_i8`) has 4× higher ALU throughput on `gfx1100`. Reverted. |
| Global `RADV_PERFTEST=cswave32` | `80.51 → 74.49 t/s` (`-7.5%`) | Halves K-parallelism across long-K MMVQ kernels. Abandoned. |
| `ROWS=2/4` on `n=1` dense `mul_mat_vecq` + Wave32 for `k<=512` | Per-op GPU total regressed `74.0 → 76.2 ms` | Extra VGPR pressure hurt `Q5_K`, `Q6_K`, and `Q4_K`. Reverted. |
| `BLOCK_SIZE=256` on `RMS_NORM` `ncols=2048` | `6.86 → 8.30 µs/call` (`+136 µs/tok`) | 32 KB row already fits in L0/L1; halving waves from 8 → 4 doubled serial loop latency. Kept `BLOCK_SIZE=64` for `<=256` and `512` for `>256`. |
| Pure-VALU 16-entry `IQ4_XS` register LUT (replacing LDS) | `20.47 → 23.42 µs` (`+125 µs/tok`) | 384 VALU instructions/lane outweighed 16-byte LDS lookup. Reverted to LDS. |
| `q8_1` `shortk4`/`shortk2` via `GGML_VK_FORCE_MMVQ=1` | `+116 µs/tok` on `q6_K k=256` | `quantize_q8_1_x4` added `~3.5 µs` dispatch+barrier overhead per call. Replaced with direct `f32_f32` `shortk2` (no quantize dispatch), winning `-143 µs/tok` (+ `-157 µs/tok` with `SILU` fused). |

---

## 5. Remaining Bottlenecks & Path to 150–200+ t/s (Phase 3)

At **`85–90 t/s` (`11.1 ms/tok`)** with **`~2.47 GB` active weights/token**, our Phase 1–2 Vulkan engine is now running at **~222 GB/s effective end-to-end throughput** despite **6–7 spilled MoE layers crossing PCIe** (`~0.8–1.2 ms/tok` PCIe overhead) and `~8.8 ms/tok` pure GPU time (where `output.weight` `Q6_K` already hits **`718 GB/s`** — 90% of the RX 7900 XT's 800 GB/s GDDR6 ceiling!).

Why MTP dropped to `24.13 t/s` in the final test (and how Phase 3 unlocks `150–200+ t/s`):
1. **Spilled-layer PCIe amplification under MTP**: With display on `card1` + `--mtp --fit-target 2048`, ~10+ MoE blocks spill to host RAM. During an `n=4` MTP verify pass, up to 4× as many distinct experts are touched per step, thrashing the MoE cache over PCIe.
2. **Unbatched `MUL_MAT_ID` for `n=2..4` on Vulkan**: `ggml_vk_mul_mat_vec_id_q_f16` loops `for (expert_i1 = 0; expert_i1 < nei1; ++expert_i1)`, launching 4 separate dispatches and re-reading expert weights up to 4× instead of sharing weights across the `n=4` verification batch.
3. **Phase 3 blueprint to reach 150–200+ t/s**:
   - **0 spilled layers in VRAM**: Move monitor cable to the Ryzen 7 9700X iGPU (`+850 MiB` VRAM) or use a ~16–17 GB quant so all 40 layers + MTP weights + KV fit 100% resident in RX 7900 XT VRAM (eliminates PCIe stalls completely -> `~100–110 t/s` raw `n=1`).
   - **Batched `n=2..4` `MUL_MAT_ID` (`mul_mat_vec_id` multi-column / micro-GEMM)** in Vulkan so MTP verify reads active weights once per batch (`~1.2×` verify cost for `2.2–2.4×` accepted tokens on code -> **`180–210+ t/s` on code**!).
