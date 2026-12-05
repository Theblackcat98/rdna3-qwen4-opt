# Phase 3 Report — MTP Speculative Decoding & MoE Cache/Fit Optimization (RDNA3 Vulkan)

**Date**: 2026-12-04  
**Hardware**: AMD Radeon RX 7900 XT 20 GiB (`gfx1100`, Mesa RADV NAVI31, display on `card1-DP-3` using `~835 MiB` VRAM) + Ryzen 7 9700X (8c/16t, 60 GiB DDR5)  
**Model**: `unsloth/Qwen4-35B-A3B-GGUF` (`UD-IQ4_XS`, 40 trunk layers + 1 embedded `Q5_K` MTP NextN head `blk.40` + `IQ4_NL` engram)  
**llama.cpp branch**: `rdna3-qwen4-opt` (Milestone 5: `6063853f`, Milestone 6: `7497d91a`, base `e339c7d3`)  
**Raw benchmark data**: [phase3_final.jsonl](file:///home/nick/Documents/Models/rdna3-qwen4-opt/results/phase3_final.jsonl)

---

## Executive Summary

Before Phase 3, enabling `Qwen4-35B-A3B`'s built-in MTP speculative head (`--spec-type draft-mtp`) on the RX 7900 XT **regressed decode from `90 t/s` down to `24.3–28.4 t/s`** (`-68%`). Profiling revealed two compounding bottlenecks:

1. **GPU multi-token verify pass (`n = 2..4`) disabled all 5 key Phase 1–2 fusions and launched `MUL_MAT_ID` in a CPU loop over `expert_i1`**, pushing per-layer GPU time to `682 µs/layer` (`~27.3 ms` for 40 layers).
2. **Host/PCIe scheduling bugs dominated 67% of wall-clock time (`3.73 s` of `5.59 s`)**:
   - `common/fit.cpp` spilled from the highest layer index downward, **always spilling `blk.40` (the MTP draft head that runs 3× per step!) first**.
   - `common/fit.cpp` converted the boundary spilled layer (`blk.32`) into a partial-MoE `UP`/`GATE` split (`ffn_down_exps` only on host), which `llama_moe_cache` refused to cache — forcing `blk.32.ffn_down_exps` (up to 32 experts per verify pass!) to run **uncached on CPU every single step**.
   - `src/llama-moe-cache.cpp` allocated `slot_map` in unpinned CPU memory and uploaded unpinned `mmap` expert slices directly, triggering **270+ synchronous `ggml_vk_synchronize(ctx)` CPU↔GPU fence waits per step** in `ggml-vulkan`.

Fixing both in **Patches `0005` and `0006`** delivered a **5.0× MTP speedup** (`28.4 → 142.5 t/s` code, `24.3 → 108.9 t/s` prose) and pushed **non-MTP 64K decode to `100.2 t/s`** (`+11%` over Phase 1–2):

| Profile (`Vulkan0` RADV, `fit-target 1280`, `--load-mode none` unless noted) | `code_t0` (t/s) | `prose_t0` (t/s) | `code` `t=0.6` (t/s) | `prose` `t=0.6` (t/s) | Draft Acc (`code / prose`) | Peak VRAM | vs HIP Baseline (`59.7 / 55.8`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pre-Phase-3 MTP3 (`64K q4_0`, `mc=1024`) | `28.39` | `24.31` | — | — | `51.4% / 35.6%` | 18,547 MiB | `-52% / -56%` |
| **Phase 3 `64K q4_0` MTP2 (`mc=3072`)** | **`142.48`** | **`108.88`** | **`136.08`** | **`95.90`** | **`81.4% / 55.6%`** | **19,120 MiB** | **`+138.7% / +95.3%` (`2.39×`)** |
| **Phase 3 `64K q4_0` MTP3 (`mc=3072`)** | `137.06` | `106.50` | `121.74` | `90.12` | `57.9% / 34.4%` | 19,129 MiB | `+129.6% / +91.0%` |
| Phase 3 `64K q4_0` MTP3 (`think`, 512 tok) | — | — | **`113.73`** | — | `56.5%` | 19,120 MiB | `+90.5%` |
| Phase 3 `64K q4_0` MTP3 (`mmap` default) | `130.04` | `102.87` | `130.59` | `106.30` | `57.9% / 34.4%` | 19,127 MiB | `+117.9% / +84.5%` |
| Phase 3 `64K q4_0` MTP3 (`DISABLE_FUSION=1`) | `121.59` | `78.42` | `107.99` | `77.33` | `59.5% / 35.0%` | 19,117 MiB | Fusion delta: **`+12.7% to +35.8%`** |
| Phase 3 `64K q4_0` MTP4 (`mc=3072`) | `108.00` | `81.29` | `118.97` | `73.27` | `45.7% / 28.3%` | 19,118 MiB | `+80.9% / +45.8%` |
| **Phase 3 `64K q4_0` Non-MTP (`mc=1536`)** | **`99.42`** | **`100.19`** | **`97.01`** | **`92.34`** | `n/a` | **18,922 MiB** | **`+66.6% / +79.7%`** |
| **Phase 3 `64K q8_0` MTP3 (`mc=3072`)** | **`130.81`** | **`96.94`** | **`126.23`** | `89.30` | `59.1% / 38.5%` | 19,140 MiB | `+119.1% / +73.9%` |
| Phase 3 `64K q8_0` Non-MTP (`mc=1536`) | `97.03` | `93.81` | `95.81` | `88.69` | `n/a` | 18,905 MiB | `+62.6% / +68.2%` |
| **Phase 3 `128K q4_0` MTP3 (`mc=3072`)** | **`131.81`** | **`102.92`** | **`130.58`** | **`106.57`** | `57.9% / 34.4%` | 18,915 MiB | `+120.8% / +84.6%` |
| Phase 3 `128K q4_0` Non-MTP (`mc=1536`) | `96.88` | `98.41` | `96.74` | `98.37` | `n/a` | 19,050 MiB | `+62.3% / +76.5%` |
| **Phase 3 `256K q8_0` MTP3 (`mc=3072`)** | **`113.99`** | **`92.02`** | **`113.26`** | **`92.03`** | `59.1% / 38.5%` | **19,127 MiB** | **`+91.0% / +65.0%`** |
| Phase 3 `256K q8_0` Non-MTP (`mc=2048`) | `75.04` | `81.72` | `78.40` | `81.76` | `n/a` | 19,021 MiB | `+25.7% / +46.6%` |

---

## Technical Breakdown

### Patch `0005` — Multi-Token `n = 2..4` Vulkan Fusions & Batched `MUL_MAT_ID` (`6063853f`)

1. **Single-dispatch batched `MUL_MAT_ID` (`mul_mat_vec_base.glsl`, `ggml-vulkan.cpp`)**:
   - Packed `(expert_i0, expert_i1)` into `gl_WorkGroupID.y` (`workgroups_y = nei0 * nei1`, `expert_i0 = gl_WorkGroupID.y % p.nei0`, `cur_expert_i1 = p.expert_i1 + gl_WorkGroupID.y / p.nei0`, `expert_scale_idx = expert_i0 + cur_expert_i1 * p.nei0`), replacing the `for (expert_i1)` CPU dispatch loop in `ggml_vk_mul_mat_vec_id_q_f16` (4× fewer `MUL_MAT_ID` dispatches at `n=4` and concurrent L2 weight reuse when draft tokens route to overlapping experts).
2. **Multi-token `MUL_MAT_ID_MUL` & `MUL_MAT_ID_SWIGLU` (`n = 2..8`)**:
   - Indexed `SCALE0`/`SCALE1` by `expert_scale_idx` and relaxed `mmid_mul_ok` to accept `scale->ne[2] == mul->ne[2]`.
   - Removed the `ne[1] != 1` gate in `ggml_vk_can_fuse_mm_swiglu` for `MUL_MAT_ID`.
3. **Multi-token `MUL_MAT_SWIGLU` (`NUM_COLS = 1..4`)**:
   - Expanded `pipeline_dequant_mul_mat_vec_q8_1_f32_swiglu` to `[4]` column specializations (`NUM_COLS = 1..4`) so shared-expert `w_up`/`w_gate` weights stay hot in L1 across all draft tokens.
4. **Multi-token `SILU_MUL_MAT` + Wave64 `Q6_K` `shortk2` (`NUM_COLS = 1..4`)**:
   - Updated `compute_outputs_short_k` in `mul_mat_vec.comp` to preload `bv0[NUM_COLS]`, `bv1[NUM_COLS]` (with `PRE_SILU`), unpack each `Q6_K` weight row **once**, and dot against all `1..4` draft columns in registers; supported 16-byte-aligned strided 2D slices (`lo` views, `nb[1] = 1040`).
5. **Multi-token `MUL_MAT_SCALE` (`n = 2..8`)**:
   - Relaxed `ggml_vk_can_fuse` for `{MUL_MAT, SCALE}` to match all shapes routed to `ggml_vk_mul_mat_vec_q_f16`.

**Measured GPU impact (`GGML_VK_PERF_LOGGER=1`, single layer at `n = 4`)**:
- Total per-layer GPU time dropped from **`682.32 µs` → `436.36 µs`** (**`-36.0%`**, `-9.8 ms` across 40 layers):
  - `SILU_MUL_MAT` (`Q6_K k=256`): `66.28 µs` (`49.36 + 16.92`) → **`29.36 µs`** (`2.26×`)
  - `MUL_MAT_ID_SWIGLU` (`IQ4_XS`): `69.52 µs` (`62.20 + 7.32`) → **`48.76 µs`** (`1.43×`)
  - `MUL_MAT_ID_MUL` (`Q4_K`): `56.38 µs` (`48.60 + 7.78`) → **`35.04 µs`** (`1.61×`)
  - `MUL_MAT_SWIGLU` (`Q8_0`): `28.00 µs` (`20.68 + 7.32`) → **`12.80 µs`** (`2.19×`)
  - `MUL_MAT_SCALE` (`Q8_0 m=260 k=8192`): `49.08 µs` (`44.00 + 5.08`) → **`22.56 µs`** (`2.18×`)

### Patch `0006` — NextN GPU Pinning, Cache-Safe Fit Spill & Async Pinned MoE Staging (`7497d91a`)

1. **Pin active NextN/MTP layers on GPU (`common/fit.cpp`)**:
   - Propagated `hp_n_nextn` from `common_get_device_memory_data_impl` into `set_ngl_tensor_split_tbo` so trunk layers `0..n_layer_main-1` always spill before NextN/MTP blocks (`blk.40`). Cuts the entire 3-token MTP draft loop to **`4.5 ms` total** (zero PCIe/sync stalls).
2. **Skip uncacheable partial-MoE CPU spill when `moe_cache_size > 0` (`common/fit.cpp`)**:
   - `llama_moe_cache` only caches layers whose full expert set (`gate`, `up`, `down`) lives in host memory (`src/llama-moe-cache.cpp:443`). Previously, `--fit` converted the boundary spilled layer (`blk.32`) to `LAYER_FRACTION_UP`/`GATE`, leaving `ffn_down_exps` (and `ffn_down_shexp`) uncached on CPU every step. Guarding that step with `!(id == nd - 1 && cparams->moe_cache_size > 0)` jumped `64K` MTP3 code decode from **`72.5 → 120.9 t/s`** (`+67%`) and non-MTP `64K` from **`97.1 → 100.2 t/s`**.
3. **Pinned host `slot_map` & async staging buffer (`src/llama-moe-cache.cpp`)**:
   - Allocated `buf_host` (`slot_map`) in `ggml_backend_dev_host_buffer_type` (`Vulkan_Host` pinned RAM) and staged unpinned (`mmap`) expert slices through a reusable per-device pinned staging buffer (safe across calls because `copy()` already synchronizes at `sel` readback). Eliminated 270+ per-expert `ggml_vk_synchronize(ctx)` waits under default `mmap` (`130.6 t/s` code / `106.3 t/s` prose even with `mmap`).

### Recommended Launch Tuning (MTP)

- **Lean draft context**: `--spec-draft-type-k q4_0 --spec-draft-type-v q4_0 --spec-draft-n-ubatch 64` saves `~270 MiB` VRAM on the 1-layer MTP draft context (defaults were FP16 KV + `ubatch=512`).
- **Constant verify batch (`--spec-draft-p-min 0.0`)**: Setting `p-min > 0` (`0.3..0.6`) varies `n_draft` per step and triggers repeated graph reallocations, regressing prose from `106.5` → `78–88 t/s`.
- **Optimal `n_max` & `moe-cache-mib`**: `--spec-draft-n-max 2 --moe-cache-mib 3072 --load-mode none` peaks at **`142.48 t/s` code / `108.88 t/s` prose** on `64K q4_0` (2 draft steps + `n=3` verify keeps high acceptance `81.4% / 55.6%` and minimizes MoE cache misses). At `256K q8_0`, `n_max=3 --moe-cache-mib 3072` reaches **`113.99 t/s` code / `92.02 t/s` prose**.

---

## Verification & Safety

- **`test-backend-ops test -b Vulkan0`**:
  - `MUL_MAT` (`q4_K`, `q6_K`, `q8_0`, `iq4_xs`): **364/364 PASS**
  - `MUL_MAT_ID` (`iq4_xs`, `q4_K`, `q8_0`, `q6_K`, `n=1, 4, 33, 129`): **240/240 PASS**
  - `SWIGLU`: **36/36 PASS**
- **Cross-backend numerical equivalence (`temp=0`, FP16 KV, `ROCm0` HIP ground truth vs `Vulkan0`)**:
  - `hip_ref` vs `vk_unf` vs `vk_fus` vs `vk_mtp_u` vs `vk_mtp_f`: **100% token match (`0` mismatches)**; `vk_fus` max logprob delta vs HIP (`0.1587`) is smaller than upstream unfused Vulkan vs HIP (`0.2017`).
- **Hardware safety**: All 12 benchmark profiles peaked at **`18,901–19,140 MiB` / `20,464 MiB`** (`>= 1,324 MiB` physical free VRAM for GNOME Wayland), zero crashes, post-exit idle VRAM **`835 MiB`**.
