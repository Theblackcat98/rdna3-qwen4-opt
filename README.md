# rdna3-qwen4-opt

RDNA3 (`gfx1100`, AMD Radeon RX 7900 XT, Mesa RADV Vulkan) kernel optimizations, graph fusions, MTP speculative decoding & MoE cache/fit optimizations for **`Qwen4-35B-A3B`** (`qwen4exp`, `UD-IQ4_XS`) in `llama.cpp`.

## Results Summary (`Qwen4-35B-A3B UD-IQ4_XS` on RX 7900 XT 20 GiB)

| Stage / Profile (`Vulkan0` RADV unless noted) | Code (`t=0` / `t=0.6`) | Prose (`t=0` / `t=0.6`) | Peak VRAM | vs HIP Baseline |
|---|---:|---:|---:|---:|
| Phase 0 HIP Baseline (`ROCm0`, `64K q8_0`) | — / `59.69` | — / `55.76` | 19,395 MiB | `1.00×` |
| Phase 0 Vulkan (`64K q4_0`, unoptimized) | — / `76.04` | — / `74.82` | 19,111 MiB | `+27.4% / +34.2%` |
| Pre-Phase-3 Vulkan MTP3 (`64K q4_0`, `mc=1024`) | `28.39` / — | `24.31` / — | 18,547 MiB | `-52.4% / -56.4%` |
| Phase 1–2 Vulkan (`64K q4_0`, `mc=1536`, non-MTP) | `89.82` / `90.04` | — / `84.15` | 19,207 MiB | `+50.8% / +50.9%` |
| **Phase 3 `64K q4_0` Non-MTP (`mc=1536`, `lm=none`)** | **`99.42` / `97.01`** | **`100.19` / `92.34`** | 18,922 MiB | **`+66.6% / +79.7%`** |
| **Phase 3 `64K q4_0` MTP2 (`mc=3072`, `lm=none`)** | **`142.48` / `136.08`** | **`108.88` / `95.90`** | **19,120 MiB** | **`+138.7% / +95.3%` (`2.39×`)** |
| **Phase 3 `64K q4_0` MTP3 (`mc=3072`, `lm=none`)** | **`137.06` / `121.74`** | **`106.50` / `90.12`** | 19,129 MiB | **`+129.6% / +91.0%`** |
| **Phase 3 `64K q4_0` MTP3 (`think`, 512 tok)** | — / **`113.73`** | — | 19,120 MiB | `+90.5%` |
| **Phase 3 `64K q8_0` MTP3 (`mc=3072`, `lm=none`)** | **`130.81` / `126.23`** | **`96.94` / `89.30`** | 19,140 MiB | `+119.1% / +73.9%` |
| **Phase 3 `128K q4_0` MTP3 (`mc=3072`, `lm=none`)** | **`131.81` / `130.58`** | **`102.92` / `106.57`** | 18,915 MiB | `+120.8% / +84.6%` |
| **Phase 3 `256K q8_0` MTP3 (`mc=3072`, `lm=none`)** | **`113.99` / `113.26`** | **`92.02` / `92.03`** | **19,127 MiB** | **`+91.0% / +65.0%`** |

- **490+ GPU kernel dispatches/token eliminated** on single-token decode (`12.48 ms → 10.08 ms`), and **-36.0% GPU verify-pass time** at `n=4` (`682 µs → 436 µs/layer`).
- **5.0× MTP speedup** (`28.4 → 142.5 t/s` code, `24.3 → 108.9 t/s` prose) by pinning `blk.40` NextN on GPU, eliminating uncached partial-MoE CPU spills when `moe-cache` is active, staging unpinned `mmap` transfers asynchronously, and enabling all multi-token `n=2..4` fusions.
- **100% verified**: `test-backend-ops test -b Vulkan0` PASS (**640/640** on `MUL_MAT`, `MUL_MAT_ID`, `SWIGLU` plus `RMS_NORM`, `SIGMOID`, `SOFTPLUS`, `MUL`, `ADD`); cross-backend `temp=0` token match vs HIP `ROCm0`.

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

## Reports & Benchmarks
- [Complete Engineering Journey (Crash Forensics → Phase 0–3 → Bespoke HIP Plan)](docs/journey.md)
- [Phase 0 Baseline & Profiling Report](results/phase0-report.md)
- [Phase 1 & 2 Optimization Report](results/phase1-2-report.md)
- [Phase 3 MTP & MoE Cache/Fit Report](results/phase3-report.md)
- [Hardware & Driver Snapshot](docs/hardware-snapshot.md)
- [Safe VRAM-Guarded Benchmark Harness](scripts/bench_phase0.py)

## Safety Notes (RX 7900 XT as Display GPU)
- Always use `--fit on` with `--fit-target >= 1280` (Vulkan) or `>= 2048` (HIP) when the desktop monitor is attached to the RX 7900 XT, and never pass `-ot` alongside `--fit on` (which disables `--fit` and can trigger `amdgpu` `-ENOMEM` framebuffer pin crashes).
