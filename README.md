# rdna3-qwen4-opt

RDNA3 (`gfx1100`, AMD Radeon RX 7900 XT, Mesa RADV Vulkan) kernel optimizations, graph fusions, and benchmarks for **`Qwen4-35B-A3B`** (`qwen4exp`, `UD-IQ4_XS`) in `llama.cpp`.

## Results Summary (`Qwen4-35B-A3B UD-IQ4_XS` on RX 7900 XT 20 GiB)

| Stage / Profile (`Vulkan0` RADV unless noted) | Code (t/s) | Prose (t/s) | `t0_code` (det.) | Peak VRAM | vs HIP Baseline |
|---|---:|---:|---:|---:|---:|
| Phase 0 HIP (`ROCm0`, `64K q8_0`) | `59.69` | `55.76` | — | 19,395 MiB | `1.00×` |
| Phase 0 Vulkan (`64K q8_0` / `q4_0`) | `73.51` / `76.04` | `72.16` / `74.82` | — | 19,111 MiB | `+27.4% / +34.2%` |
| **Phase 1–2 Final (`64K q4_0`, `mc=1536`)** | **`90.04`** | `84.15` | — | 19,207 MiB | **`+50.8% / +50.9%`** |
| **Phase 1–2 Final (`64K q4_0`, `mc=1024`)** | `84.40` | **`85.60`** | **`89.82`** | 19,178 MiB | **`+41.4% / +53.5%`** |
| **Phase 1–2 Final (`64K q8_0`, `mc=1024`)** | **`82.95`** | `79.22` | — | 19,107 MiB | `+39.0% / +42.1%` |
| **Phase 1–2 Final (`128K q4_0`, `mc=1024`)** | **`82.04`** | **`80.83`** | — | 19,099 MiB | `+37.4% / +45.0%` |
| **Phase 1–2 Final (`256K q8_0`, `mc=2048`)** | **`66.47`** | **`68.79`** | — | 19,171 MiB | `+11.4% / +23.4%` |

- **490+ GPU kernel dispatches/token eliminated**; profiled per-token GPU time cut from `12.48 ms` → `10.08 ms`.
- **100% verified**: `test-backend-ops test -b Vulkan0` PASS across all touched ops and quants; deterministic `temp=0` output `EXACT_MATCH: True` vs `GGML_VK_DISABLE_FUSION=1`.

## Patch Series (Base: `llama.cpp` `e339c7d3`)

| Patch | Summary |
|---|---|
| [`patches/0001-vk-hc-post-short-rmsnorm-scale-mulmat-scale.patch`](patches/0001-vk-hc-post-short-rmsnorm-scale-mulmat-scale.patch) | Fuse `HC_POST_GATE_SHORT`, `RMS_NORM_SCALE`, and `MUL_MAT_SCALE` (`-300` dispatches/tok). |
| [`patches/0002-vk-fused-gate-up-swiglu.patch`](patches/0002-vk-fused-gate-up-swiglu.patch) | Fuse `MUL_MAT_ID_SWIGLU` (MoE) + `MUL_MAT_SWIGLU` (shared experts), reading `q8_1` activations once (`-80` dispatches/tok). |
| [`patches/0003-vk-unary-mul-add-rmsnorm-submit-ramp.patch`](patches/0003-vk-unary-mul-add-rmsnorm-submit-ramp.patch) | Protect `UNARY+MUL` during reorder (`-40`), fuse `SIGMOID_MUL_ADD` (`-40`) + `ADD_SOFTPLUS_MUL` (`-30`), register-cached hybrid Wave64 `RMS_NORM`, and adaptive `nodes_per_submit` ramp (`100→800`). |
| [`patches/0004-vk-shortk-vec-q4k-q6k-silu-mm-fast-opt.patch`](patches/0004-vk-shortk-vec-q4k-q6k-silu-mm-fast-opt.patch) | Vectorized `Q4_K`/`Q6_K` `f32_f32` dot products, Wave64 clustered-subgroup `Q6_K` `shortk2` + fused `SILU_MUL_MAT` (`hc_up + SILU`: `673 → 373.5 µs/tok`), coalesced `Q8_0`/`IQ4_XS` scale loads, and zero-per-node-alloc `ggml_vk_graph_optimize`. |

## Applying & Building

```bash
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
git checkout -b rdna3-qwen4-opt e339c7d3
git am /path/to/rdna3-qwen4-opt/patches/000*.patch

cmake -B build-vulkan -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-vulkan --target llama-server test-backend-ops -j "$(nproc)"
```

## Reports & Benchmarks
- [Phase 0 Baseline & Profiling Report](results/phase0-report.md)
- [Phase 1 & 2 Optimization Report](results/phase1-2-report.md)
- [Hardware & Driver Snapshot](docs/hardware-snapshot.md)
- [Safe VRAM-Guarded Benchmark Harness](scripts/bench_phase0.py)

## Safety Notes (RX 7900 XT as Display GPU)
- Always use `--fit on` with `--fit-target >= 1280` (Vulkan) or `>= 2048` (HIP) when the desktop monitor is attached to the RX 7900 XT, and never pass `-ot` alongside `--fit on` (which disables `--fit` and can trigger `amdgpu` `-ENOMEM` framebuffer pin crashes).
