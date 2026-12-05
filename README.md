# rdna3-qwen4-opt

Performance investigation, profiling, and RDNA3 (`gfx1100`, RX 7900 XT) optimization workspace for `Qwen4-35B-A3B` (`qwen4exp`).

## Current Stage: Phase 0 — Baseline, Vulkan RADV Comparison & Kernel Profiling

### Goals
1. Record an exact hardware, driver, and build baseline ([docs/hardware-snapshot.md](docs/hardware-snapshot.md)).
2. Rebuild `./llama.cpp/build-vulkan` (Mesa RADV 26.2.7) against `llama.cpp` `master` (`e339c7d3`) and benchmark **HIP (`ROCm0`) vs. Vulkan (`Vulkan0`)** under strict VRAM safety guardrails (`>= 1,000 MiB` free VRAM for GNOME on `card1`).
3. Profile **HIP Graph splits** (`GGML_CUDA_GRAPH_DEBUG=1`), **backend scheduler splits** (`GGML_SCHED_DEBUG`), and **per-op latency hotspots** on `qwen4exp`.
4. Audit external RDNA3 engines (`shisa-ai/hipEngine`, `Strata`, `Caminus`) and produce a data-backed Phase 1 action plan ([results/phase0-report.md](results/phase0-report.md)).

## Safety Rules
- While the display (`card1-DP-3`) remains on the RX 7900 XT, every run MUST reserve **`>= 1,000 MiB` physical free VRAM** (`--fit on --fit-target 2048`+) so `amdgpu_dm_plane_helper_prepare_fb` never hits `-ENOMEM` and crashes `gnome-shell`.
- Strictly one GPU process at a time, with cooldown + live VRAM verification between runs.
