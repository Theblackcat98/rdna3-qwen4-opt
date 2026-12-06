# TODO — Roadmap to 150+ t/s at Full 250K Populated Context (and 250+ t/s Options)

**Current Baseline (`256K Q4_0`, `synth_ctx = 250,000` FULL 250K Populated KV, `MTP-2`)**:
- **Measured**: **`116.66 t/s`** code / **`112.84 t/s`** ChatML / **`95.13 t/s`** prose (`T=1`: `75.7–77.3 t/s`, `1,768 MiB` VRAM free).
- **Per-verify (`T=3`) breakdown**: `resident(24) = 8.45 ms | cached(16) = 7.94 ms | head(248K) = 0.70 ms | cpu = 0.02 ms | mtp(x2) = 1.82 ms | loop/rollback/argmax = ~1.5 ms` → **`~20.5 ms` per verify cycle** (`mean = 2.40–2.49` tokens).
- **Target for `150+ t/s` @ 250K Populated**: Shave **`~4.0–4.5 ms`** (`20.5 ms → ~16.0–16.5 ms`) and lift `mean` to `~2.55–2.65` → **`~152–165 t/s`** at full 250K populated KV (and **`~175–195 t/s`** at 64K).

---

## Wave 1 — Reach 150+ t/s on `UD-IQ4_XS` at Full 250K Populated Context

### [ ] 1. Quantize 256K Indexer `k_pooled` FP16 → INT8 (`Q8_0`) + `sudot4` (`-0.8 ms`)
- **File**: [kernels_attn_gdn.hip](file:///home/nick/Documents/Models/rdna3-qwen4-opt/engine/src/kernels_attn_gdn.hip), [engine.cpp](file:///home/nick/Documents/Models/rdna3-qwen4-opt/engine/src/engine.cpp)
- **Why**: Currently `k_pooled` is `FP16` (`16 MiB/layer` at 256K = `176 MiB` total across 10 trunk + `blk.40`), taking `115 µs × 12 = 1.38 ms` at 250K.
- **Plan**:
  - Store `k_pooled` as `Q8_0` (`4 BlockQ8_0` per 128-dim block = `136 B` vs `256 B`, halving scan bandwidth and freeing `~88 MiB` VRAM → `+54` extra MoE cache slots!).
  - Quantize `idx_q_rot` (`4 × 128`) to `BlockQ8_1` in registers and score all 62,500 blocks with Wave32 `__builtin_amdgcn_sudot4`.
  - **Expected**: 250K Indexer `115 µs → ~45 µs` (`-0.8 ms` across 12 QSA calls).

### [ ] 2. Vectorized `sudot4`/`half2` Sparse Flash Attention + Split-K for `T=1` (`-1.0 to -1.2 ms`)
- **File**: [kernels_attn_gdn.hip](file:///home/nick/Documents/Models/rdna3-qwen4-opt/engine/src/kernels_attn_gdn.hip)
- **Why**: `kernel_qsa_sparse_flash_attn_gate_q8` currently takes `~176–198 µs` at 250K using scalar FP32 nibble unpack, and on `blk.40` (`T=1`) only launches `16` WGs on a `42`-WGP GPU (62% idle!).
- **Plan**:
  - Quantize `q_rot` per head (`256` dims) to `Q8_1` in LDS and compute `Q4_0`/`Q8_0` K-dots using integer `sdot4` + packed FP16 `half2` V-accumulation.
  - Add 2–4-way Split-K (`grid(16, 4)` + tiny merge) for `T=1` (`blk.40` draft steps) so all 42 WGPs stay busy during drafting.
  - **Expected**: 250K Sparse FA `~185 µs → ~75–85 µs` (`-1.0 to -1.2 ms` across 10 trunk + 2 MTP layers).

### [ ] 3. Contiguous 1-DMA Expert Slabs + Pinned-Atomic Zero-Syscall Cache Poll (`-1.2 to -1.5 ms`)
- **File**: [engine.hpp](file:///home/nick/Documents/Models/rdna3-qwen4-opt/engine/include/qwen4/engine.hpp), [engine.cpp](file:///home/nick/Documents/Models/rdna3-qwen4-opt/engine/src/engine.cpp)
- **Why**: Even at `95%` VRAM hit rate, the `16` cached layers pay `16 × hipEventSynchronize()` kernel-driver waits plus `3` separate `hipMemcpyAsync` descriptors (`gate`, `up`, `down`) per miss (`+147 µs/layer` vs resident layers!).
- **Plan**:
  - Pack each spilled expert's `gate + up + down` into **one contiguous `1.625 MiB` slab** in pinned host RAM and VRAM cache pool → **1 `hipMemcpyAsync` per miss instead of 3** (`3×` fewer DMA setups).
  - Replace `hipEventSynchronize(ev_router_)` with a 1-instruction GPU atomic write to a pinned host flag (`h_router_ready_flag`) polled in user space (`~2–3 µs` latency vs `~35–45 µs` ROCm driver sync!).
  - **Expected**: Reclaim `~1.2–1.5 ms` across the 16 cached layers at 256K.

### [ ] 4. LDS-Cached `Q8_0` + 16-Lane `Q6_K` Fused-Argmax LM Head + Frequency-Sorted 48K Draft Vocab (`-1.0 ms` + `+5–8%` MTP acceptance)
- **File**: [kernels_quant.hip](file:///home/nick/Documents/Models/rdna3-qwen4-opt/engine/src/kernels_quant.hip), [engine.cpp](file:///home/nick/Documents/Models/rdna3-qwen4-opt/engine/src/engine.cpp)
- **Plan**:
  - Apply our bank-conflict-free LDS `X` + 16-lane `uint2` pattern from `Q5_K` (`1.74 TMAC/s`) to `Q8_0` (`attn_q`, `ssm_out`, `attn_output` — currently `400 GB/s` at `T=4` vs `622 GB/s` at `T=1`) and `Q6_K` (`output.weight` with fused per-WG argmax epilogue).
  - Build the `48K` Infinity-Cache draft LM head from the **top-49,152 most frequent tokens** (with a tiny `48K` ID remap table) instead of raw IDs `0..49151`, lifting `s0` acceptance from `90% → ~95–96%` (`mean ≈ 2.55–2.65`).
  - **Expected**: `-0.8 to -1.0 ms` compute + `+5–8%` more tokens per verify pass.

---

## Wave 2 — Server Quality-of-Life Enhancements (`qwen4_hip_server`)

- [x] **Native Qwen4 Tool Calling**: Exact GGUF `<tools>` / `<tool_call><function=...><parameter=...>` formatting, tool-result `tool_call_id` reordering, XML/JSON parser with schema type coercion (int/number/bool/array/object), and OpenAI `tool_calls` in both sync & SSE streaming (`finish_reason: "tool_calls"`).
- [ ] **Multi-turn GDN/PLE prefix checkpoints**: Periodically snapshot recurrent states at turn boundaries into host RAM (`~125 MiB/checkpoint`) so switching or branching conversations never triggers full re-prefill.
- [x] **Chunked WMMA prefill (`kPrefillT=512`) + Double-Buffered Non-Resident MoE Streaming + Batched `blk.40` MTP**: Upgraded prompt prefill from `T=4` GEMV (`~130 t/s`) to **hardware RDNA3 FP16 WMMA (`__builtin_amdgcn_wmma_f32_16x16x16_f16_w32`)** dense & expert-grouped MoE kernels + 2-layer double-buffered PCIe DMA (`1,300–1,413 t/s` @ 64K, `1,205–1,285 t/s` @ 256K — **`~10–11×` faster `pp`/TTFT**!).

---

## Wave 3 — Paths Beyond `~185–210 t/s` Toward `250–350+ t/s` on RX 7900 XT

Because `Qwen4-35B-A3B` has `n_layer_nextn = 1` (`mean_len <= 2.65`) and `UD-IQ4_XS` (`19.2 GiB`) spills `12–16` MoE layers on a 20 GiB display GPU, breaking `250+ t/s` requires one of:
- [ ] **Option 1 — Smaller Quant (`IQ3_XXS` / `UD-Q3_K_XL`, `~14–15 GiB`)**: Fits **40/40 MoE layers 100% resident in VRAM** with zero PCIe spill + 25% less GDDR6 traffic (`~200–240 t/s` with built-in `blk.40` MTP).
- [ ] **Option 2 — Multi-Token Block-Diffusion / DFlash2 / Eagle-3 Drafter**: Lifts lossless `mean_len` from `2.5` to `4.5–6.0` tokens per `T=6..8` verify pass (`250–350+ t/s`, matching `qwengine`-class speculative multipliers).
