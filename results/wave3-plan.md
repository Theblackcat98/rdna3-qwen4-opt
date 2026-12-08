# Wave 3 Plan: Adaptive Speculative Depth + Deep Prefill Pipeline

Targets for this wave (RX 7900 XT, `UD-IQ4_XS`, Q4_0 KV, `--graph 1`):

| Metric | Wave 2 (6663c0d) | Wave 3 target |
| --- | --- | --- |
| Decode, code, 64K unfilled | 191.75 t/s | 205–215 t/s on IQ4_XS (see "250 t/s" below) |
| Decode, code, 256K 85% filled | 191.75 t/s | 200–210 t/s on IQ4_XS |
| Prefill pp512, 64K | 1,369 t/s | **+30% → ~1,780 t/s** (model predicts +15–30%; see §2) |
| Prefill pp512, 256K | 1,203 t/s | **+30% → ~1,560 t/s** (model predicts +15–30%; see §2) |

## What this PR changes

### 1. Confidence-adaptive speculative depth (`--adaptive-draft`, opt-in)

`AdaptiveDraftCtl` (engine.cpp) tracks EMAs of per-slot draft acceptance and
of the two cycle costs (draft ms, trunk verify ms by T), then picks the draft
depth (MTP 1..3, DFlash2 1..7) that maximizes predicted tokens/ms:

```
rate(k) = (1 + Σ_i Π_j≤i p_j) / (trunk_ms[k+1] + draft_cost(k))
```

Priors are the Wave 2 measurements (trunk T=1..3: 8.8/9.9/11.0 ms, T=4..8
extrapolated at the measured ~1.1 ms/T marginal, blk.40 step 0.55 ms);
online estimates replace them. Two correctness properties matter here:
acceptance is learned **conditionally** — slot j only counts on iterations
where every earlier slot accepted, otherwise the product in `rate(k)`
double-counts the early slots and systematically underrates depth — and a
**max-depth probe every 16 iterations** keeps deeper slots measurable at
all, since a slot's acceptance is unobservable on iterations that never
draft past it (a purely greedy policy seals itself at shallow depths).
3% hysteresis + a 4-iteration warmup prevent oscillation. The controller
was validated out-of-tree against synthetic acceptance traces: it settles
at depth 3 on code-like acceptance (p≈.9/.8/.7), depth 1 on prose-like
(p≈.55/.3/.15), follows phase changes in both directions, and parks
without thrashing over 2,000 iterations. Wired into both
`generate_greedy_mtp` and `generate_stream` (greedy + stochastic — rejection
sampling acceptance feeds the same per-slot signal). Host-side only: no GPU
work added, and greedy output stays bit-exact for any depth sequence because
acceptance is checked against the trunk argmax as before.

Why it helps: fixed MTP-2 pays 2 × 0.55 ms of draft + a T=3 verify on every
token, including prose stretches where slot-1 acceptance collapses; fixed
MTP-3 leaves throughput on the table on code, where slot acceptance stays
high. The controller spends depth only where the measured acceptance pays
for it. Expected gain is workload-dependent: largest on mixed/code traffic,
~neutral on pure low-acceptance prose (it falls back to depth 1–2, which is
the point).

### 2. Bulk-prefill DMA pipeline: 2 buffers → pool-sized depth (≤12)

The bulk-MoE prefill path streamed non-resident layers through 2 slab
buffers. One layer slab is 416 MiB ≈ 14.6 ms at the measured 28.5 GB/s PCIe
rate, but a cached layer's grouped GEMM at T=512 takes ~9 ms — inside the
cached section the DMA can *never* catch up (14.6 > 9), so depth only pays
by letting the DMA consume the **resident section's compute window**
(~26 layers ≈ 230 ms at 64K) as run-ahead. The 2-buffer pipeline used
29 ms of that window, then stalled ~5.6 ms per cached layer — roughly
50 ms (64K) to 85 ms (256K) of stall per 512-token chunk.

This PR sizes the pipeline to the slab pool: `min(12, n_slots/256,
n_cached_layers)` buffers — 8 at 64K (2,057 slots), 10 at 256K (2,562
slots) — staging most or all cached layers during the resident window and
draining the modelled stall to ~0. Buffers are pool slots
`0 .. n_pb*256-1`, freed by the existing post-prefill `invalidate_range`
(now sized `n_pb * 256` instead of a hardcoded 512); nothing else runs
against the pool during prefill, and no extra VRAM is allocated.

Model prediction: removing ~50–85 ms from a 374 ms (64K) / 426 ms (256K)
chunk gives pp512 ≈ 1,580–1,690 t/s @ 64K and ≈ 1,490–1,560 t/s @ 256K
(**+15–30%**). The +30% target sits at the optimistic edge of the model;
the `--profile` split (`cached_dma_ms` vs `cached_ms`) before/after is the
check, and any shortfall means the stall was smaller than modelled — the
remaining lever after that is streaming fewer bytes (expert-selective
staging at smaller chunk sizes), not more buffers.

## The honest math on 250 t/s decode

250 t/s is **not** reachable on `UD-IQ4_XS` with this PR, and the Wave 2
bottleneck analysis already shows why: at mean = 2.45 accepted tokens, 250
t/s needs a ≤ 9.8 ms verify cycle *including* draft cost — i.e. at the
~9.0 ms bare-silicon trunk floor with zero draft overhead. The remaining
IQ4_XS levers are the ~1.5–2.0 ms of kernel headroom the report identifies
plus this PR's adaptive depth: realistic landing zone **200–215 t/s** on
code.

The route that actually crosses 250 is the one Wave 2/3 already scoped:
**3-bit quant (UD-IQ3_XXS / UD-IQ3_S)** — 40/40 layers resident (zero PCIe
misses, zero cache-pool VRAM), ~25% fewer active MoE bytes, and VRAM freed
for DFlash2 at block 5–8 (mean 3.5–4.5 on code) → 220–260 t/s on MTP-2,
280–340 t/s on structured code with DFlash2. The engine support for this
landed in Wave 3 Option 1 (universal dynamic quants); what's missing is
only the IQ3 GGUF itself. Both changes in this PR apply unchanged on that
path (the controller's cost model re-measures itself; the prefill pipeline
matters less there since nothing streams — prefill there is projected
2,500+ t/s by the residency alone).

## Verify (on the 7900 XT)

```bash
cd engine && cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
./build/test_parity        # must stay exact-parity, adaptive on and off
./build/test_dflash2       # when benchmarking the DF2 path

# Decode: fixed vs adaptive, both workloads
./build/qwen4_hip_bench --ctx 65536  --mtp 2 --workload both
./build/qwen4_hip_bench --ctx 65536  --mtp 3 --adaptive-draft --workload both
./build/qwen4_hip_bench --ctx 262144 --synth-ctx 222822 --mtp 3 --adaptive-draft --workload both

# Prefill: pp512/pp1024/pp4096 before vs after (watch cached_dma_ms collapse)
./build/qwen4_hip_bench --ctx 65536  --prefill-bench --profile 1
./build/qwen4_hip_bench --ctx 262144 --prefill-bench --profile 1
```

Acceptance criteria: `test_parity` exact with `--adaptive-draft` on;
pp512 +30% at 64K and 256K; decode no regression on prose, improvement on
code. Record results in this file's successor report, same format as
`results/wave2-optimization-report.md`.

**Measurement note (adaptive runs):** trunk hipGraphs are captured lazily
per T. A fixed-depth run captures its single T in warmup; an adaptive run
visits several T values and would eat one capture (~a verify pass plus
capture overhead) inside the timed region the first time each new depth
comes up, biasing the adaptive number *down*. The bench therefore warms up
with 64 tokens instead of 16 when `--adaptive-draft` is set, so captures
and the controller's EMAs settle before timing. If adaptive still wins
under that handicap correction, the win is real.
