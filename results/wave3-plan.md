# Wave 3 Plan: Adaptive Speculative Depth + Deep Prefill Pipeline

Targets for this wave (RX 7900 XT, `UD-IQ4_XS`, Q4_0 KV, `--graph 1`):

| Metric | Wave 2 (6663c0d) | Wave 3 target |
| --- | --- | --- |
| Decode, code, 64K unfilled | 191.75 t/s | 205–215 t/s on IQ4_XS (see "250 t/s" below) |
| Decode, code, 256K 85% filled | 191.75 t/s | 200–210 t/s on IQ4_XS |
| Prefill pp512, 64K | 1,369 t/s | **+30% → ~1,780 t/s** |
| Prefill pp512, 256K | 1,203 t/s | **+30% → ~1,560 t/s** |

## What this PR changes

### 1. Confidence-adaptive speculative depth (`--adaptive-draft`, opt-in)

`AdaptiveDraftCtl` (engine.cpp) tracks EMAs of per-slot draft acceptance and
of the two cycle costs (draft ms, trunk verify ms by T), then picks the draft
depth (MTP 1..3, DFlash2 1..7) that maximizes predicted tokens/ms:

```
rate(k) = (1 + Σ_i Π_j≤i p_j) / (trunk_ms[k+1] + draft_cost(k))
```

Priors are the Wave 2 measurements (trunk T=1..8: 8.8…16.5 ms, blk.40 step
0.55 ms); online EMAs (α=0.12) replace them. 3% hysteresis + a 4-iteration
warmup at the caller's depth prevent oscillation. Wired into both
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

### 2. Bulk-prefill DMA pipeline depth 2 → 4 buffers

The bulk-MoE prefill path streamed non-resident layers through 2 slab
buffers. One layer slab is 416 MiB ≈ 14.6 ms at the measured 28.5 GB/s PCIe
rate, but a cached layer's grouped GEMM at T=512 takes ~9 ms — so the DMA
fell ~5.6 ms further behind per layer and the compute stream stalled on
`ev_prefill_dma_` for most of the 14 (64K) / 20 (256K) cached layers
(~78–110 ms of stall per 512-token chunk). With 4 buffers the DMA runs
ahead through the whole resident section (~26 layers of compute cover) plus
the first cached layers, converting the per-layer stall into a one-time
pipeline fill. Falls back to 2 buffers when the slab pool has < 1024 slots.
Bulk prefill now invalidates `n_pb * 256` pool slots instead of a hardcoded
512.

If the stall model holds, removing most of it is worth ~+20–30% on pp512;
the `--profile` split (`cached_dma_ms` vs `cached_ms`) before/after is the
check.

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
