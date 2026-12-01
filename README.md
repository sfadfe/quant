# Adaptive-Weight

[English](README.md) | [한국어](README.ko.md)

**Unified Layer + Bit + Channel `allocator` & HIP Graph Decode Engine** for long-context (`4k–32k`) LLM serving under tight single-GPU VRAM budgets (`9 / 10 / 12 GiB`).

Instead of locking a model to fixed 4-bit weights (losing long-context accuracy) or failing with OOM at 8-bit (`15.3 GiB` at `32k`), Adaptive-Weight uses nested MatGPTQ (`8 → 4` bit) weights, 8-bit prefill streaming, KV-first 4-bit compression (`nuq4-o1p`), and channel-selective 4→8-bit MLP refinement inside a zero-fragmentation static arena.

Target model: **Qwen3-8B-MatGPTQ-843** (`36` layers, `H=4096`, `I=12288`, `nq=32`, `nkv=8`, `hd=128`, `fp16`).  
Measured hardware: **AMD Radeon AI PRO R9700** (`gfx1201`, ROCm, single-GPU cold start).

---

## Highlights

- **Near-W8 accuracy in 9–12 GiB across `4k–32k`**: On the leak-free OOD `gutenberg_mv8` multi-key retrieval benchmark (`n=512`), `unified_{12,10,9}g` all achieve **81.59%** (`-0.15 pp` vs `fixed8_fp16` `81.74%`, passing paired non-inferiority) vs **70.21%** for `fixed4_kv4` (`-11.52 pp`) and **71.58%** for `layer_only_9g` (OOM at `32k`).
- **Low OOD Decode-KL**: On untouched Project Gutenberg books (`Suite B`, `n=256`, 128-tok teacher-forced), `unified_{12,10,9}g` reach **0.0041–0.0059 nats** (`0.11×–0.15×` of `tau0`, `96.3%–96.8%` top-1 agreement) vs `0.0562 nats` (`88.9%`) for `fixed4_kv4`.
- **Fixed-4-bit decode speed (`24/24 PASS <= 1.05×` gate)**: Custom ROCm/HIP Graph decode engine (`adaptive_weight/m1_hip_engine.py`) with fused KV4 Flash-Decoding, fused RMSNorm+GEMV, and two-pass channel-selective MLP refine runs at **0.996×–1.039×** of `stock_fixed4_fp16` across all `4k–32k × {9, 10, 12 GiB}` points (`11.80–18.88 ms/tok`).
- **Zero OOMs & Zero Memory Drift**: Static 3-region `UnifiedArena` keeps live peak VRAM strictly under budget (`<= 8.99 / 9.94 / 11.97 GiB`) with **0 OOMs** and **0 B allocation drift** in mixed-length serving traces.

---

## Architecture

The system combines an offline per-model `calibration` with a runtime `allocator` (`bit_selector.py` + `unified_arena.py`) and an isolated HIP decode engine (`m1_hip_engine.py`). See [`docs/intent.md`](docs/intent.md) for the complete decision log (Decisions 1–12).

1. **Unread Low-Bit Reclamation (Fixed Base `5.245 GiB`)**:
   - Replaces FP16 `lm_head` (`1.159 GiB`) with a nested RTN 8-bit two-stage `lm_head` (`q4_hi` top-512 shortlist + `q4_lo` refine, `0.598 GiB`, `-0.562 GiB`).
   - Permanently omits `q_proj` / `o_proj` lowest 2-bit plane `f3_lo` from decode VRAM (`-0.281 GiB` across 36 layers).
   - Full 36-layer decode footprint drops from `9.012 GiB` to **`8.202 GiB`** (`-0.813 GiB`).
2. **8-Bit Prefill Streaming (`prefill_stream.py`)**:
   - Every request runs all 36 layers at full 8-bit during prefill by streaming each layer's `92 MiB` low-4-bit segment from a single pinned host RAM shadow copy (`3.234 GiB`) and releasing it right after execution. Resident decode layers skip redundant host transfers (`keep_resident`).
3. **4-Tier `bit_selector` (`bit_selector.py`)**:
   - **Fixed Base (`5.245 GiB`)**: Always-on 4-bit weights, nested W8 `lm_head`, and decode metadata.
   - **Tier 1 (KV-First)**: Keep FP16 KV (`147,456 B/tok`) only if all 36 layers fit under budget `B`; otherwise switch KV to packed `nuq4-o1p` (KVQuant-style 4-bit with top-1% fp16 outliers, `41,164 B/tok`).
   - **Tier 2a (MLP Demotion)**: Demote MLP low-4-bit segments (`72 MiB/layer`) first in ascending `decode_layer_kl` sensitivity order (`adaptive_weight/results/calib_top.json`), preserving all 36 Attention `Q/O=6b, K/V=8b` segments (`12 MiB/layer`).
   - **Tier 2b (Attention Demotion)**: Demote Attention low-bits only after all 36 MLP low-4-bit segments are evicted.
4. **3-Region Static `UnifiedArena` (`unified_arena.py`)**:
   - **Region 1**: Fixed Base (`5.245 GiB`).
   - **Region 2**: Fixed Decode Scratch (`~56 MiB`, HIP-Graph buffers + RoPE cache).
   - **Region 3 (Shared Dynamic Pool)**: Upward-growing KV cache & prefill staging (`demote-before-pack`), downward-growing Attention/MLP fixed slots — eliminating allocator fragmentation.
5. **Channel-Selective HIP Graph Decode (`m1_hip_engine.py`)**:
   - Single HIP Graph per KV binding controlled by a 36-byte device-side mode table (`d_layer_mode[36]`: `0=4b-all`, `1=attn68+mlp4`, `2=full-3axis`).
   - Active MLP layers execute a 4-bit Pass 1 (`gate/up`, `down`) and dynamically refine only the ~16% most sensitive channels in Pass 2 using `calibration` L1-mean SwiGLU Jacobian thresholds (`adaptive_weight/results/m1_rms_alpha.json`).
   - Fused KV4 Flash-Decoding (`m1_dattn_kv4_split_k`) uses a 256-entry 2-nibble `half2` LDS LUT, coalesced 64B `uint32_t` loads, native `fdot2` + DPP quad reductions, and O(1) parallel fp32 RoPE-delta outlier correction.

---

## Benchmark Results (Leak-Free 4k–32k)

All evaluations enforce machine-checked `verify_zero_leakage()` (`bench/datasets/bench_4k_32k_data.py`), blocking all calibration and development datasets across the 8-point grid `L ∈ {4k, 8k, 12k, 16k, 20k, 24k, 28k, 32k}`.

### Systems: Speed, Peak VRAM & Zero-Drift Trace (Suite D)

![Suite D Decode Latency and Peak VRAM](docs/figs/20261201/suite_d_speed_vram.png)

Cold-start single-GPU (`cuda:0`, AMD R9700) decode latency (`ms/tok`) and peak live allocated VRAM (`GiB`, `max(prefill, decode)`):

| L | `stock_fixed4` (bf16) | `hipgraph_f4` (bf16 / kv4) | `unified_12g` | `unified_10g` | `unified_9g` |
| ---: | :---: | :---: | :---: | :---: | :---: |
| **4k** | 11.75 ms · 6.80 G | 9.17 / 9.56 ms | 11.80 ms (**1.004×**) · 9.33 G *(bf16)* | 11.80 ms (**1.004×**) · 9.33 G *(bf16)* | 11.81 ms (**1.005×**) · 8.84 G *(bf16)* |
| **8k** | 12.80 ms · 7.60 G | 10.12 / 10.65 ms | 12.75 ms (**0.996×**) · 10.13 G *(bf16)* | 12.77 ms (**0.998×**) · 9.85 G *(bf16)* | 13.30 ms (**1.039×**) · 8.86 G *(kv4)* |
| **12k** | 13.69 ms · 8.32 G | 11.08 / 11.55 ms | 13.71 ms (**1.001×**) · 10.85 G *(bf16)* | 13.71 ms (**1.001×**) · 9.96 G *(bf16)* | 14.23 ms (**1.039×**) · 8.84 G *(kv4)* |
| **16k** | 14.69 ms · 9.04 G | 12.04 / 12.48 ms | 14.65 ms (**0.997×**) · 11.62 G *(bf16)* | 15.09 ms (**1.027×**) · 9.85 G *(kv4)* | 15.07 ms (**1.026×**) · 8.90 G *(kv4)* |
| **20k** | 15.66 ms · 9.83 G | 13.00 / 13.45 ms | 15.65 ms (**0.999×**) · 11.94 G *(bf16)* | 16.02 ms (**1.023×**) · 9.92 G *(kv4)* | 15.98 ms (**1.020×**) · 8.98 G *(kv4)* |
| **24k** | 16.63 ms · 10.63 G | 13.96 / 14.48 ms | 16.57 ms (**0.997×**) · 11.92 G *(bf16)* | 16.99 ms (**1.021×**) · 9.93 G *(kv4)* | 16.86 ms (**1.014×**) · 8.94 G *(kv4)* |
| **28k** | 17.62 ms · 11.43 G | 14.90 / 15.39 ms | 17.94 ms (**1.018×**) · 11.34 G *(kv4)* | 17.93 ms (**1.017×**) · 9.93 G *(kv4)* | 17.74 ms (**1.007×**) · 8.95 G *(kv4)* |
| **32k** | 18.57 ms · 12.23 G | 15.86 / 16.36 ms | 18.88 ms (**1.017×**) · 11.76 G *(kv4)* | 18.86 ms (**1.016×**) · 9.94 G *(kv4)* | 18.59 ms (**1.001×**) · 8.97 G *(kv4)* |

Mixed-length serving trace (`4k–32k`, `Suite D`):

| Budget | OOMs | Max Peak Alloc | Mean Transition | Transition % of Req | Alloc Drift | Gate |
| ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **12 GiB** | 0 | 11.971 GiB | 149.7 ms | 2.69% | **0 B** | PASS |
| **10 GiB** | 0 | 9.941 GiB | 218.2 ms | 3.66% | **0 B** | PASS |
| **9 GiB** | 0 | 8.986 GiB | 276.8 ms | 4.51% | **0 B** | PASS |

### OOD Accuracy & Decode-KL (Suites A1, A2, B, C)

![OOD Accuracy and Decode-KL](docs/figs/20261201/ood_accuracy_kl.png)

Pooled `4k–32k` coverage-penalized scores (infeasible/OOM items scored `0`; paired bootstrap 95% CI vs `fixed8_fp16`):

| Config | Suite A1 OOD `gutenberg_mv8` (n=512) | Suite A2 `vt` f1 (n=512, in-family) | Suite B OOD Decode-KL (n=256) | Suite B Top-1 Agree | Suite C `repobench-p` (n=200) | Suite C `narrativeqa` (n=100) | Suite C `musique` (n=100) | Suite C `gsm8k` (n=100) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fixed8_fp16` *(ref)* | 81.74% | 64.83 | 0.0000 | 100.0% | 51.48 | 26.43 | 30.56 | 96.0 |
| `fixed8_kv4` | 81.45% (-0.29) | 66.15 (+1.32) | 0.0021 (0.05×) | 97.9% | 53.52 | 27.03 | 30.23 | 94.0 |
| **`unified_12g`** | **81.59%** (-0.15, PASS) | **65.29** (+0.46, PASS) | **0.0041** (0.11×, PASS) | **96.8%** | **53.14** | **26.83** | **30.06** | 93.0 |
| **`unified_10g`** | **81.59%** (-0.15, PASS) | **65.65** (+0.83, PASS) | **0.0049** (0.13×, PASS) | **96.6%** | **53.44** | **27.12** | 29.83 | 93.0 |
| **`unified_9g`** | **81.59%** (-0.15, PASS) | **66.29** (+1.46, PASS) | **0.0059** (0.15×, PASS) | **96.3%** | **53.32** | **27.06** | **29.83** | 93.0 |
| `layer_only_10g` | 81.30% (-0.44, PASS) | 64.94 (+0.11, PASS) | 0.0057 (0.15×, PASS) | 97.3% | 52.47 | 26.75 | 30.55 | 96.0 |
| `layer_only_9g` | 71.58% *(448/512, OOM)* | 56.81 *(448/512, OOM)* | 0.0090* (0.24×, FAIL) | 95.8% | 51.77 *(192/200)* | 10.12 *(44/100)* | 29.90 | 96.0 |
| `tau0_kv4` | 80.54% (-1.20, FAIL) | 63.74 (-1.09, FAIL) | 0.0382 (1.00×, FAIL) | 90.6% | 52.70 | 26.44 | 29.05 | 94.0 |
| `fixed4_kv4` | 70.21% (-11.52, FAIL) | 63.89 (-0.94, FAIL) | 0.0562 (1.47×, FAIL) | 88.9% | 53.38 | 26.75 | 30.58 | 91.0 |

---

## Repository Layout

```text
adaptive_weight/
  bit_selector.py         # 4-tier bit & KV format selector (Decisions 2, 6, 7–10)
  unified_arena.py        # 3-region static VRAM arena (zero fragmentation, Decision 11)
  unified_runtime.py      # Request lifecycle orchestration (prefill streaming + promote/demote + decode)
  m1_hip_engine.py        # ROCm/HIP Graph decode engine (fused KV4 Flash-Decoding, Pass 1/2 MLP refine)
  prefill_stream.py       # Layer-by-layer 8-bit prefill streaming from pinned host shadow copy
  kv_packed.py            # Packed nuq4-o1p KV cache + outlier extraction
  nested_kernels.py       # Nested MatGPTQ HIP GEMV/dequant kernels
  nested_linear.py        # Nested linear layer abstraction
  cold_start.py           # Cold model & host-shadow loader
  calibration/            # Offline calibration scripts (calib mix, decode layer KL, group probe)
  results/                # Tracked small calibration JSONs (calib_top.json, m1_rms_alpha.json)
bench/
  datasets/               # Leak-free 4k–32k data builders + verify_zero_leakage()
  run/                    # Benchmark runners (bench_4k_32k.py, ceiling/longbench/short evals)
docs/
  intent.md               # Architecture & benchmark design intent (Decisions 1–12)
  figs/20261201/          # Published benchmark figures
dictionary.md             # Project glossary (Korean)
progress.md               # Chronological experiment & engineering log (Korean)
```

---

## Reproduce

Requires a ROCm PyTorch environment (`gfx1201` / R9700 or compatible AMD GPU), `Qwen3-8B-MatGPTQ-843` weights under `quantized/`, and KV4 calibration stats (`adaptive_weight/results/kvq_calib_843_w8.pt`). Tracked small calibration files (`adaptive_weight/results/calib_top.json`, `adaptive_weight/results/m1_rms_alpha.json`) are included in the repository.

```bash
# 1. Inspect allocator decisions across 4k–32k for 9 / 10 / 12 GiB
python3 adaptive_weight/bit_selector.py unified-table

# 2. CPU preflight: build leak-free 4k–32k datasets & run verify_zero_leakage()
python3 bench/run/bench_4k_32k.py preflight --out-dir adaptive_weight/results/bench_4k_32k_run

# 3. Suite D: cold-start single-GPU throughput grid (4k–32k) + mixed-length serving trace
HIP_VISIBLE_DEVICES=0 python3 bench/run/bench_4k_32k.py run-systems \
  --out-dir adaptive_weight/results/bench_4k_32k_run \
  --trace-requests 20

# 4. Suites A1/A2/B/C: OOD & in-family accuracy + Gutenberg Decode-KL
HIP_VISIBLE_DEVICES=0 python3 bench/run/bench_4k_32k.py run-accuracy \
  --out-dir adaptive_weight/results/bench_4k_32k_run \
  --suites A1,A2,B,C

# 5. Summarize with paired bootstrap non-inferiority & coverage-penalized gates
python3 bench/run/bench_4k_32k.py summarize --out-dir adaptive_weight/results/bench_4k_32k_run
```

Module-level details live in [`adaptive_weight/README.md`](adaptive_weight/README.md) and [`docs/intent.md`](docs/intent.md).
