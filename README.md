# Adaptive-Weight

[English](README.md) | [한국어](README.ko.md)

**W8A16 accuracy at W4A16 speed** under tight single-GPU VRAM budgets (`9 / 10 / 12 GiB`) across `4k–32k` context lengths.

Instead of locking weights to fixed `W4A16` (where long-context retrieval collapses) or running `W8A16` (which hits `15.5 GiB` at `32k` and decodes `1.3×–1.5×` slower), Adaptive-Weight combines nested MatGPTQ (`8 → 6 / 4` bit) bitplanes, 8-bit prefill streaming, a budgeted `allocator` (KV-first 4-bit compression + layer-wise MLP/Attention demotion in a zero-fragmentation static arena), and channel-selective 4→8-bit MLP decode refinement inside a single HIP Graph.

Stack: **Qwen3-8B-MatGPTQ-843** (`36` layers, $H=4096$, $I=12288$, $n_q=32$, $n_{kv}=8$, $d_h=128$, $V=151{,}936$, FP16 activations) on a single **AMD Radeon AI PRO R9700** (`gfx1201`, ROCm, cold start).

---

## Idea

| Metric (`4k–32k`, Qwen3-8B) | **Adaptive-Weight (`9 / 10 / 12 GiB`)** | **W4A16 (`fixed4`)** | **W8A16 (`fixed8`)** |
| --- | --- | --- | --- |
| **Peak VRAM @ 4k → 32k** | **8.84 → 8.97 GiB** (`9G`) · **9.33 → 9.94 GiB** (`10G`) · **9.33 → 11.76 GiB** (`12G`) | 6.80 → 12.23 GiB *(fp16 KV)* | 10.08 → 15.50 GiB *(OOM in 9–12G)* |
| **Decode speed @ 4k** | **84.7–84.8 tok/s** (`11.80–11.81 ms/tok`, **1.46× vs W8**) | 85.1 tok/s (`11.75 ms/tok`) | 58.1 tok/s (`17.22 ms/tok`) |
| **Decode speed @ 32k** | **53.0–53.8 tok/s** (`18.59–18.88 ms/tok`, **1.27×–1.29× vs W8**) | 53.9 tok/s (`18.57 ms/tok`) | 41.7 tok/s (`24.00 ms/tok`) |
| **OOD `gutenberg_mv8` (pooled, n=512)** | **81.59%** (`-0.15 pp` vs W8, PASS) | 70.36% *(fp16)* / 70.21% *(kv4)* | 81.74% *(ref)* |
| **OOD `gutenberg_mv8` @ 32k** | **75.39%** (`-1.17 pp` vs W8) | 42.38% *(fp16)* / 43.55% *(kv4)* | 76.56% *(ref)* |
| **OOD Decode-KL (Gutenberg, n=256)** | **0.0041–0.0059 nats** (Top-1 **96.3%–96.8%**) | 0.0552 / 0.0562 nats (88.9%) | 0.0000 nats (100.0%) |
| **OOMs / Alloc drift (`9–12 GiB`)** | **0 OOMs / 0 B drift** | OOM @ 16k+ (`9G`), 24k+ (`10G`), 32k (`12G`) | OOM @ 4k+ (`9G`/`10G`), 16k+ (`12G`) |

---

## Mechanism

### 1. Nested Bitplane Weights (`8 → 6 / 4` bit) & Zero-Point-Free Delta

Each quantized weight $q_8 \in \{0,\dots,255\}$ (group size $G=128$, scale $s$, zero-point $z$) is stored as a resident upper 4-bit plane $q_4 = \lfloor q_8 / 16 \rfloor$ plus a lower 4-bit plane $r_4 = q_8 \bmod 16$ kept in a pinned host RAM shadow copy (`3.234 GiB`). Dequantization at 8-bit, 6-bit (`Q/O` projection, top 2 bits $r_{2,\mathrm{hi}} = \lfloor r_4 / 4 \rfloor$), and 4-bit is:

```math
W_8 = s\,(16 q_4 + r_4 - z), \qquad
W_6 = s\,(16 q_4 + 4 r_{2,\mathrm{hi}} + 1.5 - z), \qquad
W_4 = s\,(16 q_4 + 7.5 - z)
```

Subtracting $W_4$ from $W_8$ cancels the zero-point $z$ exactly, so 4→8-bit refinement only reads $r_4$ and $s$:

```math
\Delta W_{4\to 8} = W_8 - W_4 = s\,(r_4 - 7.5)
```

In decode VRAM, `q_proj` and `o_proj` permanently drop their lowest 2-bit plane (`-0.281 GiB`), and the FP16 `lm_head` (`1.159 GiB`) is replaced by a nested RTN 8-bit two-stage `lm_head` (`0.598 GiB`, `-0.562 GiB`): Stage 1 scores all $V = 151{,}936$ rows in 4-bit with fused block top-4 selection (`512` candidates), and Stage 2 adds the 4→8-bit delta on those `512` candidates before argmax.

### 2. Budgeted `allocator` (8-Bit Prefill Streaming + 4-Tier Bit Selection)

Every request prefills all $N = 36$ layers at full 8-bit by streaming each non-resident layer's low 4-bit segment ($S_{\mathrm{seg}} = 92\text{ MiB}$) from pinned host RAM just before execution and releasing it immediately after. For VRAM budget $B$, prompt length $L$, and generation length $M$ ($T = L + M + 8$), peak live prefill and decode footprints are:

```math
V_{\mathrm{pre}}(L, M, \mathrm{kv}, m_A^{\mathrm{pre}}, m_M^{\mathrm{pre}}) =
V_{\mathrm{base}} + V_{\mathrm{kv}}(L, M, \mathrm{kv}) + V_{\mathrm{act}}(L) + V_{\mathrm{tmp}}(\mathrm{kv}) + m_A^{\mathrm{pre}} S_A + m_M^{\mathrm{pre}} S_M
```

```math
V_{\mathrm{dec}}(L, M, \mathrm{kv}, m_A, m_M) =
V_{\mathrm{base}} + V_{\mathrm{kv}}(L, M, \mathrm{kv}) + m_A S_A + m_M S_M
```

where $V_{\mathrm{base}} = 5.30\text{ GiB}$ (4-bit weights + nested W8 `lm_head` + decode scratch/metadata), $S_A = 12\text{ MiB/layer}$ (Attention `Q/O` 6-bit + `K/V` 8-bit), $S_M = 72\text{ MiB/layer}$ (MLP low 4-bit), and $V_{\mathrm{kv}}$ uses `147,456 B/tok` for FP16 KV or `41,164 B/tok` for packed `nuq4-o1p` (KVQuant-style 4-bit + top-1% FP16 outliers).

At request start, the bit selector (`adaptive_weight/bit_selector.py`) resolves $(\mathrm{kv}, m_A, m_M)$ in 4 tiers:

1. **Tier 1 (KV-First)**: Keep $\mathrm{kv} = \mathrm{fp16}$ iff $V_{\mathrm{pre}}(L,M,\mathrm{fp16},0,0) \le B$ and $V_{\mathrm{dec}}(L,M,\mathrm{fp16},36,36) \le B$; otherwise switch KV to packed `nuq4-o1p` before demoting any weight layer.
2. **Tier 2a (MLP Demotion)**: Keep all $m_A = 36$ Attention layers at 6/8-bit and retain as many MLP low-4-bit layers as fit:
   ```math
   m_M = \mathrm{clamp}\!\left(\left\lfloor \frac{B - V_{\mathrm{dec}}(L, M, \mathrm{kv}, 36, 0)}{S_M} \right\rfloor,\; 0,\; 36\right)
   ```
3. **Tier 2b (Attention Demotion)**: Only if $m_M = 0$ still exceeds $B$, demote Attention low bits to
   ```math
   m_A = \mathrm{clamp}\!\left(\left\lfloor \frac{B - V_{\mathrm{dec}}(L, M, \mathrm{kv}, 0, 0)}{S_A} \right\rfloor,\; 0,\; 36\right)
   ```
4. **Prefill Residency**: Keep $(m_A^{\mathrm{pre}}, m_M^{\mathrm{pre}})$ layers resident across prefill so only evicted layers stream from host RAM; layers are ranked by offline `calibration` decode-KL sensitivity (`adaptive_weight/results/calib_top.json`).

All tensors live inside a 3-region static `UnifiedArena` (`unified_arena.py`: Region 1 Fixed Base, Region 2 Decode Scratch, Region 3 Shared Dynamic Pool with upward KV/staging and downward Attention/MLP fixed slots), eliminating allocator fragmentation (`0 B` drift).

### 3. Channel-Selective 4→8-Bit MLP Decode (SwiGLU Jacobian Gate)

Reading all 8-bit MLP weights during decode costs full `W8A16` bandwidth (`~17–24 ms/tok`). Instead, each active MLP layer (`d_layer_mode[l] == 2`) runs a fast 4-bit Pass 1 to obtain $(g_4, u_4) \in \mathbb{R}^I$ and then refines only the ~16% most sensitive channels in Pass 2 using `down_proj` column norms $c_j = \|W_{\mathrm{down}, :, j}\|_2$ and per-layer `calibration` thresholds $(\alpha_g, \alpha_u, \alpha_d)$ (`adaptive_weight/results/m1_rms_alpha.json`):

```math
s_j^{(g)} = \left|\mathrm{SiLU}'(g_{4,j})\right| \cdot |u_{4,j}| \cdot c_j \;\ge\; \frac{\alpha_g}{I}\sum_{i=1}^{I} s_i^{(g)}, \qquad
s_j^{(u)} = \left|\mathrm{SiLU}(g_{4,j})\right| \cdot c_j \;\ge\; \frac{\alpha_u}{I}\sum_{i=1}^{I} s_i^{(u)}
```

```math
h_j = \mathrm{SiLU}(g_j)\,u_j, \qquad
s_j^{(d)} = |h_j| \cdot c_j \;\ge\; \frac{\alpha_d}{I}\sum_{i=1}^{I} s_i^{(d)}
```

Selected rows of `gate`/`up` and columns of `down` add $\Delta W_{4\to 8} x = s\,(r_4 - 7.5)\,x$ in a fused HIP kernel. The entire 36-layer decode step (including fused `nuq4-o1p` Flash-Decoding and two-stage `lm_head`) executes inside a single HIP Graph controlled by the 36-byte device table `d_layer_mode[36]` (`0`: 4-bit all, `1`: Attn 6/8-bit + MLP 4-bit, `2`: full 3-axis).

---

## Calibration & Knobs

Model-specific `calibration` is built once per checkpoint and consumed by the `allocator` and decode engine:

| Input / Knob | Role | Source / Default (`Qwen3-8B`) |
| --- | --- | --- |
| `calib_top.json` | Layer keep/demotion order (`decode_layer_kl`) | `adaptive_weight/results/calib_top.json` (tracked) |
| `m1_rms_alpha.json` | Per-layer SwiGLU Jacobian thresholds $(\alpha_g, \alpha_u, \alpha_d)$ | `adaptive_weight/results/m1_rms_alpha.json` (mean `1.91 / 1.37 / 1.70`, ~16% channels) |
| `kvq_calib_843_w8.pt` | `nuq4-o1p` non-uniform 4-bit KV centroids & outlier thresholds | `adaptive_weight/results/kvq_calib_843_w8.pt` |
| Memory trace (`V_act`, `V_base`) | Piecewise-linear prefill activation & base footprint model | `bit_selector.py` (`LoadUnifiedCalib`) |
| `budget_gib` ($B$) | Hard live-allocated VRAM cap (`9 / 10 / 12 GiB`) | CLI `--budgets` / `bit_selector.py unified-pick` |

---

## Results: Adaptive-Weight vs W4A16 vs W8A16

All evaluations run on the 8-point grid $L \in \{4\text{k}, 8\text{k}, 12\text{k}, 16\text{k}, 20\text{k}, 24\text{k}, 28\text{k}, 32\text{k}\}$ with machine-checked `verify_zero_leakage()` (`bench/datasets/bench_4k_32k_data.py`) blocking every calibration and development dataset.

### Speed & VRAM (`4k–32k`, Suite D)

![Adaptive-Weight vs W4A16 and W8A16 Decode Throughput and Peak VRAM](docs/figs/20261201/suite_d_speed_vram.png)

Single-GPU (`cuda:0`, AMD R9700) cold-start decode throughput (`tok/s` · `ms/tok`) and peak live allocated VRAM (`GiB`, $\max(\text{prefill}, \text{decode})$):

| L | **W8A16** (`fixed8_fp16`) | **W4A16** (`fixed4_fp16`) | **Adaptive `12 GiB`** | **Adaptive `10 GiB`** | **Adaptive `9 GiB`** |
| ---: | :---: | :---: | :---: | :---: | :---: |
| **4k** | 58.1 tok/s (`17.22 ms`) · 10.08 G | 85.1 tok/s (`11.75 ms`) · 6.80 G | **84.8 tok/s** (`11.80 ms`) · 9.33 G *(fp16)* | **84.8 tok/s** (`11.80 ms`) · 9.33 G *(fp16)* | **84.7 tok/s** (`11.81 ms`) · 8.84 G *(fp16)* |
| **8k** | 54.9 tok/s (`18.22 ms`) · 10.87 G | 78.1 tok/s (`12.80 ms`) · 7.60 G | **78.4 tok/s** (`12.75 ms`) · 10.13 G *(fp16)* | **78.3 tok/s** (`12.77 ms`) · 9.85 G *(fp16)* | **75.2 tok/s** (`13.30 ms`) · 8.86 G *(kv4)* |
| **12k** | 52.1 tok/s (`19.19 ms`) · 11.59 G | 73.0 tok/s (`13.69 ms`) · 8.32 G | **72.9 tok/s** (`13.71 ms`) · 10.85 G *(fp16)* | **73.0 tok/s** (`13.71 ms`) · 9.96 G *(fp16)* | **70.3 tok/s** (`14.23 ms`) · 8.84 G *(kv4)* |
| **16k** | 49.6 tok/s (`20.16 ms`) · 12.32 G | 68.1 tok/s (`14.69 ms`) · 9.04 G | **68.3 tok/s** (`14.65 ms`) · 11.62 G *(fp16)* | **66.3 tok/s** (`15.09 ms`) · 9.85 G *(kv4)* | **66.4 tok/s** (`15.07 ms`) · 8.90 G *(kv4)* |
| **20k** | 47.4 tok/s (`21.11 ms`) · 13.10 G | 63.9 tok/s (`15.66 ms`) · 9.83 G | **63.9 tok/s** (`15.65 ms`) · 11.94 G *(fp16)* | **62.4 tok/s** (`16.02 ms`) · 9.92 G *(kv4)* | **62.6 tok/s** (`15.98 ms`) · 8.98 G *(kv4)* |
| **24k** | 45.3 tok/s (`22.06 ms`) · 13.90 G | 60.1 tok/s (`16.63 ms`) · 10.63 G | **60.3 tok/s** (`16.57 ms`) · 11.92 G *(fp16)* | **58.9 tok/s** (`16.99 ms`) · 9.93 G *(kv4)* | **59.3 tok/s** (`16.86 ms`) · 8.94 G *(kv4)* |
| **28k** | 43.4 tok/s (`23.05 ms`) · 14.70 G | 56.8 tok/s (`17.62 ms`) · 11.43 G | **55.7 tok/s** (`17.94 ms`) · 11.34 G *(kv4)* | **55.8 tok/s** (`17.93 ms`) · 9.93 G *(kv4)* | **56.4 tok/s** (`17.74 ms`) · 8.95 G *(kv4)* |
| **32k** | 41.7 tok/s (`24.00 ms`) · 15.50 G | 53.9 tok/s (`18.57 ms`) · 12.23 G | **53.0 tok/s** (`18.88 ms`) · 11.76 G *(kv4)* | **53.0 tok/s** (`18.86 ms`) · 9.94 G *(kv4)* | **53.8 tok/s** (`18.59 ms`) · 8.97 G *(kv4)* |

- Across all 24 `(L, B)` points, Adaptive-Weight runs at **0.996×–1.039×** of stock `W4A16` latency (`24/24 PASS <= 1.05×` gate) and **1.27×–1.46× faster than `W8A16`**. (On the same HIP Graph engine, `hipgraph_fixed4` runs at `9.17–15.86 ms/tok` for fp16 KV and `9.56–16.36 ms/tok` for KV4.)
- Mixed-length serving trace (`4k–32k`, `n=20`): **0 OOMs**, max peak **`11.971 / 9.941 / 8.986 GiB`**, mean layer transition **`149.7 / 218.2 / 276.8 ms`** (`2.69%–4.51%` of request), **`0 B` allocation drift** (`3/3 PASS`).

### Accuracy & OOD Decode-KL (Suites A1, A2, B, C)

![Adaptive-Weight vs W4A16 and W8A16 OOD Accuracy and Decode-KL](docs/figs/20261201/ood_accuracy_kl.png)

Pooled `4k–32k` coverage-penalized scores (infeasible/OOM items scored `0`; paired bootstrap 95% CI vs `W8A16`):

| Config | OOD `gutenberg_mv8` Pooled (n=512) | OOD `gutenberg_mv8` @ 32k | `vt` f1 (n=512, in-family) | OOD Decode-KL (n=256) | Top-1 Agree | `repobench-p` (n=200) | `narrativeqa` (n=100) | `musique` (n=100) | `gsm8k` (n=100) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **W8A16** (`fixed8_fp16`, *ref*) | 81.74% | 76.56% | 64.83 | 0.0000 | 100.0% | 51.48 | 26.43 | 30.56 | 96.0 |
| **W8A16 + KV4** (`fixed8_kv4`) | 81.45% (-0.29) | 76.56% | 66.15 | 0.0021 | 97.9% | 53.52 | 27.03 | 30.23 | 94.0 |
| **Adaptive `12 GiB`** | **81.59%** (-0.15, PASS) | **75.39%** | **65.29** (PASS) | **0.0041** (PASS) | **96.8%** | **53.14** | **26.83** | **30.06** | 93.0 |
| **Adaptive `10 GiB`** | **81.59%** (-0.15, PASS) | **75.39%** | **65.65** (PASS) | **0.0049** (PASS) | **96.6%** | **53.44** | **27.12** | **29.83** | 93.0 |
| **Adaptive `9 GiB`** | **81.59%** (-0.15, PASS) | **75.39%** | **66.29** (PASS) | **0.0059** (PASS) | **96.3%** | **53.32** | **27.06** | **29.83** | 93.0 |
| `layer_only_9g` *(ablation)* | 71.58% *(OOM @ 32k)* | 0.00% *(OOM)* | 56.81 *(OOM)* | 0.0090* (FAIL) | 95.8% | 51.77 *(192/200)* | 10.12 *(44/100)* | 29.90 | 96.0 |
| `tau0_kv4` *(8b pre, 4b dec)* | 80.54% (-1.20, FAIL) | 73.05% | 63.74 (FAIL) | 0.0382 (FAIL) | 90.6% | 52.70 | 26.44 | 29.05 | 94.0 |
| **W4A16** (`fixed4_fp16`) | 70.36% (-11.38, FAIL) | **42.38%** | 63.76 (FAIL) | 0.0552 (FAIL) | 88.9% | 52.16 | 26.37 | 31.73 | 92.0 |
| **W4A16 + KV4** (`fixed4_kv4`) | 70.21% (-11.52, FAIL) | **43.55%** | 63.89 (FAIL) | 0.0562 (FAIL) | 88.9% | 53.38 | 26.75 | 30.58 | 91.0 |

---

## Reproduce

Requires a ROCm PyTorch environment (`gfx1201` / R9700 or compatible AMD GPU), `Qwen3-8B-MatGPTQ-843` weights under `quantized/`, and `adaptive_weight/results/kvq_calib_843_w8.pt`. Tracked small `calibration` files (`calib_top.json`, `m1_rms_alpha.json`) are included in the repository.

```bash
# 1. Inspect allocator decisions across 4k–32k for 9 / 10 / 12 GiB
python3 adaptive_weight/bit_selector.py unified-table --phase 2 --max-new 128

# 2. CPU preflight: build leak-free 4k–32k datasets & run verify_zero_leakage()
python3 bench/run/bench_4k_32k.py preflight --out-dir adaptive_weight/results/bench_4k_32k_run

# 3. Suite D: cold-start single-GPU speed & VRAM grid (4k–32k) + mixed-length trace
HIP_VISIBLE_DEVICES=0 python3 bench/run/bench_4k_32k.py run-systems \
  --out-dir adaptive_weight/results/bench_4k_32k_run --trace-requests 20

# 4. Suites A1/A2/B/C: OOD & in-family accuracy + Gutenberg Decode-KL
HIP_VISIBLE_DEVICES=0 python3 bench/run/bench_4k_32k.py run-accuracy \
  --out-dir adaptive_weight/results/bench_4k_32k_run --suites A1,A2,B,C

# 5. Summarize with paired bootstrap non-inferiority & coverage-penalized gates
python3 bench/run/bench_4k_32k.py summarize --out-dir adaptive_weight/results/bench_4k_32k_run
```

## Repository Layout

- `adaptive_weight/`: `bit_selector.py` (4-tier bit selector), `unified_arena.py` (3-region static arena), `unified_runtime.py` (request orchestration), `m1_hip_engine.py` (HIP Graph decode + fused KV4 Flash-Decoding + Pass 1/2 MLP refine), `prefill_stream.py` (8-bit prefill streaming), `kv_packed.py` (`nuq4-o1p`), `calibration/`, `results/`.
- `bench/`: leak-free `4k–32k` dataset builders (`bench/datasets/`) and benchmark runners (`bench/run/bench_4k_32k.py`).
- Docs: [`adaptive_weight/README.md`](adaptive_weight/README.md) · [`docs/intent.md`](docs/intent.md) · [`dictionary.md`](dictionary.md) · [`progress.md`](progress.md).
