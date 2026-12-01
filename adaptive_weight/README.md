# `adaptive_weight`

Runtime `allocator`, 8-bit prefill streaming, packed `nuq4-o1p` KV cache, and ROCm/HIP Graph decode engine for **Qwen3-8B-MatGPTQ-843** (`4k–32k` under `9 / 10 / 12 GiB` single-GPU VRAM budgets).

See the repository root [`README.md`](../README.md) for benchmark results and [`docs/intent.md`](../docs/intent.md) for architecture decisions (Decisions 1–12).

## Core Modules

| File | Role |
| --- | --- |
| `bit_selector.py` | 4-tier bit & KV format selector (`LoadUnifiedCalib`, `UnifiedNeed`, `SelectUnified`) |
| `unified_arena.py` | 3-region static VRAM arena (Fixed Base, Fixed Decode Scratch, Shared Dynamic Pool) |
| `unified_runtime.py` | End-to-end request lifecycle (`UnifiedRuntime`: prefill streaming, promote/demote, HIP Graph decode) |
| `m1_hip_engine.py` | ROCm/HIP Graph decode engine (fused KV4 Flash-Decoding, fused RMSNorm+GEMV, Pass 1/2 channel-selective MLP refine, nested W8 two-stage `lm_head`) |
| `prefill_stream.py` | Layerwise 8-bit prefill streaming from pinned host shadow copy (`LayerHooks`, `keep_resident`) |
| `kv_packed.py` | Packed `nuq4-o1p` KV cache with top-1% fp16 outliers (`KVPacker`, `ArenaPackedKVCache`) |
| `kv_prealloc.py` | Preallocated FP16/BF16 KV cache (`PreallocCache`) |
| `kv_quant_sim.py` | Simulated KV quantizer & calibration loader (`LoadQuantizer`) |
| `nested_kernels.py` | Nested MatGPTQ HIP GEMV / dequant kernels |
| `nested_linear.py` | Nested W8/W4/W3 linear layer wrapper |
| `decode_attn.py` / `decode_step.py` | Baseline decode attention & step path |
| `cold_start.py` / `transition.py` | Cold weight loader, pinned host shadow copy, and layer promote/demote helpers |
| `budget_table.py` / `prefill_mlp.py` | Memory model helpers & chunked prefill MLP |

## Calibration (`calibration/` & `results/`)

| Path | Role |
| --- | --- |
| `calibration/build_calib_mix.py` | Builds leakage-tracked calibration/heldout prompt mix (`calib_mix_v1`) |
| `calibration/decode_layer_kl.py` | Measures per-layer decode KL (`8 → 4`) to produce `results/calib_top.json` |
| `calibration/build_nested_layer_rank.py` | Computes MatGPTQ 8→4 layer rank (`results/layer_rank_matgptq843_8to4.json`) |
| `calibration/calib_group_probe.py` | Group task probe for layer ordering correction |
| `results/calib_top.json` | Tracked per-layer decode KL ranking used by `bit_selector.py` |
| `results/m1_rms_alpha.json` | Tracked per-layer L1-mean SwiGLU Jacobian thresholds (`alpha_g, alpha_u, alpha_d`) used by `m1_hip_engine.py` |

## Quick Commands

```bash
# Print 4k–32k unified allocator plan table for 9 / 10 / 12 GiB
python3 adaptive_weight/bit_selector.py unified-table

# Pick a single operating point
python3 adaptive_weight/bit_selector.py unified-pick --budget 9 --prompt 32768 --max-new 128

# Run Suite D cold-start grid + mixed-length trace
HIP_VISIBLE_DEVICES=0 python3 bench/run/bench_4k_32k.py run-systems \
  --out-dir adaptive_weight/results/bench_4k_32k_run \
  --trace-requests 20
```
