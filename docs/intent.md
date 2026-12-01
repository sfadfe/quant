# Design Intent: Unified Layer + Bit + Channel Allocator & Leak-Free 4k–32k Benchmark

Target model: `Qwen3-8B-MatGPTQ-843` (`36` layers, `H=4096`, `I=12288`, `nq=32`, `nkv=8`, `hd=128`, `V=151936`, `GROUP=128`, `fp16`). Hardware: `2× AMD Radeon AI PRO R9700` (`gfx1201`, ROCm), targeting single-GPU on-device budgets (`9, 10, 12 GiB`).

## Decisions

### Allocator & Decode Engine (Decisions 1–11)
- **Decision 1**: KV cache uses KVQuant-style 4-bit quantization with top-1% outliers in fp16 (`nuq4-o1p`).
- **Decision 2**: Under VRAM pressure, compress KV to 4-bit before demoting weight precision.
- **Decision 3 (11/30 revision)**: Prefill runs all 36 layers at full 8-bit by streaming each layer's low 4-bit segment (`92 MiB`) from a pinned host RAM shadow copy just before execution and releasing it immediately after. Budget governs decode precision.
- **Decision 4**: Evaluate tight VRAM budgets `9 GiB`, `10 GiB`, and `12 GiB` (plus optional `8 GiB` stress test).
- **Decision 5**: Judge budget compliance by live tensor allocation (`alloc`), eliminating fragmentation via a static arena (`reserved` logged as reference).
- **Decision 6**: Requests `<= 4k` may apply zero-detected-loss speed optimizations even with spare VRAM; requests `> 4k` use spare VRAM to maximize quality up to the target operating point.
- **Decision 7**: Permanently reclaim unread low bits from decode VRAM: replace FP16 `lm_head` (`1.159 GiB`) with nested RTN 8-bit Two-Stage `lm_head` (`q4_hi` top-512 shortlist + `q4_lo` refine + argmax, `0.598 GiB`, `-0.562 GiB`) and omit `q_proj`/`o_proj` lowest 2-bit plane `f3_lo` (`-0.281 GiB` across 36 layers). With `+0.030 GiB` decode metadata (`down_scale_T` + `cnorm_orig/perm`), Fixed Base drops from `5.777 GiB` to `5.245 GiB` and full 36-layer decode footprint drops from `9.012 GiB` to `8.199 GiB` (`8.202 GiB` measured, `-0.813 GiB`).
- **Decision 8**: Active MLP layers run 4-bit Pass 1 (`gate/up`, `down`), then dynamically refine only the ~16% most sensitive channels via 4→8-bit delta Pass 2 gated by per-layer L1-mean SwiGLU Jacobian thresholds (`alpha_g, alpha_u, alpha_d` in `calibration`). GPU `seg2_0` is replaced (never duplicated) with decode-native layouts (`gate/up` contiguous `f3_nib`, `down` column-major `f3_col`).
- **Decision 9**: Extend `bit_selector` under budget `B` to 4 levels:
  1. Fixed Base (`5.245 GiB`, always-on: 4-bit weights, Nested W8 `lm_head`, metadata; `q/o f3_lo` omitted).
  2. Tier 1 (KV-first, Decision 2): Keep KV `fp16` (`147,456 B/tok`) iff both `prefill_need` and `decode_need` fit all 36 layers `<= B`; else switch KV to packed `nuq4-o1p` (`40,732 B/tok`, fixing `kv_packed.py:101` `2× n_vout` undercount). Never keep fp16 KV while demoting weight layers.
  3. Tier 2a (MLP demotion): Demote MLP low-4b (`72 MiB/layer`) first in ascending `decode_layer_kl` sensitivity order (`calib_top.json` `ranked_layers` reversed), keeping all 36 Attention `Q/O=6b, K/V=8b` (`12 MiB/layer`, `422 MiB` total).
  4. Tier 2b (Attention demotion): Demote Attention low-bits (`12 MiB/layer`) to 4-bit only after all 36 MLP low-4b segments are evicted.
- **Decision 10**: Coordinate prefill-peak vs decode residency: evict only resident MLP layers above `m_pre` before prefill, pass `keep_resident` to `LayerHooks` so resident layers skip redundant staging/eviction, maintain `demote-before-pack` (`92 MiB` staging released before `120 MiB` KV4 pack temp), and promote up to `m_dec` MLP layers after prefill (`9 GiB @ 32k`: `m_dec=27` in Phase 1 / `29` in Phase 2 + all 36 Attention; `10 GiB 4k–32k`: all 36 layers).
- **Decision 11**: Use a 3-region static arena (`UnifiedArena`: Fixed Base, Fixed Decode Scratch ~36 MiB, Shared Dynamic Pool with upward KV/Phase-1 `sk/sv`+`ok/ov`/prefill staging and downward Attention/MLP fixed slots) for zero fragmentation from Phase 1. Execute decode with one HIP Graph per KV binding controlled by device-side `d_layer_mode[36]` (`0=4b-all, 1=attn68+mlp4, 2=full-3axis`), guarding every Tier 2a/2b pointer dereference on `*d_lmode`.

### Leak-Free 4k–32k Benchmark (Decision 12 / B1–B6)
- **Decision B1**: Exact 8-point grid `L ∈ {4096, 8192, 12288, 16384, 20480, 24576, 28672, 32768}` (prompt within `[L-64, L]`).
- **Decision B2**: Machine-checked `verify_zero_leakage()` blocking FineWeb-Edu, DCLM, `lcc`/`lcc_e`, `niah_mk`, Wikitext-2, `calib_mix_v1/heldout` (512 items), `hotpotqa_e`, `2wikimqa_e`, `gov_report_e`, `vt` (`0..799, 1000..1009, 20000..20063`), and `bench_short_eval` GSM8K (500 items).
- **Decision B3**: Multi-token decode discriminators only (no 1-token prefill-masked tasks, no ROUGE-L summarization).
- **Decision B4**: 4 suites with strict OOD vs in-family separation:
  - Suite A1 (Primary OOD): `gutenberg_mv8` (`60000..60199`, 8 keys in untouched Project Gutenberg books, `n=200/L`, `max_new=96`).
  - Suite A2 (In-family regression check, NOT OOD): `vt` (`50000..50199`, `n=200/L`, `max_new=64`, all 7 metrics).
  - Suite B (OOD continuous Decode-KL): 100% Project Gutenberg (`n=64/L`, 512 unique untouched books `>= 33k` tok, `128`-tok teacher-forced KL/ΔNLL + `64`-tok greedy prefix match).
  - Suite C (Real Public OOD): `repobench-p` clean union (non-E 489 + untouched `_e >16k`), `narrativeqa` (200), `musique` (200), `gsm8k_clean` (300 from untouched 819).
- **Decision B5**: Evaluate `fixed8`, `fixed4`, `tau0`, `layer_only_allocator`, and `unified_allocator` with explicitly matched/deployed KV formats (`fp16` and `nuq4-o1p`). Score infeasible/OOM points explicitly as `infeasible_oom` with both feasible-intersection accuracy and coverage-penalized score. Suite D runs cold-started on single exclusive `cuda:0` (8-length throughput + 100-request mixed-length serving trace with zero-drift check).
- **Decision B6**: Paired bootstrap (`10,000` resamples, seed `0`, 95% CI) **non-inferiority** (`CI lower >= -δ`, `δ = 1.5 pp` at `10/12 GiB`, `2.5 pp` at `9 GiB`) on pooled 8-length primary endpoints (controlling multiplicity) + secondary per-length breakdown; superiority (`CI lower > 0`) over `fixed4`/`tau0`; Suite B `KL <= 0.15× tau0` (`0.25×` at `9 GiB @ 32k`); Suite D `decode_ms_per_tok <= 1.05×` stock `fixed4` (matched KV format), `0` OOMs across `4k–32k` at `9/10/12 GiB`.

## Implementation Branch Points
1. **Host Shadow**: Single pinned host shadow (`3.234 GiB`, standard `seg2_0`) compatible with `cold_start.load_cold` and exact 8-bit prefill streaming; repack decode-native layouts on GPU during promotion (`<0.2 ms/layer`, zero host RAM duplication).
2. **Demotion Order**: `decode_layer_kl` ascending (`calib_top.json` `ranked_layers` reversed) for Tier 2a/2b.
3. **KV4 Path**: Phase 1 places all `PackedLayer` tensors + `sk/sv` + `ok/ov` inside Region 3 (`UnifiedArena`) for zero-fragmentation accuracy/VRAM proof; Phase 2 adds fused KV4 Flash-Decoding inside `m1_dattn_split_k` to eliminate `sk/sv` (`128 MiB @ 32k`) and per-step fp16 expansion.
4. **Decoder Isolation**: Dedicated `adaptive_weight/m1_hip_engine.py` alongside `decode_step.py` so `nested_linear.py` and baseline prefill remain bit-exact.
5. **Prefill `y_0`**: Computed via Nested W8 `lm_head` once FP16 `lm_head` is reclaimed in Fixed Base.
6. **LongBench Harness**: Build clean loader on `lb6_closed_eval.py`'s `register()`/`PRED_NO_CHAT`, using `.split("\n")` (never `.splitlines()`) and deterministic `fuzzywuzzy`/`difflib.SequenceMatcher`.
