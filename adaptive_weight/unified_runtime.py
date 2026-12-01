#!/usr/bin/env python3
"""End-to-end Unified Allocator Runtime (Decisions 1-11).

Integrates:
  - cold_start.load_cold(start_bits='fixed4', host=True): single pinned host shadow (3.234 GiB, no duplication)
  - M1HipGraphDecoder(drop_redundant_f3=True, init_low_bits=False): Nested W8 Two-Stage lm_head (-0.562 GiB)
  - bit_selector.select_unified(): Tier 1 (KV fp16 vs nuq4-o1p) + Tier 2a (MLP) + Tier 2b (Attn) + prefill (m_pre)
  - prefill_stream.LayerHooks + kv_packed.PackHooks (demote-before-pack invariant)
  - UnifiedArena (zero-fragmentation Region 3 KV + Attn/MLP slots)
"""
from __future__ import annotations

import gc
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
for _d in (ROOT, ROOT / "calibration"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

from cold_start import LoadCold  # noqa: E402
from kv_packed import KVPacker, PackHooks  # noqa: E402
import kv_quant_sim  # noqa: E402
from m1_hip_engine import DEFAULT_ALPHA_PATH, M1HipGraphDecoder  # noqa: E402
from prefill_stream import LayerHooks  # noqa: E402
from unified_arena import UnifiedArena  # noqa: E402

QUANT = REPO / "quantized"
BF16_DIR = QUANT / "Qwen3-8B-BF16"
CKPT = {"843": QUANT / "Qwen3-8B-MatGPTQ-843", "842": QUANT / "Qwen3-8B-MatGPTQ-842"}
DEFAULT_KVQ_CALIB = ROOT / "results" / "kvq_calib_843_w8.pt"
GIB = 2 ** 30


def ImportBitSelector():
    """Import bit_selector without hiding GPUs."""
    saved = {k: os.environ.get(k) for k in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES")}
    try:
        import bit_selector
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return bit_selector


class UnifiedRuntime:
    """Single-GPU on-device serving runtime implementing Decisions 7-11."""

    def __init__(
        self,
        device: str = "cuda:0",
        *,
        alpha_path: Path = DEFAULT_ALPHA_PATH,
        kvq_calib: Path = DEFAULT_KVQ_CALIB,
        arena_mode: str = "live",
        static_pool_bytes: int | None = None,
        max_seq: int = 34048,
        log=print,
    ) -> None:
        self.dev = torch.device(device)
        torch.cuda.set_device(self.dev)
        self.log = log
        self.bs = ImportBitSelector()
        self.ucal = self.bs.LoadUnifiedCalib()

        t0 = time.perf_counter()
        torch.cuda.reset_peak_memory_stats(self.dev)
        self.tok, self.model, self.load_info, self.host = LoadCold(
            BF16_DIR, CKPT["843"], "fixed4", str(self.dev), Host=True, log=log
        )
        self.model.eval()
        eos = self.model.generation_config.eos_token_id
        self.eos = set(eos if isinstance(eos, list) else [eos])

        alpha_cfg = json.loads(Path(alpha_path).read_text())
        self.engine = M1HipGraphDecoder(
            self.model,
            alpha_cfg,
            max_seq=max_seq,
            DropRedundantF3=True,
            InitLowBits=False,
        )
        # Decision K4 + K6.1: convert top-4b bitplanes -> contiguous q4_hi + uint16 perm/inv (<= +24 MiB temp, -15.9 MiB saved)
        self.engine.ConvertToQ4Hi(DropInt64Perm=True)

        # Resident KV4 quantizer + fused HIP packer (~0.6 MiB, reuses engine cos/sin tables)
        self.kvq = kv_quant_sim.LoadQuantizer("nuq4-o1p", kvq_calib, self.model)
        self.packer = KVPacker(
            self.kvq,
            k_out_dtype=torch.float32,
            use_hip=True,
            cos_tbl=self.engine.cos_tbl,
            sin_tbl=self.engine.sin_tbl,
        )

        # Hooks: MUST register LayerHooks BEFORE PackHooks to enforce demote-before-pack invariant (Decision 10 & K9.1)
        self.layer_hooks = LayerHooks(self.model, self.dev, self.host, AsyncPrefetch=True)
        self.pack_hooks = PackHooks(self.model, Timing=False, MemDiag=False)

        self.arena = UnifiedArena(
            self.model,
            self.ucal["keep_order"],
            device=self.dev,
            mode=arena_mode,
            pool_bytes=static_pool_bytes,
        )

        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(self.dev)
        self.startup = {
            "startup_s": round(time.perf_counter() - t0, 3),
            "rest_alloc_bytes": int(torch.cuda.memory_allocated(self.dev)),
            "rest_alloc_gib": round(torch.cuda.memory_allocated(self.dev) / GIB, 4),
            "rest_rsvd_gib": round(torch.cuda.memory_reserved(self.dev) / GIB, 4),
            "startup_peak_alloc_gib": round(torch.cuda.max_memory_allocated(self.dev) / GIB, 4),
        }
        log(f"[unified] ready: {self.startup}")

    def RunRequest(
        self,
        prompt_ids: torch.Tensor,
        *,
        max_new: int = 64,
        min_new: int = 0,
        budget_gib: float = 10.0,
        phase: int = 2,
        mode: str = "option_b",
        force_kv: str | None = None,
        ReleaseKvAfter: bool = True,
    ) -> dict[str, Any]:
        """Run one end-to-end request under budget_gib: select -> prefill -> promote -> decode -> cleanup."""
        dev = self.dev
        ids = prompt_ids.to(dev)
        n_in = int(ids.shape[1])
        sel = self.bs.SelectUnified(budget_gib, n_in, max_new, self.ucal, phase=phase)
        if not sel["feasible"]:
            return {"status": "infeasible_oom", "n_in": n_in, "budget_gib": budget_gib, "sel": sel}

        cap = n_in + max_new + self.bs.PREALLOC_SLACK
        kv_kind = force_kv if force_kv is not None else sel["kv"]
        use_kv4 = kv_kind != "bf16"
        # fixed4 never reads Attention/MLP low-bit slots (F2), so keep residency at 0 for accurate VRAM accounting // fixed4는 Attention/MLP 하위 비트 슬롯(F2)을 읽지 않으므로 정확한 VRAM 집계를 위해 상주 수를 0으로 유지
        m_attn_pre = 0 if mode == "fixed4" else sel["m_attn_pre"]
        m_mlp_pre = 0 if mode == "fixed4" else sel["m_mlp_pre"]
        m_attn_dec = 0 if mode == "fixed4" else sel["m_attn"]
        m_mlp_dec = 0 if mode == "fixed4" else sel["m_mlp"]

        # 1. Pre-prefill residency adjustment (Decision 10: evict only above m_pre) // 1. 프리필 전 상주량 조정 (결정 10: m_pre 초과분만 축출)
        torch.cuda.synchronize(dev)
        t_trans0 = time.perf_counter()
        pre_res = self.arena.SetResidency(m_attn_pre, m_mlp_pre, self.host, self.engine)
        if self.arena.mode == "live":
            gc.collect()

        # Allocate KV region inside Region 3 (Dynamic Pool) // Region 3 (동적 풀) 내부에 KV 영역 할당
        if use_kv4:
            cache = self.arena.MakePackedKv4Cache(cap, n_in, self.packer, SeparateScratch=True)
        else:
            cache = self.arena.MakeFp16Cache(cap, dtype=torch.float16)
        torch.cuda.synchronize(dev)
        t_pre_trans = time.perf_counter() - t_trans0

        # 2. Exact 8-bit streaming prefill (Decision 3) + demote-before-pack (Decision 10). // 2. 정확한 8bit 스트리밍 프리필 (결정 3) + 패킹 전 강등 (결정 10)
        # Note: UnifiedArena holds decode-native repacked layouts (q/o f3_hi, gate/up f3_nib, down f3_col) in // 참고: UnifiedArena는 디코드 전용 재패킹 레이아웃(q/o f3_hi, gate/up f3_nib, down f3_col)을
        # layer_aux independently from NestedLinear._seg_fields (which stay 4-bit). Streaming standard seg2_0 // NestedLinear._seg_fields(4bit 유지)와 독립적으로 layer_aux에 보관함. 표준 seg2_0을
        # through LayerHooks never touches UnifiedArena slots, so m_attn_pre/m_mlp_pre remain resident across // LayerHooks로 스트리밍해도 UnifiedArena 슬롯을 건드리지 않으므로 m_attn_pre/m_mlp_pre가
        # prefill and skip post-prefill H2D/repack while LayerHooks streams exact 8-bit prefill safely. // 프리필 동안 상주 상태를 유지하여 프리필 후 H2D/재패킹을 건너뛰며 안전하게 8bit 프리필을 수행함
        torch.cuda.reset_peak_memory_stats(dev)
        self.layer_hooks.Start(keep_resident=None)
        if use_kv4:
            self.pack_hooks.Start(cache)
        try:
            t_pre0 = time.perf_counter()
            with torch.no_grad():
                out = self.model.model(input_ids=ids, past_key_values=cache, use_cache=True)
                last_h = out.last_hidden_state[0, -1].clone()
                del out
            y0 = self.engine.PrefillLastTokenLmHead(last_h)
            del last_h
            torch.cuda.synchronize(dev)
            prefill_s = time.perf_counter() - t_pre0
        except BaseException:
            self.arena.ResetKv(ReleaseSlab=ReleaseKvAfter)
            raise
        finally:
            self.layer_hooks.Stop()
            if use_kv4:
                self.pack_hooks.Stop()
        if use_kv4:
            cache.EndPrefill()
            # Phase 2 fused KV4 decode: reclaim 128 MiB prefill sk/sv scratch before decode weight promotion // Phase 2 융합 KV4 디코드: 디코드 가중치 승격 전에 128 MiB 프리필 sk/sv 스크래치 회수
            cache.ReleaseScratch()
            self.arena.ReleaseKvScratch()
            cache.PreallocOutputKv(self.engine.nkv, self.engine.hd, torch.float16, dev)
        peak_alloc_prefill = int(torch.cuda.max_memory_allocated(dev))
        peak_rsvd_prefill = int(torch.cuda.max_memory_reserved(dev))

        # 3. Post-prefill decode promotion (Decision 10 & K1: expand to m_attn, m_mlp and pre-capture all spanned buckets)
        t_dec_trans0 = time.perf_counter()
        dec_res = self.arena.SetResidency(m_attn_dec, m_mlp_dec, self.host, self.engine)
        spanned_buckets = sel.get("spanned_buckets") or [sel.get("attn_bucket", "M")]
        for bkt in spanned_buckets:
            if use_kv4:
                self.engine.CaptureKv4(cache, mode=mode, WithLmHead=True, attn_bucket=bkt)
            else:
                self.engine.Capture(cache, mode=mode, WithLmHead=True, attn_bucket=bkt)
        torch.cuda.synchronize(dev)
        t_dec_trans = time.perf_counter() - t_dec_trans0

        # 4. Decode loop (excluding y_0 from decode_ms_per_tok) // 4. 디코드 루프 (decode_ms_per_tok에서 y_0 제외)
        torch.cuda.reset_peak_memory_stats(dev)
        y = [int(y0)]
        step_s: list[float] = []
        pos = n_in
        while len(y) < max_new:
            if len(y) >= min_new and y[-1] in self.eos:
                break
            torch.cuda.synchronize(dev)
            ts = time.perf_counter()
            if use_kv4:
                nxt = self.engine.StepTokenKv4(cache, y[-1], pos, mode=mode, WithLmHead=True)
            else:
                nxt = self.engine.StepToken(cache, y[-1], pos, mode=mode, WithLmHead=True)
            torch.cuda.synchronize(dev)
            step_s.append(time.perf_counter() - ts)
            y.append(int(nxt))
            pos += 1
        peak_alloc_decode = int(torch.cuda.max_memory_allocated(dev))
        peak_rsvd_decode = int(torch.cuda.max_memory_reserved(dev))

        # 5. Cleanup request KV // 5. 요청 KV 정리
        del cache
        self.arena.ResetKv(ReleaseSlab=ReleaseKvAfter)
        self.engine.ClearGraphs()
        if ReleaseKvAfter:
            gc.collect()
        torch.cuda.synchronize(dev)

        return {
            "status": "ok",
            "n_in": n_in,
            "budget_gib": budget_gib,
            "kv": kv_kind,
            "m_attn": m_attn_dec,
            "m_mlp": m_mlp_dec,
            "m_attn_pre": m_attn_pre,
            "m_mlp_pre": m_mlp_pre,
            "attn_bucket": sel.get("attn_bucket"),
            "spanned_buckets": spanned_buckets,
            "pre_transition_s": round(t_pre_trans, 4),
            "dec_transition_s": round(t_dec_trans, 4),
            "prefill_s": round(prefill_s, 4),
            "n_decode_steps": len(step_s),
            "decode_ms_per_tok": round(1e3 * statistics.fmean(step_s), 3) if step_s else None,
            "peak_alloc_prefill_gib": round(peak_alloc_prefill / GIB, 4),
            "peak_alloc_decode_gib": round(peak_alloc_decode / GIB, 4),
            "peak_rsvd_prefill_gib": round(peak_rsvd_prefill / GIB, 4),
            "peak_rsvd_decode_gib": round(peak_rsvd_decode / GIB, 4),
            "alloc_after_gib": round(torch.cuda.memory_allocated(dev) / GIB, 4),
            "tokens": y,
            "text": self.tok.decode(y, skip_special_tokens=True),
            "pre_res": pre_res,
            "dec_res": dec_res,
        }

    def Close(self) -> None:
        self.layer_hooks.Remove()
        self.pack_hooks.Remove()
        self.engine.ClearGraphs()
        if self.host is not None:
            self.host.Close()
