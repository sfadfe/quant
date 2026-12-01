#!/usr/bin/env python3
"""Leak-Free 4k-32k Benchmark Harness (Decision 12 / B1-B6).

Subcommands:
  preflight     CPU-only dataset build + verify_zero_leakage() + length/book audit (no GPU)
  run-accuracy  Suites A1 (OOD gutenberg_mv8), A2 (in-family vt), B (OOD gutenberg KL), C (LongBench + GSM8K)
  run-systems   Suite D: cold-start single-GPU throughput grid (4k..32k) + 100-req mixed-length serving trace
  summarize     Paired non-inferiority bootstrap + OOM-aware (feasible-intersection & coverage-penalized) report

NOTE: Never runs automatically; requires explicit CLI invocation.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "adaptive_weight"
for _d in (ROOT, ROOT / "calibration", REPO / "bench" / "datasets", REPO / "bench" / "run"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import bench_4k_32k_data as bdata  # noqa: E402
from nested_longctx_eval import BF16_DIR, CKPT  # noqa: E402

GIB = 2 ** 30
DEFAULT_KVQ_CALIB = ROOT / "results" / "kvq_calib_843_w8.pt"

ALL_ACCURACY_CONFIGS = (
    "fixed8_fp16",
    "fixed8_kv4",
    "tau0_fp16",
    "tau0_kv4",
    "layer_only_12g",
    "layer_only_10g",
    "layer_only_9g",
    "unified_12g",
    "unified_10g",
    "unified_9g",
    "fixed4_fp16",
    "fixed4_kv4",
)


def NowUtc() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def ImportBitSelector():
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


def AppendJsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


def ReadJsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out = []
    for ln in path.read_text(encoding="utf-8").split("\n"):
        ln = ln.strip()
        if not ln:
            continue
        try:
            out.append(json.loads(ln))
        except json.JSONDecodeError:
            continue
    return out


def KvFp(cache, n_in: int) -> torch.Tensor:
    """Bit-exact prompt KV fingerprint (zero-copy int64 sum over fp16 bit patterns)."""
    fp = []
    for cl in cache.layers:
        for b in (cl.kb, cl.vb):
            x = b[:, :, :n_in].view(torch.int16)
            fp.append(x.sum(dtype=torch.int64))
    return torch.stack(fp)


def PlanDedupKey(plan: dict[str, Any]) -> tuple:
    """Canonical bit-exact execution key so identical configs on an item share deterministic decode output."""
    kind = plan["kind"]
    if kind == "fixed8":
        return ("stock", "all8")
    if kind == "tau0":
        return ("stock", ())
    if kind == "layer_only":
        k8 = sorted(plan["keep8"])
        return ("stock", "all8") if len(k8) == 36 else ("stock", tuple(k8))
    if kind == "unified":
        return ("unified", tuple(plan["layer_modes"]))
    if kind == "fixed4":
        return ("fixed4",)
    return (kind,)


def DequantNestedLmWeight(lm: dict[str, torch.Tensor]) -> torch.Tensor:
    """Exact RTN W8 dequantization of Nested lm_head for full-vocab KL evaluation in Suite B."""
    q4_hi = lm["q4_hi"]  # [V, H/2] // [V, H/2] 상위 4비트 패킹 텐서
    q4_lo = lm["q4_lo"]  # [V, H/2] // [V, H/2] 하위 4비트 패킹 텐서
    v, half_h = q4_hi.shape
    h = half_h * 2
    hi0 = (q4_hi & 0x0F).to(torch.uint8)
    hi1 = ((q4_hi >> 4) & 0x0F).to(torch.uint8)
    lo0 = (q4_lo & 0x0F).to(torch.uint8)
    lo1 = ((q4_lo >> 4) & 0x0F).to(torch.uint8)
    q_hi = torch.stack((hi0, hi1), dim=-1).view(v, h)
    q_lo = torch.stack((lo0, lo1), dim=-1).view(v, h)
    q8 = ((q_hi << 4) | q_lo).to(torch.float16)
    sc = lm["scale"].unsqueeze(-1)  # [V, G, 1] // [V, G, 1] 스케일 텐서
    zr = lm["zero"].unsqueeze(-1)
    return ((q8.view(v, -1, 128) - zr) * sc).view(v, h).contiguous()


# Preflight (CPU only) // 사전 점검 (CPU 전용)


def CmdPreflight(args) -> int:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(BF16_DIR))
    suites, report = bdata.BuildAllDatasets(tok, tier=args.tier)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Audit prompt length compliance [L - 64, L] for fixed-grid suites A1, A2, B // 고정 그리드 스위트 A1, A2, B의 프롬프트 길이 규격 [L - 64, L] 감사
    length_audit: dict[str, Any] = {}
    for sk in ("A1", "A2", "B"):
        if sk not in suites:
            continue
        by_l: dict[int, list[int]] = {}
        for it in suites[sk]:
            by_l.setdefault(int(it["ctx"]), []).append(int(it["n_in"]))
        length_audit[sk] = {
            str(l): {
                "n": len(vs),
                "min_tok": min(vs),
                "max_tok": max(vs),
                "in_window": all((l - bdata.LENGTH_TOL) <= v <= l for v in vs),
            }
            for l, vs in sorted(by_l.items())
        }
    if "C" in suites:
        c_dist: dict[str, dict[str, int]] = {}
        for it in suites["C"]:
            t = it["task"]
            b = it["bucket"]
            c_dist.setdefault(t, {})[b] = c_dist.get(t, {}).get(b, 0) + 1
        length_audit["C_buckets"] = c_dist

    report["length_audit"] = length_audit
    report["timestamp"] = NowUtc()
    p = out / f"preflight_{args.tier}.json"
    p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Preflight PASSED -> {p}")
    return 0


# Accuracy runner (Suites A1, A2, B, C) // 정확도 실행기 (스위트 A1, A2, B, C)


class _AccuracyHarness:
    """Shared-prefill accuracy evaluator supporting both fp16 KV and deployed nuq4-o1p KV4."""

    def __init__(self, device: str, log=print) -> None:
        import kv_quant_sim
        from bench_short_eval import LayerView
        from m1_hip_engine import DEFAULT_ALPHA_PATH, M1HipGraphDecoder
        from nested_linear import LoadNestedModel

        self.dev = torch.device(device)
        torch.cuda.set_device(self.dev)
        self.log = log
        self.bs = ImportBitSelector()
        self.scal = self.bs.LoadStreamCalib()
        self.ucal = self.bs.LoadUnifiedCalib()

        self.tok, self.model, _ = LoadNestedModel(BF16_DIR, CKPT["843"], 8, str(self.dev), log=log)
        self.model.eval()
        self.view = LayerView(self.model)
        eos = self.model.generation_config.eos_token_id
        self.eos = set(eos if isinstance(eos, list) else [eos])

        alpha_cfg = json.loads(DEFAULT_ALPHA_PATH.read_text())
        # Keep FP16 lm_head & seg2_0 intact here so fixed8/tau0/layer_only baselines run alongside unified on same GPU // 동일 GPU에서 fixed8/tau0/layer_only 기준선을 unified와 함께 실행할 수 있도록 FP16 lm_head 및 seg2_0 유지
        self.hip = M1HipGraphDecoder(self.model, alpha_cfg, max_seq=34048, DropRedundantF3=False, InitLowBits=True)
        self.kvq = kv_quant_sim.LoadQuantizer("nuq4-o1p", DEFAULT_KVQ_CALIB, self.model)
        self._w_lm_w8: torch.Tensor | None = None

    def PlanConfig(self, cfg: str, n_in: int, max_new: int) -> dict[str, Any]:
        """Resolve exact deployed (feasible, kv_mode, backend, layer_modes/keep8) for one config."""
        if cfg in ("fixed8_fp16", "fixed8_kv4"):
            return {"feasible": True, "kv": "bf16" if cfg.endswith("fp16") else "kv4o1", "kind": "fixed8"}
        if cfg in ("fixed4_fp16", "fixed4_kv4"):
            return {"feasible": True, "kv": "bf16" if cfg.endswith("fp16") else "kv4o1", "kind": "fixed4"}
        if cfg in ("tau0_fp16", "tau0_kv4"):
            return {"feasible": True, "kv": "bf16" if cfg.endswith("fp16") else "kv4o1", "kind": "tau0"}
        if cfg.startswith("layer_only_"):
            b = float(cfg.split("_")[-1].rstrip("g"))
            sel = self.bs.SelectStream(b, n_in, max_new, self.scal, decode8_order=self.ucal["keep_order"])
            return {
                "feasible": bool(sel["feasible"]),
                "kv": sel["kv"],
                "kind": "layer_only",
                "keep8": sel["layers_8bit"] if sel["feasible"] else [],
                "sel": sel,
            }
        if cfg.startswith("unified_"):
            b = float(cfg.split("_")[-1].rstrip("g"))
            sel = self.bs.SelectUnified(b, n_in, max_new, self.ucal, phase=2)
            return {
                "feasible": bool(sel["feasible"]),
                "kv": sel["kv"],
                "kind": "unified",
                "layer_modes": sel["layer_modes"],
                "sel": sel,
            }
        raise ValueError(f"Unknown config {cfg!r}")

    def GenerateStockLayerview(self, cache, n_in: int, y0: int, max_new: int, keep8: list[int] | None) -> list[int]:
        """Greedy decode via stock decode_step path (exact FP16 lm_head + LayerView)."""
        from ceiling_eval import CropCache
        import decode_step

        decode_step.ENABLED = True
        CropCache(cache, n_in)
        if keep8 is None:
            self.view.Set(8)
        elif len(keep8) == 0:
            self.view.Set(4)
        else:
            self.view.SetKeep8(keep8)
        y = [int(y0)]
        try:
            with torch.no_grad():
                while len(y) < max_new and y[-1] not in self.eos:
                    pos = n_in + len(y) - 1
                    o = self.model(
                        input_ids=torch.tensor([[y[-1]]], device=self.dev),
                        past_key_values=cache,
                        use_cache=True,
                        position_ids=torch.tensor([[pos]], device=self.dev),
                    )
                    nxt = int(o.logits[0, -1].float().argmax().item())
                    del o
                    y.append(nxt)
        finally:
            self.view.Set(8)
        return y

    def GenerateUnifiedHip(self, cache, n_in: int, y0: int, max_new: int, layer_modes: list[int]) -> list[int]:
        """Greedy decode via M1HipGraphDecoder with dynamic d_layer_mode[36] + Two-Stage Nested lm_head."""
        from ceiling_eval import CropCache

        CropCache(cache, n_in)
        self.hip.SetLayerModes(layer_modes)
        y = [int(y0)]
        pos = n_in
        while len(y) < max_new and y[-1] not in self.eos:
            nxt = self.hip.StepToken(cache, y[-1], pos, mode="option_b", WithLmHead=True)
            y.append(int(nxt))
            pos += 1
        return y

    def EvalClosedItem(self, item: dict[str, Any], configs: list[str]) -> list[dict[str, Any]]:
        """Evaluate all requested configs on one closed-loop item (Suite A1, A2, or C)."""
        from kv_prealloc import PreallocCache

        ids = self.tok(item["prompt"], return_tensors="pt", add_special_tokens=False)
        ids = {k: v.to(self.dev) for k, v in ids.items()}
        n_in = int(ids["input_ids"].shape[1])
        mx = int(item["max_new"])

        plans = {c: self.PlanConfig(c, n_in, mx) for c in configs}
        out_rows: list[dict[str, Any]] = []

        # Partition into 8-bit-prefill fp16, 8-bit-prefill kv4, and 4-bit-prefill (fixed4) // 8비트 prefill fp16, 8비트 prefill kv4, 4비트 prefill (fixed4)으로 분할
        fp16_cfgs = [c for c, p in plans.items() if p["feasible"] and p["kind"] != "fixed4" and p["kv"] == "bf16"]
        kv4_cfgs = [c for c, p in plans.items() if p["feasible"] and p["kind"] != "fixed4" and p["kv"] != "bf16"]
        f4_cfgs = [c for c, p in plans.items() if p["feasible"] and p["kind"] == "fixed4"]

        for c, p in plans.items():
            if not p["feasible"]:
                out_rows.append(self.MakeOomRow(item, c, n_in, p))

        # 1. Shared exact 8-bit prefill (used by fp16_cfgs first, then quantized in-place for kv4_cfgs) // 1. 공유 정밀 8비트 prefill (fp16_cfgs가 먼저 사용한 뒤 kv4_cfgs용으로 제자리 양자화)
        if fp16_cfgs or kv4_cfgs:
            self.view.Set(8)
            cache = PreallocCache(36, n_in + mx + 16)
            with torch.no_grad():
                o = self.model.model(input_ids=ids["input_ids"], past_key_values=cache, use_cache=True)
                last_h = o.last_hidden_state[0, -1].clone()
                del o
                y0_fp16 = int(self.model.lm_head(last_h.unsqueeze(0)).float().argmax().item())
            y0_w8 = self.hip.PrefillLastTokenLmHead(last_h)
            del last_h

            fp_orig = KvFp(cache, n_in)
            memo_fp16: dict[tuple, list[int]] = {}
            for c in fp16_cfgs:
                p = plans[c]
                dk = PlanDedupKey(p)
                if dk not in memo_fp16:
                    memo_fp16[dk] = self.RunOneClosed(cache, n_in, mx, p, y0_fp16, y0_w8)
                out_rows.append(self.ScoreClosedRow(item, c, n_in, p["kv"], memo_fp16[dk]))
            if fp16_cfgs:
                assert torch.equal(KvFp(cache, n_in), fp_orig), "Prompt KV mutated during fp16 configs"

            if kv4_cfgs:
                self.kvq.QuantizeCache(cache, n_in)
                fp_kv4 = KvFp(cache, n_in)
                memo_kv4: dict[tuple, list[int]] = {}
                for c in kv4_cfgs:
                    p = plans[c]
                    dk = PlanDedupKey(p)
                    if dk not in memo_kv4:
                        memo_kv4[dk] = self.RunOneClosed(cache, n_in, mx, p, y0_fp16, y0_w8)
                    out_rows.append(self.ScoreClosedRow(item, c, n_in, p["kv"], memo_kv4[dk]))
                assert torch.equal(KvFp(cache, n_in), fp_kv4), "KV4 prompt cache mutated during kv4 configs"
            self.hip.ClearGraphs()
            del cache

        # 2. Separate 4-bit prefill for fixed4 baselines // 2. fixed4 기준선용 별도 4비트 prefill
        if f4_cfgs:
            self.view.Set(4)
            cache = PreallocCache(36, n_in + mx + 16)
            with torch.no_grad():
                o = self.model(**ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
                y0_f4 = int(o.logits[0, -1].float().argmax().item())
                del o
            self.view.Set(8)
            for c in [x for x in f4_cfgs if plans[x]["kv"] == "bf16"]:
                y = self.GenerateStockLayerview(cache, n_in, y0_f4, mx, keep8=[])
                out_rows.append(self.ScoreClosedRow(item, c, n_in, "bf16", y))
            if any(plans[x]["kv"] != "bf16" for x in f4_cfgs):
                self.kvq.QuantizeCache(cache, n_in)
                for c in [x for x in f4_cfgs if plans[x]["kv"] != "bf16"]:
                    y = self.GenerateStockLayerview(cache, n_in, y0_f4, mx, keep8=[])
                    out_rows.append(self.ScoreClosedRow(item, c, n_in, "kv4o1", y))
            del cache

        return out_rows

    def RunOneClosed(self, cache, n_in: int, mx: int, plan: dict[str, Any], y0_fp16: int, y0_w8: int) -> list[int]:
        kind = plan["kind"]
        if kind == "fixed8":
            return self.GenerateStockLayerview(cache, n_in, y0_fp16, mx, keep8=None)
        if kind == "tau0":
            return self.GenerateStockLayerview(cache, n_in, y0_fp16, mx, keep8=[])
        if kind == "layer_only":
            return self.GenerateStockLayerview(cache, n_in, y0_fp16, mx, keep8=plan["keep8"])
        if kind == "unified":
            return self.GenerateUnifiedHip(cache, n_in, y0_w8, mx, plan["layer_modes"])
        raise ValueError(kind)

    def MakeOomRow(self, item: dict[str, Any], cfg: str, n_in: int, plan: dict[str, Any]) -> dict[str, Any]:
        return {
            "suite": item["suite"],
            "task": item["task"],
            "ood_claim": bool(item["ood_claim"]),
            "ctx": int(item["ctx"]),
            "bucket": item.get("bucket", bdata.LengthBucket(n_in)),
            "item": int(item["item"]),
            "n_in": n_in,
            "config": cfg,
            "kv": None,
            "status": "infeasible_oom",
            "rule": plan.get("sel", {}).get("rule", "infeasible"),
        }

    def ScoreClosedRow(self, item: dict[str, Any], cfg: str, n_in: int, kv: str, y: list[int]) -> dict[str, Any]:
        text = self.tok.decode(y, skip_special_tokens=True)
        row: dict[str, Any] = {
            "suite": item["suite"],
            "task": item["task"],
            "ood_claim": bool(item["ood_claim"]),
            "ctx": int(item["ctx"]),
            "bucket": item.get("bucket", bdata.LengthBucket(n_in)),
            "item": int(item["item"]),
            "n_in": n_in,
            "config": cfg,
            "kv": kv,
            "status": "ok",
            "n_out": len(y),
            "tokens": y,
            "output": text,
        }
        if item["task"] == "gutenberg_mv8":
            sc = bdata.ScoreGutenbergMv8(text, item["gold_pairs"])
            row.update(sc)
            row["primary"] = sc["per_key_acc"]
        elif item["task"] == "vt":
            sc = bdata.ScoreVt(text, item["gold_names"], len(y))
            row.update(sc)
            row["primary"] = sc["f1"]
        else:
            s = bdata.ScoreSuiteCItem(item, text)
            row["score"] = s
            row["primary"] = s
        return row

    def EvalSuiteBItem(self, item: dict[str, Any], configs: list[str]) -> list[dict[str, Any]]:
        """Suite B: 128-token teacher-forced KL(fixed8 || method), ΔNLL, top-1 agree + 64-tok greedy prefix match."""
        from ceiling_eval import CropCache
        from kv_prealloc import PreallocCache
        import decode_step

        prompt_ids = torch.tensor([item["prompt_ids"]], dtype=torch.long, device=self.dev)
        target_ids = list(item["target_ids"])
        n_in = int(prompt_ids.shape[1])
        t_tf = len(target_ids)
        t_gr = int(item["greedy_tokens"])

        plans = {c: self.PlanConfig(c, n_in, max(t_tf, t_gr)) for c in configs}
        out_rows: list[dict[str, Any]] = []
        for c, p in plans.items():
            if not p["feasible"]:
                out_rows.append(self.MakeOomRow(item, c, n_in, p))

        if self._w_lm_w8 is None:
            self._w_lm_w8 = DequantNestedLmWeight(self.hip.lm)

        def TfLogitsStock(cache, keep8: list[int] | None) -> torch.Tensor:
            decode_step.ENABLED = True
            CropCache(cache, n_in)
            if keep8 is None:
                self.view.Set(8)
            elif len(keep8) == 0:
                self.view.Set(4)
            else:
                self.view.SetKeep8(keep8)
            lgs = []
            try:
                with torch.no_grad():
                    for j in range(t_tf - 1):
                        o = self.model(
                            input_ids=torch.tensor([[target_ids[j]]], device=self.dev),
                            past_key_values=cache,
                            use_cache=True,
                            position_ids=torch.tensor([[n_in + j]], device=self.dev),
                        )
                        lgs.append(o.logits[0, -1].float())
                        del o
            finally:
                self.view.Set(8)
            return torch.stack(lgs)  # [T_tf-1, V] fp32 on GPU (~77 MiB) // GPU 상의 [T_tf-1, V] fp32 로짓 (약 77 MiB)

        def TfLogitsUnified(cache, layer_modes: list[int]) -> torch.Tensor:
            CropCache(cache, n_in)
            self.hip.SetLayerModes(layer_modes)
            lgs = []
            with torch.no_grad():
                for j in range(t_tf - 1):
                    self.hip.StepToken(cache, target_ids[j], n_in + j, mode="option_b", WithLmHead=False)
                    # Full-vocab logits from Nested W8 lm_head on normed hidden buf_xp_h // 정규화된 은닉 상태 buf_xp_h에 Nested W8 lm_head를 적용한 전체 어휘 로짓
                    lg = F.linear(self.hip.buf_xp_h.unsqueeze(0), self._w_lm_w8)[0].float()
                    lgs.append(lg)
            return torch.stack(lgs)

        tg = torch.tensor(target_ids[1:], dtype=torch.long, device=self.dev)
        tg_idx = torch.arange(len(tg), device=self.dev)

        def KlMetrics(ref_plog: torch.Tensor, ref_p: torch.Tensor, nll_ref: float, ref_top1: torch.Tensor,
                       test_lg: torch.Tensor, ref_y: list[int], test_y: list[int]) -> dict[str, float]:
            q_log = F.log_softmax(test_lg, dim=-1)
            kl = float((ref_p * (ref_plog - q_log)).sum(dim=-1).mean().item())
            nll_tst = float(-q_log[tg_idx, tg].mean().item())
            top1 = float((ref_top1 == test_lg.argmax(dim=-1)).float().mean().item()) * 100.0
            pref = 0
            for a, b in zip(ref_y, test_y):
                if a == b:
                    pref += 1
                else:
                    break
            pref_pct = 100.0 * pref / max(1, len(ref_y))
            del q_log
            return {"kl": kl, "delta_nll": nll_tst - nll_ref, "top1_agree": top1, "prefix_match_pct": pref_pct}

        self.view.Set(8)
        cache = PreallocCache(36, n_in + max(t_tf, t_gr) + 16)
        with torch.no_grad():
            o = self.model.model(input_ids=prompt_ids, past_key_values=cache, use_cache=True)
            last_h = o.last_hidden_state[0, -1].clone()
            del o
            y0_fp16 = int(self.model.lm_head(last_h.unsqueeze(0)).float().argmax().item())
        y0_w8 = self.hip.PrefillLastTokenLmHead(last_h)
        del last_h

        # Always compute fixed8_fp16 reference first // 항상 fixed8_fp16 기준선을 먼저 계산
        ref_lg = TfLogitsStock(cache, keep8=None)
        ref_y = self.GenerateStockLayerview(cache, n_in, y0_fp16, t_gr, keep8=None)
        ref_plog = F.log_softmax(ref_lg, dim=-1)
        ref_p = ref_plog.exp()
        nll_ref = float(-ref_plog[tg_idx, tg].mean().item())
        ref_top1 = ref_lg.argmax(dim=-1)
        del ref_lg

        fp16_cfgs = [c for c, p in plans.items() if p["feasible"] and p["kind"] != "fixed4" and p["kv"] == "bf16"]
        kv4_cfgs = [c for c, p in plans.items() if p["feasible"] and p["kind"] != "fixed4" and p["kv"] != "bf16"]
        f4_cfgs = [c for c, p in plans.items() if p["feasible"] and p["kind"] == "fixed4"]

        def MakeBRow(c: str, kv: str, m: dict[str, float]) -> dict[str, Any]:
            return {
                "suite": "B",
                "task": "gutenberg_kl",
                "ood_claim": True,
                "ctx": int(item["ctx"]),
                "item": int(item["item"]),
                "book_id": item["book_id"],
                "n_in": n_in,
                "config": c,
                "kv": kv,
                "status": "ok",
                **m,
            }

        memo_fp16: dict[tuple, dict[str, float]] = {
            ("stock", "all8"): {"kl": 0.0, "delta_nll": 0.0, "top1_agree": 100.0, "prefix_match_pct": 100.0}
        }
        for c in fp16_cfgs:
            p = plans[c]
            dk = PlanDedupKey(p)
            if dk not in memo_fp16:
                if p["kind"] == "unified":
                    lg = TfLogitsUnified(cache, p["layer_modes"])
                    y = self.GenerateUnifiedHip(cache, n_in, y0_w8, t_gr, p["layer_modes"])
                else:
                    kp = None if p["kind"] == "fixed8" else ([] if p["kind"] == "tau0" else p["keep8"])
                    lg = TfLogitsStock(cache, keep8=kp)
                    y = self.GenerateStockLayerview(cache, n_in, y0_fp16, t_gr, keep8=kp)
                memo_fp16[dk] = KlMetrics(ref_plog, ref_p, nll_ref, ref_top1, lg, ref_y, y)
                del lg
            out_rows.append(MakeBRow(c, p["kv"], memo_fp16[dk]))

        if kv4_cfgs:
            self.kvq.QuantizeCache(cache, n_in)
            memo_kv4: dict[tuple, dict[str, float]] = {}
            for c in kv4_cfgs:
                p = plans[c]
                dk = PlanDedupKey(p)
                if dk not in memo_kv4:
                    if p["kind"] == "unified":
                        lg = TfLogitsUnified(cache, p["layer_modes"])
                        y = self.GenerateUnifiedHip(cache, n_in, y0_w8, t_gr, p["layer_modes"])
                    else:
                        kp = None if p["kind"] == "fixed8" else ([] if p["kind"] == "tau0" else p["keep8"])
                        lg = TfLogitsStock(cache, keep8=kp)
                        y = self.GenerateStockLayerview(cache, n_in, y0_fp16, t_gr, keep8=kp)
                    memo_kv4[dk] = KlMetrics(ref_plog, ref_p, nll_ref, ref_top1, lg, ref_y, y)
                    del lg
                out_rows.append(MakeBRow(c, p["kv"], memo_kv4[dk]))
        self.hip.ClearGraphs()
        del cache

        if f4_cfgs:
            self.view.Set(4)
            cache = PreallocCache(36, n_in + max(t_tf, t_gr) + 16)
            with torch.no_grad():
                o = self.model(input_ids=prompt_ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
                y0_f4 = int(o.logits[0, -1].float().argmax().item())
                del o
            self.view.Set(8)
            for c in [x for x in f4_cfgs if plans[x]["kv"] == "bf16"]:
                lg = TfLogitsStock(cache, keep8=[])
                y = self.GenerateStockLayerview(cache, n_in, y0_f4, t_gr, keep8=[])
                out_rows.append(MakeBRow(c, "bf16", KlMetrics(ref_plog, ref_p, nll_ref, ref_top1, lg, ref_y, y)))
                del lg
            if any(plans[x]["kv"] != "bf16" for x in f4_cfgs):
                self.kvq.QuantizeCache(cache, n_in)
                for c in [x for x in f4_cfgs if plans[x]["kv"] != "bf16"]:
                    lg = TfLogitsStock(cache, keep8=[])
                    y = self.GenerateStockLayerview(cache, n_in, y0_f4, t_gr, keep8=[])
                    out_rows.append(MakeBRow(c, "kv4o1", KlMetrics(ref_plog, ref_p, nll_ref, ref_top1, lg, ref_y, y)))
                    del lg
            del cache

        del ref_plog, ref_p, ref_top1
        return out_rows


def CmdRunAccuracy(args) -> int:
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    suites_want = [s.strip() for s in args.suites.split(",") if s.strip()]
    configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    shard_i, shard_n = 0, 1
    if getattr(args, "shard", None):
        si, sn = args.shard.split("/")
        shard_i, shard_n = int(si), int(sn)
        assert 0 <= shard_i < shard_n

    harness = _AccuracyHarness(args.device)
    suites, preflight = bdata.BuildAllDatasets(harness.tok, tier=args.tier)
    if shard_i == 0:
        (out / f"preflight_{args.tier}.json").write_text(json.dumps(preflight, indent=2) + "\n", encoding="utf-8")

    for sk in suites_want:
        if sk not in suites:
            continue
        suffix = f"_s{shard_i}of{shard_n}" if shard_n > 1 else ""
        rec_path = out / f"records_{sk}{suffix}.jsonl"
        done = {(r["task"], int(r["ctx"]), int(r["item"]), r["config"]) for r in ReadJsonl(rec_path)}
        # Also honor rows already merged in records_{sk}.jsonl // records_{sk}.jsonl에 이미 병합된 행도 반영
        if shard_n > 1 and (out / f"records_{sk}.jsonl").exists():
            done |= {(r["task"], int(r["ctx"]), int(r["item"]), r["config"]) for r in ReadJsonl(out / f"records_{sk}.jsonl")}
        items = suites[sk]
        if args.limit > 0:
            items = items[: args.limit]
        if shard_n > 1:
            items = [it for i, it in enumerate(items) if i % shard_n == shard_i]
        t_s0 = time.perf_counter()
        for idx, it in enumerate(items):
            missing = [c for c in configs if (it["task"], int(it["ctx"]), int(it["item"]), c) not in done]
            if not missing:
                continue
            rows = harness.EvalSuiteBItem(it, missing) if sk == "B" else harness.EvalClosedItem(it, missing)
            for r in rows:
                AppendJsonl(rec_path, r)
                done.add((r["task"], int(r["ctx"]), int(r["item"]), r["config"]))
            if (idx + 1) % 5 == 0 or idx + 1 == len(items):
                el = time.perf_counter() - t_s0
                eta_m = (el / (idx + 1)) * (len(items) - idx - 1) / 60.0
                print(f"[{NowUtc()}] Suite {sk}{suffix}: {idx + 1}/{len(items)} items done ({el/60:.1f}m elapsed, ~{eta_m:.1f}m ETA)", flush=True)
    return 0


# Suite D: Systems Benchmark (cold-start) // 스위트 D: 시스템 벤치마크 (콜드 스타트)


def BenchStockFixed4Grid(lens: list[int], max_new: int, n_rep: int, device: str, grid_path: Path) -> None:
    """Measure matched stock decode_step fixed4 (fp16 KV + FP16 lm_head) speed floor across lens."""
    import decode_step
    from cold_start import LoadCold
    from kv_prealloc import PreallocCache

    dev = torch.device(device)
    torch.cuda.set_device(dev)
    decode_step.ENABLED = True
    tok, model, _, _ = LoadCold(BF16_DIR, CKPT["843"], "fixed4", str(dev), Host=False)
    model.eval()
    base_txt = "The quick brown fox jumps over the lazy dog in a quiet autumn valley. " * 2500
    base_ids = tok(base_txt, return_tensors="pt", add_special_tokens=False)["input_ids"]
    while base_ids.shape[1] < max(lens) + 64:
        base_ids = torch.cat([base_ids, base_ids], dim=1)

    for l in lens:
        pids = base_ids[:, :l].to(dev)
        cap = l + max_new + 8
        pre_s, dec_ms, pk_pre, pk_dec = [], [], [], []
        for rep in range(n_rep + 1):
            cache = PreallocCache(36, cap)
            torch.cuda.synchronize(dev)
            torch.cuda.reset_peak_memory_stats(dev)
            t0 = time.perf_counter()
            with torch.no_grad():
                o = model(input_ids=pids, past_key_values=cache, use_cache=True, logits_to_keep=1)
                y = int(o.logits[0, -1].float().argmax().item())
                del o
            torch.cuda.synchronize(dev)
            ps = time.perf_counter() - t0
            pp = torch.cuda.max_memory_allocated(dev) / GIB
            torch.cuda.reset_peak_memory_stats(dev)
            step_s = []
            with torch.no_grad():
                for step in range(max_new - 1):
                    pos = l + step
                    torch.cuda.synchronize(dev)
                    ts = time.perf_counter()
                    o = model(
                        input_ids=torch.tensor([[y]], device=dev),
                        past_key_values=cache,
                        use_cache=True,
                        position_ids=torch.tensor([[pos]], device=dev),
                    )
                    y = int(o.logits[0, -1].float().argmax().item())
                    del o
                    torch.cuda.synchronize(dev)
                    step_s.append(time.perf_counter() - ts)
            pd = torch.cuda.max_memory_allocated(dev) / GIB
            del cache
            if rep > 0:
                pre_s.append(ps)
                dec_ms.append(1e3 * statistics.fmean(step_s))
                pk_pre.append(pp)
                pk_dec.append(pd)
        row = {
            "suite": "D_grid",
            "method": "stock_fixed4_fp16",
            "budget_gib": 32.0,
            "ctx": l,
            "max_new": max_new,
            "n_rep": n_rep,
            "status": "ok",
            "kv": "bf16",
            "m_attn": 0,
            "m_mlp": 0,
            "prefill_s_med": round(statistics.median(pre_s), 4),
            "decode_ms_tok_med": round(statistics.median(dec_ms), 3),
            "peak_alloc_prefill_gib": round(max(pk_pre), 4),
            "peak_alloc_decode_gib": round(max(pk_dec), 4),
        }
        AppendJsonl(grid_path, row)
        print(f"[Suite D stock_fixed4_fp16] L={l}: dec={row['decode_ms_tok_med']}ms pre_pk={row['peak_alloc_prefill_gib']}G dec_pk={row['peak_alloc_decode_gib']}G", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()


def CmdRunSystems(args) -> int:
    from unified_runtime import UnifiedRuntime

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    lens = bdata.FAST_LENGTH_GRID if args.tier == "fast" else bdata.LENGTH_GRID
    budgets = [float(x) for x in args.budgets.split(",")]
    max_new = int(args.max_new)
    n_rep = int(args.n_rep)

    grid_path = out / "suite_d_grid.jsonl"
    # 1. Measure stock_fixed4_fp16 speed floor in clean cold-start first // 1. 깨끗한 콜드 스타트에서 stock_fixed4_fp16 속도 하한을 먼저 측정
    BenchStockFixed4Grid(lens, max_new, n_rep, args.device, grid_path)

    # 2. Cold-start UnifiedRuntime (Phase 2 fused KV4 + HIP Graph) // 2. 콜드 스타트 UnifiedRuntime (Phase 2 퓨즈드 KV4 + HIP Graph)
    rt = UnifiedRuntime(args.device, arena_mode="live")
    base_txt = "The quick brown fox jumps over the lazy dog in a quiet autumn valley. " * 2500
    base_ids = rt.tok(base_txt, return_tensors="pt", add_special_tokens=False)["input_ids"]
    while base_ids.shape[1] < max(lens) + 64:
        base_ids = torch.cat([base_ids, base_ids], dim=1)

    # 2a. Matched hipgraph_fixed4 (both fp16 and kv4o1 via mode='fixed4' + explicit force_kv) // 2a. 대응되는 hipgraph_fixed4 (mode='fixed4'와 명시적 force_kv로 fp16 및 kv4o1 모두 측정)
    for l in lens:
        pids = base_ids[:, :l]
        for tag, b_ref, fkv in (("hipgraph_fixed4_fp16", 32.0, "bf16"), ("hipgraph_fixed4_kv4", 9.0, "kv4o1")):
            _ = rt.RunRequest(pids, max_new=max_new, min_new=max_new, budget_gib=b_ref, phase=2, mode="fixed4", force_kv=fkv)
            reps = [
                rt.RunRequest(pids, max_new=max_new, min_new=max_new, budget_gib=b_ref, phase=2, mode="fixed4", force_kv=fkv)
                for _ in range(n_rep)
            ]
            ok_reps = [x for x in reps if x["status"] == "ok"]
            row = {
                "suite": "D_grid",
                "method": tag,
                "budget_gib": b_ref,
                "ctx": l,
                "max_new": max_new,
                "n_rep": n_rep,
                "status": "ok" if len(ok_reps) == n_rep else "infeasible_oom",
                "kv": ok_reps[0]["kv"] if ok_reps else None,
                "m_attn": 0,
                "m_mlp": 0,
                "prefill_s_med": statistics.median([x["prefill_s"] for x in ok_reps]) if ok_reps else None,
                "decode_ms_tok_med": statistics.median([x["decode_ms_per_tok"] for x in ok_reps]) if ok_reps else None,
                "peak_alloc_prefill_gib": max([x["peak_alloc_prefill_gib"] for x in ok_reps]) if ok_reps else None,
                "peak_alloc_decode_gib": max([x["peak_alloc_decode_gib"] for x in ok_reps]) if ok_reps else None,
            }
            AppendJsonl(grid_path, row)
            print(f"[Suite D {tag}] L={l}: kv={row['kv']} dec={row['decode_ms_tok_med']}ms", flush=True)

    # 2b. Unified allocator across budgets x lens // 2b. 예산 x 길이 조합에 대한 통합 allocator 실행
    for b in budgets:
        for l in lens:
            pids = base_ids[:, :l]
            # 1 warmup // 워밍업 1회
            _ = rt.RunRequest(pids, max_new=max_new, min_new=max_new, budget_gib=b, phase=2)
            reps = []
            for rep in range(n_rep):
                r = rt.RunRequest(pids, max_new=max_new, min_new=max_new, budget_gib=b, phase=2)
                reps.append(r)
            ok_reps = [x for x in reps if x["status"] == "ok"]
            row = {
                "suite": "D_grid",
                "method": f"unified_{int(b)}g",
                "budget_gib": b,
                "ctx": l,
                "max_new": max_new,
                "n_rep": n_rep,
                "status": "ok" if len(ok_reps) == n_rep else "infeasible_oom",
                "kv": ok_reps[0]["kv"] if ok_reps else None,
                "m_attn": ok_reps[0]["m_attn"] if ok_reps else 0,
                "m_mlp": ok_reps[0]["m_mlp"] if ok_reps else 0,
                "prefill_s_med": statistics.median([x["prefill_s"] for x in ok_reps]) if ok_reps else None,
                "decode_ms_tok_med": statistics.median([x["decode_ms_per_tok"] for x in ok_reps]) if ok_reps else None,
                "peak_alloc_prefill_gib": max([x["peak_alloc_prefill_gib"] for x in ok_reps]) if ok_reps else None,
                "peak_alloc_decode_gib": max([x["peak_alloc_decode_gib"] for x in ok_reps]) if ok_reps else None,
                "peak_rsvd_prefill_gib": max([x["peak_rsvd_prefill_gib"] for x in ok_reps]) if ok_reps else None,
                "peak_rsvd_decode_gib": max([x["peak_rsvd_decode_gib"] for x in ok_reps]) if ok_reps else None,
            }
            AppendJsonl(grid_path, row)
            print(f"[Suite D grid] B={b}G L={l}: {row['status']} kv={row['kv']} dec={row['decode_ms_tok_med']}ms "
                  f"pre_pk={row['peak_alloc_prefill_gib']}G dec_pk={row['peak_alloc_decode_gib']}G", flush=True)

    # Mixed-length serving trace (100 requests drawn from lens, zero-leak drift check) // 혼합 길이 서빙 trace (lens에서 추출한 100개 요청, 누수 없는 드리프트 점검)
    trace_path = out / "suite_d_trace.jsonl"
    n_trace = int(args.trace_n)
    rng = random.Random(0)
    seq = [rng.choice(lens) for _ in range(n_trace)]
    for b in budgets:
        rt.arena.SetResidency(0, 0, rt.host, rt.engine)
        rt.arena.ResetKv(ReleaseSlab=True)
        gc.collect()
        torch.cuda.synchronize(rt.dev)
        alloc_start = int(torch.cuda.memory_allocated(rt.dev))
        trans_ms, req_ms, peaks = [], [], []
        ooms = 0
        for step_i, l in enumerate(seq):
            t0 = time.perf_counter()
            r = rt.RunRequest(base_ids[:, :l], max_new=32, min_new=32, budget_gib=b)
            tot_ms = (time.perf_counter() - t0) * 1e3
            if r["status"] != "ok":
                ooms += 1
            else:
                trans_ms.append((r["pre_transition_s"] + r["dec_transition_s"]) * 1e3)
                req_ms.append(tot_ms)
                peaks.append(max(r["peak_alloc_prefill_gib"], r["peak_alloc_decode_gib"]))
        # Return to identical residency state as start for exact zero-drift check // 정확한 무드리프트 점검을 위해 시작 시점과 동일한 상주 상태로 복귀
        rt.arena.SetResidency(0, 0, rt.host, rt.engine)
        rt.arena.ResetKv(ReleaseSlab=True)
        gc.collect()
        torch.cuda.synchronize(rt.dev)
        alloc_end = int(torch.cuda.memory_allocated(rt.dev))
        trow = {
            "suite": "D_trace",
            "budget_gib": b,
            "n_requests": n_trace,
            "ooms": ooms,
            "mean_transition_ms": round(statistics.fmean(trans_ms), 2) if trans_ms else None,
            "transition_pct_of_req": round(100.0 * sum(trans_ms) / max(1e-6, sum(req_ms)), 2) if req_ms else None,
            "max_peak_alloc_gib": max(peaks) if peaks else None,
            "alloc_drift_bytes": alloc_end - alloc_start,
        }
        AppendJsonl(trace_path, trow)
        print(f"[Suite D trace] B={b}G: {trow}", flush=True)

    rt.Close()
    return 0


# Summarize (Decision B5 & B6) // 요약 (결정 B5 및 B6)


def ReadSuiteJsonl(out: Path, sk: str) -> list[dict[str, Any]]:
    """Read records_{sk}.jsonl and any shard files records_{sk}_s*.jsonl, deduplicated by (task, ctx, item, config)."""
    paths = sorted(out.glob(f"records_{sk}.jsonl")) + sorted(out.glob(f"records_{sk}_s*.jsonl"))
    seen: dict[tuple, dict[str, Any]] = {}
    for p in paths:
        for r in ReadJsonl(p):
            seen[(r.get("task"), int(r["ctx"]), int(r["item"]), r["config"])] = r
    return list(seen.values())


def CmdSummarize(args) -> int:
    out = Path(args.out_dir)
    md = [f"# Leak-Free 4k-32k Benchmark Summary ({out.name})", ""]
    summary: dict[str, Any] = {"suites": {}}

    for sk, title, is_ood in (
        ("A1", "Suite A1 (Primary OOD): gutenberg_mv8 (per_key_acc)", True),
        ("C", "Suite C (Real Public OOD): repobench-p_clean / narrativeqa / musique / gsm8k_clean", True),
        ("A2", "Suite A2 (In-Family Regression Check — NOT OOD): vt (f1)", False),
    ):
        recs = ReadSuiteJsonl(out, sk)
        if not recs:
            continue
        by_task: dict[str, dict[str, dict[tuple, dict]]] = {}
        for r in recs:
            by_task.setdefault(r["task"], {}).setdefault(r["config"], {})[(int(r["ctx"]), int(r["item"]))] = r

        md.append(f"## {title}")
        md.append("")
        summary["suites"][sk] = {"ood_claim": is_ood, "tasks": {}}
        for task, by_cfg in sorted(by_task.items()):
            ref_cfg = "fixed8_fp16" if "fixed8_fp16" in by_cfg else next(iter(by_cfg))
            md.append(f"### Task: `{task}` (ref=`{ref_cfg}`, OOD=`{is_ood}`)")
            md.append("| Config | Feasibility | Feasible Mean | Δ vs Ref [95% CI] | NI Pass | Coverage Mean | Cov Δ [95% CI] |")
            md.append("|---|---|---:|---|---:|---:|---|")
            t_res = {}
            for cfg in sorted(by_cfg):
                delta = 2.5 if cfg.endswith("_9g") else 1.5
                st = bdata.ScoreWithOomRules(by_cfg[cfg], by_cfg[ref_cfg], "primary", delta_ni=delta,
                                                n_boot=args.boot, seed=args.seed)
                t_res[cfg] = st
                fi = st["feasible_intersection"]
                cp = st["coverage_penalized"]
                fi_s = f"{fi['mean_diff']:+.2f} [{fi['ci_lo']:+.2f}, {fi['ci_hi']:+.2f}]" if fi else "N/A"
                cp_s = f"{cp['mean_diff']:+.2f} [{cp['ci_lo']:+.2f}, {cp['ci_hi']:+.2f}]" if cp else "N/A"
                md.append(
                    f"| {cfg} | {st['method_feasibility']} | {fi['method_mean'] if fi else 0.0:.2f} | {fi_s} | "
                    f"{'PASS' if (fi and fi['non_inferior_pass']) else 'FAIL'} | "
                    f"{cp['method_mean'] if cp else 0.0:.2f} | {cp_s} |"
                )
            md.append("")
            summary["suites"][sk]["tasks"][task] = t_res

    recs_b = ReadSuiteJsonl(out, "B")
    if recs_b:
        recs = recs_b
        by_cfg_kl: dict[str, list[dict]] = {}
        for r in recs:
            if r.get("status") == "ok":
                by_cfg_kl.setdefault(r["config"], []).append(r)
        tau0_fp16_kl = statistics.fmean(r["kl"] for r in by_cfg_kl.get("tau0_fp16", [])) if by_cfg_kl.get("tau0_fp16") else None
        tau0_kv4_kl = statistics.fmean(r["kl"] for r in by_cfg_kl.get("tau0_kv4", [])) if by_cfg_kl.get("tau0_kv4") else None
        tau0_kv4_32k = [r["kl"] for r in by_cfg_kl.get("tau0_kv4", []) if int(r["ctx"]) == 32768]
        tau0_32k_kl = statistics.fmean(tau0_kv4_32k) if tau0_kv4_32k else tau0_kv4_kl
        md.append("## Suite B (Primary OOD): Project Gutenberg Continuous Decode-KL")
        md.append("| Config | N | Mean KL | Ratio vs tau0 | KL Gate (<=0.15x / 0.25x@9G-32k) | Mean ΔNLL | Top-1 Agree % | Greedy Prefix Match % |")
        md.append("|---|---:|---:|---:|---|---:|---:|---:|")
        b_res = {}
        for cfg, rs in sorted(by_cfg_kl.items()):
            mean_kl = statistics.fmean(r["kl"] for r in rs)
            uses_kv4 = any(r.get("kv") != "bf16" for r in rs)
            ref_tau0 = tau0_kv4_kl if (uses_kv4 and tau0_kv4_kl) else tau0_fp16_kl
            ratio = (mean_kl / ref_tau0) if (ref_tau0 and ref_tau0 > 0) else None
            # Decision B6 KL gate: <= 0.15x tau0 pooled (0.25x at 9 GiB @ 32k) // 결정 B6 KL 게이트: 통합 tau0의 0.15배 이하 (32k 9 GiB에서는 0.25배 이하)
            if cfg == "unified_9g":
                r32 = [r["kl"] for r in rs if int(r["ctx"]) == 32768]
                r_rest = [r["kl"] for r in rs if int(r["ctx"]) != 32768]
                ok_rest = (not r_rest) or (ref_tau0 is not None and statistics.fmean(r_rest) <= 0.15 * ref_tau0)
                ok_32 = (not r32) or (tau0_32k_kl is not None and statistics.fmean(r32) <= 0.25 * tau0_32k_kl)
                kl_pass = bool(ok_rest and ok_32) if ref_tau0 is not None else None
            else:
                kl_pass = (ratio <= 0.15) if ratio is not None else None
            b_res[cfg] = {
                "n": len(rs),
                "kl": mean_kl,
                "ratio_vs_tau0": ratio,
                "kl_gate_pass": kl_pass,
                "delta_nll": statistics.fmean(r["delta_nll"] for r in rs),
                "top1_agree": statistics.fmean(r["top1_agree"] for r in rs),
                "prefix_match_pct": statistics.fmean(r["prefix_match_pct"] for r in rs),
            }
            v = b_res[cfg]
            rat_s = f"{v['ratio_vs_tau0']:.3f}x" if v["ratio_vs_tau0"] is not None else "N/A"
            gate_s = "N/A" if v["kl_gate_pass"] is None else ("PASS" if v["kl_gate_pass"] else "FAIL")
            md.append(f"| {cfg} | {v['n']} | {v['kl']:.5f} | {rat_s} | {gate_s} | {v['delta_nll']:+.5f} | {v['top1_agree']:.2f} | {v['prefix_match_pct']:.2f} |")
        md.append("")
        summary["suites"]["B"] = {"ood_claim": True, "configs": b_res}

    # Suite D (Systems grid & mixed-length serving trace, Decision B5 & B6 gates) // 스위트 D (시스템 그리드 및 혼합 길이 서빙 trace, 결정 B5 및 B6 게이트)
    pd_grid = out / "suite_d_grid.jsonl"
    pd_trace = out / "suite_d_trace.jsonl"
    if pd_grid.exists() or pd_trace.exists():
        md.append("## Suite D (Systems): Cold-Start Throughput, VRAM Compliance & Mixed-Length Trace")
        d_res: dict[str, Any] = {}
        if pd_grid.exists():
            grows = ReadJsonl(pd_grid)
            # Lookup stock_fixed4 (matched (ctx, kv) first, else stock_fixed4_fp16 at same ctx) and matched hipgraph_fixed4 // stock_fixed4 (일치하는 (ctx, kv) 우선, 없으면 동일 ctx의 stock_fixed4_fp16) 및 일치하는 hipgraph_fixed4 조회
            f4_ref = {
                (int(r["ctx"]), r.get("kv")): float(r["decode_ms_tok_med"])
                for r in grows
                if r.get("method", "").startswith("stock_fixed4") and r.get("decode_ms_tok_med") is not None
            }
            f4_ctx_ref = {
                int(r["ctx"]): float(r["decode_ms_tok_med"])
                for r in grows
                if r.get("method") == "stock_fixed4_fp16" and r.get("decode_ms_tok_med") is not None
            }
            hg_ref = {
                (int(r["ctx"]), r.get("kv")): float(r["decode_ms_tok_med"])
                for r in grows
                if r.get("method", "").startswith("hipgraph_fixed4") and r.get("decode_ms_tok_med") is not None
            }
            md.append("| Method | B (GiB) | L | KV | Status | Prefill (s) | Decode (ms/tok) | vs stock f4 | vs hg f4 (matched KV) | Speed Gate (<=1.05x) | Peak Pre (GiB) | Peak Dec (GiB) | VRAM Gate |")
            md.append("|---|---:|---:|---|---|---:|---:|---:|---:|---|---:|---:|---|")
            grid_out = []
            for r in grows:
                b, l, kv = float(r["budget_gib"]), int(r["ctx"]), r.get("kv")
                dec = r.get("decode_ms_tok_med")
                ref = f4_ref.get((l, kv)) or f4_ctx_ref.get(l)
                hgr = hg_ref.get((l, kv))
                ratio = (float(dec) / ref) if (dec is not None and ref and ref > 0) else None
                hg_ratio = (float(dec) / hgr) if (dec is not None and hgr and hgr > 0) else None
                spd_pass = (ratio <= 1.05) if ratio is not None else None
                p_pre, p_dec = r.get("peak_alloc_prefill_gib"), r.get("peak_alloc_decode_gib")
                vram_pass = (r.get("status") == "ok" and p_pre is not None and p_dec is not None
                             and float(p_pre) <= b and float(p_dec) <= b)
                grid_out.append({**r, "ratio_vs_stock_fixed4": ratio, "ratio_vs_hg_fixed4": hg_ratio,
                                 "speed_gate_pass": spd_pass, "vram_gate_pass": vram_pass})
                rat_s = f"{ratio:.3f}x" if ratio is not None else "N/A"
                hgr_s = f"{hg_ratio:.3f}x" if hg_ratio is not None else "N/A"
                spd_s = "N/A" if spd_pass is None else ("PASS" if spd_pass else "FAIL")
                md.append(
                    f"| {r['method']} | {b:g} | {l} | {kv} | {r['status']} | {r.get('prefill_s_med') or 0.0:.3f} | "
                    f"{dec or 0.0:.3f} | {rat_s} | {hgr_s} | {spd_s} | {p_pre or 0.0:.3f} | {p_dec or 0.0:.3f} | "
                    f"{'PASS' if vram_pass else 'FAIL'} |"
                )
            md.append("")
            d_res["grid"] = grid_out
        if pd_trace.exists():
            trows = ReadJsonl(pd_trace)
            md.append("| Budget (GiB) | Requests | OOMs | Mean Trans (ms) | Trans % | Max Peak (GiB) | Drift (B) | Zero-Drift Gate |")
            md.append("|---:|---:|---:|---:|---:|---:|---:|---|")
            trace_out = []
            for r in trows:
                ok_drift = (int(r.get("ooms", 1)) == 0 and int(r.get("alloc_drift_bytes", 1)) == 0)
                trace_out.append({**r, "zero_drift_gate_pass": ok_drift})
                md.append(
                    f"| {r['budget_gib']:g} | {r['n_requests']} | {r['ooms']} | {r.get('mean_transition_ms') or 0.0:.2f} | "
                    f"{r.get('transition_pct_of_req') or 0.0:.2f}% | {r.get('max_peak_alloc_gib') or 0.0:.3f} | "
                    f"{r.get('alloc_drift_bytes')} | {'PASS' if ok_drift else 'FAIL'} |"
                )
            md.append("")
            d_res["trace"] = trace_out
        summary["suites"]["D"] = d_res

    (out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n".join(md))
    return 0


def Main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    pf = sub.add_parser("preflight")
    pf.add_argument("--tier", choices=["pilot", "fast", "overnight", "full"], default="fast")
    pf.add_argument("--out-dir", required=True)

    ra = sub.add_parser("run-accuracy")
    ra.add_argument("--tier", choices=["pilot", "fast", "overnight", "full"], default="fast")
    ra.add_argument("--suites", default="A1,A2,B,C")
    ra.add_argument("--configs", default=",".join(ALL_ACCURACY_CONFIGS))
    ra.add_argument("--device", default="cuda:0")
    ra.add_argument("--out-dir", required=True)
    ra.add_argument("--limit", type=int, default=0)
    ra.add_argument("--shard", default=None, help="Optional shard k/N (e.g. 0/2, 1/2) for multi-GPU parallel runs")

    rs = sub.add_parser("run-systems")
    rs.add_argument("--tier", choices=["fast", "overnight", "full"], default="fast")
    rs.add_argument("--budgets", default="12,10,9")
    rs.add_argument("--max-new", type=int, default=128)
    rs.add_argument("--n-rep", type=int, default=5)
    rs.add_argument("--trace-n", type=int, default=100)
    rs.add_argument("--device", default="cuda:0")
    rs.add_argument("--out-dir", required=True)

    sm = sub.add_parser("summarize")
    sm.add_argument("--out-dir", required=True)
    sm.add_argument("--boot", type=int, default=10000)
    sm.add_argument("--seed", type=int, default=0)

    args = ap.parse_args()
    if args.cmd == "preflight":
        return CmdPreflight(args)
    if args.cmd == "run-accuracy":
        return CmdRunAccuracy(args)
    if args.cmd == "run-systems":
        return CmdRunSystems(args)
    return CmdSummarize(args)


if __name__ == "__main__":
    raise SystemExit(Main())
