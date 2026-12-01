#!/usr/bin/env python3
"""Closed-loop token-axis run (.autopilot/PROGRESS.md next step 7). Nested Qwen3-8B (843), KV fp16 (kvq none),
no budget / arena. Greedy generation, one token at a time through the decode path (T=1).

Per item: one all-8-bit prefill (PreallocCache, logits_to_keep=1); before every policy the cache is cropped back to
the prompt length. The first output token is the argmax of the 8-bit prefill's last position (every policy except
fixed4). Policies:
  all8    every decode token at 8 bit (reference; must equal the stored fixed8 output)
  tau<t>  every decode token first computed with all layers at 4 bit; if its top1 - top2 logit gap < t, that 4-bit
          result (logits and the KV it wrote at its position) is discarded (cache cropped to the position) and the
          token is recomputed with all layers at 8 bit, whose logits and KV are used; the next token starts at 4 bit
          again. t = 0: never recomputed (p = 0).
  fixed4  4-bit prefill (rewrites the prompt KV) + all decode tokens at 4 bit; run last per item.
  e<m>    (--e-layers m) every decode token with layers < m (0-based) at 4 bit and layers >= m at 8 bit (BitView per
          layer); no recompute. e18 = condition E_18 of token_axis_probe.py in generation.
Tasks: vt, hotpotqa_e, 2wikimqa_e (token_axis_probe.build_items selections), long = gov_report_e (150 items, 256 new
tokens, score = LongBench rouge_score (rouge 1.0.1 ROUGE-L F, max over answers); no gold lp_sum).
--kvq SPEC (e.g. nuq4-o1): kv_quant_sim quantize-dequantizes the prompt KV (tokens 1..n_in-1) in place right after each
prefill (8-bit, and fixed4's own 4-bit prefill), as ceiling_eval.gen_lp does after the prefill's first token; the KV of
output tokens stays fp16. --kvq none (default) = previous behaviour.
Gold-forced lp_sum (vt: ceiling_eval.gold_tokens / gen_lp; hotpotqa_e: longbench_lp, answers[0] + <|im_end|>, lp_sum
over the answer tokens): gold token 0 from the prefill logits (8 bit; fixed4: 4 bit); gold tokens fed one at a time
with the same policy (4 bit, recomputed at 8 bit when the gap < t).

Bit switch: "view" (default). All segments of the 8-bit code stay in VRAM; 4-bit reads pop the lowest segment's field
list from NestedLinear._seg_fields and set n_present 3 -> 2 (its buffers stay registered), so nested_kernels /
decode_step read only the top 4 bits (mode, offset and field pointers follow n_present). 8-bit reads restore it.
No copy. --check-view compares, on a short prompt, the view's 4-bit logits with a real demotion
(transition.take_host_copy + apply_state 8 -> 4 -> 8) and the 8-bit logits before / after.

Timing (torch.cuda.synchronize before and after each part): per decode token the 4-bit compute (forward + top-2),
the 8-bit compute (recompute, or every token for all8), the switch (crop + view change to 8 and back to 4).

  python token_axis_closed.py --task vt --ctx 4096 --items 0:200 --device cuda:1 --out-dir D --taus 0,1.0,2.0
  python token_axis_closed.py --task hotpotqa_e --items 0:300 --device cuda:1 --out-dir D --taus 0,1.0,2.0

Records: D/closed_lane{lane}.jsonl, one line per (item, policy); (task, ctx, item, policy, kvq) already present in any
closed_lane*.jsonl of D is skipped (all8 is recomputed for comparisons when an item has missing policies).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "adaptive_weight"
for _d in (ROOT, ROOT / "calibration", REPO / "bench" / "datasets", REPO / "bench" / "run"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

from nested_longctx_eval import BF16_DIR, CKPT, Appender, Score, StripThink  # noqa: E402
from token_axis_probe import LB_DIR, LONG_TASK, VT_OLD, BuildItems, G5, MergeSettings, Now, ReadOld  # noqa: E402

N_LAYERS = 36
TASKS = ("vt", "hotpotqa_e", "2wikimqa_e", "long")


def Pname(tau: float) -> str:
    return f"tau{tau:g}"


def ReadDone(out: Path) -> set[tuple]:
    done = set()
    for p in out.glob("closed_lane*.jsonl"):
        for line in p.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            done.add((r["task"], int(r["ctx"]), int(r["item"]), r["policy"], r.get("kvq", "none")))
    return done


def RougeL(pred: str, answers: list) -> float:
    """LongBench metrics.rouge_score (gov_report): rouge 1.0.1 Rouge().get_scores rouge-l f, 0 on error; max over
    answers (eval.py scorer_e)."""
    from rouge import Rouge

    s = 0.0
    for gt in answers:
        try:
            v = Rouge().get_scores([pred], [gt], avg=True)["rouge-l"]["f"]
        except Exception:  # noqa: BLE001  (metrics.py: bare except -> 0.0)
            v = 0.0
        s = max(s, float(v))
    return s


class BitView:
    """All-layer 8 <-> 4 bit read switch over NestedLinear segment lists (no copy, buffers stay in VRAM)."""

    def __init__(self, model) -> None:
        from nested_linear import NestedModules

        self.model = model
        self.mods = [m for _n, m in NestedModules(model)]
        for m in self.mods:
            if tuple(m.widths) != (3, 1, 4):
                raise RuntimeError(f"BitView expects the 843 layout, got {m.widths}")
        self.stash: list | None = None
        self._below: dict[int, list[bool]] = {}

    def State(self) -> int:
        b = {m.Bits for m in self.mods}
        if len(b) != 1:
            raise RuntimeError(f"mixed bits {b}")
        return b.pop()

    def Set(self, bits: int) -> None:
        if bits == 4 and self.stash is None:
            if self.mods[0].n_present != 3:
                raise RuntimeError(f"view 8 -> 4 from {self.mods[0].Bits} bits")
            self.stash = [m._seg_fields.pop() for m in self.mods]
            for m in self.mods:
                m.n_present -= 1
        elif bits == 8 and self.stash is not None:
            for m, f in zip(self.mods, self.stash):
                if f is None:  # set_below: layer left at 8 bit // set_below: 레이어를 8비트로 유지
                    continue
                m._seg_fields.append(f)
                m.n_present += 1
            self.stash = None
        elif bits not in (4, 8):
            raise ValueError(bits)

    def SetBelow(self, m: int) -> None:
        """From all 8 bit: layers < m (0-based) read 4 bit, layers >= m stay 8 bit. set(8) restores."""
        from nested_linear import LayerModules

        if self.stash is not None or self.mods[0].n_present != 3:
            raise RuntimeError(f"view e{m} from a non-8-bit state")
        if m not in self._below:
            low = {id(x) for l in range(m) for x in LayerModules(self.model, l)}
            self._below[m] = [id(x) in low for x in self.mods]
        self.stash = [x._seg_fields.pop() if lo else None for x, lo in zip(self.mods, self._below[m])]
        for x, f in zip(self.mods, self.stash):
            if f is not None:
                x.n_present -= 1


class Closed:
    def __init__(self, dev, log, kvq: str = "none", kvq_calib=None) -> None:
        import torch

        from nested_linear import LoadNestedModel

        self.dev = dev
        self.log = log
        _, self.model, self.info = LoadNestedModel(BF16_DIR, CKPT["843"], 8, str(dev), log=log)
        self.view = BitView(self.model)
        self.quantizer = None
        if kvq != "none":
            import kv_quant_sim

            self.quantizer = kv_quant_sim.LoadQuantizer(kvq, kvq_calib, self.model)
            log(f"kv quantizer {self.quantizer.Describe()}")
        eos = self.model.generation_config.eos_token_id
        self.eos = set(eos if isinstance(eos, list) else [eos])
        torch.cuda.synchronize(dev)

    def Sync(self) -> None:
        import torch

        torch.cuda.synchronize(self.dev)

    def Fwd(self, cache, tid: int, pos: int):
        import torch

        o = self.model(input_ids=torch.tensor([[tid]], device=self.dev), past_key_values=cache, use_cache=True,
                       position_ids=torch.tensor([[pos]], device=self.dev))
        lg = o.logits[0, -1].float()
        del o
        return lg

    def Prefill(self, cache, ids):
        import torch

        from ceiling_eval import CropCache

        if cache.layers[0].kb is not None:
            CropCache(cache, 0)
        self.Sync()
        t0 = time.perf_counter()
        with torch.no_grad():
            o = self.model(**ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
        lg = o.logits[0, -1].float()
        del o
        self.Sync()
        return lg, time.perf_counter() - t0

    def Step(self, cache, tid: int, pos: int, mode: str, tau: float, t: dict[str, list]):
        """One token at position pos. mode all8 / all4 / tau. Returns the logits used."""
        import torch

        from ceiling_eval import CropCache

        with torch.no_grad():
            if mode in ("all8", "all4", "mixed"):
                self.Sync()
                t0 = time.perf_counter()
                lg = self.Fwd(cache, tid, pos)
                v = lg.topk(2).values
                gap = float(v[0] - v[1])
                self.Sync()
                t.setdefault({"all8": "t8", "all4": "t4", "mixed": "tm"}[mode], []).append(time.perf_counter() - t0)
                t["gap"].append(gap)
                return lg
            self.Sync()
            t0 = time.perf_counter()
            lg = self.Fwd(cache, tid, pos)
            v, ix = lg.topk(2)
            gap = float(v[0] - v[1])
            top4 = int(ix[0])
            self.Sync()
            t["t4"].append(time.perf_counter() - t0)
            t["gap"].append(gap)
            if gap >= tau:
                t["recomp"].append(False)
                return lg
            del lg
            t0 = time.perf_counter()
            CropCache(cache, pos)
            self.view.Set(8)
            self.Sync()
            sw = time.perf_counter() - t0
            t0 = time.perf_counter()
            lg = self.Fwd(cache, tid, pos)
            top8 = int(lg.argmax())
            self.Sync()
            t["t8"].append(time.perf_counter() - t0)
            t0 = time.perf_counter()
            self.view.Set(4)
            self.Sync()
            t["tsw"].append(sw + time.perf_counter() - t0)
            t["recomp"].append(True)
            t["flip"].append(top4 != top8)
            return lg

    def Generate(self, cache, n_in: int, L0, max_new: int, mode: str, tau: float) -> tuple[list[int], dict]:
        from ceiling_eval import CropCache

        CropCache(cache, n_in)
        t: dict[str, list] = {"t4": [], "t8": [], "tsw": [], "gap": [], "recomp": [], "flip": []}
        y = [int(L0.argmax())]
        t0 = time.perf_counter()
        while len(y) < max_new and y[-1] not in self.eos:
            lg = self.Step(cache, y[-1], n_in + len(y) - 1, mode, tau, t)
            y.append(int(lg.argmax()))
            del lg
        t["wall"] = time.perf_counter() - t0
        return y, t

    def GoldLp(self, cache, n_in: int, L0, gold: list[int], mode: str, tau: float) -> tuple[list[float], dict]:
        import torch

        from ceiling_eval import CropCache

        CropCache(cache, n_in)
        t: dict[str, list] = {"t4": [], "t8": [], "tsw": [], "gap": [], "recomp": [], "flip": []}
        lp = [float(torch.log_softmax(L0, dim=-1)[gold[0]])]
        for j in range(len(gold) - 1):
            lg = self.Step(cache, gold[j], n_in + j, mode, tau, t)
            lp.append(float(torch.log_softmax(lg, dim=-1)[gold[j + 1]]))
            del lg
        return lp, t

    def CheckView(self, ids_full, n: int = 256) -> dict[str, Any]:
        """View 4-bit logits vs real demotion (prefill last position + one decode token), 8 bit before/after."""
        import torch

        from kv_prealloc import PreallocCache
        from transition import ApplyState, TakeHostCopy

        ids = {k: v[:, :n] for k, v in ids_full.items()}
        n = int(ids["input_ids"].shape[1])

        def Run():
            cache = PreallocCache(N_LAYERS, n + 4)
            with torch.no_grad():
                o = self.model(**ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
                l0 = o.logits[0, -1].float()
                l1 = self.Fwd(cache, int(l0.argmax()), n)
            return torch.stack([l0, l1])

        assert self.view.State() == 8
        l8_a = Run()
        self.view.Set(4)
        l4_v = Run()
        self.view.Set(8)
        host = TakeHostCopy(self.model, to_bits=4, Pin=False, log=self.log)
        r1 = ApplyState(self.model, [4] * N_LAYERS, host=host)
        l4_r = Run()
        r2 = ApplyState(self.model, [8] * N_LAYERS, host=host)
        l8_b = Run()
        host.Close()
        del host
        gc.collect()
        self.view = BitView(self.model)
        res = {"prompt_tokens": n, "view4_vs_real4_maxabs": float((l4_v - l4_r).abs().max()),
               "view4_vs_real4_top1_eq": bool((l4_v.argmax(-1) == l4_r.argmax(-1)).all()),
               "real8_before_vs_after_maxabs": float((l8_a - l8_b).abs().max()),
               "view4_vs_8_maxabs": float((l4_v - l8_a).abs().max()),
               "real_transition_s": {"to4": round(r1["seconds"], 4), "to8": round(r2["seconds"], 4)},
               "real_transition_bytes": {"down": r1["bytes_down"], "up": r2["bytes_up"]}}
        self.log(f"[check-view] {res}")
        return res

    def CheckMixed(self, ids_full, m: int, n: int = 256) -> dict[str, Any]:
        """View e<m> (BitView.set_below) logits vs a real demotion of layers < m (prefill last position + one decode
        token, both computed in the e<m> state)."""
        import torch

        from kv_prealloc import PreallocCache
        from transition import ApplyState, TakeHostCopy

        ids = {k: v[:, :n] for k, v in ids_full.items()}
        n = int(ids["input_ids"].shape[1])

        def Run():
            cache = PreallocCache(N_LAYERS, n + 4)
            with torch.no_grad():
                o = self.model(**ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
                l0 = o.logits[0, -1].float()
                l1 = self.Fwd(cache, int(l0.argmax()), n)
            return torch.stack([l0, l1])

        assert self.view.State() == 8
        l8_a = Run()
        self.view.SetBelow(m)
        l_mv = Run()
        self.view.Set(8)
        host = TakeHostCopy(self.model, to_bits=4, Pin=False, log=self.log)
        ApplyState(self.model, [4 if l < m else 8 for l in range(N_LAYERS)], host=host)
        l_mr = Run()
        ApplyState(self.model, [8] * N_LAYERS, host=host)
        l8_b = Run()
        host.Close()
        del host
        gc.collect()
        self.view = BitView(self.model)
        self.view.Set(4)
        l4_v = Run()
        self.view.Set(8)
        res = {"prompt_tokens": n, "m": m, "view_vs_real_maxabs": float((l_mv - l_mr).abs().max()),
               "view_vs_real_top1_eq": bool((l_mv.argmax(-1) == l_mr.argmax(-1)).all()),
               "real8_before_vs_after_maxabs": float((l8_a - l8_b).abs().max()),
               "view_vs_8_maxabs": float((l_mv - l8_a).abs().max()), "view_vs_4_maxabs": float((l_mv - l4_v).abs().max())}
        self.log(f"[check-mixed] {res}")
        return res


def Tsum(t: dict) -> dict[str, Any]:
    d = {"n4": len(t["t4"]), "t4_s": round(sum(t["t4"]), 5), "n8": len(t["t8"]), "t8_s": round(sum(t["t8"]), 5),
         "nsw": len(t["tsw"]), "tsw_s": round(sum(t["tsw"]), 5)}
    if "tm" in t:  # e<m>: mixed-bit decode computations // e<m>: 혼합 비트 디코드 계산
        d.update({"nm": len(t["tm"]), "tm_s": round(sum(t["tm"]), 5)})
    return d


def GoldFor(task: str, tok, it: dict[str, Any]) -> tuple[list[int], int, list | None, str]:
    """(forced ids, m = tokens counted in lp_sum, name token spans (vt) or None, gold text)."""
    if task == "vt":
        from ceiling_eval import GoldTokens

        text, ids, name_tok = GoldTokens(tok, "vt", it["pr"])
        return ids, len(ids), name_tok, text
    if task == LONG_TASK:  # No gold lp_sum (reference summaries are long) // 정답 lp_sum 없음 (참조 요약문이 김)
        return [], 0, None, None
    from longbench_lp import END_TOKEN

    answer = str(it["answers"][0])
    ans = [int(x) for x in tok(answer, add_special_tokens=False).input_ids]
    return ans + [int(tok.convert_tokens_to_ids(END_TOKEN))], len(ans), None, answer


def OldVt(ctx: int, kvq: str) -> dict[int, dict]:
    """Stored fixed8 records (vt ceiling, this kvq) by item; {} if none."""
    if VT_OLD.get(ctx) is None:
        return {}
    return ReadOld(sorted(VT_OLD[ctx].glob("records_lane*.jsonl")), lambda r: int(r["item"]),
                    lambda r: r["task"] == "vt" and int(r["ctx"]) == ctx and r.get("cfg_name") == "fixed8"
                    and r.get("kvq", "none") == kvq)


def OldLp(task: str, ctx: int, kvq: str = "none") -> dict[int, float]:
    """Stored fixed8 (kvq) lp_sum by item (vt ceiling records); {} if none."""
    if task != "vt" or VT_OLD.get(ctx) is None:
        return {}
    old = OldVt(ctx, kvq)
    return {k: float(r["lp_sum"]) for k, r in old.items() if r.get("lp_sum") is not None}


def Main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=list(TASKS), required=True)
    ap.add_argument("--ctx", type=int, default=0, help="vt prompt length (ignored for hotpotqa_e)")
    ap.add_argument("--items", required=True, help="a:b (vt item ids; hotpotqa_e: positions in the selection)")
    ap.add_argument("--device", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--taus", default="", help="comma list of gap thresholds (logit units), e.g. 0,1.0,2.0")
    ap.add_argument("--e-layers", default="", help="comma list of m for policies e<m> (layers >= m at 8 bit), e.g. 18")
    ap.add_argument("--no-fixed4", action="store_true", help="leave out the fixed4 policy")
    ap.add_argument("--kvq", default="none", help="kv_quant_sim spec for the prompt KV (e.g. nuq4-o1); none = fp16")
    ap.add_argument("--kvq-calib", type=Path, default=ROOT / "results" / "kvq_calib_843_w8.pt")
    ap.add_argument("--max-new", type=int, default=None, help="default: vt settings / LongBench maxlen")
    ap.add_argument("--lane", type=int, default=None, help="records file closed_lane{lane}.jsonl (default: device index)")
    ap.add_argument("--check-view", action="store_true", help="compare view 4-bit with a real demotion first")
    args = ap.parse_args()

    import torch
    from transformers import AutoTokenizer

    if args.task != "vt":
        args.ctx = 0
    tname = LONG_TASK if args.task == "long" else args.task
    taus = [float(x) for x in args.taus.split(",") if x.strip()]
    if len(set(Pname(t) for t in taus)) != len(taus):
        raise SystemExit(f"[error] duplicate taus {taus}")
    ems = [int(x) for x in args.e_layers.split(",") if x.strip()]
    if len(set(ems)) != len(ems) or any(not 0 < m < N_LAYERS for m in ems):
        raise SystemExit(f"[error] bad --e-layers {ems}")
    policies = ["all8"] + [Pname(t) for t in taus] + [f"e{m}" for m in ems] + ([] if args.no_fixed4 else ["fixed4"])
    pmode = {"all8": ("all8", 0.0)}
    pmode.update({Pname(t): ("tau", t) for t in taus})
    pmode.update({f"e{m}": ("mixed", m) for m in ems})
    dev = torch.device(args.device)
    torch.cuda.set_device(dev)
    lane = args.lane if args.lane is not None else (dev.index or 0)
    out: Path = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    def Log(msg: str) -> None:
        print(f"[tac lane{lane} {datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)

    tok = AutoTokenizer.from_pretrained(str(BF16_DIR))
    items, sett = BuildItems(args, tok)
    if args.kvq != "none":  # Stored fixed8 reference with the same KV quantization (vt ceiling records), else none // 동일 KV 양자화의 저장된 fixed8 기준선 (vt ceiling 레코드), 없으면 none
        old = OldVt(args.ctx, args.kvq) if args.task == "vt" else {}
        for it in items:
            o = old.get(it["item"])
            it["old_output"] = None if o is None else o["output"]
            it["old_sha1"] = None if o is None else o["prompt_sha1"]
    MergeSettings(out / "settings.json", f"{tname}|{args.ctx}", sett)
    MergeSettings(out / "settings.json", "_closed", {
        "bit_switch": "view: all 8-bit segments stay in VRAM; 4-bit reads hide the lowest segment "
                      "(NestedLinear._seg_fields / n_present 3 -> 2), no copy (BitView)",
        "prefill": "all 8 bit once per item (fixed4: own 4-bit prefill), PreallocCache cropped to the prompt per policy",
        "first_token": "argmax of the prefill's last position (8 bit; fixed4: 4 bit)",
        "tau": "decode token at 4 bit; top1 - top2 logit gap (fp32 of the fp16 logits) < tau -> discard (crop KV to "
               "the position), recompute at 8 bit, use its logits and KV; next token at 4 bit",
        "all8": "every decode token at 8 bit (reference = fixed8)", "fixed4": "4-bit prefill + 4-bit decode",
        "lp": "gold forced with the same policy; vt ceiling_eval.gold_tokens, hotpotqa_e longbench_lp answers[0] + "
              "<|im_end|> (lp_sum over answer tokens)",
        "timing": "torch.cuda.synchronize before/after: t4 = 4-bit forward + top2, t8 = 8-bit forward + argmax "
                  "(all8: + top2), tsw = crop + view 4->8 + view 8->4 per recompute",
        "ckpt": str(CKPT["843"]), "kvq": "none"})
    if ems:
        MergeSettings(out / "settings.json", "_closed_e", {
            "e<m>": "decode token with layers < m (0-based) at 4 bit, layers >= m at 8 bit (BitView.set_below: lowest "
                    "segment hidden in layers < m only), no recompute; prefill and first token as all8",
            "timing": "tm = mixed-bit forward + top2 (times.nm / tm_s)"})
    if args.kvq != "none":
        MergeSettings(out / "settings.json", f"_closed_kvq|{args.kvq}", {
            "kvq": args.kvq, "calib": str(args.kvq_calib),
            "where": "kv_quant_sim.quantize_cache_(cache, n_in) right after each prefill (8-bit; fixed4: its 4-bit "
                     "prefill), first output token from the prefill logits before it (as ceiling_eval.gen_lp); only "
                     "the prompt KV (tokens 1..n_in-1) is quantized, output-token KV stays fp16",
            "fixed8_ref": "vt: ceiling records cfg_name fixed8 with this kvq; others none"})
    if tname == LONG_TASK:
        MergeSettings(out / "settings.json", f"_closed_{LONG_TASK}", {
            "score": "LongBench metrics.rouge_score: rouge 1.0.1 Rouge().get_scores([pred], [gt], avg=True)"
                     "['rouge-l']['f'] (0.0 on error), max over answers; pred = strip_think(output)",
            "lp": "none (no gold-forced pass)"})
    done = ReadDone(out)
    todo = [(it, [p for p in policies if (tname, args.ctx, it["item"], p, args.kvq) not in done]) for it in items]
    todo = [(it, need) for it, need in todo if need]
    Log(f"task={tname} ctx={args.ctx} items={args.items} n={len(items)} pending={len(todo)} policies={policies} "
        f"kvq={args.kvq} device={dev}")
    if not todo and not args.check_view:
        return 0
    c = Closed(dev, Log, args.kvq, args.kvq_calib)
    if args.check_view:
        ids = tok(items[0]["prompt"], return_tensors="pt", add_special_tokens=False)
        ids = {k: v.to(dev) for k, v in ids.items()}
        res = c.CheckView(ids)
        for m in ems:
            res[f"e{m}"] = c.CheckMixed(ids, m)
        res["t"] = Now()
        (out / f"view_check_lane{lane}.json").write_text(json.dumps(res, indent=2) + "\n")
        del ids
    if not todo:
        return 0
    lp_old = OldLp(args.task, args.ctx, args.kvq)
    app = Appender(out / f"closed_lane{lane}.jsonl")
    errp = out / f"errors_lane{lane}.jsonl"
    from kv_prealloc import PreallocCache

    agg: dict[str, list] = {p: [0, 0, 0, 0] for p in policies}  # items, decode tokens, recomputed, eq all8 // 항목 수, 디코드 토큰 수, 재계산 수, all8 일치 수
    chk = {"old_cmp": 0, "old_eq": 0}
    t_lane = time.perf_counter()
    for k, (it, need) in enumerate(todo):
        sha = hashlib.sha1(it["prompt"].encode()).hexdigest()[:16]
        t_it = time.perf_counter()
        try:
            c.view.Set(8)
            ids = tok(it["prompt"], return_tensors="pt", add_special_tokens=False)
            ids = {kk: v.to(dev) for kk, v in ids.items()}
            n_in = int(ids["input_ids"].shape[1])
            mx = int(it["max_new"])
            gold, m_lp, name_tok, gold_text = GoldFor(tname, tok, it)
            cache = PreallocCache(N_LAYERS, n_in + max(mx, len(gold)) + 8)
            L8, pre8 = c.Prefill(cache, ids)
            kvq8 = None if c.quantizer is None else c.quantizer.QuantizeCache(cache, n_in)
            no_lp = {"t4": [], "t8": [], "tsw": [], "gap": [], "recomp": [], "flip": []}
            res: dict[str, dict] = {}
            for p in [q for q in policies if q != "fixed4"]:
                if p != "all8" and p not in need:
                    continue
                mode, tau = pmode[p]
                if mode == "mixed":
                    c.view.SetBelow(int(tau))
                else:
                    c.view.Set(8 if mode == "all8" else 4)
                y, timings = c.Generate(cache, n_in, L8, mx, mode, tau)
                lp, TL = c.GoldLp(cache, n_in, L8, gold, mode, tau) if gold else ([], no_lp)
                c.view.Set(8)
                res[p] = {"y": y, "T": timings, "lp": lp, "TL": TL, "tau": tau if mode == "tau" else None,
                          "prefill_s": pre8, "kvq": kvq8, "e_m": int(tau) if mode == "mixed" else None}
            if "fixed4" in need:
                c.view.Set(4)
                L4, pre4 = c.Prefill(cache, ids)
                kvq4 = None if c.quantizer is None else c.quantizer.QuantizeCache(cache, n_in)
                y, timings = c.Generate(cache, n_in, L4, mx, "all4", 0.0)
                lp, TL = c.GoldLp(cache, n_in, L4, gold, "all4", 0.0) if gold else ([], no_lp)
                c.view.Set(8)
                res["fixed4"] = {"y": y, "T": timings, "lp": lp, "TL": TL, "tau": None, "prefill_s": pre4, "kvq": kvq4,
                                 "e_m": None}
                del L4
            del cache, ids, L8
        except torch.OutOfMemoryError as e:
            c.view.Set(8)
            with errp.open("a") as f:
                f.write(json.dumps({"task": tname, "ctx": args.ctx, "item": it["item"], "kvq": args.kvq,
                                    "error": f"OOM: {str(e)[:200]}", "t": Now()}) + "\n")
            Log(f"OOM item {it['item']}: {str(e)[:160]}")
            gc.collect()
            torch.cuda.empty_cache()
            continue
        y8 = res["all8"]["y"]
        out8 = tok.decode(y8, skip_special_tokens=True)
        for p in [q for q in policies if q in need]:
            r = res[p]
            y, timings, lp, TL = r["y"], r["T"], r["lp"], r["TL"]
            text = tok.decode(y, skip_special_tokens=True)
            pref = 0
            while pref < min(len(y), len(y8)) and y[pref] == y8[pref]:
                pref += 1
            eq = y == y8
            n_dec = max(0, len(y) - 1)
            rec: dict[str, Any] = {"task": tname, "ctx": args.ctx, "item": it["item"], "policy": p, "tau": r["tau"],
                                   "prompt_sha1": sha,
                                   "prompt_sha1_eq_old": None if it["old_sha1"] is None else sha == it["old_sha1"]}
            if args.kvq != "none":
                rec.update({"kvq": args.kvq, "kvq_stats": r["kvq"]})
            if r["e_m"] is not None:
                rec["e_m"] = r["e_m"]
            for kk in ("idx", "_id", "length", "truncated"):
                if kk in it:
                    rec[kk] = it[kk]
            rec.update({"n_in": n_in, "output": text, "y": y, "n_tok": len(y), "n_decode": n_dec,
                        "eos_end": bool(y and y[-1] in c.eos), "n_recomp": sum(timings["recomp"]),
                        "p_real": (sum(timings["recomp"]) / n_dec) if n_dec and p.startswith("tau") else
                        (1.0 if p == "all8" and n_dec else 0.0),
                        "n_flip": sum(timings["flip"]), "eq_all8": eq, "first_diff": None if eq else pref,
                        "prefix_eq_all8": pref, "n_tok_all8": len(y8)})
            if p == "all8":
                rec["eq_old_fixed8"] = None if it["old_output"] is None else text == it["old_output"]
                if it["old_output"] is not None:
                    chk["old_cmp"] += 1
                    chk["old_eq"] += 1 if rec["eq_old_fixed8"] else 0
            o = StripThink(text)
            if args.task == "vt":
                from ceiling_eval import F1, Prec

                sc = Score("vt", it["pr"], o)
                rec.update({"score": sc["score"], "strict": sc["strict"], "n_found": sc["n_found"],
                            "n_distractor_names": sc["n_distractor_names"]})
                rec["precision"], rec["f1"] = round(Prec(rec), 6), round(F1(rec), 6)
            elif tname == LONG_TASK:
                rec["score"] = RougeL(o, list(it["answers"]))
            else:
                import longbench_eval as lbe

                rec["score"] = lbe.ScoreItem(args.task, o, list(it["answers"]))
                rec["f1"] = rec["score"]
            s = sum(lp[:m_lp])
            rec.update({"gold_text": gold_text, "n_gold_tok": m_lp, "lp_tok": [round(x, 4) for x in lp],
                        "lp_sum": round(s, 4) if lp else None, "lp_first": round(lp[0], 4) if lp else None,
                        "lp_n_recomp": sum(TL["recomp"]), "lp_n_flip": sum(TL["flip"]),
                        "lp_n_decode": max(0, len(gold) - 1)})
            if name_tok is not None:
                rec["lp_names"] = [round(sum(lp[t] for t in tt), 4) for tt in name_tok]
            if len(lp) > m_lp:
                rec["lp_end"] = round(lp[m_lp], 4)
            if p == "all8" and it["item"] in lp_old:
                rec["lp_sum_old_fixed8"] = lp_old[it["item"]]
            ts = Tsum(timings)
            ts.update({"decode_wall_s": round(timings["wall"], 5), "prefill_s": round(r["prefill_s"], 5)})
            ts["lp"] = Tsum(TL)
            rec["times"] = ts
            rec["gap"] = [G5(x) for x in timings["gap"]]
            rec["recomp"] = timings["recomp"]
            rec.update({"lane": lane, "device": str(dev), "t": Now()})
            app.Write(rec)
            a = agg[p]
            a[0] += 1
            a[1] += n_dec
            a[2] += rec["n_recomp"]
            a[3] += 1 if eq else 0
        if (k + 1) % 10 == 0 or k + 1 == len(todo) or k < 3:
            s = " ".join(f"{p}: p={a[2] / max(1, a[1]):.3f} eq8={a[3]}/{a[0]}" for p, a in agg.items() if a[0])
            Log(f"  {k + 1}/{len(todo)} item {it['item']} n_in={n_in} n_tok8={len(y8)} "
                f"{time.perf_counter() - t_it:.1f}s | all8==old {chk['old_eq']}/{chk['old_cmp']} | {s} | "
                f"elapsed {time.perf_counter() - t_lane:.0f}s")
    Log(f"lane done: {agg} {chk}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(Main())
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)
