#!/usr/bin/env python3
"""Token-axis probe: per output token, where the fixed4 vs fixed8 difference comes from (.autopilot/PROGRESS.md
steps 2-3). Nested Qwen3-8B (843), KV fp16 (kvq none), no budget / arena.

Per item:
  R  all layers 8 bit: prefill + greedy decode (model.generate, PreallocCache; as ceiling_eval.gen_lp) -> y_0..y_{n-1}
     (EOS included as a token when generated). vt / hotpotqa_e: output compared with the stored fixed8 records.
  The 8-bit prefill KV is kept and cropped back to the prompt length before every forced pass below (so output-token
  KV written by one condition never reaches the next). Forced (teacher-forced) passes feed y one token at a time
  through the decode path (T=1, same kernels as generation). Position j = distribution of y_j; j = 0 comes from the
  prefill's last position (A, B, E_m, F: the 8-bit prefill, i.e. identical to A; C: its own 4-bit prefill).
  A    prefill 8, decode 8 (check: top1 == y everywhere; logits also compared with generate's logits)
  E_m  prefill 8, decode: layers >= m at 8 bit, layers < m at 4 bit (m = 18, 24, 30; 0-based layer index)
  B    prefill 8, decode all 4 bit; also the output hidden state of layers 12, 18, 24, 30 (0-based; = HF
       hidden_states[L+1]) -> final norm -> lm_head
  F    prefill 8, decode all 3 bit (nested 843 state 3)
  C    prefill 4, decode 4 (fixed4); the prefill KV is rewritten by the 4-bit prefill
  State order per item: 8 -> E_18 -> E_24 -> E_30 -> B (monotone demotion, transition.apply_state) -> F (4 -> 3,
  nested_linear.demote_layer) -> C (3 -> 4, promote_layer from the host copy) -> 8 (apply_state, host copy).

Per token and condition (B, C, E_m, F): top1 id, top1 == y, top1 - top2 logit gap, probability gap, entropy (nats),
KL(A || cond) (nats), log p(y), rank of y (# logits > logit[y]). A: gap, prob gap, entropy, top1 == y, log p(y).

  python token_axis_probe.py --task vt --ctx 4096 --items 0:400 --device cuda:0 --out-dir D [--lane 0]
  python token_axis_probe.py --task hotpotqa_e --items 0:300 --device cuda:1 --out-dir D
  python token_axis_probe.py --task long --items 0:150 --device cuda:1 --out-dir D

Records: D/tokens_lane{lane}.jsonl, one line per item (per-token arrays); items already present in any
tokens_lane*.jsonl of D are skipped. D/settings.json: frozen task settings (merged per task).
"""

from __future__ import annotations

import argparse
import fcntl
import gc
import hashlib
import json
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "adaptive_weight"
for _d in (ROOT, ROOT / "calibration", REPO / "bench" / "datasets", REPO / "bench" / "run"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

from nested_longctx_eval import BF16_DIR, CKPT, Appender, Prompts, Score, StripThink  # noqa: E402

N_LAYERS = 36
MID = (12, 18, 24, 30)
EMS = (18, 24, 30)
VT_SETTINGS = REPO / "results" / "20261123T122746Z_ceiling" / "settings.json"
VT_OLD = {4096: REPO / "results" / "20261123T122746Z_ceiling", 16384: REPO / "results" / "20261123T122746Z_ceiling",
          8192: REPO / "results" / "20261123T122746Z_ceiling", 24576: REPO / "results" / "20261123T122746Z_ceiling",
          32768: REPO / "results" / "20261123T130000Z_ceiling32k"}
LB_DIR = {"hotpotqa_e": REPO / "results" / "20261125T062912Z_longbench_hotpot300",
          "2wikimqa_e": REPO / "results" / "20261125T071451Z_longbench_lp_2wiki_trivia_kv4"}
LONG_TASK = "gov_report_e"
# LongBench/config/dataset2prompt.json "gov_report" (THUDM/LongBench main); dataset2maxlen 512, here 256 // LongBench/config/dataset2prompt.json "gov_report" (THUDM/LongBench main); dataset2maxlen 512, 여기서는 256
LONG_PROMPT = ("You are given a report by a government agency. Write a one-page summary of the report.\n\nReport:\n"
               "{context}\n\nNow, write a one-page summary of the report.\n\nSummary:")
LONG_N, LONG_MAXP, LONG_NEW = 150, 16000, 256


def Now() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def G5(x: float) -> float:
    return float(f"{x:.5g}")


def MergeSettings(path: Path, key: str, val: dict[str, Any]) -> None:
    """settings.json[key] = val (frozen: an existing different value is an error). Locked read-modify-write."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_suffix(".lock"), "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        st = json.loads(path.read_text()) if path.exists() else {}
        if key in st and st[key] != val:
            raise SystemExit(f"[error] {path}[{key}] differs from these args:\n{st[key]}\nvs\n{val}")
        if key not in st:
            st[key] = val
            path.write_text(json.dumps(st, indent=2) + "\n")


def ReadDone(out: Path) -> set[tuple]:
    done = set()
    for p in out.glob("tokens_lane*.jsonl"):
        for line in p.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            done.add((r["task"], int(r["ctx"]), int(r["item"])))
    return done


def ReadOld(paths, keyf, filt) -> dict:
    out = {}
    for p in paths:
        for line in Path(p).read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if filt(r):
                out[keyf(r)] = r
    return out


# Items // 항목 생성


def BuildItems(args, tok) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """[{item, prompt, max_new, prompt_sha1, meta..., old_output, old_sha1}], settings."""
    a, b = (int(x) for x in args.items.split(":"))
    items: list[dict[str, Any]] = []
    if args.task == "vt":
        st = json.loads(VT_SETTINGS.read_text())
        p = Prompts(tok, st)
        old = {}
        od = VT_OLD.get(args.ctx)
        if od is not None:
            old = ReadOld(sorted(od.glob("records_lane*.jsonl")), lambda r: int(r["item"]),
                           lambda r: r["task"] == "vt" and int(r["ctx"]) == args.ctx and r.get("cfg_name") == "fixed8"
                           and r.get("kvq", "none") == "none")
        mx = int(st["vt_max_new"]) if args.max_new is None else args.max_new
        for i in range(a, b):
            pr = p.Get("vt", args.ctx, i)
            o = old.get(i)
            items.append({"item": i, "prompt": pr["prompt"], "max_new": mx, "pr": pr,
                          "old_output": None if o is None else o["output"],
                          "old_sha1": None if o is None else o["prompt_sha1"]})
        sett = {"source": f"nested_longctx_eval.Prompts with {VT_SETTINGS.relative_to(REPO)} (as ceiling_eval)",
                "max_new": mx, "fixed8_ref": str(od.relative_to(REPO)) if od else None}
        return items, sett
    import longbench_eval as lbe

    if args.task in LB_DIR:
        d = LB_DIR[args.task]
        st = json.loads((d / "settings.json").read_text())
        sel = json.loads((d / "selection.json").read_text())[args.task]
        data = lbe.LoadTask(Path(st["data_dir"]), args.task)
        builder = lbe.Builder(tok, int(st["max_prompt_tokens"]))
        mx = int(st["max_new"][args.task]) if args.max_new is None else args.max_new
        recp = sorted(d.glob("records_lane*.jsonl")) + sorted(d.glob("lp_records_lane*.jsonl"))
        old = ReadOld(recp, lambda r: (r.get("cfg_name"), int(r["idx"])), lambda r: r["task"] == args.task)
        sett = {"source": f"longbench_eval.load_task/select/Builder; selection and settings of {d.relative_to(REPO)}",
                "max_prompt_tokens": int(st["max_prompt_tokens"]), "max_new": mx, "n_selected": len(sel),
                "fixed8_ref": f"{d.relative_to(REPO)} cfg_name fixed8 (kvq none)" if args.task == "hotpotqa_e"
                else None}
        for j in range(a, min(b, len(sel))):
            idx = int(sel[j])
            pr = builder.Build(args.task, data[idx])
            o8 = old.get(("fixed8", idx))
            sha_any = next((r["prompt_sha1"] for k, r in old.items() if k[1] == idx), None)
            items.append({"item": j, "idx": idx, "_id": data[idx]["_id"], "length": int(data[idx]["length"]),
                          "answers": data[idx]["answers"], "prompt": pr["prompt"], "max_new": mx,
                          "truncated": pr["truncated"],
                          "old_output": None if o8 is None else o8["output"], "old_sha1": sha_any})
        return items, sett
    if args.task == "long":
        lbe.PROMPT[LONG_TASK] = LONG_PROMPT  # Runtime entries only (longbench_eval.py itself is not changed) // 런타임 항목만 등록 (longbench_eval.py 자체는 변경하지 않음)
        lbe.MAXLEN[LONG_TASK] = LONG_NEW
        data_dir = REPO / "data" / "longbench_v1"
        data = lbe.LoadTask(data_dir, LONG_TASK)
        sel = lbe.Select(data, LONG_TASK, LONG_N, 0)
        builder = lbe.Builder(tok, LONG_MAXP)
        mx = LONG_NEW if args.max_new is None else args.max_new
        sett = {"source": f"LongBench-E {LONG_TASK} (data/longbench_v1/data/{LONG_TASK}.jsonl extracted from the "
                          "cached zai-org/LongBench data.zip), longbench_eval.load_task/select(n=150, seed 0)/Builder "
                          "(pred.py head+tail truncation, Qwen3 chat template enable_thinking=False)",
                "prompt": LONG_PROMPT, "max_prompt_tokens_raw": LONG_MAXP, "max_new": mx, "n_selected": len(sel),
                "selection": sel, "fallback_fineweb": False, "fixed8_ref": None}
        for j in range(a, min(b, len(sel))):
            idx = int(sel[j])
            pr = builder.Build(LONG_TASK, data[idx])
            items.append({"item": j, "idx": idx, "_id": data[idx]["_id"], "length": int(data[idx]["length"]),
                          "answers": data[idx]["answers"],
                          "prompt": pr["prompt"], "max_new": mx, "truncated": pr["truncated"],
                          "old_output": None, "old_sha1": None})
        return items, sett
    raise SystemExit(f"[error] unknown task {args.task}")


# Probe // 프로브


def TokStats(l, y, lp_a=None) -> dict[str, list]:
    """L float32 [n, V] logits, y long [n]; lpA float32 [n, V] reference log-probs (A)."""
    import torch

    lp = torch.log_softmax(l, dim=-1)
    v, ix = l.topk(2, dim=-1)
    p2 = lp.gather(1, ix).exp()
    ent = -(lp.exp() * lp).sum(-1)
    ly = l.gather(1, y[:, None])
    res = {"top1": ix[:, 0].tolist(), "eq_y": (ix[:, 0] == y).tolist(),
           "gap": [G5(x) for x in (v[:, 0] - v[:, 1]).tolist()],
           "pgap": [G5(x) for x in (p2[:, 0] - p2[:, 1]).tolist()],
           "ent": [G5(x) for x in ent.tolist()],
           "lp_y": [G5(x) for x in lp.gather(1, y[:, None])[:, 0].tolist()],
           "rank_y": (l > ly).sum(-1).tolist()}
    if lp_a is not None:
        kl = (lp_a.exp() * (lp_a - lp)).sum(-1).clamp_min(0)
        res["kl"] = [G5(x) for x in kl.tolist()]
    del lp, p2, ent
    return res


class Probe:
    def __init__(self, dev, log) -> None:
        import torch

        from nested_linear import LoadNestedModel
        from transition import TakeHostCopy, HostSegments

        self.dev = dev
        self.log = log
        _, self.model, self.info = LoadNestedModel(BF16_DIR, CKPT["843"], 8, str(dev), log=log)
        self.host3 = TakeHostCopy(self.model, to_bits=3, Pin=True, log=log)  # seg1 (4->3) + seg2 (8->4) // seg1 (4->3) + seg2 (8->4) 호스트 복사본
        h4 = HostSegments()  # 8 <-> 4 view for transition.apply_state (seg2 only, same host buffer) // transition.apply_state용 8 <-> 4 뷰 (seg2 전용, 동일 호스트 버퍼)
        h4.update({k: v for k, v in self.host3.items() if k[1].startswith("seg2_")})
        h4.to_bits, h4.memory, h4.buf, h4.nbytes = 4, self.host3.memory, self.host3.buf, 0
        self.host4 = h4
        self.mid_on = False
        self.mid: list = []
        layers = self.model.model.layers
        for l in MID:
            layers[l].register_forward_hook(self.Hook(l))
        self.eos = self.model.generation_config.eos_token_id
        torch.cuda.synchronize(dev)

    def Hook(self, l):
        def F(_m, _inp, out):
            if self.mid_on:
                h = out[0] if isinstance(out, tuple) else out
                self.mid.append((l, h[0, -1].detach().clone()))
        return F

    # States // 상태 전환
    def Bits(self) -> list[int]:
        from nested_linear import LayerBits

        return LayerBits(self.model, N_LAYERS)

    def Set84(self, target: list[int]) -> float:
        from transition import ApplyState

        return float(ApplyState(self.model, target, host=self.host4)["seconds"])

    def To3(self) -> float:
        import torch

        from nested_linear import DemoteLayer

        t0 = time.perf_counter()
        for l, b in enumerate(self.Bits()):
            if b != 4:
                raise RuntimeError(f"layer {l} at {b} bits before 4 -> 3")
            DemoteLayer(self.model, l, 3)
        torch.cuda.synchronize(self.dev)
        return time.perf_counter() - t0

    def From3(self) -> float:
        import torch

        from nested_linear import PromoteLayer

        t0 = time.perf_counter()
        for l, b in enumerate(self.Bits()):
            if b == 3:
                PromoteLayer(self.model, l, 4, self.host3, NonBlocking=self.host3.IsPinned)
        torch.cuda.synchronize(self.dev)
        return time.perf_counter() - t0

    def Reset8(self) -> float:
        t = 0.0
        if 3 in self.Bits():
            t += self.From3()
        if self.Bits() != [8] * N_LAYERS:
            t += self.Set84([8] * N_LAYERS)
        return t

    # Passes // 패스 실행
    def Forced(self, cache, n_in: int, y: list[int], Mid: bool = False):
        """Feed y[0..n-2] one token at a time after cropping the cache to n_in; logits fp32 [n-1, V] for positions
        1..n-1 (+ mid hidden [n-1, len(MID), H])."""
        import torch

        from ceiling_eval import CropCache

        CropCache(cache, n_in)
        lg, hs = [], []
        self.mid_on = Mid
        with torch.no_grad():
            for j in range(len(y) - 1):
                self.mid = []
                o = self.model(input_ids=torch.tensor([[y[j]]], device=self.dev), past_key_values=cache,
                               use_cache=True, position_ids=torch.tensor([[n_in + j]], device=self.dev))
                lg.append(o.logits[0, -1])
                if Mid:
                    hs.append(torch.stack([h for _L, h in sorted(self.mid, key=lambda t: t[0])]))
                del o
        self.mid_on = False
        l = torch.stack(lg).float() if lg else None
        hid_states = torch.stack(hs) if hs else None
        return l, hid_states

    def MidStats(self, h, final_top1, y) -> dict[str, dict[str, list]]:
        """H [n, len(MID), hidden] -> per layer: gap, pgap, eq_final, eq_y."""
        import torch

        m = self.model
        res = {}
        with torch.no_grad():
            for k, l in enumerate(MID):
                lg = m.lm_head(m.model.norm(h[:, k][:, None, :]))[:, 0].float()
                v, ix = lg.topk(2, dim=-1)
                lp = torch.log_softmax(lg, dim=-1)
                p2 = lp.gather(1, ix).exp()
                res[str(l)] = {"gap": [G5(x) for x in (v[:, 0] - v[:, 1]).tolist()],
                               "pgap": [G5(x) for x in (p2[:, 0] - p2[:, 1]).tolist()],
                               "top1": ix[:, 0].tolist(),
                               "eq_final": (ix[:, 0] == final_top1).tolist(), "eq_y": (ix[:, 0] == y).tolist()}
                del lg, lp
        return res

    def RunItem(self, it: dict[str, Any], tok) -> dict[str, Any]:
        import torch

        from ceiling_eval import CropCache
        from kv_prealloc import PreallocCache

        dev = self.dev
        t: dict[str, float] = {}
        t["reset_s"] = self.Reset8()
        ids = tok(it["prompt"], return_tensors="pt", add_special_tokens=False)
        ids = {k: v.to(dev) for k, v in ids.items()}
        n_in = int(ids["input_ids"].shape[1])
        mx = int(it["max_new"])
        cache = PreallocCache(N_LAYERS, n_in + mx + 8)

        # Reference pass (R) // 기준선 패스 (R)
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        self.mid_on, self.mid = True, []
        with torch.no_grad():
            out = self.model.generate(**ids, max_new_tokens=mx, do_sample=False, past_key_values=cache,
                                      output_logits=True, return_dict_in_generate=True)
        self.mid_on = False
        torch.cuda.synchronize(dev)
        t["R_s"] = time.perf_counter() - t0
        mid0 = torch.stack([h for _L, h in sorted(self.mid[: len(MID)], key=lambda t: t[0])])  # Prefill last pos // prefill 마지막 위치 hidden state
        self.mid = []
        y = [int(x) for x in out.sequences[0, n_in:].tolist()]
        n = len(y)
        r_lg = torch.stack([x[0] for x in out.logits]).float()  # [n, V] generate's logits // [n, V] generate 출력 로짓
        del out
        text = tok.decode(y, skip_special_tokens=True)
        yt = torch.tensor(y, device=dev)
        eos = self.eos if isinstance(self.eos, list) else [self.eos]
        rec: dict[str, Any] = {"n_in": n_in, "n_tok": n, "y": y, "eos_end": bool(n and y[-1] in eos),
                               "output": text, "pos": list(range(n))}
        rec["R_eq_fixed8"] = None if it["old_output"] is None else (text == it["old_output"])

        # Pass A (all-4-bit baseline) // 패스 A (전체 4bit 기준선)
        t0 = time.perf_counter()
        LA, _ = self.Forced(cache, n_in, y)
        LA = r_lg[:1] if LA is None else torch.cat([r_lg[:1], LA])
        t["A_s"] = time.perf_counter() - t0
        lp_a = torch.log_softmax(LA, dim=-1)
        s_a = TokStats(LA, yt)
        rec["A"] = {k: s_a[k] for k in ("eq_y", "gap", "pgap", "ent", "lp_y")}
        rec["A_top1_eq_y_all"] = all(s_a["eq_y"])
        rec["A_vs_R_logit_maxdiff"] = G5(float((LA - r_lg).abs().max())) if n else 0.0
        a_eq = s_a["eq_y"]
        del r_lg

        def Cond(name: str, Mid: bool = False, first=None) -> None:
            t1 = time.perf_counter()
            l, h = self.Forced(cache, n_in, y, Mid=Mid)
            f0 = LA[:1] if first is None else first
            l = f0 if l is None else torch.cat([f0, l])
            t[f"{name}_s"] = time.perf_counter() - t1
            s = TokStats(l, yt, lp_a)
            rec[name] = s
            if Mid:
                h_f = mid0[None] if h is None else torch.cat([mid0[None], h])
                rec["B_mid"] = self.MidStats(h_f, torch.tensor(s["top1"], device=dev), yt)
            del l, h

        # E_18 -> E_24 -> E_30 -> B: monotone demotion // E_18 -> E_24 -> E_30 -> B: 단조 강등
        for m in EMS:
            t[f"to_E{m}_s"] = self.Set84([4 if l < m else 8 for l in range(N_LAYERS)])
            Cond(f"E{m}")
        t["to_B_s"] = self.Set84([4] * N_LAYERS)
        Cond("B", Mid=True)
        t["to_F_s"] = self.To3()
        Cond("F")
        t["to_C_s"] = self.From3()
        # C: 4-bit prefill (rewrites the prompt KV), then forced decode at 4 bit // C: 4bit prefill (프롬프트 KV 재작성) 후 4bit 강제 디코드
        CropCache(cache, 0)
        t1 = time.perf_counter()
        with torch.no_grad():
            o = self.model(**ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
        C0 = o.logits[0, -1:].float()
        del o
        torch.cuda.synchronize(dev)
        t["C_prefill_s"] = time.perf_counter() - t1
        Cond("C", first=C0)
        del C0, lp_a, LA, mid0, cache, ids
        rec["times"] = {k: round(v, 4) for k, v in t.items()}
        rec["_a_eq"] = a_eq
        return rec


def Main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=["vt", "hotpotqa_e", "2wikimqa_e", "long"], required=True)
    ap.add_argument("--ctx", type=int, default=0, help="vt prompt length (ignored for LongBench tasks)")
    ap.add_argument("--items", required=True, help="a:b (vt item ids; LongBench: positions in the selection)")
    ap.add_argument("--device", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-new", type=int, default=None, help="default: vt settings / LongBench maxlen / 256 (long)")
    ap.add_argument("--lane", type=int, default=None, help="records file tokens_lane{lane}.jsonl (default: device index)")
    args = ap.parse_args()

    import torch
    from transformers import AutoTokenizer

    if args.task != "vt":
        args.ctx = 0
    dev = torch.device(args.device)
    torch.cuda.set_device(dev)
    lane = args.lane if args.lane is not None else (dev.index or 0)
    out: Path = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    def Log(msg: str) -> None:
        print(f"[tap lane{lane} {datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)

    tok = AutoTokenizer.from_pretrained(str(BF16_DIR))
    items, sett = BuildItems(args, tok)
    tname = LONG_TASK if args.task == "long" else args.task
    MergeSettings(out / "settings.json", f"{tname}|{args.ctx}", sett)
    MergeSettings(out / "settings.json", "_conditions", {
        "R": "all 8 bit prefill + greedy decode (model.generate, PreallocCache, kv fp16)",
        "A": "prefill 8, forced decode 8", "B": "prefill 8, forced decode all 4",
        "C": "prefill 4, forced decode 4", "E_m": "prefill 8, forced decode layers >= m (0-based) 8, < m 4; m=18,24,30",
        "F": "prefill 8, forced decode all 3 (nested 843)",
        "mid": "B: output of decoder layers 12,18,24,30 (0-based; HF hidden_states[L+1]) -> model.norm -> lm_head",
        "pos0": "distribution of y_0 = prefill last position (A/B/E/F: 8-bit prefill = A; C: 4-bit prefill); "
                "B_mid pos0 from the 8-bit prefill",
        "kl": "KL(A || cond), nats; rank_y = number of logits > logit[y]", "ckpt": str(CKPT["843"]),
        "kvq": "none"})
    done = ReadDone(out)
    todo = [it for it in items if (tname, args.ctx, it["item"]) not in done]
    Log(f"task={tname} ctx={args.ctx} items={args.items} n={len(items)} pending={len(todo)} device={dev}")
    if not todo:
        return 0
    p = Probe(dev, Log)
    app = Appender(out / f"tokens_lane{lane}.jsonl")
    errp = out / f"errors_lane{lane}.jsonl"
    agg = {"n": 0, "tok": 0, "a_bad": 0, "r_cmp": 0, "r_eq": 0, "B_mis": 0, "C_mis": 0, "sha_bad": 0}
    t_lane = time.perf_counter()
    for k, it in enumerate(todo):
        sha = hashlib.sha1(it["prompt"].encode()).hexdigest()[:16]
        try:
            t0 = time.perf_counter()
            r = p.RunItem(it, tok)
        except torch.OutOfMemoryError as e:
            with errp.open("a") as f:
                f.write(json.dumps({"task": tname, "ctx": args.ctx, "item": it["item"], "error": f"OOM: {str(e)[:200]}",
                                    "t": Now()}) + "\n")
            Log(f"OOM item {it['item']}: {str(e)[:160]}")
            gc.collect()
            torch.cuda.empty_cache()
            continue
        a_eq = r.pop("_a_eq")
        rec = {"task": tname, "ctx": args.ctx, "item": it["item"], "prompt_sha1": sha,
               "prompt_sha1_eq_old": None if it["old_sha1"] is None else sha == it["old_sha1"]}
        for kk in ("idx", "_id", "length", "truncated"):
            if kk in it:
                rec[kk] = it[kk]
        if args.task == "vt":
            sc = Score("vt", it["pr"], StripThink(r["output"]))
            rec.update({"score": sc["score"], "strict": sc["strict"]})
        elif args.task in LB_DIR:
            import longbench_eval as lbe

            rec["score"] = lbe.ScoreItem(args.task, StripThink(r["output"]), list(it["answers"]))
        rec.update(r)
        rec.update({"lane": lane, "device": str(dev), "item_s": round(time.perf_counter() - t0, 3), "t": Now()})
        app.Write(rec)
        agg["n"] += 1
        agg["tok"] += r["n_tok"]
        agg["a_bad"] += sum(1 for x in a_eq if not x)
        agg["B_mis"] += sum(1 for x in r["B"]["eq_y"] if not x)
        agg["C_mis"] += sum(1 for x in r["C"]["eq_y"] if not x)
        agg["sha_bad"] += 1 if rec["prompt_sha1_eq_old"] is False else 0
        if r["R_eq_fixed8"] is not None:
            agg["r_cmp"] += 1
            agg["r_eq"] += 1 if r["R_eq_fixed8"] else 0
        if not r["A_top1_eq_y_all"]:
            Log(f"  WARN item {it['item']}: A top1 != y at {sum(1 for x in a_eq if not x)}/{len(a_eq)} tokens "
                f"(A vs generate logit max|diff| {r['A_vs_R_logit_maxdiff']})")
        if (k + 1) % 10 == 0 or k + 1 == len(todo) or k < 3:
            tk = max(1, agg["tok"])
            Log(f"  {k + 1}/{len(todo)} item {it['item']} n_in={r['n_in']} n_tok={r['n_tok']} {rec['item_s']:.1f}s | "
                f"tok={agg['tok']} A!=y {agg['a_bad']} R==fixed8 {agg['r_eq']}/{agg['r_cmp']} sha_bad {agg['sha_bad']} "
                f"B mis {100 * agg['B_mis'] / tk:.2f}% C mis {100 * agg['C_mis'] / tk:.2f}% "
                f"elapsed {time.perf_counter() - t_lane:.0f}s")
    Log(f"lane done: {agg}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(Main())
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)
