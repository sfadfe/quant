#!/usr/bin/env python3
"""Per-layer decode KL on the calib mix (adaptive_weight/results/calib_mix_v1, build_calib_mix.load_calib_mix).
Nested Qwen3-8B (843), KV fp16, no budget / arena. Open loop as token_axis_probe.py.

Per prompt (37 configurations):
  all8   all layers 8 bit: prefill + greedy decode (model.generate, PreallocCache, max_new_tokens from the record,
         stops at EOS) -> y_0..y_{n-1}. The prompt KV of this prefill is kept.
  A      forced all-8-bit decode: cache cropped to the prompt length, y_0..y_{n-2} fed one token at a time (T=1,
         decode path) -> distributions of y_1..y_{n-1} ("output positions", n-1 of them). y_0 comes from the 8-bit
         prefill in every configuration (prefill is always 8 bit), so position 0 is not an output position here.
  L<i>   i = 0..35: same forced pass with layer i reading 4 bit (top 4 bits of its nested 8-bit code; BitView-style
         read switch, no copy) and the other 35 layers 8 bit. The cache is cropped back to the prompt length before
         every pass, so output-token KV of one configuration never reaches the next; the prompt KV is never written.
Per prompt and layer: kl = mean over output positions of KL(A || L<i>) (nats), agree = share of output positions
whose top-1 equals y (all8's own token).

  python decode_layer_kl.py run --device cuda:0 --lane 0 --out-dir D --run-id R [--eta results/_queue/step33.eta]
  python decode_layer_kl.py check --device cuda:0 --out-dir D [--n 3]
  python decode_layer_kl.py summarize --out-dir D
ㅁ
run: work order = calib prompts (sources round-robin) then heldout prompts (sources round-robin). Workers on several
cards share D: each claims the next prompt under D/claims.lock (claims_<run-id>.txt); prompts already in any
D/records_lane*.jsonl are skipped (resume). --roles calib limits a lane to calib prompts (it exits when none are left
to claim). When every calib prompt has a record, D/calib_top.json (plain mean over the calib prompts, layers by KL,
top5/top10) is written and copied to results/_queue/calib_top.json. summarize: tables on CPU from the records -> D/summary.md, summary.json
(D/verdict.md, if present, is put at the top of summary.md).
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
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "adaptive_weight"
for _d in (ROOT, ROOT / "calibration", REPO / "bench" / "datasets", REPO / "bench" / "run"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

N_LAYERS = 36
OLD_SUMMARY = REPO / "results" / "20261123T120441Z_layer_rank128" / "summary.json"
KST = timezone(timedelta(hours=9))


def Now() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def G5(x: float) -> float:
    return float(f"{x:.5g}")


# Work list // 작업 목록


def WorkOrder() -> list[dict[str, Any]]:
    """calib (sources round-robin, file order) then heldout (sources round-robin). Each role read with its own
    load_calib_mix call."""
    from build_calib_mix import LoadCalibMix

    out: list[dict[str, Any]] = []
    for role in ("calib", "heldout"):
        by = LoadCalibMix(role)
        for s, recs in by.items():
            for r in recs:
                if r["role"] != role or r["source"] != s:
                    raise RuntimeError(f"record {r['source']}/{r['item']} role {r['role']} under {role}/{s}")
        srcs = list(by) 
        for k in range(max(len(v) for v in by.values())):
            for s in srcs:
                if k < len(by[s]):
                    out.append(by[s][k])
    return out


def KeyOf(r: dict[str, Any]) -> str:
    return f"{r['source']}|{r['item']}"


def ReadRecords(out: Path) -> list[dict[str, Any]]:
    recs = []
    for p in sorted(out.glob("records_lane*.jsonl")):
        for line in p.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                recs.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return recs


# Model // 모델 로드

    def __init__(self, dev, log) -> None:
        import torch

        from nested_linear import LayerModules, LoadNestedModel
        from nested_longctx_eval import BF16_DIR, CKPT
        from token_axis_closed import BitView

        self.dev = dev
        self.log = log  
        self.ckpt = str(CKPT["843"])
        _, self.model, self.info = LoadNestedModel(BF16_DIR, CKPT["843"], 8, str(dev), log=log)
        self.view = BitView(self.model)
        self.layer_ids = [{id(x) for x in LayerModules(self.model, l)} for l in range(N_LAYERS)]
        eos = self.model.generation_config.eos_token_id
        self.eos = set(eos if isinstance(eos, list) else [eos])
        torch.cuda.synchronize(dev)

    # Bit view: one layer at 4 bit // 비트 뷰: 한 개 층만 4bit로 설정
    def SetOnly(self, i: int) -> None:
        v = self.view
        if v.stash is not None or any(m.n_present != 3 for m in v.mods):
            raise RuntimeError(f"set_only({i}) from a non-8-bit state")
        ids = self.layer_ids[i]
        v.stash = [x._seg_fields.pop() if id(x) in ids else None for x in v.mods]
        for x, f in zip(v.mods, v.stash):
            if f is not None:
                x.n_present -= 1

    def All8(self) -> None:
        self.view.Set(8)
        if any(m.n_present != 3 for m in self.view.mods):
            raise RuntimeError("view not back at 8 bit")

    def Bits(self) -> list[int]:
        from nested_linear import LayerBits

        return LayerBits(self.model, N_LAYERS)

    # Passes // 순전파 패스
    def Forced(self, cache, n_in: int, y: list[int]):
        """Crop to n_in, feed y[0..n-2] one token at a time; logits fp32 [n-1, V] (distributions of y[1..n-1])."""
        import torch

        from ceiling_eval import CropCache

        CropCache(cache, n_in)
        lg = []
        with torch.no_grad():
            for j in range(len(y) - 1):
                o = self.model(input_ids=torch.tensor([[y[j]]], device=self.dev), past_key_values=cache,
                               use_cache=True, position_ids=torch.tensor([[n_in + j]], device=self.dev))
                lg.append(o.logits[0, -1])
                del o
        return torch.stack(lg).float()

    @staticmethod
    def KvFp(cache, n_in: int):
        """Exact fingerprint of the prompt KV: per layer, int64 sum and sum of squares of the fp16 bit patterns."""
        import torch

        fp = []
        for l in cache.layers:
            for b in (l.kb, l.vb):
                x = b[:, :, :n_in].contiguous().view(torch.int16).to(torch.int64)
                fp.append(torch.stack([x.sum(), (x * x).sum()]))
                del x
        return torch.stack(fp)

    def Generate(self, ids, mx: int):
        import torch

        from kv_prealloc import PreallocCache

        n_in = int(ids["input_ids"].shape[1])
        cache = PreallocCache(N_LAYERS, n_in + mx + 8)
        with torch.no_grad():
            out = self.model.generate(**ids, max_new_tokens=mx, do_sample=False, past_key_values=cache,
                                      output_logits=True, return_dict_in_generate=True)
        y = [int(x) for x in out.sequences[0, n_in:].tolist()]
        r_lg = torch.stack([x[0] for x in out.logits]).float()
        del out
        return cache, n_in, y, r_lg

    def RunPrompt(self, rec: dict[str, Any], tok) -> dict[str, Any]:
        import torch

        dev = self.dev
        t: dict[str, float] = {}
        if self.Bits() != [8] * N_LAYERS:
            raise RuntimeError(f"not all 8 bit at prompt start: {self.Bits()}")
        ids = tok(rec["prompt"], return_tensors="pt", add_special_tokens=False)
        ids = {k: v.to(dev) for k, v in ids.items()}
        mx = int(rec["max_new_tokens"])
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        cache, n_in, y, r_lg = self.Generate(ids, mx)
        torch.cuda.synchronize(dev)
        t["gen_s"] = time.perf_counter() - t0
        n = len(y)
        res: dict[str, Any] = {"n_in": n_in, "n_tok": n, "n_pos": max(0, n - 1), "y": y,
                               "eos_end": bool(n and y[-1] in self.eos)}
        if n < 2:
            res.update({"kl": None, "agree": None, "kl_pos": None, "A_top1_ne_y": 0, "A_vs_gen_maxdiff": 0.0,
                        "kv_unchanged": True, "times": {k: round(v, 4) for k, v in t.items()}})
            del cache, r_lg
            return res
        y1 = torch.tensor(y[1:], device=dev)
        fp0 = self.KvFp(cache, n_in)
        t0 = time.perf_counter()
        LA = self.Forced(cache, n_in, y)
        torch.cuda.synchronize(dev)
        t["A_s"] = time.perf_counter() - t0
        res["A_top1_ne_y"] = int((LA.argmax(-1) != y1).sum())
        res["A_vs_gen_maxdiff"] = G5(float((LA - r_lg[1:]).abs().max()))
        del r_lg
        lp_a = torch.log_softmax(LA, dim=-1)
        p_a = lp_a.exp()
        del LA
        kl, agree, klpos = [], [], []
        t0 = time.perf_counter()
        for i in range(N_LAYERS):
            self.SetOnly(i)
            try:
                l = self.Forced(cache, n_in, y)
            finally:
                self.All8()
            lp = torch.log_softmax(l, dim=-1)
            k = (p_a * (lp_a - lp)).sum(-1).clamp_min(0)
            a = (l.argmax(-1) == y1).float()
            kl.append(G5(float(k.mean())))
            agree.append(G5(float(a.mean())))
            klpos.append([G5(x) for x in k.tolist()])
            del l, lp, k, a
        torch.cuda.synchronize(dev)
        t["layers_s"] = time.perf_counter() - t0
        res["kv_unchanged"] = bool(torch.equal(fp0, self.KvFp(cache, n_in)))
        res.update({"kl": kl, "agree": agree, "kl_pos": klpos, "times": {k: round(v, 4) for k, v in t.items()}})
        del cache, lp_a, p_a, fp0, ids
        return res


# Run // 실행


class Claims:
    def __init__(self, out: Path, run_id: str, lane: int) -> None:
        self.lock = out / "claims.lock"
        self.path = out / f"claims_{run_id}.txt"
        self.lane = lane

    def Claim(self, order: list[dict[str, Any]], done: set[str]) -> dict[str, Any] | None:
        with open(self.lock, "w") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            taken = set()
            if self.path.exists():
                taken = {ln.split("\t", 1)[1] for ln in self.path.read_text().splitlines() if "\t" in ln}
            for r in order:
                k = KeyOf(r)
                if k in done or k in taken:
                    continue
                with self.path.open("a") as f:
                    f.write(f"{self.lane}\t{k}\n")
                return r
        return None


def WriteEta(out: Path, eta: Path, order: list[dict[str, Any]], run_start: str) -> None:
    """Seconds per prompt (all records, by source where measured) and projected finish, KST. Calib phase on 2 cards,
    heldout phase on 1 card (cuda:0)."""
    recs = ReadRecords(out)
    done = {r["key"] for r in recs}
    cur = [r for r in recs if r.get("run_id") == run_start]
    lanes = sorted({r["lane"] for r in cur})
    by_src: dict[str, list[float]] = {}
    for r in recs:
        by_src.setdefault(r["source"], []).append(r["item_s"])
    allm = sum(r["item_s"] for r in recs) / max(1, len(recs))

    def Cost(rs):
        return sum((sum(by_src[r["source"]]) / len(by_src[r["source"]])) if r["source"] in by_src else allm
                   for r in rs)

    rem_c = [r for r in order if KeyOf(r) not in done and r["role"] == "calib"]
    rem_h = [r for r in order if KeyOf(r) not in done and r["role"] == "heldout"]
    t_c = Cost(rem_c) / 2
    t_h = Cost(rem_h)
    t_now = datetime.now(KST)
    lines = [f"updated {t_now.strftime('%F %T')} KST (run {run_start})",
             f"done {len(done)}/{len(order)} prompts; this run {len(cur)} on lanes {lanes}",
             f"s/prompt (one card), all records: mean {allm:.1f}"]
    for lane in lanes:
        xs = [r["item_s"] for r in cur if r["lane"] == lane]
        lines.append(f"  lane {lane} (this run): {len(xs)} prompts, mean {sum(xs) / len(xs):.1f} s")
    for s, xs in by_src.items():
        lines.append(f"  {s}: {len(xs)} prompts, mean {sum(xs) / len(xs):.1f} s")
    lines.append(f"calib remaining {len(rem_c)} prompts on 2 cards, est {t_c / 3600:.2f} h -> calib_top.json about "
                 f"{(t_now + timedelta(seconds=t_c)).strftime('%F %T')} KST")
    lines.append(f"heldout remaining {len(rem_h)} prompts on cuda:0 only, est {t_h / 3600:.2f} h "
                 f"(unmeasured sources at the overall mean)")
    lines.append(f"projected finish {(t_now + timedelta(seconds=t_c + t_h)).strftime('%F %T')} KST")
    eta.write_text("\n".join(lines) + "\n")


CALIB_TOP_COPY = REPO / "results" / "_queue" / "calib_top.json"


def MaybeCalibTop(out: Path, order: list[dict[str, Any]], log) -> None:
    """Once every calib prompt has a record (or an error record), write out/calib_top.json and its copy at
    results/_queue/calib_top.json: 36 layers by plain mean KL over the calib prompts (largest first). Call under
    claims.lock."""
    import shutil

    p = out / "calib_top.json"
    if p.exists():
        return
    recs = {r["key"]: r for r in ReadRecords(out)}
    errs = set()
    for ep in out.glob("errors_lane*.jsonl"):
        for line in ep.read_text().splitlines():
            try:
                errs.add(json.loads(line)["key"])
            except (json.JSONDecodeError, KeyError):
                continue
    ck = [KeyOf(r) for r in order if r["role"] == "calib"]
    if any(k not in recs and k not in errs for k in ck):
        return
    rs = [recs[k] for k in ck if k in recs]
    if any(r["role"] != "calib" for r in rs):
        raise RuntimeError("non-calib record in the calib table")
    use = [r for r in rs if r["kl"] is not None]
    mean = [sum(r["kl"][i] for r in use) / len(use) for i in range(N_LAYERS)]
    rk = sorted(range(N_LAYERS), key=lambda i: -mean[i])
    obj = {"what": "per-layer decode KL, calib mix (lcc_e, niah_mk, fineweb_edu): prefill all 8 bit, decode with "
                   "one layer at 4 bit, KL(all8 || that) per output position, mean per prompt, then plain mean "
                   "over the calib prompts (each prompt equal weight). Layers 0-based, largest KL first.",
           "run_dir": str(out.resolve().relative_to(REPO)) if out.resolve().is_relative_to(REPO) else str(out),
           "n_calib_prompts": len(ck), "n_records": len(rs), "n_with_output_positions": len(use),
           "missing_or_error": [k for k in ck if k not in recs],
           "ranked_layers": rk, "kl": {str(i): G5(mean[i]) for i in rk},
           "top5": rk[:5], "top10": rk[:10], "t": Now()}
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    tmp.replace(p)
    tmp2 = CALIB_TOP_COPY.with_suffix(".tmp")
    shutil.copyfile(p, tmp2)
    tmp2.replace(CALIB_TOP_COPY)
    log(f"calib_top.json written: top10 {rk[:10]} (n {len(use)}/{len(ck)})")


def CmdRun(args) -> int:
    import torch
    from transformers import AutoTokenizer

    from nested_longctx_eval import BF16_DIR, Appender

    dev = torch.device(args.device)
    torch.cuda.set_device(dev)
    lane = args.lane
    out: Path = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    def Log(msg: str) -> None:
        print(f"[dlk lane{lane} {datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)

    order = WorkOrder()
    roles = set(args.roles.split(","))
    mine = [r for r in order if r["role"] in roles]
    done = {r["key"] for r in ReadRecords(out)}
    Log(f"order {len(order)} prompts (this lane: roles {sorted(roles)}, {len(mine)}), done {len(done)}, "
        f"run {args.run_id}, device {dev}")
    with open(out / "claims.lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        MaybeCalibTop(out, order, Log)
    if all(KeyOf(r) in done for r in mine):
        return 0
    tok = AutoTokenizer.from_pretrained(str(BF16_DIR))
    runner = Runner(dev, Log)
    sett = out / "settings.json"
    if not sett.exists():
        sett.write_text(json.dumps({
            "data": "adaptive_weight/results/calib_mix_v1 via build_calib_mix.load_calib_mix(role)",
            "ckpt": runner.ckpt, "kv": "fp16 (PreallocCache), no quantization", "prefill": "all 8 bit",
            "reference": "all8 greedy generate, max_new_tokens from the record, EOS stops",
            "output_positions": "distributions of y_1..y_{n-1} from forced T=1 decode (y_0 = 8-bit prefill, same "
                                "for every configuration, not counted)",
            "configs": "A (all 8) + L0..L35 (layer i reads top 4 bits, others 8)",
            "kl": "per prompt mean over output positions of KL(A || L_i), nats",
            "agree": "per prompt share of output positions with top1 == y", "order": "calib then heldout, "
            "sources round-robin"}, indent=2) + "\n")
    app = Appender(out / f"records_lane{lane}.jsonl")
    errp = out / f"errors_lane{lane}.jsonl"
    c = Claims(out, args.run_id, lane)
    k = 0
    t_lane = time.perf_counter()
    while True:
        r = c.Claim(mine, done)
        if r is None:
            break
        sha = hashlib.sha1(r["prompt"].encode()).hexdigest()[:16]
        t0 = time.perf_counter()
        try:
            res = runner.RunPrompt(r, tok)
        except torch.OutOfMemoryError as e:
            with errp.open("a") as f:
                f.write(json.dumps({"key": KeyOf(r), "error": f"OOM: {str(e)[:200]}", "t": Now()}) + "\n")
            Log(f"OOM {KeyOf(r)}: {str(e)[:160]}")
            try:
                runner.All8()
            except Exception:  # noqa: BLE001
                pass
            gc.collect()
            torch.cuda.empty_cache()
            if r["role"] == "calib":
                with open(out / "claims.lock", "w") as lk:
                    fcntl.flock(lk, fcntl.LOCK_EX)
                    MaybeCalibTop(out, order, Log)
            continue
        rec = {"key": KeyOf(r), "role": r["role"], "source": r["source"], "half": r["half"], "item": r["item"],
               "item_id": r["item_id"], "stratum": r["stratum"], "prompt_tokens": r["prompt_tokens"],
               "prompt_sha1": sha, "prompt_sha1_eq_record": sha == r["prompt_sha1"][:16]
               if r.get("prompt_sha1") else None}
        rec.update(res)
        rec.update({"lane": lane, "device": str(dev), "run_id": args.run_id,
                    "item_s": round(time.perf_counter() - t0, 3), "t": Now()})
        app.Write(rec)
        k += 1
        warn = []
        if rec["n_in"] != r["prompt_tokens"]:
            warn.append(f"n_in {rec['n_in']} != prompt_tokens {r['prompt_tokens']}")
        if not rec["kv_unchanged"]:
            warn.append("PROMPT KV CHANGED")
        if rec["A_top1_ne_y"]:
            warn.append(f"A top1 != y at {rec['A_top1_ne_y']}/{rec['n_pos']} (maxdiff {rec['A_vs_gen_maxdiff']})")
        Log(f"{k} {rec['key']} {r['role']} n_in={rec['n_in']} n_pos={rec['n_pos']} {rec['item_s']:.1f}s "
            f"sumKL={sum(rec['kl']) if rec['kl'] else 0:.4f} elapsed {time.perf_counter() - t_lane:.0f}s"
            + (" | " + "; ".join(warn) if warn else ""))
        if r["role"] == "calib":
            with open(out / "claims.lock", "w") as lk:
                fcntl.flock(lk, fcntl.LOCK_EX)
                MaybeCalibTop(out, order, Log)
        if args.eta and (k == 10 or (k > 10 and (k - 10) % 50 == 0)):
            with open(out / "claims.lock", "w") as lk:
                fcntl.flock(lk, fcntl.LOCK_EX)
                WriteEta(out, args.eta, order, args.run_id)
    Log(f"lane done: {k} prompts in {time.perf_counter() - t_lane:.0f}s")
    if args.eta:
        with open(out / "claims.lock", "w") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            WriteEta(out, args.eta, order, args.run_id)
    return 0


# Check // 검증


def CmdCheck(args) -> int:
    """Sanity checks on a few calib prompts (shortest of each source): A reproduces y; repeated configurations are
    identical; one-layer configurations differ from A; the prompt KV is bit-identical (clone) after every pass;
    layer bits follow the view; the view of layer 16 at 4 bit equals a real demotion of layer 16."""
    import torch
    from transformers import AutoTokenizer

    from nested_longctx_eval import BF16_DIR

    dev = torch.device(args.device)
    torch.cuda.set_device(dev)
    out: Path = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    def Log(msg: str) -> None:
        print(f"[dlk check {datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)

    from build_calib_mix import LoadCalibMix

    by = LoadCalibMix("calib")
    picks = []
    for s, recs in by.items():
        picks.append(sorted(recs, key=lambda r: r["prompt_tokens"])[0])
    picks = picks[: args.n]
    tok = AutoTokenizer.from_pretrained(str(BF16_DIR))
    runner = Runner(dev, Log)
    rep = []
    for r in picks:
        ids = tok(r["prompt"], return_tensors="pt", add_special_tokens=False)
        ids = {k: v.to(dev) for k, v in ids.items()}
        t0 = time.perf_counter()
        cache, n_in, y, r_lg = runner.Generate(ids, int(r["max_new_tokens"]))
        c: dict[str, Any] = {"key": KeyOf(r), "n_in": n_in, "prompt_tokens": r["prompt_tokens"], "n_tok": len(y)}
        if len(y) < 2:
            c["skipped"] = "fewer than 2 output tokens"
            rep.append(c)
            continue
        y1 = torch.tensor(y[1:], device=dev)
        kv0 = [(l.kb[:, :, :n_in].clone(), l.vb[:, :, :n_in].clone()) for l in cache.layers]

        def KvSame() -> bool:
            return all(torch.equal(a, l.kb[:, :, :n_in]) and torch.equal(b, l.vb[:, :, :n_in])
                       for (a, b), l in zip(kv0, cache.layers))

        fp0 = runner.KvFp(cache, n_in)
        LA = runner.Forced(cache, n_in, y)
        c["A_top1_ne_y"] = int((LA.argmax(-1) != y1).sum())
        c["A_vs_gen_maxdiff"] = float((LA - r_lg[1:]).abs().max())
        c["kv_same_after_A"] = KvSame()
        LA2 = runner.Forced(cache, n_in, y)
        c["A_repeat_maxdiff"] = float((LA - LA2).abs().max())
        lp_a = torch.log_softmax(LA, dim=-1)
        p_a = lp_a.exp()
        per = {}
        for i in (0, 16, 35):
            runner.SetOnly(i)
            bits = runner.Bits()
            L1 = runner.Forced(cache, n_in, y)
            runner.All8()
            same1 = KvSame()
            runner.SetOnly(i)
            L2 = runner.Forced(cache, n_in, y)
            runner.All8()
            kl = float((p_a * (lp_a - torch.log_softmax(L1, dim=-1))).sum(-1).clamp_min(0).mean())
            per[i] = {"bits_ok": bits == [4 if l == i else 8 for l in range(N_LAYERS)],
                      "repeat_maxdiff": float((L1 - L2).abs().max()), "vs_A_maxdiff": float((L1 - LA).abs().max()),
                      "kl": kl, "kv_same": same1 and KvSame(), "agree": float((L1.argmax(-1) == y1).float().mean())}
            del L1, L2
        c["layers"] = per
        c["bits_all8_after"] = runner.Bits() == [8] * N_LAYERS
        c["kv_fp_same"] = bool(torch.equal(fp0, runner.KvFp(cache, n_in)))
        c["seconds"] = round(time.perf_counter() - t0, 2)
        rep.append(c)
        Log(json.dumps(c))
        del cache, kv0, LA, LA2, lp_a, p_a, r_lg
        gc.collect()
        torch.cuda.empty_cache()
    # View vs real demotion of layer 16 (first pick, first 32 output tokens) // 층 16의 비트 뷰 대 실제 강등 비교 (첫 번째 선택, 첫 32개 출력 토큰)
    from transition import ApplyState, TakeHostCopy

    r = picks[0]
    ids = tok(r["prompt"], return_tensors="pt", add_special_tokens=False)
    ids = {k: v.to(dev) for k, v in ids.items()}
    cache, n_in, y, _ = runner.Generate(ids, 32)
    runner.SetOnly(16)
    l_v = runner.Forced(cache, n_in, y)
    runner.All8()
    host = TakeHostCopy(runner.model, to_bits=4, Pin=False, log=Log)
    ApplyState(runner.model, [4 if l == 16 else 8 for l in range(N_LAYERS)], host=host)
    l_r = runner.Forced(cache, n_in, y)
    ApplyState(runner.model, [8] * N_LAYERS, host=host)
    host.Close()
    del host
    gc.collect()
    from token_axis_closed import BitView

    runner.view = BitView(runner.model)
    LA = runner.Forced(cache, n_in, y)
    LA0 = None
    vr = {"key": KeyOf(r), "n_pos": len(y) - 1, "view_vs_real_maxdiff": float((l_v - l_r).abs().max()),
          "view_vs_A_maxdiff": float((l_v - LA).abs().max()), "bits_after": runner.Bits() == [8] * N_LAYERS}
    del LA0
    Log(f"view vs real: {vr}")
    (out / "check.json").write_text(json.dumps({"prompts": rep, "view_vs_real_layer16": vr, "t": Now()}, indent=2)
                                    + "\n")
    return 0


# Summarize // 요약


def CmdSummarize(args) -> int:
    import numpy as np
    from scipy.stats import spearmanr

    from build_calib_mix import ROLE, SOURCES

    out: Path = args.out_dir
    recs = ReadRecords(out)
    seen: dict[str, dict] = {}
    for r in recs:
        seen[r["key"]] = r  # Last record per key // 키당 마지막 레코드 유지
    recs = list(seen.values())
    calib_src = [s for s, v in SOURCES.items() if v[0] == "calib"]
    held_src = [s for s, v in SOURCES.items() if v[0] == "heldout"]
    for r in recs:
        if ROLE[r["source"]] != r["role"]:
            raise SystemExit(f"[error] {r['key']}: role {r['role']} != {ROLE[r['source']]}")
    rng = np.random.default_rng(20261130)
    NS = list(range(1, 11))
    by_group = 1000

    def KlMat(rs):
        return np.array([r["kl"] for r in rs], dtype=np.float64)

    def Rank(v):  # Layers from largest to smallest // 큰 값에서 작은 값 순으로 층 정렬
        return [int(x) for x in np.argsort(-v, kind="stable")]

    def Ov(a, b, n):
        return len(set(a[:n]) & set(b[:n]))

    use = [r for r in recs if r["kl"] is not None]
    groups: dict[str, list] = {s: [r for r in use if r["source"] == s] for s in calib_src + held_src}
    calib_rs = [r for r in use if r["role"] == "calib"]
    assert all(r["source"] in calib_src for r in calib_rs)

    def CalibVec(rs, Norm=False):
        if not Norm:
            return KlMat(rs).mean(0)
        vs = []
        for s in calib_src:
            m = KlMat([r for r in rs if r["source"] == s]).mean(0)
            vs.append(m / m.sum())
        return np.mean(vs, axis=0)

    tables: dict[str, np.ndarray] = {"calib": CalibVec(calib_rs), "calib_norm": CalibVec(calib_rs, True)}
    for s in held_src:
        if groups[s]:
            tables[s] = KlMat(groups[s]).mean(0)
    for s in calib_src:
        if groups[s]:
            tables[f"calib:{s}"] = KlMat(groups[s]).mean(0)
    ranks = {k: Rank(v) for k, v in tables.items()}
    held = [s for s in held_src if s in tables]

    def Members(name):
        if name in ("calib", "calib_norm"):
            return calib_rs
        return groups[name.split(":", 1)[-1]]

    def VecOf(name, rs):
        if name == "calib":
            return CalibVec(rs)
        if name == "calib_norm":
            return CalibVec(rs, True)
        return KlMat(rs).mean(0)

    def Boot(name):
        """Resampled rankings (calib: stratified by source)."""
        rs = Members(name)
        if name in ("calib", "calib_norm"):
            parts = [[r for r in rs if r["source"] == s] for s in calib_src]
            mats = [KlMat(p) for p in parts]
            res = []
            for _ in range(by_group):
                ms = [m[rng.integers(0, len(m), len(m))].mean(0) for m in mats]
                if name == "calib":
                    w = np.array([len(m) for m in mats], dtype=np.float64)
                    v = sum(wi * mi for wi, mi in zip(w, ms)) / w.sum()
                else:
                    v = np.mean([m / m.sum() for m in ms], axis=0)
                res.append(Rank(v))
            return res
        m = KlMat(rs)
        return [Rank(m[rng.integers(0, len(m), len(m))].mean(0)) for _ in range(by_group)]

    boots = {k: Boot(k) for k in ["calib", "calib_norm"] + held}
    summary_data: dict[str, Any] = {"n_records": len(recs), "n_with_positions": len(use), "tables": {}, "ranks": ranks}
    for k, v in tables.items():
        summary_data["tables"][k] = [G5(x) for x in v]

    # Item 3 // 항목 3
    Main = {}
    for s in held:
        rho = float(spearmanr(tables["calib"], tables[s]).statistic)
        rho_n = float(spearmanr(tables["calib_norm"], tables[s]).statistic)
        bo = {n: [Ov(a, b, n) for a, b in zip(boots["calib"], boots[s])] for n in (3, 5, 10)}
        Main[s] = {"overlap": [Ov(ranks["calib"], ranks[s], n) for n in NS],
                   "overlap_norm": [Ov(ranks["calib_norm"], ranks[s], n) for n in NS],
                   "spearman": rho, "spearman_norm": rho_n,
                   "share": {n: [float(tables[s][ranks["calib"][:n]].sum() / tables[s].sum()),
                                 float(tables[s][ranks[s][:n]].sum() / tables[s].sum())] for n in (3, 5, 10)},
                   "boot_overlap": {n: [float(np.mean(x)), float(np.percentile(x, 5)), float(np.percentile(x, 95))]
                                    for n, x in bo.items()}}
    summary_data["main"] = Main

    # Item 4: halves and bootstrap membership // 항목 4: 절반 분할 및 부트스트랩 소속 비율
    halves = {}
    for name in ["calib", "calib_norm"] + held:
        rs = Members(name)
        a = [r for r in rs if r["half"] == "a"]
        b = [r for r in rs if r["half"] == "b"]
        va, vb = VecOf(name, a), VecOf(name, b)
        ra, rb = Rank(va), Rank(vb)
        halves[name] = {"n": [len(a), len(b)], "overlap": [Ov(ra, rb, n) for n in NS],
                        "spearman": float(spearmanr(va, vb).statistic),
                        "top10_a": ra[:10], "top10_b": rb[:10]}
    summary_data["halves"] = halves
    member = {}
    for name, bl in boots.items():
        p5 = np.zeros(N_LAYERS)
        p10 = np.zeros(N_LAYERS)
        for rr in bl:
            p5[rr[:5]] += 1
            p10[rr[:10]] += 1
        member[name] = {"p_top5": [G5(x / by_group) for x in p5], "p_top10": [G5(x / by_group) for x in p10]}
    summary_data["bootstrap_membership"] = member
    # Calib vs calib bootstrap overlap (two independent resamples of the calib table): what overlap a second calib // calibration 대 calibration 부트스트랩 겹침(calibration 표의 독립 리샘플 2개):
    # draw of the same size would give // 같은 크기의 두 번째 calibration 추출이 보일 겹침 수준
    cc = {n: [Ov(boots["calib"][j], boots["calib"][(j + 1) % by_group], n) for j in range(by_group)] for n in (3, 5, 10)}
    summary_data["calib_self_boot_overlap"] = {n: [float(np.mean(x)), float(np.percentile(x, 5)), float(np.percentile(x, 95))]
                                    for n, x in cc.items()}

    # Item 5 // 항목 5
    old = json.loads(OLD_SUMMARY.read_text())
    old_exp = list(reversed(old["demote_order"]))
    old_kl = np.array([d["kl"] for d in sorted(old["per_layer"], key=lambda d: d["layer"])])
    summary_data["old"] = {"expensive_first": old_exp, "overlap_calib": [Ov(ranks["calib"], old_exp, n) for n in NS],
                "overlap_calib_norm": [Ov(ranks["calib_norm"], old_exp, n) for n in NS],
                "spearman_calib": float(spearmanr(tables["calib"], old_kl).statistic),
                "pos_0123": {k: {l: ranks[k].index(l) + 1 for l in (0, 1, 2, 3)} for k in ranks}}

    # Item 6 // 항목 6
    src_rows = {}
    for s in calib_src + held_src:
        all_s = [r for r in recs if r["source"] == s]
        rs = groups[s]
        if not all_s:
            continue
        v = tables.get(s, tables.get(f"calib:{s}"))
        row = {"n": len(all_s), "n_no_pos": len(all_s) - len(rs),
               "mean_pos": float(np.mean([r["n_pos"] for r in all_s])),
               "mean_prompt_tokens": float(np.mean([r["n_in"] for r in all_s])),
               "eos_share": float(np.mean([r["eos_end"] for r in all_s]))}
        if v is not None and rs:
            sv = np.sort(v)[::-1]
            row.update({"sum_kl": float(v.sum()), "top5_share": float(sv[:5].sum() / v.sum()),
                        "mean_agree": float(np.mean([np.mean(r["agree"]) for r in rs])),
                        "seconds": float(np.mean([r["item_s"] for r in all_s]))})
        src_rows[s] = row
    summary_data["sources"] = src_rows
    chk = {"kv_changed": [r["key"] for r in recs if not r["kv_unchanged"]],
           "A_top1_ne_y_positions": int(sum(r["A_top1_ne_y"] for r in recs)),
           "A_positions": int(sum(r["n_pos"] for r in recs)),
           "A_vs_gen_maxdiff_max": max((r["A_vs_gen_maxdiff"] for r in recs), default=0.0),
           "n_in_ne_prompt_tokens": [r["key"] for r in recs if r["n_in"] != r["prompt_tokens"]],
           "sha_ne_record": [r["key"] for r in recs if r.get("prompt_sha1_eq_record") is False]}
    summary_data["checks"] = chk
    (out / "summary.json").write_text(json.dumps(summary_data, indent=1) + "\n")

    # Markdown // 마크다운 출력
    def F(x, d=4):
        return f"{x:.{d}f}"

    l: list[str] = []
    vp = out / "verdict.md"
    l.append(f"# Decode per-layer KL: calib mix vs heldout sources ({out.name})\n")
    if vp.exists():
        l.append(vp.read_text().rstrip() + "\n")
    l.append("## Item 3: overlap of calib top-N with each heldout source's top-N\n")
    l.append("Cell = number of the calib table's top-N layers (largest mean KL first) that are also in the source's "
             "top-N. rho = Spearman over 36 layers. boot = bootstrap mean [5%, 95%] of the overlap, both tables "
             "resampled over prompts (calib stratified by source).\n")
    l.append("| heldout source | n | " + " | ".join(f"N={n}" for n in NS) + " | rho | boot N=5 | boot N=10 |")
    l.append("|---|---:|" + "---:|" * len(NS) + "---:|---|---|")
    for s in held:
        m = Main[s]
        b5, b10 = m["boot_overlap"][5], m["boot_overlap"][10]
        l.append(f"| {s} | {len(groups[s])} | " + " | ".join(str(x) for x in m["overlap"])
                 + f" | {m['spearman']:.2f} | {b5[0]:.1f} [{b5[1]:.0f}, {b5[2]:.0f}] | "
                   f"{b10[0]:.1f} [{b10[1]:.0f}, {b10[2]:.0f}] |")
    sb = summary_data["calib_self_boot_overlap"]
    l.append(f"\nCalib vs an independent bootstrap redraw of calib: N=3 {sb[3][0]:.1f} [{sb[3][1]:.0f}, {sb[3][2]:.0f}], "
             f"N=5 {sb[5][0]:.1f} [{sb[5][1]:.0f}, {sb[5][2]:.0f}], N=10 {sb[10][0]:.1f} [{sb[10][1]:.0f}, "
             f"{sb[10][2]:.0f}].\n")
    l.append("Heldout sources against each other (beyond the brief): mean over the other 7 heldout sources of the "
             "top-N overlap with this source, next to the calib overlap:\n")
    l.append("| heldout source | calib N=3 / others N=3 | calib N=5 / others N=5 | calib N=10 / others N=10 |")
    l.append("|---|---|---|---|")
    cross = {}
    for s in held:
        oth = [t for t in held if t != s]
        cross[s] = {n: float(np.mean([Ov(ranks[s], ranks[t], n) for t in oth])) for n in (3, 5, 10)}
        l.append(f"| {s} | " + " | ".join(f"{Ov(ranks['calib'], ranks[s], n)} / {cross[s][n]:.1f}"
                                          for n in (3, 5, 10)) + " |")
    summary_data["heldout_cross"] = cross
    (out / "summary.json").write_text(json.dumps(summary_data, indent=1) + "\n")
    l.append("")
    l.append("What a mismatch costs (beyond the brief): share of the source's 36-layer KL sum that sits in the calib "
             "top-N layers vs in the source's own top-N (layer KL adds up, progress.md \"층 손실의 합산\"; keeping "
             "those layers at 8 bit removes about this share):\n")
    l.append("| heldout source | calib top-3 / own top-3 | calib top-5 / own top-5 | calib top-10 / own top-10 |")
    l.append("|---|---|---|---|")
    for s in held:
        sh = Main[s]["share"]
        l.append(f"| {s} | " + " | ".join(f"{sh[n][0]:.3f} / {sh[n][1]:.3f}" for n in (3, 5, 10)) + " |")
    l.append("\nThe own top-N share above is in-sample (chosen and scored on the same prompts, biased up). Cross-fit "
             "version: own top-N chosen on one half, scored on the other half, mean of both directions; calib top-N "
             "scored on the same halves:\n")
    l.append("| heldout source | calib top-3 / own top-3 | calib top-5 / own top-5 | calib top-10 / own top-10 |")
    l.append("|---|---|---|---|")
    xfit = {}
    for s in held:
        hv = {h: KlMat([r for r in groups[s] if r["half"] == h]).mean(0) for h in ("a", "b")}
        xs = {}
        for n in (3, 5, 10):
            own = np.mean([hv[q][Rank(hv[p])[:n]].sum() / hv[q].sum() for p, q in (("a", "b"), ("b", "a"))])
            cal = np.mean([hv[q][ranks["calib"][:n]].sum() / hv[q].sum() for q in ("a", "b")])
            xs[n] = [float(cal), float(own)]
        xfit[s] = xs
        l.append(f"| {s} | " + " | ".join(f"{xs[n][0]:.3f} / {xs[n][1]:.3f}" for n in (3, 5, 10)) + " |")
    summary_data["share_crossfit"] = xfit
    (out / "summary.json").write_text(json.dumps(summary_data, indent=1) + "\n")
    l.append("")
    l.append("Same table with the source-normalized calib table (each calib source's mean KL vector divided by its "
             "36-layer sum, then averaged over the 3 sources):\n")
    l.append("| heldout source | " + " | ".join(f"N={n}" for n in NS) + " | rho |")
    l.append("|---|" + "---:|" * len(NS) + "---:|")
    for s in held:
        m = Main[s]
        l.append(f"| {s} | " + " | ".join(str(x) for x in m["overlap_norm"]) + f" | {m['spearman_norm']:.2f} |")
    l.append("\n## Top-10 layers per table (0-based, most important first; mean KL in 1e-3 nats)\n")
    l.append("| table | n | top 10 | KL of #1, #10, median, min | sum over 36 |")
    l.append("|---|---:|---|---|---:|")
    order_t = ["calib", "calib_norm"] + [f"calib:{s}" for s in calib_src if f"calib:{s}" in tables] + held
    for k in order_t:
        v = tables[k]
        rk = ranks[k]
        n = len(Members(k))
        if k == "calib_norm":
            l.append(f"| {k} | {n} | {', '.join(map(str, rk[:10]))} | (normalized shares) | – |")
            continue
        l.append(f"| {k} | {n} | {', '.join(map(str, rk[:10]))} | {1e3 * v[rk[0]]:.3f}, {1e3 * v[rk[9]]:.3f}, "
                 f"{1e3 * float(np.median(v)):.3f}, {1e3 * v[rk[-1]]:.3f} | {1e3 * v.sum():.2f} |")
    t10 = set(ranks["calib"][:10]) == set(ranks["calib_norm"][:10])
    l.append(f"\nCalib vs source-normalized calib: top-10 sets {'equal' if t10 else 'differ'} "
             f"(overlap N=5 {Ov(ranks['calib'], ranks['calib_norm'], 5)}, N=10 "
             f"{Ov(ranks['calib'], ranks['calib_norm'], 10)}; rho "
             f"{float(spearmanr(tables['calib'], tables['calib_norm']).statistic):.3f}).\n")
    l.append("## Item 4: noise floor\n")
    l.append("Half a vs half b of the same table (each half ~half the prompts; overlap of top-N):\n")
    l.append("| table | n a / b | " + " | ".join(f"N={n}" for n in NS) + " | rho |")
    l.append("|---|---|" + "---:|" * len(NS) + "---:|")
    for name in ["calib", "calib_norm"] + held:
        h = halves[name]
        l.append(f"| {name} | {h['n'][0]} / {h['n'][1]} | " + " | ".join(str(x) for x in h["overlap"])
                 + f" | {h['spearman']:.2f} |")
    l.append("\nBootstrap over prompts (1000 resamples): P(layer in top 5) / P(layer in top 10); layers with "
             "P(top 10) >= 0.2, by P(top 10):\n")
    l.append("| table | layer: P5/P10 |")
    l.append("|---|---|")
    for name in ["calib", "calib_norm"] + held:
        p5, p10 = member[name]["p_top5"], member[name]["p_top10"]
        ls = sorted(range(N_LAYERS), key=lambda i: (-p10[i], -p5[i]))
        l.append(f"| {name} | " + ", ".join(f"{i}: {p5[i]:.2f}/{p10[i]:.2f}" for i in ls if p10[i] >= 0.2) + " |")
    ost = summary_data["old"]
    l.append("\n## Item 5: old table (layer_rank128, last-logit KL on Fineweb-Edu prefill, for reference)\n")
    l.append(f"Old most expensive first: {', '.join(map(str, old_exp[:10]))}, ...\n")
    l.append("| new table | " + " | ".join(f"N={n}" for n in NS) + " |")
    l.append("|---|" + "---:|" * len(NS) + "")
    l.append("| calib | " + " | ".join(str(x) for x in ost["overlap_calib"]) + " |")
    l.append("| calib_norm | " + " | ".join(str(x) for x in ost["overlap_calib_norm"]) + " |")
    l.append(f"\nSpearman calib vs old per-layer KL: {ost['spearman_calib']:.2f}.\n")
    l.append("Rank (1 = most important of 36) of layers 0, 1, 2, 3:\n")
    l.append("| table | 0 | 1 | 2 | 3 |")
    l.append("|---|---:|---:|---:|---:|")
    for k in order_t:
        p = ost["pos_0123"][k]
        l.append(f"| {k} | {p[0]} | {p[1]} | {p[2]} | {p[3]} |")
    l.append("\n## Item 6: per source\n")
    l.append("| role | source | n | no output pos. | mean output pos. | EOS share | mean prompt tok | sum KL (1e-3) | "
             "top-5 share | mean top-1 agree | s/prompt |")
    l.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for s, row in src_rows.items():
        l.append(f"| {ROLE[s]} | {s} | {row['n']} | {row['n_no_pos']} | {row['mean_pos']:.1f} | "
                 f"{row['eos_share']:.2f} | {row['mean_prompt_tokens']:.0f} | "
                 f"{1e3 * row.get('sum_kl', float('nan')):.2f} | {row.get('top5_share', float('nan')):.3f} | "
                 f"{row.get('mean_agree', float('nan')):.4f} | {row.get('seconds', float('nan')):.1f} |")
    l.append("\n## Checks over all records\n")
    l.append(f"- prompt KV fingerprint changed after the 37 passes: {len(chk['kv_changed'])} prompts")
    l.append(f"- forced all8 top-1 != all8's own token: {chk['A_top1_ne_y_positions']} of {chk['A_positions']} "
             f"output positions; max |forced all8 logits - generate logits| = {chk['A_vs_gen_maxdiff_max']}")
    l.append(f"- measured prompt tokens != record: {len(chk['n_in_ne_prompt_tokens'])}; prompt sha1 != record: "
             f"{len(chk['sha_ne_record'])}")
    l.append(f"- records {len(recs)}, with output positions {len(use)}\n")
    l.append("Files: records_lane*.jsonl (per prompt: kl[36], agree[36], kl_pos[36][n_pos], y), summary.json, "
             "settings.json, check.json. Script adaptive_weight/decode_layer_kl.py.\n")
    (out / "summary.md").write_text("\n".join(l) + "\n")
    print("\n".join(l))
    return 0


def Main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("run")
    a.add_argument("--device", required=True)
    a.add_argument("--lane", type=int, required=True)
    a.add_argument("--out-dir", type=Path, required=True)
    a.add_argument("--run-id", required=True)
    a.add_argument("--eta", type=Path, default=None)
    a.add_argument("--roles", default="calib,heldout", help="roles this lane claims (comma list)")
    c = sp.add_parser("check")
    c.add_argument("--device", required=True)
    c.add_argument("--out-dir", type=Path, required=True)
    c.add_argument("--n", type=int, default=3)
    s = sp.add_parser("summarize")
    s.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    return {"run": CmdRun, "check": CmdCheck, "summarize": CmdSummarize}[args.cmd](args)


if __name__ == "__main__":
    try:
        raise SystemExit(Main())
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)
