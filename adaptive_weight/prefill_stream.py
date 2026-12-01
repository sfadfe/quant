#!/usr/bin/env python3
"""Prefill at 8 bit with only one layer's lowest segments in VRAM at a time (progress.md "요청 안에서 bit를 바꾸는 측정").

Nested Qwen3-8B (843), KV as token_axis_closed.py (PreallocCache, model dtype, kvq none), greedy, max_new 64
(first token = argmax of the prefill's last position, then one token at a time through the decode path, T=1).
Modes (one process per mode, so reserved memory of one mode does not reach another):
  fixed8  all segments in VRAM; prefill 8, decode 8
  fixed4  all layers demoted (nested_linear.demote_layer, lowest segment freed); prefill 4, decode 4
  held    all segments in VRAM; prefill 8, decode 4 by hiding the lowest segment (token_axis_closed.BitView; = tau0)
  stream  all layers demoted; pinned host copy of the lowest segments (transition.take_host_copy); during the prefill
          forward a pre-hook on decoder layer i promotes layer i (promote_layer, non_blocking H2D) and a post-hook
          demotes it again (demote_layer). The forward itself is unchanged. Decode at 4 bit.
fixed4 / stream start all 8 bit (load), take the host copy (stream) and demote all layers, then gc + empty_cache.
The start-up peak is recorded (startup_peak_alloc) but is not what is measured.

Per request (warm-up item first at every length, not counted): empty_cache at the start of each length only;
alloc / reserved before the request; reset_peak_memory_stats before the prefill and again before the decode, so
prefill and decode peaks are separate. Prefill wall (synchronize before / after). Decode: per step synchronize
before / after (forward + argmax), ms/token = mean. Per layer during the prefill (host-side allocator counters, no
sync): memory_allocated at pre-hook / post-hook and the running max_memory_allocated. stream: per layer promote GPU
time (CUDA events around the copy), promote host time, demote host time.
held / stream: logits (last prompt position + every decode step, model dtype) saved to --logit-dir for check 1.

  python prefill_stream.py --mode stream --device cuda:0 --out-dir D --logit-dir L
  python prefill_stream.py --summarize --out-dir D --logit-dir L
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import statistics
import sys
import time
import traceback
from argparse import Namespace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
for _d in (ROOT, REPO / "bench" / "datasets", REPO / "bench" / "run"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

N_LAYERS = 36
MODES = ("fixed8", "fixed4", "held", "stream")
LENS = (4096, 8192, 16384, 24576, 32768)
gib = 2**30


def Now() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def Sha(t) -> str:
    return hashlib.sha1(t.contiguous().view(-1).cpu().numpy().tobytes()).hexdigest()[:16]


class LayerHooks:
    """Pre/post hooks on every decoder layer. obs: allocator counters. stream: promote before / demote after."""

    def __init__(self, model, dev, host=None, LayerEvents: bool = False) -> None:
        import torch

        self.model, self.dev, self.host = model, dev, host
        self.layer_events = LayerEvents
        self.lev: list = []
        self.active = False
        self.keep_resident: set[int] = set()
        self.rec: dict[str, list] = {}
        self.ev: list = []
        self.hs = []
        for i, layer in enumerate(model.model.layers):
            self.hs.append(layer.register_forward_pre_hook(self.Pre(i)))
            self.hs.append(layer.register_forward_hook(self.Post(i)))
        self.torch = torch

    def Start(self, keep_resident: set[int] | None = None) -> None:
        self.rec = {"a_pre": [], "a_mid": [], "a_post": [], "max_post": [], "prom_host_ms": [], "dem_host_ms": [],
                    "bytes_up": [], "bytes_down": []}
        self.ev = []
        self.lev = []
        self.keep_resident = set(keep_resident) if keep_resident else set()
        self.active = True

    def Stop(self) -> dict[str, list]:
        self.active = False
        if self.ev:
            self.torch.cuda.synchronize(self.dev)
            self.rec["prom_gpu_ms"] = [a.elapsed_time(b) for a, b in self.ev]
        if self.lev:
            self.torch.cuda.synchronize(self.dev)
            self.rec["layer_gpu_ms"] = [a.elapsed_time(b) for a, b in self.lev]
            self.rec["gap_gpu_ms"] = [self.lev[j][1].elapsed_time(self.lev[j + 1][0]) for j in range(len(self.lev) - 1)]
        self.ev = []
        self.lev = []
        return self.rec

    def Pre(self, i: int):
        def F(_mod, _args):
            if not self.active:
                return None
            cu = self.torch.cuda
            self.rec["a_pre"].append(cu.memory_allocated(self.dev))
            if self.host is not None:
                from nested_linear import LayerModules, PromoteLayer

                already_8 = all(m.Bits == 8 for m in LayerModules(self.model, i))
                if already_8:
                    self.rec["bytes_up"].append(0)
                    self.rec["prom_host_ms"].append(0.0)
                    self.rec["a_mid"].append(cu.memory_allocated(self.dev))
                else:
                    e0, e1 = cu.Event(enable_timing=True), cu.Event(enable_timing=True)
                    t0 = time.perf_counter()
                    e0.record()
                    self.rec["bytes_up"].append(PromoteLayer(self.model, i, 8, self.host, NonBlocking=True))
                    e1.record()
                    self.rec["prom_host_ms"].append((time.perf_counter() - t0) * 1e3)
                    self.ev.append((e0, e1))
                    self.rec["a_mid"].append(cu.memory_allocated(self.dev))
            if self.layer_events:
                e = cu.Event(enable_timing=True)
                e.record()
                self.lev.append([e, None])
            return None

        return F

    def Post(self, i: int):
        def F(_mod, _args, _out):
            if not self.active:
                return None
            cu = self.torch.cuda
            self.rec["max_post"].append(cu.max_memory_allocated(self.dev))
            if self.layer_events:
                e = cu.Event(enable_timing=True)
                e.record()
                self.lev[-1][1] = e
            if self.host is not None:
                if i in self.keep_resident:
                    self.rec["bytes_down"].append(0)
                    self.rec["dem_host_ms"].append(0.0)
                else:
                    from nested_linear import DemoteLayer

                    t0 = time.perf_counter()
                    self.rec["bytes_down"].append(DemoteLayer(self.model, i, 4))
                    self.rec["dem_host_ms"].append((time.perf_counter() - t0) * 1e3)
            self.rec["a_post"].append(cu.memory_allocated(self.dev))
            return None

        return F

    def Remove(self) -> None:
        self.active = False
        for h in self.hs:
            h.remove()
        self.hs.clear()


def RunMode(args) -> int:
    import torch
    from transformers import AutoTokenizer

    from kv_prealloc import PreallocCache
    from nested_linear import DemoteLayer, LayerBits, LoadNestedModel
    from nested_longctx_eval import BF16_DIR, CKPT
    from token_axis_closed import BitView
    from token_axis_probe import BuildItems

    mode = args.mode
    dev = torch.device(args.device)
    torch.cuda.set_device(dev)
    out: Path = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    ldir: Path = args.logit_dir
    ldir.mkdir(parents=True, exist_ok=True)

    def Log(msg: str) -> None:
        print(f"[ps {mode} {datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)

    props = torch.cuda.get_device_properties(dev)
    Log(f"device {dev} {props.name} pci_bus_id={getattr(props, 'pci_bus_id', '?')} "
        f"total {props.total_memory / gib:.2f} GiB")
    tok = AutoTokenizer.from_pretrained(str(BF16_DIR))
    a, b = (int(x) for x in args.items.split(":"))
    lens = [int(x) for x in args.lens.split(",")]
    items: dict[int, list] = {}
    for l in lens:
        its, _sett = BuildItems(Namespace(task="vt", ctx=l, items=f"{a}:{b}", max_new=args.max_new), tok)
        w, _ = BuildItems(Namespace(task="vt", ctx=l, items=f"{args.warm_item}:{args.warm_item + 1}",
                                     max_new=args.max_new), tok)
        items[l] = [(w[0], True)] + [(it, False) for it in its]

    t_su = time.perf_counter()
    if args.cold_start:  # Start straight at the mode's resting state; host copy built from the checkpoint // 모드의 초기 안정 상태로 바로 시작; 체크포인트에서 호스트 복사본 생성
        from cold_start import LoadCold

        _, model, _info, host = LoadCold(BF16_DIR, CKPT["843"], "fixed4" if mode in ("fixed4", "stream") else "fixed8",
                                          str(dev), Host=mode == "stream", log=Log)
    else:
        _, model, _info = LoadNestedModel(BF16_DIR, CKPT["843"], 8, str(dev), log=Log)
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    torch.cuda.synchronize(dev)
    if not args.cold_start:
        host = None
    view = None
    meta: dict[str, Any] = {"mode": mode, "device": str(dev), "gpu": props.name,
                            "pci_bus_id": getattr(props, "pci_bus_id", None), "ckpt": str(CKPT["843"]),
                            "max_new": args.max_new, "t_start": Now(), "cold_start": args.cold_start}
    meta["alloc_loaded8"] = torch.cuda.memory_allocated(dev)
    if args.cold_start:
        meta["load_info"] = _info
        if host is not None:
            meta["host_copy"] = host.Info()
    if mode == "stream" and not args.cold_start:
        from transition import TakeHostCopy

        host = TakeHostCopy(model, to_bits=4, Pin=True, log=Log)
        meta["host_copy"] = host.Info()
    if mode in ("fixed4", "stream") and not args.cold_start:
        freed = 0
        for l in range(N_LAYERS):
            freed += DemoteLayer(model, l, 4)
        meta["demote_freed_bytes"] = freed
    if mode == "held":
        view = BitView(model)
    gc.collect()
    torch.cuda.synchronize(dev)
    meta["startup_s"] = time.perf_counter() - t_su
    meta["startup_peak_alloc"] = torch.cuda.max_memory_allocated(dev)
    meta["startup_peak_rsvd"] = torch.cuda.max_memory_reserved(dev)
    meta["rsvd_before_empty_cache"] = torch.cuda.memory_reserved(dev)
    torch.cuda.empty_cache()
    meta["rest_alloc"] = torch.cuda.memory_allocated(dev)
    meta["rest_rsvd"] = torch.cuda.memory_reserved(dev)
    meta["layer_bits_rest"] = "".join(str(x) for x in LayerBits(model, N_LAYERS))
    Log(f"rest alloc {meta['rest_alloc'] / gib:.4f} GiB rsvd {meta['rest_rsvd'] / gib:.4f} GiB "
        f"(startup peak alloc {meta['startup_peak_alloc'] / gib:.4f}) bits {meta['layer_bits_rest']}")
    hooks = LayerHooks(model, dev, host, LayerEvents=args.layer_events)
    save_logits = mode in ("held", "stream")

    def Sync() -> None:
        torch.cuda.synchronize(dev)

    recs: list[dict[str, Any]] = []
    for l in lens:
        gc.collect()
        torch.cuda.empty_cache()
        for it, warm in items[l]:
            if view is not None:
                view.Set(8)
            ids = tok(it["prompt"], return_tensors="pt", add_special_tokens=False)
            ids = {k: v.to(dev) for k, v in ids.items()}
            n_in = int(ids["input_ids"].shape[1])
            gc.collect()
            Sync()
            r: dict[str, Any] = {"mode": mode, "ctx": l, "item": it["item"], "warm": warm, "n_in": n_in,
                                 "prompt_sha1": hashlib.sha1(it["prompt"].encode()).hexdigest()[:16],
                                 "alloc_before": torch.cuda.memory_allocated(dev),
                                 "rsvd_before": torch.cuda.memory_reserved(dev)}
            cache = PreallocCache(N_LAYERS, n_in + args.max_new + 8)
            torch.cuda.reset_peak_memory_stats(dev)
            with torch.no_grad():
                hooks.Start()
                Sync()
                t0 = time.perf_counter()
                o = model(**ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
                lg = o.logits[0, -1]
                del o
                Sync()
                r["prefill_s"] = time.perf_counter() - t0
                hk = hooks.Stop()
            r["prefill_peak_alloc"] = torch.cuda.max_memory_allocated(dev)
            r["prefill_peak_rsvd"] = torch.cuda.max_memory_reserved(dev)
            r["alloc_after_prefill"] = torch.cuda.memory_allocated(dev)
            r["bits_after_prefill"] = "".join(str(x) for x in LayerBits(model, N_LAYERS))
            r["kv_dtype"] = str(cache.layers[0].kb.dtype)
            r["layers"] = hk
            lgs = [lg.detach().cpu()]
            y = [int(lg.float().argmax())]
            del lg
            if view is not None:
                view.Set(4)
            torch.cuda.reset_peak_memory_stats(dev)
            steps: list[float] = []
            with torch.no_grad():
                Sync()
                tw = time.perf_counter()
                while len(y) < args.max_new and y[-1] not in eos:
                    pos = n_in + len(y) - 1
                    Sync()
                    t0 = time.perf_counter()
                    o = model(input_ids=torch.tensor([[y[-1]]], device=dev), past_key_values=cache, use_cache=True,
                              position_ids=torch.tensor([[pos]], device=dev))
                    lg = o.logits[0, -1]
                    del o
                    nxt = int(lg.float().argmax())
                    Sync()
                    steps.append(time.perf_counter() - t0)
                    lgs.append(lg.detach().cpu())
                    y.append(nxt)
                    del lg
                Sync()
                r["decode_wall_s"] = time.perf_counter() - tw
            r["decode_peak_alloc"] = torch.cuda.max_memory_allocated(dev)
            r["decode_peak_rsvd"] = torch.cuda.max_memory_reserved(dev)
            r["decode_step_s"] = steps
            r["n_decode"] = len(steps)
            r["decode_ms_tok"] = 1e3 * statistics.fmean(steps) if steps else None
            r["y"] = y
            r["output"] = tok.decode(y, skip_special_tokens=True)
            r["eq_old_fixed8"] = None if it["old_output"] is None else r["output"] == it["old_output"]
            r["prompt_sha1_eq_old"] = None if it["old_sha1"] is None else r["prompt_sha1"] == it["old_sha1"]
            LG = torch.stack(lgs)
            r["logit_sha1"] = [Sha(x) for x in LG]
            r["logit_dtype"] = str(LG.dtype)
            if save_logits:
                p = ldir / f"{mode}_{l}_{it['item']}{'_warm' if warm else ''}.pt"
                torch.save(LG, p)
                r["logit_file"] = str(p)
            del cache, ids, LG, lgs
            if view is not None:
                view.Set(8)
            r["t"] = Now()
            recs.append(r)
            ph = hk.get("prom_gpu_ms")
            Log(f"ctx {l} item {it['item']}{' (warm)' if warm else ''} n_in {n_in} prefill {r['prefill_s']:.3f}s "
                f"decode {r['decode_ms_tok']:.2f} ms/tok n={len(steps)} | pre peak a/r "
                f"{r['prefill_peak_alloc'] / gib:.4f}/{r['prefill_peak_rsvd'] / gib:.4f} dec peak a/r "
                f"{r['decode_peak_alloc'] / gib:.4f}/{r['decode_peak_rsvd'] / gib:.4f} GiB"
                + (f" | promote gpu mean {statistics.fmean(ph):.3f} ms" if ph else "")
                + (f" eq_old {r['eq_old_fixed8']}" if mode == "fixed8" else ""))
            (out / f"raw_{mode}.json").write_text(json.dumps({"meta": meta, "records": recs}) + "\n")
    meta["t_end"] = Now()
    (out / f"raw_{mode}.json").write_text(json.dumps({"meta": meta, "records": recs}) + "\n")
    if host is not None:
        Sync()
        host.Close()
    Log("done")
    return 0


# Summary // 요약


def Summarize(args) -> int:
    import torch

    out: Path = args.out_dir
    raw_data: dict[str, dict] = {}
    for m in MODES:
        p = out / f"raw_{m}.json"
        if p.exists():
            raw_data[m] = json.loads(p.read_text())
    lens = sorted({r["ctx"] for d in raw_data.values() for r in d["records"]})

    def Recs(m, l, Warm=False):
        return [r for r in raw_data[m]["records"] if r["ctx"] == l and r["warm"] == Warm] if m in raw_data else []

    def Mean(xs):
        xs = [x for x in xs if x is not None]
        return statistics.fmean(xs) if xs else None

    def G(x, d=4):
        return "—" if x is None else f"{x:.{d}f}"

    lines: list[str] = []
    res: dict[str, Any] = {"lens": lens, "modes": list(raw_data)}
    seg_layer = None
    if "stream" in raw_data:
        bu = [b for r in raw_data["stream"]["records"] for b in r["layers"]["bytes_up"]]
        seg_layer = Mean(bu)
    res["seg_bytes_per_layer_mean"] = seg_layer

    lines.append("# prefill stream: prefill 8 bit with one layer's lowest segments at a time\n")
    lines.append(f"Counted items per length: {len(Recs('stream', lens[0])) if 'stream' in raw_data else '?'} "
                 "(plus 1 warm-up per length, not counted). Memory in GiB, mean over counted items. "
                 "Alloc is the criterion, reserved a reference.\n")
    lines.append("Start-up (load all 8 bit, host copy, demote, then empty_cache) is not measured; its peak is listed "
                 "only for reference.\n")
    lines.append("## Resting state\n")
    lines.append("| mode | rest alloc | rest rsvd | startup peak alloc (not measured) | bits |")
    lines.append("|---|---|---|---|---|")
    for m, d in raw_data.items():
        mt = d["meta"]
        lines.append(f"| {m} | {G(mt['rest_alloc'] / gib)} | {G(mt['rest_rsvd'] / gib)} | "
                     f"{G(mt['startup_peak_alloc'] / gib)} | {mt['layer_bits_rest'][:4]}… |")
    lines.append("")
    lines.append("## Memory per request (GiB)\n")
    lines.append("| ctx | mode | alloc before | prefill peak alloc | decode peak alloc | prefill peak rsvd | "
                 "decode peak rsvd |")
    lines.append("|---|---|---|---|---|---|---|")
    mem: dict = {}
    for l in lens:
        for m in raw_data:
            rs = Recs(m, l)
            v = {k: Mean([r[k] for r in rs]) for k in ("alloc_before", "prefill_peak_alloc", "decode_peak_alloc",
                                                        "prefill_peak_rsvd", "decode_peak_rsvd")}
            mem[(m, l)] = v
            lines.append(f"| {l} | {m} | " + " | ".join(G(v[k] / gib if v[k] is not None else None) for k in v) + " |")
    res["memory"] = {f"{m}|{l}": v for (m, l), v in mem.items()}
    lines.append("")
    if "stream" in raw_data and "fixed4" in raw_data:
        exp = seg_layer / gib if seg_layer else None
        lines.append(f"## stream − fixed4 peak alloc (expected one layer's lowest segments = {G(exp)} GiB)\n")
        lines.append("| ctx | prefill peak diff | decode peak diff | rest diff | per-item prefill diffs (paired) |")
        lines.append("|---|---|---|---|---|")
        dd = {}
        for l in lens:
            s, f4 = mem[("stream", l)], mem[("fixed4", l)]
            pr = [a["prefill_peak_alloc"] - b["prefill_peak_alloc"] for a, b in zip(Recs("stream", l),
                                                                                      Recs("fixed4", l))]
            dd[l] = {"prefill": s["prefill_peak_alloc"] - f4["prefill_peak_alloc"],
                     "decode": s["decode_peak_alloc"] - f4["decode_peak_alloc"],
                     "rest": s["alloc_before"] - f4["alloc_before"], "paired": pr}
            lines.append(f"| {l} | {G(dd[l]['prefill'] / gib)} | {G(dd[l]['decode'] / gib)} | "
                         f"{G(dd[l]['rest'] / gib)} | " + ", ".join(G(x / gib) for x in pr) + " |")
        res["stream_minus_fixed4"] = dd
        lines.append("")
    lines.append("## Timing\n")
    lines.append("| ctx | mode | prefill s | decode ms/token | n decode steps |")
    lines.append("|---|---|---|---|---|")
    tim: dict = {}
    for l in lens:
        for m in raw_data:
            rs = Recs(m, l)
            v = {"prefill_s": Mean([r["prefill_s"] for r in rs]), "decode_ms_tok": Mean([r["decode_ms_tok"] for r in rs]),
                 "n_decode": Mean([r["n_decode"] for r in rs])}
            tim[(m, l)] = v
            lines.append(f"| {l} | {m} | {G(v['prefill_s'], 3)} | {G(v['decode_ms_tok'], 2)} | {G(v['n_decode'], 1)} |")
    res["timing"] = {f"{m}|{l}": v for (m, l), v in tim.items()}
    lines.append("")
    if "stream" in raw_data:
        lines.append("## stream: promote / demote per layer (ms) and added prefill time\n")
        lines.append("| ctx | promote GPU mean / max | promote host mean / max | demote host mean / max | "
                     "36 × promote GPU (s) | stream − fixed8 prefill (s) | stream − held prefill (s) |")
        lines.append("|---|---|---|---|---|---|---|")
        st = {}
        for l in lens:
            rs = Recs("stream", l)
            pg = [x for r in rs for x in r["layers"]["prom_gpu_ms"]]
            ph = [x for r in rs for x in r["layers"]["prom_host_ms"]]
            dh = [x for r in rs for x in r["layers"]["dem_host_ms"]]
            per_req = Mean([sum(r["layers"]["prom_gpu_ms"]) / 1e3 for r in rs])
            d8 = (tim[("stream", l)]["prefill_s"] - tim[("fixed8", l)]["prefill_s"]) if "fixed8" in raw_data else None
            dh8 = (tim[("stream", l)]["prefill_s"] - tim[("held", l)]["prefill_s"]) if "held" in raw_data else None
            st[l] = {"prom_gpu_mean": Mean(pg), "prom_gpu_max": max(pg), "prom_host_mean": Mean(ph),
                     "prom_host_max": max(ph), "dem_host_mean": Mean(dh), "dem_host_max": max(dh),
                     "sum_prom_gpu_s": per_req, "stream_minus_fixed8_s": d8, "stream_minus_held_s": dh8}
            lines.append(f"| {l} | {G(Mean(pg), 3)} / {G(max(pg), 3)} | {G(Mean(ph), 3)} / {G(max(ph), 3)} | "
                         f"{G(Mean(dh), 3)} / {G(max(dh), 3)} | {G(per_req, 3)} | {G(d8, 3)} | {G(dh8, 3)} |")
        res["stream_timing"] = st
        lines.append("")
    if "stream" in raw_data and "fixed4" in raw_data:
        lines.append("## Check 2: decode ms/token, stream vs fixed4\n")
        lines.append("| ctx | stream | fixed4 | held | fixed8 |")
        lines.append("|---|---|---|---|---|")
        for l in lens:
            lines.append(f"| {l} | " + " | ".join(G(tim[(m, l)]["decode_ms_tok"], 2) if m in raw_data else "—"
                                                   for m in ("stream", "fixed4", "held", "fixed8")) + " |")
        lines.append("")
    # Check 1 // 검증 1
    if "stream" in raw_data and "held" in raw_data:
        c1 = {"n_req": 0, "last_prompt_equal": 0, "steps_equal": 0, "y_equal": 0, "n_steps": 0, "fail": []}
        for r in [x for x in raw_data["stream"]["records"]]:
            h = [x for x in raw_data["held"]["records"] if x["ctx"] == r["ctx"] and x["item"] == r["item"]
                 and x["warm"] == r["warm"]]
            if not h:
                continue
            h = h[0]
            c1["n_req"] += 1
            rec_a = torch.load(r["logit_file"])
            rec_b = torch.load(h["logit_file"])
            lp = torch.equal(rec_a[0], rec_b[0])
            n = min(len(rec_a), len(rec_b))
            se = [torch.equal(rec_a[j], rec_b[j]) for j in range(1, n)]
            ye = r["y"] == h["y"]
            c1["last_prompt_equal"] += int(lp)
            c1["steps_equal"] += sum(se)
            c1["n_steps"] += len(se)
            c1["y_equal"] += int(ye)
            if not (lp and all(se) and ye and len(rec_a) == len(rec_b)):
                c1["fail"].append({"ctx": r["ctx"], "item": r["item"], "warm": r["warm"], "last_prompt": lp,
                                   "first_bad_step": next((j + 1 for j, e in enumerate(se) if not e), None),
                                   "y_equal": ye, "maxabs0": float((rec_a[0].float() - rec_b[0].float()).abs().max())})
        c1["pass"] = not c1["fail"] and c1["n_req"] > 0
        res["check1"] = c1
        lines.append("## Check 1: stream vs held (torch.equal, all requests incl. warm-up)\n")
        lines.append(f"- requests {c1['n_req']}: last prompt position logits equal {c1['last_prompt_equal']}/"
                     f"{c1['n_req']}, decode-step logits equal {c1['steps_equal']}/{c1['n_steps']}, generated tokens "
                     f"equal {c1['y_equal']}/{c1['n_req']}. {'PASS' if c1['pass'] else 'FAIL'}")
        if c1["fail"]:
            lines.append(f"- failures: {c1['fail']}")
        lines.append("")
    if "fixed8" in raw_data:
        eq = [r["eq_old_fixed8"] for r in raw_data["fixed8"]["records"] if r["eq_old_fixed8"] is not None]
        lines.append(f"fixed8 output equals stored fixed8 records (ceiling runs): {sum(eq)}/{len(eq)}.\n")
        res["fixed8_eq_old"] = [sum(eq), len(eq)]
    kv = sorted({r["kv_dtype"] for d in raw_data.values() for r in d["records"]})
    lines.append(f"KV dtype: {', '.join(kv)}. Logit dtype: "
                 f"{', '.join(sorted({r['logit_dtype'] for d in raw_data.values() for r in d['records']}))}.\n")
    res["kv_dtype"] = kv
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    (out / "summary.json").write_text(json.dumps(res, indent=2, default=str) + "\n")
    print("\n".join(lines))
    return 0


def Main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=MODES)
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--logit-dir", type=Path, required=True)
    ap.add_argument("--lens", default=",".join(str(x) for x in LENS))
    ap.add_argument("--items", default="0:3", help="counted vt items a:b per length")
    ap.add_argument("--warm-item", type=int, default=3, help="vt item used as the uncounted warm-up at each length")
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--layer-events", action="store_true",
                    help="diagnostic: CUDA events around each decoder layer's compute (after promote, before demote)")
    ap.add_argument("--cold-start", action="store_true",
                    help="cold_start.load_cold: load fixed4 / stream straight at 4 bit (stream: host copy from the "
                         "checkpoint) instead of load 8 bit -> host copy -> demote")
    args = ap.parse_args()
    if args.summarize:
        return Summarize(args)
    if args.mode is None:
        raise SystemExit("--mode or --summarize")
    return RunMode(args)


if __name__ == "__main__":
    try:
        raise SystemExit(Main())
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)
