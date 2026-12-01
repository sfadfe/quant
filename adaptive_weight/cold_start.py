#!/usr/bin/env python3
"""Start-up straight into a chosen state, without all layers' lowest segments in VRAM at once.

load_cold() reads each module's checkpoint once (nested_linear.load_nested_model with per-layer keep_bits and an
on_data hook). On the CPU side it cuts the segments that 8 -> 4 frees out of the 8-bit code, with the same integer
ops as NestedLinear.from_data, and writes them into one host buffer pinned the way transition.take_host_copy does
(same keys, order, alignment, cudaHostRegister). On the GPU only the start state is built: layers at 8 bit get all
segments, layers at 4 bit only the top ones. promote_layer / apply_state use the returned host copy unchanged.

Old path (for comparison): load_nested_model(8) -> take_host_copy -> demote to the start state.

  python cold_start.py check --device cuda:0 --out D          # bit identity vs the old path (check 1)
  python cold_start.py time --path old|new --start fixed4|T28|bits:... [--host 0|1] --device cuda:0 --out D/x.json
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
import traceback
import weakref
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
for _d in (ROOT, REPO / "bench" / "datasets", REPO / "bench" / "run"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

from nested_linear import MASTER_BITS, Fields, LoadNestedModel, ModuleNames, PackField  # noqa: E402
from transition import HOST_ALIGN, HostSegments, RcOk, Unregister, ParseBits  # noqa: E402

gib = 2**30


def Now() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def LowFields(widths: tuple[int, ...], to_bits: int) -> list[tuple[int, int, str, int]]:
    """(segment index, shift of that segment, buffer name, field width, field shift inside the segment) for the
    segments that 8 -> to_bits frees (the loops of NestedLinear.from_data)."""
    acc, n_keep = 0, 0
    for w in widths:
        if acc == to_bits:
            break
        acc += w
        n_keep += 1
    if acc != to_bits:
        raise ValueError(f"to_bits={to_bits} is not a nested state of {widths}")
    out, shift = [], MASTER_BITS - acc
    for si in range(n_keep, len(widths)):
        shift -= widths[si]
        rem = widths[si]
        for fi, f in enumerate(Fields(widths[si])):
            rem -= f
            out.append((si, shift, f"seg{si}_{fi}", f, rem))
    return out


def AllocHost(total: int, Pin: bool, log) -> tuple[torch.Tensor, str, Any]:
    """Same order of attempts as take_host_copy: cudaHostRegister on a page-aligned pageable buffer, then the
    pinned allocator, then pageable."""
    buf, memory, fin_args = None, "pageable", None
    if Pin and torch.cuda.is_available():
        try:
            b = torch.empty(total + HOST_ALIGN, dtype=torch.uint8)
            b = b[(-b.data_ptr()) % HOST_ALIGN :][:total]
            cr = torch.cuda.cudart()
            ptr = b.data_ptr()
            if RcOk(cr, cr.cudaHostRegister(ptr, total, 0)):
                buf, memory, fin_args = b, "registered", (ptr, b)
            else:
                del b
        except Exception as e:  # noqa: BLE001
            log(f"[host_copy] cudaHostRegister failed: {e}")
        if buf is None:
            try:
                buf, memory = torch.empty(total, dtype=torch.uint8, pin_memory=True), "pinned"
            except Exception as e:  # noqa: BLE001
                log(f"[host_copy] pinned allocation of {total / gib:.2f} GiB failed: {e}; using pageable memory")
    if buf is None:
        buf = torch.empty(total, dtype=torch.uint8)
    return buf, memory, fin_args


def LoadCold(bf16_dir: Path, ckpt_dir: Path, start_bits, device: str, *, Host: bool = True, Pin: bool = True,
              to_bits: int = 4, log=print, **kw):
    """-> (tok, model, info, host copy or None). start_bits: 36 entries of 8 / 4, 'fixed4', 'fixed8', a NAMED_BITS
    key or 'bits:<digits>'. host: build the host copy of the segments 8 -> to_bits frees, for every layer."""
    from transformers import AutoConfig, AutoModelForCausalLM

    from nested_linear import WidthsForCkpt

    t0 = time.perf_counter()
    cfg = AutoConfig.from_pretrained(str(bf16_dir))
    n = int(cfg.num_hidden_layers)
    bits = ParseBits(start_bits, n)
    bad = sorted({b for b in bits if b not in (8, to_bits)})
    if bad:
        raise ValueError(f"start state has {bad}-bit layers; only 8 and {to_bits}")
    _tag, widths = WidthsForCkpt(ckpt_dir)
    low = LowFields(widths, to_bits)

    hs = None
    views: dict[tuple[str, str], torch.Tensor] = {}
    t_host = 0.0
    if Host:
        with torch.device("meta"):
            sk = AutoModelForCausalLM.from_config(cfg)
        shapes: list[tuple[str, str, tuple[int, int]]] = []
        for l in range(n):
            for mn in ModuleNames(l):
                lin = sk.get_submodule(mn)
                for _si, _sh, name, f, _rem in low:
                    shapes.append((mn, name, (int(lin.out_features), int(lin.in_features) * f // 8)))
        del sk
        offs, off = [], 0
        for _mn, _name, shp in shapes:
            offs.append(off)
            off = (off + shp[0] * shp[1] + HOST_ALIGN - 1) // HOST_ALIGN * HOST_ALIGN
        total = off
        th = time.perf_counter()
        buf, memory, fin_args = AllocHost(total, Pin, log)
        hs = HostSegments()
        hs.to_bits, hs.memory, hs.buf = to_bits, memory, buf
        if fin_args is not None:
            hs._fin = weakref.finalize(hs, Unregister, *fin_args)
            hs._fin.atexit = False
        for (mn, name, shp), o in zip(shapes, offs):
            h = buf[o : o + shp[0] * shp[1]].view(shp)
            hs[(mn, name)] = h
            views[(mn, name)] = h
        hs.nbytes = sum(s[0] * s[1] for _m, _n, s in shapes)
        t_host += time.perf_counter() - th

    filled: set[tuple[str, str]] = set()

    def OnData(mn: str, data: dict[str, Any]) -> None:
        nonlocal t_host
        if hs is None:
            return
        th = time.perf_counter()
        q = data["qweight"]  # CPU uint8 [out, in], the same tensor NestedLinear.from_data moves to the GPU // CPU uint8 [out, in], NestedLinear.from_data가 GPU로 옮기는 동일 텐서
        for si, shift, name, f, rem in low:
            w = widths[si]
            seg = (q >> shift) & ((1 << w) - 1)
            val = (seg >> rem) & ((1 << f) - 1)
            p = PackField(val, f)
            h = views[(mn, name)]
            if tuple(p.shape) != tuple(h.shape):
                raise RuntimeError(f"{mn}.{name}: packed {tuple(p.shape)} != host view {tuple(h.shape)}")
            h.copy_(p)
            filled.add((mn, name))
        t_host += time.perf_counter() - th

    tok, model, info = LoadNestedModel(bf16_dir, ckpt_dir, bits, device, log=log, on_data=OnData, **kw)
    if hs is not None and len(filled) != len(hs):
        raise RuntimeError(f"host copy: {len(filled)} of {len(hs)} tensors filled")
    torch.cuda.synchronize(torch.device(device))
    info = {**info, "cold_start": True, "start_bits": "".join(str(b) for b in bits), "host_s": round(t_host, 2),
            "cold_load_s": round(time.perf_counter() - t0, 2)}
    if hs is not None:
        log(f"[host_copy] {len(hs)} tensors {hs.nbytes / gib:.3f} GiB ({hs.memory}, buffer {hs.buf.numel() / gib:.3f} "
            f"GiB) from the checkpoint in {t_host:.2f}s")
    return tok, model, info, hs


# CLI // CLI 진입점


def Paths():
    from nested_longctx_eval import BF16_DIR, CKPT

    return BF16_DIR, CKPT["843"]


def Startup(path: str, start, dev, Host: bool, log) -> dict[str, Any]:
    """One start-up; returns model, host and the measurements (peak / rest memory, wall time)."""
    from nested_linear import DemoteLayer, LayerBits
    from transition import TakeHostCopy

    bf16, ck = Paths()
    torch.cuda.synchronize(dev)
    torch.cuda.reset_peak_memory_stats(dev)
    t0 = time.perf_counter()
    n = 36
    target = ParseBits(start, n)
    if path == "old":
        _tok, model, info = LoadNestedModel(bf16, ck, 8, str(dev), log=log)
        t_load = time.perf_counter() - t0
        hs = TakeHostCopy(model, to_bits=4, Pin=True, log=log) if Host else None
        t_hc = time.perf_counter() - t0 - t_load
        for l in range(n):
            if target[l] == 4:
                DemoteLayer(model, l, 4)
    else:
        _tok, model, info, hs = LoadCold(bf16, ck, target, str(dev), Host=Host, log=log)
        t_load, t_hc = None, info["host_s"]
    torch.cuda.synchronize(dev)
    wall = time.perf_counter() - t0
    r = {"path": path, "start": "".join(str(b) for b in target), "host": Host, "wall_s": wall, "load_s": t_load,
         "host_s": t_hc, "load_info": info,
         "peak_alloc": torch.cuda.max_memory_allocated(dev), "peak_rsvd": torch.cuda.max_memory_reserved(dev),
         "alloc_before_empty_cache": torch.cuda.memory_allocated(dev),
         "rsvd_before_empty_cache": torch.cuda.memory_reserved(dev)}
    gc.collect()
    torch.cuda.empty_cache()
    r["rest_alloc"] = torch.cuda.memory_allocated(dev)
    r["rest_rsvd"] = torch.cuda.memory_reserved(dev)
    r["bits"] = "".join(str(b) for b in LayerBits(model, n))
    if hs is not None:
        r["host_info"] = hs.Info()
    if r["bits"] != r["start"]:
        raise RuntimeError(f"state after start-up {r['bits']} != {r['start']}")
    return {"model": model, "host": hs, "rec": r}


def CmdTime(args) -> int:
    dev = torch.device(args.device)
    torch.cuda.set_device(dev)
    torch.cuda.init()

    def Log(m):
        print(f"[cold time {args.path}] {m}", flush=True)

    s = Startup(args.path, args.start, dev, bool(args.host), Log)
    r = s["rec"]
    r["device"] = str(dev)
    r["t"] = Now()
    Log(f"wall {r['wall_s']:.2f}s peak a/r {r['peak_alloc'] / gib:.4f}/{r['peak_rsvd'] / gib:.4f} rest a/r "
        f"{r['rest_alloc'] / gib:.4f}/{r['rest_rsvd'] / gib:.4f} GiB bits {r['bits'][:8]}…")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(r, indent=1, default=str) + "\n")
    if s["host"] is not None:
        torch.cuda.synchronize(dev)
        s["host"].Close()
    return 0


def RunLogits(model, tok, prompt: str, dev, n_keep: int = 64, n_dec: int = 16) -> list[torch.Tensor]:
    """Prefill logits of the last n_keep positions + n_dec greedy decode steps (T=1 path), CPU tensors."""
    from kv_prealloc import PreallocCache

    ids = tok(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev)
    n_in = int(ids.shape[1])
    cache = PreallocCache(36, n_in + n_dec + 8)
    out = []
    with torch.no_grad():
        o = model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=n_keep)
        lg = o.logits[0]
        out.append(lg.detach().cpu())
        y = int(lg[-1].float().argmax())
        del o, lg
        for j in range(n_dec):
            o = model(input_ids=torch.tensor([[y]], device=dev), past_key_values=cache, use_cache=True,
                      position_ids=torch.tensor([[n_in + j]], device=dev))
            lg = o.logits[0, -1]
            out.append(lg.detach().cpu())
            y = int(lg.float().argmax())
            del o, lg
    del cache, ids
    gc.collect()
    torch.cuda.empty_cache()
    return out


def EqList(a: list[torch.Tensor], b: list[torch.Tensor]) -> dict[str, Any]:
    eq = [torch.equal(x, y) for x, y in zip(a, b)]
    md = max(float((x.float() - y.float()).abs().max()) for x, y in zip(a, b))
    return {"equal": len(a) == len(b) and all(eq), "n": [len(a), len(b)], "n_equal": sum(eq), "max_abs_diff": md}


def SegCmp(ma, mb) -> dict[str, Any]:
    """Every NestedLinear buffer and every dense parameter of two models, torch.equal on the GPU."""
    from nested_linear import NestedModules

    na, nb = dict(NestedModules(ma)), dict(NestedModules(mb))
    n_t, bad = 0, []
    if list(na) != list(nb):
        bad.append("module list")
    for mn, a in na.items():
        b = nb[mn]
        if a.n_present != b.n_present or a._seg_fields != b._seg_fields or list(a._buffers) != list(b._buffers):
            bad.append(f"{mn}: state {a.n_present}/{b.n_present} {list(a._buffers)} {list(b._buffers)}")
            continue
        for k in a._buffers:
            x, y = a._buffers[k], b._buffers[k]
            n_t += 1
            if x.dtype != y.dtype or x.shape != y.shape or not torch.equal(x, y):
                bad.append(f"{mn}.{k}")
    pa, pb = dict(ma.named_parameters()), dict(mb.named_parameters())
    for k, x in pa.items():
        n_t += 1
        if k not in pb or not torch.equal(x, pb[k]):
            bad.append(k)
    return {"equal": not bad, "n_tensors": n_t, "bad": bad[:20], "n_bad": len(bad)}


def HostCmp(ha, hb) -> dict[str, Any]:
    bad = []
    if list(ha.keys()) != list(hb.keys()):
        bad.append("key order")
    for k, x in ha.items():
        y = hb.get(k)
        if y is None or x.dtype != y.dtype or x.shape != y.shape or not torch.equal(x, y):
            bad.append(str(k))
    offs_a = [x.data_ptr() - ha.buf.data_ptr() for x in ha.values()]
    offs_b = [x.data_ptr() - hb.buf.data_ptr() for x in hb.values()]
    return {"equal": not bad, "n_tensors": [len(ha), len(hb)], "nbytes": [ha.nbytes, hb.nbytes],
            "memory": [ha.memory, hb.memory], "is_pinned": [ha.buf.is_pinned(), hb.buf.is_pinned()],
            "same_layout": offs_a == offs_b, "bad": bad[:20], "n_bad": len(bad)}


def HostVsModel(hs, model) -> dict[str, Any]:
    """Host copy tensors vs the GPU segment buffers of an all-8-bit model (byte equality)."""
    bad = []
    for (mn, name), h in hs.items():
        t = model.get_submodule(mn)._buffers.get(name)
        if t is None or not torch.equal(t.cpu(), h):
            bad.append(f"{mn}.{name}")
    return {"equal": not bad, "n": len(hs), "bad": bad[:20]}


def CmdCheck(args) -> int:
    from argparse import Namespace

    from nested_linear import DemoteLayer, LayerBits
    from token_axis_probe import BuildItems
    from transition import ApplyState, TakeHostCopy

    dev = torch.device(args.device)
    torch.cuda.set_device(dev)
    torch.cuda.init()
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    res: dict[str, Any] = {"t_start": Now(), "device": str(dev), "checks": {}}

    def Log(m):
        print(f"[cold check {datetime.now().strftime('%H:%M:%S')}] {m}", flush=True)

    def Save():
        (out / "check1.json").write_text(json.dumps(res, indent=1, default=str) + "\n")

    bf16, ck = Paths()
    try:
        a = Startup("old", "fixed8", dev, True, Log)  # Plain all-8-bit load + old host copy // 일반 전체 8bit 로드 + 기존 호스트 복사본
        m_a, h_a = a["model"], a["host"]
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(bf16))
        prompts = {}
        for c in args.ctx:
            its, _ = BuildItems(Namespace(task="vt", ctx=c, items=f"{args.item}:{args.item + 1}", max_new=16), tok)
            prompts[c] = its[0]["prompt"]
        res["prompt_tokens"] = {c: len(tok(p, add_special_tokens=False)["input_ids"]) for c, p in prompts.items()}
        L8 = {c: RunLogits(m_a, tok, p, dev) for c, p in prompts.items()}
        Log("old: all-8 logits done")
        for l in range(36):
            DemoteLayer(m_a, l, 4)
        gc.collect()
        torch.cuda.empty_cache()
        l4_o = {c: RunLogits(m_a, tok, p, dev) for c, p in prompts.items()}
        Log("old: all-4 logits done")

        b = Startup("new", "fixed4", dev, True, Log)
        m_b, h_b = b["model"], b["host"]
        res["startup_new_fixed4_in_process"] = {k: v for k, v in b["rec"].items() if k != "load_info"}
        l4_n = {c: RunLogits(m_b, tok, p, dev) for c, p in prompts.items()}
        res["checks"]["1a_logits_fixed4_new_vs_old"] = {c: EqList(l4_n[c], l4_o[c]) for c in prompts}
        res["checks"]["1a_segments_fixed4_new_vs_old"] = SegCmp(m_b, m_a)
        res["checks"]["1c_host_new_vs_old"] = HostCmp(h_b, h_a)
        Log(f"1a {res['checks']['1a_logits_fixed4_new_vs_old']} seg {res['checks']['1a_segments_fixed4_new_vs_old']['equal']}"
            f" 1c {res['checks']['1c_host_new_vs_old']['equal']}")
        Save()
        tr = ApplyState(m_b, "fixed8", host=h_b)
        res["promote_all_new"] = {k: tr[k] for k in ("seconds", "bytes_up", "non_blocking")}
        l8_n = {c: RunLogits(m_b, tok, p, dev) for c, p in prompts.items()}
        res["checks"]["1b_logits_promoted_new_vs_plain8"] = {c: EqList(l8_n[c], L8[c]) for c in prompts}
        res["checks"]["1b_low_segments_promoted_new_vs_old_host"] = HostVsModel(h_a, m_b)
        res["checks"]["1b_low_segments_promoted_new_vs_new_host"] = HostVsModel(h_b, m_b)
        Log(f"1b {res['checks']['1b_logits_promoted_new_vs_plain8']} "
            f"low seg {res['checks']['1b_low_segments_promoted_new_vs_old_host']['equal']}")
        Save()
        # 8-bit model from the old path again (promote mA from its own host copy) vs promoted mB: every buffer // 기존 경로의 8bit 모델(자체 호스트 복사본에서 mA 승격) 대 승격된 mB: 모든 버퍼 비교
        ApplyState(m_a, "fixed8", host=h_a)
        res["checks"]["1b_segments_promoted_new_vs_old8"] = SegCmp(m_b, m_a)
        Log(f"1b seg {res['checks']['1b_segments_promoted_new_vs_old8']['equal']}")
        del m_b, b
        h_b.Close()
        gc.collect()
        torch.cuda.empty_cache()

        # Start state T28 (layers at 8 bit get their low segments at load) vs the old path's T28 // 시작 상태 T28(8bit 층은 로드 시 하위 세그먼트를 받음) 대 기존 경로의 T28 비교
        cfg_c = Startup("new", "T28", dev, True, Log)
        m_c, h_c = cfg_c["model"], cfg_c["host"]
        res["startup_new_T28_in_process"] = {k: v for k, v in cfg_c["rec"].items() if k != "load_info"}
        ApplyState(m_a, "T28", host=h_a)
        lt_o = {c: RunLogits(m_a, tok, p, dev) for c, p in prompts.items()}
        lt_n = {c: RunLogits(m_c, tok, p, dev) for c, p in prompts.items()}
        res["checks"]["T28_logits_new_vs_old"] = {c: EqList(lt_n[c], lt_o[c]) for c in prompts}
        res["checks"]["T28_segments_new_vs_old"] = SegCmp(m_c, m_a)
        res["checks"]["T28_host_new_vs_old"] = HostCmp(h_c, h_a)
        # A transition from the T28 start (promote some, demote others) on both // 양쪽 모두에서 T28 시작 상태로부터 전환(일부 승격, 일부 강등) 수행
        ApplyState(m_a, "P9", host=h_a)
        ApplyState(m_c, "P9", host=h_c)
        res["checks"]["T28_to_P9_segments_new_vs_old"] = SegCmp(m_c, m_a)
        c0 = args.ctx[0]
        res["checks"]["T28_to_P9_logits_new_vs_old"] = EqList(RunLogits(m_c, tok, prompts[c0], dev),
                                                                 RunLogits(m_a, tok, prompts[c0], dev))
        Log(f"T28 {res['checks']['T28_logits_new_vs_old']} seg {res['checks']['T28_segments_new_vs_old']['equal']} "
            f"P9 {res['checks']['T28_to_P9_logits_new_vs_old']['equal']}")
        res["bits_end"] = {"old": "".join(map(str, LayerBits(m_a, 36))), "new": "".join(map(str, LayerBits(m_c, 36)))}
        torch.cuda.synchronize(dev)
        h_c.Close()
        h_a.Close()
        _ = TakeHostCopy  # Imported for the old path in _startup // _startup의 기존 경로를 위해 임포트됨
        ok = []
        for k, v in res["checks"].items():
            if isinstance(v, dict) and "equal" in v:
                ok.append(v["equal"])
            else:
                ok.extend(x["equal"] for x in v.values())
        res["all_pass"] = all(ok)
        res["error"] = None
    except Exception as ex:  # noqa: BLE001
        traceback.print_exc()
        res["error"] = f"{type(ex).__name__}: {ex}"
        res["all_pass"] = False
    res["t_end"] = Now()
    Save()
    Log(f"{'ALL PASS' if res['all_pass'] else 'FAIL'} -> {out / 'check1.json'}")
    return 0 if res["all_pass"] else 1


def Main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("check")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--ctx", type=int, nargs="+", default=[2048, 16384])
    p.add_argument("--item", type=int, default=0)
    p = sub.add_parser("time")
    p.add_argument("--path", choices=["old", "new"], required=True)
    p.add_argument("--start", default="fixed4")
    p.add_argument("--host", type=int, choices=(0, 1), default=1)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    return CmdCheck(args) if args.cmd == "check" else CmdTime(args)


if __name__ == "__main__":
    raise SystemExit(Main())
