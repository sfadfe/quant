#!/usr/bin/env python3
"""NestedLinear: MatGPTQ nested 8-bit codes held as separate bit-packed GPU segments.

The 8-bit master code of each weight is split top->low into segments
(843: 3/1/4 bits, 842: 2/2/4 bits). Each segment is its own GPU allocation,
bit-packed so VRAM = bits/8 bytes per weight. demote() frees the lowest
remaining segment (8 -> 4 -> 3 or 2) with no disk reload. forward() unpacks the
present segments, dequantizes to an fp16 temporary (MatGPTQ math), F.linear,
drops the temporary (NESTED_KERNEL=prefusion). Default NESTED_KERNEL=fused:
nested_kernels.py HIP kernels (fused GEMV from the packed fields for few
tokens, packed -> fp16 dequant kernel + F.linear for many); falls back to
prefusion with a warning if the kernels cannot be built/loaded.

Storage layout: a w-bit segment is stored as fields of width 1, 2 or 4
(3 = 2 + 1). A field of width f packs k = 8/f values per byte along the input
dim in strided chunks: byte j of row o holds columns j + i*(in/k), i = 0..k-1,
at bit offset f*i. Codes stay in MatGPTQ act_order (permuted) column order.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

PROJS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)
MASTER_BITS = 8
GROUP = 128
SEG_WIDTHS: dict[str, tuple[int, ...]] = {"843": (3, 1, 4), "842": (2, 2, 4)}

_DEQUANT = None

KERNEL = os.environ.get("NESTED_KERNEL", "fused")  # "fused" | "prefusion"; may be reassigned at runtime // "fused" | "prefusion"; 런타임에 재할당될 수 있음
if KERNEL not in ("fused", "prefusion"):
    raise SystemExit(f"[error] NESTED_KERNEL={KERNEL!r}: expected fused or prefusion")
_NK = None  # nested_kernels module once loaded; False if loading failed // 로드된 nested_kernels 모듈; 로드 실패 시 False
_WARNED: set[str] = set()


def WarnOnce(msg: str) -> None:
    if msg not in _WARNED:
        _WARNED.add(msg)
        print(f"[nested_linear] WARNING: {msg}", file=sys.stderr, flush=True)


def FusedKernels():
    """nested_kernels module with the library loaded, or None (warns once and uses prefusion)."""
    global _NK
    if _NK is None:
        try:
            d = str(Path(__file__).resolve().parent)
            if d not in sys.path:
                sys.path.insert(0, d)
            import nested_kernels as nk

            nk.Lib()
            _NK = nk
        except Exception as e:  # noqa: BLE001
            WarnOnce(f"fused kernels unavailable, falling back to prefusion: {e}")
            _NK = False
    return _NK or None


def ModuleNames(layer: int) -> list[str]:
    return [f"model.layers.{layer}.{p}" for p in PROJS]


def GetDequantize(matgptq_dir: str | Path = "/home/r97002way/MatGPTQ"):
    """MatGPTQ src.quant_utils_matgpqt.dequantize (same function the rank script uses)."""
    global _DEQUANT
    if _DEQUANT is None:
        d = str(Path(matgptq_dir).resolve())
        if d not in sys.path:
            sys.path.insert(0, d)
        from src.quant_utils_matgpqt import dequantize

        _DEQUANT = dequantize
    return _DEQUANT


def WidthsForCkpt(ckpt_dir: Path) -> tuple[str, tuple[int, ...]]:
    m = re.search(r"-(\d+)$", str(ckpt_dir).rstrip("/"))
    if not m or m.group(1) not in SEG_WIDTHS:
        raise SystemExit(f"[error] cannot infer nested layout of {ckpt_dir} (expected suffix 843 or 842)")
    return m.group(1), SEG_WIDTHS[m.group(1)]


def BitStates(widths: tuple[int, ...]) -> list[int]:
    """Reachable precisions, high -> low (e.g. 843 -> [8, 4, 3])."""
    out, acc = [], 0
    for w in widths:
        acc += w
        out.append(acc)
    return out[::-1]


def Fields(w: int) -> tuple[int, ...]:
    if w in (1, 2, 4):
        return (w,)
    if w == 3:
        return (2, 1)
    raise ValueError(f"unsupported segment width {w}")


def PackField(v: torch.Tensor, f: int) -> torch.Tensor:
    """v uint8 [out, in] with values < 2**f -> uint8 [out, in*f/8]."""
    k = 8 // f
    out, n = v.shape
    if n % k:
        raise ValueError(f"in={n} not divisible by {k}")
    c = n // k
    p = torch.zeros((out, c), dtype=torch.uint8, device=v.device)
    for i in range(k):
        p |= v[:, i * c : (i + 1) * c] << (f * i)
    return p.contiguous()


def UnpackField(p: torch.Tensor, f: int) -> torch.Tensor:
    k = 8 // f
    mask = (1 << f) - 1
    if k == 1:
        return p
    return torch.cat([(p >> (f * i)) & mask for i in range(k)], dim=1)


class NestedLinear(nn.Module):
    """Bias-free Linear whose weight is a nested MatGPTQ code in bit-packed segments."""

    def __init__(self, in_features: int, out_features: int, widths: tuple[int, ...]):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.widths = tuple(int(w) for w in widths)
        self.n_present = 0
        self._seg_fields: list[list[tuple[str, int]]] = []  # Per present segment: (buffer name, width) // 존재하는 세그먼트별: (버퍼 이름, 비트 폭)

    # Build // 생성자 및 빌드
    @classmethod
    def FromData(
        cls,
        data: dict[str, Any],
        widths: tuple[int, ...],
        keep_bits: int,
        device: torch.device | str,
    ) -> "NestedLinear":
        q8 = data["qweight"]
        out_f, in_f = (int(x) for x in q8.shape)
        if sum(widths) != MASTER_BITS:
            raise ValueError(f"widths {widths} do not sum to {MASTER_BITS}")
        self = cls(in_f, out_f, widths)
        self.register_buffer("scale", data["scale"].to(device).contiguous(), persistent=False)
        self.register_buffer("zero", data["zero"].to(device).contiguous(), persistent=False)
        if self.scale.shape[1] * GROUP != in_f:
            raise ValueError(f"scale groups {tuple(self.scale.shape)} do not match in={in_f} / {GROUP}")
        perm = data.get("perm", None)
        if perm is None:
            perm = torch.arange(in_f)
        perm = perm.to(device=device, dtype=torch.long)
        self.register_buffer("perm", perm, persistent=False)
        self.register_buffer("inv", perm.argsort(), persistent=False)

        acc, n_keep = 0, 0
        for w in widths:
            acc += w
            n_keep += 1
            if acc == keep_bits:
                break
        if acc != keep_bits:
            raise ValueError(f"keep_bits={keep_bits} is not a nested state of {widths} ({BitStates(widths)})")

        q = q8.to(device)
        shift = MASTER_BITS
        for si in range(n_keep):
            w = widths[si]
            shift -= w
            seg = (q >> shift) & ((1 << w) - 1)
            fields = []
            rem = w
            for fi, f in enumerate(Fields(w)):
                rem -= f
                val = (seg >> rem) & ((1 << f) - 1)
                name = f"seg{si}_{fi}"
                self.register_buffer(name, PackField(val, f), persistent=False)
                fields.append((name, f))
                del val
            self._seg_fields.append(fields)
            del seg
        del q
        self.n_present = n_keep
        return self

    # State // 상태 관리
    @property
    def Bits(self) -> int:
        return sum(self.widths[: self.n_present])

    def SegBytes(self) -> int:
        return sum(
            getattr(self, n).numel() * getattr(self, n).element_size()
            for fields in self._seg_fields
            for n, _ in fields
        )

    def Demote(self) -> int:
        """Free the lowest present segment; return freed bytes."""
        if self.n_present <= 1:
            raise RuntimeError(f"cannot demote below {self.Bits} bits")
        freed = 0
        for name, _ in self._seg_fields.pop():
            t = self._buffers.pop(name)
            freed += t.numel() * t.element_size()
            del t
        self.n_present -= 1
        return freed

    def Promote(
        self,
        src: dict[str, torch.Tensor],
        *,
        into: dict[str, torch.Tensor] | None = None,
        NonBlocking: bool = False,
    ) -> int:
        """Inverse of demote(): re-attach segment n_present from copies of its packed fields
        (src: buffer name -> uint8 tensor, e.g. a host copy taken before demotion). A field
        listed in `into` is copied into that preallocated device tensor (e.g. an arena view)
        and attached as is; otherwise a new device tensor is allocated. Returns restored bytes."""
        si = self.n_present
        if si >= len(self.widths):
            raise RuntimeError(f"cannot promote above {self.Bits} bits")
        dev = self.scale.device
        fields, plan, restored = [], [], 0
        for fi, f in enumerate(Fields(self.widths[si])):
            name = f"seg{si}_{fi}"
            if name not in src:
                raise KeyError(f"promote to {self.Bits + self.widths[si]} bits: no copy of {name}")
            s = src[name]
            shape = (self.out_features, self.in_features * f // 8)
            if s.dtype != torch.uint8 or tuple(s.shape) != shape:
                raise ValueError(f"{name}: copy is {s.dtype} {tuple(s.shape)}, expected uint8 {shape}")
            if name in self._buffers or hasattr(self, name):
                raise RuntimeError(f"{name} already present")
            d = None if into is None else into.get(name)
            if d is not None and (d.dtype != torch.uint8 or tuple(d.shape) != shape or d.device != dev
                                  or not d.is_contiguous()):
                raise ValueError(f"{name}: target {d.dtype} {tuple(d.shape)} {d.device}, expected contiguous uint8 {shape} on {dev}")
            plan.append((name, f, s, d))
        for name, f, s, d in plan:
            if d is None:
                d = torch.empty(tuple(s.shape), dtype=torch.uint8, device=dev)
            d.copy_(s, non_blocking=NonBlocking)
            self.register_buffer(name, d, persistent=False)
            fields.append((name, f))
            restored += d.numel() * d.element_size()
        self._seg_fields.append(fields)
        self.n_present += 1
        return restored

    # Dequant // 역양자화
    def Code(self) -> torch.Tensor:
        """Top-`bits` code q_r, uint8 [out, in], permuted column order."""
        q = None
        for si, fields in enumerate(self._seg_fields):
            for name, f in fields:
                v = UnpackField(getattr(self, name), f)
                q = v if q is None else (q << f) | v
        return q

    def WeightPerm(self) -> torch.Tensor:
        """fp16 [out, in] in permuted column order (MatGPTQ dequantize math)."""
        r = self.Bits
        q = self.Code() << (MASTER_BITS - r)
        g = self.scale.shape[1]
        w = GetDequantize()(
            q.view(self.out_features, g, -1),
            self.scale.view(self.out_features, g, 1),
            self.zero.view(self.out_features, g, 1),
            MASTER_BITS,
            r,
        )
        return w.view(self.out_features, self.in_features)

    def Weight(self) -> torch.Tensor:
        """fp16 [out, in] in original column order (for checks)."""
        return self.WeightPerm()[:, self.inv]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if KERNEL == "fused":
            nk = _NK or FusedKernels()
            if nk is not None:
                if nk.Supported(self, x):
                    return nk.Linear(self, x)
                WarnOnce(f"fused path unsupported for x {x.dtype} {x.device} in={self.in_features}; using prefusion")
        return self.ForwardPrefusion(x)

    def ForwardPrefusion(self, x: torch.Tensor) -> torch.Tensor:
        w = self.WeightPerm()
        if w.dtype != x.dtype:
            w = w.to(x.dtype)
        tokens = x.numel() // self.in_features
        if tokens <= self.out_features:
            # y = x @ W_orig^T = x[..., perm] @ W_perm^T; gather the smaller operand // y = x @ W_orig^T = x[..., perm] @ W_perm^T; 더 작은 피연산자를 gather함
            return F.linear(x.index_select(-1, self.perm), w)
        return F.linear(x, w.index_select(1, self.inv))

    def extra_repr(self) -> str:
        return f"in={self.in_features}, out={self.out_features}, widths={self.widths}, bits={self.Bits}"


# Model build // 모델 빌드


def NestedModules(model) -> list[tuple[str, NestedLinear]]:
    return [(n, m) for n, m in model.named_modules() if isinstance(m, NestedLinear)]


def LayerModules(model, layer: int) -> list[NestedLinear]:
    return [model.get_submodule(n) for n in ModuleNames(layer)]


def LayerBits(model, n_layers: int) -> list[int]:
    out = []
    for l in range(n_layers):
        b = {m.Bits for m in LayerModules(model, l)}
        if len(b) != 1:
            raise RuntimeError(f"layer {l} has mixed bits {b}")
        out.append(b.pop())
    return out


def DemoteLayer(model, layer: int, expect_to: int) -> int:
    freed = 0
    for m in LayerModules(model, layer):
        freed += m.Demote()
        if m.Bits != expect_to:
            raise RuntimeError(f"layer {layer}: demoted to {m.Bits}, expected {expect_to}")
    return freed


def PromoteLayer(model, layer: int, expect_to: int, host, *, NonBlocking: bool = False) -> int:
    """Inverse of demote_layer: restore the next segment of every module of `layer` from `host`,
    a mapping (module name, buffer name) -> uint8 tensor (e.g. transition.take_host_copy).
    Allocates new device tensors (non-arena path; WeightArena.promote_prev copies into the arena)."""
    restored = 0
    for name, m in zip(ModuleNames(layer), LayerModules(model, layer)):
        si = m.n_present
        src = {}
        for fi in range(len(Fields(m.widths[si])) if si < len(m.widths) else 0):
            key = (name, f"seg{si}_{fi}")
            if key not in host:
                raise KeyError(f"layer {layer}: host copy has no {key}")
            src[key[1]] = host[key]
        restored += m.Promote(src, NonBlocking=NonBlocking)
        if m.Bits != expect_to:
            raise RuntimeError(f"layer {layer}: promoted to {m.Bits}, expected {expect_to}")
    return restored


def LoadNestedModel(
    bf16_dir: Path,
    ckpt_dir: Path,
    keep_bits: int,
    device: str,
    *,
    dtype=torch.float16,
    matgptq_dir: str | Path = "/home/r97002way/MatGPTQ",
    log=print,
    on_data=None,
):
    """Qwen3 skeleton on meta; 252 Linears -> NestedLinear (top keep_bits only);
    the rest (embed, norms, lm_head) from the BF16 safetensors cast to `dtype`.
    No dense copy of the quantized Linears ever reaches the GPU.
    keep_bits: one int for all layers, or a per-layer list. on_data(module name, data): called with
    each module's CPU checkpoint dict before it is dropped (cold_start.py builds the host copy there)."""
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    GetDequantize(matgptq_dir)
    t0 = time.perf_counter()
    dev = torch.device(device)
    tag, widths = WidthsForCkpt(ckpt_dir)
    for kb in (set(keep_bits) if isinstance(keep_bits, (list, tuple)) else {keep_bits}):
        if kb not in BitStates(widths):
            raise SystemExit(f"[error] keep_bits={kb} not in nested states {BitStates(widths)} of {tag}")

    cfg = AutoConfig.from_pretrained(str(bf16_dir))
    tok = AutoTokenizer.from_pretrained(str(bf16_dir))
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg, dtype=dtype, attn_implementation="sdpa")
    n_layers = int(cfg.num_hidden_layers)
    if isinstance(keep_bits, (list, tuple)) and len(keep_bits) != n_layers:
        raise ValueError(f"keep_bits has {len(keep_bits)} entries, expected {n_layers}")

    n_nested = 0
    for l in range(n_layers):
        for name in ModuleNames(l):
            lin = model.get_submodule(name)
            if getattr(lin, "bias", None) is not None:
                raise RuntimeError(f"{name}: bias not supported")
            data = torch.load(ckpt_dir / name / "data.pt", map_location="cpu", weights_only=True)
            if tuple(data["qweight"].shape) != (lin.out_features, lin.in_features):
                raise RuntimeError(f"{name}: qweight {tuple(data['qweight'].shape)} != Linear {lin.out_features}x{lin.in_features}")
            if on_data is not None:
                on_data(name, data)
            nl = NestedLinear.FromData(data, widths, keep_bits[l] if isinstance(keep_bits, (list, tuple))
                                        else keep_bits, dev)
            model.set_submodule(name, nl)
            del data, lin
            n_nested += 1
    torch.cuda.synchronize(dev)
    t_codes = time.perf_counter() - t0

    index = json.loads((bf16_dir / "model.safetensors.index.json").read_text())["weight_map"]
    handles: dict[str, Any] = {}
    n_dense = 0
    for pname, p in list(model.named_parameters()):
        if not p.is_meta:
            continue
        if pname not in index:
            raise RuntimeError(f"{pname} not in {bf16_dir} index")
        fn = index[pname]
        if fn not in handles:
            handles[fn] = safe_open(str(bf16_dir / fn), framework="pt", device="cpu")
        t = handles[fn].get_tensor(pname).to(device=dev, dtype=dtype)
        mod_name, leaf = pname.rsplit(".", 1)
        mod = model.get_submodule(mod_name)
        if tuple(t.shape) != tuple(p.shape):
            raise RuntimeError(f"{pname}: {tuple(t.shape)} != {tuple(p.shape)}")
        mod._parameters[leaf] = nn.Parameter(t, requires_grad=False)
        n_dense += 1
    del handles

    rot_cls = type(model.model.rotary_emb)
    with torch.device(dev):
        model.model.rotary_emb = rot_cls(cfg)
    left = [n for n, t in list(model.named_parameters()) + list(model.named_buffers()) if t.is_meta]
    if left:
        raise RuntimeError(f"meta tensors left after load: {left[:5]} (+{len(left) - 5 if len(left) > 5 else 0})")
    model.eval()
    model.config.use_cache = True
    if KERNEL == "fused":
        nk = FusedKernels()  # Build/load now (not inside the first timed forward) // 첫 측정 순전파 내부가 아닌 지금 빌드/로드
        if nk is not None:  # q/k/v and gate/up share their input: one T=1 launch per group // q/k/v와 gate/up은 입력을 공유하므로 그룹당 T=1 커널 1회 실행
            for l in range(n_layers):
                for grp in (PROJS[0:3], PROJS[4:6]):
                    nk.GroupSiblings([model.get_submodule(f"model.layers.{l}.{p}") for p in grp])
        if nk is not None and os.environ.get("NESTED_ATTN", "fused") == "fused":
            import decode_attn  # T=1 split-K attention reading K/V through strides; else HF sdpa // 스트라이드로 K/V를 읽는 T=1 split-K 어텐션; 미사용 시 HF sdpa

            if not decode_attn.Install(model):
                log("[warn] decode_attn kernel unavailable; using sdpa")
        if nk is not None and os.environ.get("NESTED_STEP", "1") == "1":
            import decode_step  # T=1 decoder-layer step with fused norm/rotary/SiLU preps; else stock layer forward // 융합 norm/rotary/SiLU 준비를 포함한 T=1 디코더 층 스텝; 미사용 시 기본 순전파

            if not decode_step.Install(model):
                log("[warn] decode_step kernels unavailable; using the stock layer forward")
        if nk is not None and os.environ.get("NESTED_MLP_CHUNK", "2048") != "0":
            import prefill_mlp  # Long prefills: MLP in CHUNK-row slices, intermediates O(CHUNK); else stock mlp forward // 긴 프리필: CHUNK행 슬라이스 단위 MLP로 중간 텐서를 O(CHUNK)로 제한; 미사용 시 기본 MLP 순전파

            if not prefill_mlp.Install(model):
                log("[warn] prefill_mlp kernels unavailable; using the stock mlp forward")
    try:
        model.generation_config = GenerationConfig.from_pretrained(str(bf16_dir))
    except Exception:
        pass
    torch.cuda.synchronize(dev)
    info = {
        "nested_tag": tag,
        "widths": list(widths),
        "bit_states": BitStates(widths),
        "keep_bits": keep_bits,
        "n_nested": n_nested,
        "n_dense_params": n_dense,
        "codes_s": round(t_codes, 2),
        "load_s": round(time.perf_counter() - t0, 2),
        "dtype": str(dtype),
        "attn_implementation": model.config._attn_implementation,
    }
    log(f"[load] {info}")
    return tok, model, info
