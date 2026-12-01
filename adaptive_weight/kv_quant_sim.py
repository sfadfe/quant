#!/usr/bin/env python3
"""KVQuant-style KV-cache quantization, SIMULATED: quantize -> dequantize the cached K/V in place.

No packed storage format and no quantized attention kernel: the cached fp16/bf16 K/V of the first
n tokens are replaced by their dequantized values, and the unchanged fp16 attention path reads them.

Spec `<scheme><bits>-o<pct>`, e.g. nuq4-o1 (primary), u4-o1, nuq4-o0, nuq3-o1, nuq2-o1, u8-o0.
  u    2^bits levels evenly spaced in [-1, 1]
  nuq  2^bits levels per layer (separately for K and V) from 1-D k-means on the normalized
       non-outlier calibration values
  o<pct>  percent of elements kept exact (outliers), pct/2 on each side; 0 = none (values clipped)
  o<pct>p per-prompt key budget (e.g. nuq4-o1p): same thresholds, levels and values as o<pct>, but per
          quantize call, layer and batch row at most floor(n_elems*pct/100) key elements stay exact:
          among the keys outside the calibrated [lo, hi], those with the largest clip error
          max(x - hi, lo - x) (pre-RoPE units); the rest are clipped to [lo, hi] like non-outliers.
          Ties at the cut stay dense. A 1-token call keeps floor(dims*pct/100) at most.

Keys (channel = one of kv_heads*head_dim dims of a layer): the cached keys are post-RoPE. They are
rotated back to pre-RoPE (exact inverse of the model's rotation with the same fp-rounded cos/sin,
positions 0..n-1), quantized per channel, rotated forward again and written back. Per-channel
lower/upper thresholds (calibration quantiles at pct/2 and 1-pct/2; min/max for pct=0) come from
the offline calibration file; at run time elements outside them stay exact, the rest are mapped by
center=(lo+hi)/2, scale=(hi-lo)/2 to [-1, 1] and snapped to the nearest level.
Values: per token vector (all kv_heads*head_dim dims of one token in one layer), online thresholds:
the round(dims*pct/200) largest and smallest elements stay exact; the rest are mapped by the
min/max of the non-outliers to [-1, 1] and snapped to the nearest level.
Token 0 (attention sink) always stays exact.

Deviations from KVQuant (Hooper et al. 2024):
- Simulation only (quantize-dequantize in place); no dense-and-sparse storage, no custom kernel.
- Pre-RoPE keys are recovered from the cached post-RoPE fp16 keys by the inverse rotation (KVQuant
  quantizes before RoPE and applies RoPE on the fly); the round trip adds fp16 rounding noise
  (~1e-3 relative) and also touches the "exact" outlier elements and the re-rotated keys.
- nuq levels: unweighted 1-D k-means (KVQuant weights k-means by Fisher information); no Q-Norm
  centroid renormalization.
- Calibration: 16 x 2048-token held-out Fineweb-Edu docs on the all-8-bit nested MatGPTQ-843 model
  (KVQuant: Wikitext-2 train on the fp16 model); token 0 of every calibration doc is excluded. The
  same calibration is used for every weight configuration.
- Value outliers are chosen by count per side (round(dims*pct/200) each side) rather than by a
  magnitude threshold; ties at the threshold stay dense.
- Only the prefix (prefill) cache is quantized; the K/V of tokens generated afterwards stay fp16
  (KVQuant quantizes every appended token).
- Thresholds for nuq k-means are applied to a random token subsample (--kmeans-tokens), whereas the
  per-channel key thresholds use all calibration tokens.
- bytes_per_token is an estimate (dense codes + outliers as fp16 value + 16-bit index + per-token
  CSR row pointers + per-token value min/max), not a measured format.

CLI: `calib` builds the calibration file (default adaptive_weight/results/kvq_calib_843_w8.pt).
"""

from __future__ import annotations

import argparse
import functools
import math
import re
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

QUANT = REPO / "quantized"
BF16_DIR = QUANT / "Qwen3-8B-BF16"
CKPT_843 = QUANT / "Qwen3-8B-MatGPTQ-843"
PARQUET_DIR = Path("/home/r97002way/llm-data/raw/fineweb-edu/sample/10BT")
DEFAULT_CALIB = ROOT / "results" / "kvq_calib_843_w8.pt"
CALIB_VERSION = 1
# Lower-tail quantile levels stored per key channel (upper tail = 1 - q); pct = 200*q // Key 채널별 하위 꼬리 분위수 레벨 (상위 꼬리 = 1 - q); pct = 200*q
Q_LEVELS = (0.0, 0.00025, 0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05)
CHUNK = 4096  # Tokens per quantization chunk (float32 temporaries ~ CHUNK * dims * 4 B each) // 양자화 청크당 토큰 수 (float32 임시 텐서 ~ CHUNK * dims * 4 B)
SPEC_RE = re.compile(r"^(u|nuq)(\d+)-o(\d+(?:\.\d+)?)(p?)$")


# Spec // 사양


def ParseSpec(spec: str) -> tuple[str, int, float]:
    m = SPEC_RE.match(spec)
    if not m:
        raise ValueError(f"bad KV quant spec {spec!r}: expected <u|nuq><bits>-o<pct>, e.g. nuq4-o1")
    scheme, bits, pct = m.group(1), int(m.group(2)), float(m.group(3))
    if not 1 <= bits <= 8:
        raise ValueError(f"{spec}: bits must be 1..8")
    if not 0 <= pct < 50:
        raise ValueError(f"{spec}: pct must be in [0, 50)")
    if m.group(4) and pct == 0:
        raise ValueError(f"{spec}: per-prompt budget (p) needs pct > 0")
    return scheme, bits, pct


def SpecPerPrompt(spec: str) -> bool:
    """True for `...-o<pct>p`: per-prompt key outlier budget (see module doc)."""
    ParseSpec(spec)
    return bool(SPEC_RE.match(spec).group(4))


def BytesPerToken(spec: str, n_layers: int = 36, dims: int = 1024) -> float:
    """Estimated stored bytes per token (K + V, all layers): dense bits/elem, outliers as fp16 value +
    16-bit in-vector index, one int32 CSR row pointer per token per K and V, fp16 min/max per value
    vector. Per-channel key center/scale and the nuq tables are per layer (not per token): omitted."""
    _, bits, pct = ParseSpec(spec)
    dense = 2 * dims * bits / 8
    out = 2 * dims * pct / 100 * (2 + 2) if pct > 0 else 0.0
    ptr = 2 * 4 if pct > 0 else 0
    vminmax = 2 * 2
    return n_layers * (dense + out + ptr + vminmax)


def Fp16BytesPerToken(n_layers: int = 36, dims: int = 1024) -> int:
    return n_layers * 2 * dims * 2


# RoPE helpers // RoPE 도우미


class Rope:
    """cos/sin exactly as the model's rotary_emb builds them (fp32 freqs, x attention_scaling, cast)."""

    def __init__(self, model) -> None:
        rot = model.model.rotary_emb
        self.inv_freq = rot.inv_freq.detach().float()
        self.scaling = float(getattr(rot, "attention_scaling", 1.0))
        rt = getattr(rot, "rope_type", "default")
        if rt not in ("default", None):
            print(f"[kv_quant_sim] WARNING: rope_type={rt}; inverse rotation uses the current inv_freq", flush=True)

    def CosSin(self, t0: int, t1: int, dtype: torch.dtype, device) -> tuple[torch.Tensor, torch.Tensor]:
        pos = torch.arange(t0, t1, device=device, dtype=torch.float32)
        freqs = pos[:, None] * self.inv_freq.to(device)[None, :]
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = (emb.cos() * self.scaling).to(dtype).float()
        sin = (emb.sin() * self.scaling).to(dtype).float()
        return cos, sin  # [T, D] float32, rounded like the model's cos/sin // [T, D] float32, 모델의 cos/sin과 동일하게 반올림


def RotHalf(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def RopeFwd(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x [T, H, D] float32; cos/sin [T, D]."""
    c, s = cos[:, None, :], sin[:, None, :]
    return x * c + RotHalf(x) * s


def RopeInv(y: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Exact inverse of rope_fwd for the same (rounded) cos/sin: (y*c - rot(y)*s) / (c^2 + s^2)."""
    c, s = cos[:, None, :], sin[:, None, :]
    return (y * c - RotHalf(y) * s) / (c * c + s * s)


# Quant primitives // 양자화 기본 연산


def Snap(xn: torch.Tensor, levels: torch.Tensor) -> torch.Tensor:
    """Nearest level (levels sorted ascending, float32)."""
    if levels.numel() == 1:
        return levels.expand_as(xn).clone()
    mids = (levels[1:] + levels[:-1]) * 0.5
    return levels[torch.bucketize(xn, mids)]


def ValueThresholds(x: torch.Tensor, pct: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """x [T, C] float32 -> (lo [T,1], hi [T,1], outlier mask or None). lo/hi = min/max of non-outliers."""
    n_out = int(round(x.shape[-1] * pct / 200.0))
    if n_out <= 0:
        return x.amin(-1, keepdim=True), x.amax(-1, keepdim=True), None
    hi = x.topk(n_out + 1, dim=-1, largest=True, sorted=True).values[:, -1:]
    lo = x.topk(n_out + 1, dim=-1, largest=False, sorted=True).values[:, -1:]
    return lo, hi, (x > hi) | (x < lo)


def Kmeans1d(x: torch.Tensor, k: int, iters: int = 100, tol: float = 1e-7) -> torch.Tensor:
    """Unweighted Lloyd 1-D k-means; init at the (i+0.5)/k data quantiles. Returns sorted float32 [k]."""
    xs = x.float().flatten().sort().values
    n = xs.numel()
    if n == 0:
        raise ValueError("kmeans1d: no data")
    idx0 = ((torch.arange(k, device=xs.device, dtype=torch.float64) + 0.5) / k * (n - 1)).long()
    c = xs[idx0].double()
    xd = xs.double()
    # xd is sorted, so each cluster is a contiguous run: sums/counts from prefix sums (scatter_add_ into k // xd는 정렬되어 있어 각 클러스터가 연속 구간임: 누적합으로 합/개수 계산 (scatter_add_는
    # bins is atomic-contention bound on this GPU, ~1 s per call) // 이 GPU에서 원자적 경합 병목으로 호출당 ~1초 소요)
    cs = torch.cat([torch.zeros(1, dtype=torch.float64, device=xs.device), xd.cumsum(0)])
    zero = torch.zeros(1, dtype=torch.long, device=xs.device)
    end = torch.full((1,), n, dtype=torch.long, device=xs.device)
    for _ in range(iters):
        mids = (c[1:] + c[:-1]) * 0.5
        # Same assignment as bucketize(xd, mids): cluster i holds mids[i-1] < x <= mids[i] // bucketize(xd, mids)와 동일한 할당: 클러스터 i는 mids[i-1] < x <= mids[i] 범위를 가짐
        b = torch.cat([zero, torch.searchsorted(xd, mids, right=True), end])
        sums = cs[b[1:]] - cs[b[:-1]]
        cnt = (b[1:] - b[:-1]).double()
        new = torch.where(cnt > 0, sums / cnt.clamp_min(1), c).sort().values
        done = float((new - c).abs().max()) < tol
        c = new
        if done:
            break
    return c.float()


# Calibration file // calibration 파일


@functools.lru_cache(maxsize=2)
def LoadCalibImpl(path_str: str) -> dict[str, Any]:
    return torch.load(path_str, map_location="cpu", weights_only=True)


def LoadCalib(path: Path | None) -> dict[str, Any]:
    p = Path(path) if path is not None else DEFAULT_CALIB
    if not p.is_file():
        raise FileNotFoundError(
            f"KV quant calibration file {p} not found; build it with "
            f"`python adaptive_weight/kv_quant_sim.py calib --device cuda:0 --out {p}`"
        )
    d = LoadCalibImpl(str(p.resolve()))
    if d.get("version") != CALIB_VERSION:
        raise RuntimeError(f"{p}: calibration version {d.get('version')} != {CALIB_VERSION}")
    return d


def CalibRows(path: Path | None) -> list[int]:
    return [int(r) for r in LoadCalib(path)["rows"]]


def QIndex(pct: float) -> int:
    side = pct / 200.0
    for i, q in enumerate(Q_LEVELS):
        if math.isclose(q, side, rel_tol=1e-9, abs_tol=1e-12):
            return i
    raise ValueError(f"outlier pct {pct} not calibrated; supported: {[round(200 * q, 4) for q in Q_LEVELS]}")


# Quantizer // 양자화기


class KVQuantizer:
    def __init__(self, spec: str, calib: dict[str, Any], model, calib_path: Path) -> None:
        self.spec = spec
        self.scheme, self.bits, self.pct = ParseSpec(spec)
        self.per_prompt = SpecPerPrompt(spec)
        cfg = model.config
        self.n_layers = int(cfg.num_hidden_layers)
        self.kv_heads = int(cfg.num_key_value_heads)
        self.head_dim = int(getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads)
        self.dims = self.kv_heads * self.head_dim
        for k, v in (("n_layers", self.n_layers), ("kv_heads", self.kv_heads), ("head_dim", self.head_dim)):
            if int(calib[k]) != v:
                raise RuntimeError(f"{calib_path}: calibration {k}={calib[k]} != model {v}")
        self.device = model.model.embed_tokens.weight.device
        self.rope = Rope(model)
        self.calib_path = str(calib_path)
        qi = QIndex(self.pct)
        k_lo = calib["k_qlo"][:, qi].to(self.device, torch.float32)  # [L, C] // [L, C] 하위 꼬리 임계값
        k_hi = calib["k_qhi"][:, qi].to(self.device, torch.float32)
        self.k_lo, self.k_hi = k_lo, k_hi
        self.k_c = (k_lo + k_hi) * 0.5
        self.k_s = ((k_hi - k_lo) * 0.5).clamp_min(1e-6)
        n_lv = 2 ** self.bits
        t0 = time.perf_counter()
        if self.scheme == "u":
            lv = torch.linspace(-1.0, 1.0, n_lv, device=self.device, dtype=torch.float32)
            self.k_levels = [lv] * self.n_layers
            self.v_levels = [lv] * self.n_layers
        else:
            if "k_sample" not in calib or "v_sample" not in calib:
                raise RuntimeError(f"{calib_path}: no k/v samples for nuq k-means")
            self.k_levels, self.v_levels = [], []
            for li in range(self.n_layers):
                xs = calib["k_sample"][li].to(self.device, torch.float32)  # pre-RoPE [S, C] // RoPE 이전 [S, C] 샘플
                lo, hi = k_lo[li], k_hi[li]
                xn = (xs - self.k_c[li]) / self.k_s[li]
                xn = xn[(xs >= lo) & (xs <= hi)] if self.pct > 0 else xn.clamp(-1.0, 1.0).flatten()
                self.k_levels.append(Kmeans1d(xn, n_lv))
                del xs, xn
                vs = calib["v_sample"][li].to(self.device, torch.float32)
                vlo, vhi, om = ValueThresholds(vs, self.pct)
                vn = (vs - (vlo + vhi) * 0.5) / ((vhi - vlo) * 0.5).clamp_min(1e-6)
                vn = vn[~om] if om is not None else vn.flatten()
                self.v_levels.append(Kmeans1d(vn, n_lv))
                del vs, vn, om
        self.levels_s = time.perf_counter() - t0

    def Describe(self) -> dict[str, Any]:
        d = {
            "spec": self.spec,
            "scheme": self.scheme,
            "bits": self.bits,
            "pct": self.pct,
            "calib": self.calib_path,
            "levels_s": round(self.levels_s, 3),
            "bytes_per_token": BytesPerToken(self.spec, self.n_layers, self.dims),
        }
        if self.per_prompt:
            d["per_prompt"] = True
        return d

    # Per chunk // 청크별 처리
    def QuantK(self, x: torch.Tensor, li: int, thr: float | None = None) -> tuple[torch.Tensor, int]:
        """x [T, C] pre-RoPE float32 -> dequantized, #outliers. thr (per-prompt specs): exact only where
        the clip error max(x - hi, lo - x) > thr (thr >= 0)."""
        lo, hi, c, s = self.k_lo[li], self.k_hi[li], self.k_c[li], self.k_s[li]
        xn = ((x - c) / s).clamp_(-1.0, 1.0)
        dq = Snap(xn, self.k_levels[li]) * s + c
        if thr is not None:
            om = torch.maximum(x - hi, lo - x) > thr
            return torch.where(om, x, dq), int(om.sum())
        if self.pct > 0:
            om = (x < lo) | (x > hi)
            return torch.where(om, x, dq), int(om.sum())
        return dq, 0

    def KBudgetThr(self, k: torch.Tensor, b: int, li: int, n_tokens: int, chunk: int) -> float:
        """Per-prompt specs, pass 1 over tokens 1..n_tokens-1 of K[b]: budget = floor(n_elems*pct/100);
        returns the (budget+1)-th largest positive clip error (0.0 if fewer), so error > thr keeps <= budget."""
        h, d = k.shape[1], k.shape[3]
        budget = int(math.floor((n_tokens - 1) * h * d * self.pct / 100.0 + 1e-6))
        lo, hi = self.k_lo[li], self.k_hi[li]
        cand = []
        for a in range(1, n_tokens, chunk):
            e = min(n_tokens, a + chunk)
            cos, sin = self.rope.CosSin(a, e, k.dtype, k.device)
            xk = k[b, :, a:e, :].float().permute(1, 0, 2)
            pre = RopeInv(xk, cos, sin).reshape(e - a, h * d)
            err = torch.maximum(pre - hi, lo - pre).flatten()
            err = err[err > 0]
            if err.numel() > budget + 1:
                err = err.topk(budget + 1, sorted=False).values
            cand.append(err)
            del xk, pre
        if not cand:
            return 0.0
        cand = torch.cat(cand)
        if cand.numel() <= budget:
            return 0.0
        return float(cand.topk(budget + 1, sorted=True).values[-1])

    def QuantV(self, x: torch.Tensor, li: int) -> tuple[torch.Tensor, int]:
        lo, hi, om = ValueThresholds(x, self.pct)
        c = (lo + hi) * 0.5
        s = ((hi - lo) * 0.5).clamp_min(1e-6)
        xn = ((x - c) / s).clamp_(-1.0, 1.0)
        dq = Snap(xn, self.v_levels[li]) * s + c
        if om is not None:
            return torch.where(om, x, dq), int(om.sum())
        return dq, 0

    @staticmethod
    def Buffers(layer) -> tuple[torch.Tensor, torch.Tensor, int]:
        kb = getattr(layer, "kb", None)
        if kb is not None:  # kv_prealloc._PreallocLayer // kv_prealloc._PreallocLayer 인스턴스
            return layer.kb, layer.vb, int(layer.length)
        if getattr(layer, "keys", None) is None:
            raise RuntimeError("cache layer has no keys")
        return layer.keys, layer.values, int(layer.get_seq_length())

    @torch.inference_mode()
    def QuantizeCache(self, cache, n_tokens: int, chunk: int = CHUNK) -> dict[str, Any]:
        """Quantize-dequantize tokens 1..n_tokens-1 of every layer's K and V in place (token 0 exact)."""
        dev = self.device
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        base = torch.cuda.memory_allocated(dev)
        t0 = time.perf_counter()
        layers = cache.layers
        if len(layers) != self.n_layers:
            raise RuntimeError(f"cache has {len(layers)} layers, quantizer {self.n_layers}")
        k_err, v_err = [], []
        n_out_k = n_out_v = n_el = 0
        for li, layer in enumerate(layers):
            k, v, length = self.Buffers(layer)
            if n_tokens > length:
                raise RuntimeError(f"layer {li}: n_tokens={n_tokens} > cached {length}")
            batch_sz, h, _, d = k.shape
            if h * d != self.dims:
                raise RuntimeError(f"layer {li}: cache K {tuple(k.shape)} != {self.kv_heads}x{self.head_dim}")
            dk = nk = dv = nv = 0.0
            for b in range(batch_sz):
                thr = self.KBudgetThr(k, b, li, n_tokens, chunk) if self.per_prompt else None
                for a in range(1, n_tokens, chunk):
                    e = min(n_tokens, a + chunk)
                    t = e - a
                    cos, sin = self.rope.CosSin(a, e, k.dtype, k.device)
                    # Keys: post-RoPE -> pre-RoPE -> quant -> RoPE -> write back // Key: RoPE 이후 -> RoPE 이전 -> 양자화 -> RoPE -> 다시 기록
                    kview = k[b, :, a:e, :]
                    xk = kview.float().permute(1, 0, 2)  # [T, H, D] // [T, H, D] 형태
                    pre = RopeInv(xk, cos, sin).reshape(t, h * d)
                    q, no = self.QuantK(pre, li, thr)
                    n_out_k += no
                    post = RopeFwd(q.view(t, h, d), cos, sin).to(k.dtype)
                    dk += float((post.float() - xk).pow(2).sum())
                    nk += float(xk.pow(2).sum())
                    kview.copy_(post.permute(1, 0, 2))
                    del xk, pre, q, post
                    # Values: per token vector // Value: 토큰별 벡터 양자화
                    vview = v[b, :, a:e, :]
                    xv = vview.float().permute(1, 0, 2).reshape(t, h * d)
                    q, no = self.QuantV(xv, li)
                    n_out_v += no
                    qv = q.to(v.dtype)
                    dv += float((qv.float() - xv).pow(2).sum())
                    nv += float(xv.pow(2).sum())
                    vview.copy_(qv.view(t, h, d).permute(1, 0, 2))
                    del xv, q, qv
                    n_el += t * h * d
            k_err.append(math.sqrt(dk / nk) if nk > 0 else 0.0)
            v_err.append(math.sqrt(dv / nv) if nv > 0 else 0.0)
        torch.cuda.synchronize(dev)
        secs = time.perf_counter() - t0
        peak = torch.cuda.max_memory_allocated(dev) - base
        per_layer_el = n_el / max(len(layers), 1)
        return {
            "spec": self.spec,
            "n_tokens": int(n_tokens),
            "seconds": round(secs, 4),
            "k_rel_l2": sum(k_err) / len(k_err),
            "v_rel_l2": sum(v_err) / len(v_err),
            "outlier_frac_k": n_out_k / max(n_el, 1),
            "outlier_frac_v": n_out_v / max(n_el, 1),
            "outlier_frac": (n_out_k + n_out_v) / max(2 * n_el, 1),
            "elems_per_layer": int(per_layer_el),
            "peak_extra_mib": round(peak / 2**20, 2),
        }


def LoadQuantizer(spec: str, calib_path: Path | None, model) -> KVQuantizer:
    ParseSpec(spec)
    p = Path(calib_path) if calib_path is not None else DEFAULT_CALIB
    return KVQuantizer(spec, LoadCalib(p), model, p)


# Calib CLI // calibration CLI 진입점


def CmdCalib(args) -> int:
    from transformers import AutoTokenizer

    from build_nested_layer_rank import HeldoutSamples
    from kv_prealloc import PreallocCache
    from nested_linear import BitStates, LoadNestedModel, WidthsForCkpt

    t_all = time.perf_counter()
    dev = torch.device(args.device)
    torch.cuda.set_device(dev)

    def Log(msg: str) -> None:
        print(f"[kvq-calib +{time.perf_counter() - t_all:7.1f}s] {msg}", flush=True)

    tok = AutoTokenizer.from_pretrained(str(args.bf16_dir))
    seqs, rows, scanned = HeldoutSamples(args.parquet_dir, tok, args.samples, args.seq_len, args.seed)
    Log(f"{len(seqs)}x{args.seq_len} held-out docs (seed {args.seed}, {scanned} scanned) rows={rows}")
    _, widths = WidthsForCkpt(args.ckpt_dir)
    keep = BitStates(widths)[0]
    _, model, info = LoadNestedModel(args.bf16_dir, args.ckpt_dir, keep, str(dev), log=Log)
    cfg = model.config
    l = int(cfg.num_hidden_layers)
    h = int(cfg.num_key_value_heads)
    head_d = int(getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads)
    c = h * head_d
    rope = Rope(model)
    per_doc = args.seq_len - 1  # Token 0 excluded // 토큰 0 제외
    n_all = len(seqs) * per_doc
    s = min(args.kmeans_tokens, n_all)
    g = torch.Generator().manual_seed(args.seed)
    pick = torch.randperm(n_all, generator=g)[:s].sort().values
    k_all: list[list[torch.Tensor]] = [[] for _ in range(l)]
    k_smp: list[list[torch.Tensor]] = [[] for _ in range(l)]
    v_smp: list[list[torch.Tensor]] = [[] for _ in range(l)]
    cache = PreallocCache(l, args.seq_len)
    with torch.inference_mode():
        for d, ids in enumerate(seqs):
            cache.reset()
            x = torch.tensor([ids], dtype=torch.long, device=dev)
            model.model(input_ids=x, past_key_values=cache, use_cache=True)
            sel = pick[(pick >= d * per_doc) & (pick < (d + 1) * per_doc)] - d * per_doc
            sel = sel.to(dev)
            for li, layer in enumerate(cache.layers):
                k_tensor = layer.kb[0, :, 1 : args.seq_len, :]  # [H, T, D] post-RoPE, tokens 1.. // [H, T, D] RoPE 이후, 토큰 1..
                cos, sin = rope.CosSin(1, args.seq_len, k_tensor.dtype, k_tensor.device)
                pre = RopeInv(k_tensor.float().permute(1, 0, 2), cos, sin).reshape(per_doc, c)
                k_all[li].append(pre.to(torch.float16).cpu())
                k_smp[li].append(pre.index_select(0, sel).to(torch.float16).cpu())
                v_tensor = layer.vb[0, :, 1 : args.seq_len, :].float().permute(1, 0, 2).reshape(per_doc, c)
                v_smp[li].append(v_tensor.index_select(0, sel).to(torch.float16).cpu())
                del k_tensor, pre, v_tensor
            del x
            Log(f"doc {d + 1}/{len(seqs)} prefilled")
    del cache
    torch.cuda.empty_cache()

    quantizer = len(Q_LEVELS)
    k_qlo = torch.empty((l, quantizer, c), dtype=torch.float32)
    k_qhi = torch.empty((l, quantizer, c), dtype=torch.float32)
    for li in range(l):
        xs = torch.cat(k_all[li], 0).to(dev, torch.float32).sort(dim=0).values  # [N, C] // [N, C] 정렬된 키 텐서
        k_all[li] = []
        n = xs.shape[0]
        for qi, q in enumerate(Q_LEVELS):
            for out, qq in ((k_qlo, q), (k_qhi, 1.0 - q)):
                pos = qq * (n - 1)
                i0 = int(math.floor(pos))
                i1 = min(i0 + 1, n - 1)
                fr = pos - i0
                out[li, qi] = (xs[i0] + fr * (xs[i1] - xs[i0])).cpu()
        del xs
    payload = {
        "version": CALIB_VERSION,
        "rows": [int(r) for r in rows],
        "samples": len(seqs),
        "seq_len": args.seq_len,
        "seed": args.seed,
        "docs_scanned": scanned,
        "parquet_dir": str(args.parquet_dir),
        "ckpt_dir": str(args.ckpt_dir),
        "bf16_dir": str(args.bf16_dir),
        "keep_bits": keep,
        "n_layers": l,
        "kv_heads": h,
        "head_dim": head_d,
        "token0_excluded": True,
        "key_domain": "pre-RoPE (inverse rotation of cached keys)",
        "q_levels": torch.tensor(Q_LEVELS, dtype=torch.float64),
        "k_qlo": k_qlo,
        "k_qhi": k_qhi,
        "kmeans_tokens": s,
        "k_sample": torch.stack([torch.cat(t, 0) for t in k_smp]),  # [L, S, C] fp16 pre-RoPE // [L, S, C] fp16 RoPE 이전 샘플
        "v_sample": torch.stack([torch.cat(t, 0) for t in v_smp]),  # [L, S, C] fp16 // [L, S, C] fp16 샘플
        "load_info": {k: (v if isinstance(v, (int, float, str)) else str(v)) for k, v in info.items()},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.out)
    rng = (k_qhi[:, Q_LEVELS.index(0.005)] - k_qlo[:, Q_LEVELS.index(0.005)]).mean(-1)
    Log(f"mean per-channel key range at o1 by layer: {[round(float(r), 3) for r in rng]}")
    Log(f"wrote {args.out} ({args.out.stat().st_size / 2**20:.1f} MiB)")
    return 0


def Main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calib", help="build the per-layer KV calibration file")
    c.add_argument("--device", default="cuda:0")
    c.add_argument("--out", type=Path, default=DEFAULT_CALIB)
    c.add_argument("--samples", type=int, default=16)
    c.add_argument("--seq-len", type=int, default=2048)
    c.add_argument("--seed", type=int, default=1000)
    c.add_argument("--kmeans-tokens", type=int, default=2048, help="random calib tokens kept per layer for nuq k-means")
    c.add_argument("--bf16-dir", type=Path, default=BF16_DIR)
    c.add_argument("--ckpt-dir", type=Path, default=CKPT_843)
    c.add_argument("--parquet-dir", type=Path, default=PARQUET_DIR)
    args = p.parse_args()
    if args.cmd == "calib":
        return CmdCalib(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(Main())
