#!/usr/bin/env python3
"""Micro-benchmark: int8-activation x uint8-weight GEMM (int8_gemm.hip) vs the fp16 prefill matmul.

Paths per linear (Qwen3-8B MatGPTQ-843 layer LAYER, 8-bit codes):
  fp16          F.linear(x, W) with W = nested_kernels.dequant_orig(nl) precomputed
  fp16+dequant  nested_kernels.linear(nl, x) (T > GEMV_MAX_T: dequant_orig_k + F.linear, the real prefill path)
  int8          a8_gemm(variant) on uint8 codes (permuted order) and xq, scale/zero/s epilogue, fp16 out
  quant_x       a8_quant_x: per-token s = max|x|/127, xq = rint(x[:, perm] / s), group sums Xs
Usage: int8_gemm_bench.py --device cuda:1 [--check-only] [--variants 0,1,2] [--out DIR]
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nested_kernels as nk  # noqa: E402
import nested_linear  # noqa: E402

SRC = HERE / "int8_gemm.hip"
CKPT = Path("/home/r97002way/quant/quantized/Qwen3-8B-MatGPTQ-843")
LAYER_IDX = 10
PROJ_SHAPES = {  # name -> (out, in)
    "self_attn.q_proj": (4096, 4096), "self_attn.k_proj": (1024, 4096), "self_attn.v_proj": (1024, 4096),
    "self_attn.o_proj": (4096, 4096), "mlp.gate_proj": (12288, 4096), "mlp.up_proj": (12288, 4096),
    "mlp.down_proj": (4096, 12288),
}
SHAPE_REP = {(4096, 4096): "self_attn.q_proj", (1024, 4096): "self_attn.k_proj",
             (12288, 4096): "mlp.gate_proj", (4096, 12288): "mlp.down_proj"}
VARIANT_NAMES = {0: "r0 dot4 64x64", 1: "r1 dot4 128x128", 2: "r2 wmma 128x128", 3: "r3 wmma 128x128 pipelined", 4: "r3 wmma 256(o)x128(t)", 5: "r3 wmma 128(o)x256(t)"}

_lib = None


def build() -> Path:
    src = SRC.read_text()
    flags = ["-O3", "-fPIC", "-shared", "-std=c++17"] + ["--offload-arch=gfx1201"]  # WMMA iu8 / dot8 builtins: gfx12 only
    key = hashlib.sha256((src + "\0" + nk.HIPCC + "\0" + " ".join(flags)).encode()).hexdigest()[:16]
    d = nk.CACHE / ("a8_" + key)
    so = d / "liba8.so"
    if so.exists():
        return so
    d.mkdir(parents=True, exist_ok=True)
    (d / "int8_gemm.hip").write_text(src)
    fd, tmp = tempfile.mkstemp(suffix=".so", dir=d)
    os.close(fd)
    cmd = [nk.HIPCC, *flags, str(d / "int8_gemm.hip"), "-o", tmp]
    cp = subprocess.run(cmd, capture_output=True, text=True)
    if cp.returncode:
        Path(tmp).unlink(missing_ok=True)
        raise RuntimeError(f"hipcc failed: {' '.join(cmd)}\n{cp.stderr[-6000:]}")
    os.replace(tmp, so)
    return so


def lib():
    global _lib
    if _lib is None:
        L = ctypes.CDLL(str(build()))
        vp, i32 = ctypes.c_void_p, ctypes.c_int
        L.a8_quant_x.restype = i32
        L.a8_quant_x.argtypes = [vp] * 5 + [i32, i32, vp]
        L.a8_gemm.restype = i32
        L.a8_gemm.argtypes = [i32] + [vp] * 7 + [i32] * 3 + [vp]
        _lib = L
    return _lib


def asm(out_dir: Path) -> str:
    """Device assembly of int8_gemm.hip for gfx1201; returns the text and writes it to out_dir."""
    clang = sorted(Path("/opt").glob("rocm*/llvm/bin/clang++"))[0]
    s = out_dir / "int8_gemm.gfx1201.s"
    subprocess.run([str(clang), "-x", "hip", "--cuda-device-only", "-S", "-O3", "-std=c++17",
                    "--offload-arch=gfx1201", str(SRC), "-o", str(s)], check=True)
    return s.read_text()


def hot_spans(text: str) -> dict[str, tuple[list[str], dict]]:
    """Per kernel: the instruction lines from the first to the last v_dot4/v_wmma (the main loop body), counts."""
    out = {}
    for m in re.finditer(r"^(_Z\w+):[^\n]*$(.*?)^\s*s_endpgm", text, re.M | re.S):
        lines = [ln.split(";")[0].rstrip() for ln in m.group(2).splitlines()]
        lines = [ln for ln in lines if ln.strip()]
        hot = [i for i, ln in enumerate(lines) if re.search(r"v_dot4|v_wmma", ln)]
        if not hot:
            continue
        span = lines[hot[0]:hot[-1] + 1]
        cnt = {k: sum(1 for ln in span if re.match(r"\s*" + k, ln)) for k in
               ("v_wmma", "v_dot4", "ds_load", "ds_store", "global_load", "v_cvt_f32_i32", "v_fma", "v_mul_i32_i24",
                "s_wait", "s_barrier_wait")}
        cnt["total"] = len(span)
        vg = re.search(r"\.name:\s+" + re.escape(m.group(1)) + r"\b.*?\.vgpr_count:\s+(\d+)", text, re.S)
        cnt["vgpr"] = int(vg.group(1)) if vg else -1
        out[m.group(1)] = (span, cnt)
    return out


def stream(dev) -> int:
    return nk._stream(dev)


def quant_x(x2: torch.Tensor, perm32: torch.Tensor):
    N, K = x2.shape
    dev = x2.device
    xq = torch.empty((N, K), dtype=torch.int8, device=dev)
    s = torch.empty(N, dtype=torch.float32, device=dev)
    xsT = torch.empty((K // 128, N), dtype=torch.int32, device=dev)
    err = lib().a8_quant_x(x2.data_ptr(), perm32.data_ptr(), xq.data_ptr(), s.data_ptr(), xsT.data_ptr(), N, K,
                           stream(dev))
    if err:
        raise RuntimeError(f"a8_quant_x error {err}")
    return xq, s, xsT


def quant_x_torch(x2: torch.Tensor, perm: torch.Tensor):
    xp = x2.index_select(1, perm).float()
    a = xp.abs().amax(1)
    s = a / torch.full_like(a, 127.0)  # tensor/tensor = IEEE division (a scalar divisor becomes a reciprocal multiply)
    s = torch.where(s > 0, s, torch.ones_like(s))
    xq = torch.round(xp / s[:, None]).clamp_(-127, 127)
    xsT = xq.view(xq.shape[0], -1, 128).sum(2).to(torch.int32).t().contiguous()
    return xq.to(torch.int8), s, xsT


def gemm(variant: int, w: dict, xq, s, xsT) -> torch.Tensor:
    N, K = xq.shape
    M = w["Q"].shape[0]
    y = torch.empty((N, M), dtype=torch.float16, device=xq.device)
    err = lib().a8_gemm(variant, w["Q"].data_ptr(), xq.data_ptr(), w["scT"].data_ptr(), w["nzT"].data_ptr(),
                        xsT.data_ptr(), s.data_ptr(), y.data_ptr(), M, N, K, stream(xq.device))
    if err:
        raise RuntimeError(f"a8_gemm({variant}) error {err}")
    return y


def load_proj(name: str, dev: torch.device):
    data = torch.load(CKPT / f"model.layers.{LAYER_IDX}.{name}" / "data.pt", map_location="cpu", weights_only=True)
    nl = nested_linear.NestedLinear.from_data(data, nested_linear.SEG_WIDTHS["843"], 8, dev)
    z = data["zero"].float()
    assert bool((z == z.round()).all()), "zero is not integer"
    w = {
        "Q": data["qweight"].to(dev).contiguous(),  # uint8 [M, K], permuted column order, offset 0 at 8 bits
        "scT": data["scale"].float().t().contiguous().to(dev),
        "nzT": (-data["zero"].float()).to(torch.int32).t().contiguous().to(dev),
        "perm": nl.perm,
        "perm32": nl.perm.to(torch.int32).contiguous(),
        "scale": data["scale"].to(dev),
        "zero": data["zero"].to(dev),
    }
    return nl, w


def reference(w: dict, xq: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """float64 from the integer codes: y = s_t * sum_g scale * (sum_j (q - zero) xq). Exact sums (< 2^53)."""
    q = w["Q"].double()
    M, K = q.shape
    G = K // 128
    qz = (q.view(M, G, 128) - w["zero"].double().view(M, G, 1))  # integer-valued
    xd = xq.double().view(-1, G, 128)
    sc = w["scale"].double()
    y = torch.zeros(xq.shape[0], M, dtype=torch.float64, device=xq.device)
    for g in range(G):
        y += (xd[:, g] @ qz[:, g].t()) * sc[:, g]  # integer partial sums, exact in float64
    return y * s.double()[:, None]


def timeit(fn, reps: int, warm: int):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1))
    return statistics.median(ts), min(ts)


def check(dev, variants, tokens=256):
    torch.manual_seed(0)
    res = []
    for shape, name in SHAPE_REP.items():
        nl, w = load_proj(name, dev)
        M, K = shape
        x = (torch.randn(tokens, K, device=dev) * torch.rand(1, K, device=dev).add(0.2)).half()
        x[3, 7] = 40.0  # an outlier token
        xq, s, xsT = quant_x(x, w["perm32"])
        xq_t, s_t, xsT_t = quant_x_torch(x, w["perm"])
        qx_ok = bool(torch.equal(xq, xq_t) and torch.equal(s, s_t) and torch.equal(xsT, xsT_t))
        ref = reference(w, xq, s)
        y16 = nk.linear(nl, x).double()
        for v in variants:
            y = gemm(v, w, xq, s, xsT).double()
            d = (y - ref).abs()
            rel = (d / ref.abs().clamp_min(1e-3)).max().item()
            # fp16 rounding: |y - ref| <= half an fp16 ulp at ref (+ fp32 scale-sum slack 2^-20 * sum |terms| bound)
            rh = ref.half()
            ulp = (torch.nextafter(rh.abs(), torch.full_like(rh, float("inf"))).double() - rh.abs().double())
            ulp_ok = bool((d <= 0.5 * ulp + 1e-6 * ref.abs().max()).all())
            exact_round = (y == rh.double()).double().mean().item()
            q_err = ((y - y16).norm() / y16.norm()).item()
            r = {"shape": f"{M}x{K}", "variant": v, "tokens": tokens, "quant_x_exact": qx_ok, "max_abs": d.max().item(),
                 "max_rel": rel, "within_fp16_rounding": ulp_ok, "frac_equal_fp16(ref)": exact_round, "ref_absmax": ref.abs().max().item(),
                 "rel_l2_vs_fp16_path": q_err}
            print(json.dumps(r), flush=True)
            res.append(r)
        del nl, w
        torch.cuda.empty_cache()
    return res


def bench(dev, variants, ns, reps, warm):
    rows = []
    torch.manual_seed(0)
    for shape, name in SHAPE_REP.items():
        nl, w = load_proj(name, dev)
        M, K = shape
        W = nk.dequant_orig(nl)
        for n in ns:
            x = torch.randn(n, K, device=dev).half()
            r = {"shape": f"{M}x{K}", "proj": name, "n": n, "macs": n * M * K}
            r["fp16"] = timeit(lambda: F.linear(x, W), reps, warm)[0]
            r["fp16+dequant"] = timeit(lambda: nk.linear(nl, x), reps, warm)[0]
            r["dequant"] = timeit(lambda: nk.dequant_orig(nl), reps, warm)[0]
            r["quant_x"] = timeit(lambda: quant_x(x, w["perm32"]), reps, warm)[0]
            r["quant_x_torch"] = timeit(lambda: quant_x_torch(x, w["perm"]), max(3, reps // 3), 2)[0]
            xq, s, xsT = quant_x(x, w["perm32"])
            for v in variants:
                r[f"int8_v{v}"] = timeit(lambda: gemm(v, w, xq, s, xsT), reps, warm)[0]
            print(json.dumps(r), flush=True)
            rows.append(r)
            del x, xq, s, xsT
        del nl, w, W
        torch.cuda.empty_cache()
    return rows


PEAK = {  # dense, AMD spec sheet (R9700 / R9700S pages): FP16 matrix 191 TFLOPS, INT8 matrix 383 TOPS
    "fp16_wmma_tmac": 95.7, "int8_wmma_tmac": 191.5,
    # v_dot4_i32_iu8 at one VALU op per lane per clock: 64 CU x 64 lanes x ~2.92 GHz x 4 MAC (estimate)
    "dot4_tmac": 47.8, "hbm_gbs": 650.0}
LAYER = [("q", (4096, 4096)), ("k", (1024, 4096)), ("v", (1024, 4096)), ("o", (4096, 4096)),
         ("gate", (12288, 4096)), ("up", (12288, 4096)), ("down", (4096, 12288))]
TILE = {0: (64, 64), 1: (128, 128), 2: (128, 128), 3: (128, 128), 4: (256, 128), 5: (128, 256)}  # (outs, tokens)


def report(out: Path, asm_text: str) -> str:
    B = json.loads((out / "bench.json").read_text())
    C = json.loads((out / "check.json").read_text())
    rows = B["rows"]
    variants = sorted(int(k[6:]) for k in rows[0] if k.startswith("int8_v"))
    idx = {(r["shape"], r["n"]): r for r in rows}
    ns = sorted({r["n"] for r in rows})

    def layer(n, key):
        return sum(idx[(f"{M}x{K}", n)][key] for _, (M, K) in LAYER)

    best_v = min(variants, key=lambda v: sum(layer(n, f"int8_v{v}") for n in ns))
    L = [f"# int8-activation x uint8-weight GEMM vs fp16 prefill matmul (R9700, gfx1201)", "",
         f"device {B['device']} ({B['gpu']}), torch {B['torch']}; median of {B['reps']} reps after {B['warm']} warm-up, "
         "CUDA events with torch.cuda.synchronize() around each rep. Weights: Qwen3-8B MatGPTQ-843 layer "
         f"{LAYER_IDX} codes at 8 bits; x ~ N(0,1) fp16.", "",
         "Columns: (1) fp16 = F.linear(x, W) with W dequantized beforehand; (2) fp16+dq = nested_kernels.linear "
         "(dequant_orig_k + F.linear, the prefill path); (3) int8 = a8 GEMM incl. scale/zero/s epilogue and fp16 out; "
         "(4) qx = quant_x kernel (gather by perm, per-token max, rint, group sums). "
         f"int8 column = variant {best_v} ({VARIANT_NAMES[best_v]}, best over the layer sum). "
         "TMAC/s = n*out*in / time.", "",
         "| W (out x in) | n | fp16 ms | fp16+dq ms | int8 ms | qx ms | int8+qx ms | fp16 TMAC/s | int8 TMAC/s | "
         "(3+4) vs (2) | (3+4) vs (1) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        m = r["macs"]
        i8 = r[f"int8_v{best_v}"]
        tot = i8 + r["quant_x"]
        L.append(f"| {r['shape']} | {r['n']} | {r['fp16']:.3f} | {r['fp16+dequant']:.3f} | {i8:.3f} | {r['quant_x']:.3f} | "
                 f"{tot:.3f} | {m / r['fp16'] / 1e9:.1f} | {m / i8 / 1e9:.1f} | {r['fp16+dequant'] / tot:.2f}x | "
                 f"{r['fp16'] / tot:.2f}x |")
    L += ["", "Speedup = time(baseline) / time(int8 + quant_x); > 1 means int8 is faster.", "",
          "## One layer (q, k, v, o, gate, up, down)", "",
          "quant_x counted 4x per layer (q/k/v share one input, gate/up share one) and, in brackets, 7x.", "",
          "| n | fp16 ms | fp16+dq ms | int8 ms | qx x4 (x7) ms | int8+qx ms | vs fp16+dq | vs fp16 | x36 layers: fp16+dq -> int8+qx s |",
          "|---|---|---|---|---|---|---|---|---|"]
    for n in ns:
        f, fd, i8 = layer(n, "fp16"), layer(n, "fp16+dequant"), layer(n, f"int8_v{best_v}")
        q1 = idx[("4096x4096", n)]["quant_x"]
        q4 = 3 * q1 + idx[("4096x12288", n)]["quant_x"]
        q7 = 6 * q1 + idx[("4096x12288", n)]["quant_x"]
        t = i8 + q4
        L.append(f"| {n} | {f:.3f} | {fd:.3f} | {i8:.3f} | {q4:.3f} ({q7:.3f}) | {t:.3f} | {fd / t:.2f}x | {f / t:.2f}x | "
                 f"{36 * fd / 1e3:.3f} -> {36 * t / 1e3:.3f} |")
    L += ["", "## All variants (GEMM only, ms and TMAC/s)", "",
          "| W | n | " + " | ".join(f"v{v} {VARIANT_NAMES[v]}" for v in variants) + " | dequant ms | qx torch ms |",
          "|---|---|" + "---|" * (len(variants) + 2)]
    for r in rows:
        L.append(f"| {r['shape']} | {r['n']} | " + " | ".join(
            f"{r[f'int8_v{v}']:.3f} ({r['macs'] / r[f'int8_v{v}'] / 1e9:.1f})" for v in variants)
            + f" | {r['dequant']:.3f} | {r['quant_x_torch']:.3f} |")
    L += ["", "## Bandwidth vs compute (variant %d)" % best_v, "",
          f"Peaks used: int8 WMMA {PEAK['int8_wmma_tmac']} TMAC/s, fp16 WMMA {PEAK['fp16_wmma_tmac']} TMAC/s (dense spec), "
          f"dot4 ~{PEAK['dot4_tmac']} TMAC/s (estimate), DRAM {PEAK['hbm_gbs']} GB/s.", "",
          "| W | n | int8 ms | DRAM-min bytes / 650 GB/s ms | L2->CU tile bytes GB/s achieved | % int8 WMMA peak | % fp16 WMMA peak (fp16 GEMM) |",
          "|---|---|---|---|---|---|---|"]
    BO, BT = TILE[best_v]
    for r in rows:
        M, K = (int(v) for v in r["shape"].split("x"))
        n = r["n"]
        i8 = r[f"int8_v{best_v}"]
        dram = M * K + n * K + 2 * n * M + 8 * M * (K // 128) + 4 * n * (K // 128)
        tile = (M // BO) * (n // BT) * (BO + BT) * K
        L.append(f"| {r['shape']} | {n} | {i8:.3f} | {dram / PEAK['hbm_gbs'] / 1e6:.3f} | {tile / i8 / 1e6:.0f} | "
                 f"{100 * r['macs'] / i8 / 1e9 / PEAK['int8_wmma_tmac']:.0f}% | "
                 f"{100 * r['macs'] / r['fp16'] / 1e9 / PEAK['fp16_wmma_tmac']:.0f}% |")
    L += ["", "## Correctness", "",
          f"int8 output vs float64 reference from the same codes / xq / s ({C[0].get('tokens', '')} tokens, all outs); "
          "within_fp16 = |y - ref| <= half an fp16 ulp at ref (+1e-6 max|ref| fp32 slack); quant_x_exact = xq, s, Xs "
          "bit-equal to the torch expression; rel_l2 vs fp16 path = int8-activation quantization error vs nested_kernels.linear.", "",
          "| W | variant | quant_x_exact | max abs | max rel | within_fp16 | frac == fp16(ref) | rel_l2 vs fp16 path |",
          "|---|---|---|---|---|---|---|---|"]
    for c in C:
        L.append(f"| {c['shape']} | {c['variant']} | {c['quant_x_exact']} | {c['max_abs']:.3g} | {c['max_rel']:.3g} | "
                 f"{c['within_fp16_rounding']} | {c['frac_equal_fp16(ref)']:.5f} | {c['rel_l2_vs_fp16_path']:.4f} |")
    spans = hot_spans(asm_text)
    L += ["", "## Inner-loop assembly (clang -O3 --offload-arch=gfx1201)", "",
          "Span = first to last v_dot4/v_wmma of each kernel (main loop body). Counts within the span:", "",
          "| kernel | vgpr | total | v_wmma | v_dot4 | ds_load | ds_store | global_load | v_cvt_f32_i32 | v_fma | v_mul_i32_i24 |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, (span, c) in spans.items():
        L.append(f"| {name} | {c['vgpr']} | {c['total']} | {c['v_wmma']} | {c['v_dot4']} | {c['ds_load']} | {c['ds_store']} | "
                 f"{c['global_load']} | {c['v_cvt_f32_i32']} | {c['v_fma']} | {c['v_mul_i32_i24']} |")
    for key in ("gemm_r1", "gemm_r3ILi4ELi2"):
        for name, (span, c) in spans.items():
            if key in name:
                L += ["", f"`{name}` (first 70 lines of the span):", "", "```asm"] + span[:70] + ["```"]
                break
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--variants", default="0,1,2,3,4,5")
    ap.add_argument("--ns", default="2048,8192")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--warm", type=int, default=5)
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--check-tokens", type=int, default=256)
    ap.add_argument("--out", default="")
    ap.add_argument("--report-only", action="store_true", help="rebuild bench.md from --out/bench.json, check.json")
    a = ap.parse_args()
    dev = torch.device(a.device)
    torch.cuda.set_device(dev)
    variants = [int(v) for v in a.variants.split(",")]
    lib()
    out = Path(a.out) if a.out else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
    if a.report_only:
        (out / "bench.md").write_text(report(out, asm(out)))
        return
    chk = check(dev, variants, a.check_tokens)
    if out:
        (out / "check.json").write_text(json.dumps(chk, indent=1))
    if a.check_only:
        return
    rows = bench(dev, variants, [int(n) for n in a.ns.split(",")], a.reps, a.warm)
    if out:
        (out / "bench.json").write_text(json.dumps({"device": str(dev), "gpu": torch.cuda.get_device_name(dev),
                                                     "torch": torch.__version__, "reps": a.reps, "warm": a.warm,
                                                     "rows": rows}, indent=1))
        (out / "bench.md").write_text(report(out, asm(out)))


if __name__ == "__main__":
    main()
