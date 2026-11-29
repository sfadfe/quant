#!/usr/bin/env python3
"""Feasibility probes for custom GPU kernels on this ROCm torch build. Measurement only.

Each probe runs in isolation, records ok/error/timing, and never raises:
  cpp_extension.load (HIP kernel from a .hip/.cu file), load_inline,
  torch.compile (default inductor) on the NestedLinear dequant math,
  Triton kernel (elementwise + an unpack/dequant kernel), cupy, pyopencl.

  python kernel_feasibility.py --device cuda:1 --out-dir results/prof_<stamp>/feas [--only NAME ...]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import sys
import time
import traceback
from pathlib import Path

import torch

KERNEL_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

__global__ void unpack4_dequant_kernel(const uint8_t* __restrict__ p, const at::Half* __restrict__ scale,
                                       const at::Half* __restrict__ zero, at::Half* __restrict__ w,
                                       int out, int in, int groups) {
    // p: [out, in/2], low nibble = column j, high nibble = column j + in/2 (strided chunk layout)
    int o = blockIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int c = in / 2;
    if (o >= out || j >= c) return;
    uint8_t b = p[o * c + j];
    int gs = in / groups;
    for (int i = 0; i < 2; ++i) {
        int col = j + i * c;
        float q = (float)(((b >> (4 * i)) & 0xF) << 4);          // 4-bit slice in master (8-bit) units
        float s = (float)scale[o * groups + col / gs];
        float z = (float)zero[o * groups + col / gs] - 7.5f;      // offset (2^4-1)/2
        w[o * in + col] = (at::Half)(s * (q - z));
    }
}

torch::Tensor unpack4_dequant(torch::Tensor p, torch::Tensor scale, torch::Tensor zero, int64_t in) {
    TORCH_CHECK(p.is_cuda() && p.dtype() == torch::kUInt8);
    int out = p.size(0);
    int groups = scale.size(1);
    auto w = torch::empty({out, in}, scale.options());
    dim3 block(256);
    dim3 grid((in / 2 + 255) / 256, out);
    unpack4_dequant_kernel<<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
        p.data_ptr<uint8_t>(), (const at::Half*)scale.data_ptr<at::Half>(), (const at::Half*)zero.data_ptr<at::Half>(),
        (at::Half*)w.data_ptr<at::Half>(), out, (int)in, groups);
    return w;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("unpack4_dequant", &unpack4_dequant); }
"""


def bench(fn, dev, warmup=5, reps=25):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(dev)
    ts = []
    for _ in range(reps):
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize(dev)
        ts.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(ts)


def ref_unpack4_dequant(p, scale, zero, in_f):
    """Reference via nested_linear math (4-bit field, strided-chunk layout, MatGPTQ dequant)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from nested_linear import get_dequantize, unpack_field

    out = p.shape[0]
    q = unpack_field(p, 4) << 4
    G = scale.shape[1]
    return get_dequantize()(q.view(out, G, -1), scale.view(out, G, 1), zero.view(out, G, 1), 8, 4).view(out, in_f)


def make_inputs(dev, out=12288, in_f=4096):
    g = torch.Generator(device="cpu").manual_seed(0)
    p = torch.randint(0, 256, (out, in_f // 2), dtype=torch.uint8, generator=g).to(dev)
    scale = (torch.rand(out, in_f // 128, generator=g) * 0.01 + 1e-3).half().to(dev)
    zero = (torch.rand(out, in_f // 128, generator=g) * 255).round().half().to(dev)
    return p, scale, zero, in_f


def probe_cpp_load(dev, build_root: Path) -> dict:
    from torch.utils import cpp_extension as ce

    r = {"ROCM_HOME": ce.ROCM_HOME, "IS_HIP_EXTENSION": ce.IS_HIP_EXTENSION, "env_ROCM_HOME": os.environ.get("ROCM_HOME"),
         "env_PATH_hipcc": shutil.which("hipcc")}
    src_dir = build_root / "cpp_load_src"
    bdir = build_root / "cpp_load_build"
    src_dir.mkdir(parents=True, exist_ok=True)
    bdir.mkdir(parents=True, exist_ok=True)
    src = src_dir / "unpack4_dequant.cu"
    src.write_text(KERNEL_SRC)
    t0 = time.perf_counter()
    mod = ce.load(name="nested_probe_unpack4", sources=[str(src)], build_directory=str(bdir), verbose=True,
                  extra_cuda_cflags=["-O3"])
    r["build_s"] = round(time.perf_counter() - t0, 1)
    p, scale, zero, in_f = make_inputs(dev)
    w = mod.unpack4_dequant(p, scale, zero, in_f)
    ref = ref_unpack4_dequant(p, scale, zero, in_f)
    r["max_abs_diff"] = float((w.float() - ref.float()).abs().max())
    r["max_abs_ref"] = float(ref.float().abs().max())
    r["kernel_ms_12288x4096"] = bench(lambda: mod.unpack4_dequant(p, scale, zero, in_f), dev)
    r["ref_torch_ms_12288x4096"] = bench(lambda: ref_unpack4_dequant(p, scale, zero, in_f), dev)
    r["ok"] = r["max_abs_diff"] <= 1e-2 * max(1.0, r["max_abs_ref"])
    return r


KERNEL_HIP_ONLY = r"""
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

__global__ void unpack4_dequant_kernel(const uint8_t* __restrict__ p, const __half* __restrict__ scale,
                                       const __half* __restrict__ zero, __half* __restrict__ w,
                                       int out, int in, int groups) {
    int o = blockIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int c = in / 2;
    if (o >= out || j >= c) return;
    uint8_t b = p[o * c + j];
    int gs = in / groups;
    for (int i = 0; i < 2; ++i) {
        int col = j + i * c;
        float q = (float)(((b >> (4 * i)) & 0xF) << 4);
        float s = __half2float(scale[o * groups + col / gs]);
        float z = __half2float(zero[o * groups + col / gs]) - 7.5f;
        w[o * in + col] = __float2half(s * (q - z));
    }
}

extern "C" int launch_unpack4_dequant(const void* p, const void* scale, const void* zero, void* w,
                                      int out, int in, int groups, void* stream) {
    dim3 block(256);
    dim3 grid((in / 2 + 255) / 256, out);
    hipLaunchKernelGGL(unpack4_dequant_kernel, grid, block, 0, (hipStream_t)stream,
                       (const uint8_t*)p, (const __half*)scale, (const __half*)zero, (__half*)w, out, in, groups);
    return (int)hipGetLastError();
}
"""

BINDING_CPP = r"""
#include <torch/extension.h>
#include <c10/hip/HIPStream.h>

extern "C" int launch_unpack4_dequant(const void* p, const void* scale, const void* zero, void* w,
                                      int out, int in, int groups, void* stream);

torch::Tensor unpack4_dequant(torch::Tensor p, torch::Tensor scale, torch::Tensor zero, int64_t in) {
    TORCH_CHECK(p.is_cuda() && p.dtype() == torch::kUInt8 && p.is_contiguous());
    int out = p.size(0);
    auto w = torch::empty({out, in}, scale.options());
    auto stream = c10::hip::getCurrentHIPStream();
    int err = launch_unpack4_dequant(p.data_ptr(), scale.data_ptr(), zero.data_ptr(), w.data_ptr(),
                                     out, (int)in, (int)scale.size(1), (void*)stream.stream());
    TORCH_CHECK(err == 0, "hip launch error ", err);
    return w;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("unpack4_dequant", &unpack4_dequant); }
"""


def _check_split(mod_fn, dev) -> dict:
    p, scale, zero, in_f = make_inputs(dev)
    w = mod_fn(p, scale, zero, in_f)
    ref = ref_unpack4_dequant(p, scale, zero, in_f)
    r = {"max_abs_diff": float((w.float() - ref.float()).abs().max()), "max_abs_ref": float(ref.float().abs().max())}
    r["kernel_ms_12288x4096"] = bench(lambda: mod_fn(p, scale, zero, in_f), dev)
    r["ref_torch_ms_12288x4096"] = bench(lambda: ref_unpack4_dequant(p, scale, zero, in_f), dev)
    # stream check: run on a side stream, then compare
    s = torch.cuda.Stream(dev)
    with torch.cuda.stream(s):
        w2 = mod_fn(p, scale, zero, in_f)
    s.synchronize()
    r["side_stream_equal"] = bool(torch.equal(w2, w))
    r["ok"] = r["max_abs_diff"] <= 1e-2 and r["side_stream_equal"]
    return r


def probe_cpp_load_split(dev, build_root: Path) -> dict:
    """cpp_extension.load with torch headers only in the host .cpp; kernel .hip includes hip_runtime only."""
    from torch.utils import cpp_extension as ce

    tag = os.environ.get("PROBE_TAG", "default")
    r = {"ROCM_HOME": ce.ROCM_HOME, "PYTORCH_ROCM_ARCH": os.environ.get("PYTORCH_ROCM_ARCH"), "tag": tag}
    src_dir = build_root / f"cpp_split_src_{tag}"
    bdir = build_root / f"cpp_split_build_{tag}"
    src_dir.mkdir(parents=True, exist_ok=True)
    bdir.mkdir(parents=True, exist_ok=True)
    (src_dir / "kern.hip").write_text(KERNEL_HIP_ONLY)
    (src_dir / "bind.cpp").write_text(BINDING_CPP)
    t0 = time.perf_counter()
    mod = ce.load(name=f"nested_probe_split_{tag}", sources=[str(src_dir / "bind.cpp"), str(src_dir / "kern.hip")],
                  build_directory=str(bdir), verbose=True, extra_cuda_cflags=["-O3"])
    r["build_s"] = round(time.perf_counter() - t0, 1)
    r.update(_check_split(mod.unpack4_dequant, dev))
    return r


def probe_ctypes_hipcc(dev, build_root: Path) -> dict:
    """hipcc -shared on a hip_runtime-only kernel, called via ctypes with tensor data_ptr + torch stream."""
    import ctypes
    import subprocess

    hipcc = os.environ.get("PROBE_HIPCC", shutil.which("hipcc") or "/usr/bin/hipcc")
    tag = os.environ.get("PROBE_TAG", "default")
    arch = torch.cuda.get_device_properties(dev).gcnArchName.split(":")[0]
    d = build_root / f"ctypes_{tag}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "kern.hip").write_text(KERNEL_HIP_ONLY)
    so = d / "libkern.so"
    cmd = [hipcc, "-O3", "-fPIC", "-shared", f"--offload-arch={arch}", str(d / "kern.hip"), "-o", str(so)]
    t0 = time.perf_counter()
    cp = subprocess.run(cmd, capture_output=True, text=True)
    r = {"cmd": " ".join(cmd), "returncode": cp.returncode, "stderr": cp.stderr[-1500:],
         "build_s": round(time.perf_counter() - t0, 1)}
    if cp.returncode:
        r["ok"] = False
        return r
    lib = ctypes.CDLL(str(so))
    lib.launch_unpack4_dequant.restype = ctypes.c_int
    lib.launch_unpack4_dequant.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 3 + [ctypes.c_void_p]

    def fn(p, scale, zero, in_f):
        w = torch.empty(p.shape[0], in_f, device=p.device, dtype=torch.float16)
        err = lib.launch_unpack4_dequant(p.data_ptr(), scale.data_ptr(), zero.data_ptr(), w.data_ptr(),
                                         p.shape[0], in_f, scale.shape[1], torch.cuda.current_stream().cuda_stream)
        if err:
            raise RuntimeError(f"hip error {err}")
        return w

    r.update(_check_split(fn, dev))
    return r


def probe_cpp_inline(dev, build_root: Path) -> dict:
    from torch.utils import cpp_extension as ce

    bdir = build_root / "cpp_inline_build"
    bdir.mkdir(parents=True, exist_ok=True)
    cuda_src = r"""
__global__ void add1_kernel(const float* x, float* y, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) y[i] = x[i] + 1.0f; }
torch::Tensor add1(torch::Tensor x) {
  auto y = torch::empty_like(x); int n = x.numel();
  add1_kernel<<<(n + 255) / 256, 256>>>(x.data_ptr<float>(), y.data_ptr<float>(), n); return y; }
"""
    t0 = time.perf_counter()
    mod = ce.load_inline(name="nested_probe_add1", cpp_sources="torch::Tensor add1(torch::Tensor x);",
                         cuda_sources=cuda_src, functions=["add1"], build_directory=str(bdir), verbose=True)
    x = torch.randn(1 << 20, device=dev)
    y = mod.add1(x)
    return {"build_s": round(time.perf_counter() - t0, 1), "max_abs_diff": float((y - (x + 1)).abs().max()),
            "ok": bool(torch.equal(y, x + 1))}


def probe_compile(dev, build_root: Path) -> dict:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(build_root / "inductor_cache"))
    r: dict = {}
    p, scale, zero, in_f = make_inputs(dev)

    def f(p, scale, zero):
        lo = p & 0xF
        hi = p >> 4
        q = torch.cat([lo, hi], dim=1) << 4
        out = p.shape[0]
        G = scale.shape[1]
        return (scale.view(out, G, 1) * (q.view(out, G, -1) - (zero.view(out, G, 1) - 7.5))).view(out, -1)

    t0 = time.perf_counter()
    cf = torch.compile(f)
    w = cf(p, scale, zero)
    torch.cuda.synchronize(dev)
    r["first_call_s"] = round(time.perf_counter() - t0, 1)
    ref = ref_unpack4_dequant(p, scale, zero, in_f)
    r["max_abs_diff"] = float((w.float() - ref.float()).abs().max())
    r["compiled_ms_12288x4096"] = bench(lambda: cf(p, scale, zero), dev)
    r["eager_ms_12288x4096"] = bench(lambda: f(p, scale, zero), dev)
    r["ok"] = r["max_abs_diff"] <= 1e-2
    return r


def probe_compile_nested(dev, build_root: Path) -> dict:
    """torch.compile(NestedLinear.forward) on layer-0 gate_proj / q_proj (843, bits 8/4/3), 1 and 2048 tokens."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(build_root / "inductor_cache"))
    from nested_linear import SEG_WIDTHS, NestedLinear, get_dequantize

    get_dequantize()
    ck = Path("/home/r97002way/quant/quantized/Qwen3-8B-MatGPTQ-843")
    r: dict = {"rows": []}
    for proj in ("mlp.gate_proj", "self_attn.q_proj"):
        data = torch.load(ck / f"model.layers.0.{proj}" / "data.pt", map_location="cpu", weights_only=True)
        for bits in (8, 4, 3):
            nl = NestedLinear.from_data(data, SEG_WIDTHS["843"], bits, dev)
            torch._dynamo.reset()  # avoid hitting the per-code-object recompile limit across instances
            cf = torch.compile(nl.forward, dynamic=False)
            for ntok in (1, 2048):
                x = torch.randn(1, ntok, nl.in_features, device=dev, dtype=torch.float16)
                t0 = time.perf_counter()
                y = cf(x)
                torch.cuda.synchronize(dev)
                first = time.perf_counter() - t0
                ye = nl(x)
                row = {"proj": proj, "bits": bits, "tokens": ntok, "first_call_s": round(first, 1),
                       "max_abs_diff": float((y.float() - ye.float()).abs().max()),
                       "compiled_ms": bench(lambda: cf(x), dev), "eager_ms": bench(lambda: nl(x), dev)}
                r["rows"].append(row)
                print(f"[feas] compile_nested {row}", flush=True)
            del nl, cf
            torch.cuda.empty_cache()
    r["ok"] = all(x["max_abs_diff"] < 0.05 for x in r["rows"])
    return r


def probe_triton(dev, build_root: Path) -> dict:
    import triton
    import triton.language as tl

    r: dict = {"triton_version": triton.__version__, "triton_file": triton.__file__}

    @triton.jit
    def add_k(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = offs < n
        tl.store(y_ptr + offs, tl.load(x_ptr + offs, mask=m) + 1.0, mask=m)

    x = torch.randn(1 << 20, device=dev)
    y = torch.empty_like(x)
    t0 = time.perf_counter()
    add_k[(triton.cdiv(x.numel(), 1024),)](x, y, x.numel(), BLOCK=1024)
    torch.cuda.synchronize(dev)
    r["add_first_call_s"] = round(time.perf_counter() - t0, 2)
    r["add_ok"] = bool(torch.equal(y, x + 1))

    @triton.jit
    def unpack4_dequant_k(p_ptr, s_ptr, z_ptr, w_ptr, C, IN, G, GS: tl.constexpr, BLOCK: tl.constexpr):
        o = tl.program_id(1)
        j = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = j < C
        b = tl.load(p_ptr + o * C + j, mask=m, other=0).to(tl.int32)
        for i in tl.static_range(2):
            col = j + i * C
            q = (((b >> (4 * i)) & 0xF) << 4).to(tl.float32)
            s = tl.load(s_ptr + o * G + col // GS, mask=m, other=0.0).to(tl.float32)
            z = tl.load(z_ptr + o * G + col // GS, mask=m, other=0.0).to(tl.float32) - 7.5
            tl.store(w_ptr + o * IN + col, (s * (q - z)).to(tl.float16), mask=m)

    p, scale, zero, in_f = make_inputs(dev)
    out = p.shape[0]
    C = in_f // 2
    w = torch.empty(out, in_f, device=dev, dtype=torch.float16)

    def run():
        unpack4_dequant_k[(triton.cdiv(C, 512), out)](p, scale, zero, w, C, in_f, scale.shape[1], GS=128, BLOCK=512)
        return w

    t0 = time.perf_counter()
    run()
    torch.cuda.synchronize(dev)
    r["dequant_first_call_s"] = round(time.perf_counter() - t0, 2)
    ref = ref_unpack4_dequant(p, scale, zero, in_f)
    r["dequant_max_abs_diff"] = float((w.float() - ref.float()).abs().max())
    r["dequant_kernel_ms_12288x4096"] = bench(run, dev)
    r["ref_torch_ms_12288x4096"] = bench(lambda: ref_unpack4_dequant(p, scale, zero, in_f), dev)
    r["cache_dir"] = os.environ.get("TRITON_CACHE_DIR", str(Path.home() / ".triton" / "cache"))
    r["ok"] = r["add_ok"] and r["dequant_max_abs_diff"] <= 1e-2
    return r


def probe_import(name):
    def f(dev, build_root):
        import importlib

        m = importlib.import_module(name)
        return {"version": getattr(m, "__version__", None), "file": getattr(m, "__file__", None), "ok": True}

    return f


PROBES = {
    "cpp_load": probe_cpp_load,
    "cpp_inline": probe_cpp_inline,
    "cpp_load_split": probe_cpp_load_split,
    "ctypes_hipcc": probe_ctypes_hipcc,
    "torch_compile": probe_compile,
    "compile_nested": probe_compile_nested,
    "triton": probe_triton,
    "cupy": probe_import("cupy"),
    "pyopencl": probe_import("pyopencl"),
    "vllm": probe_import("vllm"),
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--only", nargs="+", default=None)
    args = ap.parse_args()
    args.out_dir = args.out_dir.resolve()
    dev = torch.device(args.device)
    torch.cuda.set_device(dev)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / "feasibility.json"
    res = json.loads(out_path.read_text()) if out_path.exists() else {}
    res["_env"] = {"torch": torch.__version__, "hip": torch.version.hip, "python": sys.executable,
                   "device": torch.cuda.get_device_name(dev), "arch": torch.cuda.get_device_properties(dev).gcnArchName}
    for name, fn in PROBES.items():
        if args.only and name not in args.only:
            continue
        print(f"[feas] ---- {name}", flush=True)
        t0 = time.perf_counter()
        try:
            r = fn(dev, args.out_dir)
        except BaseException as e:  # noqa: BLE001
            r = {"ok": False, "error": f"{type(e).__name__}: {str(e)[-2000:]}", "traceback": traceback.format_exc()[-4000:]}
        r["wall_s"] = round(time.perf_counter() - t0, 1)
        tag = os.environ.get("PROBE_TAG")
        res[name if not tag else f"{name}@{tag}"] = r
        print(f"[feas] {name}: " + json.dumps({k: v for k, v in r.items() if k != 'traceback'})[:1500], flush=True)
        out_path.write_text(json.dumps(res, indent=2) + "\n")
    print(f"[feas] wrote {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
