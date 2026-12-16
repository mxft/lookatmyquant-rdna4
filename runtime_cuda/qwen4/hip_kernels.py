"""JIT loader and Python wrappers for native Wave32 AMD RDNA 4 (gfx1201) HIP kernels.

Kernel sources live as modular C++/HIP headers under `runtime_cuda/qwen4/hip/`:
  - `common.cuh`      : Wave32 primitives, NT 128-bit loads, BF16/FP8 helpers
  - `dense_gemv.cuh`  : INT8/LM6/LM5/LM8 dense GEMV, lm_head scatter, BF16->FP32 FWHT
  - `moe_trellis.cuh` : 8-slab periodic trellis MoE GEMV + dedup, SwiGLU-FWHT512, router top-8, batch dequant
  - `gdn.cuh`         : GatedDeltaNet single-token decode, register-resident verify, prefill prep
  - `attention.cuh`   : Q4/Q8 KV writers, dense FlashDecoding, QSA WMMA sparse attention & group scorers
  - `norms_hc.cuh`    : RMSNorm and HyperConnection mix/combine kernels
  - `fp8_prefill.cuh` : Rowwise FP8 quantizers and cached hipBLASLt strided-batched FP8 GEMM
"""
from __future__ import annotations

import hashlib
import importlib.util
import os
from pathlib import Path

import torch

_HIP_DIR = Path(__file__).resolve().parent / "hip"
_HIP_SOURCES = (
    "common.cuh",
    "dense_gemv.cuh",
    "moe_trellis.cuh",
    "gdn.cuh",
    "attention.cuh",
    "norms_hc.cuh",
    "fp8_prefill.cuh",
    "qwen4_hip_ext.hip",
)

_MOD = None
_TRIED = False


def _source_digest(flags: list[str]) -> str:
    h = hashlib.sha256()
    for name in _HIP_SOURCES:
        h.update(name.encode("utf-8"))
        h.update((_HIP_DIR / name).read_bytes())
    h.update(" ".join(flags).encode("utf-8"))
    return h.hexdigest()


def get_hip_qwen4():
    global _MOD, _TRIED
    if _TRIED:
        return _MOD
    _TRIED = True
    if not getattr(torch.version, "hip", None) or os.environ.get("LAMQ_DISABLE_HIP_KERNELS") == "1":
        return None
    try:
        from torch.utils.cpp_extension import _get_build_directory, load

        ext_name = "lamq_hip_qwen4_v2"
        is_gfx12 = (
            "gfx12" in getattr(torch.cuda.get_device_properties(0), "gcnArchName", "")
            or "gfx12" in os.environ.get("PYTORCH_ROCM_ARCH", "")
        )
        cflags = ["-O3", "-ffast-math", "-DLAMQ_HIP_GFX12=1"] if is_gfx12 else ["-O3", "-ffast-math"]
        ldflags = ["-lhipblaslt"] if is_gfx12 else []
        build_dir = Path(_get_build_directory(ext_name, verbose=False))
        so_path = build_dir / f"{ext_name}.so"
        stamp_path = build_dir / ".src_sha256"
        digest = _source_digest(cflags + ldflags)
        if so_path.is_file() and stamp_path.is_file() and stamp_path.read_text().strip() == digest:
            spec = importlib.util.spec_from_file_location(ext_name, str(so_path))
            if spec is not None and spec.loader is not None:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                _MOD = mod
                return _MOD

        # Stage sources under build_dir so PyTorch ROCm hipify never creates a runtime_hip/ mirror in the repo.
        stage_dir = build_dir / "src"
        stage_dir.mkdir(parents=True, exist_ok=True)
        for name in _HIP_SOURCES:
            (stage_dir / name).write_bytes((_HIP_DIR / name).read_bytes())

        _MOD = load(
            name=ext_name,
            sources=[str(stage_dir / "qwen4_hip_ext.hip")],
            build_directory=str(build_dir),
            extra_include_paths=[str(stage_dir)],
            extra_cuda_cflags=cflags,
            extra_ldflags=ldflags,
            is_python_module=True,
            verbose=False,
        )
        try:
            stamp_path.write_text(digest)
        except OSError:
            pass
    except Exception as exc:
        print(f"[hip_kernels] unavailable ({exc!r}), falling back to Triton", flush=True)
        _MOD = None
    return _MOD


def hip_int8_row_gemv(
    x: torch.Tensor, w_i8: torch.Tensor, scale: torch.Tensor,
    *, silu_m: int = 0, inv_c: float = 1.0,
) -> torch.Tensor | None:
    mod = get_hip_qwen4()
    if mod is None or not x.is_cuda or x.dtype != torch.bfloat16:
        return None
    orig = x.shape[:-1]
    n = int(x.shape[-1])
    x2 = x.reshape(-1, n)
    t = int(x2.shape[0])
    if t < 1 or t > 6 or (n % 8) != 0 or (n >= 512 and (n % 16) != 0):
        return None
    y = mod.launch_int8_gemv(x2.contiguous(), w_i8, scale, int(silu_m), float(inv_c))
    return y.reshape(*orig, int(w_i8.shape[0]))


def hip_int8_row_gemv_swiglu(x: torch.Tensor, w_i8: torch.Tensor, scale: torch.Tensor) -> torch.Tensor | None:
    mod = get_hip_qwen4()
    if mod is None or not x.is_cuda or x.dtype != torch.bfloat16:
        return None
    orig = x.shape[:-1]
    n = int(x.shape[-1])
    x2 = x.reshape(-1, n)
    t = int(x2.shape[0])
    if t < 1 or t > 6 or (n % 16) != 0:
        return None
    if t > 1 and (n < 2048 or (n % 2048) != 0):
        return None
    if t == 1 and (n < 512 or n > 4096):
        return None
    y = mod.launch_int8_gemv_swiglu(x2.contiguous(), w_i8, scale)
    return y.reshape(*orig, int(w_i8.shape[0]) // 2)
