#!/usr/bin/env python3
"""
Qwen4-35B-A3B-NVFP4 + DFlash2 (SM120) 环境一键自检脚本。
用于快速核验 PyTorch 2.14.1+cu130、SGLang PR #55246、FlashInfer、TileLang QSA 及 6006 网关环境。
"""
import importlib.metadata as meta
from pathlib import Path


def main() -> int:
    print("=== Qwen4-35B-A3B SM120 极速环境自检 ===")
    required = [
        "torch",
        "torchvision",
        "triton",
        "sglang",
        "sglang-kernel",
        "flashinfer-python",
        "tilelang",
        "transformers",
        "xgrammar",
        "quack-kernels",
        "humming-kernels",
        "fastapi",
        "uvicorn",
        "httpx",
        "modelscope",
    ]
    for pkg in required:
        ver = meta.version(pkg)
        print(f"[OK] {pkg:20s}: {ver}")

    qwen4_model_py = Path("/opt/sglang/python/sglang/srt/models/qwen4_exp.py")
    assert qwen4_model_py.exists(), f"Missing {qwen4_model_py}"
    qwen4_src = qwen4_model_py.read_text(encoding="utf-8", errors="ignore")
    assert "ple_offload" in qwen4_src, "Missing Qwen4 PLE offload support"
    server_args_py = Path("/opt/sglang/python/sglang/srt/server_args.py")
    assert server_args_py.exists(), f"Missing {server_args_py}"
    assert "dflash" in server_args_py.read_text(encoding="utf-8", errors="ignore").lower(), "Missing DFlash2 support"
    print("[OK] SGLang PR #55246    : Qwen4Exp model + PLE offload + DFlash2 verified")

    gw = Path(__file__).resolve().parent / "server_6006.py"
    assert gw.exists(), f"Missing {gw}"
    compile(gw.read_text(encoding="utf-8"), str(gw), "exec")
    print("[OK] 6006 Gateway        : server_6006.py syntax verified")

    cache_dir = Path("/opt/qwen4-app/jit_cache/flashinfer")
    if cache_dir.exists():
        print(f"[OK] SM120 JIT Cache     : pre-baked cache present at {cache_dir}")

    import torch

    if torch.cuda.is_available():
        import sgl_kernel  # noqa: F401
        import tilelang  # noqa: F401
        from sglang.srt.layers.attention.qsa.mqa import HAS_TILELANG

        print(f"[OK] GPU & Kernels       : {torch.cuda.get_device_name(0)} (sgl_kernel + HAS_TILELANG={HAS_TILELANG})")
    else:
        print("[INFO] GPU               : 当前为无卡/CPU 模式，跳过 CUDA 设备加载")

    print("=== ALL CHECKS PASSED ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
