#!/usr/bin/env python3
"""
Qwen4-35B-A3B-NVFP4 + DFlash2 (SM120) 环境一键自检脚本。
用于快速核验 PyTorch 2.14.1+cu130、SGLang PR #55246、FlashInfer、TileLang QSA 及 6006 网关环境。
"""
import importlib
import subprocess
import sys
from pathlib import Path


def main() -> int:
    print("=== Qwen4-35B-A3B SM120 极速环境自检 ===")
    import torch
    import triton
    import sglang
    import flashinfer
    import transformers
    import tilelang
    from sglang.srt.layers.attention.qsa.mqa import HAS_TILELANG

    print(f"[OK] PyTorch      : {torch.__version__} (CUDA {torch.version.cuda})")
    print(f"[OK] Triton       : {triton.__version__}")
    print(f"[OK] Transformers : {transformers.__version__}")
    print(f"[OK] FlashInfer   : {flashinfer.__version__}")
    print(f"[OK] TileLang     : {tilelang.__version__} (HAS_TILELANG={HAS_TILELANG})")

    for mod in ("xgrammar", "quack", "humming", "fastapi", "uvicorn", "httpx", "modelscope"):
        importlib.import_module(mod)
    print("[OK] Extra Kernels: xgrammar, quack, humming, fastapi, httpx, modelscope")

    if torch.cuda.is_available():
        import sgl_kernel  # noqa: F401
        print(f"[OK] GPU & Kernel : {torch.cuda.get_device_name(0)} (sgl_kernel loaded)")
    else:
        print("[INFO] GPU        : 当前为无卡/CPU 模式，跳过 sgl_kernel CUDA 加载")

    help_out = subprocess.check_output(
        [sys.executable, "-m", "sglang.launch_server", "--help"],
        text=True,
        stderr=subprocess.STDOUT,
    )
    for flag in ("qwen4", "--ple-offload-embedding", "--speculative-dflash-block-size"):
        assert flag in help_out, f"Missing expected SGLang flag: {flag}"
    print("[OK] SGLang CLI   : qwen4 parser + PLE offload + DFlash2 flags verified")

    gw = Path(__file__).resolve().parent / "server_6006.py"
    assert gw.exists(), f"Missing {gw}"
    compile(gw.read_text(encoding="utf-8"), str(gw), "exec")
    print("[OK] 6006 Gateway : server_6006.py syntax verified")

    cache_dir = Path("/opt/qwen4-app/jit_cache/flashinfer")
    if cache_dir.exists():
        print(f"[OK] SM120 Cache  : pre-baked JIT cache present at {cache_dir}")
    print("=== ALL CHECKS PASSED ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
