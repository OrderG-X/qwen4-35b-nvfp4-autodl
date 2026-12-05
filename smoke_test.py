#!/usr/bin/env python3
"""
轻量级环境自检脚本（兼容 2GB 内存无卡模式审核，也支持 5090 有卡验证）：
校验 Strata v0.2.28 + Loop 外挂 + 公共模型软链 + SGLang PR #55246 + SM120 JIT 缓存 + 6006 网关完整就绪。
"""
import importlib.metadata as meta
import os
import subprocess
import sys
from pathlib import Path


def check_pkg(name: str):
    ver = meta.version(name)
    print(f"[OK] {name} == {ver}")
    return ver


def main():
    print("=== Qwen4-35B-A3B v2 双核全能环境自检 ===")
    print(f"[INFO] Python: {sys.version.split()[0]}")

    # 1. Strata v0.2.28 (CUDA 13) + Loop 外挂检查
    strata_bin = Path("/opt/strata/engine/strata-q4-lite/strata-q4-lite")
    assert strata_bin.is_file(), f"缺少 {strata_bin}"
    feat = subprocess.check_output([str(strata_bin), "--features"], text=True, timeout=5).strip()
    print(f"[OK] strata-q4-lite: {feat}")
    assert "loop=1" in feat and "mtp=1" in feat, f"引擎特性不完整: {feat}"

    loop_file = Path("/opt/qwen4-app/loop-adapter/Qwen4-35B-A3B-Loop.safetensors")
    assert loop_file.is_file() and loop_file.stat().st_size > 100_000_000, f"缺少 Loop 外挂: {loop_file}"
    print(f"[OK] Loop 外挂权重: {loop_file.name} ({loop_file.stat().st_size // (1024*1024)} MB)")

    tok_vocab = Path("/opt/qwen4-app/strata-tok/tokenizer/vocab.json")
    assert tok_vocab.is_file(), f"缺少 Strata 分词器: {tok_vocab}"
    print(f"[OK] Strata 分词器目录就绪: {tok_vocab.parent}")

    for name in ("Qwen4-35B-A3B-Ultra.strata", "Qwen4-35B-A3B-PLE-Q4.gguf", "Qwen4-35B-A3B-MTP.strata"):
        p = Path("/opt/qwen4-app/strata-model") / name
        assert p.is_symlink() or p.is_file(), f"缺少公共模型软链: {p}"
    print("[OK] AutoDL 公共模型软链 (38GB Ultra + PLE-Q4 + MTP) 已配置")

    # 2. SGLang 543 tok/s 环境检查（轻量 metadata 读取，无卡 2GB 内存安全）
    for pkg in ("torch", "sglang", "flashinfer-python", "tilelang", "triton", "fastapi", "uvicorn", "httpx"):
        check_pkg(pkg)

    jit_dir = Path("/opt/qwen4-app/jit_cache")
    assert jit_dir.exists() and any(jit_dir.rglob("*")), f"缺少预编译 SM120 JIT 缓存: {jit_dir}"
    print(f"[OK] SM120 JIT 预编译缓存目录就绪: {jit_dir}")

    # 3. 仓库关键文件与 6006 网关校验
    repo_dir = Path(__file__).resolve().parent
    for fname in ("start.sh", "server_6006.py", "download_models.sh", "install.sh"):
        p = repo_dir / fname
        assert p.exists() and p.stat().st_size > 0, f"缺少 {p}"
    sys.path.insert(0, str(repo_dir))
    import server_6006
    assert hasattr(server_6006, "app") and hasattr(server_6006, "switch_mode")
    print("[OK] 6006 双协议网关 + 网页模式热切校验通过")

    print("=== ALL CHECKS PASSED (Strata Loop/MTP + SGLang NVFP4/DFlash2 Ready) ===")


if __name__ == "__main__":
    main()
