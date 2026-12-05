#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Qwen4-35B-A3B NVFP4 + DFlash2 (SM120 极速版) — AutoDL.Art 国内全速安装脚本
# 基于 AutoDL 官方 PyTorch 2.12.1 / Python 3.12 / CUDA 13.0 基础镜像复现
# 核心提速：复用 miniconda3 现有 CUDA 13.0 库 + SGLANG_BUILD_RUST_EXTS=none 跳过 Rust
# ==============================================================================

SGL_DIR="/opt/sglang"
SGLANG_COMMIT="${SGLANG_COMMIT:-337ed09ff390580e4b7c104f7bd5bac600e91bac}"  # SGLang PR #55246
PY="/root/miniconda3/bin/python"
USTC_IDX="https://mirrors.ustc.edu.cn/pypi/simple"
NJU_TORCH_WHL="https://mirrors.nju.edu.cn/pytorch/whl/cu130/torch-2.14.1%2Bcu130-cp312-cp312-manylinux_2_28_x86_64.whl"
NJU_TV_WHL="https://mirrors.nju.edu.cn/pytorch/whl/cu130/torchvision-0.29.1%2Bcu130-cp312-cp312-manylinux_2_28_x86_64.whl"

export CUDA_HOME="/usr/local/cuda"
export PATH="/root/miniconda3/bin:/usr/local/cuda/bin:/root/.local/bin:$PATH"
export SGLANG_BUILD_RUST_EXTS=none
export UV_HTTP_TIMEOUT=180

echo ">>> [1/5] 安装 uv 与基础工具..."
"$PY" -m pip install -q -i "$USTC_IDX" uv fastapi uvicorn httpx openai modelscope huggingface_hub hf_transfer

echo ">>> [2/5] 升级 torch==2.14.1+cu130、torchvision、triton 与 SM120 核心算子..."
uv pip install --python "$PY" --no-deps "$NJU_TORCH_WHL" "$NJU_TV_WHL"
uv pip install --python "$PY" --default-index "$USTC_IDX" --no-deps \
    "triton==3.8.0" "sglang-kernel==0.4.11" "quack-kernels==0.6.5" "humming-kernels==0.1.18" "tilelang==0.1.12"

echo ">>> [3/5] 拉取并安装 SGLang PR #55246 (跳过 Rust)..."
if [ ! -f "$SGL_DIR/python/pyproject.toml" ]; then
    rm -rf "$SGL_DIR" && mkdir -p "$SGL_DIR"
    curl -sL "https://codeload.github.com/yz-wqf/sglang/tar.gz/${SGLANG_COMMIT}" | tar -xz --strip-components=1 -C "$SGL_DIR"
fi
SGLANG_BUILD_RUST_EXTS=none uv pip install --python "$PY" --no-deps --no-build-isolation -e "$SGL_DIR/python"

echo ">>> [4/5] 安装 SGLang + TileLang + FlashInfer 运行时依赖..."
uv pip install --python "$PY" --default-index "$USTC_IDX" \
    "transformers==5.19.0" "tokenizers==0.23.2" "flashinfer-python==0.7.4" "apache-tvm-ffi==0.1.11" \
    "xgrammar==0.2.7" "llguidance>=1.7.6,<2.0.0" tiktoken "compressed-tensors==0.18.0" \
    einops msgspec orjson "pyzmq>=25.1.2" psutil ninja "pillow<13" \
    "prometheus-client>=0.20.0" "protobuf>=6.33.5" pybase64 python-multipart \
    "sentencepiece==0.2.1" setproctitle "soundfile==0.13.1" "timm==1.0.25" \
    uvloop watchfiles xxhash zstandard aiohttp "anthropic>=0.20.0" \
    "blake3>=1.0.0" "blobfile==3.0.0" "cuda-python>=13.0" distro easydict \
    gguf interegular "outlines==0.1.11" partial-json-parser py-spy scipy \
    "numba==0.65.1" datasets "mistral-common>=1.11.5" "openai-harmony==0.0.4" \
    "kernels>=0.14.1,<0.15" "torch-memory-saver>=0.0.9.post1" "nvidia-cutlass-dsl==4.8.0" \
    "grpcio>=1.81.1" "grpcio-health-checking>=1.81.1" "grpcio-reflection>=1.81.1" \
    "z3-solver<4.15.5,>=4.13.0" "ml-dtypes" "torch-c-dlpack-ext" "python-dateutil<3" regex tqdm

echo ">>> [5/5] 清理缓存并运行环境自检..."
rm -rf /root/.cache/pip /root/.cache/uv /tmp/pip-*
"$PY" "$(cd "$(dirname "$0")" && pwd)/smoke_test.py"
