#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# AutoDL.Art 一键启动主脚本 — 自动识别 RTX 5090 (32GB) vs PRO 6000 (96GB)
# 1. 先起 6006 网页聊天 + API 网关（下载/加载期间实时显示进度，永不 502）
# 2. 若本地无权重且未挂公共模型软链，自动从魔搭 ModelScope 国内直连拉取
# 3. 按显存自动选最佳 SGLang SM120 + NVFP4 + DFlash2 配方启动后端 (127.0.0.1:30000)
# ==============================================================================

APP_DIR="$(cd "$(dirname "$0")" && pwd)"
PY="/root/miniconda3/bin/python"
LOG_DIR="/tmp/qwen4-logs"
mkdir -p "$LOG_DIR"

export QWEN4_SERVED_NAME="${QWEN4_SERVED_NAME:-Qwen4-35B-A3B-NVFP4}"
export QWEN4_API_KEY="${QWEN4_API_KEY:-}"
export QWEN4_SGLANG_LOG="$LOG_DIR/sglang.log"
export CUDA_HOME="/usr/local/cuda"
export PATH="/root/miniconda3/bin:/usr/local/cuda/bin:$PATH"
# 固定指向预编译好的 SM120 内核缓存，开机跳过 10 分钟编译
export SGLANG_JIT_CACHE_DIR="${SGLANG_JIT_CACHE_DIR:-/opt/qwen4-app/jit_cache/sglang}"
export FLASHINFER_WORKSPACE_BASE="${FLASHINFER_WORKSPACE_BASE:-/opt/qwen4-app/jit_cache/flashinfer}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/opt/qwen4-app/jit_cache/triton}"
mkdir -p "$SGLANG_JIT_CACHE_DIR" "$FLASHINFER_WORKSPACE_BASE" "$TRITON_CACHE_DIR"

# 安全清理旧进程（仅按 PID 文件）
for pf in /tmp/qwen4_gateway.pid /tmp/qwen4_sglang.pid; do
    if [ -f "$pf" ]; then
        OLD_PID=$(cat "$pf" 2>/dev/null || true)
        if [ -n "$OLD_PID" ] && kill -0 "$OLD_PID" 2>/dev/null; then
            kill "$OLD_PID" 2>/dev/null || true
            sleep 1
        fi
        rm -f "$pf"
    fi
done

# 1. 立即启动 6006 双用网关（网页聊天 UI + /v1 OpenAI API 透明代理）
nohup "$PY" "$APP_DIR/server_6006.py" > "$LOG_DIR/gateway.log" 2>&1 &
echo $! > /tmp/qwen4_gateway.pid
echo ">>> [1/2] 6006 聊天 & API 网关已启动 (PID=$(cat /tmp/qwen4_gateway.pid))"

# 2. 自动检测显卡显存与架构，切换最猛配方
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1 | xargs)
VRAM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n1 | xargs)
HOST_RAM_GB=$(free -g | awk '/^Mem:/ {print $2}')

echo ">>> [2/2] 检测到硬件: $GPU_NAME | 显存=${VRAM_MB}MiB | 内存=${HOST_RAM_GB}GB"

EXTRA_ARGS=()
if [ "$VRAM_MB" -ge 80000 ]; then
    echo ">>> 模式: 旗舰大显存满血模式 (PRO 6000 / 96GB)"
    EXTRA_ARGS+=(
        --no-ple-offload-embedding
        --mem-fraction-static 0.85
        --chunked-prefill-size 8192
        --context-length 131072
    )
else
    echo ">>> 模式: RTX 5090 32GB 极速模式 (NVFP4 GPU + PLE 内存卸载 + DFlash2)"
    if [ "$HOST_RAM_GB" -lt 36 ]; then
        echo "⚠️ 警告：当前宿主机内存仅 ${HOST_RAM_GB}GB，建议 ≥ 48GB 以保证 PLE 卸载流畅！"
    fi
    EXTRA_ARGS+=(
        --ple-offload-embedding
        --mem-fraction-static 0.90
        --max-total-tokens 32768
        --disable-prefill-cuda-graph
        --cuda-graph-max-bs-decode 16
    )
fi

API_ARGS=()
if [ -n "$QWEN4_API_KEY" ]; then
    API_ARGS+=(--api-key "$QWEN4_API_KEY")
fi

# 定位权重路径（优先公共模型软链 /opt/qwen4-app/models，其次数据盘 /root/autodl-tmp/models）
NEED_DOWNLOAD=0
if [ -f "/opt/qwen4-app/models/Qwen4-35B-A3B-NVFP4/config.json" ] && [ -f "/opt/qwen4-app/models/Qwen4-35B-A3B-Dflash2/config.json" ]; then
    MODEL_PATH="/opt/qwen4-app/models/Qwen4-35B-A3B-NVFP4"
    DRAFT_PATH="/opt/qwen4-app/models/Qwen4-35B-A3B-Dflash2"
elif [ -f "/root/autodl-tmp/models/Qwen4-35B-A3B-NVFP4/model-00011-of-00011.safetensors" ] && [ -f "/root/autodl-tmp/models/Qwen4-35B-A3B-Dflash2/model.safetensors" ]; then
    MODEL_PATH="/root/autodl-tmp/models/Qwen4-35B-A3B-NVFP4"
    DRAFT_PATH="/root/autodl-tmp/models/Qwen4-35B-A3B-Dflash2"
else
    MODEL_PATH="/root/autodl-tmp/models/Qwen4-35B-A3B-NVFP4"
    DRAFT_PATH="/root/autodl-tmp/models/Qwen4-35B-A3B-Dflash2"
    NEED_DOWNLOAD=1
fi

# 3. 后台启动（若缺权重先自动魔搭下载，再无缝拉起 SGLang，全程实时日志可在 6006 网页查看）
nohup bash -c '
set -euo pipefail
APP_DIR="$1"; PY="$2"; MODEL_PATH="$3"; DRAFT_PATH="$4"; NEED_DOWNLOAD="$5"
shift 5
if [ "$NEED_DOWNLOAD" = "1" ]; then
    echo ">>> 首次启动未检测到本地 45GB 权重，正在自动从魔搭 ModelScope 拉取..."
    bash "$APP_DIR/download_models.sh"
fi
echo ">>> 权重已就绪，正在启动 SGLang SM120 + NVFP4 + DFlash2 推理后端..."
exec "$PY" -m sglang.launch_server \
    --model-path "$MODEL_PATH" \
    --served-model-name "$QWEN4_SERVED_NAME" \
    --trust-remote-code \
    --tp 1 \
    --host 127.0.0.1 \
    --port 30000 \
    --qsa-indexer-dtype fp8_e4m3 \
    --linear-attn-prefill-backend flashinfer \
    --linear-attn-decode-backend flashinfer \
    --mamba-ssm-dtype bfloat16 \
    --reasoning-parser qwen4 \
    --tool-call-parser qwen4 \
    --speculative-algorithm DFLASH \
    --speculative-draft-model-path "$DRAFT_PATH" \
    --speculative-dflash-block-size 8 \
    --speculative-draft-kv-cache-dtype bf16 \
    --speculative-use-block-verification \
    "$@"
' _ "$APP_DIR" "$PY" "$MODEL_PATH" "$DRAFT_PATH" "$NEED_DOWNLOAD" "${EXTRA_ARGS[@]}" "${API_ARGS[@]}" \
    > "$QWEN4_SGLANG_LOG" 2>&1 &

echo $! > /tmp/qwen4_sglang.pid
echo ">>> SGLang 后端启动中 (PID=$(cat /tmp/qwen4_sglang.pid))，日志: $QWEN4_SGLANG_LOG"
echo ">>> 请直接点 AutoDL「自定义服务 / WebUI-6006」查看进度、网页聊天或复制 API 地址！"
