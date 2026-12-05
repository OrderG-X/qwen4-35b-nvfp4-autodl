#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# AutoDL.Art Qwen4-35B-A3B v2 双核全能启动脚本（零下载秒启 + SGLang 543 tok/s 可选）
# 1. 默认自动检测 AutoDL 公共模型软链 -> 启用 Strata v0.2.28 (CUDA 13) + Loop 外挂 (T=2 / T=3 / MTP 网页一键热切)
#    - 0 硬盘占用（38GB 公共模型直读）、开机秒启、65K 上下文、OpenAI + Anthropic 双协议（Claude Code 直连）
# 2. 设置 QWEN4_ENGINE=sglang -> 启用 SGLang PR #55246 + SM120 NVFP4 + DFlash2（RTX 5090 实测 543.1 tok/s）
# 3. 无论哪种模式，先起 6006 网页聊天 + API 网关（加载/切换期间实时显示日志，永不 502）
# ==============================================================================

APP_DIR="$(cd "$(dirname "$0")" && pwd)"
PY="/root/miniconda3/bin/python"
STRATA_ROOT="/opt/strata"
STRATA_ENGINE_DIR="$STRATA_ROOT/engine/strata-q4-lite"
STRATA_MODEL_DIR="/opt/qwen4-app/strata-model"
STRATA_TOK_DIR="/opt/qwen4-app/strata-tok/tokenizer"
LOOP_ADAPTER="/opt/qwen4-app/loop-adapter/Qwen4-35B-A3B-Loop.safetensors"
LOG_DIR="/tmp/qwen4-logs"
mkdir -p "$LOG_DIR"

export QWEN4_API_KEY="${QWEN4_API_KEY:-}"
export QWEN4_BACKEND_LOG="$LOG_DIR/backend.log"
export QWEN4_SGLANG_LOG="$QWEN4_BACKEND_LOG"
export QWEN4_BACKEND_PID_FILE="/tmp/qwen4_backend.pid"
export QWEN4_MODE_STATE_FILE="/tmp/qwen4_strata_mode.txt"
export QWEN4_CTX_STATE_FILE="/tmp/qwen4_strata_ctx.txt"
export CUDA_HOME="/usr/local/cuda"
export PATH="/root/miniconda3/bin:/usr/local/cuda/bin:$PATH"
# 预编译 SM120 JIT 缓存路径（SGLang 模式跳过 10 分钟编译）
export SGLANG_JIT_CACHE_DIR="${SGLANG_JIT_CACHE_DIR:-/opt/qwen4-app/jit_cache/sglang}"
export FLASHINFER_WORKSPACE_BASE="${FLASHINFER_WORKSPACE_BASE:-/opt/qwen4-app/jit_cache/flashinfer}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/opt/qwen4-app/jit_cache/triton}"
mkdir -p "$SGLANG_JIT_CACHE_DIR" "$FLASHINFER_WORKSPACE_BASE" "$TRITON_CACHE_DIR"

# 自动决定默认引擎：公共模型 .strata 存在时默认走 Strata 零下载双核模式
if [ -z "${QWEN4_ENGINE:-}" ]; then
    if [ -r "$STRATA_MODEL_DIR/Qwen4-35B-A3B-Ultra.strata" ] && [ -x "$STRATA_ENGINE_DIR/strata-q4-lite" ]; then
        QWEN4_ENGINE="strata"
    else
        QWEN4_ENGINE="sglang"
    fi
fi
export QWEN4_ENGINE
export QWEN4_STRATA_MODE="${QWEN4_STRATA_MODE:-loop_t2}"

if [ "$QWEN4_ENGINE" = "strata" ]; then
    export QWEN4_SERVED_NAME="${QWEN4_SERVED_NAME:-Qwen4-35B-A3B-Ultra}"
else
    export QWEN4_SERVED_NAME="${QWEN4_SERVED_NAME:-Qwen4-35B-A3B-NVFP4}"
fi

# 安全清理旧进程（仅按 PID 文件及其直接子进程，绝不用 pkill/killall）
stop_pidfile() {
    local pf="$1"
    if [ -f "$pf" ]; then
        local pid
        pid=$(cat "$pf" 2>/dev/null || true)
        if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
            local kids
            kids=$(ps --ppid "$pid" -o pid= 2>/dev/null || true)
            for k in $kids; do
                kill "$k" 2>/dev/null || true
            done
            kill "$pid" 2>/dev/null || true
            sleep 1
            for k in $kids; do
                kill -0 "$k" 2>/dev/null && kill -9 "$k" 2>/dev/null || true
            done
            kill -0 "$pid" 2>/dev/null && kill -9 "$pid" 2>/dev/null || true
        fi
        rm -f "$pf"
    fi
}
stop_pidfile /tmp/qwen4_gateway.pid
stop_pidfile /tmp/qwen4_backend.pid
stop_pidfile /tmp/qwen4_sglang.pid

GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1 | xargs)
VRAM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n1 | xargs)
HOST_RAM_GB=$(free -g | awk '/^Mem:/ {print $2}')
echo ">>> 检测到硬件: $GPU_NAME | 显存=${VRAM_MB}MiB | 内存=${HOST_RAM_GB}GB | 引擎=$QWEN4_ENGINE"

# 1. 生成 Strata 3 份预设配置（支持 6006 网页一键热切模式与 256K/1M 上下文）
if [ "$QWEN4_ENGINE" = "strata" ]; then
    MAX_CTX="${QWEN4_MAX_CTX:-262144}"
    export QWEN4_MAX_CTX="$MAX_CTX"
    echo "$MAX_CTX" > "$QWEN4_CTX_STATE_FILE"
    cat > /opt/qwen4-app/strata-loop-t2.json << EOF
{
  "arch": "qwen4exp_q4_lite",
  "backend": "cuda",
  "exe": "$STRATA_ENGINE_DIR/strata-q4-lite",
  "cwd": "$STRATA_ENGINE_DIR",
  "tokenizer": "$STRATA_TOK_DIR",
  "chat_template": "$STRATA_TOK_DIR/chat_template.jinja",
  "model_name": "Qwen4-35B-A3B-Ultra",
  "qwen4_loop": "$LOOP_ADAPTER",
  "loop_direct_t1": true,
  "args": [
    "--model", "$STRATA_MODEL_DIR/Qwen4-35B-A3B-Ultra.strata",
    "--ple-gguf", "$STRATA_MODEL_DIR/Qwen4-35B-A3B-PLE-Q4.gguf",
    "--loop-adapter", "$LOOP_ADAPTER",
    "--loop-passes", "2",
    "--max-ctx", "$MAX_CTX",
    "--kv", "int8"
  ]
}
EOF
    cat > /opt/qwen4-app/strata-loop-t3.json << EOF
{
  "arch": "qwen4exp_q4_lite",
  "backend": "cuda",
  "exe": "$STRATA_ENGINE_DIR/strata-q4-lite",
  "cwd": "$STRATA_ENGINE_DIR",
  "tokenizer": "$STRATA_TOK_DIR",
  "chat_template": "$STRATA_TOK_DIR/chat_template.jinja",
  "model_name": "Qwen4-35B-A3B-Ultra",
  "qwen4_loop": "$LOOP_ADAPTER",
  "loop_direct_t1": true,
  "args": [
    "--model", "$STRATA_MODEL_DIR/Qwen4-35B-A3B-Ultra.strata",
    "--ple-gguf", "$STRATA_MODEL_DIR/Qwen4-35B-A3B-PLE-Q4.gguf",
    "--loop-adapter", "$LOOP_ADAPTER",
    "--loop-passes", "3",
    "--max-ctx", "$MAX_CTX",
    "--kv", "int8"
  ]
}
EOF
    cat > /opt/qwen4-app/strata-mtp.json << EOF
{
  "arch": "qwen4exp_q4_lite",
  "backend": "cuda",
  "exe": "$STRATA_ENGINE_DIR/strata-q4-lite",
  "cwd": "$STRATA_ENGINE_DIR",
  "tokenizer": "$STRATA_TOK_DIR",
  "chat_template": "$STRATA_TOK_DIR/chat_template.jinja",
  "model_name": "Qwen4-35B-A3B-Ultra",
  "args": [
    "--model", "$STRATA_MODEL_DIR/Qwen4-35B-A3B-Ultra.strata",
    "--ple-gguf", "$STRATA_MODEL_DIR/Qwen4-35B-A3B-PLE-Q4.gguf",
    "--mtp", "$STRATA_MODEL_DIR/Qwen4-35B-A3B-MTP.strata",
    "--spec", "2",
    "--max-ctx", "$MAX_CTX",
    "--kv", "int8"
  ]
}
EOF
    echo "$QWEN4_STRATA_MODE" > "$QWEN4_MODE_STATE_FILE"
fi

# 2. 立即启动 6006 全能工作室网关（聊天 UI + OpenAI/Anthropic 双协议代理）
nohup "$PY" "$APP_DIR/server_6006.py" > "$LOG_DIR/gateway.log" 2>&1 &
echo $! > /tmp/qwen4_gateway.pid
echo ">>> [1/2] 6006 聊天 & 双协议 API 网关已启动 (PID=$(cat /tmp/qwen4_gateway.pid))"

# 3. 拉起推理后端 (127.0.0.1:30000)
if [ "$QWEN4_ENGINE" = "strata" ]; then
    case "$QWEN4_STRATA_MODE" in
        mtp)     CFG="/opt/qwen4-app/strata-mtp.json"; EXTRA_SRV=() ;;
        loop_t3) CFG="/opt/qwen4-app/strata-loop-t3.json"; EXTRA_SRV=(--loop-direct-t1) ;;
        *)       CFG="/opt/qwen4-app/strata-loop-t2.json"; EXTRA_SRV=(--loop-direct-t1); QWEN4_STRATA_MODE="loop_t2" ;;
    esac
    echo "$QWEN4_STRATA_MODE" > "$QWEN4_MODE_STATE_FILE"
    API_ARGS=()
    [ -n "$QWEN4_API_KEY" ] && API_ARGS+=(--api-key "$QWEN4_API_KEY")

    (
        cd "$STRATA_ROOT"
        export LD_LIBRARY_PATH="$STRATA_ENGINE_DIR:${LD_LIBRARY_PATH:-}"
        export PYTHONPATH="$STRATA_ROOT"
        exec "$STRATA_ROOT/python/bin/python" -m serve.server \
            --engine strata \
            --config "$CFG" \
            --host 127.0.0.1 \
            --port 30000 \
            "${EXTRA_SRV[@]}" \
            "${API_ARGS[@]}"
    ) > "$QWEN4_BACKEND_LOG" 2>&1 &
    echo $! > "$QWEN4_BACKEND_PID_FILE"
    echo ">>> [2/2] Strata 零下载双核引擎启动中 (模式=$QWEN4_STRATA_MODE, PID=$(cat "$QWEN4_BACKEND_PID_FILE"))"
    echo ">>> 请直接点 AutoDL「自定义服务 / WebUI-6006」体验 Loop 外挂 / MTP 飙速 / OpenAI & Anthropic 双协议！"
    exit 0
fi

# ======================== SGLang 543 tok/s 极速模式 ========================
EXTRA_ARGS=()
if [ "$VRAM_MB" -ge 80000 ]; then
    echo ">>> 模式: SGLang 旗舰大显存满血模式 (PRO 6000 / 96GB)"
    EXTRA_ARGS+=(
        --no-ple-offload-embedding
        --mem-fraction-static 0.85
        --chunked-prefill-size 8192
        --context-length 131072
    )
else
    echo ">>> 模式: SGLang RTX 5090 32GB 极速模式 (NVFP4 + PLE 内存卸载 + DFlash2)"
    EXTRA_ARGS+=(
        --ple-offload-embedding
        --mem-fraction-static 0.90
        --max-total-tokens 32768
        --disable-prefill-cuda-graph
        --cuda-graph-max-bs-decode 16
    )
fi

API_ARGS=()
[ -n "$QWEN4_API_KEY" ] && API_ARGS+=(--api-key "$QWEN4_API_KEY")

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

nohup bash -c '
set -euo pipefail
APP_DIR="$1"; PY="$2"; MODEL_PATH="$3"; DRAFT_PATH="$4"; NEED_DOWNLOAD="$5"
shift 5
if [ "$NEED_DOWNLOAD" = "1" ]; then
    echo ">>> 未检测到本地 45GB NVFP4 权重，正在自动从魔搭 ModelScope 拉取..."
    bash "$APP_DIR/download_models.sh"
fi
echo ">>> 正在启动 SGLang SM120 + NVFP4 + DFlash2 推理后端..."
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
    > "$QWEN4_BACKEND_LOG" 2>&1 &

echo $! > "$QWEN4_BACKEND_PID_FILE"
echo ">>> [2/2] SGLang 543 tok/s 后端启动中 (PID=$(cat "$QWEN4_BACKEND_PID_FILE"))"
