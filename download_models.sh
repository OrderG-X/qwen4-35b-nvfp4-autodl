#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# 极速下载 Qwen4-35B-A3B-NVFP4 (44GB) + DFlash2 (0.75GB)（国内魔搭 ModelScope 直连）
# ==============================================================================

MODEL_ROOT="${MODEL_ROOT:-/root/autodl-tmp/models}"
TARGET_DIR="$MODEL_ROOT/Qwen4-35B-A3B-NVFP4"
DRAFT_DIR="$MODEL_ROOT/Qwen4-35B-A3B-Dflash2"
PY="${PY:-/root/miniconda3/bin/python}"

mkdir -p "$MODEL_ROOT"

if [ -f "$TARGET_DIR/model-00011-of-00011.safetensors" ] && [ -f "$DRAFT_DIR/model.safetensors" ]; then
    echo "✅ 检测到本地权重已完整存在，跳过下载：$MODEL_ROOT"
    du -sh "$TARGET_DIR" "$DRAFT_DIR"
    exit 0
fi

AVAIL_GB=$(df -BG "$MODEL_ROOT" | awk 'NR==2 {gsub("G","",$4); print $4}')
echo ">>> 目录 $MODEL_ROOT 可用空间: ${AVAIL_GB} GB"
if [ "$AVAIL_GB" -lt 48 ] && [ ! -f "$TARGET_DIR/model-00011-of-00011.safetensors" ]; then
    echo "⚠️  可用空间不足 48GB（当前 ${AVAIL_GB}GB）！请先在 AutoDL 控制台将系统盘/数据盘扩容至 60GB 以上（或挂载公共模型软链到 /opt/qwen4-app/models/）。"
    exit 1
fi

"$PY" - "$TARGET_DIR" "$DRAFT_DIR" <<'PYEOF'
import sys, time
from modelscope.hub.snapshot_download import snapshot_download

jobs = [
    ("RadixArk/Qwen4-35B-A3B-NVFP4", sys.argv[1]),
    ("RadixArk/Qwen4-35B-A3B-Dflash2", sys.argv[2]),
]
for repo, dst in jobs:
    t0 = time.time()
    print(f"⬇️ 正在从魔搭 ModelScope 拉取 {repo} -> {dst} ...", flush=True)
    snapshot_download(model_id=repo, local_dir=dst, max_workers=4)
    print(f"✅ 完成 {repo} ({time.time() - t0:.1f}s)", flush=True)
PYEOF

echo "✅ 全部权重就绪："
du -sh "$TARGET_DIR" "$DRAFT_DIR"
