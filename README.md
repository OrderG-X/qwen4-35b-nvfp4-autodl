# ⚡ Qwen4-35B-A3B 满血双核推理镜像（v3：零下载秒启 + 256K/1M 上下文 + Loop 外挂 + MTP 260 tok/s + SGLang 543 tok/s）

面向 **RTX 5090 (32GB)** 与 **RTX PRO 6000 (96GB)** Blackwell (SM120) 架构打造的 **Qwen4-35B-A3B** 开箱即用双核全能工作室镜像。
- **默认零下载模式（Strata v0.2.28 CUDA 13 + AutoDL 公共模型）**：38GB `Ultra.strata` + `PLE-Q4` + `MTP` 直接软链读取，**0 硬盘占用、默认 30GB 免费盘（￥0.10/天）开机 12~60 秒即用**，默认 **256K 上下文（网页 18 秒一键切 1M 百万上下文）**、原生支持 **OpenAI + Anthropic `/v1/messages`（Claude Code 直连）**，以及网页一键热切 **Loop 循环外挂（T=1/T=2/T=3）** 与 **MTP 投机飙速（259.8 tok/s）**！
- **旗舰极限速度模式（SGLang PR `#55246` + NVFP4 + DFlash2）**：保留完整 SM120 融合内核与 118MB 预编译 JIT 缓存，按需拉取 NVFP4 权重即可飙出 **543.1 tok/s**！

![RTX 5090 32GB 公网 WebUI-6006 Loop + 256K/1M 工作室实测](assets/webui-v2-loop.png)

## 🚀 RTX 5090 32GB 真机实测数据（2026-12-06）

### 1. 默认零下载双核模式（Strata v0.2.28 CUDA 13 · 38GB 公共模型 0 占盘 · 256K / 1M 上下文）

| 测试模式 | 实测速度 | Prefill / 首字 | 显存占用 | 特色说明 |
| :--- | :---: | :---: | :---: | :--- |
| **MTP 投机飙速（256K 上下文 · 短句）** | **259.8 tok/s** | 首字 **50 ms** | 31.8 / 32.6 GB | 100% 全部 10,240 专家驻留显存，零换页 |
| **MTP 投机飙速（长输出 1024 tok / 思考 ON）** | **234.8 / 199.1 tok/s** | 首字 **63～73 ms** | 31.2 / 32.6 GB | 完整 `<think>` 分离，开箱免下载 |
| **Loop 外挂 `T=2`（256K 上下文 · 短句）** | **114.8 tok/s** | 首字 **70 ms** | 31.0 / 32.6 GB | 同一题目思考 Token 缩减近 **3 倍**（394→135 tok） |
| **同进程热切 `T=1`（`--loop-direct-t1`）** | **185.9 tok/s** | 首字 **60 ms** | 31.0 / 32.6 GB | 非思考请求自动 0ms 切回原速单次 |
| **256K 真·大海捞针（实测 115,876 tokens 输入）** | **144.5 tok/s** | **12.82s（9,039 tok/s）** | 31.1 / 32.6 GB | ✅ 一字不差精准命中，11.6 万字后几乎不掉速 |
| **1M 百万上下文大海捞针（实测 253,395 tokens）** | **95.8 tok/s** | **64.83s（3,909 tok/s）** | 31.7 / 32.6 GB | ✅ 一字不差精准命中，单卡 5090 稳跑不 OOM |
| **Loop 深度 `T=3` 模式** | **72.7 tok/s** | — | 30.6 / 32.6 GB | 网页下拉一键切换，重度代码/数学推理 |
| **网页一键热切耗时（`Loop ↔ MTP / 256K ↔ 1M`）** | **12～20 秒** | — | — | 右上角两个下拉直接切换，无需手动敲命令 |
| **Anthropic `/v1/messages`（Claude Code）** | 原生支持 | — | — | `thinking` + `text` 块完整兼容 |

### 2. 极限速度模式（SGLang PR `#55246` + NVFP4 + DFlash2 · 可选）

| 测试项目 | 实测速度 | 首字延迟 (TTFT) | 显存占用 | 状态 |
| :--- | :---: | :---: | :---: | :---: |
| 公网 WebUI-6006 一键测速（4096 tok，非思考） | **543.1 tok/s**（7.98s 写完） | 443 ms | 30.0 / 32.6 GB | ✅ 通过 |
| Python 代码 + 中文注释（512 tok，非思考） | **476～490 tok/s**（峰值 571） | **140 ms** | 30.0 / 32.6 GB | ✅ 通过 |
| 深度思考推理（Thinking ON，512 tok） | **432.2 tok/s** | **138 ms** | 30.0 / 32.6 GB | ✅ 通过 |
| Tool Calling & 原生多模态识图（Qwen4-VL） | 186 ms 精准识图与函数调用 | 186 ms | 30.0 / 32.6 GB | ✅ 通过 |

![RTX 5090 32GB SGLang NVFP4 + DFlash2 实测 543.1 tok/s](assets/webui-543tps.png)

## ✨ 核心亮点
- **整镜仅 6.7 GB，默认 30GB 盘直接跑**：通过 AutoDL 公共模型只读软链加载 `Qwen4-35B-A3B-Ultra.strata`（97.62% BF16 同词率）+ `PLE-Q4.gguf` + `MTP.strata`，开机无需等待 40GB+ 下载。
- **默认 256K、最高 1M（100 万）动态上下文**：Strata `int8` KV 按需动态占用显存（每 32K 仅 0.32 GB），256K 档下 11.6 万 token 预填充 9,039 tok/s、解码 144.5 tok/s；1M 档下实测 25.3 万 token 稳跑不 OOM。
- **内置官方循环外挂（`Qwen4-35B-A3B-Loop.safetensors`）**：配合 `--loop-direct-t1`，思考推理自动走 `T=2` 循环增强，普通直出自动 0ms 切回 `T=1` 原速；支持单请求传 `"loop_passes": 1 | 2 | 3` 精细控制。
- **单端口 `6006` 双协议工作室（`server_6006.py`）**：
  - `/`：暗黑网页聊天室（实时真 token 测速、右上角一键热切 `Loop T=2 / MTP 260 tok/s / Loop T=3` 与 `256K / 1M / 64K` 上下文、单请求外挂开关、永不 502）
  - `/v1/chat/completions` & `/v1/responses`：标准 **OpenAI API**，直接接入 **Cursor / Cherry Studio / OpenClaw / T3 / OpenAI SDK**
  - `/v1/messages`：原生 **Anthropic API**，直接接入 **Claude Code**！
- **SGLang 543 tok/s 环境完整保留**：内置 PyTorch `2.14.1+cu130` + `sglang` PR `#55246` + `flashinfer 0.7.4` + `tilelang 0.1.12` + 118MB 预编译 SM120 JIT 缓存。

## ⚡ AutoDL / AutoDL.Art 一键使用

### 1. 环境自检（3 秒完成，兼容无卡模式）
```bash
cd /root/qwen4-35b-nvfp4-autodl
/root/miniconda3/bin/python smoke_test.py
```

### 2. 一键启动（默认 Strata 零下载 + 256K 上下文 + Loop 外挂模式）
```bash
cd /root/qwen4-35b-nvfp4-autodl
bash start.sh
```
启动后直接点 AutoDL 控制台 **「自定义服务 / WebUI-6006」**：
- 默认以 **🧠 Loop 外挂 T=2 · 256K 上下文** 启动；
- 右上角下拉可 **12～18 秒一键热切到 ⚡ MTP 飙速（260 tok/s）、🔥 Loop T=3 或 1M（100 万）上下文**；
- 点击 **「🔌 API 接入」** 一键复制 **OpenAI Base URL** 与 **Claude Code 启动命令**。

### 3. 可选：切换到 SGLang NVFP4 + DFlash2（543 tok/s + 原生识图，需磁盘剩余 ≥ 50GB）
```bash
QWEN4_ENGINE=sglang bash /root/qwen4-35b-nvfp4-autodl/start.sh
```

## 🔌 API 调用示例

### OpenAI 兼容协议（支持单请求热切 `loop_passes`）
```bash
curl https://<你的AutoDL-6006域名>/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer EMPTY" \
  -d '{
    "model": "Qwen4-35B-A3B-Ultra",
    "messages": [{"role": "user", "content": "用 Python 写一个线程安全 LRU 缓存"}],
    "reasoning_effort": "low",
    "loop_passes": 2
  }'
```

### Anthropic 协议（Claude Code 原生直连）
```bash
ANTHROPIC_BASE_URL="https://<你的AutoDL-6006域名>" \
ANTHROPIC_AUTH_TOKEN="EMPTY" \
ANTHROPIC_MODEL="Qwen4-35B-A3B-Ultra" \
claude
```

## 📁 仓库文件说明
- `smoke_test.py`：3 秒轻量环境自检（同时校验 Strata Loop/MTP 与 SGLang SM120 内核，2GB 内存无卡安全）
- `start.sh`：双核自适应一键启动脚本（默认 Strata 零下载 256K 模式，支持 `QWEN4_MAX_CTX=262144|1048576`、`QWEN4_ENGINE=sglang` 与 `QWEN4_STRATA_MODE=loop_t2|mtp|loop_t3`）
- `server_6006.py`：单端口 6006 全能工作室网页 + OpenAI/Anthropic 双协议代理 + 模式与上下文热切后端
- `download_models.sh`：SGLang 模式魔搭 ModelScope 权重下载脚本
- `install.sh`：CUDA 13.0 完整环境复现脚本
