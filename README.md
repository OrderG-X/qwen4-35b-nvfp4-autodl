# ⚡ Qwen4-35B-A3B-NVFP4 + DFlash2 极速推理镜像（RTX 5090 实测 543 tok/s）

面向 **RTX 5090 (32GB)** 与 **RTX PRO 6000 (96GB)** Blackwell (SM120) 架构打造的 **Qwen4-35B-A3B** 开箱即用极速推理与双用 WebUI/API 镜像。

![RTX 5090 32GB 公网 WebUI-6006 实测 543.1 tok/s](assets/webui-543tps.png)

## 🚀 RTX 5090 32GB 真机实测数据（2026-12-05）

| 测试项目 | 实测速度 | 首字延迟 (TTFT) | 显存占用 | 状态 |
| :--- | :---: | :---: | :---: | :---: |
| 公网 WebUI-6006 一键测速（4096 tok，非思考） | **543.1 tok/s**（7.98s 写完） | 443 ms | 30.0 / 32.6 GB | ✅ 通过 |
| Python 代码 + 中文注释（512 tok，非思考） | **476～490 tok/s**（峰值 571） | **140 ms** | 30.0 / 32.6 GB | ✅ 通过 |
| 深度思考推理（Thinking ON，512 tok） | **432.2 tok/s** | **138 ms** | 30.0 / 32.6 GB | ✅ 通过 |
| Tool Calling（`qwen4` 工具解析器） | 精准 JSON 函数调用 | — | 30.0 / 32.6 GB | ✅ 通过 |
| 原生多模态识图（Qwen4-VL 图像输入） | 186 ms 准确识别 | 186 ms | 30.0 / 32.6 GB | ✅ 通过 |
| 带缓存冷启动时间（预编译 SM120 内核） | **149 秒**就绪（免 10 分钟编译） | — | 29.9 / 32.6 GB | ✅ 通过 |

## ✨ 核心亮点
- **Blackwell SM120 满血内核**：内置 SGLang PR `#55246` + PyTorch `2.14.1+cu130` + `sglang-kernel 0.4.11` + `flashinfer 0.7.4` + `tilelang 0.1.12`（QSA 融合算子）+ `quack`/`humming` 内核。
- **预烘焙 SM120 编译缓存**：已固化 `cub_topk.cu`、`FlashInfer` 自动调优与 `Triton` 编译结果（仅占 118MB），重启直接跳过 10 分钟编译，DFlash2 草稿图捕获仅需 **2.68 秒**。
- **双卡自动适配（`start.sh`）**：
  - **RTX 5090 32GB**：自动开启 `--ple-offload-embedding`（仅把 20B PLE 词表甩宿主机内存，主权重与 DFlash2 全驻 GPU）+ `--disable-prefill-cuda-graph`，同时开启主模型与 DFlash2 双 CUDA Graph。
  - **RTX PRO 6000 96GB**：自动切换 `--no-ple-offload-embedding --context-length 131072` 全显存满血模式。
- **单端口 `6006` 双用网关（`server_6006.py`）**：
  - `/`：暗黑网页聊天室（实时真 token 测速、思考深度切换 `off/low/high/xhigh`、多模态传图、下载/加载进度实时可见、永不 502）
  - `/v1/*`：标准 OpenAI 兼容 API 透明反代，可直接接入 **Cursor / Cherry Studio / OpenClaw / OpenAI SDK**。

## ⚡ AutoDL / AutoDL.Art 一键使用

> **前置提醒**：单卡 RTX 5090 建议内存 ≥ 48GB；首次运行需下载 45GB NVFP4+DFlash2 权重（国内魔搭 ModelScope 直连，无需代理），请确保磁盘剩余空间 **≥ 50GB**（建议将系统盘/数据盘扩容至 60GB+）。

### 1. 环境自检（3 秒完成）
```bash
cd /root/qwen4-35b-nvfp4-autodl
/root/miniconda3/bin/python smoke_test.py
```

### 2. 一键启动（自动从魔搭拉取缺失权重 + 拉起 6006 网页和 API）
```bash
cd /root/qwen4-35b-nvfp4-autodl
bash start.sh
```
执行后直接点击 AutoDL 控制台 **「自定义服务 / WebUI-6006」**：
- 首次启动期间页面会实时滚动显示魔搭下载与模型加载日志；
- 状态变为 **● 运行中** 后即可直接聊天、点 **「🚀 一键测速」** 或点 **「🔌 API 接入」** 一键复制 `Base URL` 与 `cURL` 命令。

## 🔌 OpenAI API 调用示例
```bash
curl https://<你的AutoDL-6006域名>/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer EMPTY" \
  -d '{
    "model": "Qwen4-35B-A3B-NVFP4",
    "messages": [{"role": "user", "content": "你好，介绍一下你自己"}],
    "reasoning_effort": "low"
  }'
```

## 📁 仓库文件说明
- `smoke_test.py`：3 秒快速环境与内核自检脚本
- `start.sh`：双卡自适应一键启动脚本（含自动拉权、缓存路径固定、网关拉起）
- `server_6006.py`：单端口 6006 网页聊天室 + `/v1` OpenAI API 反代网关
- `download_models.sh`：国内魔搭 ModelScope 权重下载脚本
- `install.sh`：基于 CUDA 13.0 的完整环境复现脚本
