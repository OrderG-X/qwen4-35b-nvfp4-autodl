#!/usr/bin/env python3
"""
Qwen4-35B-A3B AutoDL 6006 全能工作室网关 (v2):
- GET  /               -> 暗黑网页聊天前端（实时 tok/s 测速、Loop T=1/T=2/T=3 实时热切、MTP/Loop 一键切换、API 一键复制）
- GET  /api/state      -> 后端健康状态、当前模式、显卡显存与启动日志摘要（加载/切换期间永不 502）
- POST /api/switch_mode -> Strata 模式下网页一键热切引擎模式（loop_t2 / mtp / loop_t3，约 13~20s）
- ANY  /v1/{path}      -> 透明反代到本地推理后端 (127.0.0.1:30000/v1/...)，同时兼容 OpenAI 与 Anthropic (/v1/messages)
"""
import asyncio
import json
import os
import signal
import subprocess
from pathlib import Path

import httpx
import uvicorn
from fastapi import FastAPI, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

BACKEND = os.environ.get("QWEN4_BACKEND_URL", "http://127.0.0.1:30000")
ENGINE_TYPE = os.environ.get("QWEN4_ENGINE", "strata")
SERVED_MODEL = os.environ.get("QWEN4_SERVED_NAME", "Qwen4-35B-A3B-Ultra")
API_KEY = os.environ.get("QWEN4_API_KEY", "")
BACKEND_LOG = os.environ.get("QWEN4_BACKEND_LOG", os.environ.get("QWEN4_SGLANG_LOG", "/tmp/qwen4-logs/backend.log"))
BACKEND_PID_FILE = Path(os.environ.get("QWEN4_BACKEND_PID_FILE", "/tmp/qwen4_backend.pid"))
MODE_STATE_FILE = Path(os.environ.get("QWEN4_MODE_STATE_FILE", "/tmp/qwen4_strata_mode.txt"))
STRATA_ROOT = Path(os.environ.get("QWEN4_STRATA_ROOT", "/opt/strata"))
STRATA_ENGINE_DIR = STRATA_ROOT / "engine" / "strata-q4-lite"
STRATA_CONFIG_DIR = Path(os.environ.get("QWEN4_STRATA_CONFIG_DIR", "/opt/qwen4-app"))
CTX_STATE_FILE = Path(os.environ.get("QWEN4_CTX_STATE_FILE", "/tmp/qwen4_strata_ctx.txt"))
ALLOWED_CTXS = (65536, 262144, 1048576)
PORT = int(os.environ.get("QWEN4_GATEWAY_PORT", "6006"))

STRATA_MODES = {
    "loop_t2": {
        "label": "Loop 外挂 T=2 (推荐·思考省3倍)",
        "config": "strata-loop-t2.json",
        "loop_passes": 2,
        "loop_direct_t1": True,
    },
    "mtp": {
        "label": "MTP 投机飙速 (235 tok/s)",
        "config": "strata-mtp.json",
        "loop_passes": 1,
        "loop_direct_t1": False,
    },
    "loop_t3": {
        "label": "Loop 深度 T=3 (重推理/代码)",
        "config": "strata-loop-t3.json",
        "loop_passes": 3,
        "loop_direct_t1": True,
    },
}

app = FastAPI(title="Qwen4-35B-A3B Studio v2")
_http_client: httpx.AsyncClient | None = None
_switch_lock = asyncio.Lock()
_switching = False


def _current_mode() -> str:
    if ENGINE_TYPE != "strata":
        return "sglang"
    try:
        m = MODE_STATE_FILE.read_text().strip()
        if m in STRATA_MODES:
            return m
    except Exception:
        pass
    return os.environ.get("QWEN4_STRATA_MODE", "loop_t2")


def _current_ctx() -> int:
    if ENGINE_TYPE != "strata":
        return 32768
    try:
        c = int(CTX_STATE_FILE.read_text().strip())
        if c in ALLOWED_CTXS:
            return c
    except Exception:
        pass
    try:
        c = int(os.environ.get("QWEN4_MAX_CTX", "262144"))
        if c in ALLOWED_CTXS:
            return c
    except Exception:
        pass
    return 262144


def _child_pids(ppid: int) -> list[int]:
    try:
        out = subprocess.check_output(["ps", "--ppid", str(ppid), "-o", "pid="], text=True, timeout=2)
        return [int(x.strip()) for x in out.splitlines() if x.strip().isdigit()]
    except Exception:
        return []


def _stop_backend_by_pidfile() -> None:
    if not BACKEND_PID_FILE.exists():
        return
    try:
        pid = int(BACKEND_PID_FILE.read_text().strip())
    except Exception:
        BACKEND_PID_FILE.unlink(missing_ok=True)
        return

    targets = _child_pids(pid) + [pid]
    for p in targets:
        try:
            os.kill(p, signal.SIGTERM)
        except ProcessLookupError:
            pass
        except Exception:
            pass

    for _ in range(15):
        alive = []
        for p in targets:
            try:
                os.kill(p, 0)
                alive.append(p)
            except ProcessLookupError:
                pass
        if not alive:
            break
        import time
        time.sleep(0.2)
    else:
        for p in targets:
            try:
                os.kill(p, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except Exception:
                pass
        import time
        time.sleep(1.0)
    BACKEND_PID_FILE.unlink(missing_ok=True)


def _start_strata_mode(mode: str, max_ctx: int | None = None) -> int:
    spec = STRATA_MODES[mode]
    cfg_path = STRATA_CONFIG_DIR / spec["config"]
    if not cfg_path.is_file():
        raise FileNotFoundError(f"缺少配置文件: {cfg_path}")

    target_ctx = max_ctx if max_ctx in ALLOWED_CTXS else _current_ctx()
    cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
    args = list(cfg_data.get("args") or [])
    if "--max-ctx" in args:
        idx = args.index("--max-ctx")
        if idx + 1 < len(args):
            args[idx + 1] = str(target_ctx)
    else:
        args.extend(["--max-ctx", str(target_ctx)])
    cfg_data["args"] = args
    runtime_cfg = Path(f"/tmp/qwen4-strata-active-{mode}-{target_ctx}.json")
    runtime_cfg.write_text(json.dumps(cfg_data, ensure_ascii=False, indent=2), encoding="utf-8")

    cmd = [
        str(STRATA_ROOT / "python" / "bin" / "python"),
        "-m", "serve.server",
        "--engine", "strata",
        "--config", str(runtime_cfg),
        "--host", "127.0.0.1",
        "--port", "30000",
    ]
    if spec["loop_direct_t1"]:
        cmd.append("--loop-direct-t1")
    if API_KEY:
        cmd.extend(["--api-key", API_KEY])

    env = os.environ.copy()
    ld = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = f"{STRATA_ENGINE_DIR}:{ld}" if ld else str(STRATA_ENGINE_DIR)
    env["PYTHONPATH"] = str(STRATA_ROOT)

    log_path = Path(BACKEND_LOG)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_f = open(log_path, "wb")
    proc = subprocess.Popen(
        cmd,
        cwd=str(STRATA_ROOT),
        env=env,
        stdout=log_f,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    BACKEND_PID_FILE.write_text(str(proc.pid))
    MODE_STATE_FILE.write_text(mode)
    CTX_STATE_FILE.write_text(str(target_ctx))
    return proc.pid


@app.on_event("startup")
async def _startup():
    global _http_client
    _http_client = httpx.AsyncClient(
        base_url=BACKEND,
        timeout=httpx.Timeout(connect=5.0, read=600.0, write=120.0, pool=30.0),
    )


@app.on_event("shutdown")
async def _shutdown():
    if _http_client:
        await _http_client.aclose()


def _gpu_summary() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader"],
            text=True,
            timeout=2,
        ).strip()
        return out.splitlines()[0] if out else "GPU"
    except Exception:
        return "GPU Detecting..."


def _tail_log(n: int = 18) -> str:
    p = Path(BACKEND_LOG)
    if not p.exists():
        return "等待推理后端启动..."
    try:
        lines = p.read_text(errors="ignore").splitlines()
        return "\n".join(lines[-n:])
    except Exception:
        return ""


@app.get("/api/state")
async def api_state():
    ready = False
    max_ctx = _current_ctx() if ENGINE_TYPE == "strata" else 32768
    model_name = SERVED_MODEL
    if not _switching:
        try:
            r = await _http_client.get("/health", timeout=2.0)
            if r.status_code == 200:
                if ENGINE_TYPE == "strata":
                    try:
                        h = r.json()
                        ready = h.get("status") == "ok" and bool(h.get("loaded", True))
                        max_ctx = h.get("max_context", max_ctx)
                        model_name = h.get("model", model_name)
                    except Exception:
                        ready = True
                else:
                    ready = True
        except Exception:
            ready = False

    mode = _current_mode()
    spec = STRATA_MODES.get(mode, {})
    return {
        "ready": ready,
        "switching": _switching,
        "engine": ENGINE_TYPE,
        "mode": mode,
        "mode_label": spec.get("label", "SGLang NVFP4 + DFlash2"),
        "loop_passes": spec.get("loop_passes", 1),
        "can_switch": ENGINE_TYPE == "strata",
        "anthropic_ready": ENGINE_TYPE == "strata",
        "vision_ready": ENGINE_TYPE != "strata",
        "max_context": max_ctx,
        "model": model_name,
        "has_api_key": bool(API_KEY),
        "gpu": _gpu_summary(),
        "log_tail": "" if ready else _tail_log(20),
    }


@app.post("/api/switch_mode")
async def switch_mode(request: Request):
    global _switching
    if ENGINE_TYPE != "strata":
        return JSONResponse({"error": "当前为 SGLang 模式，不支持切换 Strata 预设"}, status_code=400)
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "无效 JSON"}, status_code=400)
    target = str(body.get("mode", "") or _current_mode()).strip()
    if target not in STRATA_MODES:
        return JSONResponse({"error": f"不支持的模式: {target}"}, status_code=400)
    raw_ctx = body.get("max_ctx")
    target_ctx = _current_ctx()
    if raw_ctx is not None:
        try:
            target_ctx = int(raw_ctx)
        except Exception:
            return JSONResponse({"error": f"无效上下文长度: {raw_ctx}"}, status_code=400)
        if target_ctx not in ALLOWED_CTXS:
            return JSONResponse({"error": f"仅支持上下文档位: {ALLOWED_CTXS}"}, status_code=400)

    if _switch_lock.locked():
        return JSONResponse({"error": "正在切换模式中，请稍候"}, status_code=409)

    async with _switch_lock:
        _switching = True
        try:
            await asyncio.to_thread(_stop_backend_by_pidfile)
            pid = await asyncio.to_thread(_start_strata_mode, target, target_ctx)
            return {"ok": True, "mode": target, "max_ctx": target_ctx, "pid": pid}
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=500)
        finally:
            _switching = False


@app.api_route("/v1/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"])
async def proxy_v1(path: str, request: Request):
    url = f"/v1/{path}"
    if request.url.query:
        url += f"?{request.url.query}"
    headers = {
        k: v for k, v in request.headers.items()
        if k.lower() not in ("host", "content-length", "connection", "origin", "referer")
        and not k.lower().startswith("sec-fetch-")
    }
    body = await request.body()

    try:
        req = _http_client.build_request(request.method, url, headers=headers, content=body)
        resp = await _http_client.send(req, stream=True)
    except Exception as e:
        return Response(
            content=json.dumps({"error": {"message": f"Qwen4 后端正在加载或切换模式中，请稍候 10~20 秒重试: {e}"}}, ensure_ascii=False),
            status_code=503,
            media_type="application/json",
        )

    out_headers = {
        k: v for k, v in resp.headers.items()
        if k.lower() not in ("content-encoding", "transfer-encoding", "connection", "content-length")
    }
    out_headers["X-Accel-Buffering"] = "no"
    out_headers["Cache-Control"] = "no-cache"

    async def streamer():
        try:
            async for chunk in resp.aiter_bytes():
                yield chunk
        finally:
            await resp.aclose()

    return StreamingResponse(
        streamer(),
        status_code=resp.status_code,
        headers=out_headers,
        media_type=resp.headers.get("content-type"),
    )


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Qwen4-35B-A3B 满血双核工作室 · Loop 外挂 + MTP 极速</title>
<link rel="icon" href="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'><text y='.9em' font-size='90'>⚡</text></svg>" />
<style>
  :root {
    --bg: #0b0d12; --panel: #131722; --panel2: #1a2030; --border: #262f45;
    --text: #e8edf7; --muted: #8b97b3; --accent: #4f8cff; --accent2: #22d3ee;
    --ok: #22c55e; --warn: #f59e0b; --err: #ef4444; --purple: #a855f7;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", sans-serif;
    height: 100vh; display: flex; flex-direction: column;
  }
  header {
    display: flex; align-items: center; justify-content: space-between; gap: 10px;
    padding: 11px 16px; background: var(--panel); border-bottom: 1px solid var(--border);
    flex-wrap: wrap;
  }
  .brand { display: flex; align-items: center; gap: 8px; font-weight: 700; font-size: 14.5px; flex-wrap: wrap; }
  .pill {
    font-size: 12px; padding: 3px 9px; border-radius: 999px;
    background: var(--panel2); border: 1px solid var(--border); color: var(--muted);
  }
  .pill.ok { color: #86efac; border-color: #166534; background: #052e16; }
  .pill.loop { color: #e9d5ff; border-color: #6b21a8; background: #2e1065; font-weight: 600; }
  .pill.speed { color: #67e8f9; border-color: #155e75; background: #083344; font-weight: 600; }
  .controls { display: flex; align-items: center; gap: 7px; flex-wrap: wrap; }
  select, button {
    background: var(--panel2); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 6px 10px; font-size: 12.5px; cursor: pointer;
  }
  button.primary { background: linear-gradient(135deg, var(--accent), #3b82f6); border: none; font-weight: 600; }
  button:hover { filter: brightness(1.12); }
  button:disabled, select:disabled { opacity: 0.55; cursor: not-allowed; }
  #bootBanner {
    display: none; margin: 12px auto; width: min(880px, 94vw);
    background: #171b26; border: 1px solid #334155; border-radius: 12px; padding: 14px 16px;
  }
  #bootLog {
    margin-top: 10px; background: #07090e; color: #94a3b8; padding: 10px; border-radius: 8px;
    font: 12px/1.5 ui-monospace, SFMono-Regular, Menlo, monospace; max-height: 200px; overflow: auto;
    white-space: pre-wrap;
  }
  main {
    flex: 1; overflow-y: auto; padding: 16px; display: flex; flex-direction: column; gap: 14px;
    width: min(940px, 100%); margin: 0 auto; scrollbar-color: #2c3752 transparent; scrollbar-width: thin;
  }
  ::-webkit-scrollbar { width: 8px; height: 8px; }
  ::-webkit-scrollbar-track { background: transparent; }
  ::-webkit-scrollbar-thumb { background: #2c3752; border-radius: 4px; }
  .msg {
    padding: 13px 16px; border-radius: 12px; line-height: 1.65; font-size: 14.5px;
    border: 1px solid var(--border); max-width: 92%; word-break: break-word;
  }
  .msg.user { align-self: flex-end; background: #1a2947; border-color: #2c4a82; white-space: pre-wrap; }
  .msg.assistant { align-self: flex-start; background: var(--panel); width: 100%; max-width: 100%; }
  .think {
    margin-bottom: 10px; border: 1px solid #283248; border-radius: 8px;
    background: #0f131d; padding: 6px 10px; font-size: 13px; color: #9aa7c2;
  }
  .think summary { cursor: pointer; font-weight: 600; color: #7dd3fc; }
  .think pre { white-space: pre-wrap; margin: 6px 0 2px; font-family: inherit; }
  .content { white-space: pre-wrap; }
  .meta { margin-top: 8px; font-size: 12px; color: var(--muted); display: flex; gap: 12px; flex-wrap: wrap; }
  footer {
    border-top: 1px solid var(--border); background: var(--panel); padding: 12px 16px;
  }
  .composer {
    width: min(940px, 100%); margin: 0 auto; display: flex; gap: 10px; align-items: flex-end;
  }
  textarea {
    flex: 1; resize: none; min-height: 46px; max-height: 180px; padding: 11px 13px;
    border-radius: 10px; border: 1px solid var(--border); background: var(--bg);
    color: var(--text); font: 14.5px/1.5 inherit; outline: none;
  }
  textarea:focus { border-color: var(--accent); }
  .modal-bg {
    display: none; position: fixed; inset: 0; background: rgba(0,0,0,0.7);
    align-items: center; justify-content: center; z-index: 99;
  }
  .modal {
    width: min(720px, 94vw); max-height: 90vh; overflow-y: auto;
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 14px; padding: 18px 20px;
  }
  .codebox {
    background: #07090e; border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px;
    font: 12px/1.55 ui-monospace, SFMono-Regular, Menlo, monospace; color: #cbd5e1;
    overflow-x: auto; white-space: pre; margin: 8px 0 12px;
  }
  .section-tag {
    display: inline-block; font-size: 11.5px; font-weight: 700; padding: 2px 8px;
    border-radius: 6px; background: #1e293b; color: #93c5fd; margin-top: 6px;
  }
  .img-preview { max-height: 80px; border-radius: 6px; border: 1px solid var(--border); display: none; }
</style>
</head>
<body>
<header>
  <div class="brand">
    <span id="brandTitle">⚡ Qwen4-35B-A3B · Ultra + Loop</span>
    <span id="statusPill" class="pill">连接检测中...</span>
    <span id="modePill" class="pill loop" style="display:none;">Loop T=2</span>
    <span id="gpuPill" class="pill">GPU</span>
    <span id="speedPill" class="pill speed" style="display:none;">0 tok/s</span>
  </div>
  <div class="controls">
    <select id="backendModeSel" title="切换后端引擎预设（约 12 秒无痛切换）" style="display:none;" onchange="onSwitchBackendMode()">
      <option value="loop_t2">🧠 外挂 Loop T=2 (推荐)</option>
      <option value="mtp">⚡ 飙速 MTP (235 tok/s)</option>
      <option value="loop_t3">🔥 深度 Loop T=3</option>
    </select>
    <select id="ctxSel" title="切换上下文长度（约 12 秒重载，按需动态占显存）" style="display:none;" onchange="onSwitchBackendMode()">
      <option value="262144" selected>上下文: 256K (默认)</option>
      <option value="1048576">上下文: 1M (100万)</option>
      <option value="65536">上下文: 64K (省显存)</option>
    </select>
    <select id="loopReqSel" title="单次请求实时热切（零重启）" style="display:none;">
      <option value="auto" selected>外挂: 智能双切 (推荐)</option>
      <option value="on">外挂: 强制循环 (T=N)</option>
      <option value="off">外挂: 原速直出 (T=1)</option>
    </select>
    <select id="effortSel" title="思考深度">
      <option value="low" selected>思考: low (快)</option>
      <option value="high">思考: high (深度)</option>
      <option value="xhigh">思考: xhigh (最强)</option>
      <option value="off">思考: off (直出)</option>
    </select>
    <button onclick="openApiModal()">🔌 API 接入</button>
    <button onclick="runSpeedTest()">🚀 一键测速</button>
    <button onclick="clearChat()">清空</button>
  </div>
</header>

<div id="bootBanner">
  <div id="bootTitle" style="font-weight:600;color:#fbbf24;">⏳ 正在加载 Qwen4-35B-A3B 权重到 RTX 5090 显存（约 15~60 秒，完成后自动解锁）</div>
  <pre id="bootLog"></pre>
</div>

<main id="chat">
  <div class="msg assistant">
    <div class="content">👋 欢迎使用 <b>Qwen4-35B-A3B 满血双核工作室（RTX 5090 · 零下载秒启）</b>！
• <b>🧠 Loop 循环外挂模式</b>：同一进程 0ms 热切 <code>T=1</code>（原速直出）与 <code>T=2 / T=3</code>（循环增强，复杂推理省 3 倍思考 Token）
• <b>⚡ MTP 极速模式</b>：右上角下拉一键切换 <b>235+ tok/s</b> 投机解码飙速（65K 上下文，100% 专家驻留显存）
• <b>🔌 双协议直连</b>：点击右上角 <b>「API 接入」</b> 一键复制 <b>OpenAI 接口</b>（Cursor / Cherry Studio / OpenClaw）与 <b>Anthropic 接口</b>（Claude Code 直连）</div>
  </div>
</main>

<footer>
  <div class="composer">
    <input type="file" id="imgInput" accept="image/*" style="display:none" onchange="onPickImg(event)" />
    <button id="imgBtn" onclick="document.getElementById('imgInput').click()" title="上传图片（SGLang 视觉模式支持）" style="display:none;">🖼️</button>
    <img id="imgPreview" class="img-preview" onclick="clearImg()" title="点击移除图片" />
    <textarea id="prompt" rows="1" placeholder="输入问题（Enter 发送，Shift+Enter 换行）..." onkeydown="onKey(event)"></textarea>
    <button id="sendBtn" class="primary" onclick="sendMsg()">发送</button>
  </div>
</footer>

<div id="apiModal" class="modal-bg" onclick="if(event.target===this)this.style.display='none'">
  <div class="modal">
    <div style="display:flex;justify-content:space-between;align-items:center;">
      <h3 style="margin:0;">🔌 OpenAI + Anthropic 双协议直连信息</h3>
      <button onclick="document.getElementById('apiModal').style.display='none'">关闭</button>
    </div>
    <p style="color:var(--muted);font-size:13px;margin:8px 0;">与当前网页共用 6006 端口，无需额外开端口；未设密码时 API Key 随便填任意字符串即可。</p>

    <div class="section-tag">1. OpenAI 协议（Cursor / Cherry Studio / OpenClaw / T3 / SDK）</div>
    <div style="font-size:13px;margin-top:6px;"><b>Base URL</b>：<code id="apiBase"></code> <button onclick="copyText(document.getElementById('apiBase').textContent, this)">复制</button></div>
    <div style="font-size:13px;margin-top:6px;"><b>Model</b>：<code id="apiModel"></code> <button onclick="copyText(document.getElementById('apiModel').textContent, this)">复制</button></div>
    <div style="font-size:13px;margin-top:6px;"><b>API Key</b>：<code id="apiKeyHint">EMPTY</code></div>
    <div class="codebox" id="curlBox"></div>
    <button class="primary" onclick="copyText(document.getElementById('curlBox').textContent, this)">复制 OpenAI cURL</button>

    <div id="anthropicSection" style="margin-top:16px;padding-top:12px;border-top:1px solid var(--border);display:none;">
      <div class="section-tag" style="background:#2e1065;color:#e9d5ff;">2. Anthropic 协议（Claude Code 原生直连）</div>
      <div style="font-size:13px;margin-top:6px;"><b>ANTHROPIC_BASE_URL</b>：<code id="anthBase"></code> <button onclick="copyText(document.getElementById('anthBase').textContent, this)">复制</button></div>
      <div class="codebox" id="claudeCodeBox"></div>
      <button onclick="copyText(document.getElementById('claudeCodeBox').textContent, this)">复制 Claude Code 启动命令</button>
    </div>
  </div>
</div>

<script>
let messages = [];
let stateInfo = {
  ready: false, engine: "strata", mode: "loop_t2", loop_passes: 2,
  can_switch: true, anthropic_ready: true, vision_ready: false,
  model: "Qwen4-35B-A3B-Ultra", has_api_key: false, max_context: 65536
};
let pendingImg = null;
let abortCtrl = null;
let pollTimer = null;

function applyStateUI(d) {
  stateInfo = Object.assign(stateInfo, d);
  document.getElementById("gpuPill").textContent = d.gpu || "GPU";
  const pill = document.getElementById("statusPill");
  const modePill = document.getElementById("modePill");
  const banner = document.getElementById("bootBanner");
  const modeSel = document.getElementById("backendModeSel");
  const ctxSel = document.getElementById("ctxSel");
  const loopSel = document.getElementById("loopReqSel");
  const imgBtn = document.getElementById("imgBtn");

  imgBtn.style.display = d.vision_ready ? "inline-block" : "none";
  if (d.can_switch) {
    modeSel.style.display = "inline-block";
    ctxSel.style.display = "inline-block";
    if (document.activeElement !== modeSel) modeSel.value = d.mode;
    if (document.activeElement !== ctxSel && d.max_context) ctxSel.value = String(d.max_context);
    modeSel.disabled = !!d.switching;
    ctxSel.disabled = !!d.switching;
  } else {
    modeSel.style.display = "none";
    ctxSel.style.display = "none";
  }

  const ctxLabel = (d.max_context || 262144) >= 1048576 ? "1M" : (Math.round((d.max_context || 262144) / 1024) + "K");
  const isLoop = d.loop_passes && d.loop_passes >= 2;
  loopSel.style.display = isLoop ? "inline-block" : "none";
  if (isLoop) {
    loopSel.options[1].text = `外挂: 强制循环 (T=${d.loop_passes})`;
    modePill.textContent = `🧠 Loop T=${d.loop_passes} · ${ctxLabel}`;
    modePill.style.display = "inline-block";
  } else if (d.mode === "mtp") {
    modePill.textContent = `⚡ MTP 极速 · ${ctxLabel}`;
    modePill.style.display = "inline-block";
  } else {
    modePill.textContent = `🔥 SGLang NVFP4 + DFlash2`;
    modePill.style.display = "inline-block";
  }

  if (d.switching) {
    pill.textContent = "🔄 模式切换中";
    pill.className = "pill";
    banner.style.display = "block";
    document.getElementById("bootTitle").textContent = "🔄 正在热切换推理模式（约 13~20 秒，完成后自动解锁）...";
    document.getElementById("bootLog").textContent = d.log_tail || "正在重载引擎...";
  } else if (d.ready) {
    pill.textContent = "● 运行中";
    pill.className = "pill ok";
    banner.style.display = "none";
  } else {
    pill.textContent = "⏳ 模型加载中";
    pill.className = "pill";
    banner.style.display = "block";
    document.getElementById("bootTitle").textContent = "⏳ 正在加载 Qwen4-35B-A3B 权重到显存（首次约 30~60 秒，热切约 15 秒，完成后自动解锁）";
    document.getElementById("bootLog").textContent = d.log_tail || "启动中...";
  }
}

async function pollState() {
  try {
    const r = await fetch("/api/state");
    const d = await r.json();
    applyStateUI(d);
    clearTimeout(pollTimer);
    pollTimer = setTimeout(pollState, d.ready && !d.switching ? 10000 : 2000);
  } catch (e) {
    clearTimeout(pollTimer);
    pollTimer = setTimeout(pollState, 3000);
  }
}
pollState();

async function onSwitchBackendMode() {
  const sel = document.getElementById("backendModeSel");
  const ctxSel = document.getElementById("ctxSel");
  const target = sel.value;
  const targetCtx = parseInt(ctxSel.value, 10) || 262144;
  if (target === stateInfo.mode && targetCtx === stateInfo.max_context) return;
  sel.disabled = true;
  ctxSel.disabled = true;
  document.getElementById("statusPill").textContent = "🔄 切换中...";
  document.getElementById("bootBanner").style.display = "block";
  document.getElementById("bootTitle").textContent = "🔄 正在切换到 " + sel.options[sel.selectedIndex].text + " · " + ctxSel.options[ctxSel.selectedIndex].text + "（约 15 秒）...";
  try {
    const r = await fetch("/api/switch_mode", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mode: target, max_ctx: targetCtx }),
    });
    const d = await r.json();
    if (!r.ok) alert("切换失败: " + (d.error || r.status));
  } catch (e) {
    alert("切换请求异常: " + e.message);
  }
  clearTimeout(pollTimer);
  pollTimer = setTimeout(pollState, 1200);
}

function onKey(e) {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); sendMsg(); }
}
function onPickImg(e) {
  const f = e.target.files[0]; if (!f) return;
  const rd = new FileReader();
  rd.onload = () => {
    pendingImg = rd.result;
    const im = document.getElementById("imgPreview");
    im.src = pendingImg; im.style.display = "block";
  };
  rd.readAsDataURL(f);
}
function clearImg() {
  pendingImg = null;
  document.getElementById("imgPreview").style.display = "none";
  document.getElementById("imgInput").value = "";
}
function clearChat() {
  messages = [];
  document.getElementById("chat").innerHTML = "";
}
function openApiModal() {
  const base = location.origin + "/v1";
  const m = stateInfo.model || "Qwen4-35B-A3B-Ultra";
  document.getElementById("apiBase").textContent = base;
  document.getElementById("apiModel").textContent = m;
  document.getElementById("apiKeyHint").textContent = stateInfo.has_api_key ? "请填你设置的 QWEN4_API_KEY" : "EMPTY（无需 Key，客户端随便填一个词即可）";
  const extraLoop = stateInfo.loop_passes >= 2 ? ',"loop_passes":' + stateInfo.loop_passes : '';
  document.getElementById("curlBox").textContent =
`curl ${base}/chat/completions \\
  -H "Content-Type: application/json" \\
  -H "Authorization: Bearer EMPTY" \\
  -d '{"model":"${m}","messages":[{"role":"user","content":"你好，报一下你的名字"}],"reasoning_effort":"low"${extraLoop}}'`;

  const anthSec = document.getElementById("anthropicSection");
  if (stateInfo.anthropic_ready) {
    anthSec.style.display = "block";
    document.getElementById("anthBase").textContent = location.origin;
    document.getElementById("claudeCodeBox").textContent =
`ANTHROPIC_BASE_URL="${location.origin}" \\
ANTHROPIC_AUTH_TOKEN="EMPTY" \\
ANTHROPIC_MODEL="${m}" \\
claude`;
  } else {
    anthSec.style.display = "none";
  }
  document.getElementById("apiModal").style.display = "flex";
}
function copyText(t, btn) {
  navigator.clipboard.writeText(t);
  if (btn) {
    const old = btn.textContent;
    btn.textContent = "已复制 ✓";
    setTimeout(() => { btn.textContent = old; }, 1400);
  }
}

function runSpeedTest() {
  document.getElementById("effortSel").value = "off";
  document.getElementById("prompt").value = "请用 Python 写一个高性能线程安全 LRU 缓存类，包含 TTL 过期、类型注解和完整单元测试。";
  sendMsg();
}

async function sendMsg() {
  const ta = document.getElementById("prompt");
  const text = ta.value.trim();
  if (!text && !pendingImg) return;
  if (abortCtrl) { abortCtrl.abort(); abortCtrl = null; return; }

  const userContent = pendingImg
    ? [{ type: "image_url", image_url: { url: pendingImg } }, { type: "text", text: text || "请描述这张图片" }]
    : text;
  messages.push({ role: "user", content: userContent });

  const chat = document.getElementById("chat");
  const uDiv = document.createElement("div");
  uDiv.className = "msg user";
  uDiv.textContent = (pendingImg ? "[已附图片]\n" : "") + text;
  chat.appendChild(uDiv);

  ta.value = "";
  clearImg();

  const aDiv = document.createElement("div");
  aDiv.className = "msg assistant";
  const thinkBox = document.createElement("details");
  thinkBox.className = "think";
  thinkBox.style.display = "none";
  thinkBox.innerHTML = "<summary>💭 思考过程</summary><pre></pre>";
  const thinkPre = thinkBox.querySelector("pre");
  const cDiv = document.createElement("div");
  cDiv.className = "content";
  const mDiv = document.createElement("div");
  mDiv.className = "meta";
  aDiv.append(thinkBox, cDiv, mDiv);
  chat.appendChild(aDiv);
  chat.scrollTop = chat.scrollHeight;

  const btn = document.getElementById("sendBtn");
  btn.textContent = "停止";
  abortCtrl = new AbortController();

  const effort = document.getElementById("effortSel").value;
  const loopMode = document.getElementById("loopReqSel").value;
  const payload = {
    model: stateInfo.model || "Qwen4-35B-A3B-Ultra",
    messages,
    stream: true,
    stream_options: { include_usage: true },
    temperature: effort === "off" ? 0.6 : 1.0,
    top_p: effort === "off" ? 0.8 : 0.95,
    max_tokens: 4096,
    reasoning_effort: effort === "off" ? "low" : effort,
    chat_template_kwargs: { enable_thinking: effort !== "off" },
  };
  let tagMode = stateInfo.mode === "mtp" ? "MTP 极速" : (stateInfo.engine === "sglang" ? "SGLang NVFP4" : "T=1");
  if (stateInfo.loop_passes >= 2) {
    if (loopMode === "on") {
      payload.loop_passes = stateInfo.loop_passes;
      tagMode = `Loop T=${stateInfo.loop_passes}`;
    } else if (loopMode === "off") {
      payload.loop_passes = 1;
      tagMode = "原速 T=1";
    } else {
      tagMode = effort === "off" ? "智能双切→T=1" : `智能双切→Loop T=${stateInfo.loop_passes}`;
    }
  }

  const t0 = performance.now();
  let firstTok = null;
  let fullContent = "";
  let fullReason = "";
  let exactTok = 0;
  let chunkHits = 0;

  try {
    const resp = await fetch("/v1/chat/completions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal: abortCtrl.signal,
    });
    if (!resp.ok) {
      cDiv.textContent = `请求失败 (${resp.status}): ` + await resp.text();
      return;
    }
    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    let buf = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      const lines = buf.split("\n");
      buf = lines.pop() || "";
      for (const line of lines) {
        const s = line.trim();
        if (!s.startsWith("data:")) continue;
        const dataStr = s.slice(5).trim();
        if (dataStr === "[DONE]") continue;
        try {
          const obj = JSON.parse(dataStr);
          if (obj.usage && obj.usage.completion_tokens) exactTok = obj.usage.completion_tokens;
          const delta = obj.choices && obj.choices[0] && obj.choices[0].delta;
          if (!delta) continue;
          if (delta.reasoning_content) {
            if (!firstTok) firstTok = performance.now();
            thinkBox.style.display = "block";
            fullReason += delta.reasoning_content;
            thinkPre.textContent = fullReason;
            chunkHits += 1;
          }
          if (delta.content) {
            if (!firstTok) firstTok = performance.now();
            fullContent += delta.content;
            cDiv.textContent = fullContent;
            chunkHits += 1;
          }
          const now = performance.now();
          if (firstTok && now > firstTok) {
            const liveTok = exactTok || Math.max(chunkHits, Math.round((fullReason.length + fullContent.length) / 3.2));
            const tps = (liveTok / ((now - firstTok) / 1000)).toFixed(1);
            const sp = document.getElementById("speedPill");
            sp.style.display = "inline-block";
            sp.textContent = `⚡ ${tps} tok/s`;
          }
          chat.scrollTop = chat.scrollHeight;
        } catch (e) {}
      }
    }
    const t1 = performance.now();
    const outTok = exactTok || Math.max(chunkHits, Math.round((fullReason.length + fullContent.length) / 2.2));
    const ttftMs = firstTok ? Math.round(firstTok - t0) : 0;
    const decodeSec = Math.max((t1 - (firstTok || t0)) / 1000, 0.001);
    const finalTps = (outTok / decodeSec).toFixed(1);
    mDiv.textContent = `[${tagMode}]  ⚡ ${finalTps} tok/s  |  首字 ${ttftMs} ms  |  输出 ${outTok} tokens  |  总耗时 ${((t1 - t0)/1000).toFixed(2)}s`;
    const sp = document.getElementById("speedPill");
    sp.style.display = "inline-block";
    sp.textContent = `⚡ ${finalTps} tok/s`;
    messages.push({ role: "assistant", content: fullContent, reasoning_content: fullReason || undefined });
  } catch (e) {
    if (e.name !== "AbortError") cDiv.textContent += "\n[错误: " + e.message + "]";
  } finally {
    abortCtrl = null;
    btn.textContent = "发送";
  }
}
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
async def index():
    return HTML_PAGE


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=PORT, log_level="warning")
