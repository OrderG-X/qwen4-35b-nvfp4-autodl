#!/usr/bin/env python3
"""
Qwen4-35B-A3B AutoDL 6006 双用网关：
- GET  /          -> 高颜值暗黑网页聊天前端（实时 tok/s 测速、思考链折叠、多模态传图、API 一键复制面板）
- GET  /api/state -> 后端健康状态、显卡信息与启动日志摘要（加载中绝不 502）
- ANY  /v1/{path} -> 透明反代到本地 SGLang (127.0.0.1:30000/v1/...)，支持 SSE 流式 OpenAI API 直出
"""
import os
import subprocess
from pathlib import Path

import httpx
import uvicorn
from fastapi import FastAPI, Request, Response
from fastapi.responses import HTMLResponse, StreamingResponse

BACKEND = os.environ.get("QWEN4_BACKEND_URL", "http://127.0.0.1:30000")
SERVED_MODEL = os.environ.get("QWEN4_SERVED_NAME", "Qwen4-35B-A3B-NVFP4")
API_KEY = os.environ.get("QWEN4_API_KEY", "")
SGLANG_LOG = os.environ.get("QWEN4_SGLANG_LOG", "/tmp/qwen4-logs/sglang.log")
PORT = int(os.environ.get("QWEN4_GATEWAY_PORT", "6006"))

app = FastAPI(title="Qwen4-35B-A3B Studio")
_http_client: httpx.AsyncClient | None = None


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
    p = Path(SGLANG_LOG)
    if not p.exists():
        return "等待 SGLang 启动..."
    try:
        lines = p.read_text(errors="ignore").splitlines()
        return "\n".join(lines[-n:])
    except Exception:
        return ""


@app.get("/api/state")
async def api_state():
    ready = False
    try:
        r = await _http_client.get("/health", timeout=2.0)
        ready = r.status_code == 200
    except Exception:
        ready = False
    return {
        "ready": ready,
        "model": SERVED_MODEL,
        "has_api_key": bool(API_KEY),
        "gpu": _gpu_summary(),
        "log_tail": "" if ready else _tail_log(20),
    }


@app.api_route("/v1/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"])
async def proxy_v1(path: str, request: Request):
    url = f"/v1/{path}"
    if request.url.query:
        url += f"?{request.url.query}"
    headers = {
        k: v for k, v in request.headers.items()
        if k.lower() not in ("host", "content-length", "connection")
    }
    body = await request.body()

    try:
        req = _http_client.build_request(request.method, url, headers=headers, content=body)
        resp = await _http_client.send(req, stream=True)
    except Exception as e:
        return Response(
            content=f'{{"error":{{"message":"Qwen4 后端正在加载模型中，请稍候 10~30 秒重试: {e}"}}}}',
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
<title>Qwen4-35B-A3B 极速工作室 · NVFP4 + DFlash2</title>
<link rel="icon" href="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'><text y='.9em' font-size='90'>⚡</text></svg>" />
<style>
  :root {
    --bg: #0b0d12; --panel: #131722; --panel2: #1a2030; --border: #262f45;
    --text: #e8edf7; --muted: #8b97b3; --accent: #4f8cff; --accent2: #22d3ee;
    --ok: #22c55e; --warn: #f59e0b; --err: #ef4444;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", sans-serif;
    height: 100vh; display: flex; flex-direction: column;
  }
  header {
    display: flex; align-items: center; justify-content: space-between; gap: 12px;
    padding: 12px 18px; background: var(--panel); border-bottom: 1px solid var(--border);
    flex-wrap: wrap;
  }
  .brand { display: flex; align-items: center; gap: 10px; font-weight: 700; font-size: 15px; }
  .pill {
    font-size: 12px; padding: 3px 9px; border-radius: 999px;
    background: var(--panel2); border: 1px solid var(--border); color: var(--muted);
  }
  .pill.ok { color: #86efac; border-color: #166534; background: #052e16; }
  .pill.speed { color: #67e8f9; border-color: #155e75; background: #083344; font-weight: 600; }
  .controls { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  select, button {
    background: var(--panel2); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 6px 11px; font-size: 13px; cursor: pointer;
  }
  button.primary { background: linear-gradient(135deg, var(--accent), #3b82f6); border: none; font-weight: 600; }
  button:hover { filter: brightness(1.1); }
  #bootBanner {
    display: none; margin: 14px auto; width: min(860px, 94vw);
    background: #171b26; border: 1px solid #334155; border-radius: 12px; padding: 16px;
  }
  #bootLog {
    margin-top: 10px; background: #07090e; color: #94a3b8; padding: 10px; border-radius: 8px;
    font: 12px/1.5 ui-monospace, SFMono-Regular, Menlo, monospace; max-height: 220px; overflow: auto;
    white-space: pre-wrap;
  }
  main {
    flex: 1; overflow-y: auto; padding: 18px; display: flex; flex-direction: column; gap: 14px;
    width: min(920px, 100%); margin: 0 auto; scrollbar-color: #2c3752 transparent; scrollbar-width: thin;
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
    width: min(920px, 100%); margin: 0 auto; display: flex; gap: 10px; align-items: flex-end;
  }
  textarea {
    flex: 1; resize: none; min-height: 46px; max-height: 180px; padding: 11px 13px;
    border-radius: 10px; border: 1px solid var(--border); background: var(--bg);
    color: var(--text); font: 14.5px/1.5 inherit; outline: none;
  }
  textarea:focus { border-color: var(--accent); }
  .modal-bg {
    display: none; position: fixed; inset: 0; background: rgba(0,0,0,0.68);
    align-items: center; justify-content: center; z-index: 99;
  }
  .modal {
    width: min(680px, 92vw); background: var(--panel); border: 1px solid var(--border);
    border-radius: 14px; padding: 18px 20px;
  }
  .codebox {
    background: #07090e; border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px;
    font: 12.5px/1.55 ui-monospace, SFMono-Regular, Menlo, monospace; color: #cbd5e1;
    overflow-x: auto; white-space: pre; margin: 8px 0 12px;
  }
  .img-preview { max-height: 80px; border-radius: 6px; border: 1px solid var(--border); display: none; }
</style>
</head>
<body>
<header>
  <div class="brand">
    <span>⚡ Qwen4-35B-A3B · NVFP4 + DFlash2</span>
    <span id="statusPill" class="pill">连接检测中...</span>
    <span id="gpuPill" class="pill">GPU</span>
    <span id="speedPill" class="pill speed" style="display:none;">0 tok/s</span>
  </div>
  <div class="controls">
    <select id="effortSel" title="思考深度">
      <option value="low" selected>思考: low (推荐·快)</option>
      <option value="high">思考: high (深度)</option>
      <option value="xhigh">思考: xhigh (最强)</option>
      <option value="off">思考: off (极速直出)</option>
    </select>
    <button onclick="openApiModal()">🔌 API 接入</button>
    <button onclick="runSpeedTest()">🚀 一键测速</button>
    <button onclick="clearChat()">清空</button>
  </div>
</header>

<div id="bootBanner">
  <div style="font-weight:600;color:#fbbf24;">⏳ SGLang 正在加载 Qwen4-35B-A3B 权重并捕获 CUDA Graph（首次约 1~2 分钟，完成后自动解锁）</div>
  <pre id="bootLog"></pre>
</div>

<main id="chat">
  <div class="msg assistant">
    <div class="content">👋 欢迎使用 <b>Qwen4-35B-A3B-NVFP4 + DFlash2</b> 极速引擎（SGLang SM120 融合内核）！
• 直接在下方发消息聊天（支持传图多模态）
• 点击右上角 <b>「🔌 API 接入」</b> 直接获取 OpenAI 兼容接口地址，接入 Cursor / Cherry Studio / T3 / OpenClaw
• 点击 <b>「🚀 一键测速」</b> 实时感受 RTX 5090 450+ tok/s 飙速</div>
  </div>
</main>

<footer>
  <div class="composer">
    <input type="file" id="imgInput" accept="image/*" style="display:none" onchange="onPickImg(event)" />
    <button onclick="document.getElementById('imgInput').click()" title="上传图片（Qwen4 原生多模态）">🖼️</button>
    <img id="imgPreview" class="img-preview" onclick="clearImg()" title="点击移除图片" />
    <textarea id="prompt" rows="1" placeholder="输入问题（Enter 发送，Shift+Enter 换行）..." onkeydown="onKey(event)"></textarea>
    <button id="sendBtn" class="primary" onclick="sendMsg()">发送</button>
  </div>
</footer>

<div id="apiModal" class="modal-bg" onclick="if(event.target===this)this.style.display='none'">
  <div class="modal">
    <div style="display:flex;justify-content:space-between;align-items:center;">
      <h3 style="margin:0;">🔌 OpenAI 兼容 API 直出信息</h3>
      <button onclick="document.getElementById('apiModal').style.display='none'">关闭</button>
    </div>
    <p style="color:var(--muted);font-size:13px;margin:8px 0;">此地址与当前网页共用 6006 端口，可直接填入 Cursor、Cherry Studio、OpenClaw、OpenAI SDK：</p>
    <div style="font-size:13px;"><b>Base URL</b>：<code id="apiBase"></code> <button onclick="copyText(document.getElementById('apiBase').textContent, this)">复制</button></div>
    <div style="font-size:13px;margin-top:6px;"><b>Model</b>：<code id="apiModel"></code> <button onclick="copyText(document.getElementById('apiModel').textContent, this)">复制</button></div>
    <div style="font-size:13px;margin-top:6px;"><b>API Key</b>：<code id="apiKeyHint">EMPTY（未设密码时随便填）</code></div>
    <div class="codebox" id="curlBox"></div>
    <button class="primary" onclick="copyText(document.getElementById('curlBox').textContent, this)">复制 cURL 测试命令</button>
  </div>
</div>

<script>
let messages = [];
let modelName = "Qwen4-35B-A3B-NVFP4";
let hasKey = false;
let pendingImg = null;
let abortCtrl = null;

async function pollState() {
  try {
    const r = await fetch("/api/state");
    const d = await r.json();
    modelName = d.model || modelName;
    hasKey = !!d.has_api_key;
    document.getElementById("gpuPill").textContent = d.gpu || "GPU";
    const pill = document.getElementById("statusPill");
    const banner = document.getElementById("bootBanner");
    if (d.ready) {
      pill.textContent = "● 运行中";
      pill.className = "pill ok";
      banner.style.display = "none";
      return;
    } else {
      pill.textContent = "⏳ 模型加载中";
      pill.className = "pill";
      banner.style.display = "block";
      document.getElementById("bootLog").textContent = d.log_tail || "启动中...";
    }
  } catch (e) {}
  setTimeout(pollState, 3000);
}
pollState();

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
  document.getElementById("apiBase").textContent = base;
  document.getElementById("apiModel").textContent = modelName;
  document.getElementById("apiKeyHint").textContent = hasKey ? "请填你启动时设置的 QWEN4_API_KEY" : "EMPTY（无需 Key，客户端随便填一个词即可）";
  document.getElementById("curlBox").textContent =
`curl ${base}/chat/completions \\
  -H "Content-Type: application/json" \\
  -H "Authorization: Bearer EMPTY" \\
  -d '{"model":"${modelName}","messages":[{"role":"user","content":"你好，报一下你的名字"}],"reasoning_effort":"low"}'`;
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
  const payload = {
    model: modelName,
    messages,
    stream: true,
    stream_options: { include_usage: true },
    temperature: effort === "off" ? 0.6 : 1.0,
    top_p: effort === "off" ? 0.8 : 0.95,
    max_tokens: 4096,
    reasoning_effort: effort === "off" ? "low" : effort,
    chat_template_kwargs: { enable_thinking: effort !== "off" },
  };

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
            const liveTok = exactTok || Math.max(chunkHits, Math.round((fullReason.length + fullContent.length) / 3.4));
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
    const outTok = exactTok || Math.max(chunkHits, Math.round((fullReason.length + fullContent.length) / 2.0));
    const ttftMs = firstTok ? Math.round(firstTok - t0) : 0;
    const decodeSec = Math.max((t1 - (firstTok || t0)) / 1000, 0.001);
    const finalTps = (outTok / decodeSec).toFixed(1);
    mDiv.textContent = `⚡ ${finalTps} tok/s  |  首字 ${ttftMs} ms  |  输出 ${outTok} tokens  |  总耗时 ${((t1 - t0)/1000).toFixed(2)}s`;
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
