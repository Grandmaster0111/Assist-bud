"""
Voice Assistant — Web App
-------------------------
Run:  python app.py
Open: http://localhost:8000

Install:
    pip install fastapi uvicorn python-multipart groq google-generativeai faster-whisper edge-tts numpy
    sudo apt install ffmpeg -y
"""

import os, json, asyncio, subprocess, threading
from contextlib import asynccontextmanager
from typing import Optional

import numpy as np
import uvicorn
from fastapi import FastAPI, UploadFile, File, Query
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse

# ── Default settings ─────────────────────────────────────────────────────────
settings = {
    # ── AI backend ────────────────────────────────────────────────────────────
    "ai_backend":      "groq",                   # "groq" | "gemini"
    "groq_api_key":    os.getenv("GROQ_API_KEY", ""),
    "groq_model":      "llama-3.1-8b-instant",   # fastest
    "gemini_api_key":  os.getenv("GEMINI_API_KEY", ""),
    "gemini_model":    "gemini-2.0-flash",
    "system_prompt":   "You are a helpful voice assistant. Your response will be read aloud. Never use markdown, bullet points, or special symbols. Use natural spoken language only.",
    "max_tokens":      200,
    # ── STT ───────────────────────────────────────────────────────────────────
    "whisper_size":    "base",
    "whisper_lang":    "en",
    # ── TTS ───────────────────────────────────────────────────────────────────
    "tts_voice":       "en-US-AriaNeural",
    "tts_speed":       "+0%",
    "tts_pitch":       "+0Hz",
    "auto_speak":      True,
}

_whisper_model  = None
_gemini_chat    = None
_gemini_genai   = None
_groq_client    = None
_groq_history   = []   # Groq is stateless — we maintain history manually


# ── Whisper ───────────────────────────────────────────────────────────────────
def _load_whisper():
    global _whisper_model
    if _whisper_model is None:
        from faster_whisper import WhisperModel
        print(f"Loading Whisper '{settings['whisper_size']}'...", flush=True)
        _whisper_model = WhisperModel(settings["whisper_size"], device="cpu", compute_type="int8")
        print("Whisper ready ✓", flush=True)
    return _whisper_model


# ── Gemini ────────────────────────────────────────────────────────────────────
def _init_gemini() -> bool:
    global _gemini_chat, _gemini_genai
    api_key = settings.get("gemini_api_key", "")
    if not api_key:
        return False
    try:
        import google.generativeai as genai
        genai.configure(api_key=api_key)
        _gemini_genai = genai.GenerativeModel(
            model_name=settings["gemini_model"],
            system_instruction=settings["system_prompt"],
        )
        _gemini_chat = _gemini_genai.start_chat(history=[])
        print("Gemini ready ✓", flush=True)
        return True
    except Exception as e:
        print(f"Gemini init error: {e}", flush=True)
        return False


# ── Groq ─────────────────────────────────────────────────────────────────────
def _init_groq() -> bool:
    global _groq_client
    api_key = settings.get("groq_api_key", "")
    if not api_key:
        return False
    try:
        from groq import Groq
        _groq_client = Groq(api_key=api_key)
        # Quick test call to verify key
        _groq_client.models.list()
        print("Groq ready ✓", flush=True)
        return True
    except Exception as e:
        print(f"Groq init error: {e}", flush=True)
        _groq_client = None
        return False


# ── Audio conversion (browser webm → numpy via ffmpeg) ───────────────────────
def _convert_audio(audio_bytes: bytes) -> Optional[np.ndarray]:
    try:
        result = subprocess.run(
            ["ffmpeg", "-i", "pipe:0", "-ar", "16000", "-ac", "1", "-f", "f32le", "-"],
            input=audio_bytes, capture_output=True, timeout=30,
        )
        if result.returncode != 0 or len(result.stdout) == 0:
            return None
        return np.frombuffer(result.stdout, dtype=np.float32)
    except Exception:
        return None


# ── App lifecycle ─────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    threading.Thread(target=_load_whisper, daemon=True).start()
    backend = settings["ai_backend"]
    if backend == "groq" and settings["groq_api_key"]:
        threading.Thread(target=_init_groq, daemon=True).start()
    elif backend == "gemini" and settings["gemini_api_key"]:
        threading.Thread(target=_init_gemini, daemon=True).start()
    yield


app = FastAPI(lifespan=lifespan)


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/")
async def index():
    return HTMLResponse(HTML)


@app.get("/api/status")
async def status():
    backend = settings["ai_backend"]
    if backend == "groq":
        ai_ready   = _groq_client  is not None
        has_key    = bool(settings.get("groq_api_key"))
    else:
        ai_ready   = _gemini_chat  is not None
        has_key    = bool(settings.get("gemini_api_key"))
    return JSONResponse({
        "whisper_ready": _whisper_model is not None,
        "ai_ready":      ai_ready,
        "has_api_key":   has_key,
        "ai_backend":    backend,
    })


@app.post("/api/transcribe")
async def transcribe(audio: UploadFile = File(...)):
    raw = await audio.read()
    audio_np = _convert_audio(raw)
    if audio_np is None:
        return JSONResponse({"text": "", "error": "Audio conversion failed — is ffmpeg installed?"})
    model = _load_whisper()
    segments, _ = model.transcribe(
        audio_np, beam_size=5,
        language=settings["whisper_lang"],
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 300},
    )
    text = " ".join(s.text.strip() for s in segments).strip()
    return JSONResponse({"text": text})


@app.get("/api/chat/stream")
async def chat_stream(message: str = Query(...)):

    # ── Groq ──────────────────────────────────────────────────────────────────
    if settings["ai_backend"] == "groq":
        if not _groq_client:
            if not _init_groq():
                async def no_groq():
                    yield f"data: {json.dumps({'error': 'No Groq API key. Open Settings → get free key at console.groq.com'})}\n\n"
                return StreamingResponse(no_groq(), media_type="text/event-stream")

        async def groq_stream():
            _groq_history.append({"role": "user", "content": message})
            try:
                stream = _groq_client.chat.completions.create(
                    model=settings["groq_model"],
                    max_tokens=settings["max_tokens"],
                    messages=[
                        {"role": "system", "content": settings["system_prompt"]},
                        *_groq_history,
                    ],
                    stream=True,
                )
                full = ""
                for chunk in stream:
                    t = chunk.choices[0].delta.content
                    if t:
                        full += t
                        yield f"data: {json.dumps({'text': t})}\n\n"
                        await asyncio.sleep(0)
                _groq_history.append({"role": "assistant", "content": full})
                yield f"data: {json.dumps({'done': True, 'full': full})}\n\n"
            except Exception as e:
                _groq_history.pop()   # remove failed user message
                yield f"data: {json.dumps({'error': str(e)})}\n\n"

        return StreamingResponse(
            groq_stream(), media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # ── Gemini ────────────────────────────────────────────────────────────────
    async def no_key():
        yield f"data: {json.dumps({'error': 'No Gemini API key. Open Settings and add your key.'})}\n\n"

    if not _gemini_chat:
        if not _init_gemini():
            return StreamingResponse(no_key(), media_type="text/event-stream")

    async def gemini_stream():
        try:
            response = _gemini_chat.send_message(message, stream=True)
            full = ""
            for chunk in response:
                try:
                    t = chunk.text
                    if t:
                        full += t
                        yield f"data: {json.dumps({'text': t})}\n\n"
                        await asyncio.sleep(0)
                except Exception:
                    pass
            yield f"data: {json.dumps({'done': True, 'full': full})}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'error': str(e)})}\n\n"

    return StreamingResponse(
        gemini_stream(), media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/speak")
async def speak(text: str = Query(...)):
    import edge_tts, io
    from fastapi.responses import Response

    try:
        communicate = edge_tts.Communicate(
            text,
            settings["tts_voice"],
            rate=settings["tts_speed"],
            pitch=settings["tts_pitch"],
        )
        buf = io.BytesIO()
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                buf.write(chunk["data"])

        audio_bytes = buf.getvalue()
        if not audio_bytes:
            return JSONResponse({"error": "TTS returned no audio"}, status_code=500)

        return Response(
            content=audio_bytes,
            media_type="audio/mpeg",
            headers={
                "Content-Length":    str(len(audio_bytes)),
                "Accept-Ranges":     "bytes",
                "Cache-Control":     "no-cache",
            },
        )
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@app.get("/api/settings")
async def get_settings():
    out = dict(settings)
    out["groq_api_key"]   = "••••" if settings["groq_api_key"]   else ""
    out["gemini_api_key"] = "••••" if settings["gemini_api_key"] else ""
    out["has_groq_key"]   = bool(settings["groq_api_key"])
    out["has_gemini_key"] = bool(settings["gemini_api_key"])
    return JSONResponse(out)


@app.post("/api/settings")
async def save_settings(data: dict):
    global _gemini_chat, _gemini_genai, _whisper_model, _groq_client, _groq_history

    old_ws      = settings.get("whisper_size")
    old_backend = settings.get("ai_backend")

    # Don't overwrite saved keys with masked placeholders
    for key in ("groq_api_key", "gemini_api_key"):
        if key in data and data[key].startswith("••"):
            data.pop(key)

    settings.update(data)

    # Reinit AI backend if anything changed
    new_backend = settings.get("ai_backend")
    if new_backend == "groq":
        _groq_client  = None
        if settings.get("groq_api_key"):
            ok = _init_groq()
            if not ok:
                return JSONResponse({"ok": False, "error": "Groq key invalid — check console.groq.com"})
    else:
        _gemini_chat  = None
        _gemini_genai = None
        if settings.get("gemini_api_key"):
            ok = _init_gemini()
            if not ok:
                return JSONResponse({"ok": False, "error": "Gemini key invalid — check aistudio.google.com"})

    # Reload Whisper if model size changed
    if settings.get("whisper_size") != old_ws:
        _whisper_model = None
        threading.Thread(target=_load_whisper, daemon=True).start()

    return JSONResponse({"ok": True})


@app.post("/api/clear")
async def clear():
    global _gemini_chat, _groq_history
    if _gemini_chat:
        _gemini_chat.history.clear()
    _groq_history.clear()
    return JSONResponse({"ok": True})


# ── HTML ──────────────────────────────────────────────────────────────────────
HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>AI Voice Assistant</title>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap" rel="stylesheet">
<style>
*{box-sizing:border-box;margin:0;padding:0}
:root{
  --bg:#07070f;--s1:#0f0f1e;--s2:#161628;--s3:#1e1e35;
  --border:rgba(99,102,241,.15);--border2:rgba(99,102,241,.3);
  --accent:#6366f1;--accent2:#818cf8;
  --text:#e2e8f0;--muted:#64748b;--muted2:#94a3b8;
  --user-bg:#1e1b4b;--ai-bg:#0f0f1e;
  --green:#10b981;--red:#ef4444;--yellow:#f59e0b;
  --radius:12px;--radius-sm:8px;
}
html,body{height:100%;background:var(--bg);color:var(--text);font-family:'Inter',sans-serif;font-size:15px;line-height:1.6}
#app{display:flex;flex-direction:column;height:100vh;max-width:860px;margin:0 auto}

/* Header */
header{display:flex;align-items:center;padding:14px 20px;border-bottom:1px solid var(--border);gap:12px;flex-shrink:0}
.logo{display:flex;align-items:center;gap:10px;flex:1}
.logo-icon{width:32px;height:32px;background:var(--accent);border-radius:50%;display:flex;align-items:center;justify-content:center}
.logo-icon svg{width:18px;height:18px;fill:white}
h1{font-size:16px;font-weight:600;letter-spacing:-.3px}
.status-bar{display:flex;gap:8px}
.dot{display:flex;align-items:center;gap:5px;font-size:12px;color:var(--muted);padding:4px 10px;background:var(--s2);border-radius:20px;border:1px solid var(--border)}
.dot-circle{width:7px;height:7px;border-radius:50%;background:var(--muted)}
.dot.ok .dot-circle{background:var(--green)}
.dot.err .dot-circle{background:var(--red)}
.dot.loading .dot-circle{background:var(--yellow);animation:pulse 1s ease-in-out infinite}
@keyframes pulse{0%,100%{opacity:.4}50%{opacity:1}}
.btn-icon{background:var(--s2);border:1px solid var(--border);color:var(--muted2);border-radius:var(--radius-sm);padding:7px 12px;cursor:pointer;font-size:13px;font-family:inherit;display:flex;align-items:center;gap:6px;transition:all .15s}
.btn-icon:hover{background:var(--s3);color:var(--text);border-color:var(--border2)}

/* Chat */
#chat{flex:1;overflow-y:auto;padding:20px;display:flex;flex-direction:column;gap:16px;scroll-behavior:smooth}
#chat::-webkit-scrollbar{width:4px}
#chat::-webkit-scrollbar-track{background:transparent}
#chat::-webkit-scrollbar-thumb{background:var(--s3);border-radius:4px}
.msg{display:flex;gap:10px;max-width:80%;animation:fadein .2s ease}
@keyframes fadein{from{opacity:0;transform:translateY(6px)}to{opacity:1;transform:none}}
.msg.user{align-self:flex-end;flex-direction:row-reverse}
.msg.ai{align-self:flex-start}
.avatar{width:32px;height:32px;border-radius:50%;flex-shrink:0;display:flex;align-items:center;justify-content:center;font-size:13px;font-weight:600}
.msg.user .avatar{background:var(--accent);color:white}
.msg.ai .avatar{background:var(--s3);color:var(--muted2)}
.bubble{padding:10px 14px;border-radius:var(--radius);font-size:14px;line-height:1.65;max-width:100%}
.msg.user .bubble{background:var(--user-bg);border:1px solid rgba(99,102,241,.3);border-bottom-right-radius:4px}
.msg.ai .bubble{background:var(--ai-bg);border:1px solid var(--border);border-bottom-left-radius:4px}
.bubble .ts{font-size:11px;color:var(--muted);margin-top:6px;display:block}
.typing-dots{display:flex;gap:5px;padding:4px 0}
.typing-dots span{width:7px;height:7px;background:var(--muted);border-radius:50%;animation:bounce .9s ease-in-out infinite}
.typing-dots span:nth-child(2){animation-delay:.15s}
.typing-dots span:nth-child(3){animation-delay:.3s}
@keyframes bounce{0%,80%,100%{transform:translateY(0)}40%{transform:translateY(-6px)}}
.msg.ai .play-btn{margin-top:8px;background:var(--s3);border:1px solid var(--border);color:var(--muted2);border-radius:6px;padding:4px 10px;font-size:12px;cursor:pointer;font-family:inherit;display:inline-flex;align-items:center;gap:5px;transition:all .15s}
.msg.ai .play-btn:hover{color:var(--accent);border-color:var(--border2)}
.empty{text-align:center;color:var(--muted);padding:60px 20px}
.empty svg{width:48px;height:48px;margin-bottom:16px;opacity:.3}
.empty p{font-size:14px}

/* Input area */
#input-area{padding:16px 20px;border-top:1px solid var(--border);flex-shrink:0}
.input-row{display:flex;gap:10px;align-items:flex-end}
#msg-input{flex:1;background:var(--s2);border:1px solid var(--border);border-radius:var(--radius);padding:11px 16px;color:var(--text);font-family:inherit;font-size:14px;resize:none;min-height:44px;max-height:140px;transition:border .15s;overflow:hidden}
#msg-input:focus{outline:none;border-color:var(--border2)}
#msg-input::placeholder{color:var(--muted)}
.mic-btn{width:44px;height:44px;border-radius:50%;background:var(--s2);border:1px solid var(--border);color:var(--muted2);cursor:pointer;display:flex;align-items:center;justify-content:center;transition:all .15s;flex-shrink:0}
.mic-btn:hover{background:var(--s3);color:var(--text)}
.mic-btn.recording{background:var(--red);border-color:var(--red);color:white;animation:micpulse 1s ease infinite}
@keyframes micpulse{0%,100%{box-shadow:0 0 0 0 rgba(239,68,68,.4)}50%{box-shadow:0 0 0 8px rgba(239,68,68,0)}}
.send-btn{height:44px;padding:0 18px;background:var(--accent);border:none;border-radius:var(--radius);color:white;font-family:inherit;font-size:14px;font-weight:500;cursor:pointer;display:flex;align-items:center;gap:6px;transition:all .15s;flex-shrink:0}
.send-btn:hover{background:var(--accent2)}
.send-btn:disabled{opacity:.5;cursor:not-allowed}
.hint{font-size:12px;color:var(--muted);margin-top:8px}

/* Waveform (shown while recording) */
.waveform{display:none;align-items:center;justify-content:center;gap:4px;height:44px}
.waveform.active{display:flex}
.wave-bar{width:3px;background:var(--red);border-radius:2px;transform-origin:center;animation:wave .7s ease-in-out infinite}
.wave-bar:nth-child(1){height:12px;animation-delay:0s}
.wave-bar:nth-child(2){height:24px;animation-delay:.1s}
.wave-bar:nth-child(3){height:32px;animation-delay:.2s}
.wave-bar:nth-child(4){height:24px;animation-delay:.3s}
.wave-bar:nth-child(5){height:12px;animation-delay:.4s}
@keyframes wave{0%,100%{transform:scaleY(.4)}50%{transform:scaleY(1)}}

/* Settings panel */
#overlay{display:none;position:fixed;inset:0;background:rgba(0,0,0,.5);z-index:10;backdrop-filter:blur(2px)}
#overlay.open{display:block}
#settings-panel{position:fixed;top:0;right:0;bottom:0;width:380px;background:var(--s1);border-left:1px solid var(--border);z-index:11;overflow-y:auto;transform:translateX(100%);transition:transform .25s ease;display:flex;flex-direction:column}
#settings-panel.open{transform:none}
#settings-panel::-webkit-scrollbar{width:4px}
#settings-panel::-webkit-scrollbar-thumb{background:var(--s3);border-radius:4px}
.panel-header{display:flex;align-items:center;justify-content:space-between;padding:18px 20px;border-bottom:1px solid var(--border);position:sticky;top:0;background:var(--s1)}
.panel-header h2{font-size:15px;font-weight:600}
.close-btn{background:none;border:none;color:var(--muted2);cursor:pointer;padding:4px;border-radius:6px;font-size:18px;line-height:1;transition:color .15s}
.close-btn:hover{color:var(--text)}
.panel-body{padding:20px;display:flex;flex-direction:column;gap:24px}
.settings-section{display:flex;flex-direction:column;gap:14px}
.settings-section h3{font-size:12px;font-weight:600;text-transform:uppercase;letter-spacing:.8px;color:var(--muted);padding-bottom:8px;border-bottom:1px solid var(--border)}
.field{display:flex;flex-direction:column;gap:6px}
.field label{font-size:13px;color:var(--muted2);font-weight:500}
.field input,.field select,.field textarea{background:var(--s2);border:1px solid var(--border);border-radius:var(--radius-sm);padding:9px 12px;color:var(--text);font-family:inherit;font-size:13px;transition:border .15s;width:100%}
.field input:focus,.field select:focus,.field textarea:focus{outline:none;border-color:var(--border2)}
.field textarea{resize:vertical;min-height:80px;line-height:1.5}
.field select{cursor:pointer}
.field select option{background:var(--s1)}
.range-row{display:flex;align-items:center;gap:10px}
.range-row input[type=range]{flex:1;accent-color:var(--accent)}
.range-val{font-size:13px;color:var(--muted2);min-width:40px;text-align:right}
.toggle-row{display:flex;align-items:center;justify-content:space-between}
.toggle-row span{font-size:13px;color:var(--muted2)}
.toggle{position:relative;width:40px;height:22px;cursor:pointer}
.toggle input{opacity:0;width:0;height:0}
.slider-toggle{position:absolute;inset:0;background:var(--s3);border-radius:22px;transition:.25s}
.slider-toggle:before{content:'';position:absolute;height:16px;width:16px;left:3px;bottom:3px;background:var(--muted);border-radius:50%;transition:.25s}
input:checked+.slider-toggle{background:var(--accent)}
input:checked+.slider-toggle:before{transform:translateX(18px);background:white}
.panel-footer{padding:20px;border-top:1px solid var(--border);position:sticky;bottom:0;background:var(--s1)}
.save-btn{width:100%;background:var(--accent);border:none;border-radius:var(--radius);padding:11px;color:white;font-family:inherit;font-size:14px;font-weight:500;cursor:pointer;transition:background .15s}
.save-btn:hover{background:var(--accent2)}
.save-msg{font-size:12px;text-align:center;margin-top:8px;height:16px}
.save-msg.ok{color:var(--green)}
.save-msg.err{color:var(--red)}

/* Toast */
#toast{position:fixed;bottom:24px;left:50%;transform:translateX(-50%) translateY(20px);background:var(--s3);border:1px solid var(--border);border-radius:var(--radius);padding:10px 18px;font-size:13px;opacity:0;transition:all .25s;pointer-events:none;z-index:20;white-space:nowrap}
#toast.show{opacity:1;transform:translateX(-50%) translateY(0)}
</style>
</head>
<body>
<div id="app">

  <!-- Header -->
  <header>
    <div class="logo">
      <div class="logo-icon">
        <svg viewBox="0 0 24 24"><path d="M12 2a9 9 0 0 1 9 9c0 3.5-2 6.5-5 8.1V21a1 1 0 0 1-1 1h-6a1 1 0 0 1-1-1v-1.9C5 17.5 3 14.5 3 11a9 9 0 0 1 9-9zm0 2a7 7 0 1 0 0 14 7 7 0 0 0 0-14zm0 3a1 1 0 0 1 1 1v4l2.5 2.5a1 1 0 0 1-1.4 1.4L11 13.4V8a1 1 0 0 1 1-1z"/></svg>
      </div>
      <h1>Voice Assistant</h1>
    </div>
    <div class="status-bar">
      <div class="dot loading" id="dot-whisper" title="Whisper STT">
        <div class="dot-circle"></div>STT
      </div>
      <div class="dot loading" id="dot-ai" title="AI Backend">
        <div class="dot-circle"></div><span id="dot-ai-label">AI</span>
      </div>
    </div>
    <button class="btn-icon" onclick="clearChat()">
      <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="3 6 5 6 21 6"/><path d="M19 6l-1 14H6L5 6"/><path d="M10 11v6M14 11v6"/></svg>
      Clear
    </button>
    <button class="btn-icon" onclick="openSettings()">
      <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 0 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 0 1-2.83-2.83l.06-.06A1.65 1.65 0 0 0 4.68 15a1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 0 1 2.83-2.83l.06.06A1.65 1.65 0 0 0 9 4.68a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 0 1 2.83 2.83l-.06.06A1.65 1.65 0 0 0 19.4 9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z"/></svg>
      Settings
    </button>
  </header>

  <!-- Chat -->
  <div id="chat">
    <div class="empty" id="empty-state">
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">
        <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>
      </svg>
      <p>Type a message or press the mic button to speak</p>
    </div>
  </div>

  <!-- Input -->
  <div id="input-area">
    <div class="input-row">
      <textarea id="msg-input" rows="1" placeholder="Type a message..." onkeydown="handleKey(event)" oninput="autoResize(this)"></textarea>
      <div class="waveform" id="waveform">
        <div class="wave-bar"></div><div class="wave-bar"></div><div class="wave-bar"></div>
        <div class="wave-bar"></div><div class="wave-bar"></div>
      </div>
      <button class="mic-btn" id="mic-btn" onclick="toggleMic()" title="Click to record">
        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
          <path d="M12 1a3 3 0 0 0-3 3v8a3 3 0 0 0 6 0V4a3 3 0 0 0-3-3z"/>
          <path d="M19 10v2a7 7 0 0 1-14 0v-2M12 19v4M8 23h8"/>
        </svg>
      </button>
      <button class="send-btn" id="send-btn" onclick="sendMessage()">
        Send
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5">
          <line x1="22" y1="2" x2="11" y2="13"/><polygon points="22 2 15 22 11 13 2 9 22 2"/>
        </svg>
      </button>
    </div>
    <div class="hint">Enter to send &nbsp;·&nbsp; Shift+Enter for new line &nbsp;·&nbsp; mic icon to speak</div>
  </div>
</div>

<!-- Settings panel -->
<div id="overlay" onclick="closeSettings()"></div>
<div id="settings-panel">
  <div class="panel-header">
    <h2>Settings</h2>
    <button class="close-btn" onclick="closeSettings()">✕</button>
  </div>
  <div class="panel-body">

    <div class="settings-section">
      <h3>🤖 AI Backend</h3>
      <div class="field">
        <label>Backend</label>
        <select id="s-backend" onchange="toggleBackend(this.value)">
          <option value="groq">Groq — open source, fastest (recommended)</option>
          <option value="gemini">Google Gemini — smart, free tier</option>
        </select>
      </div>

      <div id="groq-fields">
        <div class="field">
          <label>Groq API Key</label>
          <input type="password" id="s-groq-key" placeholder="gsk_...  (free at console.groq.com)">
        </div>
        <div class="field">
          <label>Model</label>
          <select id="s-groq-model">
            <option value="llama-3.1-8b-instant">llama-3.1-8b-instant — fastest ⚡</option>
            <option value="llama-3.3-70b-versatile">llama-3.3-70b-versatile — smartest</option>
            <option value="llama3-70b-8192">llama3-70b-8192 — balanced</option>
            <option value="mixtral-8x7b-32768">mixtral-8x7b — long context</option>
            <option value="gemma2-9b-it">gemma2-9b — Google open model</option>
            <option value="llama-3.1-70b-versatile">llama-3.1-70b-versatile</option>
          </select>
        </div>
      </div>

      <div id="gemini-fields" style="display:none">
        <div class="field">
          <label>Gemini API Key</label>
          <input type="password" id="s-gemini-key" placeholder="AIza...  (free at aistudio.google.com)">
        </div>
        <div class="field">
          <label>Model</label>
          <select id="s-gemini-model">
            <option value="gemini-2.0-flash">gemini-2.0-flash (fast, free)</option>
            <option value="gemini-1.5-flash">gemini-1.5-flash</option>
            <option value="gemini-1.5-pro">gemini-1.5-pro (smarter)</option>
          </select>
        </div>
      </div>

      <div class="field">
        <label>System Prompt</label>
        <textarea id="s-prompt" rows="3"></textarea>
      </div>
      <div class="field">
        <label>Max Response Length (tokens)</label>
        <div class="range-row">
          <input type="range" id="s-max-tokens" min="50" max="500" step="10" oninput="document.getElementById('s-max-tokens-val').textContent=this.value">
          <span class="range-val" id="s-max-tokens-val">200</span>
        </div>
      </div>
    </div>

    <div class="settings-section">
      <h3>🎤 Voice Input</h3>
      <div class="field">
        <label>Whisper Model Size</label>
        <select id="s-whisper">
          <option value="tiny">tiny — fastest, least accurate (~40MB)</option>
          <option value="base">base — recommended (~150MB)</option>
          <option value="small">small — most accurate (~500MB)</option>
        </select>
      </div>
      <div class="field">
        <label>Language Code</label>
        <input type="text" id="s-lang" placeholder="en" maxlength="10">
      </div>
    </div>

    <div class="settings-section">
      <h3>🔊 Voice Output</h3>
      <div class="toggle-row">
        <span>Auto-speak responses</span>
        <label class="toggle">
          <input type="checkbox" id="s-auto-speak">
          <span class="slider-toggle"></span>
        </label>
      </div>
      <div class="field">
        <label>Voice</label>
        <select id="s-voice">
          <optgroup label="English (US) Female">
            <option value="en-US-AriaNeural">Aria — warm, conversational</option>
            <option value="en-US-JennyNeural">Jenny — friendly</option>
            <option value="en-US-MichelleNeural">Michelle — professional</option>
          </optgroup>
          <optgroup label="English (US) Male">
            <option value="en-US-GuyNeural">Guy — natural</option>
            <option value="en-US-DavisNeural">Davis — casual</option>
            <option value="en-US-EricNeural">Eric — clear</option>
          </optgroup>
          <optgroup label="English (GB)">
            <option value="en-GB-SoniaNeural">Sonia — British female</option>
            <option value="en-GB-RyanNeural">Ryan — British male</option>
            <option value="en-GB-LibbyNeural">Libby — British female</option>
          </optgroup>
          <optgroup label="English (AU / IN)">
            <option value="en-AU-NatashaNeural">Natasha — Australian female</option>
            <option value="en-AU-WilliamNeural">William — Australian male</option>
            <option value="en-IN-NeerjaNeural">Neerja — Indian female</option>
          </optgroup>
        </select>
      </div>
      <div class="field">
        <label>Speaking Speed</label>
        <div class="range-row">
          <input type="range" id="s-speed" min="-50" max="50" step="5" value="0"
            oninput="document.getElementById('s-speed-val').textContent=(this.value>0?'+':'')+this.value+'%'">
          <span class="range-val" id="s-speed-val">+0%</span>
        </div>
      </div>
      <div class="field">
        <label>Pitch</label>
        <div class="range-row">
          <input type="range" id="s-pitch" min="-20" max="20" step="2" value="0"
            oninput="document.getElementById('s-pitch-val').textContent=(this.value>0?'+':'')+this.value+'Hz'">
          <span class="range-val" id="s-pitch-val">+0Hz</span>
        </div>
      </div>
    </div>

  </div>
  <div class="panel-footer">
    <button class="save-btn" onclick="saveSettings()">Save Settings</button>
    <div class="save-msg" id="save-msg"></div>
  </div>
</div>

<!-- Toast -->
<div id="toast"></div>

<script>
let isRecording = false;
let mediaRecorder = null;
let audioChunks = [];
let currentAudio = null;
let appSettings = {};

// ── Status polling ────────────────────────────────────────────────────────────
async function pollStatus() {
  try {
    const r = await fetch('/api/status');
    const s = await r.json();
    const dw = document.getElementById('dot-whisper');
    const da = document.getElementById('dot-ai');
    const dl = document.getElementById('dot-ai-label');
    dw.className = 'dot ' + (s.whisper_ready ? 'ok' : 'loading');
    da.className = 'dot ' + (s.ai_ready ? 'ok' : s.has_api_key ? 'loading' : 'err');
    if (dl) dl.textContent = s.ai_backend === 'groq' ? 'Groq' : 'Gemini';
  } catch(e) {}
}
pollStatus();
setInterval(pollStatus, 3000);

// ── Chat ──────────────────────────────────────────────────────────────────────
function now() {
  return new Date().toLocaleTimeString([], {hour:'2-digit', minute:'2-digit'});
}

function addMessage(role, content, msgId) {
  const empty = document.getElementById('empty-state');
  if (empty) empty.remove();

  const chat = document.getElementById('chat');
  const div = document.createElement('div');
  div.className = 'msg ' + role;
  if (msgId) div.id = msgId;

  const avatar = document.createElement('div');
  avatar.className = 'avatar';
  avatar.textContent = role === 'user' ? 'U' : 'AI';

  const bubble = document.createElement('div');
  bubble.className = 'bubble';

  if (role === 'ai' && content === '__typing__') {
    bubble.innerHTML = '<div class="typing-dots"><span></span><span></span><span></span></div>';
  } else {
    bubble.textContent = content;
    const ts = document.createElement('span');
    ts.className = 'ts';
    ts.textContent = now();
    bubble.appendChild(ts);
    if (role === 'ai') {
      const playBtn = document.createElement('button');
      playBtn.className = 'play-btn';
      playBtn.innerHTML = '&#9654; Replay';
      playBtn.onclick = () => playTTS(content);
      bubble.appendChild(playBtn);
    }
  }

  div.appendChild(avatar);
  div.appendChild(bubble);
  chat.appendChild(div);
  chat.scrollTop = chat.scrollHeight;
  return div;
}

async function sendMessage() {
  const input = document.getElementById('msg-input');
  const text = input.value.trim();
  if (!text) return;

  input.value = '';
  autoResize(input);
  document.getElementById('send-btn').disabled = true;

  addMessage('user', text);
  const typingId = 'typing-' + Date.now();
  addMessage('ai', '__typing__', typingId);

  try {
    const resp = await fetch('/api/chat/stream?message=' + encodeURIComponent(text));
    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let full = '';
    let firstChunk = true;
    let aiMsgEl = null;

    while (true) {
      const {done, value} = await reader.read();
      if (done) break;
      const lines = decoder.decode(value).split('\\n');
      for (const line of lines) {
        if (!line.startsWith('data: ')) continue;
        try {
          const data = JSON.parse(line.slice(6));
          if (data.error) {
            document.getElementById(typingId)?.remove();
            addMessage('ai', 'Error: ' + data.error);
            return;
          }
          if (data.text) {
            if (firstChunk) {
              document.getElementById(typingId)?.remove();
              aiMsgEl = addMessage('ai', '');
              firstChunk = false;
            }
            full += data.text;
            if (aiMsgEl) {
              const bubble = aiMsgEl.querySelector('.bubble');
              const ts = bubble.querySelector('.ts');
              const pb = bubble.querySelector('.play-btn');
              bubble.childNodes.forEach(n => { if(n.nodeType===3) n.remove(); });
              bubble.insertBefore(document.createTextNode(full), ts || pb || null);
            }
            document.getElementById('chat').scrollTop = 999999;
          }
          if (data.done && appSettings.auto_speak && full) {
            playTTS(full);
          }
        } catch(e) {}
      }
    }
  } catch(e) {
    document.getElementById(typingId)?.remove();
    addMessage('ai', 'Connection error. Is the server running?');
  } finally {
    document.getElementById('send-btn').disabled = false;
  }
}

function handleKey(e) {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    sendMessage();
  }
}

function autoResize(el) {
  el.style.height = 'auto';
  el.style.height = Math.min(el.scrollHeight, 140) + 'px';
}

async function clearChat() {
  await fetch('/api/clear', {method:'POST'});
  const chat = document.getElementById('chat');
  chat.innerHTML = '<div class="empty" id="empty-state"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg><p>Type a message or press the mic button to speak</p></div>';
  showToast('Chat cleared');
}

// ── TTS ───────────────────────────────────────────────────────────────────────
function playTTS(text) {
  if (currentAudio) { currentAudio.pause(); currentAudio.src = ''; currentAudio = null; }
  fetch('/api/speak?text=' + encodeURIComponent(text))
    .then(r => {
      if (!r.ok) throw new Error('TTS request failed (' + r.status + ')');
      return r.blob();
    })
    .then(blob => {
      const url = URL.createObjectURL(blob);
      currentAudio = new Audio(url);
      currentAudio.onended = () => URL.revokeObjectURL(url);
      currentAudio.onerror = (e) => showToast('Playback error — check browser audio permissions');
      return currentAudio.play();
    })
    .catch(e => showToast('Audio error: ' + e.message));
}

// ── Mic recording ─────────────────────────────────────────────────────────────
async function toggleMic() {
  if (isRecording) {
    stopRecording();
  } else {
    await startRecording();
  }
}

async function startRecording() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({audio: true});
    audioChunks = [];
    mediaRecorder = new MediaRecorder(stream);
    mediaRecorder.ondataavailable = e => audioChunks.push(e.data);
    mediaRecorder.onstop = async () => {
      stream.getTracks().forEach(t => t.stop());
      await processAudio();
    };
    mediaRecorder.start();
    isRecording = true;

    const btn = document.getElementById('mic-btn');
    const wf = document.getElementById('waveform');
    const inp = document.getElementById('msg-input');
    btn.classList.add('recording');
    btn.title = 'Click to stop recording';
    wf.classList.add('active');
    inp.style.display = 'none';
  } catch(e) {
    showToast('Mic error: ' + e.message);
  }
}

function stopRecording() {
  if (mediaRecorder?.state === 'recording') mediaRecorder.stop();
  isRecording = false;
  const btn = document.getElementById('mic-btn');
  const wf = document.getElementById('waveform');
  const inp = document.getElementById('msg-input');
  btn.classList.remove('recording');
  btn.title = 'Click to record';
  wf.classList.remove('active');
  inp.style.display = '';
}

async function processAudio() {
  showToast('Transcribing...');
  try {
    const blob = new Blob(audioChunks, {type: 'audio/webm'});
    const form = new FormData();
    form.append('audio', blob, 'rec.webm');
    const r = await fetch('/api/transcribe', {method:'POST', body: form});
    const data = await r.json();
    if (data.error) { showToast('STT error: ' + data.error); return; }
    if (data.text) {
      document.getElementById('msg-input').value = data.text;
      autoResize(document.getElementById('msg-input'));
      showToast('Got: "' + data.text + '"');
      sendMessage();
    } else {
      showToast('Nothing heard — try again');
    }
  } catch(e) {
    showToast('Transcription failed');
  }
}

// ── Settings ──────────────────────────────────────────────────────────────────
async function openSettings() {
  const r = await fetch('/api/settings');
  const s = await r.json();
  appSettings = s;

  document.getElementById('s-backend').value    = s.ai_backend || 'groq';
  toggleBackend(s.ai_backend || 'groq');

  document.getElementById('s-groq-key').value   = '';
  document.getElementById('s-groq-key').placeholder = s.has_groq_key ? '(key saved — paste new to change)' : 'gsk_...  (free at console.groq.com)';
  document.getElementById('s-groq-model').value = s.groq_model || 'llama-3.1-8b-instant';

  document.getElementById('s-gemini-key').value = '';
  document.getElementById('s-gemini-key').placeholder = s.has_gemini_key ? '(key saved — paste new to change)' : 'AIza...  (free at aistudio.google.com)';
  document.getElementById('s-gemini-model').value = s.gemini_model || 'gemini-2.0-flash';

  document.getElementById('s-prompt').value      = s.system_prompt;
  document.getElementById('s-max-tokens').value  = s.max_tokens;
  document.getElementById('s-max-tokens-val').textContent = s.max_tokens;
  document.getElementById('s-whisper').value     = s.whisper_size;
  document.getElementById('s-lang').value        = s.whisper_lang;
  document.getElementById('s-auto-speak').checked = s.auto_speak;
  document.getElementById('s-voice').value       = s.tts_voice;

  const spd = parseInt(s.tts_speed) || 0;
  document.getElementById('s-speed').value = spd;
  document.getElementById('s-speed-val').textContent = (spd>0?'+':'')+spd+'%';

  const ptch = parseInt(s.tts_pitch) || 0;
  document.getElementById('s-pitch').value = ptch;
  document.getElementById('s-pitch-val').textContent = (ptch>0?'+':'')+ptch+'Hz';

  document.getElementById('settings-panel').classList.add('open');
  document.getElementById('overlay').classList.add('open');
  document.getElementById('save-msg').textContent = '';
}

function toggleBackend(val) {
  document.getElementById('groq-fields').style.display   = val === 'groq'   ? '' : 'none';
  document.getElementById('gemini-fields').style.display = val === 'gemini' ? '' : 'none';
}

function closeSettings() {
  document.getElementById('settings-panel').classList.remove('open');
  document.getElementById('overlay').classList.remove('open');
}

async function saveSettings() {
  const spd  = parseInt(document.getElementById('s-speed').value) || 0;
  const ptch = parseInt(document.getElementById('s-pitch').value) || 0;
  const backend   = document.getElementById('s-backend').value;
  const groqKey   = document.getElementById('s-groq-key').value.trim();
  const geminiKey = document.getElementById('s-gemini-key').value.trim();

  const data = {
    ai_backend:    backend,
    groq_model:    document.getElementById('s-groq-model').value,
    gemini_model:  document.getElementById('s-gemini-model').value,
    system_prompt: document.getElementById('s-prompt').value.trim(),
    max_tokens:    parseInt(document.getElementById('s-max-tokens').value),
    whisper_size:  document.getElementById('s-whisper').value,
    whisper_lang:  document.getElementById('s-lang').value.trim() || 'en',
    auto_speak:    document.getElementById('s-auto-speak').checked,
    tts_voice:     document.getElementById('s-voice').value,
    tts_speed:     (spd  >= 0 ? '+' : '') + spd  + '%',
    tts_pitch:     (ptch >= 0 ? '+' : '') + ptch + 'Hz',
  };
  if (groqKey)   data.groq_api_key   = groqKey;
  if (geminiKey) data.gemini_api_key = geminiKey;

  appSettings = {...appSettings, ...data};

  const msg = document.getElementById('save-msg');
  const btn = document.querySelector('.save-btn');
  btn.disabled = true;
  btn.textContent = 'Saving...';

  try {
    const r = await fetch('/api/settings', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(data),
    });
    const res = await r.json();
    if (res.ok) {
      msg.textContent = 'Saved successfully ✓';
      msg.className = 'save-msg ok';
      pollStatus();
      setTimeout(closeSettings, 1200);
    } else {
      msg.textContent = res.error || 'Save failed';
      msg.className = 'save-msg err';
    }
  } catch(e) {
    msg.textContent = 'Network error';
    msg.className = 'save-msg err';
  } finally {
    btn.disabled = false;
    btn.textContent = 'Save Settings';
  }
}

// ── Toast ─────────────────────────────────────────────────────────────────────
let toastTimer;
function showToast(msg) {
  const t = document.getElementById('toast');
  t.textContent = msg;
  t.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => t.classList.remove('show'), 2800);
}

// Init
document.getElementById('msg-input').focus();
</script>
</body>
</html>"""

# ── Run ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 52)
    print("  AI Voice Assistant — Web UI")
    print("  Open: http://localhost:8000")
    print("  Stop: Ctrl+C")
    print("=" * 52)
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="warning")