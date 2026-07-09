"""
claude_voice.py — Voice Assistant
----------------------------------
Speak → Whisper STT → Gemini AI → Edge TTS (no pauses)

Fixes:
  - No more pauses at '.' — full response spoken in ONE TTS call
  - Gemini 2.0 Flash added (free, fast, smart)
  - Ollama kept as offline fallback

One-time setup:
    pip install google-generativeai faster-whisper sounddevice edge-tts openai numpy
    sudo apt install espeak mpg123 -y

    Get free Gemini API key (no credit card):
    https://aistudio.google.com/app/apikey

    export GEMINI_API_KEY="your-key-here"

Usage:
    python claude_voice.py
"""

import re
import sys
import os
import queue
import asyncio
import subprocess
import threading
import time
import select

import numpy as np
import sounddevice as sd


# ─────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────

# ── AI Backend ────────────────────────────────
AI_BACKEND     = "gemini"          # "gemini" (free, smart) | "ollama" (offline)
GEMINI_MODEL   = "gemini-2.0-flash"  # gemini-2.0-flash | gemini-1.5-flash
OLLAMA_MODEL   = "llama3.2:1b"
OLLAMA_URL     = "http://localhost:11434/v1"
MAX_TOKENS     = 200

# ── STT (faster-whisper) ──────────────────────
WHISPER_SIZE   = "base"      # tiny | base | small
WHISPER_LANG   = "en"
SILENCE_SEC    = 1.2         # seconds silence → stop recording
SPEECH_THRESH  = 0.025       # mic sensitivity (raise if too noisy, lower if not hearing you)
SAMPLE_RATE    = 16000
BLOCK_SIZE     = 1024

# ── TTS ───────────────────────────────────────
TTS_ENGINE     = "edge"      # "edge" (human, needs internet) | "espeak" (offline)
EDGE_VOICE     = "en-US-AriaNeural"
# Male: "en-US-GuyNeural"  British: "en-GB-SoniaNeural"
ESPEAK_RATE    = 175
ESPEAK_PITCH   = 50
ESPEAK_VOL     = 170

SYSTEM_PROMPT  = """\
You are a helpful voice assistant.
Reply in 1-3 short plain spoken sentences only. Your response will be read aloud.
Never use markdown, bullet points, numbered lists, headers, or special symbols.
No asterisks, no hyphens as bullets. Plain natural sentences only."""
# ─────────────────────────────────────────────


# ── Runtime state ─────────────────────────────
stream_mode      = True
voice_mode       = False
is_speaking      = threading.Event()
_stop_recording  = threading.Event()
_whisper_model   = None
_gemini_chat     = None
_ollama_client   = None
_tts_q           = queue.Queue()


# ── Pre-warm audio (first word cutoff fix) ────────────────────────────────────
def _prewarm():
    subprocess.run(["espeak", "-a", "0", "x"], capture_output=True)
    time.sleep(0.1)


# ── AI backends ───────────────────────────────────────────────────────────────

def _init_gemini():
    global _gemini_chat
    import google.generativeai as genai

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("─" * 52)
        print("  GEMINI_API_KEY not set!")
        print("  1. Get free key: https://aistudio.google.com/app/apikey")
        print("  2. export GEMINI_API_KEY='your-key-here'")
        print("  3. Run script again")
        print("─" * 52)
        return False

    genai.configure(api_key=api_key)
    model       = genai.GenerativeModel(
        model_name=GEMINI_MODEL,
        system_instruction=SYSTEM_PROMPT,
    )
    _gemini_chat = model.start_chat(history=[])
    print(f"Gemini {GEMINI_MODEL} ready ✓")
    return True


def _init_ollama():
    global _ollama_client
    from openai import OpenAI
    import urllib.request
    try:
        urllib.request.urlopen("http://localhost:11434", timeout=2)
    except Exception:
        print("Ollama not running  →  ollama serve")
        return False
    _ollama_client = OpenAI(base_url=OLLAMA_URL, api_key="ollama")
    print(f"Ollama {OLLAMA_MODEL} ready ✓")
    return True


def _ask(user_input: str) -> str:
    """
    Get AI response.
    Streams text to screen word-by-word, returns full response as string.
    TTS speaks the COMPLETE response in ONE call after generation — no pauses.
    """
    print("\nAI: ", end="", flush=True)
    full_response = ""

    # ── Gemini ──────────────────────────────────────────────────────────────
    if AI_BACKEND == "gemini" and _gemini_chat:
        response = _gemini_chat.send_message(user_input, stream=True)
        for chunk in response:
            try:
                text = chunk.text
                print(text, end="", flush=True)
                full_response += text
            except Exception:
                pass

    # ── Ollama ──────────────────────────────────────────────────────────────
    elif AI_BACKEND == "ollama" and _ollama_client:
        # Ollama needs explicit history since it's stateless
        if not hasattr(_ask, "_history"):
            _ask._history = []
        _ask._history.append({"role": "user", "content": user_input})

        stream = _ollama_client.chat.completions.create(
            model=OLLAMA_MODEL,
            max_tokens=MAX_TOKENS,
            messages=[{"role": "system", "content": SYSTEM_PROMPT}] + _ask._history,
            stream=True,
        )
        for chunk in stream:
            token = chunk.choices[0].delta.content
            if token:
                print(token, end="", flush=True)
                full_response += token

        _ask._history.append({"role": "assistant", "content": full_response})

    else:
        print("[No AI backend available]")
        return ""

    print("\n")

    # ── FIX: speak full response in ONE call — no period pauses ─────────────
    if full_response.strip():
        _say(full_response.strip())
        _wait()

    return full_response


# ── TTS ───────────────────────────────────────────────────────────────────────

def _speak_espeak(text: str):
    subprocess.run(
        ["espeak", "-s", str(ESPEAK_RATE), "-p", str(ESPEAK_PITCH),
         "-a", str(ESPEAK_VOL), text],
        capture_output=True,
    )


def _speak_edge(text: str):
    """Stream Edge TTS audio directly into mpg123 — starts playing immediately."""
    async def _stream():
        import edge_tts
        communicate = edge_tts.Communicate(text, EDGE_VOICE)
        proc = subprocess.Popen(
            ["mpg123", "--quiet", "-"],
            stdin=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        try:
            async for chunk in communicate.stream():
                if chunk["type"] == "audio":
                    proc.stdin.write(chunk["data"])
            proc.stdin.close()
            proc.wait()
        except Exception:
            proc.kill()
            raise
    asyncio.run(_stream())


def _speak(text: str):
    text = text.strip()
    if not text:
        return
    try:
        if TTS_ENGINE == "edge":
            try:
                _speak_edge(text)
                return
            except Exception as e:
                print(f"\n[Edge TTS failed ({e}) → espeak]")
        _speak_espeak(text)
    except Exception as e:
        print(f"\n[TTS error: {e}]")


def _tts_worker():
    while True:
        text = _tts_q.get()
        if text is None:
            break
        is_speaking.set()
        _speak(text)
        if _tts_q.empty():
            is_speaking.clear()
        _tts_q.task_done()


threading.Thread(target=_tts_worker, daemon=True).start()


def _say(text: str):
    if text.strip():
        _tts_q.put(text.strip())


def _wait():
    _tts_q.join()
    is_speaking.clear()


# ── STT: faster-whisper ───────────────────────────────────────────────────────

def _load_whisper():
    global _whisper_model
    print(f"Loading Whisper '{WHISPER_SIZE}'...", end=" ", flush=True)
    from faster_whisper import WhisperModel
    _whisper_model = WhisperModel(WHISPER_SIZE, device="cpu", compute_type="int8")
    print("ready ✓")


def _record_speech() -> np.ndarray | None:
    _stop_recording.clear()
    frames        = []
    silence_count = 0
    started       = False
    silence_limit = int(SILENCE_SEC * SAMPLE_RATE / BLOCK_SIZE)

    with sd.InputStream(
        samplerate=SAMPLE_RATE, channels=1,
        dtype="float32", blocksize=BLOCK_SIZE,
    ) as stream:
        while not _stop_recording.is_set():
            data, _ = stream.read(BLOCK_SIZE)
            rms      = float(np.sqrt(np.mean(data ** 2)))

            if rms > SPEECH_THRESH:
                if not started:
                    print("  [recording...]", end="", flush=True)
                started = True
                silence_count = 0
                frames.append(data.copy())
            elif started:
                frames.append(data.copy())
                silence_count += 1
                if silence_count >= silence_limit:
                    break

    return np.concatenate(frames).flatten() if frames else None


def _transcribe(audio: np.ndarray) -> str:
    if audio is None or len(audio) < SAMPLE_RATE * 0.2:
        return ""
    segments, _ = _whisper_model.transcribe(
        audio, beam_size=5, language=WHISPER_LANG,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 300},
    )
    return " ".join(s.text.strip() for s in segments).strip()


# ── Input ─────────────────────────────────────────────────────────────────────

def get_input() -> str:
    if voice_mode:
        _wait()
        print("\n🎤 Listening...  (speak, or type a command + Enter)")
        result_q = queue.Queue()

        def voice_thread():
            audio = _record_speech()
            text  = _transcribe(audio)
            result_q.put(text if text else "")

        t = threading.Thread(target=voice_thread, daemon=True)
        t.start()

        while True:
            if select.select([sys.stdin], [], [], 0.05)[0]:
                _stop_recording.set()
                return sys.stdin.readline().strip()
            try:
                text = result_q.get(timeout=0.05)
                if text:
                    print(f"  You said: \"{text}\"")
                    return text
                else:
                    t = threading.Thread(target=voice_thread, daemon=True)
                    t.start()
            except queue.Empty:
                pass
    else:
        return input("\nYou: ").strip()


# ── Help ──────────────────────────────────────────────────────────────────────

def print_help():
    print(f"""
── Voice Assistant ──────────────────────────────────────────
  AI       : {AI_BACKEND}  ({GEMINI_MODEL if AI_BACKEND=="gemini" else OLLAMA_MODEL})
  Input    : {"🎤 Voice (Whisper)" if voice_mode else "⌨️  Keyboard"}
  TTS      : {TTS_ENGINE}
  Streaming: {stream_mode} (text display) — speech always waits for full response

  CONVERSATION
    :clear           clear chat history
    :stream          toggle streaming text display

  AI BACKEND
    :gemini          switch to Google Gemini (free, smart, needs internet)
    :ollama          switch to local Ollama (offline)
    :gmodel <name>   change Gemini model
                     e.g.  :gmodel gemini-2.0-flash
                           :gmodel gemini-1.5-flash
    :omodel <name>   change Ollama model  e.g.  :omodel llama3.2

  INPUT
    :voice           microphone input
    :text            keyboard input
    :thresh <n>      mic sensitivity  e.g.  :thresh 0.02

  TTS
    :edge            Edge TTS — human neural voice (needs internet)
    :espeak          espeak — offline
    :vname <voice>   change edge voice
                     e.g.  :vname en-US-GuyNeural      (male)
                           :vname en-GB-SoniaNeural     (British female)
                           :vname en-AU-NatashaNeural   (Australian)
    :rate <n>        espeak speed    e.g.  :rate 200
    :pitch <n>       espeak pitch    e.g.  :pitch 60
    :volume <n>      espeak volume   e.g.  :volume 150

    :help   this menu  |  :quit   exit
─────────────────────────────────────────────────────────────
""")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":

    if subprocess.run(["which", "espeak"], capture_output=True).returncode != 0:
        print("espeak not found  →  sudo apt install espeak -y"); sys.exit(1)

    if TTS_ENGINE == "edge":
        if subprocess.run(["which", "mpg123"], capture_output=True).returncode != 0:
            print("mpg123 not found  →  sudo apt install mpg123 -y")
            print("Falling back to espeak...")
            TTS_ENGINE = "espeak"

    print("Warming up audio...", end=" ", flush=True)
    _prewarm()
    print("done ✓")

    _load_whisper()

    # Init AI backend
    if AI_BACKEND == "gemini":
        if not _init_gemini():
            print("Trying Ollama as fallback...")
            AI_BACKEND = "ollama"
            if not _init_ollama():
                sys.exit(1)
    else:
        if not _init_ollama():
            sys.exit(1)

    print("=" * 56)
    print(f"  Voice Assistant  |  {AI_BACKEND.upper()}  |  {TTS_ENGINE} TTS")
    print(f"  Model : {GEMINI_MODEL if AI_BACKEND == 'gemini' else OLLAMA_MODEL}")
    print("  Type :voice for mic input  |  :help for commands")
    print("=" * 56)

    while True:
        try:
            raw = get_input()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!"); break

        if not raw:
            continue

        # ── commands ───────────────────────────────────────────────────────
        if   raw == ":quit":    print("Bye!"); break
        elif raw == ":help":    print_help()
        elif raw == ":clear":
            if AI_BACKEND == "gemini" and _gemini_chat:
                _gemini_chat.history.clear()
            if hasattr(_ask, "_history"):
                _ask._history.clear()
            print("History cleared.")
        elif raw == ":stream":  stream_mode = not stream_mode; print(f"Streaming display → {stream_mode}")
        elif raw == ":voice":   voice_mode = True;  print("Voice mode  🎤")
        elif raw == ":text":    voice_mode = False; print("Keyboard mode.")
        elif raw == ":edge":    TTS_ENGINE = "edge";   print(f"TTS → Edge ({EDGE_VOICE})")
        elif raw == ":espeak":  TTS_ENGINE = "espeak"; print("TTS → espeak")
        elif raw == ":gemini":
            AI_BACKEND = "gemini"
            if not _gemini_chat:
                _init_gemini()
            print(f"AI → Gemini ({GEMINI_MODEL})")
        elif raw == ":ollama":
            AI_BACKEND = "ollama"
            if not _ollama_client:
                _init_ollama()
            print(f"AI → Ollama ({OLLAMA_MODEL})")
        elif raw.startswith(":gmodel "):
            GEMINI_MODEL = raw.split(None,1)[1].strip()
            _gemini_chat = None
            _init_gemini()
        elif raw.startswith(":omodel "):
            OLLAMA_MODEL = raw.split(None,1)[1].strip(); print(f"Ollama model → {OLLAMA_MODEL}")
        elif raw.startswith(":vname "):
            EDGE_VOICE = raw.split(None,1)[1].strip(); print(f"Voice → {EDGE_VOICE}")
        elif raw.startswith(":thresh "):
            try:    SPEECH_THRESH = float(raw.split()[1]); print(f"Threshold → {SPEECH_THRESH}")
            except: print("Usage: :thresh 0.02")
        elif raw.startswith(":rate "):
            try:    ESPEAK_RATE  = int(raw.split()[1]);               print(f"Rate → {ESPEAK_RATE}")
            except: print("Usage: :rate <number>")
        elif raw.startswith(":pitch "):
            try:    ESPEAK_PITCH = max(0,min(99,int(raw.split()[1]))); print(f"Pitch → {ESPEAK_PITCH}")
            except: print("Usage: :pitch <0-99>")
        elif raw.startswith(":volume "):
            try:    ESPEAK_VOL   = max(0,min(200,int(raw.split()[1]))); print(f"Volume → {ESPEAK_VOL}")
            except: print("Usage: :volume <0-200>")
        elif raw.startswith(":"):
            print(f"Unknown command '{raw}'. Type :help.")

        else:
            try:
                _ask(raw)
            except Exception as e:
                print(f"\nError: {e}")