"""
fast_tts.py — Text-to-Speech with full audio control
------------------------------------------------------
Online  → Google TTS (gTTS)
Offline → pyttsx3 (system TTS)

Install:
    pip install pyttsx3 gTTS pygame
    sudo apt install espeak -y

Type :help inside the program to see all commands.
"""

import os
import socket
import tempfile
import time


# ─────────────────────────────────────────────
#  ALL SETTINGS (change defaults here)
# ─────────────────────────────────────────────
settings = {
    "mode":        "auto",   # auto | online | offline
    "rate":        200,      # words per minute (offline)
    "pitch":       50,       # 0–100 (offline/espeak only)
    "volume":      1.0,      # 0.0–1.0
    "lang":        "en",     # gTTS language code
    "slow":        False,    # gTTS slow mode
    "voice_index": 0,        # pyttsx3 voice index
    "device":      None,     # audio output device (None = default)
}
# ─────────────────────────────────────────────


def _has_internet(host="8.8.8.8", port=53, timeout=1.5):
    try:
        with socket.create_connection((host, port), timeout):
            return True
    except OSError:
        return False


# ── OFFLINE (pyttsx3) ─────────────────────────────────────────────────────────

def get_voices():
    import pyttsx3
    engine = pyttsx3.init()
    voices = engine.getProperty("voices")
    engine.stop()
    return voices


def speak_offline(text):
    import pyttsx3
    engine = pyttsx3.init()
    voices = engine.getProperty("voices")

    # Voice selection
    if voices and settings["voice_index"] < len(voices):
        engine.setProperty("voice", voices[settings["voice_index"]].id)

    # Rate, volume
    engine.setProperty("rate",   settings["rate"])
    engine.setProperty("volume", settings["volume"])

    # Pitch (espeak supports it; other engines may ignore it)
    try:
        engine.setProperty("pitch", settings["pitch"])
    except Exception:
        pass

    engine.say(text)
    engine.runAndWait()
    engine.stop()


# ── ONLINE (gTTS + pygame) ────────────────────────────────────────────────────

def get_audio_devices():
    import pygame
    pygame.mixer.init()
    count = pygame.mixer.get_num_audio_devices(iscapture=False)
    devices = [pygame.mixer.get_audio_device_name(i, False) for i in range(count)]
    pygame.mixer.quit()
    return devices


def speak_online(text):
    from gtts import gTTS
    import pygame

    tts = gTTS(text=text, lang=settings["lang"], slow=settings["slow"])

    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
        tmp = f.name
    tts.save(tmp)

    # Select audio device if set
    if settings["device"]:
        pygame.mixer.pre_init(devicename=settings["device"])

    pygame.mixer.init()
    pygame.mixer.music.load(tmp)
    pygame.mixer.music.set_volume(settings["volume"])
    pygame.mixer.music.play()

    while pygame.mixer.music.get_busy():
        pygame.time.Clock().tick(10)

    pygame.mixer.quit()
    os.unlink(tmp)


# ── MAIN SPEAK ────────────────────────────────────────────────────────────────

def speak(text):
    text = text.strip()
    if not text:
        return

    t0 = time.perf_counter()
    mode = settings["mode"]
    use_online = (mode == "online") or (mode == "auto" and _has_internet())

    if use_online:
        print(f"[gTTS | online | lang={settings['lang']} | slow={settings['slow']} | vol={settings['volume']}]")
        try:
            speak_online(text)
        except Exception as e:
            print(f"  ↳ Online failed ({e}), falling back to offline…")
            speak_offline(text)
    else:
        print(f"[pyttsx3 | offline | rate={settings['rate']} | pitch={settings['pitch']} | vol={settings['volume']}]")
        speak_offline(text)

    print(f"  ↳ Done in {time.perf_counter() - t0:.2f}s")


# ── COMMAND HANDLERS ──────────────────────────────────────────────────────────

def cmd_voice():
    """List available offline voices and let user pick one."""
    voices = get_voices()
    if not voices:
        print("No voices found. Make sure espeak is installed.")
        return

    print("\nAvailable voices:")
    for i, v in enumerate(voices):
        tag = "  ◀ current" if i == settings["voice_index"] else ""
        print(f"  [{i}]  {v.name}  |  {v.id}{tag}")

    try:
        idx = int(input("\nEnter voice number: ").strip())
        if 0 <= idx < len(voices):
            settings["voice_index"] = idx
            print(f"Voice → {voices[idx].name}")
        else:
            print("Invalid number.")
    except (ValueError, EOFError):
        print("Cancelled.")


def cmd_device():
    """List available audio output devices and let user pick one."""
    try:
        devices = get_audio_devices()
    except Exception as e:
        print(f"Could not list audio devices: {e}")
        return

    print("\nAvailable audio output devices:")
    print(f"  [0]  Default (system default){'  ◀ current' if settings['device'] is None else ''}")
    for i, d in enumerate(devices, 1):
        tag = "  ◀ current" if d == settings["device"] else ""
        print(f"  [{i}]  {d}{tag}")

    try:
        idx = int(input("\nEnter device number: ").strip())
        if idx == 0:
            settings["device"] = None
            print("Audio device → system default")
        elif 1 <= idx <= len(devices):
            settings["device"] = devices[idx - 1]
            print(f"Audio device → {settings['device']}")
        else:
            print("Invalid number.")
    except (ValueError, EOFError):
        print("Cancelled.")


def cmd_settings():
    print("\n── Current Settings ──────────────────────")
    labels = {
        "mode":        "Mode         (auto/online/offline)",
        "rate":        "Rate         (WPM, offline only)",
        "pitch":       "Pitch        (0-100, offline/espeak)",
        "volume":      "Volume       (0.0-1.0)",
        "lang":        "Language     (online, e.g. en/hi/fr)",
        "slow":        "Slow mode    (online only)",
        "voice_index": "Voice index  (offline)",
        "device":      "Audio device (online)",
    }
    for k, label in labels.items():
        print(f"  {label:<38} = {settings[k]}")
    print("──────────────────────────────────────────")


def print_help():
    print("""
── Commands ──────────────────────────────────────────────
  MODE
    :auto              auto-detect online/offline (default)
    :online            force Google TTS
    :offline           force pyttsx3

  VOICE & LANGUAGE
    :voice             list & pick offline voice
    :lang <code>       set online language
                       e.g.  :lang hi   (Hindi)
                             :lang fr   (French)
                             :lang es   (Spanish)
                             :lang de   (German)
                             :lang ja   (Japanese)
                             :lang zh   (Chinese)

  SPEED / PITCH / VOLUME
    :rate <n>          speech speed in WPM   e.g. :rate 250
    :pitch <n>         pitch 0–100           e.g. :pitch 70
                       (offline / espeak only)
    :slow              toggle slow mode (online only)
    :volume <n>        volume 0.0–1.0        e.g. :volume 0.8

  AUDIO DEVICE
    :device            list & pick output device
                       (speakers / headphones / HDMI)

  OTHER
    :settings          show all current settings
    :help              show this menu
    :quit              exit
──────────────────────────────────────────────────────────
""")


# ── CLI ENTRY POINT ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 56)
    print("  Fast TTS  |  type text and press Enter to speak")
    print("  Type :help for all commands")
    print("=" * 56)

    while True:
        try:
            raw = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not raw:
            continue

        # ── mode ──────────────────────────────────────────────────────────────
        if   raw == ":quit":    print("Bye!"); break
        elif raw == ":help":    print_help()
        elif raw == ":auto":    settings["mode"] = "auto";    print("Mode → auto")
        elif raw == ":online":  settings["mode"] = "online";  print("Mode → online")
        elif raw == ":offline": settings["mode"] = "offline"; print("Mode → offline")

        # ── voice & language ──────────────────────────────────────────────────
        elif raw == ":voice":   cmd_voice()
        elif raw.startswith(":lang "):
            settings["lang"] = raw.split(None, 1)[1].strip()
            print(f"Language → {settings['lang']}")

        # ── speed / pitch / volume ────────────────────────────────────────────
        elif raw == ":slow":
            settings["slow"] = not settings["slow"]
            print(f"Slow mode → {settings['slow']}")

        elif raw.startswith(":rate "):
            try:
                settings["rate"] = int(raw.split()[1])
                print(f"Rate → {settings['rate']} WPM")
            except ValueError:
                print("Usage: :rate <number>  e.g. :rate 250")

        elif raw.startswith(":pitch "):
            try:
                settings["pitch"] = max(0, min(100, int(raw.split()[1])))
                print(f"Pitch → {settings['pitch']}  (offline/espeak only)")
            except ValueError:
                print("Usage: :pitch <0-100>  e.g. :pitch 70")

        elif raw.startswith(":volume "):
            try:
                settings["volume"] = max(0.0, min(1.0, float(raw.split()[1])))
                print(f"Volume → {settings['volume']}")
            except ValueError:
                print("Usage: :volume <0.0-1.0>  e.g. :volume 0.8")

        # ── audio device ──────────────────────────────────────────────────────
        elif raw == ":device":  cmd_device()
        elif raw == ":settings": cmd_settings()

        elif raw.startswith(":"):
            print(f"Unknown command '{raw}'. Type :help to see all commands.")

        # ── speak ─────────────────────────────────────────────────────────────
        else:
            speak(raw)