"""
Tests for app.py — FastAPI Voice Assistant Web App
===================================================
Covers:
  • Helper functions : _convert_audio, _init_groq, _init_gemini
  • GET  /            (index HTML)
  • GET  /api/status
  • GET  /api/settings
  • POST /api/settings
  • POST /api/clear
  • GET  /api/speak
  • GET  /api/chat/stream
  • POST /api/transcribe
"""
import json
import sys
import os
from io import BytesIO
from unittest.mock import patch, MagicMock, AsyncMock

import numpy as np
import pytest

# Project root is on sys.path via conftest.py
import app as app_module
from fastapi.testclient import TestClient


# ─── Default settings snapshot (restored before every test) ──────────────────

_DEFAULT_SETTINGS = {
    "ai_backend":    "groq",
    "groq_api_key":  "test-groq-key",
    "groq_model":    "llama-3.1-8b-instant",
    "gemini_api_key": "",
    "gemini_model":  "gemini-2.0-flash",
    "system_prompt": "You are a helpful voice assistant.",
    "max_tokens":    200,
    "whisper_size":  "base",
    "whisper_lang":  "en",
    "tts_voice":     "en-US-AriaNeural",
    "tts_speed":     "+0%",
    "tts_pitch":     "+0Hz",
    "auto_speak":    True,
}


# ─── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def client():
    """
    TestClient with app global state reset and heavy model-loading patched out
    so no real Whisper / Groq / Gemini initialisation occurs during lifespan.
    """
    # Reset all global state before the client starts
    app_module.settings.clear()
    app_module.settings.update(_DEFAULT_SETTINGS)
    app_module._whisper_model = None
    app_module._gemini_chat = None
    app_module._gemini_genai = None
    app_module._groq_client = None
    app_module._groq_history.clear()

    with patch.object(app_module, "_load_whisper"), \
         patch.object(app_module, "_init_groq"), \
         patch.object(app_module, "_init_gemini"):
        with TestClient(app_module.app) as c:
            yield c

    # Teardown: leave global state clean for other test modules
    app_module._groq_history.clear()
    app_module._groq_client = None
    app_module._gemini_chat = None
    app_module._whisper_model = None


# ─────────────────────────────────────────────────────────────────────────────
#  _convert_audio
# ─────────────────────────────────────────────────────────────────────────────

class TestConvertAudio:
    def test_returns_none_when_ffmpeg_fails(self):
        """Non-zero returncode → None."""
        mock_result = MagicMock()
        mock_result.returncode = 1
        mock_result.stdout = b"some_data"
        with patch("subprocess.run", return_value=mock_result):
            assert app_module._convert_audio(b"audio") is None

    def test_returns_none_when_stdout_empty(self):
        """returncode=0 but empty stdout → None."""
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = b""
        with patch("subprocess.run", return_value=mock_result):
            assert app_module._convert_audio(b"audio") is None

    def test_returns_numpy_array_on_success(self):
        """Valid ffmpeg output → float32 numpy array."""
        audio_data = np.array([0.1, 0.2, 0.3], dtype=np.float32)
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = audio_data.tobytes()
        with patch("subprocess.run", return_value=mock_result):
            result = app_module._convert_audio(b"audio")
        assert result is not None
        assert isinstance(result, np.ndarray)
        assert result.dtype == np.float32
        np.testing.assert_array_almost_equal(result, audio_data)

    def test_returns_none_on_exception(self):
        """Exception during subprocess → None (no crash)."""
        with patch("subprocess.run", side_effect=OSError("ffmpeg not found")):
            assert app_module._convert_audio(b"audio") is None

    def test_returns_none_for_empty_input(self):
        """Empty byte input forwarded to ffmpeg; if it fails → None."""
        mock_result = MagicMock()
        mock_result.returncode = 1
        mock_result.stdout = b""
        with patch("subprocess.run", return_value=mock_result):
            assert app_module._convert_audio(b"") is None


# ─────────────────────────────────────────────────────────────────────────────
#  _init_groq
# ─────────────────────────────────────────────────────────────────────────────

class TestInitGroq:
    def test_returns_false_without_api_key(self):
        app_module.settings["groq_api_key"] = ""
        assert app_module._init_groq() is False

    def test_returns_false_on_groq_exception(self):
        """Groq client raises → returns False and clears _groq_client."""
        app_module.settings["groq_api_key"] = "bad-key"
        import groq
        with patch.object(groq, "Groq", side_effect=Exception("auth error")):
            result = app_module._init_groq()
        assert result is False
        assert app_module._groq_client is None

    def test_returns_true_on_success(self):
        """Mocked Groq client passes models.list() → returns True."""
        app_module.settings["groq_api_key"] = "valid-key"
        mock_client = MagicMock()
        import groq
        with patch.object(groq, "Groq", return_value=mock_client):
            result = app_module._init_groq()
        assert result is True
        assert app_module._groq_client is mock_client


# ─────────────────────────────────────────────────────────────────────────────
#  _init_gemini
# ─────────────────────────────────────────────────────────────────────────────

class TestInitGemini:
    def test_returns_false_without_api_key(self):
        app_module.settings["gemini_api_key"] = ""
        assert app_module._init_gemini() is False

    def test_returns_false_on_genai_exception(self):
        """genai.GenerativeModel raises → returns False."""
        app_module.settings["gemini_api_key"] = "bad-key"
        import google.generativeai as genai
        with patch.object(genai, "configure"), \
             patch.object(genai, "GenerativeModel", side_effect=Exception("quota")):
            result = app_module._init_gemini()
        assert result is False

    def test_returns_true_and_sets_chat_on_success(self):
        """Mocked genai flow → returns True and sets _gemini_chat."""
        app_module.settings["gemini_api_key"] = "valid-key"
        app_module._gemini_chat = None
        mock_model = MagicMock()
        mock_chat = MagicMock()
        mock_model.start_chat.return_value = mock_chat
        import google.generativeai as genai
        with patch.object(genai, "configure"), \
             patch.object(genai, "GenerativeModel", return_value=mock_model):
            result = app_module._init_gemini()
        assert result is True
        assert app_module._gemini_chat is mock_chat


# ─────────────────────────────────────────────────────────────────────────────
#  GET /
# ─────────────────────────────────────────────────────────────────────────────

class TestIndexRoute:
    def test_returns_200_html(self, client):
        r = client.get("/")
        assert r.status_code == 200
        assert "text/html" in r.headers["content-type"]

    def test_html_contains_voice_assistant(self, client):
        r = client.get("/")
        assert "Voice Assistant" in r.text

    def test_html_contains_chat_element(self, client):
        r = client.get("/")
        assert 'id="chat"' in r.text


# ─────────────────────────────────────────────────────────────────────────────
#  GET /api/status
# ─────────────────────────────────────────────────────────────────────────────

class TestStatusEndpoint:
    def test_returns_required_keys(self, client):
        r = client.get("/api/status")
        data = r.json()
        assert "whisper_ready" in data
        assert "ai_ready" in data
        assert "has_api_key" in data
        assert "ai_backend" in data

    def test_whisper_not_ready_when_model_none(self, client):
        app_module._whisper_model = None
        assert client.get("/api/status").json()["whisper_ready"] is False

    def test_whisper_ready_when_model_loaded(self, client):
        app_module._whisper_model = MagicMock()
        assert client.get("/api/status").json()["whisper_ready"] is True

    def test_groq_ai_not_ready_when_client_none(self, client):
        app_module._groq_client = None
        app_module.settings["ai_backend"] = "groq"
        assert client.get("/api/status").json()["ai_ready"] is False

    def test_groq_ai_ready_when_client_set(self, client):
        app_module._groq_client = MagicMock()
        app_module.settings["ai_backend"] = "groq"
        assert client.get("/api/status").json()["ai_ready"] is True

    def test_gemini_ai_not_ready_when_chat_none(self, client):
        app_module._gemini_chat = None
        app_module.settings["ai_backend"] = "gemini"
        assert client.get("/api/status").json()["ai_ready"] is False

    def test_gemini_ai_ready_when_chat_set(self, client):
        app_module._gemini_chat = MagicMock()
        app_module.settings["ai_backend"] = "gemini"
        assert client.get("/api/status").json()["ai_ready"] is True

    def test_ai_backend_label_reflects_setting(self, client):
        app_module.settings["ai_backend"] = "gemini"
        assert client.get("/api/status").json()["ai_backend"] == "gemini"

    def test_has_api_key_true_when_groq_key_set(self, client):
        app_module.settings["ai_backend"] = "groq"
        app_module.settings["groq_api_key"] = "some-key"
        assert client.get("/api/status").json()["has_api_key"] is True

    def test_has_api_key_false_when_key_empty(self, client):
        app_module.settings["ai_backend"] = "groq"
        app_module.settings["groq_api_key"] = ""
        assert client.get("/api/status").json()["has_api_key"] is False


# ─────────────────────────────────────────────────────────────────────────────
#  GET /api/settings
# ─────────────────────────────────────────────────────────────────────────────

class TestGetSettings:
    def test_groq_key_is_masked(self, client):
        app_module.settings["groq_api_key"] = "real-groq-key-123"
        data = client.get("/api/settings").json()
        assert data["groq_api_key"] == "••••"

    def test_empty_groq_key_stays_empty(self, client):
        app_module.settings["groq_api_key"] = ""
        data = client.get("/api/settings").json()
        assert data["groq_api_key"] == ""

    def test_gemini_key_is_masked(self, client):
        app_module.settings["gemini_api_key"] = "AIza-abc123"
        data = client.get("/api/settings").json()
        assert data["gemini_api_key"] == "••••"

    def test_has_groq_key_true_when_set(self, client):
        app_module.settings["groq_api_key"] = "some-key"
        assert client.get("/api/settings").json()["has_groq_key"] is True

    def test_has_groq_key_false_when_empty(self, client):
        app_module.settings["groq_api_key"] = ""
        assert client.get("/api/settings").json()["has_groq_key"] is False

    def test_has_gemini_key_false_when_empty(self, client):
        app_module.settings["gemini_api_key"] = ""
        assert client.get("/api/settings").json()["has_gemini_key"] is False

    def test_returns_all_setting_keys(self, client):
        data = client.get("/api/settings").json()
        for key in ("ai_backend", "groq_model", "gemini_model", "system_prompt",
                    "max_tokens", "whisper_size", "whisper_lang",
                    "tts_voice", "tts_speed", "tts_pitch", "auto_speak"):
            assert key in data, f"Missing key: {key}"


# ─────────────────────────────────────────────────────────────────────────────
#  POST /api/settings
# ─────────────────────────────────────────────────────────────────────────────

class TestPostSettings:
    def test_updates_backend_to_gemini(self, client):
        with patch.object(app_module, "_init_gemini", return_value=True):
            r = client.post("/api/settings", json={
                "ai_backend": "gemini",
                "gemini_api_key": "new-key",
            })
        assert r.json()["ok"] is True
        assert app_module.settings["ai_backend"] == "gemini"

    def test_masked_groq_key_not_overwritten(self, client):
        """Sending '••••' must NOT replace the saved real key."""
        original = "saved-real-key"
        app_module.settings["groq_api_key"] = original
        with patch.object(app_module, "_init_groq", return_value=True):
            client.post("/api/settings", json={
                "ai_backend": "groq",
                "groq_api_key": "••••",
            })
        assert app_module.settings["groq_api_key"] == original

    def test_masked_gemini_key_not_overwritten(self, client):
        original = "saved-gemini-key"
        app_module.settings["gemini_api_key"] = original
        app_module.settings["ai_backend"] = "gemini"
        with patch.object(app_module, "_init_gemini", return_value=True):
            client.post("/api/settings", json={
                "ai_backend": "gemini",
                "gemini_api_key": "••••",
            })
        assert app_module.settings["gemini_api_key"] == original

    def test_updates_max_tokens(self, client):
        with patch.object(app_module, "_init_groq", return_value=True):
            client.post("/api/settings", json={
                "ai_backend": "groq",
                "max_tokens": 350,
            })
        assert app_module.settings["max_tokens"] == 350

    def test_returns_error_on_invalid_groq_key(self, client):
        with patch.object(app_module, "_init_groq", return_value=False):
            r = client.post("/api/settings", json={
                "ai_backend": "groq",
                "groq_api_key": "bad-key",
            })
        data = r.json()
        assert data["ok"] is False
        assert "error" in data

    def test_returns_error_on_invalid_gemini_key(self, client):
        app_module.settings["ai_backend"] = "gemini"
        with patch.object(app_module, "_init_gemini", return_value=False):
            r = client.post("/api/settings", json={
                "ai_backend": "gemini",
                "gemini_api_key": "bad-key",
            })
        data = r.json()
        assert data["ok"] is False
        assert "error" in data

    def test_whisper_reload_triggered_on_size_change(self, client):
        """Changing whisper_size should spawn a reload thread."""
        with patch.object(app_module, "_init_groq", return_value=True), \
             patch("threading.Thread") as mock_thread:
            client.post("/api/settings", json={
                "ai_backend": "groq",
                "whisper_size": "small",
            })
        # A new thread for _load_whisper should have been created
        thread_targets = [
            call.kwargs.get("target") or (call.args[0] if call.args else None)
            for call in mock_thread.call_args_list
        ]
        assert any(t is app_module._load_whisper for t in thread_targets)


# ─────────────────────────────────────────────────────────────────────────────
#  POST /api/clear
# ─────────────────────────────────────────────────────────────────────────────

class TestClearEndpoint:
    def test_returns_ok(self, client):
        r = client.post("/api/clear")
        assert r.status_code == 200
        assert r.json()["ok"] is True

    def test_clears_groq_history(self, client):
        app_module._groq_history.extend([
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ])
        client.post("/api/clear")
        assert app_module._groq_history == []

    def test_clears_gemini_chat_history(self, client):
        mock_chat = MagicMock()
        app_module._gemini_chat = mock_chat
        client.post("/api/clear")
        mock_chat.history.clear.assert_called_once()


# ─────────────────────────────────────────────────────────────────────────────
#  GET /api/speak
# ─────────────────────────────────────────────────────────────────────────────

class TestSpeakEndpoint:
    def _mock_edge_tts(self, audio_bytes=b"fake_audio_bytes"):
        """Build a sys.modules mock for edge_tts that yields audio chunks."""
        mock_edge_tts = MagicMock()
        mock_communicate = MagicMock()

        async def _stream():
            yield {"type": "audio", "data": audio_bytes}

        mock_communicate.stream.return_value = _stream()
        mock_edge_tts.Communicate.return_value = mock_communicate
        return mock_edge_tts

    def test_returns_audio_mpeg(self, client):
        with patch.dict("sys.modules", {"edge_tts": self._mock_edge_tts()}):
            r = client.get("/api/speak?text=hello+world")
        assert r.status_code == 200
        assert r.headers["content-type"] == "audio/mpeg"

    def test_returns_correct_audio_bytes(self, client):
        with patch.dict("sys.modules", {"edge_tts": self._mock_edge_tts(b"audio123")}):
            r = client.get("/api/speak?text=test")
        assert r.content == b"audio123"

    def test_non_audio_chunks_ignored(self, client):
        """Chunks of type != 'audio' should not be written to buffer."""
        mock_edge_tts = MagicMock()
        mock_comm = MagicMock()

        async def _stream():
            yield {"type": "WordBoundary", "data": b"ignored"}
            yield {"type": "audio", "data": b"real_audio"}

        mock_comm.stream.return_value = _stream()
        mock_edge_tts.Communicate.return_value = mock_comm

        with patch.dict("sys.modules", {"edge_tts": mock_edge_tts}):
            r = client.get("/api/speak?text=hello")
        assert r.content == b"real_audio"

    def test_returns_500_when_no_audio_produced(self, client):
        """Stream produces zero audio chunks → 500 with error message."""
        mock_edge_tts = MagicMock()
        mock_comm = MagicMock()

        async def _empty_stream():
            yield {"type": "metadata", "data": {}}  # no audio

        mock_comm.stream.return_value = _empty_stream()
        mock_edge_tts.Communicate.return_value = mock_comm

        with patch.dict("sys.modules", {"edge_tts": mock_edge_tts}):
            r = client.get("/api/speak?text=hello")
        assert r.status_code == 500
        assert "error" in r.json()

    def test_returns_500_on_tts_exception(self, client):
        mock_edge_tts = MagicMock()
        mock_edge_tts.Communicate.side_effect = Exception("network error")
        with patch.dict("sys.modules", {"edge_tts": mock_edge_tts}):
            r = client.get("/api/speak?text=hello")
        assert r.status_code == 500
        assert "error" in r.json()


# ─────────────────────────────────────────────────────────────────────────────
#  POST /api/transcribe
# ─────────────────────────────────────────────────────────────────────────────

class TestTranscribeEndpoint:
    def test_returns_error_when_audio_conversion_fails(self, client):
        with patch.object(app_module, "_convert_audio", return_value=None):
            r = client.post(
                "/api/transcribe",
                files={"audio": ("rec.webm", b"bad_data", "audio/webm")},
            )
        assert r.status_code == 200
        data = r.json()
        assert data["text"] == ""
        assert "error" in data

    def test_returns_transcribed_text(self, client):
        audio_np = np.zeros(1000, dtype=np.float32)
        mock_seg = MagicMock()
        mock_seg.text = "  hello world  "
        mock_model = MagicMock()
        mock_model.transcribe.return_value = ([mock_seg], MagicMock())

        with patch.object(app_module, "_convert_audio", return_value=audio_np), \
             patch.object(app_module, "_load_whisper", return_value=mock_model):
            r = client.post(
                "/api/transcribe",
                files={"audio": ("rec.webm", b"audio_data", "audio/webm")},
            )
        assert r.status_code == 200
        assert r.json()["text"] == "hello world"

    def test_returns_empty_text_for_silence(self, client):
        """Model returns no segments → empty text (no error key)."""
        audio_np = np.zeros(1000, dtype=np.float32)
        mock_model = MagicMock()
        mock_model.transcribe.return_value = ([], MagicMock())

        with patch.object(app_module, "_convert_audio", return_value=audio_np), \
             patch.object(app_module, "_load_whisper", return_value=mock_model):
            r = client.post(
                "/api/transcribe",
                files={"audio": ("rec.webm", b"audio_data", "audio/webm")},
            )
        assert r.status_code == 200
        assert r.json()["text"] == ""

    def test_joins_multiple_segments(self, client):
        audio_np = np.zeros(1000, dtype=np.float32)
        seg1, seg2 = MagicMock(), MagicMock()
        seg1.text = "Hello"
        seg2.text = "world"
        mock_model = MagicMock()
        mock_model.transcribe.return_value = ([seg1, seg2], MagicMock())

        with patch.object(app_module, "_convert_audio", return_value=audio_np), \
             patch.object(app_module, "_load_whisper", return_value=mock_model):
            r = client.post(
                "/api/transcribe",
                files={"audio": ("rec.webm", b"audio_data", "audio/webm")},
            )
        assert r.json()["text"] == "Hello world"


# ─────────────────────────────────────────────────────────────────────────────
#  GET /api/chat/stream
# ─────────────────────────────────────────────────────────────────────────────

class TestChatStream:
    def test_groq_error_event_when_no_client_and_no_key(self, client):
        app_module._groq_client = None
        app_module.settings["ai_backend"] = "groq"
        app_module.settings["groq_api_key"] = ""
        with patch.object(app_module, "_init_groq", return_value=False):
            r = client.get("/api/chat/stream?message=hello")
        assert r.status_code == 200
        assert '"error"' in r.text

    def test_gemini_error_event_when_no_chat_and_no_key(self, client):
        app_module._gemini_chat = None
        app_module.settings["ai_backend"] = "gemini"
        app_module.settings["gemini_api_key"] = ""
        with patch.object(app_module, "_init_gemini", return_value=False):
            r = client.get("/api/chat/stream?message=hello")
        assert r.status_code == 200
        assert '"error"' in r.text

    def test_groq_stream_appends_to_history(self, client):
        mock_client = MagicMock()
        app_module._groq_client = mock_client
        app_module.settings["ai_backend"] = "groq"

        chunk1, chunk2 = MagicMock(), MagicMock()
        chunk1.choices[0].delta.content = "Hi"
        chunk2.choices[0].delta.content = None  # last chunk, no content
        mock_client.chat.completions.create.return_value = iter([chunk1, chunk2])

        client.get("/api/chat/stream?message=hello")
        assert any(m["role"] == "user" for m in app_module._groq_history)

    def test_groq_stream_sse_format(self, client):
        """Response lines must start with 'data: '."""
        mock_client = MagicMock()
        app_module._groq_client = mock_client
        app_module.settings["ai_backend"] = "groq"

        chunk = MagicMock()
        chunk.choices[0].delta.content = "Hello"
        mock_client.chat.completions.create.return_value = iter([chunk])

        r = client.get("/api/chat/stream?message=hi")
        data_lines = [l for l in r.text.splitlines() if l.strip()]
        assert all(line.startswith("data: ") for line in data_lines)

    def test_groq_stream_done_event_sent(self, client):
        mock_client = MagicMock()
        app_module._groq_client = mock_client
        app_module.settings["ai_backend"] = "groq"

        chunk = MagicMock()
        chunk.choices[0].delta.content = "word"
        mock_client.chat.completions.create.return_value = iter([chunk])

        r = client.get("/api/chat/stream?message=hi")
        assert '"done"' in r.text
