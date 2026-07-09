"""
Tests for claude_voice.py — CLI Voice Assistant
================================================
Covers:
  • _transcribe()       — None/short audio guards, model call
  • _say()              — empty guard, queue insertion
  • _speak()            — empty guard, engine dispatch, edge→espeak fallback
  • _speak_espeak()     — subprocess call
  • print_help()        — output completeness
  • _init_gemini()      — missing env key
  • _ask()              — no-backend short-circuit
  • Config constants    — default values
"""
import os
import queue
from unittest.mock import patch, MagicMock, call

import numpy as np
import pytest

# claude_voice.py starts a background TTS thread on import — that is safe
# because it only blocks on _tts_q.get() and we never feed it in these tests.
import claude_voice as cv


# ─────────────────────────────────────────────────────────────────────────────
#  _transcribe
# ─────────────────────────────────────────────────────────────────────────────

class TestTranscribe:
    def test_returns_empty_string_for_none_audio(self):
        assert cv._transcribe(None) == ""

    def test_returns_empty_string_for_too_short_audio(self):
        # Must be shorter than SAMPLE_RATE * 0.2 frames
        short = np.zeros(int(cv.SAMPLE_RATE * 0.1), dtype=np.float32)
        assert cv._transcribe(short) == ""

    def test_returns_empty_string_for_exactly_zero_frames(self):
        assert cv._transcribe(np.zeros(0, dtype=np.float32)) == ""

    def test_calls_model_transcribe_with_audio(self):
        long_audio = np.zeros(cv.SAMPLE_RATE * 2, dtype=np.float32)
        seg = MagicMock()
        seg.text = "test text"
        mock_model = MagicMock()
        mock_model.transcribe.return_value = ([seg], MagicMock())

        with patch.object(cv, "_whisper_model", mock_model):
            result = cv._transcribe(long_audio)

        mock_model.transcribe.assert_called_once()
        assert result == "test text"

    def test_joins_multiple_segments(self):
        long_audio = np.zeros(cv.SAMPLE_RATE * 2, dtype=np.float32)
        s1, s2 = MagicMock(), MagicMock()
        s1.text = " Hello "
        s2.text = " world "
        mock_model = MagicMock()
        mock_model.transcribe.return_value = ([s1, s2], MagicMock())

        with patch.object(cv, "_whisper_model", mock_model):
            result = cv._transcribe(long_audio)

        assert result == "Hello world"

    def test_strips_whitespace_from_segments(self):
        long_audio = np.zeros(cv.SAMPLE_RATE * 2, dtype=np.float32)
        seg = MagicMock()
        seg.text = "   padded   "
        mock_model = MagicMock()
        mock_model.transcribe.return_value = ([seg], MagicMock())

        with patch.object(cv, "_whisper_model", mock_model):
            result = cv._transcribe(long_audio)

        assert result == "padded"

    def test_passes_language_setting(self):
        long_audio = np.zeros(cv.SAMPLE_RATE * 2, dtype=np.float32)
        mock_model = MagicMock()
        mock_model.transcribe.return_value = ([], MagicMock())

        with patch.object(cv, "_whisper_model", mock_model):
            cv._transcribe(long_audio)

        _, kwargs = mock_model.transcribe.call_args
        assert kwargs.get("language") == cv.WHISPER_LANG


# ─────────────────────────────────────────────────────────────────────────────
#  _say
# ─────────────────────────────────────────────────────────────────────────────

class TestSay:
    def test_empty_string_not_queued(self):
        with patch.object(cv, "_tts_q") as mock_q:
            cv._say("")
        mock_q.put.assert_not_called()

    def test_whitespace_only_not_queued(self):
        with patch.object(cv, "_tts_q") as mock_q:
            cv._say("   ")
        mock_q.put.assert_not_called()

    def test_non_empty_text_is_queued(self):
        with patch.object(cv, "_tts_q") as mock_q:
            cv._say("hello")
        mock_q.put.assert_called_once_with("hello")

    def test_text_is_stripped_before_queuing(self):
        with patch.object(cv, "_tts_q") as mock_q:
            cv._say("  hello world  ")
        mock_q.put.assert_called_once_with("hello world")


# ─────────────────────────────────────────────────────────────────────────────
#  _speak
# ─────────────────────────────────────────────────────────────────────────────

class TestSpeak:
    def test_empty_text_calls_no_engine(self):
        with patch.object(cv, "_speak_edge") as mock_edge, \
             patch.object(cv, "_speak_espeak") as mock_espeak:
            cv._speak("")
        mock_edge.assert_not_called()
        mock_espeak.assert_not_called()

    def test_whitespace_only_calls_no_engine(self):
        with patch.object(cv, "_speak_edge") as mock_edge, \
             patch.object(cv, "_speak_espeak") as mock_espeak:
            cv._speak("   ")
        mock_edge.assert_not_called()
        mock_espeak.assert_not_called()

    def test_calls_speak_edge_when_engine_is_edge(self):
        with patch.object(cv, "TTS_ENGINE", "edge"), \
             patch.object(cv, "_speak_edge") as mock_edge:
            cv._speak("hello world")
        mock_edge.assert_called_once_with("hello world")

    def test_does_not_call_espeak_when_edge_succeeds(self):
        with patch.object(cv, "TTS_ENGINE", "edge"), \
             patch.object(cv, "_speak_edge"), \
             patch.object(cv, "_speak_espeak") as mock_espeak:
            cv._speak("hello")
        mock_espeak.assert_not_called()

    def test_calls_speak_espeak_when_engine_is_espeak(self):
        with patch.object(cv, "TTS_ENGINE", "espeak"), \
             patch.object(cv, "_speak_espeak") as mock_espeak:
            cv._speak("hello")
        mock_espeak.assert_called_once_with("hello")

    def test_falls_back_to_espeak_when_edge_raises(self):
        with patch.object(cv, "TTS_ENGINE", "edge"), \
             patch.object(cv, "_speak_edge", side_effect=Exception("network")), \
             patch.object(cv, "_speak_espeak") as mock_espeak, \
             patch("builtins.print"):
            cv._speak("hello")
        mock_espeak.assert_called_once_with("hello")

    def test_speak_does_not_crash_on_espeak_exception(self):
        """Even if both engines fail, _speak must not propagate the exception."""
        with patch.object(cv, "TTS_ENGINE", "espeak"), \
             patch.object(cv, "_speak_espeak", side_effect=Exception("crash")), \
             patch("builtins.print"):
            cv._speak("hello")  # should not raise

    def test_text_is_stripped_before_engine_call(self):
        with patch.object(cv, "TTS_ENGINE", "espeak"), \
             patch.object(cv, "_speak_espeak") as mock_espeak:
            cv._speak("  hello  ")
        mock_espeak.assert_called_once_with("hello")


# ─────────────────────────────────────────────────────────────────────────────
#  _speak_espeak
# ─────────────────────────────────────────────────────────────────────────────

class TestSpeakEspeak:
    def test_runs_espeak_subprocess(self):
        with patch("subprocess.run") as mock_run:
            cv._speak_espeak("hello")
        mock_run.assert_called_once()
        cmd = mock_run.call_args[0][0]
        assert cmd[0] == "espeak"

    def test_passes_text_to_espeak(self):
        with patch("subprocess.run") as mock_run:
            cv._speak_espeak("test phrase")
        cmd = mock_run.call_args[0][0]
        assert "test phrase" in cmd

    def test_passes_rate_setting(self):
        with patch("subprocess.run") as mock_run, \
             patch.object(cv, "ESPEAK_RATE", 180):
            cv._speak_espeak("hi")
        cmd = mock_run.call_args[0][0]
        assert str(180) in cmd

    def test_uses_capture_output(self):
        with patch("subprocess.run") as mock_run:
            cv._speak_espeak("hi")
        kwargs = mock_run.call_args[1]
        assert kwargs.get("capture_output") is True


# ─────────────────────────────────────────────────────────────────────────────
#  print_help
# ─────────────────────────────────────────────────────────────────────────────

class TestPrintHelp:
    def _capture_help(self):
        lines = []
        with patch("builtins.print", side_effect=lambda *a, **k: lines.append(str(a[0]) if a else "")):
            cv.print_help()
        return "\n".join(lines)

    def test_runs_without_error(self):
        with patch("builtins.print"):
            cv.print_help()

    def test_contains_quit_command(self):
        assert ":quit" in self._capture_help()

    def test_contains_help_command(self):
        assert ":help" in self._capture_help()

    def test_contains_clear_command(self):
        assert ":clear" in self._capture_help()

    def test_contains_voice_command(self):
        assert ":voice" in self._capture_help()

    def test_contains_text_command(self):
        assert ":text" in self._capture_help()

    def test_contains_edge_command(self):
        assert ":edge" in self._capture_help()


# ─────────────────────────────────────────────────────────────────────────────
#  _init_gemini
# ─────────────────────────────────────────────────────────────────────────────

class TestInitGemini:
    def test_returns_false_when_env_key_missing(self):
        """GEMINI_API_KEY not in environment → False, no crash."""
        env = {k: v for k, v in os.environ.items() if k != "GEMINI_API_KEY"}
        with patch.dict(os.environ, env, clear=True):
            result = cv._init_gemini()
        assert result is False

    def test_returns_false_when_env_key_empty(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}):
            result = cv._init_gemini()
        assert result is False

    def test_returns_true_and_sets_chat_on_success(self):
        import google.generativeai as genai
        mock_model = MagicMock()
        mock_chat = MagicMock()
        mock_model.start_chat.return_value = mock_chat

        # Patch attributes on the live module — sys.modules injection is
        # unreliable after google.generativeai is already cached.
        with patch.dict(os.environ, {"GEMINI_API_KEY": "valid-key"}), \
             patch.object(genai, "configure"), \
             patch.object(genai, "GenerativeModel", return_value=mock_model), \
             patch("builtins.print"):
            result = cv._init_gemini()

        assert result is True
        assert cv._gemini_chat is mock_chat


# ─────────────────────────────────────────────────────────────────────────────
#  _ask  — no-backend short-circuit
# ─────────────────────────────────────────────────────────────────────────────

class TestAsk:
    def test_returns_empty_string_when_no_backend_available(self):
        with patch.object(cv, "_gemini_chat", None), \
             patch.object(cv, "_ollama_client", None), \
             patch.object(cv, "AI_BACKEND", "gemini"), \
             patch("builtins.print"):
            result = cv._ask("hello")
        assert result == ""

    def test_does_not_call_say_when_no_backend(self):
        with patch.object(cv, "_gemini_chat", None), \
             patch.object(cv, "_ollama_client", None), \
             patch.object(cv, "AI_BACKEND", "gemini"), \
             patch.object(cv, "_say") as mock_say, \
             patch("builtins.print"):
            cv._ask("hello")
        mock_say.assert_not_called()

    def test_gemini_stream_called_with_user_input(self):
        mock_chat = MagicMock()
        mock_response = MagicMock()
        chunk = MagicMock()
        chunk.text = "Hi there"
        mock_response.__iter__ = MagicMock(return_value=iter([chunk]))
        mock_chat.send_message.return_value = mock_response

        with patch.object(cv, "_gemini_chat", mock_chat), \
             patch.object(cv, "AI_BACKEND", "gemini"), \
             patch.object(cv, "_say"), \
             patch.object(cv, "_wait"), \
             patch("builtins.print"):
            result = cv._ask("test message")

        mock_chat.send_message.assert_called_once_with("test message", stream=True)
        assert "Hi there" in result

    def test_ollama_history_maintained_across_calls(self):
        """_ask._history should grow with each ollama exchange."""
        mock_client = MagicMock()
        chunk = MagicMock()
        chunk.choices[0].delta.content = "response"
        mock_client.chat.completions.create.return_value = iter([chunk])

        # Clear any previous history
        if hasattr(cv._ask, "_history"):
            cv._ask._history.clear()

        with patch.object(cv, "_ollama_client", mock_client), \
             patch.object(cv, "_gemini_chat", None), \
             patch.object(cv, "AI_BACKEND", "ollama"), \
             patch.object(cv, "_say"), \
             patch.object(cv, "_wait"), \
             patch("builtins.print"):
            cv._ask("first message")

        assert hasattr(cv._ask, "_history")
        user_msgs = [m for m in cv._ask._history if m["role"] == "user"]
        assert any("first message" in m["content"] for m in user_msgs)


# ─────────────────────────────────────────────────────────────────────────────
#  Config constants
# ─────────────────────────────────────────────────────────────────────────────

class TestConfigConstants:
    def test_sample_rate_is_16000(self):
        assert cv.SAMPLE_RATE == 16000

    def test_block_size_is_positive(self):
        assert cv.BLOCK_SIZE > 0

    def test_silence_sec_positive(self):
        assert cv.SILENCE_SEC > 0

    def test_speech_thresh_positive(self):
        assert cv.SPEECH_THRESH > 0

    def test_whisper_size_is_valid(self):
        assert cv.WHISPER_SIZE in ("tiny", "base", "small")

    def test_tts_engine_is_valid(self):
        assert cv.TTS_ENGINE in ("edge", "espeak")

    def test_max_tokens_positive(self):
        assert cv.MAX_TOKENS > 0

    def test_edge_voice_is_non_empty(self):
        assert isinstance(cv.EDGE_VOICE, str) and cv.EDGE_VOICE
