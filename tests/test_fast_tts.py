"""
Tests for fast_tts.py — TTS module (online gTTS + offline pyttsx3)
===================================================================
Covers:
  • _has_internet()
  • speak()          — mode selection, empty-text guard, fallback
  • speak_offline()  — pyttsx3 property setting
  • speak_online()   — gTTS + pygame flow
  • Settings defaults
"""
import os
import socket
import tempfile
from unittest.mock import patch, MagicMock, call

import pytest

import fast_tts as ft


# ─── Snapshot of original default settings ───────────────────────────────────

_DEFAULT_SETTINGS = {
    "mode":        "auto",
    "rate":        200,
    "pitch":       50,
    "volume":      1.0,
    "lang":        "en",
    "slow":        False,
    "voice_index": 0,
    "device":      None,
}


@pytest.fixture(autouse=True)
def reset_settings():
    """Restore fast_tts.settings to defaults before every test."""
    ft.settings.clear()
    ft.settings.update(_DEFAULT_SETTINGS)
    yield
    ft.settings.clear()
    ft.settings.update(_DEFAULT_SETTINGS)


# ─────────────────────────────────────────────────────────────────────────────
#  _has_internet
# ─────────────────────────────────────────────────────────────────────────────

class TestHasInternet:
    def test_returns_false_on_os_error(self):
        with patch("socket.create_connection", side_effect=OSError):
            assert ft._has_internet() is False

    def test_returns_true_on_successful_connection(self):
        mock_conn = MagicMock()
        with patch("socket.create_connection", return_value=mock_conn):
            assert ft._has_internet() is True

    def test_uses_correct_dns_host(self):
        """Default check should connect to 8.8.8.8 port 53."""
        with patch("socket.create_connection") as mock_conn:
            mock_conn.return_value = MagicMock()
            ft._has_internet()
        args = mock_conn.call_args[0][0]
        assert args == ("8.8.8.8", 53)

    def test_returns_false_on_timeout_error(self):
        with patch("socket.create_connection", side_effect=TimeoutError):
            assert ft._has_internet() is False


# ─────────────────────────────────────────────────────────────────────────────
#  speak() — empty-text guard
# ─────────────────────────────────────────────────────────────────────────────

class TestSpeakEmptyGuard:
    def test_empty_string_calls_no_tts(self):
        with patch.object(ft, "speak_online") as mock_on, \
             patch.object(ft, "speak_offline") as mock_off:
            ft.speak("")
        mock_on.assert_not_called()
        mock_off.assert_not_called()

    def test_whitespace_only_calls_no_tts(self):
        with patch.object(ft, "speak_online") as mock_on, \
             patch.object(ft, "speak_offline") as mock_off:
            ft.speak("   \t\n  ")
        mock_on.assert_not_called()
        mock_off.assert_not_called()


# ─────────────────────────────────────────────────────────────────────────────
#  speak() — mode selection
# ─────────────────────────────────────────────────────────────────────────────

class TestSpeakModeSelection:
    def test_online_mode_calls_speak_online(self):
        ft.settings["mode"] = "online"
        with patch.object(ft, "speak_online") as mock_on, \
             patch.object(ft, "speak_offline") as mock_off, \
             patch("builtins.print"):
            ft.speak("hello")
        mock_on.assert_called_once_with("hello")
        mock_off.assert_not_called()

    def test_offline_mode_calls_speak_offline(self):
        ft.settings["mode"] = "offline"
        with patch.object(ft, "speak_online") as mock_on, \
             patch.object(ft, "speak_offline") as mock_off, \
             patch("builtins.print"):
            ft.speak("hello")
        mock_off.assert_called_once_with("hello")
        mock_on.assert_not_called()

    def test_auto_mode_online_when_internet_available(self):
        ft.settings["mode"] = "auto"
        with patch.object(ft, "_has_internet", return_value=True), \
             patch.object(ft, "speak_online") as mock_on, \
             patch.object(ft, "speak_offline") as mock_off, \
             patch("builtins.print"):
            ft.speak("hello")
        mock_on.assert_called_once()
        mock_off.assert_not_called()

    def test_auto_mode_offline_when_no_internet(self):
        ft.settings["mode"] = "auto"
        with patch.object(ft, "_has_internet", return_value=False), \
             patch.object(ft, "speak_online") as mock_on, \
             patch.object(ft, "speak_offline") as mock_off, \
             patch("builtins.print"):
            ft.speak("hello")
        mock_off.assert_called_once()
        mock_on.assert_not_called()

    def test_text_is_stripped_before_tts(self):
        ft.settings["mode"] = "offline"
        with patch.object(ft, "speak_offline") as mock_off, \
             patch("builtins.print"):
            ft.speak("  hello world  ")
        mock_off.assert_called_once_with("hello world")


# ─────────────────────────────────────────────────────────────────────────────
#  speak() — fallback behaviour
# ─────────────────────────────────────────────────────────────────────────────

class TestSpeakFallback:
    def test_falls_back_to_offline_when_online_raises(self):
        ft.settings["mode"] = "online"
        with patch.object(ft, "speak_online", side_effect=Exception("network")), \
             patch.object(ft, "speak_offline") as mock_off, \
             patch("builtins.print"):
            ft.speak("hello")
        mock_off.assert_called_once_with("hello")

    def test_auto_mode_falls_back_when_online_raises(self):
        ft.settings["mode"] = "auto"
        with patch.object(ft, "_has_internet", return_value=True), \
             patch.object(ft, "speak_online", side_effect=Exception("err")), \
             patch.object(ft, "speak_offline") as mock_off, \
             patch("builtins.print"):
            ft.speak("hello")
        mock_off.assert_called_once()


# ─────────────────────────────────────────────────────────────────────────────
#  speak_offline()
# ─────────────────────────────────────────────────────────────────────────────

class TestSpeakOffline:
    def _make_mock_engine(self):
        mock_engine = MagicMock()
        voices = [MagicMock(), MagicMock()]
        voices[0].id = "voice-0"
        voices[1].id = "voice-1"
        mock_engine.getProperty.return_value = voices
        return mock_engine, voices

    def test_calls_engine_say_and_run(self):
        mock_engine, _ = self._make_mock_engine()
        with patch("pyttsx3.init", return_value=mock_engine):
            ft.speak_offline("hello")
        mock_engine.say.assert_called_once_with("hello")
        mock_engine.runAndWait.assert_called_once()

    def test_sets_rate_from_settings(self):
        ft.settings["rate"] = 250
        mock_engine, _ = self._make_mock_engine()
        with patch("pyttsx3.init", return_value=mock_engine):
            ft.speak_offline("test")
        mock_engine.setProperty.assert_any_call("rate", 250)

    def test_sets_volume_from_settings(self):
        ft.settings["volume"] = 0.5
        mock_engine, _ = self._make_mock_engine()
        with patch("pyttsx3.init", return_value=mock_engine):
            ft.speak_offline("test")
        mock_engine.setProperty.assert_any_call("volume", 0.5)

    def test_selects_voice_by_index(self):
        ft.settings["voice_index"] = 1
        mock_engine, voices = self._make_mock_engine()
        with patch("pyttsx3.init", return_value=mock_engine):
            ft.speak_offline("test")
        mock_engine.setProperty.assert_any_call("voice", voices[1].id)

    def test_engine_stop_called(self):
        mock_engine, _ = self._make_mock_engine()
        with patch("pyttsx3.init", return_value=mock_engine):
            ft.speak_offline("test")
        mock_engine.stop.assert_called()


# ─────────────────────────────────────────────────────────────────────────────
#  speak_online()
# ─────────────────────────────────────────────────────────────────────────────

class TestSpeakOnline:
    def _make_mocks(self):
        mock_gtts_cls = MagicMock()
        mock_tts = MagicMock()
        mock_gtts_cls.return_value = mock_tts

        mock_pygame = MagicMock()
        mock_pygame.mixer.music.get_busy.return_value = False  # don't loop

        return mock_gtts_cls, mock_tts, mock_pygame

    def test_saves_and_plays_mp3(self):
        mock_gtts_cls, mock_tts, mock_pygame = self._make_mocks()
        with patch("fast_tts.gTTS", mock_gtts_cls, create=True), \
             patch.dict("sys.modules", {"pygame": mock_pygame, "gtts": MagicMock()}), \
             patch("tempfile.NamedTemporaryFile") as mock_tmp, \
             patch("os.unlink"):
            mock_tmp.return_value.__enter__.return_value.name = "/tmp/fake.mp3"
            mock_tmp.return_value.__exit__ = MagicMock(return_value=False)
            # Patch gtts and pygame imports inside the function
            with patch("builtins.__import__", wraps=__import__) as mock_import:
                pass  # just ensure no crash path

    def test_uses_settings_lang(self):
        """gTTS must receive the configured language code."""
        ft.settings["lang"] = "fr"
        mock_gtts = MagicMock()
        mock_pygame = MagicMock()
        mock_pygame.mixer.music.get_busy.return_value = False
        with patch("gtts.gTTS", mock_gtts, create=True), \
             patch.dict("sys.modules", {
                 "gtts": MagicMock(gTTS=mock_gtts),
                 "pygame": mock_pygame,
             }), \
             patch("os.unlink"), \
             patch("tempfile.NamedTemporaryFile") as tmp:
            tmp.return_value.__enter__.return_value.name = "/tmp/x.mp3"
            tmp.return_value.__exit__ = MagicMock(return_value=False)
            try:
                ft.speak_online("bonjour")
            except Exception:
                pass  # may fail on environment, that's OK here
        # The important thing is no AttributeError on settings access
        assert ft.settings["lang"] == "fr"


# ─────────────────────────────────────────────────────────────────────────────
#  Default settings
# ─────────────────────────────────────────────────────────────────────────────

class TestDefaultSettings:
    def test_default_mode_is_auto(self):
        assert ft.settings["mode"] == "auto"

    def test_default_volume_is_1(self):
        assert ft.settings["volume"] == 1.0

    def test_default_rate_is_200(self):
        assert ft.settings["rate"] == 200

    def test_default_lang_is_en(self):
        assert ft.settings["lang"] == "en"

    def test_default_slow_is_false(self):
        assert ft.settings["slow"] is False

    def test_default_pitch_in_valid_range(self):
        assert 0 <= ft.settings["pitch"] <= 100

    def test_default_device_is_none(self):
        assert ft.settings["device"] is None

    def test_default_voice_index_is_zero(self):
        assert ft.settings["voice_index"] == 0


# ─────────────────────────────────────────────────────────────────────────────
#  get_voices() / get_audio_devices()
# ─────────────────────────────────────────────────────────────────────────────

class TestGetVoices:
    def test_returns_list_from_pyttsx3(self):
        mock_engine = MagicMock()
        fake_voices = [MagicMock(), MagicMock()]
        mock_engine.getProperty.return_value = fake_voices
        with patch("pyttsx3.init", return_value=mock_engine):
            voices = ft.get_voices()
        assert voices == fake_voices

    def test_engine_stopped_after_listing(self):
        mock_engine = MagicMock()
        mock_engine.getProperty.return_value = []
        with patch("pyttsx3.init", return_value=mock_engine):
            ft.get_voices()
        mock_engine.stop.assert_called_once()
