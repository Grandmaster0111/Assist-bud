"""
Add the project root to sys.path so all test modules can import app, fast_tts,
and claude_voice directly without a package install.
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
