#!/usr/bin/env python3
"""
Run all test cases for the Assist-bud Voice Assistant project.

Usage:
    python run_tests.py              # run all tests
    python run_tests.py -v           # verbose output
    python run_tests.py -k app       # filter: only app tests
    python run_tests.py -k tts       # filter: only fast_tts tests
    python run_tests.py -k voice     # filter: only claude_voice tests
    python run_tests.py --tb=short   # short tracebacks (default)

Any additional flags are forwarded directly to pytest.
"""
import sys
import os
import subprocess

ROOT = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.join(ROOT, "tests")
PYTHON = sys.executable


def main():
    base_args = [
        PYTHON, "-m", "pytest",
        TESTS_DIR,
        "-v",                       # verbose: show each test name
        "--tb=short",               # short tracebacks on failure
        "--no-header",              # cleaner output
        "-p", "no:warnings",        # suppress third-party warnings
    ]

    # Forward any extra CLI args the user passed
    extra = sys.argv[1:]
    cmd = base_args + extra

    print("=" * 60)
    print("  Assist-bud — Test Suite")
    print(f"  Tests: {TESTS_DIR}")
    print("=" * 60)
    print()

    result = subprocess.run(cmd, cwd=ROOT)
    sys.exit(result.returncode)


if __name__ == "__main__":
    main()
