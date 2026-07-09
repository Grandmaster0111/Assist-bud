#!/bin/bash
echo "=== System packages ==="
sudo apt install ffmpeg mpg123 -y

echo ""
echo "=== Python packages ==="
pip install -r requirements.txt

echo ""
echo "=== Done! ==="
echo "  1. Set your API key:  export GEMINI_API_KEY='your-key'"
echo "  2. Run:               python app.py"
echo "  3. Open:              http://localhost:8000"