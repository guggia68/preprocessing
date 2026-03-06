#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

brew install python@3.11 ghostscript
/opt/homebrew/bin/python3.11 -m venv .venv311
.venv311/bin/pip install --upgrade pip
.venv311/bin/pip install docaligner-docsaid pillow opencv-python-headless img2pdf
