"""Convenient root launcher for SentiEdge AI live demo."""

import sys
from pathlib import Path

# Ensure UTF-8 console output on Windows
if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if sys.stderr.encoding != "utf-8":
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from src.demo_module2 import main

if __name__ == "__main__":
    main()
