"""Where everything is, and the import path: the engine (Code/Non-GUI) and the pygame-free parts of Code/GUI."""

from __future__ import annotations

import os
import sys

WEB_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODE_DIR = os.path.dirname(WEB_DIR)
PROJECT_DIR = os.path.dirname(CODE_DIR)
NON_GUI_DIR = os.path.join(CODE_DIR, "Non-GUI")
GUI_DIR = os.path.join(CODE_DIR, "GUI")
STATIC_DIR = os.path.join(WEB_DIR, "static")
DATA_DIR = os.environ.get("KEYFORGE_WEB_DATA") or os.path.join(WEB_DIR, "data")  # git-ignored
RATINGS_PATH = os.path.join(WEB_DIR, "bot_ratings.json")

for _p in (GUI_DIR, NON_GUI_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)
