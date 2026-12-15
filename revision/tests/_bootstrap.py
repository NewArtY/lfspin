"""Shared test bootstrap: make ``awr1129a`` (and through it the deposited lfspin release) importable."""
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from awr1129a import paths  # noqa: E402,F401
