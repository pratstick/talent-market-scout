"""Vercel's entry point. Vercel looks for `app` in this file."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from market_scout.web import app  # noqa: E402

__all__ = ["app"]
