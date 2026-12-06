"""Vercel Python serverless entrypoint reusing the Audit Operations Console handler."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from voice_audit.server import _ConsoleState, _make_handler  # noqa: E402

_STATE = _ConsoleState(_ROOT / "policies")
_BaseHandler = _make_handler(_STATE)


class handler(_BaseHandler):
    """Vercel Python serverless handler class."""
