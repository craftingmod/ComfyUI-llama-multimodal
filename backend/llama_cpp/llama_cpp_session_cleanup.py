from __future__ import annotations

import atexit
import logging
from threading import RLock
from typing import Protocol


class _ClosableSession(Protocol):
    def close(self) -> None: ...


_logger = logging.getLogger(__name__)
_sessions: set[_ClosableSession] = set()
_sessions_lock = RLock()
_prompt_epoch = 0


def current_prompt_epoch() -> int:
    with _sessions_lock:
        return _prompt_epoch


def advance_prompt_epoch() -> int:
    global _prompt_epoch
    with _sessions_lock:
        _prompt_epoch += 1
        return _prompt_epoch


def track_session(session: _ClosableSession) -> None:
    with _sessions_lock:
        _sessions.add(session)


def untrack_session(session: _ClosableSession) -> None:
    with _sessions_lock:
        _sessions.discard(session)


def close_tracked_sessions() -> None:
    with _sessions_lock:
        sessions = tuple(_sessions)
        _sessions.clear()
    for session in sessions:
        try:
            session.close()
        except Exception:
            _logger.exception("Could not close a Llama.cpp session")


atexit.register(close_tracked_sessions)


__all__ = [
    "advance_prompt_epoch",
    "close_tracked_sessions",
    "current_prompt_epoch",
    "track_session",
    "untrack_session",
]
