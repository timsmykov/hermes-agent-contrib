"""Pure helpers for manual Telegram forum-topic title synchronization.

Inbound topic renames (``forum_topic_edited``) and outbound session renames (Desktop,
WebApp, ``/title``) share these rules: the opt-in flag, title cleanup and length bounds,
transient/error classification for bounded retries, and the echo window that keeps a
programmatic ``editForumTopic`` from being read back as a manual user edit.
"""
from __future__ import annotations

import re
from typing import Any, Optional

TOPIC_TITLE_SYNC_EXTRA_KEY = "topic_title_sync"
MAX_TELEGRAM_TOPIC_NAME = 120  # Bot API accepts 128; keep room for multi-byte names
MAX_SYNC_ATTEMPTS = 3
RETRY_DELAYS_S = (0.25, 1.0)
PROGRAMMATIC_ECHO_WINDOW_S = 30.0

_TRUTHY = frozenset({"1", "true", "yes", "on", "y", "t"})
_GENERAL_TOPIC_IDS = frozenset({"", "1"})


def topic_title_sync_enabled(extra: Any) -> bool:
    """Whether the receiving bot opted in via ``extra.topic_title_sync`` (default off)."""
    if not isinstance(extra, dict):
        return False
    value = extra.get(TOPIC_TITLE_SYNC_EXTRA_KEY)
    if isinstance(value, str):
        return value.strip().lower() in _TRUTHY
    return bool(value)


def is_general_topic(thread_id: Any) -> bool:
    """True for a missing thread id or Telegram's General topic (``1``)."""
    return str(thread_id if thread_id is not None else "").strip() in _GENERAL_TOPIC_IDS


def sanitize_topic_title(title: str) -> str:
    """Bot API-safe topic name: collapse whitespace and cap at 120 chars with an ellipsis."""
    cleaned = re.sub(r"\s+", " ", str(title or "")).strip()
    if not cleaned:
        return ""
    if len(cleaned) <= MAX_TELEGRAM_TOPIC_NAME:
        return cleaned
    return cleaned[: MAX_TELEGRAM_TOPIC_NAME - 3].rstrip() + "..."


def clean_inbound_topic_title(name: Any) -> Optional[str]:
    """The session-title form of a Telegram topic name, or None when unusable.

    Uses the session store's own sanitizer (control/invisible chars stripped, whitespace
    collapsed, max 100 chars). An over-long or empty name is ignored rather than truncated,
    so the stored title never drifts from what the user typed in Telegram.
    """
    if not isinstance(name, str) or not name.strip():
        return None
    from persistence.conversation.sessions import sanitize_title
    try:
        return sanitize_title(name)
    except ValueError:
        return None


def title_source_value(source: Any) -> str:
    """The bare string value of a title provenance (enum, string, or None)."""
    value = getattr(source, "value", source)
    return str(value or "").strip().lower()


def classify_topic_rename_failure(exc: BaseException, *, text: str = "") -> str:
    """Classify an ``editForumTopic`` failure: ``unchanged``, ``retryable``, ``permanent``, ``unavailable``."""
    joined = " ".join((type(exc).__name__.lower(), str(exc).lower(), str(text or "").lower()))
    if any(marker in joined for marker in ("topic_not_modified", "topic not modified", "not modified")):
        return "unchanged"
    if any(marker in joined for marker in ("not connected", "adapter unavailable", "bot unavailable")):
        return "unavailable"
    if any(marker in joined for marker in (
        "retryafter", "retry after", "too many requests", "flood control", "flood wait",
        "timedout", "timed out", "timeout", "networkerror", "network error",
        "connectionerror", "connection error", "connection reset", "temporarily",
        "try again", "bad gateway", "internal server error", "service unavailable",
        " 429", "429 ", " 502", "502 ", " 503", "503 ", " 504", "504 ",
    )):
        return "retryable"
    if any(marker in joined for marker in (
        "badrequest", "bad request", "chat not found", "topic_deleted", "topic deleted",
        "topic_closed", "topic closed", "not enough rights", "not a forum", "forbidden",
        "invalidtoken", "invalid token", "unauthorized", "message thread not found",
        "message_thread_invalid", "not found",
    )):
        return "permanent"
    return "retryable"


def _echo_entry(entry: Any) -> tuple[str, float, str]:
    """``(name, stamp, author)`` for a programmatic echo record (also reads legacy 2-tuples)."""
    if isinstance(entry, (tuple, list)) and len(entry) >= 2:
        name = str(entry[0])
        try:
            stamp = float(entry[1])
        except (TypeError, ValueError):
            stamp = 0.0
        author = str(entry[2]) if len(entry) >= 3 and entry[2] is not None else ""
        return name, stamp, author
    return "", 0.0, ""


def _author_kind(author: Any) -> str:
    """Coarse author kind for echo matching: ``bot`` (our programmatic edit) or a user identity."""
    text = str(author or "").strip().lower()
    if not text:
        return ""
    if text == "bot" or text.startswith("bot:"):
        return "bot"
    return text


def note_programmatic_name(recent: list, name: str, now: float, *, author: str = "", cap: int = 8) -> None:
    """Record a programmatic topic name for the echo guard, pruning expired entries in place.

    Each entry also carries *author* (the bot identity that performed the edit) so a manual edit
    by a user that reuses an earlier programmatic name is not mistaken for our own echo.
    """
    recent.append((str(name), float(now), str(author or "")))
    cutoff = float(now) - PROGRAMMATIC_ECHO_WINDOW_S
    recent[:] = [entry for entry in recent
                 if _echo_entry(entry)[1] >= cutoff][-cap:]


def is_programmatic_echo(recent: list, name: str, now: float, *, author: str = "") -> bool:
    """True when *name* is the echo of a recent programmatic edit (not a user's manual rename).

    Only our own edit can echo: a programmatic record with a known bot author matches only a bot
    author, while a record without author information (legacy callers) falls back to matching the
    most recent programmatic name in the window. An earlier programmatic name (for example the
    ``X`` in a programmatic ``X -> Y``) is never treated as the current echo, so a manual ``X``
    after it is applied instead of swallowed.
    """
    cutoff = float(now) - PROGRAMMATIC_ECHO_WINDOW_S
    live = [entry for entry in (_echo_entry(e) for e in recent) if entry[1] >= cutoff]
    if not live:
        return False
    incoming = _author_kind(author)
    wanted = str(name)
    if incoming == "bot":
        # Our own bot's echo may refer to any programmatic edit still inside the window.
        return any(entry_name == wanted for entry_name, _stamp, _entry_author in live)
    matching = [entry for entry in live if entry[0] == wanted]
    if not matching:
        return False
    latest_name = max(live, key=lambda entry: entry[1])[0]
    for entry_name, _stamp, entry_author in matching:
        entry_kind = _author_kind(entry_author)
        if entry_kind and incoming and entry_kind != incoming:
            continue  # another author (e.g. the user) renamed the topic to this name
        if not entry_kind and latest_name != wanted:
            continue  # legacy un-authored record is only an echo while it is the latest programmatic name
        return True
    return False
