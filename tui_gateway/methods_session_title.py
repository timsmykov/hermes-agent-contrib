"""Session title helpers split from ``tui_gateway/methods_session.py`` (file-line ratchet).

Moved verbatim: the body closes over server.py globals through ``method_ctx.bind_module`` exactly as
before; publication still runs from the parent's ``register()``.
"""

from .method_ctx import bind_module
from .methods_session import _row_of


def _title_read(session: dict, persistence, key: str) -> str:
    """``session.title`` without ``title``: read it, applying a queued pending_title if possible."""
    fallback = session.get("pending_title") or ""
    try:
        resolved_title = persistence.sessions.get_title(key) or ""
        if not fallback:
            if resolved_title:
                session["pending_title"] = None
        elif (persistence.sessions.set_title(key, fallback)
              or ((_row_of(persistence.sessions.get(key)) or {}).get("title") or "").strip() == fallback):
            session["pending_title"] = None
            resolved_title = fallback
        elif not resolved_title:
            resolved_title = fallback
    except Exception:
        resolved_title = fallback
    return resolved_title


def register(server) -> None:
    """Publish this module's helper onto ``server`` (rebound to its globals)."""
    bind_module(globals(), server)