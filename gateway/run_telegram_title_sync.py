"""Manual two-way synchronization between Telegram forum-topic names and session titles.

Inbound: a user edits a topic name (``forum_topic_edited`` with a ``name``) on an active,
unambiguous Telegram topic binding. Outbound: Desktop/WebApp renames and ``/title`` on a
session bound to such a topic call ``editForumTopic`` from the gateway owning the bot.

Only the opt-in ``extra.topic_title_sync`` bot performs either direction. Sessions archive,
foreign-profile bindings, icon-only edits, duplicate or over-long titles and switched routes
are ignored. Programmatic edits are remembered briefly so their Telegram echo is never
mistaken for a user edit (no loops), and a bounded retry re-reads the session title before
each attempt so the latest confirmed manual title wins.
"""
from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from gateway.config import Platform
from gateway.session import SessionSource
from gateway.telegram_topic_title_sync import (
    MAX_SYNC_ATTEMPTS,
    RETRY_DELAYS_S,
    classify_topic_rename_failure,
    clean_inbound_topic_title,
    is_general_topic,
    is_programmatic_echo,
    note_programmatic_name,
    sanitize_topic_title,
    title_source_value,
    topic_title_sync_enabled,
)

logger = logging.getLogger("gateway.run")


@dataclass
class _TelegramTitleTarget:
    """One active Telegram topic binding resolved from a session or an inbound edit."""

    profile_name: str
    transport_profile: str
    chat_id: str
    thread_id: str
    kind: str  # "dm" | "forum"
    session_id: str
    session_key: str


@dataclass
class _TelegramTitleSyncState:
    """Per-topic ordering, echo window and pending retry state."""

    owner_profile: Optional[str]
    chat_id: str
    thread_id: str
    last_confirmed: Optional[str] = None
    last_applied: Optional[str] = None  # name the Telegram topic itself was last set to / observed carrying
    seq: int = 0
    programmatic: list = field(default_factory=list)
    worker: Optional[asyncio.Task] = None
    wake: asyncio.Event = field(default_factory=asyncio.Event)
    pending: Optional[tuple] = None


def _normalize_profile_name(value: Any) -> str:
    return str(value or "").strip() or "default"


class GatewayTelegramTitleSyncMixin:
    """Telegram topic-name <-> session-title manual sync methods for ``GatewayRunner``."""

    # ── opt-in / adapter lookup ──────────────────────────────────────────────────────────────

    @staticmethod
    def _telegram_title_sync_enabled_for_adapter(adapter: Any) -> bool:
        platform_cfg = getattr(adapter, "config", None)
        return topic_title_sync_enabled(getattr(platform_cfg, "extra", None))

    def _raw_telegram_adapter(self, target: _TelegramTitleTarget):
        """The live Telegram bot serving *target*'s transport profile, regardless of opt-in."""
        lookup = getattr(self, "_adapters_for_profile", None)
        if not callable(lookup):
            return None
        profile_key = target.transport_profile or target.profile_name
        adapters = lookup(profile_key)
        return adapters.get(Platform.TELEGRAM) if isinstance(adapters, dict) else None

    @staticmethod
    def _adapter_owner_marker(adapter: Any) -> Optional[str]:
        value = getattr(adapter, "_owner_profile", None)
        return str(value).strip() if isinstance(value, str) and value.strip() else None

    def _expected_adapter_owner_marker(self, profile_key: Any) -> Optional[str]:
        """Owner marker of the adapter this profile would run (None for the launch/primary bot)."""
        value = str(profile_key or "").strip() or "default"
        primary = getattr(self, "_primary_profile_name", None) or "default"
        return None if value in {"default", primary} else value

    def _telegram_title_sync_state_for_marker(self, marker: Optional[str], chat_id: Any,
                                              thread_id: Any) -> _TelegramTitleSyncState:
        states = self.__dict__.setdefault("_telegram_title_sync_states", {})
        key = (marker, str(chat_id), str(thread_id))
        state = states.get(key)
        if state is None:
            state = _TelegramTitleSyncState(owner_profile=marker, chat_id=str(chat_id),
                                            thread_id=str(thread_id))
            states[key] = state
        return state

    def _telegram_title_sync_state_for(self, adapter: Any, chat_id: Any, thread_id: Any) -> _TelegramTitleSyncState:
        return self._telegram_title_sync_state_for_marker(
            self._adapter_owner_marker(adapter), chat_id, thread_id)

    def _telegram_title_sync_state(self, adapter: Any, target: _TelegramTitleTarget) -> _TelegramTitleSyncState:
        return self._telegram_title_sync_state_for(adapter, target.chat_id, target.thread_id)

    @staticmethod
    def _note_title_sync_confirmed(state: _TelegramTitleSyncState, title: str) -> None:
        state.last_confirmed = title
        state.seq += 1

    @staticmethod
    def _telegram_title_bot_author(adapter: Any) -> str:
        """Actor marker of the bot that performs our programmatic topic edits (never a user)."""
        bot_id = getattr(getattr(adapter, "_bot", None), "id", None)
        if isinstance(bot_id, (int, str)) and str(bot_id).strip():
            return f"bot:{bot_id}"
        return "bot"

    @staticmethod
    def _telegram_title_source_author(source: Any) -> str:
        """Actor marker of an inbound topic edit's author: a bot echo or the editing user."""
        if getattr(source, "is_bot", False) is True:
            return "bot"
        user_id = str(getattr(source, "user_id", "") or "").strip()
        return f"user:{user_id}" if user_id else "user"

    # ── active-binding resolution ────────────────────────────────────────────────────────────

    def _title_sync_route_names_session(self, session_key: Any, session_id: Any) -> bool:
        """Fail-closed check that the live route still maps *session_key* to *session_id*."""
        if not session_key or not session_id:
            return False
        session_store = getattr(self, "session_store", None)
        peek = getattr(session_store, "peek_session_id", None) if session_store is not None else None
        if not callable(peek):
            return False
        try:
            routed = peek(str(session_key))
        except Exception:
            logger.debug("Telegram topic title route lookup failed for session key", exc_info=True)
            return False
        return isinstance(routed, str) and routed == str(session_id)

    def _title_sync_peek_route(self, session_key: Any) -> Optional[str]:
        if not session_key:
            return None
        session_store = getattr(self, "session_store", None)
        peek = getattr(session_store, "peek_session_id", None) if session_store is not None else None
        if not callable(peek):
            return None
        try:
            routed = peek(str(session_key))
        except Exception:
            logger.debug("Telegram topic title route peek failed for session key", exc_info=True)
            return None
        return routed if isinstance(routed, str) and routed else None

    @staticmethod
    def _title_sync_row_matches_topic(row: Any, *, chat_id: str, thread_id: str, chat_type: str,
                                      profile_name: str) -> bool:
        if row is None or bool(getattr(row, "archived", False)):
            return False
        if str(getattr(row, "source", "") or "").strip().lower() != "telegram":
            return False
        if str(getattr(row, "chat_type", "") or "").strip().lower() != chat_type:
            return False
        if str(getattr(row, "chat_id", "") or "").strip() != str(chat_id):
            return False
        if str(getattr(row, "thread_id", "") or "").strip() != str(thread_id):
            return False
        row_profile = getattr(row, "profile_name", None)
        if row_profile is not None and str(row_profile).strip():
            if _normalize_profile_name(row_profile) != _normalize_profile_name(profile_name):
                return False
        return True

    @staticmethod
    def _title_sync_transport_profile(row: Any, profile_name: str) -> str:
        transport = str(getattr(row, "transport_profile", "") or "").strip()
        return transport or _normalize_profile_name(profile_name)

    def _dm_title_target_from_binding(self, routing: Any, sessions: Any, profile_name: str, binding: Any, *,
                                      expected_user_id: Optional[str] = None) -> Optional[_TelegramTitleTarget]:
        if binding is None or _normalize_profile_name(getattr(binding, "profile_name", None)) != profile_name:
            return None
        chat_id = str(getattr(binding, "chat_id", "") or "").strip()
        thread_id = str(getattr(binding, "thread_id", "") or "").strip()
        session_id = str(getattr(binding, "session_id", "") or "").strip()
        if not chat_id or not thread_id or is_general_topic(thread_id) or not session_id:
            return None
        if expected_user_id is not None and str(getattr(binding, "user_id", "") or "").strip() != expected_user_id:
            return None
        if not self._title_sync_route_names_session(binding.session_key, session_id):
            return None
        try:
            enabled = routing.is_topic_mode_enabled(
                chat_id=chat_id, user_id=str(binding.user_id or ""), profile_name=profile_name)
        except Exception:
            logger.debug("Telegram topic title mode check failed: chat=%s thread=%s",
                         chat_id, thread_id, exc_info=True)
            enabled = False
        if not enabled:
            return None
        row = sessions.get(session_id)
        if not self._title_sync_row_matches_topic(
                row, chat_id=chat_id, thread_id=thread_id, chat_type="dm", profile_name=profile_name):
            return None
        return _TelegramTitleTarget(
            profile_name=profile_name, transport_profile=self._title_sync_transport_profile(row, profile_name),
            chat_id=chat_id, thread_id=thread_id, kind="dm", session_id=session_id,
            session_key=str(binding.session_key or ""))

    def _forum_title_target_from_row(self, sessions: Any, profile_name: str, session_id: str, *,
                                     chat_id: Optional[str] = None, thread_id: Optional[str] = None,
                                     session_key: Optional[str] = None) -> Optional[_TelegramTitleTarget]:
        row = sessions.get(session_id)
        if row is None or str(getattr(row, "chat_type", "") or "").strip().lower() != "forum":
            return None
        row_chat = str(getattr(row, "chat_id", "") or "").strip()
        row_thread = str(getattr(row, "thread_id", "") or "").strip()
        if not row_chat or not row_thread or is_general_topic(row_thread):
            return None
        if chat_id is not None and row_chat != str(chat_id):
            return None
        if thread_id is not None and row_thread != str(thread_id):
            return None
        if not self._title_sync_row_matches_topic(
                row, chat_id=row_chat, thread_id=row_thread, chat_type="forum", profile_name=profile_name):
            return None
        row_key = str(getattr(row, "session_key", "") or "").strip()
        if not row_key or (session_key is not None and row_key != str(session_key)):
            return None
        if not self._title_sync_route_names_session(row_key, session_id):
            return None
        return _TelegramTitleTarget(
            profile_name=profile_name, transport_profile=self._title_sync_transport_profile(row, profile_name),
            chat_id=row_chat, thread_id=row_thread, kind="forum", session_id=session_id, session_key=row_key)

    def _resolve_manual_title_target_sync(self, store: Any, profile_name: str,
                                          session_id: str) -> Optional[_TelegramTitleTarget]:
        """The single active topic binding for *session_id* in *profile_name*, else None."""
        routing, sessions = getattr(store, "routing", None), getattr(store, "sessions", None)
        if routing is None or sessions is None or not session_id:
            return None
        profile_name = _normalize_profile_name(profile_name)
        candidates: list[str] = []
        try:
            tip = store.lineage.tip(session_id)
        except Exception:
            logger.debug("Telegram topic title lineage lookup failed for session %s",
                         session_id, exc_info=True)
            tip = None
        for sid in (session_id, tip):
            text = str(sid or "").strip()
            if text and text not in candidates:
                candidates.append(text)
        found: dict[tuple, _TelegramTitleTarget] = {}
        for sid in candidates:
            try:
                binding = routing.get_topic_binding_for_session(session_id=sid)
            except Exception:
                logger.debug("Telegram topic title binding lookup failed for session %s", sid, exc_info=True)
                binding = None
            target = self._dm_title_target_from_binding(routing, sessions, profile_name, binding)
            if target is not None:
                found[("dm", target.chat_id, target.thread_id, target.session_id)] = target
            forum = self._forum_title_target_from_row(sessions, profile_name, sid)
            if forum is not None:
                found[("forum", forum.chat_id, forum.thread_id, forum.session_id)] = forum
        if len(found) != 1:
            return None
        return next(iter(found.values()))

    def _resolve_inbound_telegram_title_target(self, store: Any, source: SessionSource,
                                               adapter: Any) -> Optional[_TelegramTitleTarget]:
        """The active binding an edited topic names; DM topics and forum groups only."""
        routing, sessions = getattr(store, "routing", None), getattr(store, "sessions", None)
        if routing is None or sessions is None or getattr(source, "platform", None) != Platform.TELEGRAM:
            return None
        profile_name = _normalize_profile_name(getattr(source, "profile", None))
        chat_id = str(getattr(source, "chat_id", "") or "").strip()
        thread_id = str(getattr(source, "thread_id", "") or "").strip()
        user_id = str(getattr(source, "user_id", "") or "").strip()
        chat_type = str(getattr(source, "chat_type", "") or "").strip().lower()
        if not chat_id or not thread_id or is_general_topic(thread_id) or not user_id:
            return None
        if chat_type == "dm":
            try:
                binding = routing.get_topic_binding(chat_id=chat_id, thread_id=thread_id, profile_name=profile_name)
            except Exception:
                logger.debug("Telegram topic edit binding lookup failed: chat=%s thread=%s",
                             chat_id, thread_id, exc_info=True)
                binding = None
            return self._dm_title_target_from_binding(
                routing, sessions, profile_name, binding, expected_user_id=user_id)
        if chat_type == "forum":
            session_key = self._session_key_for_source(source)  # ty: ignore[missing-attribute]  # GatewayRunner mixin
            session_id = self._title_sync_peek_route(session_key)
            if not session_id:
                return None
            return self._forum_title_target_from_row(
                sessions, profile_name, session_id, chat_id=chat_id, thread_id=thread_id, session_key=session_key)
        return None

    # ── inbound: forum_topic_edited name -> session title ────────────────────────────────────

    async def _handle_telegram_forum_topic_edited(self, event: dict, source: SessionSource) -> None:
        """Apply an authorized manual topic rename to the active bound session's title."""
        if getattr(source, "platform", None) != Platform.TELEGRAM:
            return
        payload = event.get("payload") if isinstance(event, dict) else None
        name = payload.get("name") if isinstance(payload, dict) else None
        title = clean_inbound_topic_title(name)
        if not title:
            return
        adapter = self._delivery_adapter_for(source)  # ty: ignore[missing-attribute]  # GatewayRunner mixin
        if adapter is None or not self._telegram_title_sync_enabled_for_adapter(adapter):
            return
        allowed = getattr(adapter, "topic_title_edit_allowed", None)
        if callable(allowed):
            chat_text = str(getattr(source, "chat_id", "") or "")
            thread_text = str(source.thread_id) if getattr(source, "thread_id", None) is not None else None
            chat_kind = str(getattr(source, "chat_type", "") or "")
            try:
                try:
                    verdict = await asyncio.to_thread(allowed, chat_text, thread_text, chat_type=chat_kind)
                except TypeError:
                    verdict = await asyncio.to_thread(allowed, chat_text, thread_text)
            except Exception:
                logger.debug("Telegram topic edit authorization check failed: chat=%s thread=%s",
                             chat_text, thread_text, exc_info=True)
                verdict = False
            if verdict is False:
                return
        from gateway.session_detached import detached_route_of
        if detached_route_of(source) is not None:
            return
        store = self.persistence  # ty: ignore[missing-attribute]  # GatewayRunner mixin
        if store is None:
            return
        token_fn = getattr(self, "_telegram_topic_publication_token", None)
        moved_fn = getattr(self, "_telegram_topic_publication_moved", None)
        token = token_fn(source) if callable(token_fn) else None
        try:
            target = await asyncio.to_thread(self._resolve_inbound_telegram_title_target, store, source, adapter)
        except Exception:
            logger.debug("Telegram topic edit binding resolution failed", exc_info=True)
            return
        if target is None:
            return
        if token is not None and callable(moved_fn) and moved_fn(source, token):
            return
        state = self._telegram_title_sync_state(adapter, target)
        if is_programmatic_echo(state.programmatic, title, time.monotonic(),
                                author=self._telegram_title_source_author(source)):
            return
        try:
            current = await store.aio.sessions.get_title(target.session_id)
        except Exception:
            logger.debug("Telegram topic edit title read failed for session %s", target.session_id, exc_info=True)
            return
        if current == title:
            self._note_title_sync_confirmed(state, title)
            state.last_applied = title
            return
        try:
            updated = await store.aio.sessions.set_title(target.session_id, title)
        except ValueError:
            logger.debug("Telegram topic edit ignored: title unavailable for session %s", target.session_id)
            return
        except Exception:
            logger.debug("Telegram topic edit title write failed for session %s", target.session_id, exc_info=True)
            return
        if not updated:
            return
        self._note_title_sync_confirmed(state, title)
        # The topic itself now carries this manual name. A stale outbound edit in flight will
        # record its own applied name when it completes and re-align the topic afterwards.
        state.last_applied = title
        logger.info("Telegram topic edit updated session title: session=%s chat=%s thread=%s",
                    target.session_id, target.chat_id, target.thread_id)

    # ── outbound: manual session rename -> editForumTopic ────────────────────────────────────

    def _manual_title_sync_resolved_sync(self, store: Any, profile_name: str,
                                         session_id: str) -> Optional[tuple[_TelegramTitleTarget, str]]:
        """Current user title and active target for *session_id*, re-read before every attempt."""
        target = self._resolve_manual_title_target_sync(store, profile_name, session_id)
        if target is None:
            return None
        row = store.sessions.get(target.session_id)
        if row is None or bool(getattr(row, "archived", False)):
            return None
        if title_source_value(getattr(row, "title_source", None)) != "user":
            return None
        title = getattr(row, "title", None)
        if not isinstance(title, str) or not title.strip():
            return None
        topic_name = sanitize_topic_title(title)
        return (target, topic_name) if topic_name else None

    async def _edit_telegram_topic_name(self, adapter: Any, target: _TelegramTitleTarget, title: str) -> str:
        """Call the owning bot's ``editForumTopic`` and classify the outcome."""
        rename_impl = getattr(type(adapter), "rename_forum_topic", None)
        try:
            if callable(rename_impl):
                await adapter.rename_forum_topic(chat_id=target.chat_id, thread_id=target.thread_id, name=title)
            else:
                bot = getattr(adapter, "_bot", None)
                edit_forum_topic = getattr(bot, "edit_forum_topic", None) or getattr(bot, "editForumTopic", None)
                if edit_forum_topic is None:
                    return "unavailable"
                try:
                    await edit_forum_topic(
                        chat_id=int(target.chat_id), message_thread_id=int(target.thread_id), name=title)
                except (TypeError, ValueError):
                    await edit_forum_topic(chat_id=target.chat_id, message_thread_id=target.thread_id, name=title)
        except Exception as exc:
            outcome = classify_topic_rename_failure(exc)
            logger.debug("Telegram topic title edit failed: chat=%s thread=%s outcome=%s",
                         target.chat_id, target.thread_id, outcome, exc_info=True)
            return outcome
        return "ok"

    def _ensure_telegram_title_sync_worker(self, state: _TelegramTitleSyncState) -> None:
        worker = state.worker
        if worker is not None and not worker.done():
            state.wake.set()
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        task = loop.create_task(self._telegram_title_sync_worker(state))
        state.worker = task
        tasks = self.__dict__.setdefault("_background_tasks", set())
        if isinstance(tasks, set):
            tasks.add(task)

        def _done(finished: asyncio.Task) -> None:
            if isinstance(tasks, set):
                tasks.discard(finished)
            if not finished.cancelled() and finished.exception() is not None:
                logger.debug("Telegram topic title sync worker failed", exc_info=finished.exception())

        task.add_done_callback(_done)

    async def _telegram_title_sync_worker(self, state: _TelegramTitleSyncState) -> None:
        """Deliver the current manual title, re-reading it before each attempt (latest wins)."""
        attempts = 0
        try:
            while True:
                pending = state.pending
                if pending is None:
                    break
                session_id, profile_name, store = pending
                try:
                    resolved = await asyncio.to_thread(
                        self._manual_title_sync_resolved_sync, store, profile_name, session_id)
                except Exception:
                    logger.debug("Telegram topic title sync resolution failed", exc_info=True)
                    break
                if resolved is None:
                    state.pending = None
                    break
                target, title = resolved
                adapter = self._raw_telegram_adapter(target)
                if adapter is None:
                    break  # offline or replaced bot: keep the pending request for reconnect
                if not self._telegram_title_sync_enabled_for_adapter(adapter):
                    state.pending = None  # opt-in turned off: forget the pending rename
                    break
                if self._adapter_owner_marker(adapter) != state.owner_profile:
                    break
                if state.last_confirmed == title and state.last_applied == title:
                    state.pending = None
                    break
                seq_before = state.seq
                note_programmatic_name(state.programmatic, title, time.monotonic(),
                                       author=self._telegram_title_bot_author(adapter))
                outcome = await self._edit_telegram_topic_name(adapter, target, title)
                if outcome in ("ok", "unchanged"):
                    state.last_applied = title
                    if state.seq == seq_before:
                        self._note_title_sync_confirmed(state, title)
                        logger.debug("Telegram topic title synchronized: session=%s chat=%s thread=%s",
                                     target.session_id, target.chat_id, target.thread_id)
                    else:
                        # A manual topic edit landed while this programmatic edit was in flight:
                        # the topic now shows the stale name. Re-read the latest manual title and
                        # align the topic with it instead of stopping on the stale completion.
                        logger.debug("Telegram topic title sync stale edit re-aligns: session=%s chat=%s thread=%s",
                                     target.session_id, target.chat_id, target.thread_id)
                        if state.pending is None:
                            state.pending = (session_id, profile_name, store)
                    attempts = 0
                    continue  # re-read: a newer manual title may have landed during the call
                if outcome == "permanent":
                    logger.debug("Telegram topic title edit refused by Telegram: chat=%s thread=%s",
                                 target.chat_id, target.thread_id)
                    state.pending = None
                    break
                # A failed/timed-out edit may still have reached Telegram: forget what we believed
                # the topic carried so the next attempt re-applies and verifies the current title.
                state.last_applied = None
                attempts += 1
                if outcome == "unavailable" or attempts >= MAX_SYNC_ATTEMPTS:
                    logger.debug("Telegram topic title sync deferred for reconnect: chat=%s thread=%s outcome=%s",
                                 target.chat_id, target.thread_id, outcome)
                    break
                delay = RETRY_DELAYS_S[min(attempts - 1, len(RETRY_DELAYS_S) - 1)]
                state.wake.clear()
                try:
                    await asyncio.wait_for(state.wake.wait(), timeout=delay)
                except TimeoutError:
                    pass
                else:
                    attempts = 0  # a new manual change woke the worker: fresh bounded attempts
        finally:
            if state.worker is asyncio.current_task():
                state.worker = None

    async def _run_manual_telegram_topic_title_sync(self, session_id: str, profile_name: str, store: Any) -> None:
        try:
            target = await asyncio.to_thread(
                self._resolve_manual_title_target_sync, store, profile_name, session_id)
            if target is None:
                return
            raw_adapter = self._raw_telegram_adapter(target)
            if raw_adapter is not None and not self._telegram_title_sync_enabled_for_adapter(raw_adapter):
                return
            marker = (self._adapter_owner_marker(raw_adapter) if raw_adapter is not None
                      else self._expected_adapter_owner_marker(target.transport_profile or target.profile_name))
            state = self._telegram_title_sync_state_for_marker(marker, target.chat_id, target.thread_id)
            state.pending = (str(target.session_id), _normalize_profile_name(profile_name), store)
            state.wake.clear()
            self._ensure_telegram_title_sync_worker(state)
        except Exception:
            logger.debug("Manual Telegram topic title sync scheduling failed", exc_info=True)

    def schedule_manual_telegram_topic_title_sync(self, *, session_id: str, profile_name: Any,
                                                  store: Any) -> bool:
        """Schedule an outbound topic rename for a manual session-title change (off the caller)."""
        if not isinstance(session_id, str) or not session_id.strip() or store is None:
            return False
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return False
        task = loop.create_task(self._run_manual_telegram_topic_title_sync(
            session_id.strip(), _normalize_profile_name(profile_name), store))
        tasks = self.__dict__.setdefault("_background_tasks", set())
        if isinstance(tasks, set):
            tasks.add(task)

        def _done(finished: asyncio.Task) -> None:
            if isinstance(tasks, set):
                tasks.discard(finished)
            if not finished.cancelled() and finished.exception() is not None:
                logger.debug("Manual Telegram topic title sync task failed", exc_info=finished.exception())

        task.add_done_callback(_done)
        return True

    def schedule_manual_telegram_topic_title_sync_for_home(self, session_id: str, home: str) -> bool:
        """Control-socket entry: schedule a sync for a session in a served profile home."""
        if not isinstance(session_id, str) or not session_id.strip() or not isinstance(home, str) or not home:
            return False
        try:
            home_path = Path(home).expanduser().resolve()
        except (OSError, ValueError):
            return False
        from gateway.session_authorities import authority_for_home, served_profile_name
        from gateway.session_persistence import authority_persistence
        authority = authority_for_home(self, home_path)
        if authority is None:
            return False
        store = authority_persistence(authority)
        if store is None:
            return False
        # The served authority names the canonical home and its own persistence; never fall back
        # to the gateway's ambient launch profile store.
        authority_home = Path(str(authority.profile_id)).expanduser()
        profile_name = served_profile_name(authority_home)
        return self.schedule_manual_telegram_topic_title_sync(
            session_id=session_id, profile_name=profile_name, store=store)

    def resume_telegram_topic_title_sync(self, adapter: Any = None) -> None:
        """After a Telegram reconnect, retry pending topic renames (each re-checks the current title)."""
        states = self.__dict__.get("_telegram_title_sync_states")
        if not isinstance(states, dict):
            return
        owner = self._adapter_owner_marker(adapter) if adapter is not None else None
        for state in list(states.values()):
            if state.pending is None:
                continue
            if adapter is not None and state.owner_profile != owner:
                continue
            state.wake.clear()
            self._ensure_telegram_title_sync_worker(state)

    # ── hooks shared with the existing auto-rename path (echo guard) ─────────────────────────

    def _note_telegram_topic_programmatic_name(self, adapter: Any, *, chat_id: Any, thread_id: Any,
                                               name: str) -> None:
        """Remember a rename Hermes just performed so its Telegram echo is not read as manual."""
        if not name:
            return
        state = self._telegram_title_sync_state_for(adapter, chat_id, thread_id)
        note_programmatic_name(state.programmatic, name, time.monotonic(),
                               author=self._telegram_title_bot_author(adapter))
        state.last_confirmed = name
        state.last_applied = name
        state.seq += 1
