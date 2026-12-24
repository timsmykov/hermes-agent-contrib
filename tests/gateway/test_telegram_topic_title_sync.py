"""Manual two-way sync between Telegram forum-topic names and Hermes session titles.

Covers the opt-in ``extra.topic_title_sync`` path end to end:
* inbound ``forum_topic_edited`` name -> bound session title (user provenance), with safe
  authorization, active-binding, archive, duplicate, length, echo and race guards;
* outbound manual renames (``/title``, Desktop/WebApp ``session.mutate`` hook, cross-process
  control-socket notification) -> ``editForumTopic`` through the owning gateway;
* transient retry and reconnect behavior that re-checks the current title, with no polling.
"""

from __future__ import annotations

import asyncio
import inspect
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.platforms.event import MessageEvent
from gateway.session import SessionSource, build_session_key
from gateway.telegram_topic_title_sync import (
    classify_topic_rename_failure,
    is_programmatic_echo,
    note_programmatic_name,
    sanitize_topic_title,
    topic_title_sync_enabled,
)
from persistence.conversation.sessions import TitleSource
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.gateway.fixtures.storage_handles import storage_handle
from tests.gateway.test_telegram_topic_mode import _make_event, _make_runner, _make_source

USER = "208214988"
CHAT = USER
THREAD = "55"


class _FakeAdapter:
    """Owning Telegram bot double exposing the real ``rename_forum_topic`` surface."""

    def __init__(self, *, extra=None, call=None):
        self._owner_profile = None
        self.config = PlatformConfig(
            enabled=True, token="***",
            extra={"topic_title_sync": True} if extra is None else dict(extra))
        self._bot = None
        self.calls: list[tuple[str, str, str]] = []
        self._call = call

    async def rename_forum_topic(self, *, chat_id, thread_id, name):
        self.calls.append((str(chat_id), str(thread_id), name))
        if self._call is not None:
            result = self._call(len(self.calls), name)
            if inspect.isawaitable(result):
                await result


def _source(thread_id=THREAD, **fields):
    return SessionSource(
        platform=Platform.TELEGRAM, user_id=USER, chat_id=CHAT, user_name="tester",
        chat_type="dm", thread_id=thread_id, **fields,
    )


def _forum_source(thread_id="77", **fields):
    return SessionSource(
        platform=Platform.TELEGRAM, user_id=USER, chat_id="-100123", user_name="tester",
        chat_type="forum", thread_id=thread_id, **fields,
    )


def _session_key(source):
    return build_session_key(source, group_sessions_per_user=True, thread_sessions_per_user=False)


def _rig(tmp_path, *, source=None, session_id="sess-1", extra=None, bind_dm=True,
         archived=False, title=None, session_profile=None, binding_profile=None):
    source = source or _source()
    db = storage_handle(tmp_path)
    if source.chat_type == "dm":
        db.routing.enable_topic_mode(chat_id=str(source.chat_id), user_id=str(source.user_id))
    key = _session_key(source)
    seed_session(
        db, session_id, "telegram", user_id=str(source.user_id), chat_id=str(source.chat_id),
        chat_type=source.chat_type, thread_id=str(source.thread_id), session_key=key,
        title=title, archived=archived, profile_name=session_profile,
    )
    profile = str(getattr(source, "profile", None) or "").strip() or "default"
    if bind_dm and source.chat_type == "dm":
        db.routing.bind_topic(
            chat_id=str(source.chat_id), thread_id=str(source.thread_id), user_id=str(source.user_id),
            session_key=key, session_id=session_id, profile_name=binding_profile or profile,
        )
    runner = _make_runner(session_db=db)
    runner.config.platforms[Platform.TELEGRAM].extra.update(extra if extra is not None else {"topic_title_sync": True})
    adapter = runner.adapters[Platform.TELEGRAM]
    adapter.config = runner.config.platforms[Platform.TELEGRAM]
    adapter._owner_profile = None
    adapter._bot = MagicMock()
    adapter._bot.edit_forum_topic = AsyncMock()
    adapter.topic_title_edit_allowed = lambda *_a: True
    routes = {key: session_id}
    runner.session_store.peek_session_id.side_effect = lambda k: routes.get(k)
    return db, runner, adapter, routes, key


def _edited_event(name, *, chat_id=CHAT, thread_id=THREAD):
    return {
        "platform": "telegram", "event_type": "forum_topic_edited",
        "payload": {"chat_id": str(chat_id), "thread_id": str(thread_id), "name": name},
    }


async def _drain(runner, timeout=2.0):
    async def _wait():
        for _ in range(200):
            tasks = [t for t in list(getattr(runner, "_background_tasks", set()) or ())
                     if isinstance(t, asyncio.Task) and not t.done()]
            if not tasks:
                await asyncio.sleep(0)
                tasks = [t for t in list(getattr(runner, "_background_tasks", set()) or ())
                         if isinstance(t, asyncio.Task) and not t.done()]
                if not tasks:
                    return
            await asyncio.gather(*tasks, return_exceptions=True)
    await asyncio.wait_for(_wait(), timeout=timeout)


def _use_adapter(runner, adapter):
    runner.adapters = {Platform.TELEGRAM: adapter}


@pytest.mark.asyncio
async def test_inbound_dm_topic_edit_updates_user_title(tmp_path):
    db, runner, _adapter, _routes, _key = _rig(tmp_path)
    try:
        await runner._handle_telegram_forum_topic_edited(_edited_event("  New   Topic Name "), _source())
        assert db.sessions.get_title("sess-1") == "New Topic Name"
        assert db.sessions.get_title_source("sess-1") == TitleSource.USER
    finally:
        db.close()


@pytest.mark.asyncio
async def test_inbound_group_forum_topic_edit_updates_active_session(tmp_path):
    source = _forum_source()
    db, runner, _adapter, _routes, _key = _rig(tmp_path, source=source, bind_dm=False)
    try:
        await runner._handle_telegram_forum_topic_edited(
            _edited_event("Group Topic Title", chat_id="-100123", thread_id="77"), source)
        assert db.sessions.get_title("sess-1") == "Group Topic Title"
        assert db.sessions.get_title_source("sess-1") == TitleSource.USER
    finally:
        db.close()


@pytest.mark.asyncio
async def test_inbound_requires_opt_in(tmp_path):
    db, runner, _adapter, _routes, _key = _rig(tmp_path, extra={})
    try:
        await runner._handle_telegram_forum_topic_edited(_edited_event("Ignored Name"), _source())
        assert db.sessions.get_title("sess-1") is None
    finally:
        db.close()


@pytest.mark.asyncio
async def test_inbound_ignores_duplicate_archived_overlong_and_gate_refusal(tmp_path):
    db, runner, adapter, _routes, _key = _rig(tmp_path, title="Original")
    try:
        seed_session(db, "other", "telegram", title="Taken")
        seed_messages(db, "other", {"role": "user", "content": "keep this title"})
        await runner._handle_telegram_forum_topic_edited(_edited_event("Taken"), _source())
        assert db.sessions.get_title("sess-1") == "Original"
        await runner._handle_telegram_forum_topic_edited(_edited_event("x" * 101), _source())
        assert db.sessions.get_title("sess-1") == "Original"
        adapter.topic_title_edit_allowed = lambda *_a: False
        await runner._handle_telegram_forum_topic_edited(_edited_event("Blocked"), _source())
        assert db.sessions.get_title("sess-1") == "Original"
    finally:
        db.close()

    archived_home = tmp_path / "archived"
    archived_home.mkdir()
    archived_db, archived_runner, _a, _r, _k = _rig(archived_home, archived=True)
    try:
        await archived_runner._handle_telegram_forum_topic_edited(_edited_event("Archived Name"), _source())
        assert archived_db.sessions.get_title("sess-1") is None
    finally:
        archived_db.close()


@pytest.mark.asyncio
async def test_inbound_ignores_stale_route_and_foreign_profile(tmp_path):
    db, runner, _adapter, routes, key = _rig(tmp_path, title="Original")
    try:
        routes[key] = "switched-session"
        await runner._handle_telegram_forum_topic_edited(_edited_event("Stale Route"), _source())
        assert db.sessions.get_title("sess-1") == "Original"
    finally:
        db.close()

    foreign_home = tmp_path / "foreign"
    foreign_home.mkdir()
    foreign_db, foreign_runner, _a, _r, _k = _rig(foreign_home, title="Original", binding_profile="work")
    try:
        await foreign_runner._handle_telegram_forum_topic_edited(_edited_event("Foreign"), _source())
        assert foreign_db.sessions.get_title("sess-1") == "Original"
    finally:
        foreign_db.close()


@pytest.mark.asyncio
async def test_inbound_ignores_programmatic_echo(tmp_path):
    db, runner, adapter, _routes, _key = _rig(tmp_path, title="Current")
    try:
        state = runner._telegram_title_sync_state_for(adapter, CHAT, THREAD)
        note_programmatic_name(state.programmatic, "Echoed Name", time.monotonic())
        await runner._handle_telegram_forum_topic_edited(_edited_event("Echoed Name"), _source())
        assert db.sessions.get_title("sess-1") == "Current"
    finally:
        db.close()


@pytest.mark.asyncio
async def test_gateway_platform_event_authorization_gates_topic_edit(tmp_path):
    db, runner, _adapter, _routes, _key = _rig(tmp_path, title="Original")
    try:
        runner._handle_telegram_forum_topic_edited = AsyncMock()
        runner._authorize_source_prepared = AsyncMock(return_value=False)
        await runner._handle_gateway_platform_event(_edited_event("Denied"), _source())
        runner._handle_telegram_forum_topic_edited.assert_not_awaited()
        assert db.sessions.get_title("sess-1") == "Original"

        runner._authorize_source_prepared = AsyncMock(return_value=True)
        await runner._handle_gateway_platform_event(_edited_event("Allowed"), _source())
        runner._handle_telegram_forum_topic_edited.assert_awaited_once()
    finally:
        db.close()


def test_adapter_normalizes_names_only_and_extracts_source():
    from plugins.platforms.telegram.adapter import TelegramAdapter

    adapter = object.__new__(TelegramAdapter)
    adapter.platform = Platform.TELEGRAM
    adapter.config = SimpleNamespace(extra={"allow_from": ["*"]})
    adapter.gateway_runner = None
    chat = SimpleNamespace(id=123, type="private", is_forum=False)
    user = SimpleNamespace(id=123, is_bot=False, username="tester")
    message = SimpleNamespace(chat=chat, message_thread_id=44, from_user=user,
                              forum_topic_edited=SimpleNamespace(name="Renamed"))
    update = SimpleNamespace(message=message)
    assert adapter._normalize_platform_event(update) == {
        "platform": "telegram", "event_type": "forum_topic_edited",
        "payload": {"chat_id": "123", "thread_id": "44", "name": "Renamed"},
    }
    source = adapter._source_for_platform_event_auth(update)
    assert (source.chat_type, source.chat_id, source.user_id, source.thread_id) == ("dm", "123", "123", "44")

    message.forum_topic_edited = SimpleNamespace(name=None)  # icon-only edit
    assert adapter._normalize_platform_event(update) is None

    group_chat = SimpleNamespace(id=-100123, type="supergroup", is_forum=True)
    group_msg = SimpleNamespace(chat=group_chat, message_thread_id=77, from_user=SimpleNamespace(id=USER, is_bot=False),
                                forum_topic_edited=SimpleNamespace(name="G"))
    group_source = adapter._source_for_platform_event_auth(SimpleNamespace(message=group_msg))
    assert (group_source.chat_type, group_source.chat_id, group_source.thread_id) == ("forum", "-100123", "77")

    group_msg.from_user = None
    with pytest.raises(ValueError):
        adapter._source_for_platform_event_auth(SimpleNamespace(message=group_msg))


@pytest.mark.asyncio
async def test_builtin_forum_topic_event_dispatches_without_plugin_hook(monkeypatch):
    from plugins.platforms.telegram.adapter import TelegramAdapter

    adapter = object.__new__(TelegramAdapter)
    adapter.platform = Platform.TELEGRAM
    adapter.config = SimpleNamespace(extra={"allow_from": ["*"]})
    adapter.gateway_runner = None
    handler = AsyncMock()
    adapter._platform_event_handler = handler
    monkeypatch.setattr("hermes_cli.lifecycle.has_hook", lambda _name: False)
    update = SimpleNamespace(message=SimpleNamespace(
        chat=SimpleNamespace(id=123, type="private", is_forum=False), message_thread_id=44,
        from_user=SimpleNamespace(id=123, is_bot=False), forum_topic_edited=SimpleNamespace(name="Renamed")))
    await adapter._on_platform_update(update, context=MagicMock())
    handler.assert_awaited_once()
    event, source = handler.await_args.args
    assert event["event_type"] == "forum_topic_edited" and event["payload"]["name"] == "Renamed"
    assert source.thread_id == "44"


@pytest.mark.asyncio
async def test_title_command_renames_bound_topic_with_opt_in(tmp_path):
    source = _source(thread_id=THREAD)
    db, runner, _adapter, _routes, _key = _rig(tmp_path, source=source, session_id="sess-topic", title="Old")
    fake = _FakeAdapter()
    _use_adapter(runner, fake)
    try:
        reply = await runner._handle_title_command(_make_event("/title My New Name", thread_id=THREAD))
        assert "My New Name" in reply
        await _drain(runner)
        assert fake.calls == [(CHAT, THREAD, "My New Name")]
        assert db.sessions.get_title("sess-topic") == "My New Name"
    finally:
        db.close()


@pytest.mark.asyncio
async def test_title_command_without_opt_in_never_edits_topic(tmp_path):
    source = _source(thread_id=THREAD)
    db, runner, _adapter, _routes, _key = _rig(tmp_path, source=source, session_id="sess-topic", extra={})
    fake = _FakeAdapter(extra={"disable_topic_auto_rename": True})
    _use_adapter(runner, fake)
    try:
        await runner._handle_title_command(_make_event("/title Plain Rename", thread_id=THREAD))
        await _drain(runner)
        assert fake.calls == []
    finally:
        db.close()


@pytest.mark.asyncio
async def test_manual_sync_never_pushes_auto_titles(tmp_path):
    source = _source()
    db, runner, _adapter, _routes, _key = _rig(tmp_path, source=source)
    db.sessions.set_auto_title("sess-1", "Auto title", source=TitleSource.LLM)
    assert db.sessions.get_title_source("sess-1") == TitleSource.LLM
    fake = _FakeAdapter()
    _use_adapter(runner, fake)
    try:
        assert runner.schedule_manual_telegram_topic_title_sync(
            session_id="sess-1", profile_name="default", store=db) is True
        await _drain(runner)
        assert fake.calls == []
    finally:
        db.close()


@pytest.mark.asyncio
async def test_outbound_last_confirmed_wins_across_overlapping_renames(tmp_path):
    source = _source()
    db, runner, _adapter, _routes, _key = _rig(tmp_path, source=source, title="First")
    first_started, release_first = asyncio.Event(), asyncio.Event()

    async def call(_n, name):
        if name == "First":
            first_started.set()
            await release_first.wait()

    fake = _FakeAdapter(call=call)
    _use_adapter(runner, fake)
    try:
        runner.schedule_manual_telegram_topic_title_sync(session_id="sess-1", profile_name="default", store=db)
        await asyncio.wait_for(first_started.wait(), timeout=2.0)
        db.sessions.set_title("sess-1", "Second")
        runner.schedule_manual_telegram_topic_title_sync(session_id="sess-1", profile_name="default", store=db)
        release_first.set()
        await _drain(runner)
        assert [name for _c, _t, name in fake.calls] == ["First", "Second"]
        states = list(runner.__dict__["_telegram_title_sync_states"].values())
        assert states[0].last_confirmed == "Second"
    finally:
        db.close()


@pytest.mark.asyncio
async def test_inbound_edit_during_inflight_rename_realigns_both_sides(tmp_path):
    source = _source()
    db, runner, _adapter, _routes, _key = _rig(tmp_path, source=source, title="First")
    first_started, release_first = asyncio.Event(), asyncio.Event()

    async def call(_n, name):
        if name == "First":
            first_started.set()
            await release_first.wait()

    fake = _FakeAdapter(call=call)
    _use_adapter(runner, fake)
    try:
        runner.schedule_manual_telegram_topic_title_sync(session_id="sess-1", profile_name="default", store=db)
        await asyncio.wait_for(first_started.wait(), timeout=2.0)
        await runner._handle_telegram_forum_topic_edited(_edited_event("From Topic"), source)
        release_first.set()
        await _drain(runner)
        # The stale in-flight edit ("First") landed after the manual topic edit: it is followed
        # by a corrective edit that brings the topic back to the latest manual name.
        assert [name for _c, _t, name in fake.calls] == ["First", "From Topic"]
        assert db.sessions.get_title("sess-1") == "From Topic"
        state = next(iter(runner.__dict__["_telegram_title_sync_states"].values()))
        assert state.last_confirmed == "From Topic"
        assert state.last_applied == "From Topic"
        assert state.pending is None
    finally:
        db.close()


@pytest.mark.asyncio
async def test_transient_failure_retries_then_reconnect_rechecks_title(tmp_path, monkeypatch):
    import gateway.run_telegram_title_sync as title_sync

    monkeypatch.setattr(title_sync, "RETRY_DELAYS_S", (0.001, 0.001))
    source = _source()
    db, runner, _adapter, _routes, _key = _rig(tmp_path, source=source, title="First")
    failing = _FakeAdapter(call=lambda _n, _name: (_ for _ in ()).throw(TimeoutError("timed out")))
    _use_adapter(runner, failing)
    try:
        runner.schedule_manual_telegram_topic_title_sync(session_id="sess-1", profile_name="default", store=db)
        await _drain(runner, timeout=2.0)
        assert len(failing.calls) == title_sync.MAX_SYNC_ATTEMPTS
        state = next(iter(runner.__dict__["_telegram_title_sync_states"].values()))
        assert state.pending is not None

        db.sessions.set_title("sess-1", "Renamed During Outage")
        recovered = _FakeAdapter()
        _use_adapter(runner, recovered)
        runner.resume_telegram_topic_title_sync(recovered)
        await _drain(runner)
        assert recovered.calls == [(CHAT, THREAD, "Renamed During Outage")]
        assert state.pending is None and state.last_confirmed == "Renamed During Outage"
    finally:
        db.close()


@pytest.mark.asyncio
async def test_topic_not_modified_counts_as_confirmed(tmp_path):
    source = _source()
    db, runner, _adapter, _routes, _key = _rig(tmp_path, source=source, title="Same Name")
    fake = _FakeAdapter(call=lambda _n, _name: (_ for _ in ()).throw(
        RuntimeError("Bad Request: TOPIC_NOT_MODIFIED")))
    _use_adapter(runner, fake)
    try:
        runner.schedule_manual_telegram_topic_title_sync(session_id="sess-1", profile_name="default", store=db)
        await _drain(runner)
        assert len(fake.calls) == 1
        state = next(iter(runner.__dict__["_telegram_title_sync_states"].values()))
        assert state.last_confirmed == "Same Name" and state.pending is None
    finally:
        db.close()


def test_session_mutate_hook_schedules_only_manual_title_payloads(tmp_path):
    from gateway.session_mutations import _schedule_manual_title_sync

    db = storage_handle(tmp_path)
    schedule = MagicMock()
    authority = SimpleNamespace(profile_id=str(tmp_path), persistence=db, runner=SimpleNamespace(
        schedule_manual_telegram_topic_title_sync=schedule))
    ref = SimpleNamespace(session_id="sess-1")
    try:
        _schedule_manual_title_sync(authority, ref, {"title": "Desktop Rename", "session_id": "sess-1"})
        schedule.assert_called_once_with(session_id="sess-1", profile_name="default", store=db)
        schedule.reset_mock()
        _schedule_manual_title_sync(authority, ref, {"title": None})
        _schedule_manual_title_sync(authority, ref, {})
        schedule.assert_not_called()
    finally:
        db.close()


def test_control_notify_carries_only_session_id_and_home(monkeypatch, tmp_path):
    from gateway.control_socket import notify_session_title_changed

    root = tmp_path / ".hermes"
    work = root / "profiles" / "work"
    work.mkdir(parents=True)
    seen = []

    def fake_query(home, verb, *, params=None, timeout=2.0):
        seen.append((Path(home), verb, params))
        if verb == "identify":
            if Path(home) == root.resolve() or Path(home) == root:
                return {"hermes_home": str(root), "served_profiles": [
                    {"profile_id": str(work), "home": str(work)}]}
            return None
        if verb == "sync-session-title":
            return {"accepted": True}
        return None

    monkeypatch.setattr("gateway.control_socket.query_gateway_control", fake_query)
    monkeypatch.setattr(
        "hermes_cli.gateway_runtime.discover_gateway_endpoint",
        lambda *_a, **_k: SimpleNamespace(endpoint=None),
    )
    assert notify_session_title_changed(work, "sess-1") is True
    assert seen[-1][1] == "sync-session-title"
    assert Path(seen[-1][0]).resolve() == root.resolve()  # the multiplexer owning the socket
    assert seen[-1][2] == {"session_id": "sess-1", "home": str(work.resolve())}
    assert "token" not in seen[-1][2]


def test_control_notify_rejects_gateway_of_foreign_profile(monkeypatch, tmp_path):
    from gateway.control_socket import (
        _gateway_identity_serves_home, notify_session_title_changed,
    )

    root = tmp_path / ".hermes"
    work = root / "profiles" / "work"
    other = root / "profiles" / "other"
    work.mkdir(parents=True)
    other.mkdir(parents=True)
    seen = []

    def fake_query(home, verb, *, params=None, timeout=2.0):
        seen.append((Path(home), verb, params))
        if verb == "identify":
            return {"hermes_home": str(other), "served_profiles": [
                {"profile_id": str(other), "home": str(other)}]}
        return {"accepted": True}

    monkeypatch.setattr("gateway.control_socket.query_gateway_control", fake_query)
    monkeypatch.setattr(
        "hermes_cli.gateway_runtime.discover_gateway_endpoint",
        lambda *_a, **_k: SimpleNamespace(endpoint=None),
    )
    assert notify_session_title_changed(work, "sess-1") is False
    assert not any(verb == "sync-session-title" for _h, verb, _p in seen)
    assert _gateway_identity_serves_home({"hermes_home": str(work)}, work) is True
    assert _gateway_identity_serves_home({"hermes_home": str(other)}, work) is False
    assert _gateway_identity_serves_home({"served_profiles": [{"home": str(other)}]}, work) is False


def test_control_schedule_for_home_rejects_unserved_or_invalid(tmp_path):
    runner = _make_runner(session_db=storage_handle(tmp_path))
    try:
        assert runner.schedule_manual_telegram_topic_title_sync_for_home("", str(tmp_path)) is False
        assert runner.schedule_manual_telegram_topic_title_sync_for_home("sess-1", "") is False
        assert runner.schedule_manual_telegram_topic_title_sync_for_home("sess-1", str(tmp_path)) is False
    finally:
        if runner.persistence is not None:
            runner.persistence.close()


def test_control_schedule_for_home_uses_served_authority_persistence(tmp_path):
    from gateway.run_telegram_title_sync import GatewayTelegramTitleSyncMixin

    root = tmp_path / ".hermes"
    work = root / "profiles" / "work"
    other = root / "profiles" / "other"
    work.mkdir(parents=True)
    other.mkdir(parents=True)
    store = storage_handle(work)
    authority = SimpleNamespace(profile_id=str(work), persistence=store)

    class _Registry:
        def for_home(self, home):
            return authority if Path(home).resolve() == work.resolve() else None

    runner = object.__new__(GatewayTelegramTitleSyncMixin)
    runner.session_authorities = _Registry()
    runner.schedule_manual_telegram_topic_title_sync = MagicMock(return_value=True)
    try:
        assert runner.schedule_manual_telegram_topic_title_sync_for_home("sess-1", str(work)) is True
        runner.schedule_manual_telegram_topic_title_sync.assert_called_once_with(
            session_id="sess-1", profile_name="work", store=store)
        runner.schedule_manual_telegram_topic_title_sync.reset_mock()
        assert runner.schedule_manual_telegram_topic_title_sync_for_home("sess-1", str(other)) is False
        runner.schedule_manual_telegram_topic_title_sync.assert_not_called()
    finally:
        store.close()


def test_config_opt_in_default_and_yaml_bridge():
    from hermes_cli.config_defaults import DEFAULT_CONFIG
    from plugins.platforms.telegram.adapter import _apply_yaml_config

    assert DEFAULT_CONFIG["telegram"]["extra"]["topic_title_sync"] is False
    extras = _apply_yaml_config({}, {"topic_title_sync": True}) or {}
    assert extras.get("topic_title_sync") is True


def test_pure_helpers_bounds_and_classification():
    assert topic_title_sync_enabled({}) is False
    assert topic_title_sync_enabled({"topic_title_sync": True}) is True
    assert topic_title_sync_enabled({"topic_title_sync": "yes"}) is True
    assert sanitize_topic_title("a  b") == "a b"
    assert len(sanitize_topic_title("x" * 200)) == 120
    assert classify_topic_rename_failure(TimeoutError("timed out")) == "retryable"
    assert classify_topic_rename_failure(Exception("Bad Request: chat not found")) == "permanent"
    assert classify_topic_rename_failure(RuntimeError("telegram adapter not connected")) == "unavailable"
    assert classify_topic_rename_failure(Exception("Bad Request: TOPIC_NOT_MODIFIED")) == "unchanged"
    recent: list = []
    note_programmatic_name(recent, "A", 100.0)
    assert is_programmatic_echo(recent, "A", 110.0)
    assert not is_programmatic_echo(recent, "A", 200.0)


def test_manual_x_after_programmatic_x_then_y_is_not_echo():
    recent: list = []
    note_programmatic_name(recent, "X", 100.0, author="bot:42")
    note_programmatic_name(recent, "Y", 105.0, author="bot:42")
    assert not is_programmatic_echo(recent, "X", 110.0, author="user:208214988")
    assert is_programmatic_echo(recent, "Y", 110.0, author="bot")
    assert not is_programmatic_echo(recent, "Y", 110.0, author="user:208214988")
    assert not is_programmatic_echo(recent, "X", 140.0, author="bot")


@pytest.mark.asyncio
async def test_inbound_manual_reuse_of_old_programmatic_name_is_applied(tmp_path):
    db, runner, adapter, _routes, _key = _rig(tmp_path, title="Current")
    try:
        state = runner._telegram_title_sync_state_for(adapter, CHAT, THREAD)
        now = time.monotonic()
        note_programmatic_name(state.programmatic, "X", now, author="bot:42")
        note_programmatic_name(state.programmatic, "Y", now, author="bot:42")
        await runner._handle_telegram_forum_topic_edited(_edited_event("X"), _source())
        assert db.sessions.get_title("sess-1") == "X"
        # An echo attributed to our bot (same programmatic name) is still ignored.
        await runner._handle_telegram_forum_topic_edited(_edited_event("Y"), _source(is_bot=True))
        assert db.sessions.get_title("sess-1") == "X"
    finally:
        db.close()


def test_topic_title_edit_gate_skips_group_filters_for_dm_topics():
    from plugins.platforms.telegram.adapter import TelegramAdapter

    adapter = object.__new__(TelegramAdapter)
    adapter.platform = Platform.TELEGRAM
    adapter.gateway_runner = None
    adapter.config = SimpleNamespace(extra={
        "allowed_chats": ["-100123"],
        "allowed_topics": ["77"],
        "ignored_threads": ["99"],
    })
    # DM topics are not group chats: allowed_chats/allowed_topics/ignored_threads do not apply.
    assert adapter.topic_title_edit_allowed(USER, THREAD, chat_type="dm") is True
    assert adapter.topic_title_edit_allowed(USER, THREAD) is True
    assert adapter.topic_title_edit_allowed(USER, "99") is True
    # Group forum topics keep the configured group filters.
    assert adapter.topic_title_edit_allowed("-100123", "77", chat_type="forum") is True
    assert adapter.topic_title_edit_allowed("-100123", "88", chat_type="forum") is False
    assert adapter.topic_title_edit_allowed("-100123", "99", chat_type="forum") is False
    assert adapter.topic_title_edit_allowed("-100999", "77", chat_type="forum") is False


@pytest.mark.asyncio
async def test_secondary_platform_event_runs_in_routed_runtime_scope(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from gateway.run import GatewayRunner

    transport = tmp_path / "profiles" / "work"
    transport.mkdir(parents=True)
    routed = tmp_path / "profiles" / "routed"
    routed.mkdir(parents=True)
    runner = object.__new__(GatewayRunner)
    runner._handle_gateway_platform_event = AsyncMock()
    runner._canonicalize = MagicMock(return_value=SimpleNamespace(
        runtime_home=routed, authorization_home=transport))
    monkeypatch.setattr("hermes_cli.profiles.get_profile_dir", lambda _name: transport)
    scopes: list[Path] = []

    def fake_scope(home):
        scopes.append(Path(home))
        return nullcontext()

    monkeypatch.setattr("gateway.run._async_profile_runtime_scope", fake_scope)
    source = _source()
    event = {"platform": "telegram", "event_type": "forum_topic_edited",
             "payload": {"chat_id": CHAT, "thread_id": THREAD, "name": "Renamed"}}
    handler = runner._make_profile_platform_event_handler("work")
    await handler(event, source)
    assert scopes == [routed]
    assert Path(source._authorization_profile_home) == transport
    assert runner._native_transport_homes["work"] == transport.resolve()
    runner._handle_gateway_platform_event.assert_awaited_once_with(event, source)


@pytest.mark.asyncio
async def test_secondary_reconnect_resumes_pending_telegram_title_sync(tmp_path):
    source = _source()
    db, runner, _adapter, _routes, _key = _rig(
        tmp_path, source=source, title="First", session_profile="work", binding_profile="work")
    try:
        db.routing.enable_topic_mode(chat_id=CHAT, user_id=USER, profile_name="work")
        fake = _FakeAdapter()
        fake._owner_profile = "work"
        state = runner._telegram_title_sync_state_for(fake, CHAT, THREAD)
        state.pending = ("sess-1", "work", db)
        runner._profile_adapters = {}
        runner._profile_failed_platforms = {}
        runner._running = True
        runner._background_tasks = set()
        runner._sync_voice_mode_state_to_adapter = MagicMock()
        runner._redeliver_failed_obligations_for_platform = AsyncMock(return_value=0)
        runner._schedule_restart_notice_replay = MagicMock()
        runner._schedule_resume_pending_sessions = MagicMock(return_value=0)
        runner._secondary_reconnect_attempt = AsyncMock(return_value=(fake, True))
        await runner._run_secondary_profile_reconnect("work", Platform.TELEGRAM)
        await _drain(runner)
        assert fake.calls == [(CHAT, THREAD, "First")]
        assert state.pending is None
        assert state.last_confirmed == "First" and state.last_applied == "First"
    finally:
        db.close()
