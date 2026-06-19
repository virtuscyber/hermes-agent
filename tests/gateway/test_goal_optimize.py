"""Gateway tests for /goal --optimize approval flow."""

from __future__ import annotations

from datetime import datetime
from uuid import uuid4
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.base import MessageEvent, MessageType
from gateway.session import SessionEntry, SessionSource, build_session_key
from gateway.run import GatewayRunner
from hermes_cli import goals


@pytest.fixture()
def hermes_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    (home / "config.yaml").write_text(
        "prompt_optimizer:\n"
        "  enabled: true\n"
        "  approval_required: true\n"
        "goals:\n"
        "  max_turns: 9\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("HERMES_HOME", str(home))
    goals._DB_CACHE.clear()
    yield home
    goals._DB_CACHE.clear()


def _make_source() -> SessionSource:
    return SessionSource(
        platform=Platform.SLACK,
        user_id="u-goal-opt",
        chat_id="c-goal-opt",
        chat_type="channel",
        thread_id="thread-goal-opt",
    )


def _make_event(text: str) -> MessageEvent:
    return MessageEvent(
        text=text,
        message_type=MessageType.TEXT,
        source=_make_source(),
        message_id="m-goal-opt",
    )


def _make_runner():
    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(
        platforms={Platform.SLACK: PlatformConfig(enabled=True, token="token")}
    )
    source = _make_source()
    session_key = build_session_key(source)
    session_entry = SessionEntry(
        session_key=session_key,
        session_id=f"sid-goal-opt-{uuid4().hex}",
        created_at=datetime.now(),
        updated_at=datetime.now(),
        platform=Platform.SLACK,
        chat_type="channel",
    )
    runner.session_store = MagicMock()
    runner.session_store.get_or_create_session.return_value = session_entry
    runner.session_store._generate_session_key.side_effect = lambda src: build_session_key(src)

    adapter = MagicMock()
    adapter._pending_messages = {}
    adapter.send_slash_confirm = AsyncMock(return_value=None)
    adapter.handle_message = AsyncMock(return_value=None)
    runner.adapters = {Platform.SLACK: adapter}
    runner._queued_events = {}

    import itertools as _it
    runner._slash_confirm_counter = _it.count(1)
    runner._thread_metadata_for_source = lambda *a, **kw: {"thread_id": source.thread_id}
    runner._reply_anchor_for_event = lambda _e: None
    return runner, adapter, session_entry, session_key


@pytest.mark.asyncio
async def test_goal_optimize_registers_preview_confirm_without_starting(monkeypatch, hermes_home):
    from tools import slash_confirm as slash_confirm_mod

    runner, adapter, session_entry, session_key = _make_runner()
    slash_confirm_mod.clear(session_key)
    monkeypatch.setattr(goals, "optimize_goal_prompt", lambda prompt: "Optimized autonomous goal")

    response = await GatewayRunner._handle_goal_command(
        runner,
        _make_event("/goal --optimize continue with the PR"),
    )

    assert isinstance(response, str)
    assert "Confirm /goal --optimize" in response
    assert "continue with the PR" in response
    assert "Optimized autonomous goal" in response
    assert goals.GoalManager(session_entry.session_id).state is None
    assert adapter._pending_messages == {}

    pending = slash_confirm_mod.get_pending(session_key)
    assert pending is not None
    assert pending["command"] == "goal --optimize"
    slash_confirm_mod.clear(session_key)


@pytest.mark.asyncio
async def test_goal_optimize_approval_starts_optimized_goal(monkeypatch, hermes_home):
    from tools import slash_confirm as slash_confirm_mod

    runner, adapter, session_entry, session_key = _make_runner()
    slash_confirm_mod.clear(session_key)
    monkeypatch.setattr(goals, "optimize_goal_prompt", lambda prompt: "Optimized autonomous goal")

    await GatewayRunner._handle_goal_command(runner, _make_event("/goal --optimize rough prompt"))
    pending = slash_confirm_mod.get_pending(session_key)
    assert pending is not None

    resolved = await slash_confirm_mod.resolve(session_key, pending["confirm_id"], "once")

    assert resolved is not None
    assert "Goal set" in resolved
    assert "Optimized autonomous goal" in resolved
    assert "Starting optimized goal run now" in resolved
    state = goals.GoalManager(session_entry.session_id).state
    assert state is not None
    assert state.goal == "Optimized autonomous goal"
    assert state.max_turns == 9
    adapter.handle_message.assert_awaited_once()
    dispatched_event = adapter.handle_message.await_args.args[0]
    assert dispatched_event.text == "Optimized autonomous goal"
    assert dispatched_event.source == _make_source()
    assert adapter._pending_messages == {}


@pytest.mark.asyncio
async def test_goal_optimize_cancel_does_not_start_goal(monkeypatch, hermes_home):
    from tools import slash_confirm as slash_confirm_mod

    runner, adapter, session_entry, session_key = _make_runner()
    slash_confirm_mod.clear(session_key)
    monkeypatch.setattr(goals, "optimize_goal_prompt", lambda prompt: "Optimized autonomous goal")

    await GatewayRunner._handle_goal_command(runner, _make_event("/goal --optimize rough prompt"))
    pending = slash_confirm_mod.get_pending(session_key)
    assert pending is not None

    resolved = await slash_confirm_mod.resolve(session_key, pending["confirm_id"], "cancel")

    assert resolved is not None
    assert "cancelled" in resolved.lower()
    assert goals.GoalManager(session_entry.session_id).state is None
    assert adapter._pending_messages == {}


@pytest.mark.asyncio
async def test_plain_goal_still_starts_immediately(hermes_home):
    runner, adapter, session_entry, session_key = _make_runner()

    response = await GatewayRunner._handle_goal_command(runner, _make_event("/goal ship it"))

    assert "Goal set" in response
    assert goals.GoalManager(session_entry.session_id).state.goal == "ship it"
    assert adapter._pending_messages[session_key].text == "ship it"
