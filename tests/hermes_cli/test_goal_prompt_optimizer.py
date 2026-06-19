"""Tests for /goal --optimize prompt shaping."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch


def test_parse_goal_optimize_flag_removes_prefix():
    from hermes_cli.goals import parse_goal_optimize_args

    enabled, prompt = parse_goal_optimize_args("--optimize continue with 3532")

    assert enabled is True
    assert prompt == "continue with 3532"


def test_parse_goal_optimize_accepts_british_spelling_and_short_flag():
    from hermes_cli.goals import parse_goal_optimize_args

    assert parse_goal_optimize_args("--optimise ship it") == (True, "ship it")
    assert parse_goal_optimize_args("-o ship it") == (True, "ship it")


def test_goal_optimizer_messages_include_skill_context():
    from hermes_cli.goals import build_goal_optimizer_messages

    messages = build_goal_optimizer_messages(
        "continue with the PR",
        skills_context="software-development:\n  - test-driven-development: TDD\n  - hermes-agent: Hermes internals",
    )

    joined = "\n".join(str(m.get("content", "")) for m in messages)
    assert "test-driven-development" in joined
    assert "hermes-agent" in joined
    assert "continue with the PR" in joined
    assert "acceptance criteria" in joined.lower()


def test_optimize_goal_prompt_calls_auxiliary_with_skill_context(monkeypatch):
    from hermes_cli import goals

    captured: dict = {}

    def fake_call_llm(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Optimized goal text"))]
        )

    monkeypatch.setattr(goals, "_build_goal_optimizer_skill_context", lambda: "skill index: test-driven-development")
    with patch("agent.auxiliary_client.call_llm", side_effect=fake_call_llm) as call:
        optimized = goals.optimize_goal_prompt("rough dev prompt")

    call.assert_called_once()
    assert optimized == "Optimized goal text"
    joined = "\n".join(str(m.get("content", "")) for m in captured["messages"])
    assert "rough dev prompt" in joined
    assert "test-driven-development" in joined
    assert captured["task"] == "prompt_optimizer"
