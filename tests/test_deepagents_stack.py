"""Harness middleware inside a real ``deepagents.create_deep_agent`` stack.

Most agent tests stub ``create_deep_agent``. These build the real graph so a
deepagents upgrade that reorders or adds middleware fails here.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from deepagents import create_deep_agent
from deepagents.backends import FilesystemBackend
from langchain_core.exceptions import ModelRefusalError
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver

from octop_harness.agent import HarnessAgent
from octop_harness.config import HarnessAgentConfig
from octop_harness.context_usage import CONTEXT_USAGE_KEY, message_content_text, partition_system_prompt_segments
from octop_harness.decision.config import DecisionConfig
from octop_harness.middleware.model_refusal import RefusalPassthroughMiddleware
from octop_harness.middleware.skill_filter import SkillFilterMiddleware


class _Model(FakeMessagesListChatModel):
    seen: list[list[BaseMessage]] = []

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
        return self

    def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any) -> Any:
        self.seen.append(list(messages))
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

    async def _agenerate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any) -> Any:
        return self._generate(messages, stop, run_manager, **kwargs)


def _refusal() -> AIMessage:
    return AIMessage(
        content="",
        additional_kwargs={"refusal": "I can't help with that."},
        response_metadata={"model_provider": "openai"},
    )


def _system_text(messages: list[BaseMessage]) -> str:
    return "\n".join(message_content_text(m.content) for m in messages if isinstance(m, SystemMessage))


@pytest.mark.asyncio
async def test_refusal_stays_a_reply(tmp_path: Path) -> None:
    graph = create_deep_agent(
        model=_Model(responses=[_refusal()]),
        middleware=[RefusalPassthroughMiddleware()],
        backend=FilesystemBackend(root_dir=str(tmp_path), virtual_mode=True),
    )
    result = await graph.ainvoke({"messages": [HumanMessage(content="hi")]})
    last = result["messages"][-1]
    assert isinstance(last, AIMessage)
    assert last.additional_kwargs["refusal"] == "I can't help with that."


@pytest.mark.asyncio
async def test_deepagents_raises_on_refusal_without_passthrough(tmp_path: Path) -> None:
    """If this stops raising, deepagents dropped the slot and the passthrough can go."""
    graph = create_deep_agent(
        model=_Model(responses=[_refusal()]),
        backend=FilesystemBackend(root_dir=str(tmp_path), virtual_mode=True),
    )
    with pytest.raises(ModelRefusalError):
        await graph.ainvoke({"messages": [HumanMessage(content="hi")]})


def _write_skill(root: Path, slug: str) -> None:
    skill_dir = root / "skills" / slug
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(f"---\nname: {slug}\ndescription: {slug} skill description\n---\n\nBody.\n")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("configurable", "expected"),
    [
        ({}, {"alpha"}),
        ({"skills": []}, set()),
    ],
)
async def test_skill_filter_shapes_skills_prompt(
    tmp_path: Path,
    configurable: dict[str, Any],
    expected: set[str],
) -> None:
    _write_skill(tmp_path, "alpha")
    _write_skill(tmp_path, "beta")
    model = _Model(responses=[AIMessage(content="ok")])
    model.seen = []
    graph = create_deep_agent(
        model=model,
        middleware=[SkillFilterMiddleware(config=HarnessAgentConfig(skills_disabled=frozenset({"beta"})))],
        skills=["/skills/"],
        backend=FilesystemBackend(root_dir=str(tmp_path), virtual_mode=True),
    )
    await graph.ainvoke({"messages": [HumanMessage(content="hi")]}, {"configurable": configurable})

    prompt = _system_text(model.seen[0])
    shown = {slug for slug in ("alpha", "beta") if f"{slug} skill description" in prompt}
    assert shown == expected


@pytest.fixture
def harness_with_skills(
    sample_config: HarnessAgentConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[HarnessAgentConfig, _Model]:
    _write_skill(tmp_path, "alpha")
    _write_skill(tmp_path, "beta")
    (tmp_path / "_builtin_skills").mkdir()
    model = _Model(responses=[AIMessage(content="one"), AIMessage(content="two"), AIMessage(content="three")])
    monkeypatch.setattr("octop_harness.llm.factory.ChatModelFactory.get_chat_model", lambda *args, **kwargs: model)
    config = replace(
        sample_config,
        backend={"type": "filesystem", "root_dir": str(tmp_path), "virtual_mode": False},
        bootstrap_enabled=False,
        checkpointer=InMemorySaver(),
        language="en",
    )
    return config, model


@pytest.mark.asyncio
@pytest.mark.filterwarnings("ignore:Direct attribute assignment to ModelRequest.model is deprecated:DeprecationWarning")
async def test_decision_keeps_skill_catalog_out_of_the_cached_prefix(
    harness_with_skills: tuple[HarnessAgentConfig, _Model], monkeypatch: pytest.MonkeyPatch
) -> None:
    config, model = harness_with_skills
    scores = iter([{"skill:alpha": 0.95, "skill:beta": 0.1}, {"skill:alpha": 0.1, "skill:beta": 0.95}, {}])

    async def score(*args, **kwargs):
        return next(scores)

    monkeypatch.setattr("octop_harness.decision.client.HttpDecisionClient.score_async", score)
    decision = DecisionConfig(enabled=True, endpoint="https://example.invalid", tools=False, team=False)
    agent = HarnessAgent(replace(config, decision=decision))
    graph_config = {"configurable": {"thread_id": "decision-skills"}}
    for text in ("Use alpha and beta, prefer alpha", "Use alpha and beta, prefer beta", "Use alpha and beta again"):
        await agent._graph.ainvoke({"messages": [HumanMessage(content=text)]}, graph_config)

    prompts = [_system_text(messages) for messages in model.seen]
    assert prompts[0] == prompts[1] == prompts[2]
    assert "alpha skill description" not in prompts[0]
    assert "beta skill description" not in prompts[0]
    for messages, selected, unselected in zip(model.seen[:2], ("alpha", "beta"), ("beta", "alpha"), strict=True):
        note = message_content_text(messages[-1].content)
        assert note.startswith("[turn note]")
        assert f"{selected} skill description" in note
        assert f"{unselected} skill description" not in note


@pytest.mark.asyncio
@pytest.mark.filterwarnings("ignore:Direct attribute assignment to ModelRequest.model is deprecated:DeprecationWarning")
async def test_context_usage_counts_the_rendered_skill_catalog(
    harness_with_skills: tuple[HarnessAgentConfig, _Model], tmp_path: Path
) -> None:
    config, model = harness_with_skills
    (tmp_path / "AGENTS.md").write_text("Keep project rules in their own context segment.")
    agent = HarnessAgent(config)
    result = await agent._graph.ainvoke(
        {"messages": [HumanMessage(content="hi")]}, {"configurable": {"thread_id": "skills-usage"}}
    )

    prompt = _system_text(model.seen[0])
    assert "alpha skill description" in prompt
    assert "Keep project rules in their own context segment." in prompt
    expected = partition_system_prompt_segments(prompt)
    assert expected["skills"] > 0
    assert expected["rules"] > 0
    usage = result["messages"][-1].additional_kwargs[CONTEXT_USAGE_KEY]
    assert usage["segments"].get("skills", 0) == expected["skills"]
    assert usage["segments"].get("rules", 0) == expected["rules"]
    assert usage["input_tokens"] == sum(usage["segments"].values())


def test_summarization_policy_reaches_every_factory_call(
    sample_config: HarnessAgentConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Main agent and subagents share the factory wrapper, so one policy covers both."""
    from octop_harness.middleware.summarization_limits import apply_summarization_policy

    model = _Model(responses=[AIMessage(content="ok")])
    monkeypatch.setattr("octop_harness.llm.factory.ChatModelFactory.get_chat_model", lambda *args, **kwargs: model)
    seen: list[Any] = []
    real = apply_summarization_policy

    def _spy(middleware: Any, config: Any) -> None:
        seen.append(middleware)
        real(middleware, config)

    monkeypatch.setattr("octop_harness.middleware.summarization_limits.apply_summarization_policy", _spy)
    HarnessAgent(
        replace(
            sample_config,
            summarization_trigger=("fraction", 0.5),
            summarization_keep=("fraction", 0.2),
            summarization_trim_tokens=3000,
            bootstrap_enabled=False,
        )
    )
    assert len(seen) >= 2
    for middleware in seen:
        assert middleware._lc_helper.trigger == ("fraction", 0.5)
        assert middleware._lc_helper.keep == ("fraction", 0.2)
        assert middleware._lc_helper.trim_tokens_to_summarize == 3000
        assert middleware._truncate_args_trigger == ("fraction", 0.5)
        assert middleware._truncate_args_keep == ("fraction", 0.2)


def _turn_notes(messages: list[BaseMessage]) -> list[str]:
    from octop_harness.middleware.turn_note import is_turn_note

    return [message_content_text(m.content) for m in messages if is_turn_note(m)]


@pytest.mark.asyncio
@pytest.mark.filterwarnings("ignore:Direct attribute assignment to ModelRequest.model is deprecated:DeprecationWarning")
async def test_turn_clock_refreshes_for_short_replies_and_stays_out_of_history(
    harness_with_skills: tuple[HarnessAgentConfig, _Model], monkeypatch: pytest.MonkeyPatch
) -> None:
    from datetime import datetime
    from importlib import import_module
    from zoneinfo import ZoneInfo

    config, model = harness_with_skills
    zone = "Asia/Shanghai"
    clock = import_module("octop_harness.builtin.tools.current_time")
    monkeypatch.setattr(clock, "_resolve_now", lambda tz, default_timezone: now.astimezone(ZoneInfo(default_timezone)))
    agent = HarnessAgent(replace(config, language="zh", default_timezone=zone))
    for when, text, weekday in [
        ("2026-12-21 08:04", "阅", "周一"),
        ("2026-12-21 22:04", "阅", "周一"),
        ("2026-12-22 08:04", "OK", "周二"),
    ]:
        now = datetime.fromisoformat(when).replace(tzinfo=ZoneInfo(zone))
        request = {"messages": text, "thread_id": "short", "allowed_tools": []}
        _ = [chunk async for chunk in agent.stream(request)]
        messages = model.seen[-1]
        [note] = _turn_notes(messages)
        assert when in note and weekday in note and zone in note and "UTC+08:00" in note
        assert "current_time" not in note
        assert messages[-2].content == text
        assert _system_text(messages) == _system_text(model.seen[0])
    history = await agent.aget_history("short")
    assert not _turn_notes(history)
    assert [m.content for m in history if isinstance(m, HumanMessage)] == ["阅", "阅", "OK"]


@pytest.mark.asyncio
@pytest.mark.filterwarnings("ignore:Direct attribute assignment to ModelRequest.model is deprecated:DeprecationWarning")
async def test_report_uses_one_turn_clock_across_midnight_and_merges_ask_note(
    harness_with_skills: tuple[HarnessAgentConfig, _Model], monkeypatch: pytest.MonkeyPatch
) -> None:
    from datetime import UTC, datetime
    from importlib import import_module
    from zoneinfo import ZoneInfo

    from langchain_core.tools import tool

    config, model = harness_with_skills
    now = datetime(2026, 12, 14, 15, 59, tzinfo=UTC)
    clock = import_module("octop_harness.builtin.tools.current_time")
    monkeypatch.setattr(clock, "_resolve_now", lambda tz, default_timezone: now.astimezone(ZoneInfo(default_timezone)))

    @tool
    def fixture_search() -> str:
        """Find a source in the test archive."""
        nonlocal now
        now = datetime(2026, 12, 14, 16, 1, tzinfo=UTC)
        return "Latest publication: 2026-12-08"

    model.responses[0] = AIMessage(content="", tool_calls=[{"name": "fixture_search", "args": {}, "id": "s1"}])
    agent = HarnessAgent(replace(config, default_timezone="Asia/Shanghai", tools=[fixture_search]))
    await agent.call({"messages": "Write a report", "thread_id": "report", "skills": []})
    await agent.call({"messages": "Summarize", "thread_id": "report", "conversation_mode": "ask"})
    before, after, follow_up = model.seen
    [first] = _turn_notes(before)
    assert "2026-12-14 23:59" in first and "Monday" in first and "current_time" in first
    assert _turn_notes(after) == [first]
    assert after[-1].content == "Latest publication: 2026-12-08"
    [second] = _turn_notes(follow_up)
    assert "Ask mode" in second and "2026-12-15 00:01" in second and "Tuesday" in second
    assert "23:59" not in second
    assert _system_text(before) == _system_text(after) == _system_text(follow_up)


@pytest.mark.asyncio
@pytest.mark.filterwarnings("ignore:Direct attribute assignment to ModelRequest.model is deprecated:DeprecationWarning")
async def test_turn_clock_can_be_disabled_without_removing_time_tool(
    harness_with_skills: tuple[HarnessAgentConfig, _Model],
) -> None:
    config, model = harness_with_skills
    config = replace(config, inject_current_time=False)
    assert HarnessAgentConfig.from_dict(config.to_dict()).inject_current_time is False
    model.responses[0] = AIMessage(content="", tool_calls=[{"name": "current_time", "args": {"tz": "UTC"}, "id": "t1"}])
    await HarnessAgent(config).call("Time in UTC?")
    assert len(model.seen) == 2
    assert all(not _turn_notes(messages) for messages in model.seen)
    assert "UTC+0000" in model.seen[-1][-1].content
