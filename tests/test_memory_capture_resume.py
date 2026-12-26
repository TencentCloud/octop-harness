"""Exercise memory capture across a real SQLite model retry."""

from __future__ import annotations

from dataclasses import replace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from langchain.agents.middleware import AgentMiddleware
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage

from octop_harness import ChatRequest, HarnessAgent, HarnessAgentConfig


class _LocalModel(FakeMessagesListChatModel):
    def bind_tools(self, tools: Any, **kwargs: Any) -> _LocalModel:
        return self


class _FollowUp(AgentMiddleware):
    def before_model(self, state: Any, runtime: Any) -> dict[str, Any]:
        # Runs after memory records the boundary. A last-message fallback would
        # capture only the follow-up and silently lose the original question.
        return {"messages": [HumanMessage("Follow-up in this turn")]}


@pytest.mark.filterwarnings("ignore:Direct attribute assignment to ModelRequest.model:DeprecationWarning")
async def test_capture_after_reopening_failed_model(sample_config: HarnessAgentConfig) -> None:
    config = replace(
        sample_config,
        backend={"type": "filesystem", "root_dir": str(sample_config.workspace_dir), "virtual_mode": True},
        checkpointer=None,
        memory_enabled=True,
        memory_capture_enabled=True,
        memory_extract_on_session_end=False,
        model_retry_enabled=False,
        middleware=[_FollowUp()],
    )
    answer = "Reply to the current question"
    model = _LocalModel(responses=[AIMessage(answer)], profile={"max_input_tokens": 100_000})
    factory = MagicMock()
    factory.get_chat_model.return_value = model
    factory.get.return_value.chat_model = model
    messages = [HumanMessage("Earlier question"), AIMessage("Earlier reply"), HumanMessage("Current question")]
    request = ChatRequest(messages=messages, thread_id="retry", metadata={"octop_turn_id": "first"})
    points: list[dict[str, Any]] = []

    def stop(exc: Exception, point: dict[str, Any]) -> None:
        assert isinstance(exc, TimeoutError)
        points.append(point)

    async with HarnessAgent(config, model_factory=factory) as agent:
        with patch.object(_LocalModel, "_agenerate", side_effect=TimeoutError("model timeout")):
            with pytest.raises(TimeoutError, match="model timeout"):
                async for _ in agent.stream(request, on_model_failure=stop):
                    pass
    assert len(points) == 1

    async with HarnessAgent(config, model_factory=factory) as reopened:
        resume = ChatRequest(messages=[], thread_id="retry", metadata={"octop_turn_id": "resume"})
        async for _ in reopened.stream(resume, resume_checkpoint=points[0]):
            pass
        history = await reopened.aget_history("retry")
        assert [m.content for m in history] == [*(m.content for m in messages), "Follow-up in this turn", answer]
        with reopened._memory_runtime.middleware.pause_background(timeout=10):
            events = sorted((e.event_type, e.content) for e in reopened.memory.list_raw(thread_id="retry"))
        assert events == [
            ("assistant_message", answer),
            ("user_message", "Current question\n\nFollow-up in this turn"),
        ]
