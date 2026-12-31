"""Real checkpoint tests, no remote model or tools."""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph

from octop_harness.protocols.langgraph import LangGraphProtocol


def _graph(failures, node="model"):
    calls = []

    def step(state):
        calls.append(node)
        if len(calls) <= failures:
            raise TimeoutError("provider")
        return {"messages": [AIMessage(content="done")]}

    graph = StateGraph(MessagesState)

    def write(state):
        calls.append("write")
        return {"messages": [AIMessage(content="written")]}

    graph.add_node("write", write)
    graph.add_node(node, step)
    graph.add_edge(START, "write")
    graph.add_edge("write", node)
    graph.add_edge(node, END)
    return graph.compile(checkpointer=InMemorySaver()), calls


def _config(turn="first", limit=10):
    return {"configurable": {"thread_id": "one"}, "metadata": {"octop_turn_id": turn}, "recursion_limit": limit}


@pytest.mark.parametrize("manual", [False, True])
async def test_native_resume_preserves_prior_write(manual):
    graph, calls = _graph(2)
    protocol = LangGraphProtocol(graph=graph)
    evidence = []

    def retry(exc, checkpoint):
        evidence.append(checkpoint)
        return None if manual else 0.0

    stream = protocol.stream([HumanMessage(content="work")], _config(), on_model_failure=retry)
    if manual:
        with pytest.raises(TimeoutError):
            _ = [chunk async for chunk in stream]
        assert evidence
        stream = protocol.stream([], _config("second"), resume_checkpoint=evidence[0])
    out = [chunk async for chunk in stream]
    assert calls == ["write", "model", "model"]
    assert [m.content for m in (await graph.aget_state(_config())).values["messages"]] == ["work", "written", "done"]
    if not manual:
        assert [x["phase"] for x in out if x["type"] == "turn.retrying"] == ["waiting", "resuming"]


async def test_do_not_repeat_failed_tool():
    graph, calls = _graph(2, "tools")
    protocol = LangGraphProtocol(graph=graph)
    with pytest.raises(TimeoutError):
        _ = [
            chunk
            async for chunk in protocol.stream([HumanMessage(content="work")], _config(), on_model_failure=lambda *_: 0)
        ]
    assert calls == ["write", "tools"]


async def test_stale_manual_resume_cannot_replay():
    graph, calls = _graph(2)
    protocol = LangGraphProtocol(graph=graph)
    evidence = []
    with pytest.raises(TimeoutError):
        _ = [
            chunk
            async for chunk in protocol.stream(
                [HumanMessage(content="work")],
                _config(),
                on_model_failure=lambda exc, checkpoint: evidence.append(checkpoint),
            )
        ]
    await graph.ainvoke(None, _config())
    with pytest.raises(ValueError):
        _ = [chunk async for chunk in protocol.stream([], _config("second"), resume_checkpoint=evidence[0])]
    assert calls == ["write", "model", "model"]


def test_timestamp_copy_is_not_projected_as_a_second_tool_result():
    from langchain_core.messages import ToolMessage

    protocol = LangGraphProtocol(graph=None)
    data = {"messages": [ToolMessage(content="done", tool_call_id="a")]}
    assert protocol._project_updates_chunk({"tools": data})[0]["type"] == "tool_result"
    assert protocol._project_updates_chunk({"CheckpointTsMiddleware.before_model": data})[0]["type"] == "state_update"


async def test_recovery_consumes_original_step_budget():
    from langgraph.errors import GraphRecursionError

    graph, calls = _graph(2)
    protocol = LangGraphProtocol(graph=graph)
    with pytest.raises(GraphRecursionError):
        _ = [
            event
            async for event in protocol.stream(
                [HumanMessage(content="run")], _config(limit=2), on_model_failure=lambda *_: 0
            )
        ]
    assert calls.count("write") == 1
