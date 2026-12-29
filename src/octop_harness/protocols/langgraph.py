"""LangGraphProtocol — native LangGraph streaming protocol."""

from __future__ import annotations

import asyncio
import inspect
import logging
import os
from collections.abc import AsyncGenerator
from contextlib import aclosing
from enum import StrEnum
from functools import lru_cache
from typing import Any

from langchain_core.messages import BaseMessage
from langgraph.errors import GraphBubbleUp, GraphRecursionError
from langgraph.types import Command, Durability, Overwrite

from octop_harness.memory.checkpoint_activity import _guarded_checkpoint_stream, checkpoint_activity
from octop_harness.protocols.base import ChatProtocol
from octop_harness.protocols.think_splitter import ThinkSplitter
from octop_harness.usage import normalize_usage_metadata

_INTERNAL_LC_SOURCES = frozenset({"summarization"})
_DURABILITY_ENV = "OCTOP_CHECKPOINT_DURABILITY"
logger = logging.getLogger(__name__)


@lru_cache(maxsize=16)
def _parse_durability(value: str) -> Durability:
    match value:
        case "exit" | "async" | "sync":
            return value
    logger.warning("invalid %s=%r; using exit", _DURABILITY_ENV, value)
    return "exit"


def _is_internal_model_stream(metadata: Any) -> bool:
    """Return whether a LangGraph message stream belongs to an internal LLM call.

    LangChain tags conversation-compaction calls with
    ``metadata["lc_source"] == "summarization"``.  LangGraph's ``messages``
    stream includes those nested model tokens alongside the user-facing model
    response, so they must be removed before protocol consumers see them.
    """
    return isinstance(metadata, dict) and metadata.get("lc_source") in _INTERNAL_LC_SOURCES


def _summary_text(message: Any) -> str | None:
    """Return the text of a summarization message, or ``None`` for any other message.

    The harness's SummarizationMiddleware tags the summary it writes with
    ``additional_kwargs["lc_source"] == "summarization"``; seeing a new one in a
    node update means the history before it was just replaced.
    """
    extra = getattr(message, "additional_kwargs", None)
    if not (isinstance(extra, dict) and extra.get("lc_source") in _INTERNAL_LC_SOURCES):
        return None
    content = getattr(message, "content", "")
    if isinstance(content, list):
        content = "".join(str(block.get("text", "")) for block in content if isinstance(block, dict))
    return str(content or "").strip() or None


def _content_block_delta(block: Any) -> tuple[str, str]:
    """Split a streamed content block into (text, reasoning) delta parts."""
    if isinstance(block, str):
        return block, ""
    if not isinstance(block, dict):
        return "", ""
    block_type = block.get("type", "text")
    if block_type == "thinking":
        return "", str(block.get("thinking") or "")
    if block_type == "text":
        return str(block.get("text") or ""), ""
    return "", ""


def _emit_splitter_text(splitter: ThinkSplitter, text: str, node: str, out: list[dict[str, Any]]) -> None:
    final_text, thinking_text = splitter.feed(text)
    if thinking_text:
        out.append({"type": AgentEventType.REASONING, "content": thinking_text, "node": node})
    if final_text:
        out.append({"type": AgentEventType.TOKEN, "content": final_text, "node": node})


class AgentEventType(StrEnum):
    """Stream event types emitted by :meth:`~octop_harness.HarnessAgent.stream`."""

    TOKEN = "token"
    REASONING = "reasoning"
    TOOL_CALL_CHUNK = "tool_call_chunk"
    TOOL_RESULT = "tool_result"
    STATE_UPDATE = "state_update"
    STATE_SNAPSHOT = "state_snapshot"
    CUSTOM = "custom"
    HITL_REQUIRED = "hitl_required"
    USAGE = "usage"
    COMPACTION = "compaction"


def _serialize_hitl_request(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if hasattr(value, "model_dump"):
        dumped = value.model_dump()
        return dumped if isinstance(dumped, dict) else {"raw": str(value)}
    return {"raw": str(value)}


def _interrupt_id(item: Any) -> str:
    raw = item.get("id") if isinstance(item, dict) else getattr(item, "id", None)
    return raw if isinstance(raw, str) else ""


def _interrupt_action_count(item: Any) -> int:
    value = item.get("value", item) if isinstance(item, dict) else getattr(item, "value", item)
    if isinstance(value, dict):
        actions = value.get("action_requests")
        if isinstance(actions, list) and actions:
            return len(actions)
    return 1


def _managed_checkpoint_copy(message: Any) -> bool:
    """A managed turn already streamed this message and is only storing it."""
    if isinstance(message, dict):
        extra = message.get("additional_kwargs")
    else:
        extra = getattr(message, "additional_kwargs", None)
    return isinstance(extra, dict) and bool(extra.get("octop_managed_streamed"))


def _subgraph_fields(ns: Any, metadata: Any = None) -> dict[str, Any]:
    """Namespace and parent task id for an event that came from a subagent.

    Root events stay unchanged so existing consumers keep the same shape.
    ``lc_subagent_tool_call_id`` is the parent ``task`` call that started this
    nested run. Update and interrupt chunks only carry the namespace; the
    matching message metadata supplies the call id.
    """
    fields: dict[str, Any] = {}
    if ns:
        fields["ns"] = [str(part) for part in ns]
    if isinstance(metadata, dict):
        call_id = metadata.get("lc_subagent_tool_call_id")
        if call_id:
            fields["subagent"] = str(call_id)
    return fields


def _live_tool_message(message: Any) -> bool:
    if _managed_checkpoint_copy(message):
        return False
    if isinstance(message, dict):
        return message.get("role") == "tool" or message.get("type") == "tool"
    return getattr(message, "type", None) == "tool"


def _channel_messages(raw: Any) -> list[Any]:
    """Normalize a channel update to a message list.

    LangGraph nodes (and deepagents middleware such as ``PatchToolCallsMiddleware``)
    may emit ``Overwrite(value=[...])`` instead of a bare list for reducer bypass.
    """
    if isinstance(raw, Overwrite):
        raw = raw.value
    if raw is None:
        return []
    if isinstance(raw, list):
        return raw
    return [raw]


def _usage_event(msg_chunk: Any, metadata: Any, node: str) -> dict[str, Any] | None:
    usage_metadata = getattr(msg_chunk, "usage_metadata", None)
    response_metadata = getattr(msg_chunk, "response_metadata", None)
    wire_usage: dict[str, Any] = {}
    if isinstance(response_metadata, dict):
        candidate = response_metadata.get("token_usage") or response_metadata.get("usage")
        if isinstance(candidate, dict):
            wire_usage = candidate
    normalized_source = {
        **wire_usage,
        **(usage_metadata if isinstance(usage_metadata, dict) else {}),
    }
    if not normalized_source:
        return None
    event: dict[str, Any] = {
        "type": AgentEventType.USAGE,
        "usage": normalize_usage_metadata(normalized_source),
        "node": node,
    }
    call_id = getattr(msg_chunk, "id", None)
    if not call_id and isinstance(metadata, dict):
        step = metadata.get("langgraph_step")
        if step is not None:
            call_id = f"{node or 'model'}:{step}"
    if isinstance(call_id, str) and call_id:
        event["call_id"] = call_id
    model = ""
    if isinstance(response_metadata, dict):
        model = str(response_metadata.get("model_name") or response_metadata.get("model") or "")
    if not model and isinstance(metadata, dict):
        model = str(metadata.get("ls_model_name") or metadata.get("model") or "")
    if model:
        event["model"] = model
    saved = _decision_saved(msg_chunk)
    if saved > 0:
        event["usage"] = {**event["usage"], "decision_saved": saved}
    return event


def _decision_saved(msg: Any) -> int:
    kwargs = getattr(msg, "additional_kwargs", None)
    if not isinstance(kwargs, dict) and isinstance(msg, dict):
        kwargs = msg.get("additional_kwargs")
    if not isinstance(kwargs, dict):
        return 0
    ctx = kwargs.get("context_usage")
    if not isinstance(ctx, dict):
        return 0
    try:
        saved = int(ctx.get("decision_saved") or 0)
    except (TypeError, ValueError):
        return 0
    return saved if saved > 0 else 0


class LangGraphProtocol(ChatProtocol):
    """Protocol implementation that passes calls directly to a LangGraph graph."""

    def __init__(self, *, graph: Any) -> None:
        super().__init__(graph=graph)
        # First-seen interrupt ids for each thread. Stream order can differ from
        # checkpoint task order, and a flat decision list follows the stream.
        self._hitl_order: dict[str, list[str]] = {}

    @property
    def name(self) -> str:
        return "langgraph"

    def _remember_hitl(self, thread_id: str, interrupt_id: str) -> None:
        if not thread_id or not interrupt_id:
            return
        order = self._hitl_order.setdefault(thread_id, [])
        if interrupt_id not in order:
            order.append(interrupt_id)

    async def _pending_interrupts(self, config: dict[str, Any]) -> list[Any]:
        getter = getattr(self._graph, "aget_state", None)
        if not callable(getter):
            return []
        # The resume stream already holds the checkpoint activity lease.
        result = getter(config)
        if not inspect.isawaitable(result):
            return []
        state = await result
        found: list[Any] = []
        seen: set[str] = set()
        for item in getattr(state, "interrupts", ()) or ():
            interrupt_id = _interrupt_id(item)
            if not interrupt_id or interrupt_id in seen:
                continue
            seen.add(interrupt_id)
            found.append(item)
        return found

    async def _resume_value(
        self,
        thread_id: str,
        decisions: list[dict[str, Any]],
        config: dict[str, Any],
    ) -> dict[str, Any]:
        pending = await self._pending_interrupts(config)
        if len(pending) <= 1:
            return {"decisions": decisions}
        by_id = {_interrupt_id(item): item for item in pending}
        order = [interrupt_id for interrupt_id in self._hitl_order.get(thread_id, []) if interrupt_id in by_id]
        if set(order) != set(by_id):
            msg = "HITL resume cannot match decisions to the pending interrupts"
            raise ValueError(msg)
        expected = sum(_interrupt_action_count(by_id[interrupt_id]) for interrupt_id in order)
        if len(decisions) != expected:
            msg = f"HITL resume needs {expected} decisions for {len(pending)} pending interrupts, got {len(decisions)}"
            raise ValueError(msg)
        payload: dict[str, Any] = {}
        offset = 0
        for interrupt_id in order:
            count = _interrupt_action_count(by_id[interrupt_id])
            payload[interrupt_id] = {"decisions": list(decisions[offset : offset + count])}
            offset += count
        return payload

    def _durability_options(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        # LangGraph warns when given durability for a stateless graph. Also
        # leave its legacy checkpoint_during keyword usable on stream calls.
        if "durability" not in kwargs and "checkpoint_during" not in kwargs:
            checkpointer = getattr(self._graph, "checkpointer", None)
            if checkpointer is not None and checkpointer is not False:
                kwargs["durability"] = _parse_durability(os.environ.get(_DURABILITY_ENV, "exit").strip().lower())
        return kwargs

    async def call(
        self, messages: list[BaseMessage], config: dict[str, Any], *, durability: Durability | None = None
    ) -> dict[str, Any]:
        options = self._durability_options({"durability": durability} if durability is not None else {})
        async with checkpoint_activity(
            getattr(self._graph, "checkpointer", None), str((config.get("configurable") or {}).get("thread_id") or "")
        ):
            result: dict[str, Any] = await self._graph.ainvoke({"messages": messages}, config=config, **options)
            return result

    supports_model_resume = True

    async def _latest(self, config: dict[str, Any]) -> Any:
        opts = config.get("configurable") or {}
        saver = getattr(self._graph, "checkpointer", None)
        thread = opts.get("thread_id")
        if not saver or not thread or opts.get("checkpoint_id") or opts.get("checkpoint_ns"):
            return None
        try:
            async with checkpoint_activity(saver, thread):
                return await self._graph.aget_state(config)
        except Exception:
            logger.warning("Cannot qualify latest model checkpoint", exc_info=True)
            return None

    @staticmethod
    def _pending_model(state: Any, turn_id: str, *, limit: bool = False) -> dict[str, Any] | None:
        if not turn_id or not state or state.next != ("model",) or len(state.tasks) != 1:
            return None
        task = state.tasks[0]
        if task.name != "model" or task.interrupts or getattr(state, "interrupts", ()) or getattr(task, "state", None):
            return None
        meta = state.metadata or {}
        checkpoint_id = state.config.get("configurable", {}).get("checkpoint_id")
        if not checkpoint_id or meta.get("octop_turn_id") != turn_id or not isinstance(meta.get("step"), int):
            return None
        if not task.error and not limit:
            return None
        return {"id": checkpoint_id, "turn_id": turn_id, "task": task.id, "step": meta["step"], "limit": limit}

    async def _start_input(
        self, messages: list[Any], config: dict[str, Any], expected: dict[str, Any] | None, decide: bool
    ) -> tuple[dict[str, Any] | None, int | None]:
        graph_input: dict[str, Any] | None = {"messages": messages}
        initial = await self._latest(config) if expected or decide else None
        if expected is not None:
            if (
                messages
                or not expected
                or self._pending_model(initial, expected["turn_id"], limit=expected["limit"]) != expected
            ):
                raise ValueError("The model checkpoint is no longer resumable")
            graph_input = None
        # LangGraph starts an invocation at the preceding checkpoint step + 1.
        # A new thread starts with metadata.step == -2 (before the input step).
        first_step = (initial.metadata or {}).get("step", -2) if initial is not None else None
        return graph_input, first_step

    async def stream(
        self,
        messages: list[Any],
        config: dict[str, Any],
        **kwargs: Any,
    ) -> AsyncGenerator[dict[str, Any], None]:
        """Resume only a verified failed model, using LangGraph's latest-state input."""
        thread_id = str((config.get("configurable") or {}).get("thread_id") or "")
        if thread_id:
            self._hitl_order.pop(thread_id, None)
        async for event in self._stream_once_ready(messages, config, kwargs, thread_id):
            yield event

    async def _stream_once_ready(
        self,
        messages: list[Any],
        config: dict[str, Any],
        kwargs: dict[str, Any],
        thread_id: str,
    ) -> AsyncGenerator[dict[str, Any], None]:
        decide = kwargs.pop("on_model_failure", None)
        expected = kwargs.pop("resume_checkpoint", None)
        turn_id = (config.get("metadata") or {}).get("octop_turn_id", "")
        graph_input, first_step = await self._start_input(messages, config, expected, decide is not None)
        limit = config.get("recursion_limit") or (getattr(self._graph, "config", None) or {}).get("recursion_limit")
        options = self._durability_options(kwargs)
        while True:
            splitter = ThinkSplitter()
            failed: Exception | None = None
            async with aclosing(
                _guarded_checkpoint_stream(
                    self._graph.astream(
                        graph_input,
                        config=config,
                        stream_mode=["values", "updates", "messages", "custom"],
                        version="v2",
                        **options,
                    ),
                    getattr(self._graph, "checkpointer", None),
                    str((config.get("configurable") or {}).get("thread_id") or ""),
                )
            ) as graph_chunks:
                while True:
                    try:
                        chunk = await anext(graph_chunks)
                    except StopAsyncIteration:
                        break
                    except GraphBubbleUp:
                        raise
                    except Exception as exc:
                        if not decide:
                            raise
                        failed = exc
                        break
                    for event in self._project_chunk(chunk, splitter, thread_id):
                        yield event
            if failed is None:
                for event in self._drain_splitter(splitter):
                    yield event
                return
            reached = isinstance(failed, GraphRecursionError)
            point = self._pending_model(await self._latest(config), turn_id, limit=reached)
            if not point:
                raise failed
            delay = decide(failed, point)
            if reached or delay is None or first_step is None or not isinstance(limit, int):
                raise failed
            spent = point["step"] - first_step
            if spent < 0:
                raise failed
            remaining = limit - spent
            if remaining < 1:
                raise GraphRecursionError("Recursion limit reached during recovery") from failed
            yield {"type": "turn.retrying", "phase": "waiting", "delay": delay}
            await asyncio.sleep(delay)
            if self._pending_model(await self._latest(config), turn_id) != point:
                raise failed
            # Omit checkpoint_id. Passing snapshot.config would replay history.
            graph_input = None
            config = {
                **config,
                "recursion_limit": remaining,
                "metadata": {**config.get("metadata", {}), "resume_model_step": point["step"] + 1},
            }
            yield {"type": "turn.retrying", "phase": "resuming"}

    async def resume_stream(
        self,
        thread_id: str,
        decisions: list[dict[str, Any]],
        config: dict[str, Any],
        **kwargs: Any,
    ) -> AsyncGenerator[dict[str, Any], None]:
        merged_config = dict(config)
        configurable = dict(merged_config.get("configurable") or {})
        configurable["thread_id"] = thread_id
        merged_config["configurable"] = configurable

        splitter = ThinkSplitter()
        options = self._durability_options(kwargs)

        async def _resumed() -> AsyncGenerator[Any, None]:
            # Read pending interrupts under the same lease as the resumed graph.
            resume = await self._resume_value(thread_id, decisions, merged_config)
            async for chunk in self._graph.astream(
                Command(resume=resume),
                config=merged_config,
                stream_mode=["values", "updates", "messages", "custom"],
                version="v2",
                **options,
            ):
                yield chunk

        async with aclosing(
            _guarded_checkpoint_stream(
                _resumed(),
                getattr(self._graph, "checkpointer", None),
                thread_id,
            )
        ) as graph_chunks:
            async for chunk in graph_chunks:
                for event in self._project_chunk(chunk, splitter, thread_id):
                    yield event
        for event in self._drain_splitter(splitter):
            yield event

    @staticmethod
    def _drain_splitter(splitter: ThinkSplitter) -> list[dict[str, Any]]:
        was_in_think = splitter.in_think
        leftover = splitter.drain()
        if not leftover:
            return []
        if was_in_think:
            return [{"type": AgentEventType.REASONING, "content": leftover, "node": ""}]
        return [{"type": AgentEventType.TOKEN, "content": leftover, "node": ""}]

    def _project_messages_chunk(self, data: Any, splitter: ThinkSplitter, ns: Any = ()) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        msg_chunk, metadata = data
        if _is_internal_model_stream(metadata):
            return out
        owned = _subgraph_fields(ns, metadata)
        node = metadata.get("langgraph_node", "")
        msg_type = getattr(msg_chunk, "type", "")
        if msg_type in ("tool", "human", "system"):
            return out
        # Managed ACP turns stream deltas as chunks, then store the full
        # message for the checkpoint. Skip that copy so the channel does not
        # print the reply twice.
        extra = getattr(msg_chunk, "additional_kwargs", None)
        if isinstance(extra, dict):
            tool_result = extra.get("octop_tool_result")
            if isinstance(tool_result, dict):
                out.append(
                    {
                        "type": AgentEventType.TOOL_RESULT,
                        "node": node,
                        "messages": [tool_result],
                    }
                )
                return [{**event, **owned} for event in out]
        if msg_type == "ai" and isinstance(extra, dict) and extra.get("octop_managed_streamed"):
            usage_event = _usage_event(msg_chunk, metadata, node)
            return [{**usage_event, **owned}] if usage_event is not None else []
        reasoning = getattr(msg_chunk, "additional_kwargs", {}).get("reasoning_content")
        if reasoning:
            out.append({"type": AgentEventType.REASONING, "content": reasoning, "node": node})
        content = msg_chunk.content if hasattr(msg_chunk, "content") else ""
        if isinstance(content, list):
            # Anthropic / OpenAI-Responses streams deliver thinking and text as
            # content blocks, not a plain str.
            for block in content:
                block_text, block_reasoning = _content_block_delta(block)
                if block_reasoning:
                    out.append({"type": AgentEventType.REASONING, "content": block_reasoning, "node": node})
                if block_text:
                    _emit_splitter_text(splitter, block_text, node, out)
        elif content:
            _emit_splitter_text(splitter, content, node, out)
        for tc in getattr(msg_chunk, "tool_call_chunks", None) or []:
            out.append(
                {
                    "type": AgentEventType.TOOL_CALL_CHUNK,
                    "id": tc.get("id", ""),
                    "name": tc.get("name", ""),
                    "args": tc.get("args", ""),
                    "index": tc.get("index", 0),
                    "node": node,
                }
            )
        usage_event = _usage_event(msg_chunk, metadata, node)
        if usage_event is not None:
            out.append(usage_event)
        return [{**event, **owned} for event in out]

    def _project_updates_chunk(self, data: Any, ns: Any = (), thread_id: str = "") -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        owned = _subgraph_fields(ns)
        if isinstance(data, dict) and "__interrupt__" in data:
            for item in data["__interrupt__"]:
                value = getattr(item, "value", item)
                event: dict[str, Any] = {
                    "type": AgentEventType.HITL_REQUIRED,
                    "request": _serialize_hitl_request(value),
                    **owned,
                }
                interrupt_id = _interrupt_id(item)
                if interrupt_id:
                    event["interrupt_id"] = interrupt_id
                    self._remember_hitl(thread_id, interrupt_id)
                out.append(event)
            return out
        for node_name, node_data in data.items():
            if node_name == "__interrupt__":
                continue
            node_messages = _channel_messages(node_data.get("messages")) if isinstance(node_data, dict) else []
            # A fresh summarization message means older history was just replaced by it.
            for summary in node_messages:
                text = _summary_text(summary)
                if text is not None:
                    out.append({"type": AgentEventType.COMPACTION, "summary": text, "node": node_name})
            # The timestamp middleware writes copies of completed messages.
            # They are checkpoint updates, never a second tool execution.
            if node_name == "CheckpointTsMiddleware.before_model" and any(_live_tool_message(m) for m in node_messages):
                out.append({"type": AgentEventType.STATE_UPDATE, "node": node_name, "data": node_data})
                continue
            is_tool_result = any(_live_tool_message(m) for m in node_messages)
            if is_tool_result:
                out.append({"type": AgentEventType.TOOL_RESULT, "node": node_name, "messages": node_messages})
            else:
                out.append({"type": AgentEventType.STATE_UPDATE, "node": node_name, "data": node_data})
            for message in node_messages:
                if _decision_saved(message) <= 0:
                    continue
                usage_event = _usage_event(message, {}, node_name)
                if usage_event is not None:
                    out.append(usage_event)
        return [{**event, **owned} for event in out]

    def _project_chunk(
        self, chunk: dict[str, Any], splitter: ThinkSplitter, thread_id: str = ""
    ) -> list[dict[str, Any]]:
        event_type = chunk["type"]
        data = chunk["data"]
        ns = chunk.get("ns") or ()
        owned = _subgraph_fields(ns)
        if event_type == "messages":
            return self._project_messages_chunk(data, splitter, ns)
        if event_type == "updates":
            return self._project_updates_chunk(data, ns, thread_id)
        if event_type == "values":
            return [{"type": AgentEventType.STATE_SNAPSHOT, "data": data, **owned}]
        if event_type == "custom":
            return [{"type": AgentEventType.CUSTOM, "data": data, **owned}]
        return []

    async def stream_events(
        self,
        messages: list[Any],
        config: dict[str, Any],
        **kwargs: Any,
    ) -> Any:
        stream = await self._graph.astream_events(
            {"messages": messages}, config=config, version="v3", **self._durability_options(kwargs)
        )
        checkpointer = getattr(self._graph, "checkpointer", None)
        if callable(getattr(type(checkpointer), "checkpoint_activity", None)) or callable(
            getattr(type(checkpointer), "acheckpoint_activity", None)
        ):
            # LangGraph v3 projections all pump this iterator. Wrapping it keeps
            # the native stream API and holds the lease through final flush and
            # abort, even when consumers use output() or subgraph projections.
            # This experimental adapter is covered by real LangGraph v3 tests.
            source = getattr(stream, "_graph_aiter", None)
            if source is None:
                raise RuntimeError("checkpoint activity requires a compatible LangGraph v3 stream")
            stream._graph_aiter = _guarded_checkpoint_stream(
                source, checkpointer, str((config.get("configurable") or {}).get("thread_id") or "")
            )
        return stream
