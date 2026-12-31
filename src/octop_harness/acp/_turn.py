"""Turn a harness stream into protocol-neutral events for the inbound ACP servers.

The v1 and v2 servers share this so a chunk is read the same way by both.
Harness ``token`` and ``reasoning`` chunks are deltas. A ``tool_call_chunk``
carries a fragment of the JSON arguments, and its ``index`` starts again at 0
for every model message of the turn.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

_UNSET: Any = object()

_TOOL_KINDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("read", ("read_file", "read", "cat", "view")),
    ("edit", ("write_file", "edit_file", "write", "edit", "patch", "apply_patch")),
    ("delete", ("delete_file", "delete", "remove")),
    ("move", ("move_file", "move", "rename")),
    ("search", ("grep", "glob", "ls", "search", "find")),
    ("execute", ("execute", "shell", "bash", "run_command")),
    ("fetch", ("web_fetch", "fetch", "web_search", "http_request")),
    ("think", ("think", "write_todos")),
)

_SECRET_PATTERNS = (
    re.compile(r"\b(?:sk|pk|rk)-[A-Za-z0-9_\-]{6,}"),
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._\-]{8,}"),
    re.compile(r"(?i)\b(api[_-]?key|token|secret|password)(\s*[=:]\s*|\s+)[\"']?[^\s\"',;]{6,}"),
)


def tool_kind(name: str) -> str:
    """Map a tool name to an ACP tool kind; unknown names are ``other``."""
    key = name.strip().lower()
    for kind, names in _TOOL_KINDS:
        if key in names:
            return kind
    return "other"


def safe_error_text(exc: BaseException, *, limit: int = 500) -> str:
    """Describe a failure for the client without echoing credentials."""
    text = f"{type(exc).__name__}: {exc}".strip()
    for pattern in _SECRET_PATTERNS:
        text = pattern.sub("[redacted]", text)
    return text if len(text) <= limit else text[: limit - 1] + "…"


def message_text(content: Any) -> str:
    """Flatten LangChain / OpenAI-style message content to plain text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                text = block.get("text")
                if text:
                    parts.append(str(text))
            else:
                text = getattr(block, "text", None)
                if text:
                    parts.append(str(text))
        return "\n".join(parts)
    return str(content)


def tool_output_text(messages: list[Any]) -> str:
    parts: list[str] = []
    for msg in messages:
        content = msg.content if hasattr(msg, "content") else msg.get("content") if isinstance(msg, dict) else ""
        text = message_text(content).strip()
        if text:
            parts.append(text)
    return "\n".join(parts)


def _field(msg: Any, name: str) -> Any:
    return msg.get(name) if isinstance(msg, dict) else getattr(msg, name, None)


def session_cwd_problem(cwd: str) -> str | None:
    """Why *cwd* cannot be a session working directory; ``None`` when it can."""
    if not cwd or not Path(cwd).is_absolute():
        return "cwd must be an absolute path"
    if not Path(cwd).is_dir():
        return "the directory does not exist"
    return None


def working_dir_problem(harness: Any, cwd: str) -> str | None:
    """Why the expert behind ``harness`` cannot work in the session's ``cwd``; ``None`` when it can.

    A harness that does not answer the question (another host's wrapper) is
    taken to have no problem with the directory itself. The path still has to
    be an absolute directory that exists.
    """
    problem = session_cwd_problem(cwd)
    if problem is not None:
        return problem
    check = getattr(harness, "working_dir_problem", None)
    reason = check(cwd) if callable(check) else None
    return reason if isinstance(reason, str) and reason else None


@dataclass(slots=True)
class TextEvent:
    """A text delta. ``segment`` changes whenever a tool call separates two runs of text."""

    segment: int
    text: str
    thought: bool = False


@dataclass(slots=True)
class ToolEvent:
    """A change to one tool call. Unset fields keep their previous value."""

    tool_call_id: str
    first: bool = False
    name: str | None = None
    status: str | None = None
    raw_input: Any = _UNSET
    output: str | None = None

    @property
    def has_raw_input(self) -> bool:
        return self.raw_input is not _UNSET


@dataclass(slots=True)
class ApprovalEvent:
    """The harness paused and waits for a decision on each action."""

    request: dict[str, Any]


@dataclass(slots=True)
class UsageEvent:
    """Token usage reported by the harness for one model call."""

    usage: dict[str, Any]


@dataclass(slots=True)
class TextRunEnd:
    """A run of text (one message) finished; a tool call, a result, or the turn ended it."""

    segment: int
    thought: bool


@dataclass(slots=True)
class CompactionEvent:
    """The harness replaced older history with a summary."""

    summary: str


@dataclass(slots=True)
class SubagentEvent:
    """A ``task`` tool call started (``started``) or ended (``ended``) a child session."""

    tool_call_id: str
    phase: str
    title: str = ""
    description: str = ""


@dataclass(slots=True)
class _ToolCall:
    tool_call_id: str
    explicit_id: bool
    name: str = ""
    args_text: str = ""
    raw_input: Any = _UNSET
    announced: bool = False
    done: bool = False
    result_reported: bool = False
    claimed: bool = False


TurnEvent = TextEvent | ToolEvent | ApprovalEvent | UsageEvent | TextRunEnd | CompactionEvent | SubagentEvent


class TurnProjector:
    """Track one turn's text runs and tool calls."""

    def __init__(self) -> None:
        self._segment = 0
        self._text_in_segment = False
        self._segment_thought = False
        self._by_index: dict[int, _ToolCall] = {}
        self._calls: dict[str, _ToolCall] = {}

    def feed(self, chunk: dict[str, Any]) -> list[TurnEvent]:
        kind = str(chunk.get("type") or "")
        if kind in {"token", "reasoning"}:
            text = str(chunk.get("content") or "")
            if not text:
                return []
            thought = kind == "reasoning"
            events: list[TurnEvent] = []
            # A message and a thought are different messages: end the run when the kind changes.
            ended = self._end_text_run() if (self._text_in_segment and self._segment_thought != thought) else None
            if ended is not None:
                events.append(ended)
            self._text_in_segment = True
            self._segment_thought = thought
            events.append(TextEvent(segment=self._segment, text=text, thought=thought))
            return events
        if kind == "tool_call_chunk":
            return list(self._tool_chunk(chunk))
        if kind == "tool_result":
            return list(self._tool_result(chunk.get("messages") or []))
        if kind == "usage":
            usage = chunk.get("usage")
            return [UsageEvent(usage=dict(usage))] if isinstance(usage, dict) and usage else []
        if kind == "compaction":
            summary = str(chunk.get("summary") or "")
            return [CompactionEvent(summary=summary)] if summary else []
        if kind == "hitl_required":
            request = chunk.get("request")
            return [ApprovalEvent(request=request if isinstance(request, dict) else {})]
        return []

    def finish(self, status: str) -> list[TurnEvent]:
        """Close the open text run and give every unfinished tool call a final status."""
        events: list[TurnEvent] = []
        ended = self._end_text_run()
        if ended is not None:
            events.append(ended)
        for call in self._calls.values():
            if call.done:
                continue
            call.done = True
            if call.announced:
                events.append(ToolEvent(tool_call_id=call.tool_call_id, status=status))
        return events

    def tool_name(self, tool_call_id: str) -> str:
        call = self._calls.get(tool_call_id)
        return call.name if call is not None else ""

    def announce(self, name: str, raw_input: Any = _UNSET) -> ToolEvent:
        """Register a tool call the stream never announced, so it still gets a final status."""
        call = _ToolCall(tool_call_id=f"call_{uuid4().hex}", explicit_id=False, name=name)
        call.announced = True
        call.claimed = True
        call.raw_input = raw_input
        self._calls[call.tool_call_id] = call
        return ToolEvent(tool_call_id=call.tool_call_id, first=True, name=name, status="pending", raw_input=raw_input)

    def close_tool(self, tool_call_id: str, status: str) -> ToolEvent | None:
        """End one tool call now, for example when the user rejects it."""
        call = self._calls.get(tool_call_id)
        if call is None or call.done:
            return None
        call.done = True
        return ToolEvent(tool_call_id=tool_call_id, status=status)

    def claim_open_tool(self, name: str) -> str | None:
        """Pick the oldest unfinished call named ``name`` that no approval has claimed."""
        for call in self._calls.values():
            if not call.done and not call.claimed and call.announced and call.name == name:
                call.claimed = True
                return call.tool_call_id
        return None

    def _end_text_run(self) -> TextRunEnd | None:
        """Close the open text run, if any, and report it as a finished message."""
        if not self._text_in_segment:
            return None
        self._text_in_segment = False
        ended = TextRunEnd(segment=self._segment, thought=self._segment_thought)
        self._segment += 1
        return ended

    def _tool_chunk(self, chunk: dict[str, Any]) -> list[TurnEvent]:
        raw_index = chunk.get("index")
        index = raw_index if isinstance(raw_index, int) else 0
        chunk_id = str(chunk.get("id") or "")
        name_frag = str(chunk.get("name") or "")
        args = chunk.get("args")

        call = self._by_index.get(index)
        starts_new = (
            call is None
            or call.done
            or (bool(chunk_id) and call.explicit_id and chunk_id != call.tool_call_id)
            or (bool(name_frag) and bool(call.args_text))
        )
        if starts_new:
            call = _ToolCall(tool_call_id=chunk_id or f"call_{uuid4().hex}", explicit_id=bool(chunk_id))
            self._by_index[index] = call
            self._calls[call.tool_call_id] = call
        assert call is not None

        events: list[TurnEvent] = []
        ended = self._end_text_run()
        if ended is not None:
            events.append(ended)
        if name_frag:
            call.name += name_frag
        changed_input = self._absorb_args(call, args)

        if not call.name:
            return events
        if not call.announced:
            call.announced = True
            event = ToolEvent(tool_call_id=call.tool_call_id, first=True, name=call.name, status="pending")
            if call.raw_input is not _UNSET:
                event.raw_input = call.raw_input
                event.status = "in_progress"
            # A subagent `task` call is a child session in v2; announce it before the tool call.
            sub = _subagent_start(call)
            if sub is not None:
                events.append(sub)
            events.append(event)
            return events
        if not name_frag and not changed_input:
            return events
        if changed_input and call.name == "task":
            # The description only becomes known once the streamed arguments parse.
            sub = _subagent_start(call)
            if sub is not None:
                events.append(sub)
        event = ToolEvent(tool_call_id=call.tool_call_id)
        if name_frag:
            # Some providers stream the tool name in pieces.
            event.name = call.name
        if changed_input:
            event.status = "in_progress"
            event.raw_input = call.raw_input
        events.append(event)
        return events

    @staticmethod
    def _absorb_args(call: _ToolCall, args: Any) -> bool:
        """Add an argument fragment; True once the arguments parse to a new value."""
        if isinstance(args, str):
            if not args:
                return False
            call.args_text += args
            try:
                parsed = json.loads(call.args_text)
            except ValueError:
                return False
        elif args is None:
            return False
        else:
            parsed = args
        if parsed == call.raw_input:
            return False
        call.raw_input = parsed
        return True

    def _tool_result(self, messages: list[Any]) -> list[TurnEvent]:
        tool_messages = [
            msg for msg in messages if _field(msg, "tool_call_id") or _field(msg, "type") == "tool"
        ] or list(messages)
        events: list[TurnEvent] = []
        ended = self._end_text_run()
        if ended is not None:
            events.append(ended)
        for msg in tool_messages:
            tool_id = str(_field(msg, "tool_call_id") or "")
            call = self._calls.get(tool_id) if tool_id else None
            if call is None and not tool_id:
                call = next((item for item in self._calls.values() if not item.done), None)
            if call is None:
                call = _ToolCall(tool_call_id=tool_id or f"call_{uuid4().hex}", explicit_id=bool(tool_id))
                call.name = str(_field(msg, "name") or "tool")
                self._calls[call.tool_call_id] = call
            first = not call.announced
            # A call that already ended (rejected or cancelled) keeps that final status.
            already_final = call.done
            call.announced = True
            call.done = True
            failed = str(_field(msg, "status") or "").lower() == "error"
            # The harness can deliver a rejected call's result more than once; report it once.
            first_result = not call.result_reported
            call.result_reported = True
            events.append(
                ToolEvent(
                    tool_call_id=call.tool_call_id,
                    first=first,
                    name=(call.name or "tool") if first else None,
                    status=None if already_final else ("failed" if failed else "completed"),
                    output=(tool_output_text([msg]) or "(no output)") if first_result else None,
                ),
            )
            if first_result and call.name == "task":
                events.append(
                    SubagentEvent(
                        tool_call_id=call.tool_call_id,
                        phase="ended",
                        description=(tool_output_text([msg]) or "")[:200],
                    )
                )
        return events


def _subagent_start(call: _ToolCall) -> SubagentEvent | None:
    """A ``task`` call opens a child session; its description is the child's title."""
    if call.name != "task":
        return None
    raw = call.raw_input if call.raw_input is not _UNSET else None
    title = ""
    if isinstance(raw, dict):
        title = str(raw.get("description") or raw.get("prompt") or "")[:120]
    return SubagentEvent(tool_call_id=call.tool_call_id, phase="started", title=title)


def approval_actions(request: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the actions of an approval request, or an empty list when the shape is unknown."""
    actions = request.get("action_requests")
    if not isinstance(actions, list):
        return []
    return [action for action in actions if isinstance(action, dict)]


def action_can_be_approved(request: dict[str, Any], name: str) -> bool:
    """False for actions that need an answer rather than a yes/no, such as a question to the user."""
    for config in request.get("review_configs") or []:
        if not isinstance(config, dict) or config.get("action_name") != name:
            continue
        allowed = config.get("allowed_decisions")
        if isinstance(allowed, list) and allowed:
            return "approve" in {str(item) for item in allowed}
    return name != "ask_user_question"


APPROVE_DECISION: dict[str, Any] = {"type": "approve"}


def reject_decision(message: str) -> dict[str, Any]:
    return {"type": "reject", "message": message}
