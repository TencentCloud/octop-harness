"""The ``acp_runner`` tool: what the delegating model gets back."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from acp import RequestError

from octop_harness.acp.models import ACPConfig, ACPRunnerConfig, ACPSessionError
from octop_harness.builtin.tools import acp_runner as tool_module
from octop_harness.builtin.tools.acp_runner import build_acp_runner_tool

_TOOL_EVENT = {
    "type": "tool_start",
    "name": "Read file",
    "call_id": "c1",
    "title": "Read file",
    "kind": "read",
    "detail": "Read file",
    "status": "pending",
    "output": "",
}


class _Service:
    """Scripted stand-in for ACPService."""

    def __init__(self, *, events: list[dict[str, Any]] | None = None, outcome: Any = None) -> None:
        self.events = events or []
        self.outcome = outcome
        self.busy_after_cancel = False
        self.cancelled = 0
        self.turns: list[dict[str, Any]] = []
        self.closed: list[dict[str, Any]] = []
        self.session: Any = None

    async def get_session(self, thread_id: str, runner: str) -> Any:
        del thread_id, runner
        return self.session

    async def get_pending_permission(self, *, thread_id: str, runner: str) -> Any:
        del thread_id, runner
        return None

    async def run_turn(self, **kwargs: Any) -> dict[str, Any]:
        self.turns.append(kwargs)
        for event in self.events:
            await kwargs["on_message"](event, False)
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        if self.outcome == "hang":
            await asyncio.Event().wait()
        text = "".join(str(event.get("text")) for event in self.events if event.get("type") == "text_delta")
        event = {"type": "text", "text": text, "is_chunk": False} if text else None
        return {"status": "completed", "event": event, "stop_reason": self.outcome or "end_turn", "cwd": kwargs["cwd"]}

    async def cancel_turn(self, *, thread_id: str, runner: str) -> bool:
        del thread_id, runner
        self.cancelled += 1
        return not self.busy_after_cancel

    async def turn_in_progress(self, *, thread_id: str, runner: str) -> bool:
        del thread_id, runner
        return self.busy_after_cancel

    async def close_thread_session(self, **kwargs: Any) -> None:
        self.closed.append(kwargs)


def _config() -> ACPConfig:
    return ACPConfig(runners={"fake": ACPRunnerConfig(enabled=True, command="fake-agent")})


@pytest.fixture(autouse=True)
def _thread(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tool_module, "_thread_id_from_config", lambda: "thr")


async def _call(service: _Service, workspace: Path, **arguments: Any) -> str:
    tool = build_acp_runner_tool(service_key="key", config=_config(), workspace_dir=workspace, service=service)  # type: ignore[arg-type]
    return str(await tool.coroutine(**{"action": "start", "runner": "fake", "message": "go", **arguments}))


async def test_answer_is_returned_together_with_tool_lines(tmp_path: Path) -> None:
    service = _Service(events=[_TOOL_EVENT, {"type": "text_delta", "text": "THE ANSWER IS 42"}])
    result = await _call(service, tmp_path)
    assert "[tool_call] read (Read file)" in result
    assert result.endswith("[assistant]\nTHE ANSWER IS 42")
    assert result.index("[tool_call]") < result.index("[assistant]")


async def test_turn_without_text_keeps_the_existing_wording(tmp_path: Path) -> None:
    result = await _call(_Service(events=[_TOOL_EVENT]), tmp_path)
    assert "[tool_call] read (Read file)" in result
    assert result.endswith("(no assistant text returned)")


@pytest.mark.parametrize("reason", ["refusal", "max_tokens", "max_turn_requests", "cancelled"])
async def test_abnormal_stop_reason_is_named(tmp_path: Path, reason: str) -> None:
    service = _Service(events=[{"type": "text_delta", "text": "partial"}], outcome=reason)
    result = await _call(service, tmp_path)
    assert "[assistant]\npartial" in result
    assert f"[stop_reason] {reason}:" in result


async def test_normal_end_adds_no_stop_reason(tmp_path: Path) -> None:
    result = await _call(_Service(events=[{"type": "text_delta", "text": "done"}]), tmp_path)
    assert "[stop_reason]" not in result


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (ACPSessionError("Session s1 is waiting for permission"), "Error: Session s1 is waiting for permission"),
        (
            RequestError(-32000, "Authentication required", {"details": "run `agent login`"}),
            "ACP agent error: Authentication required (code -32000): run `agent login`",
        ),
        (ConnectionError("Connection closed"), "ACP execution error: Connection closed"),
    ],
)
async def test_failures_come_back_as_text(tmp_path: Path, error: Exception, expected: str) -> None:
    assert await _call(_Service(outcome=error), tmp_path) == expected


async def test_timeout_returns_partial_output_and_a_ready_session(tmp_path: Path) -> None:
    service = _Service(events=[_TOOL_EVENT, {"type": "text_delta", "text": "half an ans"}], outcome="hang")
    result = await _call(service, tmp_path, max_runtime=0.05)
    assert service.cancelled == 1
    assert "[tool_call] read (Read file)" in result
    assert "[assistant, incomplete]\nhalf an ans" in result
    assert "reached max_runtime" in result
    assert "continue with action='message'" in result


async def test_timeout_says_so_when_the_agent_has_not_stopped(tmp_path: Path) -> None:
    service = _Service(outcome="hang")
    service.busy_after_cancel = True
    result = await _call(service, tmp_path, max_runtime=0.05)
    assert "has not confirmed the stop" in result
    assert "The session remains open" not in result


async def test_blocked_permission_is_shown_as_denied(tmp_path: Path) -> None:
    blocked = {"type": "permission_request", "title": "Edit /etc/hosts", "options": [], "blocked": True}
    result = await _call(_Service(events=[blocked, {"type": "text_delta", "text": "could not edit"}]), tmp_path)
    assert "[permission_denied] Edit /etc/hosts" in result
    assert "[permission_request]" not in result


async def test_notice_is_part_of_the_result(tmp_path: Path) -> None:
    notice = {"type": "notice", "text": "The external agent did not switch to mode plan."}
    result = await _call(_Service(events=[notice, {"type": "text_delta", "text": "ok"}]), tmp_path)
    assert "[notice] The external agent did not switch to mode plan." in result


@pytest.mark.parametrize("cwd", ["..", "../sibling", "~"])
async def test_cwd_outside_the_workspace_is_rejected(tmp_path: Path, cwd: str) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    service = _Service()
    result = await _call(service, workspace, cwd=cwd)
    assert result.startswith("Error: cwd must be inside the agent workspace")
    assert service.turns == []


async def test_absolute_cwd_outside_the_workspace_is_rejected(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    service = _Service()
    result = await _call(service, workspace, cwd=str(tmp_path / "ws-other"))
    assert result.startswith("Error: cwd must be inside the agent workspace")
    assert service.turns == []


async def test_cwd_inside_the_workspace_is_used(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    (workspace / "pkg").mkdir(parents=True)
    service = _Service(events=[{"type": "text_delta", "text": "ok"}])
    result = await _call(service, workspace, cwd="pkg")
    assert Path(service.turns[0]["cwd"]) == (workspace / "pkg").resolve()
    assert f"working directory: {(workspace / 'pkg').resolve()}" in result


async def test_close_reports_failures_as_text(tmp_path: Path) -> None:
    service = _Service()
    service.session = SimpleNamespace(acp_session_id="s1")

    async def failing_close(**_kwargs: Any) -> None:
        raise ACPSessionError("index unavailable")

    service.close_thread_session = failing_close  # type: ignore[method-assign]
    assert await _call(service, tmp_path, action="close") == "Error: index unavailable"
