"""Render ACP client events and turn outcomes as plain text."""

from __future__ import annotations

from pathlib import Path
from typing import Any

# Why a turn ended early, worded for the delegating model and for the chat.
_STOP_REASONS: dict[str, tuple[str, str]] = {
    "max_tokens": (
        "the external agent reached its output limit, so the answer may be incomplete",
        "外部智能体达到了输出上限, 回答可能不完整",
    ),
    "max_turn_requests": (
        "the external agent reached its step limit before finishing",
        "外部智能体达到了单轮步数上限, 任务可能没有完成",
    ),
    "refusal": (
        "the external agent refused this request",
        "外部智能体拒绝了这次请求",
    ),
    "cancelled": (
        "the turn was cancelled before the external agent finished",
        "本轮在外部智能体完成前被取消",
    ),
}


def _chinese(locale: str) -> bool:
    return locale.lower().startswith("zh")


def _render_status_event(event: dict[str, Any]) -> str | None:
    status = str(event.get("status") or "unknown")
    if status == "run_finished":
        return None
    summary = str(event.get("summary") or "").strip()
    if status == "agent_thinking":
        return summary or "agent thinking..."
    parts = [f"[status] {status}"]
    if summary:
        parts.append(summary)
    return "\n".join(parts)


def render_event_text(event: dict[str, Any]) -> str | None:
    event_type = str(event.get("type") or "").lower()
    if event_type == "text":
        text = str(event.get("text") or "").strip()
        return f"[assistant]\n{text}" if text else None
    if event_type.startswith("tool_"):
        kind = str(event.get("kind") or "").strip()
        detail = str(event.get("detail") or event.get("title") or "").strip()
        return f"[tool_call] {kind} ({detail})" if kind and detail else None
    if event_type == "status":
        return _render_status_event(event)
    if event_type == "permission_request":
        return _render_permission_event(event)
    if event_type == "notice":
        text = str(event.get("text") or "").strip()
        return f"[notice] {text}" if text else None
    if event_type == "error":
        message_text = str(event.get("message") or "Unknown error")
        return f"[error] {message_text}" if message_text else None
    return None


def describe_error(exc: BaseException) -> str:
    """Readable text for an ACP failure, including the detail a JSON-RPC error carries."""
    message = str(exc).strip() or type(exc).__name__
    code = getattr(exc, "code", None)
    if not isinstance(code, int):
        return message
    data = getattr(exc, "data", None)
    detail = data.get("details") or data.get("message") if isinstance(data, dict) else data
    text = f"{message} (code {code})"
    if isinstance(detail, str) and detail.strip() and detail.strip() != message:
        text = f"{text}: {detail.strip()}"
    return text


def stop_reason_text(stop_reason: object) -> str | None:
    """Line for the tool result when the turn did not end normally."""
    reason = str(stop_reason or "")
    known = _STOP_REASONS.get(reason)
    return f"[stop_reason] {reason}: {known[0]}." if known else None


def stop_reason_notice(stop_reason: object, locale: str) -> str:
    """Line for the chat when the turn did not end normally. Empty for a normal end."""
    known = _STOP_REASONS.get(str(stop_reason or ""))
    if known is None:
        return ""
    if _chinese(locale):
        return f"[{known[1]}.]"
    english = known[0]
    return f"[{english[0].upper()}{english[1:]}.]"


def error_notice(message: str, locale: str) -> str:
    """A failure, marked so it cannot be read as the external agent's reply."""
    label = "外部智能体出错" if _chinese(locale) else "External agent error"
    return f"[{label}] {message}"


def blocked_notice(title: str, locale: str) -> str:
    """A request the safety policy denied without asking."""
    if _chinese(locale):
        return f"[已拦截] {title}: 安全策略已自动拒绝该操作."
    return f"[Blocked] {title}: denied automatically by the safety policy."


def format_permission_required(suspended: Any) -> str:
    title = str(getattr(suspended, "summary", None) or getattr(suspended, "tool_name", None) or "permission request")
    lines = [f"[permission_required] {title}", "Choose an option id and call acp_runner(action='respond', ...):"]
    for opt in getattr(suspended, "options", []) or []:
        if not isinstance(opt, dict):
            continue
        name = str(opt.get("title") or opt.get("name") or opt.get("optionId") or "option")
        option_id = str(opt.get("optionId") or opt.get("option_id") or "")
        lines.append(f"- {name}" + (f" (id={option_id})" if option_id else ""))
    return "\n".join(lines)


def format_close_response(*, runner_name: str, closed: bool) -> str:
    if closed:
        return f"Closed ACP session for runner '{runner_name}'."
    return f"No open ACP session for runner '{runner_name}'."


def format_final_response(
    *,
    runner_name: str,
    execution_cwd: Path,
    final_event: dict[str, Any] | None,
) -> str:
    header = f"runner: {runner_name} working directory: {execution_cwd}"
    if final_event and str(final_event.get("type") or "").lower() == "text":
        text = str(final_event.get("text") or "").strip()
        if text:
            return f"{header}\n\n[assistant]\n{text}"
    if final_event and str(final_event.get("type") or "").lower() == "error":
        return f"{header}\n\n[error] {final_event.get('message', 'Unknown error')}"
    return f"{header}\n\n(no assistant text returned)"


def _render_permission_event(event: dict[str, Any]) -> str:
    title = str(event.get("title") or event.get("reason") or "permission request")
    if event.get("blocked"):
        return f"[permission_denied] {title}\nDenied automatically by the safety policy. No response is needed."
    options = event.get("options") or []
    rendered: list[str] = []
    for opt in options:
        if isinstance(opt, dict):
            name = str(opt.get("title") or opt.get("name") or opt.get("optionId") or "option")
            option_id = str(opt.get("optionId") or opt.get("option_id") or "")
            rendered.append(f"{name} ({option_id})" if option_id else name)
    lines = [f"[permission_request] {title}"]
    if rendered:
        lines.append(f"options: {', '.join(rendered)}")
    return "\n".join(lines)
