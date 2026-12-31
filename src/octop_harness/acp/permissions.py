"""ACP permission handling."""

from __future__ import annotations

import shlex
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from octop_harness.acp.models import SuspendedPermission

_PATH_INPUT_KEYS = ("path", "file_path", "filePath", "target", "destination")
_DISPLAYED_PATHS = 5
_SHELL_OPERATOR_CHARS = frozenset("();<>|&")
_SHELLS = frozenset({"sh", "bash", "zsh", "dash", "ksh", "fish"})
_ELEVATING_WRAPPERS = frozenset({"sudo", "doas"})
_WRAPPERS = _ELEVATING_WRAPPERS | {"env", "nohup", "time", "command", "exec"}
_SUDO_VALUE_FLAGS = frozenset({"-u", "-g", "-h", "-p", "-C", "-D", "-R", "-T", "-U"})
_ROOT_TARGETS = frozenset({"/", "/.", "/..", "~", "$HOME", "${HOME}"})
_MAX_SHELL_DEPTH = 2


def _shell_tokens(text: str) -> list[str]:
    # Newlines and backticks start a new command just like ``;`` does.
    lexer = shlex.shlex(text.replace("\n", " ; ").replace("`", " ; "), posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    lexer.commenters = ""
    try:
        return list(lexer)
    except ValueError:
        # Unbalanced quotes: still look at the words rather than give up.
        return text.split()


def _is_assignment(token: str) -> bool:
    name, sep, _value = token.partition("=")
    return bool(sep) and name.isidentifier()


def _strip_wrappers(argv: list[str]) -> tuple[list[str], bool]:
    """Drop ``VAR=x``, ``sudo -u root`` and similar prefixes. True when elevated."""
    elevated = False
    rest = list(argv)
    while rest:
        head = rest[0]
        if _is_assignment(head):
            rest = rest[1:]
            continue
        name = head.rsplit("/", 1)[-1].lower()
        if name not in _WRAPPERS:
            break
        elevated = elevated or name in _ELEVATING_WRAPPERS
        rest = rest[1:]
        while rest and rest[0].startswith("-"):
            takes_value = rest[0] in _SUDO_VALUE_FLAGS
            rest = rest[2:] if takes_value else rest[1:]
    return rest, elevated


def _inline_script(argv: list[str]) -> str | None:
    """The script of ``sh -c '...'`` / ``bash -lc '...'``."""
    for index, token in enumerate(argv[1:], start=1):
        if token.startswith("-") and not token.startswith("--") and "c" in token:
            return argv[index + 1] if index + 1 < len(argv) else None
    return None


def _simple_commands(text: str, depth: int = 0, elevated: bool = False) -> Iterator[tuple[list[str], bool]]:
    """Yield ``(argv, elevated)`` for each command in a shell line."""
    current: list[str] = []
    segments: list[list[str]] = []
    for token in _shell_tokens(text):
        if token and set(token) <= _SHELL_OPERATOR_CHARS:
            segments.append(current)
            current = []
        else:
            current.append(token)
    segments.append(current)
    for segment in segments:
        argv, raised = _strip_wrappers(segment)
        if not argv:
            continue
        name = argv[0].rsplit("/", 1)[-1].lower()
        script = _inline_script(argv) if name in _SHELLS and depth < _MAX_SHELL_DEPTH else None
        if script is not None:
            yield from _simple_commands(script, depth + 1, elevated or raised)
            continue
        yield argv, elevated or raised


def _recursive_rm_targets(argv: list[str]) -> list[str] | None:
    """Targets of a recursive ``rm``; None when the command does not recurse."""
    recursive = False
    targets: list[str] = []
    only_targets = False
    for arg in argv[1:]:
        if only_targets or not arg.startswith("-") or arg == "-":
            targets.append(arg)
        elif arg == "--":
            only_targets = True
        elif arg.startswith("--"):
            recursive = recursive or arg == "--recursive"
        else:
            recursive = recursive or "r" in arg.lower()
    return targets if recursive else None


class ACPPermissionAdapter:
    def __init__(self, cwd: str) -> None:
        self.cwd = str(Path(cwd).expanduser().resolve())

    def build_suspended_permission(
        self,
        *,
        runner: str,
        tool_call: Any,
        options: list[Any],
    ) -> SuspendedPermission:
        tool_call_payload = self._tool_call_payload(tool_call)
        option_payloads: list[dict[str, Any]] = []
        for option in options:
            payload = self._option_payload(option)
            if payload is not None:
                option_payloads.append(payload)
        return SuspendedPermission(
            payload={"toolCall": tool_call_payload, "options": option_payloads},
            options=option_payloads,
            runner=runner,
            tool_name=self._tool_name(tool_call_payload),
            tool_kind=self._tool_kind(tool_call_payload),
            target=self._target(tool_call_payload),
            action=self._action(tool_call_payload),
            summary=self._summary(tool_call_payload),
            command=self._command(tool_call_payload),
            paths=self._paths(tool_call_payload),
            requires_user_confirmation=True,
            tool_call_id=self._tool_call_id(tool_call_payload),
        )

    def resolve_option_by_id(
        self,
        options: list[Any],
        option_id: str,
    ) -> dict[str, Any] | None:
        key = option_id.strip()
        if not key:
            return None
        for opt in options:
            if not isinstance(opt, dict):
                continue
            candidate = str(opt.get("optionId") or opt.get("option_id") or "").strip()
            if candidate == key:
                return opt
        return None

    def selected_response(self, option: dict[str, Any] | None) -> Any:
        from acp.schema import AllowedOutcome, RequestPermissionResponse

        if option is None:
            return self.cancelled_response()
        option_id = str(option.get("optionId") or option.get("option_id") or "selected")
        return RequestPermissionResponse(
            outcome=AllowedOutcome(option_id=option_id, outcome="selected"),
        )

    def cancelled_response(self) -> Any:
        from acp.schema import DeniedOutcome, RequestPermissionResponse

        return RequestPermissionResponse(outcome=DeniedOutcome(outcome="cancelled"))

    def is_hard_blocked(self, tool_call: Any) -> bool:
        return self._is_hard_blocked(self._tool_call_payload(tool_call))

    def _tool_call_payload(self, tool_call: Any) -> dict[str, Any]:
        if isinstance(tool_call, dict):
            return dict(tool_call)
        model_dump = getattr(tool_call, "model_dump", None)
        if callable(model_dump):
            data = model_dump(by_alias=True, exclude_none=True)
            if isinstance(data, dict):
                return data
        return {}

    def _option_payload(self, option: Any) -> dict[str, Any] | None:
        if isinstance(option, dict):
            return dict(option)
        model_dump = getattr(option, "model_dump", None)
        if callable(model_dump):
            data = model_dump(by_alias=True, exclude_none=True)
            if isinstance(data, dict):
                return data
        return None

    def _tool_call_id(self, tool_call: dict[str, Any]) -> str:
        raw = tool_call.get("toolCallId") or tool_call.get("tool_call_id")
        return raw.strip() if isinstance(raw, str) else ""

    def _tool_name(self, tool_call: dict[str, Any]) -> str:
        title = tool_call.get("title")
        if isinstance(title, str) and title.strip():
            return title.strip()
        return "external-agent"

    def _tool_kind(self, tool_call: dict[str, Any]) -> str:
        kind = tool_call.get("kind")
        if isinstance(kind, str) and kind.strip():
            return kind.strip().lower()
        return "other"

    def _action(self, tool_call: dict[str, Any]) -> str | None:
        kind = tool_call.get("kind")
        if isinstance(kind, str) and kind.strip():
            return kind.strip().lower()
        return None

    def _summary(self, tool_call: dict[str, Any]) -> str | None:
        title = tool_call.get("title")
        if isinstance(title, str) and title.strip():
            return title.strip()
        return None

    def _command(self, tool_call: dict[str, Any]) -> str | None:
        raw_input = tool_call.get("rawInput") or tool_call.get("raw_input")
        if not isinstance(raw_input, dict):
            return None
        command = raw_input.get("command")
        argv = raw_input.get("args") or raw_input.get("argv")
        extra = [str(item) for item in argv if str(item).strip()] if isinstance(argv, list) else []
        if isinstance(command, list):
            # Codex-style argv: quote it so ``sh -c '<script>'`` stays one argument.
            parts = [str(item) for item in command if str(item).strip()]
            return shlex.join([*parts, *extra]) if parts else None
        if isinstance(command, str) and command.strip():
            return " ".join([command.strip(), shlex.join(extra)]) if extra else command.strip()
        if extra:
            return " ".join(item.strip() for item in extra)
        return None

    def _all_paths(self, tool_call: dict[str, Any]) -> list[str]:
        paths: list[str] = []
        seen: set[str] = set()

        def add_path(value: Any) -> None:
            if not isinstance(value, str):
                return
            text = value.strip()
            if not text or text in seen:
                return
            seen.add(text)
            paths.append(text)

        for location in tool_call.get("locations") or []:
            if isinstance(location, dict):
                add_path(location.get("path"))

        for content in tool_call.get("content") or []:
            if isinstance(content, dict) and content.get("type") == "diff":
                add_path(content.get("path"))

        raw_input = tool_call.get("rawInput") or tool_call.get("raw_input")
        if isinstance(raw_input, dict):
            for key in _PATH_INPUT_KEYS:
                add_path(raw_input.get(key))

        return paths

    def _paths(self, tool_call: dict[str, Any]) -> list[str]:
        """Paths shown on the approval card. The safety check reads all of them."""
        return self._all_paths(tool_call)[:_DISPLAYED_PATHS]

    def _target(self, tool_call: dict[str, Any]) -> str | None:
        paths = self._paths(tool_call)
        if len(paths) == 1:
            return self._display_path(paths[0])
        if len(paths) > 1:
            return f"{len(paths)} files"
        command = self._command(tool_call)
        if command:
            return command
        return self._summary(tool_call)

    def _display_path(self, value: str) -> str:
        try:
            path = Path(value).expanduser()
            cwd_path = Path(self.cwd)
            if path.is_absolute():
                try:
                    return str(path.resolve().relative_to(cwd_path))
                except ValueError:
                    return str(path)
            return value
        except (OSError, RuntimeError, ValueError):
            return value

    def _outside_workspace(self, value: str) -> bool:
        """True when ``value`` resolves outside the session directory, or cannot be resolved."""
        try:
            candidate = Path(value).expanduser()
            if not candidate.is_absolute():
                candidate = Path(self.cwd) / candidate
            resolved = candidate.resolve()
        except (OSError, RuntimeError, ValueError):
            return True
        # Compare by path component: ``/ws-secrets`` is not inside ``/ws``.
        return not resolved.is_relative_to(self.cwd)

    def _is_destructive(self, command: str) -> bool:
        """Commands denied in every permission mode.

        ``mkfs``, ``dd if=``, any recursive ``rm`` under ``sudo``, and a
        recursive ``rm`` of the filesystem root, the home directory or a path
        outside the session directory. Arguments are parsed, so spacing, flag
        order and ``sh -c`` wrappers do not change the answer.
        """
        for argv, elevated in _simple_commands(command):
            name = argv[0].rsplit("/", 1)[-1].lower()
            if name == "mkfs" or name.startswith("mkfs."):
                return True
            if name == "dd" and any(arg.startswith("if=") for arg in argv[1:]):
                return True
            if name != "rm":
                continue
            targets = _recursive_rm_targets(argv)
            if targets is None:
                continue
            if elevated:
                return True
            for target in targets:
                # ``dir/*`` is judged by ``dir``; a bare ``*`` is the session directory itself.
                bare = target.rstrip("*")
                if not bare:
                    continue
                if (bare.rstrip("/") or "/") in _ROOT_TARGETS or self._outside_workspace(bare):
                    return True
        return False

    def _is_hard_blocked(self, tool_call: dict[str, Any]) -> bool:
        command = self._command(tool_call)
        if command and self._is_destructive(command):
            return True
        return any(self._outside_workspace(path) for path in self._all_paths(tool_call))
