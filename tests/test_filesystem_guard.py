"""Tests for FilesystemGuardMiddleware (execution-backend path policy)."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from deepagents.middleware.filesystem import (
    ExecuteSchema,
    FilesystemPermission,
    GlobSchema,
    ReadFileSchema,
    ReadVideoFileSchema,
)
from langchain.agents.middleware import ModelRequest, ModelResponse
from langchain_core.messages import ToolMessage
from langchain_core.tools import StructuredTool
from langgraph.prebuilt.tool_node import ToolCallRequest

from octop_harness.middleware.filesystem_guard import (
    FilesystemGuardMiddleware,
    filesystem_guard_block_reason,
    unbounded_glob_block_reason,
)


def test_basename_glob_requires_an_explicit_path() -> None:
    for pattern in ("*", "**", "**/*", " * ", "*.md"):
        reason = unbounded_glob_block_reason("glob", {"pattern": pattern})
        assert reason is not None
        assert "explicit path" in reason
    assert unbounded_glob_block_reason("glob", {"pattern": "*", "path": "/"}) is None
    assert unbounded_glob_block_reason("glob", {"pattern": "*", "path": "//"}) is None
    assert unbounded_glob_block_reason("glob", {"pattern": "**/*.md"}) is None
    assert unbounded_glob_block_reason("glob", {"pattern": "src/**/*.py"}) is None


def test_allows_glob_anchored_to_a_directory() -> None:
    assert unbounded_glob_block_reason("glob", {"pattern": "*", "path": "."}) is None
    assert unbounded_glob_block_reason("glob", {"pattern": "*.md", "path": "."}) is None
    assert unbounded_glob_block_reason("ls", {"pattern": "*"}) is None


def test_relative_glob_stays_in_workspace_and_root_is_explicit(tmp_path: Path) -> None:
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()

    def resolve_path(path: str) -> str:
        if path == ".":
            return str(workspace_root)
        if path == "/":
            return str(tmp_path)
        return str((workspace_root / path).resolve())

    workspace = SimpleNamespace(resolve_path=resolve_path)
    assert unbounded_glob_block_reason("glob", {"pattern": "*", "path": "."}, workspace=workspace) is None
    assert unbounded_glob_block_reason("glob", {"pattern": "*.md", "path": "."}, workspace=workspace) is None
    assert unbounded_glob_block_reason("glob", {"pattern": "*", "path": "/"}, workspace=workspace) is None
    escaped = unbounded_glob_block_reason("glob", {"pattern": "*", "path": "../secret"}, workspace=workspace)
    assert escaped is not None
    assert "leaves the workspace" in escaped


def test_guard_rejects_root_glob_before_the_tool_runs() -> None:
    request = ToolCallRequest(
        tool_call={"name": "glob", "args": {"pattern": "*"}, "id": "call-1"},
        tool=None,
        state={},
        runtime=None,  # type: ignore[arg-type]
    )

    def handler(_request: ToolCallRequest) -> None:
        raise AssertionError("glob should not run")

    result = FilesystemGuardMiddleware().wrap_tool_call(request, handler)
    assert result.status == "error"
    assert "explicit path" in str(result.content)


def test_relative_file_path_defaults_to_workspace_before_upstream_tool() -> None:
    request = ToolCallRequest(
        tool_call={"name": "read_file", "args": {"file_path": "docs/guide.md"}, "id": "call-1"},
        tool=None,
        state={},
        runtime=None,  # type: ignore[arg-type]
    )
    seen: dict[str, object] = {}

    def handler(item: ToolCallRequest) -> ToolMessage:
        seen.update(item.tool_call["args"])
        return ToolMessage(content="ok", tool_call_id="call-1")

    FilesystemGuardMiddleware(workspace_dir="/agent/workspace").wrap_tool_call(request, handler)
    assert seen == {"file_path": "/agent/workspace/docs/guide.md"}


def test_base_dir_resolves_a_document_relative_file_without_persisting_cwd() -> None:
    request = ToolCallRequest(
        tool_call={
            "name": "read_file",
            "args": {"file_path": "references/sources.md", "base_dir": "/agent/.octop/skills/daily-hot-news"},
            "id": "call-1",
        },
        tool=None,
        state={},
        runtime=None,  # type: ignore[arg-type]
    )
    seen: dict[str, object] = {}

    def handler(item: ToolCallRequest) -> ToolMessage:
        seen.update(item.tool_call["args"])
        return ToolMessage(content="ok", tool_call_id="call-1")

    FilesystemGuardMiddleware(workspace_dir="/agent/workspace").wrap_tool_call(request, handler)
    assert seen == {"file_path": "/agent/.octop/skills/daily-hot-news/references/sources.md"}


def test_glob_without_a_root_stays_in_workspace() -> None:
    request = ToolCallRequest(
        tool_call={"name": "glob", "args": {"pattern": "**/fetch_dailyhot.mjs"}, "id": "call-1"},
        tool=None,
        state={},
        runtime=None,  # type: ignore[arg-type]
    )
    seen: dict[str, object] = {}

    def handler(item: ToolCallRequest) -> ToolMessage:
        seen.update(item.tool_call["args"])
        return ToolMessage(content="ok", tool_call_id="call-1")

    FilesystemGuardMiddleware(workspace_dir="/agent/workspace").wrap_tool_call(request, handler)
    assert seen == {"pattern": "**/fetch_dailyhot.mjs", "path": "/agent/workspace"}


def test_execute_cwd_is_consumed_before_the_upstream_schema() -> None:
    request = ToolCallRequest(
        tool_call={
            "name": "execute",
            "args": {"command": "node scripts/fetch_dailyhot.mjs weibo", "cwd": "/agent/.octop/skills/daily-hot-news"},
            "id": "call-1",
        },
        tool=None,
        state={},
        runtime=None,  # type: ignore[arg-type]
    )
    seen: dict[str, object] = {}

    def handler(item: ToolCallRequest) -> ToolMessage:
        seen.update(item.tool_call["args"])
        return ToolMessage(content="ok", tool_call_id="call-1")

    FilesystemGuardMiddleware(workspace_dir="/agent/workspace").wrap_tool_call(request, handler)
    assert seen == {"command": "cd -- /agent/.octop/skills/daily-hot-news && node scripts/fetch_dailyhot.mjs weibo"}


def _sandbox_workspace(**backend_attrs: object) -> SimpleNamespace:
    return SimpleNamespace(backend=SimpleNamespace(sandbox_fs=True, **backend_attrs))


def test_sandbox_relative_path_stays_on_the_virtual_root() -> None:
    request = ToolCallRequest(
        tool_call={"name": "read_file", "args": {"file_path": "docs/guide.md"}, "id": "call-1"},
        tool=None,
        state={},
        runtime=None,  # type: ignore[arg-type]
    )
    seen: dict[str, object] = {}

    def handler(item: ToolCallRequest) -> ToolMessage:
        seen.update(item.tool_call["args"])
        return ToolMessage(content="ok", tool_call_id="call-1")

    FilesystemGuardMiddleware(
        workspace_dir="/home/wally/.octop/agents/Q6084B",
        workspace=_sandbox_workspace(),  # type: ignore[arg-type]
    ).wrap_tool_call(request, handler)
    assert seen == {"file_path": "/docs/guide.md"}


def test_sandbox_base_dir_stays_virtual_until_the_backend_maps_it() -> None:
    request = ToolCallRequest(
        tool_call={
            "name": "read_file",
            "args": {
                "file_path": "references/sources.md",
                "base_dir": "/.octop/skills/daily-hot-news",
            },
            "id": "call-1",
        },
        tool=None,
        state={},
        runtime=None,  # type: ignore[arg-type]
    )
    seen: dict[str, object] = {}

    def handler(item: ToolCallRequest) -> ToolMessage:
        seen.update(item.tool_call["args"])
        return ToolMessage(content="ok", tool_call_id="call-1")

    FilesystemGuardMiddleware(
        workspace_dir="/home/wally/.octop/agents/Q6084B",
        workspace=_sandbox_workspace(),  # type: ignore[arg-type]
    ).wrap_tool_call(request, handler)
    assert seen == {"file_path": "/.octop/skills/daily-hot-news/references/sources.md"}


def test_sandbox_glob_without_a_root_uses_the_virtual_workspace() -> None:
    request = ToolCallRequest(
        tool_call={"name": "glob", "args": {"pattern": "**/fetch_dailyhot.mjs"}, "id": "call-1"},
        tool=None,
        state={},
        runtime=None,  # type: ignore[arg-type]
    )
    seen: dict[str, object] = {}

    def handler(item: ToolCallRequest) -> ToolMessage:
        seen.update(item.tool_call["args"])
        return ToolMessage(content="ok", tool_call_id="call-1")

    FilesystemGuardMiddleware(
        workspace_dir="/home/wally/.octop/agents/Q6084B",
        workspace=_sandbox_workspace(),  # type: ignore[arg-type]
    ).wrap_tool_call(request, handler)
    assert seen == {"pattern": "**/fetch_dailyhot.mjs", "path": "/"}


def test_execute_cwd_uses_the_sandbox_shell_path() -> None:
    request = ToolCallRequest(
        tool_call={
            "name": "execute",
            "args": {
                "command": "node scripts/fetch_dailyhot.mjs weibo",
                "cwd": "/.octop/skills/daily-hot-news",
            },
            "id": "call-1",
        },
        tool=None,
        state={},
        runtime=None,  # type: ignore[arg-type]
    )
    seen: dict[str, object] = {}

    def handler(item: ToolCallRequest) -> ToolMessage:
        seen.update(item.tool_call["args"])
        return ToolMessage(content="ok", tool_call_id="call-1")

    def shell_path(path: str) -> str:
        if path == "/.octop/skills/daily-hot-news":
            return "/workspace/.octop/skills/daily-hot-news"
        return path

    FilesystemGuardMiddleware(
        workspace_dir="/home/wally/.octop/agents/Q6084B",
        workspace=_sandbox_workspace(shell_path=shell_path),  # type: ignore[arg-type]
    ).wrap_tool_call(request, handler)
    assert seen == {
        "command": "cd -- /workspace/.octop/skills/daily-hot-news && node scripts/fetch_dailyhot.mjs weibo",
    }


def _schema_tool(name: str, schema: type, func: object) -> StructuredTool:
    return StructuredTool.from_function(
        name=name,
        description=name,
        func=func,  # type: ignore[arg-type]
        args_schema=schema,
    )


def _json_schema(tool: StructuredTool) -> dict[str, object]:
    raw = tool.tool_call_schema
    assert not isinstance(raw, dict)
    return raw.model_json_schema()


def test_model_request_advertises_relative_paths_and_document_base() -> None:
    read_file = _schema_tool(
        "read_file",
        ReadFileSchema,
        lambda file_path, offset=0, limit=100: file_path,
    )
    read_video = _schema_tool(
        "read_file",
        ReadVideoFileSchema,
        lambda file_path, offset=0, limit=100: file_path,
    )
    execute = _schema_tool(
        "execute",
        ExecuteSchema,
        lambda command, timeout=None: command,
    )
    glob = _schema_tool(
        "glob",
        GlobSchema,
        lambda pattern, path=None: pattern,
    )
    other = _schema_tool("current_time", ReadFileSchema, lambda file_path, offset=0, limit=100: file_path)
    request = ModelRequest(model=object(), messages=[], tools=[read_file, read_video, execute, glob, other])  # type: ignore[arg-type]
    seen: list[ModelRequest] = []

    def handler(item: ModelRequest) -> ModelResponse:
        seen.append(item)
        return ModelResponse(result=[])

    FilesystemGuardMiddleware().wrap_model_call(request, handler)

    assert len(seen) == 1
    advertised = seen[0].tools
    assert advertised[4] is other
    read_schema = _json_schema(advertised[0])
    video_schema = _json_schema(advertised[1])
    execute_schema = _json_schema(advertised[2])
    glob_schema = _json_schema(advertised[3])
    assert "base_dir" in read_schema["properties"]
    assert "base_dir" in video_schema["properties"]
    assert "relative" in str(read_schema["properties"]["file_path"]["description"])
    assert "Must be absolute" not in str(read_schema["properties"]["file_path"]["description"])
    assert "seconds" in str(video_schema["properties"]["offset"]["description"])
    assert "cwd" in execute_schema["properties"]
    assert "base_dir" in glob_schema["properties"]
    assert "base_dir" not in _json_schema(read_file)["properties"]
    assert "cwd" not in _json_schema(execute)["properties"]


def test_blocks_read_on_denied_sensitive_path() -> None:
    permissions = [
        FilesystemPermission(
            operations=["read", "write"],
            paths=["/etc/**"],
            mode="deny",
        )
    ]
    reason = filesystem_guard_block_reason(
        permissions,
        tool_name="read_file",
        params={"file_path": "/etc/passwd"},
    )
    assert reason is not None
    assert "permission denied" in reason
    assert "/etc/passwd" in reason


def test_allows_read_outside_denied_prefix() -> None:
    permissions = [
        FilesystemPermission(
            operations=["read", "write"],
            paths=["/etc/**"],
            mode="deny",
        )
    ]
    assert (
        filesystem_guard_block_reason(
            permissions,
            tool_name="read_file",
            params={"file_path": "/workspace/SOUL.md"},
        )
        is None
    )


def test_blocks_write_file_tool() -> None:
    permissions = [
        FilesystemPermission(
            operations=["write"],
            paths=["/**/.env"],
            mode="deny",
        )
    ]
    reason = filesystem_guard_block_reason(
        permissions,
        tool_name="write_file",
        params={"file_path": "/home/user/project/.env"},
    )
    assert reason is not None
    assert "write" in reason


def test_blocks_ls_on_denied_directory_root() -> None:
    """``/etc/**`` must also deny listing the directory itself (``ls /etc``)."""
    permissions = [
        FilesystemPermission(
            operations=["read", "write"],
            paths=["/etc/**"],
            mode="deny",
        )
    ]
    reason = filesystem_guard_block_reason(
        permissions,
        tool_name="ls",
        params={"path": "/etc"},
    )
    assert reason is not None
    assert "permission denied" in reason


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS /etc → /private/etc alias")
def test_blocks_ls_on_macos_private_etc_alias() -> None:
    """macOS ``/etc`` → ``/private/etc``; deny rules must cover the real path."""
    permissions = [
        FilesystemPermission(
            operations=["read", "write"],
            paths=["/etc/**"],
            mode="deny",
        )
    ]
    reason = filesystem_guard_block_reason(
        permissions,
        tool_name="ls",
        params={"path": "/private/etc"},
    )
    assert reason is not None
    assert "permission denied" in reason


def _capture_tool(mw: FilesystemGuardMiddleware, name: str, args: dict[str, object], call_id: str) -> dict[str, object]:
    seen: dict[str, object] = {}
    req = ToolCallRequest(
        tool_call={"name": name, "args": args, "id": call_id},
        tool=None,
        state={},
        runtime=None,  # type: ignore[arg-type]
    )

    def _handler(item: ToolCallRequest) -> ToolMessage:
        seen.update(item.tool_call["args"])
        return ToolMessage(content="ok", tool_call_id=call_id)

    mw.wrap_tool_call(req, _handler)
    return seen


def test_turn_workspace_cwd_overrides_relative_paths_and_execute_cwd(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "langgraph.config.get_config",
        lambda: {"configurable": {"workspace_cwd": "/Users/dev/my-project"}},
    )
    mw = FilesystemGuardMiddleware(workspace_dir="/agent/home")

    # Relative read_file resolves against workspace_cwd
    assert _capture_tool(mw, "read_file", {"file_path": "src/app.py"}, "c1") == {
        "file_path": "/Users/dev/my-project/src/app.py"
    }

    # Absolute path to Agent Home inbound/ remains untouched
    assert _capture_tool(mw, "read_file", {"file_path": "/agent/home/inbound/doc.pdf"}, "c2") == {
        "file_path": "/agent/home/inbound/doc.pdf"
    }

    # Omitted glob root defaults to workspace_cwd
    assert _capture_tool(mw, "glob", {"pattern": "**/*.ts"}, "c3") == {
        "pattern": "**/*.ts",
        "path": "/Users/dev/my-project",
    }

    # execute without explicit cwd runs inside workspace_cwd
    assert _capture_tool(mw, "execute", {"command": "git status"}, "c4") == {
        "command": "cd -- /Users/dev/my-project && git status"
    }

    # execute with explicit cwd still wins
    assert _capture_tool(mw, "execute", {"command": "ls", "cwd": "/tmp"}, "c5") == {"command": "cd -- /tmp && ls"}


def test_turn_workspace_cwd_ignored_for_sandbox_fs_and_mapped_for_bwrap(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    root = tmp_path / "jail"
    proj = root / "repos" / "app"
    proj.mkdir(parents=True)
    monkeypatch.setattr(
        "langgraph.config.get_config",
        lambda: {"configurable": {"workspace_cwd": str(proj)}},
    )

    sandbox_ws = SimpleNamespace(backend=SimpleNamespace(sandbox_fs=True, sandbox_workspace_dir="/workspace"))
    mw_sandbox = FilesystemGuardMiddleware(workspace_dir="/agent/home", workspace=sandbox_ws)  # type: ignore[arg-type]
    assert mw_sandbox._relative_root() == "/workspace"

    # Docker / OpenSandbox / e2b_compat set sandbox_fs=True (with or without sandbox_workspace_dir).
    e2b_like_ws = SimpleNamespace(backend=SimpleNamespace(sandbox_fs=True))
    mw_e2b = FilesystemGuardMiddleware(workspace_dir="/agent/home", workspace=e2b_like_ws)  # type: ignore[arg-type]
    assert mw_e2b._turn_workspace_cwd() is None
    assert mw_e2b._relative_root() == "/"

    bwrap_ws = SimpleNamespace(backend=SimpleNamespace(virtual_tool_root=True))
    mw_bwrap = FilesystemGuardMiddleware(
        root_dir=root,
        workspace_dir="/.octop/workspaces/agent1",
        workspace=bwrap_ws,  # type: ignore[arg-type]
    )
    assert mw_bwrap._relative_root() == "/repos/app"


def test_local_shell_handles_workspace_cwd_without_cd_prefix(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from deepagents.backends import CompositeBackend

    from octop_harness.backends.local_shell import HarnessLocalShellBackend
    from octop_harness.working_dir import WORKING_DIR_KEY, TurnWorkingDir

    agent_home = tmp_path / "agent"
    project = tmp_path / "my project"
    working = tmp_path / "working dir"
    agent_home.mkdir()
    project.mkdir()
    working.mkdir()

    backend = HarnessLocalShellBackend(root_dir=tmp_path, workspace_dir=agent_home, virtual_mode=True)
    ws = SimpleNamespace(backend=backend)
    mw = FilesystemGuardMiddleware(workspace_dir=str(agent_home), workspace=ws)  # type: ignore[arg-type]

    monkeypatch.setattr(
        "langgraph.config.get_config",
        lambda: {"configurable": {"workspace_cwd": str(project)}},
    )

    assert _capture_tool(mw, "execute", {"command": "git status"}, "c-local") == {"command": "git status"}
    assert backend._host_execute_cwd() == project

    # CompositeBackend wrapping HarnessLocalShellBackend also skips `cd --`
    composite_ws = SimpleNamespace(backend=CompositeBackend(default=backend, routes={}))
    mw_composite = FilesystemGuardMiddleware(
        workspace_dir=str(agent_home),
        workspace=composite_ws,  # type: ignore[arg-type]
    )
    assert _capture_tool(mw_composite, "execute", {"command": "echo hi"}, "c-comp") == {"command": "echo hi"}

    # Explicit working_dir still takes precedence over workspace_cwd
    monkeypatch.setattr(
        "langgraph.config.get_config",
        lambda: {
            "configurable": {
                "workspace_cwd": str(project),
                WORKING_DIR_KEY: TurnWorkingDir(path=str(working), tool_root=str(working), exists=True).as_config(),
            }
        },
    )
    assert backend._host_execute_cwd() == working


@pytest.mark.parametrize("wrapper", ["mounted", "plain"])
def test_wrapped_bwrap_does_not_handle_workspace_cwd_natively(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    wrapper: str,
) -> None:
    from deepagents.backends import CompositeBackend

    from octop_harness.backends.bwrap_shell import BubbledLocalShellBackend
    from octop_harness.backends.composite import MountedCompositeBackend

    agent_home = tmp_path / "agent"
    project = tmp_path / "project"
    agent_home.mkdir()
    project.mkdir()
    jail = BubbledLocalShellBackend(root_dir=tmp_path, workspace_dir=agent_home, bwrap_path="/usr/bin/bwrap")
    composite = MountedCompositeBackend if wrapper == "mounted" else CompositeBackend
    mw = FilesystemGuardMiddleware(
        root_dir=str(tmp_path),
        workspace_dir=str(agent_home),
        workspace=SimpleNamespace(backend=composite(default=jail, routes={})),  # type: ignore[arg-type]
    )
    monkeypatch.setattr(
        "langgraph.config.get_config",
        lambda: {"configurable": {"workspace_cwd": str(project)}},
    )

    # The jail ignores ``workspace_cwd``, so the guard must still emit the ``cd``.
    assert mw._handles_workspace_cwd_natively() is False
    assert _capture_tool(mw, "execute", {"command": "pwd"}, "c-jail") == {"command": f"cd -- {project} && pwd"}


def test_wrapped_bwrap_keeps_workspace_relative_reads(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from octop_harness.backends.bwrap_shell import BubbledLocalShellBackend
    from octop_harness.backends.composite import MountedCompositeBackend

    agent_home = tmp_path / ".octop" / "workspaces" / "a1"
    agent_home.mkdir(parents=True)
    jail = BubbledLocalShellBackend(root_dir=tmp_path, workspace_dir=agent_home, bwrap_path="/usr/bin/bwrap")
    mw = FilesystemGuardMiddleware(
        root_dir=str(tmp_path),
        workspace_dir="/.octop/workspaces/a1",
        workspace=SimpleNamespace(backend=MountedCompositeBackend(default=jail, routes={})),  # type: ignore[arg-type]
    )
    monkeypatch.setattr("langgraph.config.get_config", lambda: {"configurable": {}})

    # No project bound: relative paths stay in the agent's own workspace.
    assert _capture_tool(mw, "read_file", {"file_path": "note.txt"}, "c-read") == {
        "file_path": "/.octop/workspaces/a1/note.txt"
    }
