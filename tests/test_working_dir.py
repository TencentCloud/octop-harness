"""A request's ``working_dir``: the shell and the model's relative paths move there, the agent's own files do not."""

from __future__ import annotations

import contextlib
import os
import threading
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from deepagents.backends import FilesystemBackend, LocalShellBackend, StateBackend
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.prebuilt.tool_node import ToolCallRequest

from octop_harness.agent import HarnessAgent
from octop_harness.backends import BubbledLocalShellBackend, HarnessLocalShellBackend, MountedCompositeBackend
from octop_harness.backends.workspace import BackendWorkspace, is_workspace_owned_relative_path
from octop_harness.config import HarnessAgentConfig
from octop_harness.context_usage import message_content_text
from octop_harness.middleware.filesystem_guard import FilesystemGuardMiddleware
from octop_harness.request import ChatRequest
from octop_harness.working_dir import (
    WORKING_DIR_KEY,
    TurnWorkingDir,
    backend_working_dir_problem,
    current_working_dir,
    turn_working_dir,
)

# The agent-facing workspace path of a backend that mounts a directory as its ``/``.
_WORKSPACE = "/.octop/workspaces/expert"
# Works in both ``sh`` and ``cmd``; the file it leaves shows where the command ran.
_TOUCH = "echo ran > from_shell.txt"


class _Layout:
    """A storage root holding the expert's workspace and an IDE project side by side."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.workspace = root / ".octop" / "workspaces" / "expert"
        self.project = root / "project"
        self.workspace.mkdir(parents=True)
        self.project.mkdir()
        # The real host shell, never the bubblewrap jail a Linux host may pick for a spec.
        self.backend = HarnessLocalShellBackend(root_dir=root, workspace_dir=self.workspace, virtual_mode=True)
        self.files = BackendWorkspace(self.backend, self.workspace, system_files_path=".octop")

    def working_dir(self, *, exists: bool = True) -> dict[str, Any]:
        return TurnWorkingDir(path=str(self.project), tool_root="/project", exists=exists).as_config()

    def guard(self, *, protect_user_memory: bool = False) -> FilesystemGuardMiddleware:
        return FilesystemGuardMiddleware(
            root_dir=self.root,
            workspace_dir=_WORKSPACE,
            workspace=self.files,
            protect_user_memory=protect_user_memory,
            workspace_documents=("IDENTITY.md", "BOOTSTRAP.md"),
        )


@pytest.fixture
def layout(tmp_path: Path) -> _Layout:
    return _Layout(tmp_path)


def _call(
    layout: _Layout,
    name: str,
    args: dict[str, Any],
    working_dir: dict[str, Any] | None,
    *,
    guard: FilesystemGuardMiddleware | None = None,
) -> tuple[dict[str, Any], str]:
    """Run one model tool call through the guard into the real backend, inside a graph-style config."""
    seen: dict[str, Any] = {}

    def handler(request: ToolCallRequest) -> ToolMessage:
        call_args = request.tool_call["args"]
        seen.update(call_args)
        backend = layout.backend
        if name == "execute":
            output = str(backend.execute(call_args["command"]).output)
        elif name == "write_file":
            output = backend.write(call_args["file_path"], call_args["content"]).error or "written"
        elif name == "read_file":
            result = backend.read(call_args["file_path"])
            output = result.error or str((result.file_data or {}).get("content", ""))
        else:
            output = "ok"
        return ToolMessage(content=output, name=name, tool_call_id="call-1")

    request = ToolCallRequest(
        tool_call={"name": name, "args": args, "id": "call-1", "type": "tool_call"},
        tool=None,
        state={},
        runtime=None,  # type: ignore[arg-type]
    )
    configurable: dict[str, Any] = {"thread_id": "t"}
    if working_dir is not None:
        configurable[WORKING_DIR_KEY] = working_dir
    active = guard or layout.guard()
    message = RunnableLambda(lambda _: active.wrap_tool_call(request, handler)).invoke(
        None, {"configurable": configurable}
    )
    assert isinstance(message, ToolMessage)
    return seen, str(message.content)


# ---------------------------------------------------------------------------
# Which relative paths stay the agent's own
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "path",
    [
        "SOUL.md",
        "./AGENTS.md",
        "MEMORY.md",
        "USER.md",
        "user.md",
        "PROACTIVE.md",
        "docs/../SOUL.md",
        "IDENTITY.md",
        "skills/pdf/SKILL.md",
        "_builtin_skills",
        "agents/reviewer.md",
        "sessions/2026.jsonl",
        ".env",
        ".bootstrapped",
        "memory.sqlite-wal",
        ".octop",
        ".octop/skills/pdf/SKILL.md",
        ".OCTOP\\skills",
    ],
)
def test_own_relative_paths(path: str) -> None:
    assert is_workspace_owned_relative_path(path, system_files_path=".octop", documents=("IDENTITY.md",))


@pytest.mark.parametrize(
    "path",
    [
        "",
        ".",
        "src/main.py",
        "README.md",
        "docs/SOUL.md",
        "docs/skills/x",
        "generated/report.md",
        "../SOUL.md",
        "skills/../../x",
        "/SOUL.md",
        "~/SOUL.md",
        ".octopus/x",
        "IDENTITY.md.bak",
    ],
)
def test_project_relative_paths(path: str) -> None:
    assert not is_workspace_owned_relative_path(path, system_files_path=".octop", documents=("IDENTITY.md",))


def test_owned_names_for_the_model_match_the_rule(layout: _Layout) -> None:
    names = layout.files.owned_relative_names(documents=("IDENTITY.md",))
    assert {"SOUL.md", "AGENTS.md", "IDENTITY.md", "skills/", ".env", ".octop/"} <= set(names)
    for name in names:
        assert layout.files.owns_relative_path(name.rstrip("/"), documents=("IDENTITY.md",))


# ---------------------------------------------------------------------------
# Shell and file tools, through the guard into the real backend
# ---------------------------------------------------------------------------


def test_shell_runs_in_the_working_directory(layout: _Layout) -> None:
    _call(layout, "execute", {"command": _TOUCH}, layout.working_dir())
    assert (layout.project / "from_shell.txt").is_file()
    assert not (layout.workspace / "from_shell.txt").exists()


def test_shell_runs_in_the_workspace_without_a_working_directory(layout: _Layout) -> None:
    _call(layout, "execute", {"command": _TOUCH}, None)
    assert (layout.workspace / "from_shell.txt").is_file()
    assert not (layout.project / "from_shell.txt").exists()


def test_backend_called_outside_a_graph_run_keeps_the_workspace(layout: _Layout) -> None:
    assert current_working_dir() is None
    layout.backend.execute(_TOUCH)
    assert (layout.workspace / "from_shell.txt").is_file()


@pytest.mark.asyncio
async def test_shell_in_a_worker_thread_still_runs_in_the_working_directory(layout: _Layout) -> None:
    threads: list[int] = []

    def run(_: Any) -> None:
        threads.append(threading.get_ident())
        layout.backend.execute(_TOUCH)

    # A sync step awaited from async code runs in a worker thread, as sync tools do.
    await RunnableLambda(run).ainvoke(None, {"configurable": {WORKING_DIR_KEY: layout.working_dir()}})
    assert threads and threads[0] != threading.get_ident()
    assert (layout.project / "from_shell.txt").is_file()
    assert not (layout.workspace / "from_shell.txt").exists()


@pytest.mark.skipif(os.name != "posix", reason="the guard applies a tool's cwd with a POSIX `cd --` prefix")
def test_relative_shell_cwd_starts_from_the_working_directory_except_for_own_paths(layout: _Layout) -> None:
    (layout.project / "web").mkdir()
    (layout.workspace / "skills" / "pdf").mkdir(parents=True)

    _call(layout, "execute", {"command": _TOUCH, "cwd": "web"}, layout.working_dir())
    assert (layout.project / "web" / "from_shell.txt").is_file()

    _call(layout, "execute", {"command": _TOUCH, "cwd": "skills/pdf"}, layout.working_dir())
    assert (layout.workspace / "skills" / "pdf" / "from_shell.txt").is_file()
    assert not (layout.project / "skills").exists()


def test_relative_write_and_read_land_in_the_working_directory(layout: _Layout) -> None:
    args, _ = _call(layout, "write_file", {"file_path": "src/app.py", "content": "print(1)"}, layout.working_dir())
    assert args["file_path"] == "/project/src/app.py"
    assert (layout.project / "src" / "app.py").read_text(encoding="utf-8") == "print(1)"
    assert not (layout.workspace / "src").exists()

    _, content = _call(layout, "read_file", {"file_path": "./src/app.py"}, layout.working_dir())
    assert "print(1)" in content


def test_search_without_a_path_starts_in_the_working_directory(layout: _Layout) -> None:
    args, _ = _call(layout, "grep", {"pattern": "TODO"}, layout.working_dir())
    assert args["path"] == "/project"
    args, _ = _call(layout, "grep", {"pattern": "TODO"}, None)
    assert args["path"] == _WORKSPACE


def test_absolute_paths_and_base_dir_are_unchanged(layout: _Layout) -> None:
    args, _ = _call(layout, "read_file", {"file_path": f"{_WORKSPACE}/SOUL.md"}, layout.working_dir())
    assert args["file_path"] == f"{_WORKSPACE}/SOUL.md"
    args, _ = _call(
        layout,
        "read_file",
        {"file_path": "references/a.md", "base_dir": f"{_WORKSPACE}/skills/pdf"},
        layout.working_dir(),
    )
    assert args == {"file_path": f"{_WORKSPACE}/skills/pdf/references/a.md"}


@pytest.mark.parametrize(
    ("relative", "stored"),
    [
        ("SOUL.md", "SOUL.md"),
        ("./AGENTS.md", "AGENTS.md"),
        ("IDENTITY.md", "IDENTITY.md"),
        ("BOOTSTRAP.md", "BOOTSTRAP.md"),
        ("skills/pdf/SKILL.md", "skills/pdf/SKILL.md"),
        ("agents/reviewer.md", "agents/reviewer.md"),
        (".octop/skills/pdf/SKILL.md", ".octop/skills/pdf/SKILL.md"),
        (".octop/.bootstrapped", ".octop/.bootstrapped"),
    ],
)
def test_own_files_are_written_to_the_workspace_not_the_project(layout: _Layout, relative: str, stored: str) -> None:
    args, _ = _call(layout, "write_file", {"file_path": relative, "content": "mine"}, layout.working_dir())
    assert args["file_path"] == f"{_WORKSPACE}/{stored}"
    assert (layout.workspace / stored).read_text(encoding="utf-8") == "mine"
    assert list(layout.project.iterdir()) == []


def test_own_file_is_read_from_the_workspace_even_when_the_project_has_the_same_name(layout: _Layout) -> None:
    (layout.workspace / "AGENTS.md").write_text("expert rules", encoding="utf-8")
    (layout.project / "AGENTS.md").write_text("project rules", encoding="utf-8")

    _, own = _call(layout, "read_file", {"file_path": "AGENTS.md"}, layout.working_dir())
    assert "expert rules" in own
    _, project = _call(layout, "read_file", {"file_path": "/project/AGENTS.md"}, layout.working_dir())
    assert "project rules" in project


def test_user_memory_stays_protected_with_a_working_directory(layout: _Layout) -> None:
    guard = layout.guard(protect_user_memory=True)
    for path in ("USER.md", "memory.md"):
        args, content = _call(
            layout, "write_file", {"file_path": path, "content": "x"}, layout.working_dir(), guard=guard
        )
        assert args == {}
        assert "user-maintained memory" in content
    assert list(layout.project.iterdir()) == []
    assert not (layout.workspace / "USER.md").exists()


def test_missing_working_directory_falls_back_to_the_workspace(layout: _Layout) -> None:
    gone = layout.working_dir(exists=False)
    args, _ = _call(layout, "write_file", {"file_path": "notes.txt", "content": "n"}, gone)
    assert args["file_path"] == f"{_WORKSPACE}/notes.txt"
    assert (layout.workspace / "notes.txt").is_file()

    _call(layout, "execute", {"command": _TOUCH}, gone)
    assert (layout.workspace / "from_shell.txt").is_file()
    assert list(layout.project.iterdir()) == []


def test_internal_workspace_resolution_ignores_the_working_directory(layout: _Layout) -> None:
    """Skills, memory and system readers use ``BackendWorkspace``; a working directory must not move them."""
    before = {name: layout.files.resolve_path(name) for name in ("notes.txt", "SOUL.md", "skills/pdf", ".env")}
    sources = (layout.files.skill_paths(), layout.files.memory_paths(include_missing=True))

    def inside(_: Any) -> Any:
        layout.files.write_text("notes.txt", "internal")
        return (
            {name: layout.files.resolve_path(name) for name in before},
            (layout.files.skill_paths(), layout.files.memory_paths(include_missing=True)),
        )

    config = {"configurable": {WORKING_DIR_KEY: layout.working_dir()}}
    assert RunnableLambda(inside).invoke(None, config) == (before, sources)
    assert (layout.workspace / "notes.txt").read_text(encoding="utf-8") == "internal"
    assert list(layout.project.iterdir()) == []


def test_sandbox_style_backend_ignores_a_working_directory(layout: _Layout) -> None:
    """A jail addresses its own rootfs, so the guard never points it at a host directory."""
    layout.backend.virtual_tool_root = True  # what the bubblewrap backend sets
    args, _ = _call(layout, "read_file", {"file_path": "notes.txt"}, layout.working_dir())
    assert args["file_path"] == "/notes.txt"


# ---------------------------------------------------------------------------
# Which backends can work in a host directory
# ---------------------------------------------------------------------------


def test_backend_kinds(tmp_path: Path) -> None:
    shell = HarnessLocalShellBackend(root_dir=tmp_path, workspace_dir=tmp_path, virtual_mode=True)
    assert backend_working_dir_problem(shell) is None
    assert backend_working_dir_problem(FilesystemBackend(root_dir=str(tmp_path), virtual_mode=True)) is None
    assert backend_working_dir_problem(MountedCompositeBackend(default=shell, routes={})) is None

    jail = BubbledLocalShellBackend(root_dir=tmp_path, bwrap_path="bwrap", workspace_dir=tmp_path, virtual_mode=True)
    refused = {
        "jail": jail,
        "jail in a composite": MountedCompositeBackend(default=jail, routes={}),
        "sandbox": SimpleNamespace(sandbox_fs=True),
        "state": StateBackend(),
        "plain deepagents shell": LocalShellBackend(root_dir=str(tmp_path), virtual_mode=True),
        "unknown": object(),
    }
    for label, backend in refused.items():
        assert backend_working_dir_problem(backend), label


def test_remote_storage_backend_is_refused() -> None:
    from octop_harness.backends.cloud_storage_base import CloudStorageBackend

    class _Remote(CloudStorageBackend):  # type: ignore[misc]
        pass

    # Only the class matters here, so the storage operations stay unimplemented.
    _Remote.__abstractmethods__ = frozenset()
    assert "remote storage" in str(backend_working_dir_problem(_Remote()))


def _agent(config: HarnessAgentConfig) -> HarnessAgent:
    """An agent whose graph is a stub: enough for everything up to the graph call."""
    with (
        patch("langchain_openai.ChatOpenAI", return_value=MagicMock(name="seed-model")),
        patch("deepagents.create_deep_agent", return_value=MagicMock(name="fake-graph")),
    ):
        return HarnessAgent(config)


def _config(sample_config: HarnessAgentConfig, layout: _Layout, **changes: Any) -> HarnessAgentConfig:
    fields: dict[str, Any] = {
        "workspace_dir": _WORKSPACE,
        "system_files_path": ".octop",
        "backend": layout.backend,
        "bootstrap_enabled": False,
        "language": "en",
        **changes,
    }
    return replace(sample_config, **fields)


def test_agent_accepts_a_directory_its_storage_root_contains(
    sample_config: HarnessAgentConfig, layout: _Layout, tmp_path_factory: pytest.TempPathFactory
) -> None:
    agent = _agent(_config(sample_config, layout))
    assert agent.working_dir_problem(str(layout.project)) is None
    # Not there yet is not a problem: the invocation falls back until it exists.
    assert agent.working_dir_problem(str(layout.project / "later")) is None
    assert agent.working_dir_problem(str(layout.workspace / "scratch")) is None

    outside = tmp_path_factory.mktemp("elsewhere")
    assert "outside the agent's storage root" in str(agent.working_dir_problem(str(outside)))
    assert "absolute path" in str(agent.working_dir_problem("project"))
    assert "absolute path" in str(agent.working_dir_problem(""))


@pytest.mark.skipif(os.name != "posix", reason="a backend rooted at / reaches every directory only on POSIX")
def test_agent_on_a_host_rooted_shell_accepts_any_directory(
    sample_config: HarnessAgentConfig, tmp_path: Path, tmp_path_factory: pytest.TempPathFactory
) -> None:
    """The default local expert: ``root_dir="/"`` with a separate workspace."""
    config = replace(
        sample_config,
        workspace_dir=tmp_path,
        backend={"type": "local_shell", "root_dir": "/", "virtual_mode": True},
    )
    agent = _agent(config)
    elsewhere = str(tmp_path_factory.mktemp("elsewhere"))
    assert agent.working_dir_problem(elsewhere) is None
    _, graph_config, _ = agent._prepare_call(ChatRequest(messages="hi", working_dir=elsewhere), None)
    assert turn_working_dir(graph_config["configurable"]) == TurnWorkingDir(
        path=elsewhere, tool_root=elsewhere, exists=True
    )


def test_agent_with_an_unjailed_backend_accepts_any_directory(
    sample_config: HarnessAgentConfig, tmp_path: Path, tmp_path_factory: pytest.TempPathFactory
) -> None:
    """``virtual_mode=False`` has no storage root to stay inside: absolute paths are used as they are."""
    config = replace(
        sample_config,
        workspace_dir=tmp_path,
        backend={"type": "filesystem", "root_dir": str(tmp_path), "virtual_mode": False},
    )
    outside = tmp_path_factory.mktemp("elsewhere")
    assert _agent(config).working_dir_problem(str(outside)) is None


def test_agent_refuses_when_its_backend_is_a_jail_or_a_managed_runner(
    sample_config: HarnessAgentConfig, layout: _Layout
) -> None:
    jail = BubbledLocalShellBackend(
        root_dir=layout.root, bwrap_path="bwrap", workspace_dir=layout.workspace, virtual_mode=True
    )
    jailed = _agent(_config(sample_config, layout, backend=jail))
    assert "jail" in str(jailed.working_dir_problem(str(layout.project)))

    managed = _agent(_config(sample_config, layout))
    managed._config.managed_runner = "claude"
    assert "managed runner" in str(managed.working_dir_problem(str(layout.project)))


def test_agent_refuses_a_directory_served_by_a_storage_route(
    sample_config: HarnessAgentConfig, layout: _Layout
) -> None:
    routed = MountedCompositeBackend(default=layout.backend, routes={"/project/": StateBackend()})
    agent = _agent(_config(sample_config, layout, backend=routed))
    assert "storage route" in str(agent.working_dir_problem(str(layout.project)))
    assert agent.working_dir_problem(str(layout.root / "other")) is None


# ---------------------------------------------------------------------------
# From the request to the graph config
# ---------------------------------------------------------------------------


def test_request_carries_the_working_directory_without_exposing_it_as_config() -> None:
    request = ChatRequest.coerce({"messages": "hi", "working_dir": "/work/app"})
    assert request.working_dir == "/work/app"
    assert request.to_runnable_config()["configurable"] == {"thread_id": request.thread_id}


def test_prepare_call_resolves_the_working_directory(sample_config: HarnessAgentConfig, layout: _Layout) -> None:
    agent = _agent(_config(sample_config, layout))

    _, config, _ = agent._prepare_call(ChatRequest(messages="hi", working_dir=str(layout.project)), None)
    assert turn_working_dir(config["configurable"]) == TurnWorkingDir(
        path=str(layout.project), tool_root="/project", exists=True
    )

    _, config, _ = agent._prepare_call(ChatRequest(messages="hi", working_dir=str(layout.project / "gone")), None)
    assert turn_working_dir(config["configurable"]) == TurnWorkingDir(
        path=str(layout.project / "gone"), tool_root="/project/gone", exists=False
    )

    _, config, _ = agent._prepare_call(ChatRequest(messages="hi"), None)
    assert WORKING_DIR_KEY not in config["configurable"]


@pytest.mark.asyncio
async def test_unusable_working_directory_fails_the_invocation(
    sample_config: HarnessAgentConfig, layout: _Layout, tmp_path_factory: pytest.TempPathFactory
) -> None:
    agent = _agent(_config(sample_config, layout))
    outside = str(tmp_path_factory.mktemp("elsewhere"))
    with pytest.raises(ValueError, match="cannot be used"):
        _ = [chunk async for chunk in agent.stream({"messages": "hi", "working_dir": outside})]
    with pytest.raises(ValueError, match="cannot be used"):
        await agent.call({"messages": "hi", "working_dir": outside})


@pytest.mark.asyncio
async def test_resume_after_approval_keeps_the_paused_working_directory(
    sample_config: HarnessAgentConfig, layout: _Layout
) -> None:
    streamed: list[dict[str, Any]] = []
    resumed: list[dict[str, Any]] = []

    async def stream(messages: Any, config: dict[str, Any], **kwargs: Any) -> Any:
        streamed.append(deepcopy(config["configurable"]))
        yield {"type": "hitl_required", "request": {"action_requests": [{"name": "execute"}]}}

    async def resume(thread_id: str, decisions: Any, config: dict[str, Any]) -> Any:
        resumed.append(deepcopy(config["configurable"]))
        yield {"type": "token", "content": "done"}

    agent = _agent(_config(sample_config, layout))
    agent._protocols["langgraph"] = SimpleNamespace(name="langgraph", stream=stream, resume_stream=resume)  # type: ignore[assignment]
    try:
        for thread, working_dir in (("ide", str(layout.project)), ("chat", None)):
            request = ChatRequest(messages="build", thread_id=thread, working_dir=working_dir)
            async with contextlib.aclosing(agent.stream(request)) as chunks:
                assert [chunk["type"] async for chunk in chunks] == ["hitl_required"]

        # The later resume takes no working directory: it belongs to the paused invocation.
        _ = [chunk async for chunk in agent.resume_hitl("ide", [{"type": "approve"}])]
        _ = [chunk async for chunk in agent.resume_hitl("chat", [{"type": "approve"}])]
    finally:
        await agent.aclose()

    expected = TurnWorkingDir(path=str(layout.project), tool_root="/project", exists=True)
    assert turn_working_dir(streamed[0]) == expected
    assert turn_working_dir(resumed[0]) == expected
    assert WORKING_DIR_KEY not in streamed[1]
    assert WORKING_DIR_KEY not in resumed[1]


@pytest.mark.asyncio
async def test_resume_rechecks_that_the_directory_still_exists(
    sample_config: HarnessAgentConfig, layout: _Layout
) -> None:
    resumed: list[dict[str, Any]] = []

    async def stream(messages: Any, config: dict[str, Any], **kwargs: Any) -> Any:
        yield {"type": "hitl_required", "request": {"action_requests": [{"name": "execute"}]}}

    async def resume(thread_id: str, decisions: Any, config: dict[str, Any]) -> Any:
        resumed.append(deepcopy(config["configurable"]))
        yield {"type": "token", "content": "done"}

    agent = _agent(_config(sample_config, layout))
    agent._protocols["langgraph"] = SimpleNamespace(name="langgraph", stream=stream, resume_stream=resume)  # type: ignore[assignment]
    try:
        request = ChatRequest(messages="build", thread_id="ide", working_dir=str(layout.project))
        _ = [chunk async for chunk in agent.stream(request)]
        layout.project.rmdir()
        _ = [chunk async for chunk in agent.resume_hitl("ide", [{"type": "approve"}])]
    finally:
        await agent.aclose()

    working_dir = turn_working_dir(resumed[0])
    assert working_dir is not None
    assert (working_dir.path, working_dir.exists) == (str(layout.project), False)


# ---------------------------------------------------------------------------
# A whole turn on the real graph
# ---------------------------------------------------------------------------


class _Model(FakeMessagesListChatModel):
    seen: list[list[BaseMessage]] = []

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
        return self

    def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any) -> Any:
        self.seen.append(list(messages))
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

    async def _agenerate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any) -> Any:
        return self._generate(messages, stop, run_manager, **kwargs)


def _tool_call(name: str, args: dict[str, Any], call_id: str) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}])


def _turn_note(messages: list[BaseMessage]) -> str:
    notes = [message_content_text(m.content) for m in messages if "[turn note]" in message_content_text(m.content)]
    return notes[-1] if notes else ""


def _scripted_agent(
    sample_config: HarnessAgentConfig, layout: _Layout, monkeypatch: pytest.MonkeyPatch
) -> tuple[HarnessAgent, _Model]:
    model = _Model(
        responses=[
            _tool_call("write_file", {"file_path": "notes.txt", "content": "for the project"}, "call_1"),
            _tool_call("write_file", {"file_path": "SOUL.md", "content": "for the expert"}, "call_2"),
            _tool_call("execute", {"command": _TOUCH}, "call_3"),
            AIMessage(content="done"),
        ]
    )
    model.seen = []
    monkeypatch.setattr("octop_harness.llm.factory.ChatModelFactory.get_chat_model", lambda *args, **kwargs: model)
    config = _config(sample_config, layout, checkpointer=InMemorySaver())
    return HarnessAgent(config), model


@pytest.mark.asyncio
@pytest.mark.filterwarnings("ignore:Direct attribute assignment to ModelRequest.model is deprecated:DeprecationWarning")
async def test_turn_works_in_the_project_and_keeps_own_files_in_the_workspace(
    sample_config: HarnessAgentConfig, layout: _Layout, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent, model = _scripted_agent(sample_config, layout, monkeypatch)
    try:
        request = {"messages": "set up", "thread_id": "ide", "working_dir": str(layout.project)}
        _ = [chunk async for chunk in agent.stream(request)]
        history = await agent.aget_history("ide")
    finally:
        await agent.aclose()

    assert (layout.project / "notes.txt").read_text(encoding="utf-8") == "for the project"
    assert (layout.project / "from_shell.txt").is_file()
    assert (layout.workspace / "SOUL.md").read_text(encoding="utf-8") == "for the expert"
    assert sorted(path.name for path in layout.project.iterdir()) == ["from_shell.txt", "notes.txt"]
    assert not (layout.workspace / "notes.txt").exists()
    assert not (layout.workspace / "from_shell.txt").exists()

    # Every model call of the turn is told, and the note is not written to history.
    assert len(model.seen) == 4
    for messages in model.seen:
        note = _turn_note(messages)
        assert "This session works in /project" in note
        assert f"stay in your workspace {_WORKSPACE}" in note
        assert "SOUL.md" in note and ".octop/" in note
    assert all("This session works in" not in message_content_text(message.content) for message in history)


@pytest.mark.asyncio
@pytest.mark.filterwarnings("ignore:Direct attribute assignment to ModelRequest.model is deprecated:DeprecationWarning")
async def test_subagent_shell_also_runs_in_the_working_directory(
    sample_config: HarnessAgentConfig, layout: _Layout, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A subagent has no filesystem guard, but its graph run inherits the config the shell reads."""
    model = _Model(
        responses=[
            _tool_call("task", {"description": "run the build", "subagent_type": "general-purpose"}, "call_1"),
            _tool_call("execute", {"command": _TOUCH}, "call_2"),
            AIMessage(content="built"),
            AIMessage(content="done"),
        ]
    )
    model.seen = []
    monkeypatch.setattr("octop_harness.llm.factory.ChatModelFactory.get_chat_model", lambda *args, **kwargs: model)
    agent = HarnessAgent(_config(sample_config, layout, checkpointer=InMemorySaver()))
    try:
        _ = [chunk async for chunk in agent.stream({"messages": "build", "working_dir": str(layout.project)})]
    finally:
        await agent.aclose()

    assert len(model.seen) == 4
    assert (layout.project / "from_shell.txt").is_file()
    assert not (layout.workspace / "from_shell.txt").exists()


@pytest.mark.asyncio
@pytest.mark.filterwarnings("ignore:Direct attribute assignment to ModelRequest.model is deprecated:DeprecationWarning")
async def test_turn_with_a_missing_directory_stays_in_the_workspace_and_says_so(
    sample_config: HarnessAgentConfig, layout: _Layout, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent, model = _scripted_agent(sample_config, layout, monkeypatch)
    gone = layout.root / "gone"
    try:
        _ = [chunk async for chunk in agent.stream({"messages": "set up", "working_dir": str(gone)})]
    finally:
        await agent.aclose()

    assert (layout.workspace / "notes.txt").is_file()
    assert (layout.workspace / "from_shell.txt").is_file()
    assert not gone.exists()
    note = _turn_note(model.seen[0])
    assert "/gone, but that directory does not exist" in note
    assert f"uses your workspace {_WORKSPACE}" in note


@pytest.mark.asyncio
@pytest.mark.filterwarnings("ignore:Direct attribute assignment to ModelRequest.model is deprecated:DeprecationWarning")
async def test_turn_without_a_working_directory_is_unchanged(
    sample_config: HarnessAgentConfig, layout: _Layout, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent, model = _scripted_agent(sample_config, layout, monkeypatch)
    try:
        _ = [chunk async for chunk in agent.stream({"messages": "set up"})]
    finally:
        await agent.aclose()

    assert (layout.workspace / "notes.txt").is_file()
    assert (layout.workspace / "from_shell.txt").is_file()
    assert list(layout.project.iterdir()) == []
    assert "works in" not in _turn_note(model.seen[0])
