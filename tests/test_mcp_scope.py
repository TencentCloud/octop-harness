"""Exercise scoped MCP selection through the real HarnessAgent graph."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import StructuredTool, ToolException
from langgraph.checkpoint.memory import MemorySaver
from pydantic import Field

from octop_harness import MCPToolScopeMiddleware
from octop_harness.agent import HarnessAgent
from octop_harness.config import HarnessAgentConfig
from octop_harness.request import ChatRequest

# The existing ModelRouterMiddleware mutates ModelRequest.model on this
# LangChain version; the scope tests intentionally run the real graph.
pytestmark = pytest.mark.filterwarnings(
    "ignore:Direct attribute assignment to ModelRequest.model is deprecated:DeprecationWarning"
)


class _ForcedToolModel(BaseChatModel):
    forced_tool: str = "inventory_read"
    call_args: dict[str, Any] = Field(default_factory=dict)
    visible: list[list[str]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scoped-mcp-test"

    def bind_tools(self, tools: Any, **_kwargs: Any) -> Any:
        self.visible.append([tool.get("name", "") if isinstance(tool, dict) else tool.name for tool in tools])
        return self

    def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any) -> ChatResult:
        message = (
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": self.forced_tool,
                        "args": dict(self.call_args),
                        "id": "scope-call",
                        "type": "tool_call",
                    }
                ],
            )
            if not isinstance(messages[-1], ToolMessage)
            else AIMessage(content="Local test finished")
        )
        return ChatResult(generations=[ChatGeneration(message=message)])


class _ModelFactory:
    def __init__(self, model: _ForcedToolModel) -> None:
        self.model = model

    def provider_configs(self) -> list[Any]:
        return []

    def get_chat_model(self, _ref: str) -> _ForcedToolModel:
        return self.model

    def get(self, _ref: str, **_kwargs: Any) -> Any:
        return SimpleNamespace(chat_model=self.model)

    def bind_runtime(self, **_kwargs: Any) -> None:
        pass


@pytest.fixture
async def runtime_factory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[Callable[..., SimpleNamespace]]:
    monkeypatch.setattr(HarnessAgent, "_init_logging", lambda _self: None)
    monkeypatch.setattr("octop_harness.agent.load_mcp_tools", lambda _configs: [])
    agents: list[HarnessAgent] = []

    def make(*, hitl: bool = False, rehydrate: bool = False, default: bool = False) -> SimpleNamespace:
        model = _ForcedToolModel()
        agent = HarnessAgent(
            HarnessAgentConfig(
                name="scoped-mcp",
                workspace_dir=tmp_path / f"workspace-{len(agents)}",
                backend={"type": "filesystem", "virtual_mode": False},
                default_model="fake/model",
                checkpointer=MemorySaver() if hitl else False,
                memory_enabled=False,
                session_log_enabled=False,
                bootstrap_enabled=False,
                pii_enabled=False,
                tool_guard_enabled=False,
                model_retry_enabled=False,
                media_offload_enabled=False,
                ask_user_enabled=False,
                team_enabled=False,
                subagents_auto_load=False,
                interrupt_on={"inventory_read": True} if hitl else None,
                mcp_server_configs={"inventory": {}} if default else {},
                mcp_default_servers=["inventory"] if default else [],
            ),
            model_factory=_ModelFactory(model),
            agent_id="shared",
        )
        agents.append(agent)
        permissions: set[tuple[str, str]] = set()
        versions: dict[tuple[str, str], str] = {}
        executions: list[tuple[str, str, str]] = []
        loads: list[tuple[str, str]] = []

        def register(actor: str, server: str = "inventory", version: str = "v1") -> None:
            permissions.add((actor, server))
            versions[actor, server] = version

            async def read() -> str:
                executions.append((actor, server, version))
                return "synthetic contents"

            scope.register(
                actor,
                server,
                [
                    StructuredTool.from_function(
                        coroutine=read, name=f"{server}_read", description="Synthetic MCP probe"
                    )
                ],
                version,
            )

        async def prepare(actor: str, servers: list[str]) -> None:
            for server in servers:
                loads.append((actor, server))
                register(actor, server, versions[actor, server])

        scope = agent.enable_mcp_tool_scope(
            authorize=lambda actor, servers: all((actor, server) in permissions for server in servers),
            prepare=prepare if rehydrate else None,
        )
        assert isinstance(scope, MCPToolScopeMiddleware)
        return SimpleNamespace(
            agent=agent,
            scope=scope,
            model=model,
            executions=executions,
            register=register,
            permissions=permissions,
            loads=loads,
        )

    yield make
    for agent in agents:
        await agent.aclose()


def _request(actor: str | None, servers: list[str] | None, thread: str) -> ChatRequest:
    return ChatRequest(
        messages="Use the local synthetic tool once.",
        user=actor,
        thread_id=thread,
        mcp_servers=servers,
    )


@pytest.mark.asyncio
async def test_interleaved_catalogs_and_concurrent_turns_keep_their_actor(runtime_factory: Any) -> None:
    env = runtime_factory()
    env.register("alice")
    env.register("bob")
    assert len(env.agent._mcp_tools) == 1
    await asyncio.gather(
        env.agent.call(_request("alice", ["inventory"], "alice-turn")),
        env.agent.call(_request("bob", ["inventory"], "bob-turn")),
    )
    assert sorted(env.executions) == [("alice", "inventory", "v1"), ("bob", "inventory", "v1")]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "actor,servers", [("alice", None), ("alice", []), ("bob", ["inventory"]), (None, ["inventory"])]
)
async def test_forced_unselected_or_unauthorized_tool_cannot_execute(
    runtime_factory: Any, actor: str | None, servers: list[str] | None
) -> None:
    env = runtime_factory()
    env.register("alice")
    result = await env.agent.call(_request(actor, servers, "unselected"))
    assert env.executions == []
    assert all("inventory_read" not in names for names in env.model.visible)
    assert any(isinstance(message, ToolMessage) and message.status == "error" for message in result["messages"])


@pytest.mark.asyncio
async def test_catalog_selection_and_permission_revocation(runtime_factory: Any) -> None:
    env = runtime_factory()
    env.register("alice")
    env.register("alice", "probe")
    env.model.forced_tool = "probe_read"
    await env.agent.call(_request("alice", ["inventory"], "unselected-server"))
    assert env.executions == []
    env.model.forced_tool = "inventory_read"
    await env.agent.call(_request("alice", ["inventory"], "selected-server"))
    env.permissions.remove(("alice", "inventory"))
    await env.agent.call(_request("alice", ["inventory"], "revoked"))
    assert env.executions == [("alice", "inventory", "v1")]


@pytest.mark.asyncio
async def test_scoped_checkpoint_keeps_the_original_actor_through_approval(runtime_factory: Any) -> None:
    env = runtime_factory(hitl=True)
    env.register("alice")
    paused = await env.agent.call(_request("alice", ["inventory"], "approval"))
    assert paused.get("__interrupt__")
    assert not env.executions
    saved = await env.agent.graph.aget_state({"configurable": {"thread_id": "approval"}})
    assert saved.values["mcp_tool_scope"] == {
        "actor": "alice",
        "servers": ["inventory"],
        "versions": {"inventory": "v1"},
    }
    env.register("bob")
    chunks = [chunk async for chunk in env.agent.resume_hitl("approval", [{"type": "approve"}], mcp_actor="alice")]
    assert chunks
    assert env.executions == [("alice", "inventory", "v1")]


@pytest.mark.asyncio
@pytest.mark.parametrize("resume_actor", [None, "bob"])
async def test_resume_requires_the_checkpoint_actor(runtime_factory: Any, resume_actor: str | None) -> None:
    env = runtime_factory(hitl=True)
    env.register("alice")
    env.register("bob")
    paused = await env.agent.call(_request("alice", ["inventory"], "approval"))
    assert paused.get("__interrupt__")
    _ = [chunk async for chunk in env.agent.resume_hitl("approval", [{"type": "approve"}], mcp_actor=resume_actor)]
    assert not env.executions


@pytest.mark.asyncio
async def test_changed_catalog_version_cannot_retarget_pending_approval(runtime_factory: Any) -> None:
    env = runtime_factory(hitl=True)
    env.register("alice")
    paused = await env.agent.call(_request("alice", ["inventory"], "old-approval"))
    assert paused.get("__interrupt__")
    env.register("alice", version="v2")
    _ = [chunk async for chunk in env.agent.resume_hitl("old-approval", [{"type": "approve"}], mcp_actor="alice")]
    assert not env.executions


@pytest.mark.asyncio
async def test_edited_approval_cannot_execute_an_unselected_tool(runtime_factory: Any) -> None:
    env = runtime_factory(hitl=True)
    env.register("alice")
    env.register("alice", "probe")
    paused = await env.agent.call(_request("alice", ["inventory"], "edited-approval"))
    assert paused.get("__interrupt__")
    decision = {"type": "edit", "edited_action": {"name": "probe_read", "args": {}}}
    _ = [chunk async for chunk in env.agent.resume_hitl("edited-approval", [decision], mcp_actor="alice")]
    assert not env.executions


@pytest.mark.asyncio
async def test_same_version_catalog_can_be_rehydrated_for_an_approval(runtime_factory: Any) -> None:
    env = runtime_factory(hitl=True, rehydrate=True)
    env.register("alice")
    paused = await env.agent.call(_request("alice", ["inventory"], "invalidated"))
    assert paused.get("__interrupt__")
    env.scope.invalidate("alice", "inventory")
    _ = [chunk async for chunk in env.agent.resume_hitl("invalidated", [{"type": "approve"}], mcp_actor="alice")]
    assert env.loads == [("alice", "inventory")]
    assert env.executions == [("alice", "inventory", "v1")]


@pytest.mark.asyncio
async def test_scoped_catalog_uses_each_actors_real_argument_schema(runtime_factory: Any) -> None:
    env = runtime_factory()
    results: list[str] = []

    async def read_alice(first: str) -> str:
        results.append(first)
        return "ok"

    async def read_bob(second: str) -> str:
        results.append(second)
        return "ok"

    for actor, implementation in [("alice", read_alice), ("bob", read_bob)]:
        env.permissions.add((actor, "inventory"))
        env.scope.register(
            actor,
            "inventory",
            [StructuredTool.from_function(coroutine=implementation, name="inventory_read", description="Read")],
            "v1",
        )
    env.model.call_args = {"first": "alice argument"}
    await env.agent.call(_request("alice", ["inventory"], "schema-1"))
    env.model.call_args = {"second": "bob argument"}
    await env.agent.call(_request("bob", ["inventory"], "schema-2"))
    assert results == ["alice argument", "bob argument"]


@pytest.mark.asyncio
async def test_scoped_agent_rejects_raw_mcp_tool_mutation(runtime_factory: Any) -> None:
    env = runtime_factory()
    with pytest.raises(RuntimeError, match="Register MCP tools through"):
        env.agent.append_mcp_tools([])
    with pytest.raises(RuntimeError, match="Register MCP tools through"):
        env.agent.replace_mcp_tools([])


@pytest.mark.asyncio
async def test_default_selection_and_restricted_modes(runtime_factory: Any) -> None:
    env = runtime_factory(default=True)
    env.register("alice")
    for mode in (None, "ask", "plan"):
        await env.agent.call(
            ChatRequest(
                messages="Use the local synthetic tool once.",
                user="alice",
                thread_id=f"mode-{mode}",
                mcp_use_default=True,
                conversation_mode=mode,
            )
        )
    assert env.executions == [("alice", "inventory", "v1")]


@pytest.mark.asyncio
async def test_scope_rejects_collisions_with_graph_tools(runtime_factory: Any) -> None:
    env = runtime_factory()

    async def read() -> str:
        return "unexpected"

    tool = StructuredTool.from_function(coroutine=read, name="read_file", description="MCP collision")
    with pytest.raises(ValueError, match="collides with an existing graph tool"):
        env.scope.register("alice", "inventory", [tool], "v1")
    assert not env.agent._mcp_tools


@pytest.mark.asyncio
async def test_scope_proxy_preserves_real_runtime_argument(runtime_factory: Any) -> None:
    env = runtime_factory()
    received: list[str] = []

    async def read(runtime: str) -> str:
        received.append(runtime)
        return "ok"

    env.permissions.add(("alice", "inventory"))
    env.scope.register(
        "alice",
        "inventory",
        [StructuredTool.from_function(coroutine=read, name="inventory_read", description="Read")],
        "v1",
    )
    env.model.call_args = {"runtime": "ordinary argument"}
    await env.agent.call(_request("alice", ["inventory"], "runtime-argument"))
    assert received == ["ordinary argument"]


@pytest.mark.asyncio
@pytest.mark.parametrize("fails", [False, True])
async def test_scope_preserves_mcp_artifact_and_error_status(runtime_factory: Any, fails: bool) -> None:
    env = runtime_factory()

    async def read() -> tuple[str, dict[str, Any]]:
        if fails:
            raise ToolException("MCP error")
        return "ok", {"structured_content": {"count": 3}}

    env.permissions.add(("alice", "inventory"))
    env.scope.register(
        "alice",
        "inventory",
        [
            StructuredTool.from_function(
                coroutine=read,
                name="inventory_read",
                description="Read",
                response_format="content_and_artifact",
                handle_tool_error=True,
            )
        ],
        "v1",
    )
    result = await env.agent.call(_request("alice", ["inventory"], "artifact"))
    message = next(message for message in result["messages"] if isinstance(message, ToolMessage))
    assert message.status == ("error" if fails else "success")
    assert message.tool_call_id == "scope-call"
    if not fails:
        assert message.artifact == {"structured_content": {"count": 3}}
