"""Opt-in request-scoped MCP catalogs for a graph shared by multiple actors."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Annotated, Any, NotRequired, TypedDict, override

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain.agents.middleware.types import AgentState, PrivateStateAttr
from langchain.tools import ToolRuntime
from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool, StructuredTool, ToolException
from langgraph.config import get_config
from langgraph.prebuilt.tool_node import ToolCallRequest, ToolNode
from langgraph.types import Command
from langgraph.typing import ContextT

from octop_harness.mcp import _tool_name, resolve_active_mcp_servers

if TYPE_CHECKING:
    from octop_harness.agent import HarnessAgent

_RESUME_ACTOR = "_mcp_scope_resume_actor"
_DENIED = "MCP tool is not authorized for this invocation."
_RUNTIME_ARGUMENT = "scoped_mcp_runtime"

MCPAuthorizer = Callable[[str, list[str]], bool]
MCPPreparer = Callable[[str, list[str]], Awaitable[None]]


class _Selection(TypedDict):
    actor: str | None
    servers: list[str]
    versions: dict[str, str | None]


class _MCPState(AgentState[Any]):
    mcp_tool_scope: NotRequired[Annotated[_Selection, PrivateStateAttr]]


def _configurable() -> Mapping[str, Any]:
    try:
        configured = get_config().get("configurable")
    except RuntimeError:
        return {}
    return configured if isinstance(configured, Mapping) else {}


def _actor(config: Mapping[str, Any]) -> str | None:
    actor = config.get(_RESUME_ACTOR, config.get("user"))
    return actor if isinstance(actor, str) and actor else None


class MCPToolScopeMiddleware(AgentMiddleware[_MCPState, Any]):
    """Expose and execute only the selected actor's versioned MCP tools.

    Install through :meth:`HarnessAgent.enable_mcp_tool_scope`. Hosts remain
    responsible for authenticating the actor, supplying an authorization
    callback, and registering tools with a non-secret configuration version.
    The graph keeps only credential-free proxies and the checkpoint records
    only actor, selected server names, and versions.
    """

    state_schema = _MCPState

    def __init__(
        self,
        agent: HarnessAgent,
        *,
        authorize: MCPAuthorizer,
        prepare: MCPPreparer | None = None,
    ) -> None:
        super().__init__()
        self._agent = agent
        self._authorize = authorize
        self._prepare = prepare
        self._catalogs: dict[tuple[str, str], dict[str, BaseTool]] = {}
        self._versions: dict[tuple[str, str], str] = {}
        self._proxies: dict[str, tuple[str, BaseTool]] = {}

    def register(
        self,
        actor: str,
        server: str,
        tools: Sequence[BaseTool],
        version: str,
        *,
        source_name: str | None = None,
    ) -> None:
        """Bind a server catalog for an authenticated actor.

        ``version`` identifies the effective tool/credential configuration; it
        must change whenever that configuration changes. ``source_name`` is the
        canonical tool namespace when the host exposes the server under an alias.
        Neither the version nor the namespace should contain credentials.
        """
        if not actor or not server or not version:
            raise ValueError("Actor, server, and version are required")
        source = source_name or server
        catalog = {tool.name: tool for tool in tools}
        if len(catalog) != len(tools):
            raise ValueError("Duplicate scoped MCP tool name")
        proxies = dict(self._proxies)
        tool_node = self._agent._base_graph.nodes.get("tools")
        compiled = getattr(tool_node, "bound", None)
        other_names = set(compiled.tools_by_name) - proxies.keys() if isinstance(compiled, ToolNode) else set()
        for name, tool in catalog.items():
            if name in other_names:
                raise ValueError("MCP tool name collides with an existing graph tool")
            if _RUNTIME_ARGUMENT in tool.args:
                raise ValueError("MCP tool uses the reserved execution-context argument")
            existing = proxies.get(name)
            if existing is not None and existing[0] != source:
                raise ValueError("MCP tool name collides with another server")
            if existing is None:
                proxies[name] = (source, self._make_proxy(name))

        if proxies.keys() != self._proxies.keys():
            self._agent._replace_mcp_tools([proxy for _, proxy in proxies.values()])
            self._proxies = proxies
        self._versions[actor, server] = version
        self._catalogs[actor, server] = catalog

    def invalidate(self, actor: str | None = None, server: str | None = None) -> None:
        """Drop cached tool objects while retaining version checks for paused turns."""
        for key in list(self._catalogs):
            if (actor is None or key[0] == actor) and (server is None or key[1] == server):
                del self._catalogs[key]

    @override
    def before_agent(self, state: _MCPState, runtime: Any) -> dict[str, Any]:
        configurable = _configurable()
        actor = _actor(configurable)
        raw_servers = configurable.get("mcp_servers")
        try:
            if raw_servers is not None and (
                not isinstance(raw_servers, list) or not all(isinstance(name, str) and name for name in raw_servers)
            ):
                raise ValueError("Invalid MCP server selection")
            active_servers = resolve_active_mcp_servers(
                mcp_use_default=bool(configurable.get("mcp_use_default")),
                mcp_servers=raw_servers,
                default_servers=self._agent.config.mcp_default_servers,
            )
        except (TypeError, ValueError):
            active_servers = None
        servers = list(dict.fromkeys(active_servers or [])) if actor else []
        versions = {server: self._versions.get((actor, server)) for server in servers} if actor else {}
        return {"mcp_tool_scope": {"actor": actor, "servers": servers, "versions": versions}}

    def _make_proxy(self, name: str) -> BaseTool:
        async def execute(scoped_mcp_runtime: ToolRuntime[Any, Any], **arguments: Any) -> Any:
            selected = await self._selected(scoped_mcp_runtime.state)
            tool = selected.get(name)
            # HITL may edit a call after middleware validation. Recheck here.
            if tool is None:
                raise ToolException(_DENIED)
            return await tool.ainvoke(
                {"type": "tool_call", "name": name, "id": scoped_mcp_runtime.tool_call_id, "args": arguments},
                config=scoped_mcp_runtime.config,
            )

        return StructuredTool.from_function(
            coroutine=execute,
            name=name,
            description="Actor-scoped MCP tool",
            args_schema={"type": "object", "properties": {}, "additionalProperties": True},
            infer_schema=False,
            handle_tool_error=True,
        )

    async def _authorized_catalogs(self, actor: str, servers: list[str]) -> bool:
        try:
            if not self._authorize(actor, list(servers)):
                return False
            if any((actor, name) not in self._catalogs for name in servers) and self._prepare:
                await self._prepare(actor, list(servers))
                return self._authorize(actor, list(servers))
        except Exception:
            # Host authorization or rehydration failed; never use a stale catalog.
            return False
        return True

    async def _selected(self, state: Mapping[str, Any]) -> dict[str, BaseTool]:
        scope = state.get("mcp_tool_scope")
        if not isinstance(scope, dict):
            return {}
        actor = scope.get("actor")
        servers = scope.get("servers")
        versions = scope.get("versions")
        if (
            not isinstance(actor, str)
            or not actor
            or actor != _actor(_configurable())
            or not isinstance(servers, list)
            or not servers
            or not all(isinstance(server, str) and server for server in servers)
            or not isinstance(versions, dict)
        ):
            return {}
        if not await self._authorized_catalogs(actor, servers):
            return {}
        selected: dict[str, BaseTool] = {}
        for server in servers:
            version = versions.get(server)
            catalog = self._catalogs.get((actor, server))
            if not version or version != self._versions.get((actor, server)) or not catalog:
                return {}
            if selected.keys() & catalog.keys():
                return {}
            selected.update(catalog)
        return selected

    @override
    async def awrap_model_call(
        self,
        request: ModelRequest[ContextT],
        handler: Callable[[ModelRequest[ContextT]], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        selected = await self._selected(request.state)
        known = self._proxies.keys()
        tools = [tool for tool in request.tools or [] if _tool_name(tool) not in known]
        non_mcp_names = {_tool_name(tool) for tool in tools}
        for name, tool in selected.items():
            if name in non_mcp_names:
                continue
            _, proxy = self._proxies[name]
            extras = dict(getattr(tool, "extras", None) or {})
            if self._agent.config.defer_mcp_tools and self._agent.config.tool_search_mode != "eager":
                extras["defer_loading"] = True
            tools.append(
                proxy.model_copy(
                    update={"description": tool.description, "args_schema": tool.args_schema, "extras": extras}
                )
            )
        return await handler(request.override(tools=tools))

    @override
    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[object]]],
    ) -> ToolMessage | Command[object]:
        name = str(request.tool_call.get("name") or "")
        registered = self._proxies.get(name)
        if registered is not None and (
            getattr(request.tool, "coroutine", None) is not getattr(registered[1], "coroutine", None)
            or name not in await self._selected(request.state)
        ):
            return ToolMessage(
                content=_DENIED, name=name, tool_call_id=str(request.tool_call.get("id") or ""), status="error"
            )
        return await handler(request)


__all__ = ["MCPToolScopeMiddleware"]
