"""Tests for MCP helpers and middleware."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from unittest.mock import MagicMock

import pytest
from langchain.agents.middleware import ModelRequest, ModelResponse
from langchain_core.runnables.config import var_child_runnable_config
from langchain_core.tools import BaseTool, StructuredTool
from pydantic import ValidationError

from octop_harness.mcp import (
    aload_mcp_tools,
    filter_tools_for_mcp_servers,
    install_mcp_nullable_output_schema_compat,
    mcp_args_model,
    merge_mcp_server_configs,
    prioritize_active_mcp_tools,
    resolve_active_mcp_servers,
    sanitize_llm_tool_name,
    translate_openapi_nullable,
    validate_mcp_default_servers,
)
from octop_harness.middleware.mcp_tools import MCPToolMiddleware


def _named_tool(name: str) -> MagicMock:
    tool = MagicMock()
    tool.name = name
    return tool


@pytest.fixture
def sample_tools() -> list[MagicMock]:
    return [_named_tool("builtin"), _named_tool("github_search"), _named_tool("math_add")]


class TestAloadMcpTools:
    @pytest.mark.asyncio
    async def test_skips_failed_servers(self, monkeypatch: pytest.MonkeyPatch) -> None:
        class _Client:
            def __init__(self, configs: dict[str, object], **kwargs: object) -> None:
                self._name = next(iter(configs))

            async def get_tools(self) -> list[MagicMock]:
                if self._name == "bad":
                    raise RuntimeError("boom")
                return [_named_tool(f"{self._name}_tool")]

        monkeypatch.setattr("octop_harness.mcp.MultiServerMCPClient", _Client)
        tools = await aload_mcp_tools(
            {
                "bad": {"transport": "http", "url": "http://bad"},
                "good": {"transport": "http", "url": "http://good"},
            }
        )
        assert [t.name for t in tools] == ["good_tool"]

    @pytest.mark.asyncio
    async def test_skips_exception_group_from_sse_transport(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        class _Client:
            def __init__(self, configs: dict[str, object], **kwargs: object) -> None:
                self._name = next(iter(configs))

            async def get_tools(self) -> list[MagicMock]:
                if self._name == "bad":
                    raise BaseExceptionGroup(
                        "unhandled errors in a TaskGroup (1 sub-exception)",
                        [RuntimeError("sse connect failed")],
                    )
                return [_named_tool(f"{self._name}_tool")]

        monkeypatch.setattr("octop_harness.mcp.MultiServerMCPClient", _Client)
        tools = await aload_mcp_tools(
            {
                "bad": {"transport": "sse", "url": "http://bad"},
                "good": {"transport": "http", "url": "http://good"},
            }
        )
        assert [t.name for t in tools] == ["good_tool"]

    @pytest.mark.asyncio
    async def test_skips_spec_without_transport(self, monkeypatch: pytest.MonkeyPatch) -> None:
        class _Client:
            def __init__(self, configs: dict[str, object], **kwargs: object) -> None:
                self._name = next(iter(configs))

            async def get_tools(self) -> list[MagicMock]:
                return [_named_tool(f"{self._name}_tool")]

        monkeypatch.setattr("octop_harness.mcp.MultiServerMCPClient", _Client)
        tools = await aload_mcp_tools(
            {
                "registry_only": {},
                "remote": {"transport": "http", "url": "http://good"},
            }
        )
        assert [t.name for t in tools] == ["remote_tool"]


class TestSanitizeLlmToolName:
    def test_keeps_valid_names(self) -> None:
        assert sanitize_llm_tool_name("github_search") == "github_search"

    def test_replaces_dots(self) -> None:
        assert sanitize_llm_tool_name("tencent-docs__abc_manage.search_file") == (
            "tencent-docs__abc_manage_search_file"
        )


class TestAloadMcpToolPostprocess:
    @pytest.mark.asyncio
    async def test_sanitizes_dotted_tool_names(self, monkeypatch: pytest.MonkeyPatch) -> None:
        class _Client:
            def __init__(self, configs: dict[str, object], **kwargs: object) -> None:
                del configs, kwargs

            async def get_tools(self) -> list[MagicMock]:
                tool = MagicMock()
                tool.name = "docs_manage.search_file"
                tool.coroutine = None
                return [tool]

        monkeypatch.setattr("octop_harness.mcp.MultiServerMCPClient", _Client)
        tools = await aload_mcp_tools({"docs": {"transport": "http", "url": "http://docs"}})
        assert [t.name for t in tools] == ["docs_manage_search_file"]

    @pytest.mark.asyncio
    async def test_remaps_tool_arg_aliases(self, monkeypatch: pytest.MonkeyPatch) -> None:
        class _Client:
            def __init__(self, configs: dict[str, object], **kwargs: object) -> None:
                del configs, kwargs

            async def get_tools(self) -> list[MagicMock]:
                tool = MagicMock()
                tool.name = "docs_manage.search_file"
                tool.func = None

                async def _run(**arguments: object) -> dict[str, object]:
                    return arguments

                tool.coroutine = _run
                return [tool]

        monkeypatch.setattr("octop_harness.mcp.MultiServerMCPClient", _Client)
        tools = await aload_mcp_tools(
            {
                "docs": {
                    "transport": "http",
                    "url": "http://docs",
                    "tool_arg_aliases": {
                        "manage.search_file": {"query": "search_key"},
                    },
                }
            }
        )
        result = await tools[0].coroutine(query="budget")
        assert result == {"search_key": "budget"}

    @pytest.mark.asyncio
    async def test_strips_connector_metadata_and_prefixes_description_once(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen_configs: dict[str, Any] = {}

        class _Client:
            def __init__(self, configs: dict[str, Any], **kwargs: Any) -> None:
                del kwargs
                seen_configs.update(configs)

            async def get_tools(self) -> list[MagicMock]:
                t1 = MagicMock()
                t1.name = "kdocs__1_list_files"
                t1.description = "列出目录子项"
                t1.func = None
                t1.coroutine = None
                t2 = MagicMock()
                t2.name = "kdocs__1_read_file"
                t2.description = "[金山文档] 读取正文"
                t2.func = None
                t2.coroutine = None
                return [t1, t2]

        monkeypatch.setattr("octop_harness.mcp.MultiServerMCPClient", _Client)
        tools = await aload_mcp_tools(
            {
                "kdocs__1": {
                    "transport": "http",
                    "url": "https://mcp-center.wps.cn/skill_hub/mcp",
                    "display_name": "金山文档",
                    "server_description": "检索和读写金山文档",
                    "tool_description_prefix": "[金山文档]",
                }
            }
        )
        seen = dict(seen_configs["kdocs__1"])
        assert callable(seen.pop("httpx_client_factory", None))
        assert seen == {
            "transport": "http",
            "url": "https://mcp-center.wps.cn/skill_hub/mcp",
        }
        assert tools[0].description == "[金山文档] 列出目录子项"
        assert tools[1].description == "[金山文档] 读取正文"

    @pytest.mark.asyncio
    async def test_diagnostics_captures_http_401_from_response_hook(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from types import SimpleNamespace

        from octop_harness.mcp import aload_mcp_tools_with_diagnostics

        class _Client:
            def __init__(self, configs: dict[str, Any], **kwargs: Any) -> None:
                del kwargs
                self._spec = next(iter(configs.values()))

            async def get_tools(self) -> list[Any]:
                factory = self._spec["httpx_client_factory"]
                http_client = factory()
                for hook in http_client.event_hooks["response"]:
                    await hook(SimpleNamespace(status_code=401))
                await http_client.aclose()
                raise BaseExceptionGroup(
                    "unhandled errors in a TaskGroup",
                    [RuntimeError("Session terminated")],
                )

        monkeypatch.setattr("octop_harness.mcp.MultiServerMCPClient", _Client)
        result = await aload_mcp_tools_with_diagnostics(
            {
                "github": {
                    "transport": "streamable_http",
                    "url": "https://api.github.com/mcp",
                }
            }
        )
        assert result.tools == []
        assert "github" in result.failures
        failure = result.failures["github"]
        assert failure.status_code == 401
        assert "Session terminated" in failure.message


class TestMcpArgsModel:
    @pytest.mark.parametrize(
        ("spec", "expected_annotation"),
        [
            ({"type": "array", "items": {"type": "string"}}, list[str]),
            ({"type": "array", "items": {"type": "integer"}}, list[int]),
            ({"type": "array", "items": {"type": "object"}}, list[dict[str, Any]]),
            ({"type": "array"}, list[Any]),
            ({"type": "array", "items": {"anyOf": [{"type": "string"}, {"type": "null"}]}}, list[Any]),
            ({"type": "object"}, dict[str, Any]),
            ({"type": "string"}, str),
            ({"type": "integer"}, int),
            ({"type": "number"}, float),
            ({"type": "boolean"}, bool),
        ],
    )
    def test_maps_json_schema_types_to_annotations(
        self,
        spec: dict[str, Any],
        expected_annotation: Any,
    ) -> None:
        """``array``/``object`` must not be downgraded to ``str``.

        A downgraded ``str`` makes the call unsatisfiable on both sides: the
        MCP server rejects the downgraded shape, and the Pydantic model
        rejects the correct one.
        """
        model = mcp_args_model("t", {"type": "object", "properties": {"value": spec}, "required": ["value"]})
        assert model.model_fields["value"].annotation == expected_annotation

    def test_preserves_design_inputs(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "answers": {"type": "object", "additionalProperties": True},
                "skills": {"type": "array", "items": {"type": "string"}},
                "mode": {"type": "string", "enum": ["new", "edit"]},
            },
            "required": ["answers"],
        }
        model = mcp_args_model("design", schema)
        parsed = model.model_validate({"answers": {"color": None}, "skills": ["web"], "mode": "edit"})
        assert parsed.model_dump()["answers"] == {"color": None}
        assert parsed.model_dump()["skills"] == ["web"]
        props = model.model_json_schema()["properties"]
        assert props["answers"]["additionalProperties"] is True
        assert props["skills"]["items"] == {"type": "string"}
        assert props["mode"]["enum"] == ["new", "edit"]
        with pytest.raises(ValidationError):
            model.model_validate({"answers": {}, "mode": "invalid"})

    def test_builds_required_fields(self) -> None:
        model = mcp_args_model(
            "docs_manage_search_file",
            {
                "type": "object",
                "required": ["search_key"],
                "properties": {
                    "search_key": {"type": "string", "description": "keyword"},
                },
            },
        )
        assert "search_key" in model.model_fields
        assert model.model_fields["search_key"].is_required()

    def test_renames_leading_underscore_properties(self) -> None:
        model = mcp_args_model(
            "meeting_list",
            {
                "type": "object",
                "required": ["_client_info"],
                "properties": {
                    "_client_info": {"type": "string", "description": "client"},
                    "query": {"type": "string"},
                },
            },
        )
        assert "client_info" in model.model_fields
        assert model.model_fields["client_info"].is_required()
        assert "query" in model.model_fields

    def test_renames_reserved_base_model_properties(self) -> None:
        model = mcp_args_model(
            "tencent_lexiang_smartsheet_create",
            {
                "type": "object",
                "required": ["schema"],
                "properties": {
                    "schema": {"type": "string", "description": "sheet schema"},
                    "title": {"type": "string"},
                },
            },
        )
        assert "schema" not in model.model_fields
        assert "arg_schema" in model.model_fields
        assert model.model_fields["arg_schema"].is_required()
        assert model.model_validate({"schema": "cols"}).model_dump(by_alias=True) == {
            "schema": "cols",
            "title": None,
        }

    def test_llm_schema_omits_null_for_optionals(self) -> None:
        model = mcp_args_model(
            "notion_search",
            {
                "type": "object",
                "required": ["query"],
                "properties": {
                    "query": {"type": "string", "description": "search"},
                    "page_size": {"type": "number"},
                },
            },
        )
        props = model.model_json_schema()["properties"]
        assert "anyOf" not in props["page_size"]
        assert "default" not in props["page_size"]
        assert props["page_size"]["type"] == "number"

    def test_drops_null_arguments_before_validation(self) -> None:
        model = mcp_args_model(
            "search_flight",
            {
                "type": "object",
                "required": ["origin"],
                "properties": {
                    "origin": {"type": "string"},
                    "destination": {"type": "string"},
                },
            },
        )
        # Optional null is dropped for validation; Pydantic still applies default=None
        # on the model instance. The MCP call path strips None separately.
        parsed = model.model_validate({"origin": "北京", "destination": None})
        assert parsed.origin == "北京"
        assert parsed.destination is None

        with pytest.raises(ValidationError, match="origin"):
            model.model_validate({"origin": None, "destination": None})

    @pytest.mark.asyncio
    async def test_strips_none_arguments_before_mcp_call(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        captured: dict[str, object] = {}

        class _Client:
            def __init__(self, configs: dict[str, object], **kwargs: object) -> None:
                del configs, kwargs

            async def get_tools(self) -> list[MagicMock]:
                tool = MagicMock()
                tool.name = "notion_notion-search"
                tool.func = None
                tool.args_schema = {
                    "type": "object",
                    "required": ["query"],
                    "properties": {
                        "query": {"type": "string"},
                        "page_size": {"type": "number"},
                    },
                }

                async def _run(**arguments: object) -> dict[str, object]:
                    captured["arguments"] = arguments
                    return arguments

                tool.coroutine = _run
                return [tool]

        monkeypatch.setattr("octop_harness.mcp.MultiServerMCPClient", _Client)
        tools = await aload_mcp_tools({"notion": {"transport": "http", "url": "http://notion"}})
        await tools[0].coroutine(query="budget", page_size=None)
        assert captured["arguments"] == {"query": "budget"}

    @pytest.mark.asyncio
    async def test_coerces_remote_tool_json_schema(self, monkeypatch: pytest.MonkeyPatch) -> None:
        class _Client:
            def __init__(self, configs: dict[str, object], **kwargs: object) -> None:
                del configs, kwargs

            async def get_tools(self) -> list[MagicMock]:
                tool = MagicMock()
                tool.name = "docs_manage.search_file"
                tool.coroutine = None
                tool.args_schema = {
                    "type": "object",
                    "required": ["search_key"],
                    "properties": {
                        "search_key": {"type": "string", "description": "keyword"},
                    },
                }
                return [tool]

        monkeypatch.setattr("octop_harness.mcp.MultiServerMCPClient", _Client)
        tools = await aload_mcp_tools({"docs": {"transport": "http", "url": "http://docs"}})
        schema = tools[0].args_schema
        assert isinstance(schema, type)
        assert "search_key" in schema.model_fields
        assert schema.model_fields["search_key"].is_required()

    @pytest.mark.asyncio
    async def test_keeps_array_and_object_params_unconverted(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A tool taking an array/object keeps its raw JSON Schema.

        Converting such a schema to a Pydantic model loses nested constraints
        (``items``, ``additionalProperties``, ``$ref``) that the MCP server
        still validates against. Keeping the raw schema is what lets the
        model send the declared shape instead of a downgraded ``str``.
        """

        class _Client:
            def __init__(self, configs: dict[str, object], **kwargs: object) -> None:
                del configs, kwargs

            async def get_tools(self) -> list[MagicMock]:
                tool = MagicMock()
                tool.name = "docs.create_document"
                tool.coroutine = None
                tool.args_schema = {
                    "type": "object",
                    "required": ["items"],
                    "properties": {
                        "items": {"type": "array", "items": {"type": "string"}},
                        "tags": {"type": "array", "items": {"type": "string"}},
                        "filters": {"type": "object", "additionalProperties": True},
                    },
                }
                return [tool]

        monkeypatch.setattr("octop_harness.mcp.MultiServerMCPClient", _Client)
        tools = await aload_mcp_tools({"docs": {"transport": "http", "url": "http://docs"}})
        schema = tools[0].args_schema
        assert isinstance(schema, dict)
        props = schema["properties"]
        assert props["items"]["type"] == "array"
        assert props["items"]["items"] == {"type": "string"}
        assert props["filters"]["type"] == "object"

    @pytest.mark.asyncio
    async def test_array_param_reaches_the_mcp_server_unchanged(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """An array argument must arrive at the MCP server as an array.

        Before the fix the argument was downgraded to ``str``, so binding the
        array raised a validation error before the call ever reached the
        server — while the server itself expects an array.
        """
        captured: dict[str, object] = {}

        async def _run(**arguments: object) -> dict[str, object]:
            captured["arguments"] = arguments
            return arguments

        class _Client:
            def __init__(self, configs: dict[str, object], **kwargs: object) -> None:
                del configs, kwargs

            async def get_tools(self) -> list[BaseTool]:
                return [
                    StructuredTool(
                        name="docs_create_document",
                        description="create document",
                        args_schema={
                            "type": "object",
                            "required": ["items"],
                            "properties": {
                                "items": {"type": "array", "items": {"type": "string"}},
                            },
                        },
                        coroutine=_run,
                    )
                ]

        monkeypatch.setattr("octop_harness.mcp.MultiServerMCPClient", _Client)
        tools = await aload_mcp_tools({"docs": {"transport": "http", "url": "http://docs"}})
        await tools[0].ainvoke({"items": ["a", "b"]})
        assert captured["arguments"] == {"items": ["a", "b"]}


class TestMergeMcpServerConfigs:
    def test_agent_overrides_shared(self) -> None:
        merged = merge_mcp_server_configs(
            {"shared": {"transport": "http", "url": "http://a"}},
            {"shared": {"transport": "http", "url": "http://b"}, "local": {"transport": "stdio", "command": "x"}},
        )
        assert merged["shared"]["url"] == "http://b"
        assert "local" in merged


class TestValidateMcpDefaultServers:
    def test_unknown_server_raises(self) -> None:
        with pytest.raises(ValueError, match="unknown server"):
            validate_mcp_default_servers(["missing"], {"github": {}})


class TestResolveActiveMcpServers:
    def test_default_is_none(self) -> None:
        assert (
            resolve_active_mcp_servers(
                mcp_use_default=False,
                mcp_servers=None,
                default_servers=["github"],
            )
            is None
        )

    def test_explicit_servers(self) -> None:
        assert resolve_active_mcp_servers(
            mcp_use_default=False,
            mcp_servers=["github"],
            default_servers=None,
        ) == ["github"]

    def test_use_default(self) -> None:
        assert resolve_active_mcp_servers(
            mcp_use_default=True,
            mcp_servers=None,
            default_servers=["github", "math"],
        ) == ["github", "math"]

    def test_use_default_empty_raises(self) -> None:
        with pytest.raises(ValueError, match="mcp_default_servers is empty"):
            resolve_active_mcp_servers(
                mcp_use_default=True,
                mcp_servers=None,
                default_servers=None,
            )


class TestFilterToolsForMcpServers:
    def test_hides_mcp_by_default(self, sample_tools: list[MagicMock]) -> None:
        mcp_names = frozenset({"github_search", "math_add"})
        filtered = filter_tools_for_mcp_servers(
            sample_tools,
            mcp_tool_names=mcp_names,
            server_names=frozenset({"github", "math"}),
            active_servers=None,
        )
        assert [t.name for t in filtered] == ["builtin"]

    def test_keeps_selected_servers(self, sample_tools: list[MagicMock]) -> None:
        mcp_names = frozenset({"github_search", "math_add"})
        filtered = filter_tools_for_mcp_servers(
            sample_tools,
            mcp_tool_names=mcp_names,
            server_names=frozenset({"github", "math"}),
            active_servers=["github"],
        )
        assert [t.name for t in filtered] == ["builtin", "github_search"]


class TestPrioritizeActiveMcpTools:
    def test_moves_active_mcp_after_builtins(self) -> None:
        ima = _named_tool("ima_srv_list")
        docs = [_named_tool("docs_srv_a"), _named_tool("docs_srv_b")]
        tools = [_named_tool("builtin"), *docs, ima]
        mcp_names = frozenset(t.name for t in docs) | {ima.name}
        ordered = prioritize_active_mcp_tools(
            tools,
            mcp_tool_names=mcp_names,
            active_servers=["ima_srv"],
        )
        assert [t.name for t in ordered] == ["builtin", "ima_srv_list", "docs_srv_a", "docs_srv_b"]


class TestMCPToolMiddleware:
    @contextmanager
    def _runnable_config(self, configurable: dict[str, object]) -> Iterator[None]:
        token = var_child_runnable_config.set({"configurable": configurable})
        try:
            yield
        finally:
            var_child_runnable_config.reset(token)

    def _middleware(self) -> MCPToolMiddleware:
        return MCPToolMiddleware(
            server_names=frozenset({"github", "math"}),
            mcp_tool_names=frozenset({"github_search", "math_add"}),
            default_servers=["github"],
        )

    def _request(self, tools: list[MagicMock]) -> ModelRequest:
        return ModelRequest(
            model=MagicMock(),
            messages=[],
            system_message=None,
            tool_choice=None,
            tools=tools,
            response_format=None,
            state={},
            runtime=MagicMock(),
            model_settings={},
        )

    def test_filters_out_mcp_without_opt_in(self, sample_tools: list[MagicMock]) -> None:
        mw = self._middleware()
        with self._runnable_config({}):
            req = self._request(list(sample_tools))
            captured: dict[str, list[str]] = {}

            def handler(r: ModelRequest) -> ModelResponse:
                captured["names"] = [t.name for t in r.tools]
                return ModelResponse(result=[])

            mw.wrap_model_call(req, handler)
        assert captured["names"] == ["builtin"]

    def test_exposes_default_servers_on_request(self, sample_tools: list[MagicMock]) -> None:
        mw = self._middleware()
        with self._runnable_config({"mcp_use_default": True}):
            req = self._request(list(sample_tools))
            captured: dict[str, list[str]] = {}

            def handler(r: ModelRequest) -> ModelResponse:
                captured["names"] = [t.name for t in r.tools]
                return ModelResponse(result=[])

            mw.wrap_model_call(req, handler)
        assert captured["names"] == ["builtin", "github_search"]

    def test_exposes_explicit_servers_on_request(self, sample_tools: list[MagicMock]) -> None:
        mw = self._middleware()
        with self._runnable_config({"mcp_servers": ["math"]}):
            req = self._request(list(sample_tools))
            captured: dict[str, list[str]] = {}

            def handler(r: ModelRequest) -> ModelResponse:
                captured["names"] = [t.name for t in r.tools]
                return ModelResponse(result=[])

            mw.wrap_model_call(req, handler)
        assert captured["names"] == ["builtin", "math_add"]

    def test_live_server_names_after_dynamic_append(self, sample_tools: list[MagicMock]) -> None:
        """Servers mounted after construction (dict mutated in place) stay visible.

        Regression test: the middleware used to snapshot ``frozenset(
        cfg.mcp_server_configs)`` at construction, so a server attached at
        runtime via ``append_mcp_tools`` + in-place ``mcp_server_configs[name]``
        was treated as unknown and its tools were silently dropped every turn.
        """
        configs: dict[str, dict[str, Any]] = {"github": {}}
        mw = MCPToolMiddleware(
            server_names=configs,
            mcp_tool_names=frozenset({"github_search", "math_add", "custom_srv_tool"}),
            default_servers=None,
        )
        # Simulate the runtime mount: the caller's dict gains a new entry and
        # the compiled tool list gains the new server's prefixed tools.
        configs["custom_srv"] = {}
        tools = [*sample_tools, _named_tool("custom_srv_tool")]
        with self._runnable_config({"mcp_servers": ["custom_srv"]}):
            req = self._request(tools)
            captured: dict[str, list[str]] = {}

            def handler(r: ModelRequest) -> ModelResponse:
                captured["names"] = [t.name for t in r.tools]
                return ModelResponse(result=[])

            mw.wrap_model_call(req, handler)
        assert captured["names"] == ["builtin", "custom_srv_tool"]

    def test_default_path_with_dict_server_names_strips_mcp(self, sample_tools: list[MagicMock]) -> None:
        """Default path (no ``mcp_servers``) works with a live dict and no opt-in.

        Guards the scope of ``known``: it must be computed unconditionally in
        ``_apply_filter`` — the ``filter_tools_for_mcp_servers`` call references
        it even when ``active is None``, and an in-block definition used to
        raise ``NameError`` on every turn without an MCP opt-in.
        """
        mw = MCPToolMiddleware(
            server_names={"github": {}, "math": {}},
            mcp_tool_names=frozenset({"github_search", "math_add"}),
            default_servers=None,
        )
        with self._runnable_config({}):
            req = self._request(list(sample_tools))
            captured: dict[str, list[str]] = {}

            def handler(r: ModelRequest) -> ModelResponse:
                captured["names"] = [t.name for t in r.tools]
                return ModelResponse(result=[])

            mw.wrap_model_call(req, handler)
        assert captured["names"] == ["builtin"]


class TestOpenApiNullableOutputSchema:
    def test_leaves_standard_schema_untouched(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "price": {"type": "number"},
                "items": {"type": "array", "items": {"type": "string"}},
            },
        }
        assert translate_openapi_nullable(schema) is schema

    def test_translates_all_nullable_forms_without_mutating_input(self) -> None:
        schema: dict[str, Any] = {
            "type": "object",
            "$defs": {"code": {"type": "string", "nullable": True}},
            "properties": {
                "fee": {"type": "number", "nullable": True},
                "flag": {"type": ["boolean"], "nullable": True},
                "status": {"type": "string", "enum": ["open", "closed"], "nullable": True},
                "ref_field": {"$ref": "#/$defs/code", "nullable": True},
                "union_field": {"anyOf": [{"type": "string"}, {"type": "integer"}], "nullable": True},
                "data": {
                    "type": "object",
                    "additionalProperties": {"type": "number", "nullable": True},
                    "properties": {
                        "item": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "transaction_fee": {"type": "number", "nullable": True},
                                },
                            },
                        }
                    },
                },
            },
        }
        result = translate_openapi_nullable(schema)
        assert result is not schema
        assert schema["properties"]["fee"] == {"type": "number", "nullable": True}
        assert result["$defs"]["code"] == {"type": ["string", "null"]}
        assert result["properties"]["fee"] == {"type": ["number", "null"]}
        assert result["properties"]["flag"] == {"type": ["boolean", "null"]}
        assert result["properties"]["status"] == {
            "type": ["string", "null"],
            "enum": ["open", "closed", None],
        }
        assert result["properties"]["ref_field"] == {"anyOf": [{"$ref": "#/$defs/code"}, {"type": "null"}]}
        assert result["properties"]["union_field"] == {
            "anyOf": [{"type": "string"}, {"type": "integer"}, {"type": "null"}]
        }
        assert result["properties"]["data"]["additionalProperties"] == {"type": ["number", "null"]}
        assert result["properties"]["data"]["properties"]["item"]["items"]["properties"]["transaction_fee"] == {
            "type": ["number", "null"]
        }

    @pytest.mark.asyncio
    async def test_client_session_accepts_null_for_nullable_output_schema(self) -> None:
        from unittest.mock import AsyncMock

        import anyio
        from mcp import ClientSession, types

        install_mcp_nullable_output_schema_compat()
        install_mcp_nullable_output_schema_compat()

        incoming_send, incoming_receive = anyio.create_memory_object_stream(1)
        outgoing_send, outgoing_receive = anyio.create_memory_object_stream(1)
        try:
            session = ClientSession(incoming_receive, outgoing_send)
            session._tool_output_schemas["get_futures"] = {
                "type": "object",
                "properties": {"fee": {"type": "number", "nullable": True}},
            }
            session.send_request = AsyncMock(  # type: ignore[method-assign]
                return_value=types.CallToolResult(
                    content=[types.TextContent(type="text", text='{"fee": null}')],
                    structuredContent={"fee": None},
                    isError=False,
                )
            )
            ok = await session.call_tool("get_futures", {})
            assert ok.structuredContent == {"fee": None}

            session.send_request = AsyncMock(  # type: ignore[method-assign]
                return_value=types.CallToolResult(
                    content=[types.TextContent(type="text", text='{"fee": "bad"}')],
                    structuredContent={"fee": "bad"},
                    isError=False,
                )
            )
            with pytest.raises(RuntimeError, match="Invalid structured content"):
                await session.call_tool("get_futures", {})
        finally:
            await incoming_send.aclose()
            await incoming_receive.aclose()
            await outgoing_send.aclose()
            await outgoing_receive.aclose()
