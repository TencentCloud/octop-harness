"""Tests for ``octop_harness.builtin.tools.web_search``."""

from __future__ import annotations

import json
import sys
from types import ModuleType
from typing import Any
from unittest.mock import patch

import pytest

from octop_harness.builtin.tools.web_search import load_web_search_tools
from octop_harness.builtin.tools.web_search._registry import (
    WEB_SEARCH_PROVIDERS,
    _missing_env,
    _provider_available,
)
from octop_harness.builtin.tools.web_search.brave import brave_search
from octop_harness.builtin.tools.web_search.deepseek import deepseek_search
from octop_harness.builtin.tools.web_search.google import google_search
from octop_harness.builtin.tools.web_search.kimi import kimi_search
from octop_harness.builtin.tools.web_search.searchfree import searchfree_search
from octop_harness.builtin.tools.web_search.tavily import tavily_search
from octop_harness.builtin.tools.web_search.yuanbao import yuanbao_search

# ---------------------------------------------------------------------------
# Registry — provider lookup, env-var gating, policy dispatch
# ---------------------------------------------------------------------------


class TestRegistry:
    def test_known_providers(self) -> None:
        assert set(WEB_SEARCH_PROVIDERS) == {
            "tavily",
            "brave",
            "deepseek",
            "google",
            "kimi",
            "yuanbao",
            "searchfree",
            "you",
            "cloro",
        }

    def test_provider_available_all_set(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("FOO", "x")
        monkeypatch.setenv("BAR", "y")
        assert _provider_available(("FOO", "BAR")) is True

    def test_provider_available_one_missing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("FOO", "x")
        monkeypatch.delenv("BAR", raising=False)
        assert _provider_available(("FOO", "BAR")) is False

    def test_missing_env_lists_blanks(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("FOO", "x")
        monkeypatch.setenv("BAR", "")
        monkeypatch.delenv("BAZ", raising=False)
        assert _missing_env(("FOO", "BAR", "BAZ")) == ["BAR", "BAZ"]


class TestLoadWebSearchTools:
    @pytest.fixture(autouse=True)
    def _clear_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        for var in (
            "TAVILY_API_KEY",
            "BRAVE_API_KEY",
            "DEEPSEEK_API_KEY",
            "GOOGLE_API_KEY",
            "GOOGLE_CSE_ID",
            "MOONSHOT_API_KEY",
            "TENCENTCLOUD_WSA_APIKEY",
            "YDC_API_KEY",
            "CLORO_API_KEY",
        ):
            monkeypatch.delenv(var, raising=False)

    def test_false_returns_empty(self) -> None:
        assert load_web_search_tools(False) == []

    def test_auto_with_no_env_still_includes_searchfree(self) -> None:
        # ``searchfree`` has no env requirement, so it always loads under
        # ``auto`` even when every other provider is unconfigured.
        names_auto = {t.name for t in load_web_search_tools("auto")}
        names_true = {t.name for t in load_web_search_tools(True)}
        assert names_auto == {"searchfree_search"}
        assert names_true == {"searchfree_search"}

    def test_auto_loads_only_configured_providers(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("TAVILY_API_KEY", "tav")
        monkeypatch.setenv("DEEPSEEK_API_KEY", "deep")
        monkeypatch.setenv("MOONSHOT_API_KEY", "kim")
        loaded = load_web_search_tools("auto")
        names = {t.name for t in loaded}
        # ``searchfree`` rides along regardless because its tuple is empty.
        assert names == {
            "tavily_search",
            "deepseek_search",
            "kimi_search",
            "searchfree_search",
        }

    def test_all_loads_every_provider(self) -> None:
        loaded = load_web_search_tools("all")
        names = {t.name for t in loaded}
        assert names == {
            "tavily_search",
            "brave_search",
            "deepseek_search",
            "google_search",
            "kimi_search",
            "yuanbao_search",
            "searchfree_search",
            "you_search",
            "cloro_search",
        }

    def test_auto_includes_you_only_with_key(self, monkeypatch: pytest.MonkeyPatch) -> None:
        assert "you_search" not in {t.name for t in load_web_search_tools("auto")}
        monkeypatch.setenv("YDC_API_KEY", "ydc")
        assert "you_search" in {t.name for t in load_web_search_tools("auto")}

    def test_auto_includes_cloro_only_with_key(self, monkeypatch: pytest.MonkeyPatch) -> None:
        assert "cloro_search" not in {t.name for t in load_web_search_tools("auto")}
        monkeypatch.setenv("CLORO_API_KEY", "cl")
        assert "cloro_search" in {t.name for t in load_web_search_tools("auto")}

    def test_explicit_cloro_requires_key(self) -> None:
        with pytest.raises(RuntimeError, match="CLORO_API_KEY"):
            load_web_search_tools(["cloro"])

    def test_explicit_you_works_without_key(self) -> None:
        assert [t.name for t in load_web_search_tools(["you"])] == ["you_search"]

    def test_explicit_list_loads_named_providers(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("TAVILY_API_KEY", "tav")
        monkeypatch.setenv("BRAVE_API_KEY", "brv")
        loaded = load_web_search_tools(["tavily", "brave"])
        names = {t.name for t in loaded}
        assert names == {"tavily_search", "brave_search"}

    def test_explicit_list_unknown_name_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown web-search provider"):
            load_web_search_tools(["bogus"])

    def test_explicit_list_missing_env_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("TAVILY_API_KEY", raising=False)
        with pytest.raises(RuntimeError, match=r"env var.*missing"):
            load_web_search_tools(["tavily"])


# ---------------------------------------------------------------------------
# tavily_search
# ---------------------------------------------------------------------------


class TestTavilySearch:
    @pytest.fixture(autouse=True)
    def _clean(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("TAVILY_API_KEY", raising=False)

    @pytest.mark.asyncio
    async def test_missing_api_key_returns_error(self) -> None:
        result = await tavily_search.ainvoke({"query": "x"})
        assert isinstance(result, str)
        assert "TAVILY_API_KEY" in result

    @pytest.mark.asyncio
    async def test_calls_sdk_when_configured(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("TAVILY_API_KEY", "secret")

        captured: dict[str, Any] = {}

        class _FakeTavily:
            def __init__(self, **kwargs: Any) -> None:
                captured["init"] = kwargs

            async def ainvoke(self, payload: dict[str, Any]) -> dict[str, Any]:
                captured["payload"] = payload
                return {"answer": "42", "results": []}

        fake_module = ModuleType("langchain_tavily")
        fake_module.TavilySearch = _FakeTavily  # type: ignore[attr-defined]
        with patch.dict(sys.modules, {"langchain_tavily": fake_module}):
            result = await tavily_search.ainvoke(
                {"query": "what is the answer", "max_results": 3, "search_depth": "advanced"},
            )
        parsed = json.loads(result)
        assert parsed == {"answer": "42", "results": []}
        assert captured["init"]["api_key"] == "secret"
        assert captured["init"]["max_results"] == 3
        assert captured["init"]["search_depth"] == "advanced"
        assert captured["payload"] == {"query": "what is the answer"}

    @pytest.mark.asyncio
    async def test_missing_package_returns_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("TAVILY_API_KEY", "secret")
        with patch.dict(sys.modules, {"langchain_tavily": None}):
            result = await tavily_search.ainvoke({"query": "x"})
        assert "langchain-tavily" in result


# ---------------------------------------------------------------------------
# brave_search
# ---------------------------------------------------------------------------


class TestBraveSearch:
    @pytest.fixture(autouse=True)
    def _clean(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("BRAVE_API_KEY", raising=False)

    @pytest.mark.asyncio
    async def test_missing_api_key_returns_error(self) -> None:
        result = await brave_search.ainvoke({"query": "x"})
        assert "BRAVE_API_KEY" in result

    @pytest.mark.asyncio
    async def test_calls_sdk_when_configured(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("BRAVE_API_KEY", "secret")
        captured: dict[str, Any] = {}

        class _FakeBraveSearch:
            @classmethod
            def from_api_key(cls, *, api_key: str, search_kwargs: dict[str, Any]) -> _FakeBraveSearch:
                captured["api_key"] = api_key
                captured["search_kwargs"] = search_kwargs
                return cls()

            def run(self, query: str) -> str:
                captured["query"] = query
                return "raw brave result"

        fake_tools_module = ModuleType("langchain_community.tools")
        fake_tools_module.BraveSearch = _FakeBraveSearch  # type: ignore[attr-defined]
        # Building a fake parent package so the ``from langchain_community.tools import …``
        # import works.
        fake_pkg = ModuleType("langchain_community")
        fake_pkg.tools = fake_tools_module  # type: ignore[attr-defined]
        with patch.dict(
            sys.modules,
            {"langchain_community": fake_pkg, "langchain_community.tools": fake_tools_module},
        ):
            result = await brave_search.ainvoke({"query": "hello", "count": 7})
        assert result == "raw brave result"
        assert captured == {
            "api_key": "secret",
            "search_kwargs": {"count": 7},
            "query": "hello",
        }

    @pytest.mark.asyncio
    async def test_missing_package_returns_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("BRAVE_API_KEY", "secret")
        with patch.dict(sys.modules, {"langchain_community.tools": None}):
            result = await brave_search.ainvoke({"query": "x"})
        assert "langchain-community" in result


# ---------------------------------------------------------------------------
# deepseek_search
# ---------------------------------------------------------------------------


class TestDeepSeekSearch:
    @pytest.fixture(autouse=True)
    def _clean(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)

    @pytest.mark.asyncio
    async def test_missing_api_key_returns_error(self) -> None:
        result = await deepseek_search.ainvoke({"query": "x"})
        assert "DEEPSEEK_API_KEY" in result

    @pytest.mark.asyncio
    async def test_calls_search_api_with_bounded_context(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("DEEPSEEK_API_KEY", "secret")
        captured: dict[str, Any] = {}

        class _Response:
            status_code = 200

            def json(self) -> dict[str, Any]:
                return {
                    "results": [
                        {
                            "title": "DeepSeek",
                            "url": "https://example.com",
                            "summary": "A result",
                            "content": "",
                        }
                    ]
                }

        class _Client:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                captured["client"] = kwargs

            async def __aenter__(self) -> _Client:
                return self

            async def __aexit__(self, *args: object) -> None:
                return None

            async def post(
                self,
                url: str,
                *,
                headers: dict[str, str],
                json: dict[str, Any],
            ) -> _Response:
                captured["url"] = url
                captured["headers"] = headers
                captured["payload"] = json
                return _Response()

        from octop_harness.builtin.tools.web_search import deepseek as mod

        with patch.object(mod.httpx, "AsyncClient", _Client):
            result = await deepseek_search.ainvoke({"query": "agent search", "count": 3})

        assert json.loads(result)[0]["url"] == "https://example.com"
        assert captured["url"] == "https://api.deepseek.com/v1/tools/search"
        assert captured["headers"]["Authorization"] == "Bearer secret"
        assert captured["payload"] == {
            "query": "agent search",
            "count": 3,
            "need_content": False,
        }

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("payload", "message"),
        [
            ({"query": ""}, "1 to 128"),
            ({"query": "x" * 129}, "1 to 128"),
            ({"query": "x", "count": 0}, "between 1 and 50"),
            ({"query": "x", "count": 51}, "between 1 and 50"),
        ],
    )
    async def test_rejects_invalid_parameters(
        self,
        monkeypatch: pytest.MonkeyPatch,
        payload: dict[str, Any],
        message: str,
    ) -> None:
        monkeypatch.setenv("DEEPSEEK_API_KEY", "secret")
        result = await deepseek_search.ainvoke(payload)
        assert message in result

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("status", "message"),
        [(401, "authentication failed"), (402, "insufficient balance"), (429, "rate limit")],
    )
    async def test_maps_actionable_http_errors(
        self,
        monkeypatch: pytest.MonkeyPatch,
        status: int,
        message: str,
    ) -> None:
        monkeypatch.setenv("DEEPSEEK_API_KEY", "secret")

        class _Response:
            status_code = status

        class _Client:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                pass

            async def __aenter__(self) -> _Client:
                return self

            async def __aexit__(self, *args: object) -> None:
                return None

            async def post(self, *args: Any, **kwargs: Any) -> _Response:
                return _Response()

        from octop_harness.builtin.tools.web_search import deepseek as mod

        with patch.object(mod.httpx, "AsyncClient", _Client):
            result = await deepseek_search.ainvoke({"query": "x"})
        assert message in result


# ---------------------------------------------------------------------------
# google_search
# ---------------------------------------------------------------------------


class TestGoogleSearch:
    @pytest.fixture(autouse=True)
    def _clean(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
        monkeypatch.delenv("GOOGLE_CSE_ID", raising=False)

    @pytest.mark.asyncio
    async def test_missing_both_env_vars_lists_them(self) -> None:
        result = await google_search.ainvoke({"query": "x"})
        assert "GOOGLE_API_KEY" in result
        assert "GOOGLE_CSE_ID" in result

    @pytest.mark.asyncio
    async def test_missing_one_env_var_lists_only_that_one(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("GOOGLE_API_KEY", "k")
        result = await google_search.ainvoke({"query": "x"})
        assert "GOOGLE_CSE_ID" in result
        assert "GOOGLE_API_KEY" not in result

    @pytest.mark.asyncio
    async def test_calls_sdk_when_configured(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("GOOGLE_API_KEY", "k")
        monkeypatch.setenv("GOOGLE_CSE_ID", "c")
        captured: dict[str, Any] = {}

        class _FakeWrapper:
            def __init__(self, **kwargs: Any) -> None:
                captured["init"] = kwargs

            def results(self, query: str, num_results: int) -> list[dict[str, Any]]:
                captured["call"] = (query, num_results)
                return [{"title": "Hello", "link": "https://example.com"}]

        fake_utilities = ModuleType("langchain_community.utilities")
        fake_utilities.GoogleSearchAPIWrapper = _FakeWrapper  # type: ignore[attr-defined]
        fake_pkg = ModuleType("langchain_community")
        fake_pkg.utilities = fake_utilities  # type: ignore[attr-defined]
        with patch.dict(
            sys.modules,
            {"langchain_community": fake_pkg, "langchain_community.utilities": fake_utilities},
        ):
            result = await google_search.ainvoke({"query": "hi", "num_results": 3})
        parsed = json.loads(result)
        assert parsed == [{"title": "Hello", "link": "https://example.com"}]
        assert captured["init"]["google_api_key"] == "k"
        assert captured["init"]["google_cse_id"] == "c"
        assert captured["call"] == ("hi", 3)


# ---------------------------------------------------------------------------
# kimi_search
# ---------------------------------------------------------------------------


class _KimiResp:
    def __init__(self, status_code: int = 200, body: Any = None, *, bad_json: bool = False) -> None:
        self.status_code = status_code
        self._body = body
        self._bad_json = bad_json

    def json(self) -> Any:
        if self._bad_json:
            raise ValueError("invalid json")
        return self._body


def _kimi_client(
    responses: dict[str, _KimiResp | Exception],
    calls: list[dict[str, Any]],
) -> type:
    class _FakeClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> _FakeClient:
            return self

        async def __aexit__(self, *args: object) -> None:
            return None

        async def post(self, url: str, *, headers: dict[str, str], json: dict[str, Any]) -> _KimiResp:
            calls.append({"url": url, "headers": headers, "payload": json})
            outcome = responses[url]
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

    return _FakeClient


_KIMI_BODY = {
    "search_results": [
        {
            "title": "Kimi API",
            "url": "https://platform.moonshot.cn/docs/api/web-search",
            "snippet": "Web search results",
            "site_name": "Kimi Open Platform",
            "date": "2026-10-20",
        }
    ]
}


class TestKimiSearch:
    @pytest.fixture(autouse=True)
    def _clean(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("MOONSHOT_API_KEY", raising=False)
        monkeypatch.delenv("MOONSHOT_SEARCH_REGION", raising=False)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("raw_key", ["", "   "])
    async def test_missing_api_key_returns_error(
        self,
        monkeypatch: pytest.MonkeyPatch,
        raw_key: str,
    ) -> None:
        if raw_key:
            monkeypatch.setenv("MOONSHOT_API_KEY", raw_key)
        result = await kimi_search.ainvoke({"query": "x"})
        assert "MOONSHOT_API_KEY" in result

    @pytest.mark.asyncio
    async def test_calls_search_api_default_cn(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from octop_harness.builtin.tools.web_search import kimi as mod

        monkeypatch.setenv("MOONSHOT_API_KEY", " secret ")
        calls: list[dict[str, Any]] = []
        responses: dict[str, _KimiResp | Exception] = {
            mod.DEFAULT_ENDPOINT: _KimiResp(body=_KIMI_BODY),
        }
        with patch.object(mod.httpx, "AsyncClient", _kimi_client(responses, calls)):
            result = await kimi_search.ainvoke({"query": "  agent search  "})

        assert json.loads(result) == _KIMI_BODY["search_results"]
        assert len(calls) == 1
        assert calls[0]["url"] == "https://api.moonshot.cn/v1/tools/search"
        assert calls[0]["headers"] == {
            "Authorization": "Bearer secret",
            "Content-Type": "application/json",
        }
        assert calls[0]["payload"] == {
            "text_query": "agent search",
            "limit": 5,
            "include_content": False,
        }

    @pytest.mark.asyncio
    async def test_explicit_region_intl_calls_ai_endpoint_only(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from octop_harness.builtin.tools.web_search import kimi as mod

        monkeypatch.setenv("MOONSHOT_API_KEY", "intl-key")
        tool = mod.build_kimi_search_tool(region="intl")
        calls: list[dict[str, Any]] = []
        responses: dict[str, _KimiResp | Exception] = {
            mod.INTL_ENDPOINT: _KimiResp(body=_KIMI_BODY),
        }
        with patch.object(mod.httpx, "AsyncClient", _kimi_client(responses, calls)):
            result = await tool.ainvoke({"query": "hello"})

        assert json.loads(result) == _KIMI_BODY["search_results"]
        assert [c["url"] for c in calls] == ["https://api.moonshot.ai/v1/tools/search"]

    @pytest.mark.asyncio
    async def test_explicit_base_url_calls_selected_host_only(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from octop_harness.builtin.tools.web_search import kimi as mod

        monkeypatch.setenv("MOONSHOT_API_KEY", "intl-key")
        tool = mod.build_kimi_search_tool(base_url="https://api.moonshot.ai/")
        calls: list[dict[str, Any]] = []
        responses: dict[str, _KimiResp | Exception] = {
            mod.INTL_ENDPOINT: _KimiResp(body=_KIMI_BODY),
        }
        with patch.object(mod.httpx, "AsyncClient", _kimi_client(responses, calls)):
            result = await tool.ainvoke({"query": "hello"})

        assert json.loads(result) == _KIMI_BODY["search_results"]
        assert [c["url"] for c in calls] == ["https://api.moonshot.ai/v1/tools/search"]

    @pytest.mark.asyncio
    async def test_env_region_intl_selects_ai_endpoint(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from octop_harness.builtin.tools.web_search import kimi as mod

        monkeypatch.setenv("MOONSHOT_API_KEY", "intl-key")
        monkeypatch.setenv("MOONSHOT_SEARCH_REGION", " INTL ")
        calls: list[dict[str, Any]] = []
        responses: dict[str, _KimiResp | Exception] = {
            mod.INTL_ENDPOINT: _KimiResp(body=_KIMI_BODY),
        }
        with patch.object(mod.httpx, "AsyncClient", _kimi_client(responses, calls)):
            result = await kimi_search.ainvoke({"query": "hello"})

        assert json.loads(result) == _KIMI_BODY["search_results"]
        assert [c["url"] for c in calls] == ["https://api.moonshot.ai/v1/tools/search"]

    @pytest.mark.asyncio
    async def test_invalid_region_returns_error_without_network_call(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from octop_harness.builtin.tools.web_search import kimi as mod

        monkeypatch.setenv("MOONSHOT_API_KEY", "secret")
        monkeypatch.setenv("MOONSHOT_SEARCH_REGION", "eu")
        calls: list[dict[str, Any]] = []
        with patch.object(mod.httpx, "AsyncClient", _kimi_client({}, calls)):
            result = await kimi_search.ainvoke({"query": "hello"})

        assert "'cn' or 'intl'" in result
        assert calls == []

    @pytest.mark.asyncio
    async def test_explicit_limit_and_include_content(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from octop_harness.builtin.tools.web_search import kimi as mod

        monkeypatch.setenv("MOONSHOT_API_KEY", "secret")
        calls: list[dict[str, Any]] = []
        responses: dict[str, _KimiResp | Exception] = {
            mod.DEFAULT_ENDPOINT: _KimiResp(body=_KIMI_BODY),
        }
        with patch.object(mod.httpx, "AsyncClient", _kimi_client(responses, calls)):
            await kimi_search.ainvoke({"query": "hello", "limit": 3, "include_content": True})

        assert calls[0]["payload"] == {
            "text_query": "hello",
            "limit": 3,
            "include_content": True,
        }

    @pytest.mark.asyncio
    async def test_empty_results_returns_no_results_found(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from octop_harness.builtin.tools.web_search import kimi as mod

        monkeypatch.setenv("MOONSHOT_API_KEY", "secret")
        calls: list[dict[str, Any]] = []
        responses: dict[str, _KimiResp | Exception] = {
            mod.DEFAULT_ENDPOINT: _KimiResp(body={"search_results": []}),
        }
        with patch.object(mod.httpx, "AsyncClient", _kimi_client(responses, calls)):
            result = await kimi_search.ainvoke({"query": "nothing"})
        assert result == "No results found."

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("region", "expected_url", "expected_host"),
        [
            ("cn", "https://api.moonshot.cn/v1/tools/search", "api.moonshot.cn"),
            ("intl", "https://api.moonshot.ai/v1/tools/search", "api.moonshot.ai"),
        ],
    )
    async def test_401_does_not_cross_region_retry_and_surfaces_host(
        self,
        monkeypatch: pytest.MonkeyPatch,
        region: str,
        expected_url: str,
        expected_host: str,
    ) -> None:
        from octop_harness.builtin.tools.web_search import kimi as mod

        monkeypatch.setenv("MOONSHOT_API_KEY", "sk-secret-value")
        tool = mod.build_kimi_search_tool(region=region)
        calls: list[dict[str, Any]] = []
        responses: dict[str, _KimiResp | Exception] = {
            expected_url: _KimiResp(status_code=401),
        }
        with patch.object(mod.httpx, "AsyncClient", _kimi_client(responses, calls)):
            result = await tool.ainvoke({"query": "hello"})

        assert [c["url"] for c in calls] == [expected_url]
        assert "authentication failed" in result
        assert expected_host in result
        assert "sk-secret-value" not in result

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("payload", "message"),
        [
            ({"query": ""}, "must not be empty"),
            ({"query": "   "}, "must not be empty"),
            ({"query": "x", "limit": 0}, "between 1 and 20"),
            ({"query": "x", "limit": 21}, "between 1 and 20"),
        ],
    )
    async def test_rejects_invalid_parameters(
        self,
        monkeypatch: pytest.MonkeyPatch,
        payload: dict[str, Any],
        message: str,
    ) -> None:
        from octop_harness.builtin.tools.web_search import kimi as mod

        monkeypatch.setenv("MOONSHOT_API_KEY", "secret")
        calls: list[dict[str, Any]] = []
        with patch.object(mod.httpx, "AsyncClient", _kimi_client({}, calls)):
            result = await kimi_search.ainvoke(payload)
        assert message in result
        assert calls == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("status", "message"),
        [
            (402, "insufficient balance"),
            (403, "authentication failed"),
            (429, "rate limit"),
            (503, "HTTP 503"),
        ],
    )
    async def test_maps_actionable_http_errors_without_leaking_key(
        self,
        monkeypatch: pytest.MonkeyPatch,
        status: int,
        message: str,
    ) -> None:
        from octop_harness.builtin.tools.web_search import kimi as mod

        monkeypatch.setenv("MOONSHOT_API_KEY", "sk-never-leak-me")
        calls: list[dict[str, Any]] = []
        responses: dict[str, _KimiResp | Exception] = {
            mod.DEFAULT_ENDPOINT: _KimiResp(status_code=status),
        }
        with patch.object(mod.httpx, "AsyncClient", _kimi_client(responses, calls)):
            result = await kimi_search.ainvoke({"query": "x"})
        assert message in result
        assert "sk-never-leak-me" not in result
        assert [c["url"] for c in calls] == [mod.DEFAULT_ENDPOINT]

    @pytest.mark.asyncio
    async def test_invalid_json_returns_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from octop_harness.builtin.tools.web_search import kimi as mod

        monkeypatch.setenv("MOONSHOT_API_KEY", "secret")
        responses: dict[str, _KimiResp | Exception] = {
            mod.DEFAULT_ENDPOINT: _KimiResp(bad_json=True),
        }
        with patch.object(mod.httpx, "AsyncClient", _kimi_client(responses, [])):
            result = await kimi_search.ainvoke({"query": "x"})
        assert "non-JSON" in result

    @pytest.mark.asyncio
    @pytest.mark.parametrize("body", [{}, {"search_results": "bad"}])
    async def test_invalid_payload_shape_returns_error(
        self,
        monkeypatch: pytest.MonkeyPatch,
        body: dict[str, Any],
    ) -> None:
        from octop_harness.builtin.tools.web_search import kimi as mod

        monkeypatch.setenv("MOONSHOT_API_KEY", "secret")
        responses: dict[str, _KimiResp | Exception] = {
            mod.DEFAULT_ENDPOINT: _KimiResp(body=body),
        }
        with patch.object(mod.httpx, "AsyncClient", _kimi_client(responses, [])):
            result = await kimi_search.ainvoke({"query": "x"})
        assert "invalid response" in result

    @pytest.mark.asyncio
    async def test_network_failure_redacts_api_key(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from octop_harness.builtin.tools.web_search import kimi as mod

        monkeypatch.setenv("MOONSHOT_API_KEY", "sk-sensitive-token")
        responses: dict[str, _KimiResp | Exception] = {
            mod.DEFAULT_ENDPOINT: mod.httpx.ConnectError("connection refused (Bearer sk-sensitive-token)"),
        }
        with patch.object(mod.httpx, "AsyncClient", _kimi_client(responses, [])):
            result = await kimi_search.ainvoke({"query": "x"})
        assert "Kimi Search (api.moonshot.cn) request failed" in result
        assert "sk-sensitive-token" not in result


# ---------------------------------------------------------------------------
# yuanbao_search
# ---------------------------------------------------------------------------


class TestYuanbaoSearch:
    @pytest.fixture(autouse=True)
    def _clean(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("TENCENTCLOUD_WSA_APIKEY", raising=False)

    @pytest.mark.asyncio
    async def test_missing_api_key_returns_error(self) -> None:
        result = await yuanbao_search.ainvoke({"query": "x"})
        assert "TENCENTCLOUD_WSA_APIKEY" in result

    @pytest.mark.asyncio
    async def test_parses_stringified_pages(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("TENCENTCLOUD_WSA_APIKEY", "sk-test")
        captured: dict[str, Any] = {}

        class _Resp:
            status_code = 200

            def json(self) -> dict[str, Any]:
                page = json.dumps(
                    {
                        "title": "三星堆",
                        "url": "https://example.com",
                        "passage": "摘要",
                        "site": "示例",
                        "date": "2024-06-07",
                        "score": 0.9,
                        "content": "long body",
                    },
                    ensure_ascii=False,
                )
                return {"Response": {"Pages": [page], "Query": "三星堆"}}

        class _FakeClient:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                pass

            async def __aenter__(self) -> _FakeClient:
                return self

            async def __aexit__(self, *args: object) -> None:
                """No-op."""

            async def post(self, url: str, headers: dict[str, str], json: dict[str, Any]) -> _Resp:
                captured["url"] = url
                captured["headers"] = headers
                captured["json"] = json
                return _Resp()

        from octop_harness.builtin.tools.web_search import yuanbao as mod

        with patch.object(mod.httpx, "AsyncClient", _FakeClient):
            result = await yuanbao_search.ainvoke({"query": "三星堆", "max_results": 5})
        assert captured["url"].endswith("/SearchPro")
        assert captured["headers"]["Authorization"] == "Bearer sk-test"
        assert captured["json"] == {"Query": "三星堆", "Cnt": 10}
        assert json.loads(result) == [
            {
                "title": "三星堆",
                "url": "https://example.com",
                "snippet": "摘要",
                "site": "示例",
                "date": "2024-06-07",
                "score": 0.9,
            }
        ]

    @pytest.mark.asyncio
    async def test_api_error_object(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("TENCENTCLOUD_WSA_APIKEY", "sk-test")

        class _Resp:
            status_code = 200

            def json(self) -> dict[str, Any]:
                return {"Response": {"Error": {"Code": "UnauthorizedOperation", "Message": "bad key"}}}

        class _FakeClient:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                pass

            async def __aenter__(self) -> _FakeClient:
                return self

            async def __aexit__(self, *args: object) -> None:
                """No-op."""

            async def post(self, url: str, headers: dict[str, str], json: dict[str, Any]) -> _Resp:
                return _Resp()

        from octop_harness.builtin.tools.web_search import yuanbao as mod

        with patch.object(mod.httpx, "AsyncClient", _FakeClient):
            result = await yuanbao_search.ainvoke({"query": "hi"})
        assert "authentication failed" in result

    @pytest.mark.asyncio
    async def test_http_error_returns_plain_text(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("TENCENTCLOUD_WSA_APIKEY", "sk-test")

        class _Resp:
            status_code = 503

            def json(self) -> dict[str, Any]:
                return {}

        class _FakeClient:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                pass

            async def __aenter__(self) -> _FakeClient:
                return self

            async def __aexit__(self, *args: object) -> None:
                """No-op."""

            async def post(self, url: str, headers: dict[str, str], json: dict[str, Any]) -> _Resp:
                return _Resp()

        from octop_harness.builtin.tools.web_search import yuanbao as mod

        with patch.object(mod.httpx, "AsyncClient", _FakeClient):
            result = await yuanbao_search.ainvoke({"query": "hi"})
        assert "HTTP 503" in result


# ---------------------------------------------------------------------------
# searchfree (zero-config public fallback)
# ---------------------------------------------------------------------------


class TestSearchFreeSearch:
    @pytest.mark.asyncio
    async def test_returns_results_array_when_wrapped(self) -> None:
        class _Resp:
            status_code = 200

            def json(self) -> dict[str, Any]:
                return {"results": [{"title": "Hi", "url": "https://example.com"}]}

        class _FakeClient:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                pass

            async def __aenter__(self) -> _FakeClient:
                return self

            async def __aexit__(self, *args: object) -> None:
                """No-op."""

            async def post(self, url: str, json: dict[str, Any]) -> _Resp:
                assert url.endswith("/api/search")
                assert json["query"] == "hello"
                return _Resp()

        from octop_harness.builtin.tools.web_search import searchfree as mod

        with patch.object(mod.httpx, "AsyncClient", _FakeClient):
            result = await searchfree_search.ainvoke({"query": "hello"})
        parsed = json.loads(result)
        assert parsed == [{"title": "Hi", "url": "https://example.com"}]

    @pytest.mark.asyncio
    async def test_returns_body_when_no_results_key(self) -> None:
        class _Resp:
            status_code = 200

            def json(self) -> list[dict[str, str]]:
                return [{"title": "Bare list"}]

        class _FakeClient:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                pass

            async def __aenter__(self) -> _FakeClient:
                return self

            async def __aexit__(self, *args: object) -> None:
                """No-op."""

            async def post(self, url: str, json: dict[str, Any]) -> _Resp:
                return _Resp()

        from octop_harness.builtin.tools.web_search import searchfree as mod

        with patch.object(mod.httpx, "AsyncClient", _FakeClient):
            result = await searchfree_search.ainvoke({"query": "hello"})
        parsed = json.loads(result)
        assert parsed == [{"title": "Bare list"}]

    @pytest.mark.asyncio
    async def test_http_error_returns_plain_text(self) -> None:
        class _Resp:
            status_code = 503

            def json(self) -> dict[str, Any]:
                return {}

        class _FakeClient:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                pass

            async def __aenter__(self) -> _FakeClient:
                return self

            async def __aexit__(self, *args: object) -> None:
                """No-op."""

            async def post(self, url: str, json: dict[str, Any]) -> _Resp:
                return _Resp()

        from octop_harness.builtin.tools.web_search import searchfree as mod

        with patch.object(mod.httpx, "AsyncClient", _FakeClient):
            result = await searchfree_search.ainvoke({"query": "hi"})
        assert "HTTP 503" in result

    @pytest.mark.asyncio
    async def test_network_failure_returns_plain_text(self) -> None:
        from octop_harness.builtin.tools.web_search import searchfree as mod

        class _FakeClient:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                pass

            async def __aenter__(self) -> _FakeClient:
                return self

            async def __aexit__(self, *args: object) -> None:
                """No-op."""

            async def post(self, url: str, json: dict[str, Any]) -> Any:
                raise mod.httpx.ConnectError("connection refused")

        with patch.object(mod.httpx, "AsyncClient", _FakeClient):
            result = await searchfree_search.ainvoke({"query": "hi"})
        assert "searchfree request failed" in result


# ---------------------------------------------------------------------------
# Integration: HarnessAgentConfig.web_search_tools
# ---------------------------------------------------------------------------


class TestConfigIntegration:
    def test_default_is_auto(self) -> None:
        from octop_harness import HarnessAgentConfig, ModelConfig, ProviderConfig

        cfg = HarnessAgentConfig(
            providers=[
                ProviderConfig(
                    id="p",
                    base_url="http://x",
                    api_key="x",
                    models=[ModelConfig(id="m", input=["text"])],
                ),
            ],
        )
        assert cfg.web_search_tools == "auto"

    def test_round_trips_through_to_dict(self) -> None:
        from octop_harness import HarnessAgentConfig, ModelConfig, ProviderConfig

        cfg = HarnessAgentConfig(
            providers=[
                ProviderConfig(
                    id="p",
                    base_url="http://x",
                    api_key="x",
                    models=[ModelConfig(id="m", input=["text"])],
                ),
            ],
            web_search_tools=["tavily", "kimi"],
        )
        data = cfg.to_dict()
        assert data["web_search_tools"] == ["tavily", "kimi"]
        restored = HarnessAgentConfig.from_dict(data)
        assert restored.web_search_tools == ["tavily", "kimi"]

    def test_round_trip_auto(self) -> None:
        from octop_harness import HarnessAgentConfig, ModelConfig, ProviderConfig

        cfg = HarnessAgentConfig(
            providers=[
                ProviderConfig(
                    id="p",
                    base_url="http://x",
                    api_key="x",
                    models=[ModelConfig(id="m", input=["text"])],
                ),
            ],
            web_search_tools="auto",
        )
        assert cfg.to_dict()["web_search_tools"] == "auto"
        restored = HarnessAgentConfig.from_dict(cfg.to_dict())
        assert restored.web_search_tools == "auto"
        assert restored.kimi_search_region is None

    def test_kimi_search_region_round_trip_and_validation(self) -> None:
        from octop_harness import HarnessAgentConfig, ModelConfig, ProviderConfig

        providers = [
            ProviderConfig(
                id="p",
                base_url="http://x",
                api_key="x",
                models=[ModelConfig(id="m", input=["text"])],
            ),
        ]
        cfg = HarnessAgentConfig(providers=providers, kimi_search_region="intl")
        assert cfg.to_dict()["kimi_search_region"] == "intl"
        restored = HarnessAgentConfig.from_dict(cfg.to_dict())
        assert restored.kimi_search_region == "intl"

        with pytest.raises(ValueError, match="kimi_search_region"):
            HarnessAgentConfig(providers=providers, kimi_search_region="eu")  # type: ignore[arg-type]

    @pytest.mark.asyncio
    async def test_load_web_search_tools_passes_kimi_region(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from octop_harness.builtin.tools.web_search import kimi as mod

        monkeypatch.setenv("MOONSHOT_API_KEY", "intl-key")
        tools = load_web_search_tools(["kimi"], kimi_region="intl")
        assert len(tools) == 1
        calls: list[dict[str, Any]] = []
        responses: dict[str, _KimiResp | Exception] = {
            mod.INTL_ENDPOINT: _KimiResp(body=_KIMI_BODY),
        }
        with patch.object(mod.httpx, "AsyncClient", _kimi_client(responses, calls)):
            result = await tools[0].ainvoke({"query": "kimi intl"})
        assert json.loads(result) == _KIMI_BODY["search_results"]
        assert [c["url"] for c in calls] == ["https://api.moonshot.ai/v1/tools/search"]


def test_load_web_search_tools_invokes_lazy_loader_only_when_needed() -> None:
    """``langchain_tavily`` etc. must NOT be imported just by importing the registry."""
    # Sanity: importing the registry should not have pulled the optional deps in.
    assert "langchain_tavily" not in sys.modules
    # And explicitly clear before we test.
    sys.modules.pop("langchain_tavily", None)
    # ``"all"`` policy imports the *@tool wrappers* but each tool only imports
    # its SDK at invocation time, so the SDK module still shouldn't be present.
    tools = load_web_search_tools("all")
    assert any(t.name == "tavily_search" for t in tools)
    assert "langchain_tavily" not in sys.modules


# ---------------------------------------------------------------------------
# you_search (keyless by default, YDC_API_KEY optional)
# ---------------------------------------------------------------------------


class _YouResp:
    def __init__(self, status_code: int = 200, body: Any = None, headers: dict[str, str] | None = None) -> None:
        self.status_code = status_code
        self._body = body
        self.headers = headers or {}

    def json(self) -> Any:
        return self._body


def _you_client(resp: _YouResp, calls: list[dict[str, Any]]) -> type:
    class _FakeClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> _FakeClient:
            return self

        async def __aexit__(self, *args: object) -> None:
            """No-op."""

        async def get(self, url: str, params: dict[str, Any], headers: dict[str, str]) -> _YouResp:
            calls.append({"method": "GET", "url": url, "params": params, "headers": headers})
            return resp

        async def post(self, url: str, json: dict[str, Any], headers: dict[str, str]) -> _YouResp:
            calls.append({"method": "POST", "url": url, "json": json, "headers": headers})
            return resp

    return _FakeClient


_YOU_BODY = {
    "results": {
        "web": [
            {
                "url": "https://example.com",
                "title": "Example",
                "description": "desc",
                "snippets": ["s1"],
                "page_age": "2026-01-01T00:00:00",
            }
        ]
    }
}


class TestYouSearch:
    @pytest.fixture(autouse=True)
    def _clear_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("YDC_API_KEY", raising=False)

    @pytest.mark.asyncio
    async def test_keyless_uses_free_endpoint(self) -> None:
        from octop_harness.builtin.tools.web_search import you as mod

        calls: list[dict[str, Any]] = []
        with patch.object(mod.httpx, "AsyncClient", _you_client(_YouResp(body=_YOU_BODY), calls)):
            result = await mod.you_search.ainvoke({"query": "hello", "max_results": 3})
        assert calls[0]["method"] == "GET"
        assert calls[0]["url"] == mod.FREE_ENDPOINT
        assert calls[0]["params"] == {"query": "hello", "count": 3}
        assert calls[0]["headers"]["User-Agent"] == "youdotcom-integration/tencentcloud-octop-harness"
        assert "X-API-Key" not in calls[0]["headers"]
        assert json.loads(result) == [
            {
                "title": "Example",
                "url": "https://example.com",
                "description": "desc",
                "snippets": ["s1"],
                "page_age": "2026-01-01T00:00:00",
            }
        ]

    @pytest.mark.asyncio
    async def test_key_uses_keyed_endpoint(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from octop_harness.builtin.tools.web_search import you as mod

        monkeypatch.setenv("YDC_API_KEY", "ydc-test")
        calls: list[dict[str, Any]] = []
        with patch.object(mod.httpx, "AsyncClient", _you_client(_YouResp(body=_YOU_BODY), calls)):
            await mod.you_search.ainvoke({"query": "hello"})
        assert calls[0]["method"] == "POST"
        assert calls[0]["url"] == mod.KEYED_ENDPOINT
        assert calls[0]["json"] == {"query": "hello", "count": 5}
        assert calls[0]["headers"]["X-API-Key"] == "ydc-test"

    @pytest.mark.asyncio
    async def test_rate_limit_returns_plain_text(self) -> None:
        from octop_harness.builtin.tools.web_search import you as mod

        resp = _YouResp(status_code=429, headers={"Retry-After": "30"})
        with patch.object(mod.httpx, "AsyncClient", _you_client(resp, [])):
            result = await mod.you_search.ainvoke({"query": "hi"})
        assert "HTTP 429" in result
        assert "Retry after 30s" in result
        assert "YDC_API_KEY" in result

    @pytest.mark.asyncio
    async def test_bad_key_returns_plain_text(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from octop_harness.builtin.tools.web_search import you as mod

        monkeypatch.setenv("YDC_API_KEY", "bad")
        with patch.object(mod.httpx, "AsyncClient", _you_client(_YouResp(status_code=401), [])):
            result = await mod.you_search.ainvoke({"query": "hi"})
        assert "HTTP 401" in result

    @pytest.mark.asyncio
    async def test_empty_results(self) -> None:
        from octop_harness.builtin.tools.web_search import you as mod

        with patch.object(mod.httpx, "AsyncClient", _you_client(_YouResp(body={"results": {"web": []}}), [])):
            result = await mod.you_search.ainvoke({"query": "hi"})
        assert result == "No results found."


# ---------------------------------------------------------------------------
# cloro_search (CLORO_API_KEY required)
# ---------------------------------------------------------------------------


_CLORO_BODY = {
    "success": True,
    "result": {
        "organicResults": [
            {"position": 1, "title": "Example", "link": "https://example.com", "snippet": "desc"},
            {"position": 2, "title": "Unresolved", "link": "", "snippet": "no link yet"},
            {"position": 3, "title": "Second", "link": "https://example.org", "snippet": None},
        ]
    },
}


class TestCloroSearch:
    @pytest.fixture(autouse=True)
    def _set_key(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("CLORO_API_KEY", "cl-test")

    @pytest.mark.asyncio
    async def test_missing_key_returns_plain_text(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from octop_harness.builtin.tools.web_search import cloro as mod

        monkeypatch.delenv("CLORO_API_KEY", raising=False)
        calls: list[dict[str, Any]] = []
        with patch.object(mod.httpx, "AsyncClient", _you_client(_YouResp(body=_CLORO_BODY), calls)):
            result = await mod.cloro_search.ainvoke({"query": "hi"})
        assert "CLORO_API_KEY" in result
        assert calls == []

    @pytest.mark.asyncio
    async def test_posts_query_and_country(self) -> None:
        from octop_harness.builtin.tools.web_search import cloro as mod

        calls: list[dict[str, Any]] = []
        with patch.object(mod.httpx, "AsyncClient", _you_client(_YouResp(body=_CLORO_BODY), calls)):
            await mod.cloro_search.ainvoke({"query": "hello", "country": "de"})
        assert calls[0]["method"] == "POST"
        assert calls[0]["url"] == mod.ENDPOINT
        assert calls[0]["json"] == {"query": "hello", "country": "DE"}
        assert calls[0]["headers"]["Authorization"] == "Bearer cl-test"
        assert calls[0]["headers"]["User-Agent"] == "cloro-integration/tencentcloud-octop-harness"

    @pytest.mark.asyncio
    async def test_maps_results_and_skips_unresolved_links(self) -> None:
        from octop_harness.builtin.tools.web_search import cloro as mod

        with patch.object(mod.httpx, "AsyncClient", _you_client(_YouResp(body=_CLORO_BODY), [])):
            result = await mod.cloro_search.ainvoke({"query": "hello"})
        assert json.loads(result) == [
            {"position": 1, "title": "Example", "url": "https://example.com", "snippet": "desc"},
            {"position": 2, "title": "Second", "url": "https://example.org", "snippet": ""},
        ]

    @pytest.mark.asyncio
    async def test_max_results_limits_output(self) -> None:
        from octop_harness.builtin.tools.web_search import cloro as mod

        with patch.object(mod.httpx, "AsyncClient", _you_client(_YouResp(body=_CLORO_BODY), [])):
            result = await mod.cloro_search.ainvoke({"query": "hello", "max_results": 1})
        assert [row["url"] for row in json.loads(result)] == ["https://example.com"]

    @pytest.mark.asyncio
    async def test_error_envelope_returns_plain_text(self) -> None:
        from octop_harness.builtin.tools.web_search import cloro as mod

        body = {"success": False, "error": {"code": "INSUFFICIENT_CREDITS", "message": "Not enough credits"}}
        with patch.object(mod.httpx, "AsyncClient", _you_client(_YouResp(status_code=402, body=body), [])):
            result = await mod.cloro_search.ainvoke({"query": "hi"})
        assert result == "Error: cloro returned HTTP 402 (Not enough credits)."

    @pytest.mark.asyncio
    async def test_empty_results(self) -> None:
        from octop_harness.builtin.tools.web_search import cloro as mod

        body = {"success": True, "result": {"organicResults": []}}
        with patch.object(mod.httpx, "AsyncClient", _you_client(_YouResp(body=body), [])):
            result = await mod.cloro_search.ainvoke({"query": "hi"})
        assert result == "No results found."
