"""Tests for ``octop_harness.llm.factory``."""

from __future__ import annotations

from typing import Any
from unittest.mock import patch

import pytest

from octop_harness.config import ModelConfig, ProviderConfig
from octop_harness.llm.factory import (
    ChatModelFactory,
    _get_reasoning_aware_chat_openai,
    _is_responses_api_unsupported_error,
    build_chat_model,
)


class TestBuildChatModel:
    def test_openai_protocol_invokes_chat_openai(self) -> None:
        provider = ProviderConfig(
            id="example",
            base_url="https://api.example.com/v1",
            api_key="sk-x",
            protocol="openai",
            headers={"X-Trace": "1"},
        )
        model = ModelConfig(id="gpt-X")
        # The subclass is built lazily off the live ``ChatOpenAI`` and cached
        # on first use, so we patch the subclass directly to assert the kwargs
        # that reach the constructor.
        from langchain_openai import ChatOpenAI

        cls = _get_reasoning_aware_chat_openai(ChatOpenAI)
        with patch.object(cls, "__init__", return_value=None) as mock_init:
            build_chat_model(provider, model)
        mock_init.assert_called_once()
        kwargs = mock_init.call_args.kwargs
        assert kwargs["model"] == "gpt-X"
        assert kwargs["base_url"] == "https://api.example.com/v1"
        assert kwargs["api_key"] == "sk-x"
        assert kwargs["default_headers"] == {"X-Trace": "1"}
        # Custom base_url disables langchain-openai's stream_usage default,
        # so the factory must pass it explicitly or streamed responses carry
        # no usage_metadata.
        assert kwargs["stream_usage"] is True
        assert kwargs["use_responses_api"] is False
        assert "output_version" not in kwargs

    def test_openai_protocol_stream_usage_opt_out(self) -> None:
        provider = ProviderConfig(
            id="example",
            base_url="https://api.example.com/v1",
            api_key="sk-x",
            protocol="openai",
            stream_usage=False,
        )
        model = ModelConfig(id="gpt-X")
        from langchain_openai import ChatOpenAI

        cls = _get_reasoning_aware_chat_openai(ChatOpenAI)
        with patch.object(cls, "__init__", return_value=None) as mock_init:
            build_chat_model(provider, model)
        assert mock_init.call_args.kwargs["stream_usage"] is False

    def test_openai_native_tool_search_enables_responses_api(self) -> None:
        provider = ProviderConfig(
            id="openai",
            base_url="https://api.openai.com/v1",
            api_key="sk-x",
            protocol="openai",
        )
        model = ModelConfig(id="gpt-tool-search", api_mode="responses", native_tool_search=True)
        from langchain_openai import ChatOpenAI

        cls = _get_reasoning_aware_chat_openai(ChatOpenAI)
        with patch.object(cls, "__init__", return_value=None) as mock_init:
            instance = build_chat_model(provider, model)

        kwargs = mock_init.call_args.kwargs
        assert kwargs["use_responses_api"] is True
        assert kwargs["output_version"] == "responses/v1"
        assert instance._harness_native_tool_search is True
        assert instance._harness_tool_search_provider == "openai"

    @pytest.mark.parametrize(
        ("api_mode", "expected"),
        [("responses", True), ("chat_completions", False)],
    )
    def test_openai_explicit_api_mode_overrides_endpoint(self, api_mode: str, expected: bool) -> None:
        provider = ProviderConfig(
            id="openai",
            base_url="https://api.openai.com/v1",
            api_key="sk-x",
            protocol="openai",
        )
        model = ModelConfig(id="gpt-X", api_mode=api_mode)  # type: ignore[arg-type]
        from langchain_openai import ChatOpenAI

        cls = _get_reasoning_aware_chat_openai(ChatOpenAI)
        with patch.object(cls, "__init__", return_value=None) as mock_init:
            build_chat_model(provider, model)

        assert mock_init.call_args.kwargs["use_responses_api"] is expected

    def test_openai_native_tool_search_rejects_chat_completions(self) -> None:
        provider = ProviderConfig(id="openai", base_url="https://api.example.com/v1", api_key="sk-x")
        model = ModelConfig(id="gpt-X", api_mode="chat_completions", native_tool_search=True)

        with pytest.raises(ValueError, match="native_tool_search requires api_mode='responses'"):
            build_chat_model(provider, model)

    def test_openai_responses_fallback_builds_chat_completions_model(self) -> None:
        provider = ProviderConfig(id="openai", base_url="https://api.example.com/v1", api_key="sk-x")
        model = ModelConfig(
            id="gpt-X",
            api_mode="responses",
            api_fallback="chat_completions",
        )
        from langchain_openai import ChatOpenAI

        cls = _get_reasoning_aware_chat_openai(ChatOpenAI)
        with patch.object(cls, "__init__", return_value=None) as mock_init:
            instance = build_chat_model(provider, model)

        assert mock_init.call_count == 2
        primary_kwargs = mock_init.call_args_list[0].kwargs
        fallback_kwargs = mock_init.call_args_list[1].kwargs
        assert primary_kwargs["use_responses_api"] is True
        assert primary_kwargs["output_version"] == "responses/v1"
        assert fallback_kwargs["use_responses_api"] is False
        assert "output_version" not in fallback_kwargs
        assert instance._harness_api_fallback_model is not None

    def test_openai_profile_includes_distinct_context_limits(self) -> None:
        provider = ProviderConfig(
            id="example",
            base_url="https://api.example.com/v1",
            api_key="sk-x",
            protocol="openai",
        )
        model = ModelConfig(
            id="deepseek-v4-pro",
            max_input_tokens=1_000_000,
            context_window=1_000_000,
            max_output_tokens=384_000,
        )
        instance = build_chat_model(provider, model)
        assert instance.profile is not None
        assert instance.profile["max_input_tokens"] == 1_000_000
        assert instance.profile["context_window"] == 1_000_000
        assert instance.profile["max_output_tokens"] == 384_000

    def test_openai_returns_reasoning_aware_subclass(self) -> None:
        """``protocol="openai"`` must use the reasoning_content-aware subclass."""
        from langchain_openai import ChatOpenAI

        provider = ProviderConfig(
            id="example",
            base_url="https://api.example.com/v1",
            api_key="sk-x",
            protocol="openai",
        )
        model = ModelConfig(id="gpt-X")
        instance = build_chat_model(provider, model)
        assert isinstance(instance, ChatOpenAI)
        assert type(instance).__name__ == "_ReasoningAwareChatOpenAI"

    def test_anthropic_protocol_invokes_chat_anthropic(self) -> None:
        provider = ProviderConfig(
            id="anthropic",
            base_url="https://api.anthropic.com",
            api_key="sk-y",
            protocol="anthropic",
        )
        model = ModelConfig(id="claude-x")
        with patch("langchain_anthropic.ChatAnthropic") as mock_cls:
            build_chat_model(provider, model)
        mock_cls.assert_called_once()
        kwargs = mock_cls.call_args.kwargs
        assert kwargs["model"] == "claude-x"
        assert kwargs["api_key"] == "sk-y"

    def test_anthropic_native_tool_search_stamps_capability(self) -> None:
        provider = ProviderConfig(
            id="anthropic",
            base_url="https://api.anthropic.com",
            api_key="sk-y",
            protocol="anthropic",
        )
        model = ModelConfig(id="claude-tool-search", native_tool_search=True)
        with patch("langchain_anthropic.ChatAnthropic"):
            instance = build_chat_model(provider, model)

        assert instance._harness_native_tool_search is True
        assert instance._harness_tool_search_provider == "anthropic"

    def test_bedrock_protocol_reports_clear_import_error_when_missing(self) -> None:
        """When ``langchain_aws`` is not importable, surface a clear instruction."""
        provider = ProviderConfig(
            id="bedrock",
            base_url="https://bedrock-runtime.us-east-1.amazonaws.com",
            api_key="aws-x",
            protocol="bedrock",
        )
        model = ModelConfig(id="anthropic.claude-3")
        # Force the import inside ``_build_bedrock`` to fail by patching the
        # builtin import. We only need to intercept the specific module name.
        import builtins

        real_import = builtins.__import__

        def fake_import(name: str, *args: object, **kwargs: object) -> object:
            if name == "langchain_aws":
                raise ImportError("simulated missing langchain_aws")
            return real_import(name, *args, **kwargs)

        with (
            patch.object(builtins, "__import__", side_effect=fake_import),
            pytest.raises(ImportError, match="langchain-aws"),
        ):
            build_chat_model(provider, model)


class TestChatModelFactoryCaching:
    def _providers(self) -> list[ProviderConfig]:
        return [
            ProviderConfig(
                id="p",
                base_url="https://x",
                api_key="k",
                models=[ModelConfig(id="m")],
            )
        ]

    def test_caches_instances(self) -> None:
        factory = ChatModelFactory(self._providers())
        from langchain_openai import ChatOpenAI

        cls = _get_reasoning_aware_chat_openai(ChatOpenAI)
        with patch.object(cls, "__init__", return_value=None) as mock_init:
            first = factory.get_chat_model("p/m")
            second = factory.get_chat_model("p/m")
        assert first is second
        assert mock_init.call_count == 1

    def test_unknown_provider_raises(self) -> None:
        factory = ChatModelFactory(self._providers())
        with pytest.raises(ValueError, match="Unknown provider"):
            factory.get_chat_model("other/m")

    def test_unknown_model_raises(self) -> None:
        factory = ChatModelFactory(self._providers())
        with pytest.raises(ValueError, match=r"not found or disabled"):
            factory.get_chat_model("p/nonexistent")

    def test_accepts_list_directly(self) -> None:
        """Factory must accept list[ProviderConfig], not HarnessAgentConfig."""
        providers = self._providers()
        factory = ChatModelFactory(providers)
        assert factory is not None


class TestReasoningContentRoundTrip:
    """The DeepSeek thinking-mode bug: ``reasoning_content`` must round-trip.

    Upstream ``langchain-openai`` 1.x silently drops the field. Our subclass
    captures it on parse and re-emits it on serialize.
    """

    def _build(self) -> Any:
        provider = ProviderConfig(
            id="example",
            base_url="https://api.example.com/v1",
            api_key="sk-x",
            protocol="openai",
        )
        model = ModelConfig(id="thinking-model")
        return build_chat_model(provider, model)

    def test_create_chat_result_captures_reasoning_content(self) -> None:
        """A response with ``reasoning_content`` lands in ``additional_kwargs``."""
        from langchain_core.messages import AIMessage

        instance = self._build()
        response = {
            "id": "resp-1",
            "model": "thinking-model",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "Beijing weather is sunny.",
                        "reasoning_content": "thinking aloud here",
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }
        result = instance._create_chat_result(response)
        msg = result.generations[0].message
        assert isinstance(msg, AIMessage)
        assert msg.additional_kwargs.get("reasoning_content") == "thinking aloud here"

    def test_get_request_payload_re_emits_reasoning_content(self) -> None:
        """A round-tripped AIMessage must carry ``reasoning_content`` back out."""
        from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

        instance = self._build()
        ai = AIMessage(
            content="",
            additional_kwargs={"reasoning_content": "thinking again"},
            tool_calls=[
                {
                    "name": "get_weather",
                    "args": {"city": "Beijing"},
                    "id": "call_1",
                    "type": "tool_call",
                }
            ],
        )
        messages = [
            HumanMessage(content="weather?"),
            ai,
            ToolMessage(content="sunny", tool_call_id="call_1"),
        ]
        payload = instance._get_request_payload(messages)

        # Find the assistant entry in the rebuilt messages list.
        assistants = [m for m in payload["messages"] if m.get("role") == "assistant"]
        assert len(assistants) == 1
        assert assistants[0]["reasoning_content"] == "thinking again"

    def test_payload_drops_binary_file_blocks(self) -> None:
        """Office bytes must not be serialized as OpenAI ``file_data`` parts."""
        from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

        instance = self._build()
        original = [
            {
                "type": "file",
                "base64": "UEsDBBQAAAAI-pptx",
                "mime_type": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
                "filename": "iron-man.pptx",
            }
        ]
        tool = ToolMessage(content=list(original), tool_call_id="call_1")
        messages = [
            HumanMessage(content="这个文件啥内容"),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "read_file",
                        "args": {"file_path": "inbound/iron-man.pptx"},
                        "id": "call_1",
                        "type": "tool_call",
                    }
                ],
            ),
            tool,
        ]

        payload = instance._get_request_payload(messages)

        blob = str(payload["messages"])
        assert "UEsDBBQAAAAI-pptx" not in blob
        assert "file_data" not in blob
        assert "not sent to the model" in blob
        assert tool.content == original

    def test_payload_keeps_image_blocks_while_dropping_files(self) -> None:
        from langchain_core.messages import HumanMessage

        provider = ProviderConfig(
            id="example",
            base_url="https://api.example.com/v1",
            api_key="sk-x",
            protocol="openai",
        )
        instance = build_chat_model(provider, ModelConfig(id="vision", input=["text", "image"]))
        message = HumanMessage(
            content=[
                {"type": "text", "text": "see"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,aaaa"}},
                {"type": "file", "base64": "UEsDBBQAAAAI-pptx", "mime_type": "application/pdf"},
            ]
        )

        payload = instance._get_request_payload([message])

        content = payload["messages"][0]["content"]
        assert isinstance(content, list)
        assert any(block.get("type") == "image_url" for block in content if isinstance(block, dict))
        assert all(block.get("type") != "file" for block in content if isinstance(block, dict))
        assert message.content[2]["type"] == "file"

    def test_payload_unchanged_when_reasoning_content_absent(self) -> None:
        """No ``reasoning_content`` injected for normal AIMessages."""
        from langchain_core.messages import AIMessage, HumanMessage

        instance = self._build()
        messages = [
            HumanMessage(content="hi"),
            AIMessage(content="hello"),
        ]
        payload = instance._get_request_payload(messages)
        assistants = [m for m in payload["messages"] if m.get("role") == "assistant"]
        assert len(assistants) == 1
        assert "reasoning_content" not in assistants[0]

    def test_create_chat_result_no_op_without_reasoning_content(self) -> None:
        """Standard OpenAI response shouldn't gain a phantom ``reasoning_content``."""
        from langchain_core.messages import AIMessage

        instance = self._build()
        response = {
            "id": "resp-2",
            "model": "thinking-model",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "hi"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }
        result = instance._create_chat_result(response)
        msg = result.generations[0].message
        assert isinstance(msg, AIMessage)
        assert "reasoning_content" not in msg.additional_kwargs

    def test_subclass_is_memoised(self) -> None:
        """The subclass is built once per process and reused."""
        from langchain_openai import ChatOpenAI

        first = _get_reasoning_aware_chat_openai(ChatOpenAI)
        second = _get_reasoning_aware_chat_openai(ChatOpenAI)
        assert first is second
        assert issubclass(first, ChatOpenAI)


_STATELESS_UNSUPPORTED_PARAMS = (
    "background",
    "conversation",
    "max_output_tokens",
    "max_tool_calls",
    "metadata",
    "moderation",
    "multi_agent",
    "previous_response_id",
    "prompt",
    "prompt_cache_retention",
    "safety_identifier",
    "temperature",
    "top_logprobs",
    "top_p",
    "truncation",
    "user",
)


class TestStatelessResponses:
    """Responses calls that keep no server-side response state."""

    @staticmethod
    def _provider(**overrides: Any) -> ProviderConfig:
        data: dict[str, Any] = {
            "id": "responses-stateless",
            "protocol": "openai",
            "base_url": "https://api.example.com/v1",
            "api_key": "sk-initial",
            "headers": {"X-Account-Id": "test-account"},
            "stateless_responses": True,
            "unsupported_params": _STATELESS_UNSUPPORTED_PARAMS,
        }
        data.update(overrides)
        return ProviderConfig(**data)

    @classmethod
    def _build(
        cls,
        base_url: str = "https://api.example.com/v1",
        *,
        model_config: ModelConfig | None = None,
        stateless_responses: bool = True,
        unsupported_params: tuple[str, ...] = (),
    ) -> Any:
        return build_chat_model(
            cls._provider(
                base_url=base_url,
                api_key="sk-test",
                stateless_responses=stateless_responses,
                unsupported_params=unsupported_params,
            ),
            model_config or ModelConfig(id="gpt-5.5"),
        )

    @pytest.mark.asyncio
    async def test_stateless_responses_never_falls_back_to_chat_completions(self) -> None:
        from langchain_core.messages import HumanMessage
        from langchain_openai import ChatOpenAI

        instance = self._build(
            model_config=ModelConfig(id="gpt-5.5", api_mode="responses", api_fallback="chat_completions")
        )
        assert instance.use_responses_api is True
        assert getattr(instance, "_harness_api_fallback_model", None) is None
        error = TestResponsesApiFallback.UnsupportedEndpointError()
        with (
            patch.object(ChatOpenAI, "_agenerate", side_effect=error) as generate,
            pytest.raises(TestResponsesApiFallback.UnsupportedEndpointError),
        ):
            await instance._agenerate([HumanMessage(content="ping")])
        assert generate.call_count == 1

    def test_stateless_responses_overrides_default_api_mode_for_native_tool_search(self) -> None:
        instance = self._build(model_config=ModelConfig(id="gpt-5.5", native_tool_search=True))
        assert instance.use_responses_api is True
        assert instance._harness_native_tool_search is True

    def test_other_responses_endpoints_keep_their_instructions_behavior(self) -> None:
        instance = self._build(
            "https://api.example.com/v1",
            model_config=ModelConfig(id="gpt-5.5", api_mode="responses"),
            stateless_responses=False,
        )
        payload = instance._get_request_payload([("system", "Be concise."), ("human", "ping")])
        assert instance.use_responses_api is True
        assert "instructions" not in payload
        assert "store" not in payload
        assert payload["stream"] is False
        assert payload["input"][0]["content"] == "Be concise."

    @pytest.mark.parametrize("suffix", ["", "/"])
    def test_stateless_streaming_payload_and_headers(self, suffix: str) -> None:
        instance = self._build("https://api.example.com/v1" + suffix)
        payload = instance._get_request_payload([("human", "ping")])
        assert payload["store"] is False
        assert payload["stream"] is True
        assert "input" in payload and "messages" not in payload
        assert instance.use_previous_response_id is False
        assert instance.output_version == "responses/v1"
        assert instance.default_headers["X-Account-Id"] == "test-account"

    def test_system_and_tool_history_are_preserved_without_mutation(self) -> None:
        from copy import deepcopy

        from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

        history = [
            SystemMessage(content="Be concise."),
            HumanMessage(content="Echo hello."),
            AIMessage(
                content=[
                    {"type": "reasoning", "id": "rs_test", "summary": [], "encrypted_content": "opaque-test-reasoning"}
                ],
                tool_calls=[
                    {"name": "echo", "args": {"text": "hello"}, "id": "call_echo", "type": "tool_call"},
                ],
                response_metadata={"id": "resp_previous"},
            ),
            ToolMessage(content="hello", tool_call_id="call_echo"),
            SystemMessage(content="Keep the original instructions."),
            HumanMessage(content="Summarize the result."),
        ]
        before = deepcopy(history)
        payload = self._build()._get_request_payload(history)
        assert "previous_response_id" not in payload
        items = payload["input"]
        assert payload["instructions"] == "Be concise."
        assert [item["role"] for item in items if "role" in item] == ["user", "developer", "user"]
        assert next(item for item in items if item.get("role") == "developer")["content"] == (
            "Keep the original instructions."
        )
        call = next(item for item in items if item.get("type") == "function_call")
        result = next(item for item in items if item.get("type") == "function_call_output")
        assert call["call_id"] == result["call_id"] == "call_echo"
        assert result["output"] == "hello"
        reasoning = next(item for item in items if item.get("type") == "reasoning")
        assert reasoning["encrypted_content"] == "opaque-test-reasoning"
        assert history == before

    @pytest.mark.parametrize(
        "content, expected",
        [
            ("  Be concise.\n", "  Be concise.\n"),
            (
                [{"type": "text", "text": "Base rules."}, {"type": "text", "text": "Runtime rules."}],
                "Base rules.\n\nRuntime rules.",
            ),
        ],
    )
    def test_stateless_responses_extracts_instructions(self, content: Any, expected: str) -> None:
        from copy import deepcopy

        from langchain_core.messages import HumanMessage, SystemMessage

        history = [SystemMessage(content=content), HumanMessage(content="ping")]
        before = deepcopy(history)
        payload = self._build()._get_request_payload(history)
        assert payload["instructions"] == expected
        assert [item["role"] for item in payload["input"]] == ["user"]
        assert history == before

    @pytest.mark.parametrize("explicit", ["Caller rules.", "", None])
    @pytest.mark.parametrize("via_extra_body", [False, True])
    def test_explicit_instructions_leave_system_messages_in_input(self, explicit: Any, via_extra_body: bool) -> None:
        options = {"instructions": explicit}
        if via_extra_body:
            options = {"extra_body": options}
        payload = self._build()._get_request_payload(
            [("system", "Main rules."), ("human", "ping"), ("system", "Later rules.")], **options
        )
        target = payload["extra_body"] if via_extra_body else payload
        assert "instructions" in target
        assert target["instructions"] == explicit
        if via_extra_body:
            assert "instructions" not in payload
        assert [item["role"] for item in payload["input"]] == ["developer", "user", "developer"]
        assert payload["input"][0]["content"] == "Main rules."
        assert payload["input"][2]["content"] == "Later rules."

    @pytest.mark.parametrize(
        "history, roles",
        [
            ([("human", "ping")], ["user"]),
            ([("developer", "Developer rules."), ("human", "ping")], ["developer", "user"]),
            ([("human", "ping"), ("system", "Later rules.")], ["user", "developer"]),
        ],
    )
    def test_no_main_system_prompt_keeps_message_roles(self, history: Any, roles: list[str]) -> None:
        payload = self._build()._get_request_payload(history)
        assert "instructions" not in payload
        assert [item["role"] for item in payload["input"]] == roles

    @pytest.mark.parametrize(
        "base_url",
        [
            "https://api.openai.com/v1",
            "https://gateway.example.org/v1",
            "https://proxy.example.org/responses",
            "https://api.example.com/custom-backend",
        ],
    )
    def test_endpoints_without_stateless_flag_keep_chat_completions(self, base_url: str) -> None:
        instance = self._build(base_url, stateless_responses=False)
        payload = instance._get_request_payload([("system", "Be concise."), ("human", "ping")])
        assert "messages" in payload and "input" not in payload
        assert payload["messages"][0]["role"] == "system"
        assert "store" not in payload
        assert payload["stream"] is False

    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", ["ainvoke", "astream"])
    @pytest.mark.parametrize("bound_instructions", [False, True])
    async def test_http_request_and_sse_response(self, mode: str, bound_instructions: bool) -> None:
        import json

        import httpx
        from openai import AsyncOpenAI

        requests: list[httpx.Request] = []

        def handle(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            body = json.loads(request.content)
            assert request.url.path == "/v1/responses"
            assert request.headers["authorization"] == "Bearer sk-test"
            assert request.headers["x-account-id"] == "test-account"
            assert body["store"] is False
            assert body["stream"] is True
            if bound_instructions:
                assert body["instructions"] == "Caller rules."
                assert body["input"][0]["role"] == "developer"
                assert body["input"][0]["content"] == "Be concise."
            else:
                assert body["instructions"] == "Be concise."
                assert body["input"][0]["role"] == "user"
            assert "reasoning.encrypted_content" in body["include"]
            events = [
                {
                    "type": "response.output_text.delta",
                    "output_index": 0,
                    "content_index": 0,
                    "item_id": "msg_test",
                    "delta": "OK",
                },
                {
                    "type": "response.completed",
                    "response": {
                        "id": "resp_test",
                        "object": "response",
                        "created_at": 0,
                        "model": "gpt-5.5",
                        "status": "completed",
                        "output": [],
                        "parallel_tool_calls": True,
                        "tool_choice": "auto",
                        "tools": [],
                    },
                },
            ]
            sse = "".join("data: " + json.dumps(event) + "\n\n" for event in events)
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=sse)

        instance = self._build()
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
            instance.root_async_client = AsyncOpenAI(
                api_key="sk-test",
                base_url=instance.openai_api_base,
                default_headers=instance.default_headers,
                http_client=http,
            )
            messages = [("system", "Be concise."), ("human", "ping")]
            chat = instance.bind(instructions="Caller rules.") if bound_instructions else instance
            if mode == "ainvoke":
                result = await chat.ainvoke(messages)
                assert result.text == "OK"
            else:
                chunks = [chunk async for chunk in chat.astream(messages)]
                assert "".join(chunk.text for chunk in chunks) == "OK"
        assert len(requests) == 1

    def test_stateless_replay_does_not_reference_unstored_items(self) -> None:
        from langchain_core.messages import AIMessage, HumanMessage

        history = [
            HumanMessage(content="Say hello."),
            AIMessage(
                content=[
                    {"type": "text", "text": "Hello", "id": "msg_unstored"},
                    {"type": "reasoning", "id": "rs_unstored", "summary": []},
                ],
                response_metadata={"id": "resp_unstored"},
            ),
            HumanMessage(content="Repeat that."),
        ]
        payload = self._build()._get_request_payload(history)
        assert "previous_response_id" not in payload
        assistant = next(item for item in payload["input"] if item.get("role") == "assistant")
        assert "id" not in assistant
        assert assistant["content"][0]["text"] == "Hello"
        assert not any(item.get("type") == "reasoning" for item in payload["input"])

    def test_flag_enables_stateless_responses(self) -> None:
        instance = build_chat_model(self._provider(), ModelConfig(id="gpt-5.5"))
        payload = instance._get_request_payload([("system", "Be concise."), ("human", "ping")])
        assert instance.use_responses_api is True
        assert instance.use_previous_response_id is False
        assert payload["store"] is False
        assert payload["stream"] is True
        assert payload["instructions"] == "Be concise."
        assert not any(item.get("role") == "system" for item in payload["input"])

    def test_unsupported_params_stripped(self) -> None:
        instance = build_chat_model(self._provider(), ModelConfig(id="gpt-5.5"))
        payload = instance._get_request_payload(
            [("human", "ping")],
            temperature=0.2,
            top_p=0.9,
            max_output_tokens=128,
            metadata={"k": "v"},
            user="u",
            truncation="auto",
            extra_body={"temperature": 0.5, "keep_me": True},
        )
        for key in ("temperature", "top_p", "max_output_tokens", "metadata", "user", "truncation"):
            assert key not in payload
        assert payload["extra_body"] == {"keep_me": True}

    def test_plain_openai_provider_is_unaffected(self) -> None:
        instance = build_chat_model(
            self._provider(stateless_responses=False, unsupported_params=()),
            ModelConfig(id="gpt-5.5"),
        )
        payload = instance._get_request_payload([("system", "Be concise."), ("human", "ping")])
        assert "messages" in payload and "store" not in payload

    def test_unsupported_params_are_independent_of_stateless_responses(self) -> None:
        instance = build_chat_model(
            self._provider(stateless_responses=False, unsupported_params=("temperature", "user")),
            ModelConfig(id="gpt-5.5"),
        )
        payload = instance._get_request_payload([("human", "ping")], temperature=0.2, user="u", top_p=0.9)
        assert payload["top_p"] == 0.9
        assert "temperature" not in payload
        assert "user" not in payload
        assert "store" not in payload

    def test_flags_round_trip_through_dict(self) -> None:
        provider = self._provider(api_key_provider=lambda: "x")
        data = provider.to_dict()
        assert data["stateless_responses"] is True
        assert data["unsupported_params"] == list(_STATELESS_UNSUPPORTED_PARAMS)
        assert "api_key_provider" not in data
        restored = ProviderConfig.from_dict(data)
        assert restored.stateless_responses is True
        assert restored.unsupported_params == _STATELESS_UNSUPPORTED_PARAMS
        assert restored.api_key_provider is None

    def test_unknown_dict_fields_do_not_enable_stateless_responses(self) -> None:
        restored = ProviderConfig.from_dict(
            {
                "id": "responses-stateless",
                "base_url": "https://api.example.com/v1",
                "api_key": "sk-initial",
                "legacy_auth_mode": "dynamic",
                "legacy_stateless_flag": True,
            }
        )
        assert restored.stateless_responses is False
        assert restored.unsupported_params == ()

    @pytest.mark.asyncio
    async def test_dynamic_api_key_provider(self) -> None:
        import json

        import httpx

        tokens = iter(["token-1", "token-2"])
        seen: list[str] = []

        def handle(request: httpx.Request) -> httpx.Response:
            assert request.url.host == "api.example.com"
            assert request.url.path == "/v1/responses"
            seen.append(request.headers["authorization"])
            body = json.loads(request.content)
            assert body["store"] is False
            assert body["stream"] is True
            events = [
                {
                    "type": "response.output_text.delta",
                    "output_index": 0,
                    "content_index": 0,
                    "item_id": "msg_test",
                    "delta": "OK",
                },
                {
                    "type": "response.completed",
                    "response": {
                        "id": "resp_test",
                        "object": "response",
                        "created_at": 0,
                        "model": "gpt-5.5",
                        "status": "completed",
                        "output": [],
                        "parallel_tool_calls": True,
                        "tool_choice": "auto",
                        "tools": [],
                    },
                },
            ]
            sse = "".join("data: " + json.dumps(event) + "\n\n" for event in events)
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=sse)

        provider = self._provider(api_key_provider=lambda: next(tokens))
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
            instance = build_chat_model(provider, ModelConfig(id="gpt-5.5"))
            # Keep the client LangChain built (with the key supplier); swap transport only.
            instance.root_async_client._client = http
            for _ in range(2):
                result = await instance.ainvoke([("human", "ping")])
                assert result.text == "OK"
        assert seen == ["Bearer token-1", "Bearer token-2"]

    def test_api_key_provider_is_passed_to_client(self) -> None:
        def supplier() -> str:
            return "token-fresh"

        instance = build_chat_model(self._provider(api_key_provider=supplier), ModelConfig(id="gpt-5.5"))
        assert callable(instance.openai_api_key)


class TestResponsesApiFallback:
    class UnsupportedEndpointError(Exception):
        status_code = 404
        body = {"error": {"message": "Not Found"}}

    def _build(self) -> Any:
        provider = ProviderConfig(
            id="example",
            base_url="https://api.example.com/v1",
            api_key="sk-x",
            protocol="openai",
        )
        model = ModelConfig(
            id="responses-model",
            api_mode="responses",
            api_fallback="chat_completions",
        )
        return build_chat_model(provider, model)

    @pytest.mark.parametrize("status_code", [404, 405, 501])
    def test_endpoint_status_is_eligible(self, status_code: int) -> None:
        exc = self.UnsupportedEndpointError()
        exc.status_code = status_code
        assert _is_responses_api_unsupported_error(exc) is True

    @pytest.mark.parametrize("status_code", [401, 403, 429, 500, 503])
    def test_operational_error_is_not_eligible(self, status_code: int) -> None:
        exc = self.UnsupportedEndpointError()
        exc.status_code = status_code
        assert _is_responses_api_unsupported_error(exc) is False

    def test_explicit_unsupported_400_is_eligible(self) -> None:
        exc = self.UnsupportedEndpointError("This model does not support Responses API")
        exc.status_code = 400
        assert _is_responses_api_unsupported_error(exc) is True

    def test_generic_400_is_not_eligible(self) -> None:
        exc = self.UnsupportedEndpointError("invalid tool schema")
        exc.status_code = 400
        exc.body = {"error": {"message": "invalid tool schema"}}
        assert _is_responses_api_unsupported_error(exc) is False

    def test_non_streaming_call_falls_back_and_marks_result(self) -> None:
        from langchain_core.messages import AIMessage, HumanMessage
        from langchain_core.outputs import ChatGeneration, ChatResult
        from langchain_openai import ChatOpenAI

        instance = self._build()
        expected = ChatResult(generations=[ChatGeneration(message=AIMessage(content="ok"))])
        with patch.object(
            ChatOpenAI,
            "_generate",
            side_effect=[self.UnsupportedEndpointError(), expected],
        ) as generate:
            result = instance._generate([HumanMessage(content="ping")])

        assert generate.call_count == 2
        assert result.generations[0].message.response_metadata["api_fallback"] == "chat_completions"

    @pytest.mark.asyncio
    async def test_async_non_streaming_call_falls_back_and_marks_result(self) -> None:
        from langchain_core.messages import AIMessage, HumanMessage
        from langchain_core.outputs import ChatGeneration, ChatResult
        from langchain_openai import ChatOpenAI

        instance = self._build()
        expected = ChatResult(generations=[ChatGeneration(message=AIMessage(content="ok"))])
        calls = 0

        async def fake_agenerate(_model: Any, *_args: Any, **_kwargs: Any) -> ChatResult:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise self.UnsupportedEndpointError()
            return expected

        with patch.object(ChatOpenAI, "_agenerate", new=fake_agenerate):
            result = await instance._agenerate([HumanMessage(content="ping")])

        assert calls == 2
        assert result.generations[0].message.response_metadata["api_fallback"] == "chat_completions"

    def test_responses_only_request_option_disables_fallback(self) -> None:
        from langchain_core.messages import HumanMessage
        from langchain_openai import ChatOpenAI

        instance = self._build()
        with (
            patch.object(
                ChatOpenAI,
                "_generate",
                side_effect=self.UnsupportedEndpointError(),
            ) as generate,
            pytest.raises(self.UnsupportedEndpointError),
        ):
            instance._generate(
                [HumanMessage(content="ping")],
                previous_response_id="resp_123",
            )

        assert generate.call_count == 1

    def test_stream_falls_back_only_before_first_chunk(self) -> None:
        from langchain_core.messages import AIMessageChunk, HumanMessage
        from langchain_core.outputs import ChatGenerationChunk
        from langchain_openai import ChatOpenAI

        instance = self._build()

        def fake_stream(model: Any, *_args: Any, **_kwargs: Any) -> Any:
            if model.use_responses_api:
                raise self.UnsupportedEndpointError()
            yield ChatGenerationChunk(message=AIMessageChunk(content="ok"))

        with patch.object(ChatOpenAI, "_stream", new=fake_stream):
            chunks = list(instance._stream([HumanMessage(content="ping")]))

        assert len(chunks) == 1
        assert chunks[0].message.response_metadata["api_fallback"] == "chat_completions"

    def test_stream_does_not_fallback_after_first_chunk(self) -> None:
        from langchain_core.messages import AIMessageChunk, HumanMessage
        from langchain_core.outputs import ChatGenerationChunk
        from langchain_openai import ChatOpenAI

        instance = self._build()
        fallback_calls = 0

        def fake_stream(model: Any, *_args: Any, **_kwargs: Any) -> Any:
            nonlocal fallback_calls
            if model.use_responses_api:
                yield ChatGenerationChunk(message=AIMessageChunk(content="partial"))
                raise self.UnsupportedEndpointError()
            fallback_calls += 1
            yield ChatGenerationChunk(message=AIMessageChunk(content="duplicate"))

        with (
            patch.object(ChatOpenAI, "_stream", new=fake_stream),
            pytest.raises(self.UnsupportedEndpointError),
        ):
            list(instance._stream([HumanMessage(content="ping")]))

        assert fallback_calls == 0


class TestRetainFinalStreamUsage:
    """Cumulative usage on every chunk must survive as the final total only."""

    def _build(self) -> Any:
        return build_chat_model(
            ProviderConfig(
                id="example",
                base_url="https://api.example.com/v1",
                api_key="sk-test",
                protocol="openai",
            ),
            ModelConfig(id="demo"),
        )

    def test_intermediate_chunks_lose_usage_final_keeps_it(self) -> None:
        from langchain_core.messages import AIMessageChunk, HumanMessage
        from langchain_core.outputs import ChatGenerationChunk
        from langchain_openai import ChatOpenAI

        instance = self._build()

        def fake_stream(model: Any, *_args: Any, **_kwargs: Any) -> Any:
            del model
            for text, out_tokens in (("Hel", 1), ("lo", 2), ("!", 3)):
                yield ChatGenerationChunk(
                    message=AIMessageChunk(
                        content=text,
                        usage_metadata={
                            "input_tokens": 10,
                            "output_tokens": out_tokens,
                            "total_tokens": 10 + out_tokens,
                        },
                        response_metadata={
                            "token_usage": {"prompt_tokens": 10, "completion_tokens": out_tokens},
                            "model_name": "demo",
                        },
                    )
                )

        with patch.object(ChatOpenAI, "_stream", new=fake_stream):
            chunks = list(instance._stream([HumanMessage(content="ping")]))

        assert len(chunks) == 3
        assert chunks[0].message.usage_metadata is None
        assert "token_usage" not in chunks[0].message.response_metadata
        assert chunks[0].message.response_metadata["model_name"] == "demo"
        assert chunks[1].message.usage_metadata is None
        assert chunks[2].message.usage_metadata == {
            "input_tokens": 10,
            "output_tokens": 3,
            "total_tokens": 13,
        }
        assert chunks[2].message.response_metadata["token_usage"] == {
            "prompt_tokens": 10,
            "completion_tokens": 3,
        }
        merged = chunks[0].message + chunks[1].message + chunks[2].message
        assert merged.usage_metadata == {
            "input_tokens": 10,
            "output_tokens": 3,
            "total_tokens": 13,
        }
        assert merged.response_metadata["token_usage"] == {
            "prompt_tokens": 10,
            "completion_tokens": 3,
        }
        assert merged.content == "Hello!"

    @pytest.mark.asyncio
    async def test_async_stream_retains_final_usage(self) -> None:
        from langchain_core.messages import AIMessageChunk, HumanMessage
        from langchain_core.outputs import ChatGenerationChunk
        from langchain_openai import ChatOpenAI

        instance = self._build()

        async def fake_astream(model: Any, *_args: Any, **_kwargs: Any) -> Any:
            del model
            for text, out_tokens in (("a", 1), ("b", 2)):
                yield ChatGenerationChunk(
                    message=AIMessageChunk(
                        content=text,
                        usage_metadata={
                            "input_tokens": 7,
                            "output_tokens": out_tokens,
                            "total_tokens": 7 + out_tokens,
                        },
                    )
                )

        with patch.object(ChatOpenAI, "_astream", new=fake_astream):
            chunks = [chunk async for chunk in instance._astream([HumanMessage(content="ping")])]

        assert chunks[0].message.usage_metadata is None
        assert chunks[1].message.usage_metadata == {
            "input_tokens": 7,
            "output_tokens": 2,
            "total_tokens": 9,
        }
        merged = chunks[0].message + chunks[1].message
        assert merged.usage_metadata["input_tokens"] == 7
        assert merged.content == "ab"

    def test_single_chunk_keeps_usage(self) -> None:
        from langchain_core.messages import AIMessageChunk, HumanMessage
        from langchain_core.outputs import ChatGenerationChunk
        from langchain_openai import ChatOpenAI

        instance = self._build()
        usage = {"input_tokens": 4, "output_tokens": 1, "total_tokens": 5}

        def fake_stream(model: Any, *_args: Any, **_kwargs: Any) -> Any:
            del model
            yield ChatGenerationChunk(message=AIMessageChunk(content="ok", usage_metadata=usage))

        with patch.object(ChatOpenAI, "_stream", new=fake_stream):
            chunks = list(instance._stream([HumanMessage(content="ping")]))

        assert len(chunks) == 1
        assert chunks[0].message.usage_metadata == usage

    def test_stream_error_flushes_buffered_chunk(self) -> None:
        from langchain_core.messages import AIMessageChunk, HumanMessage
        from langchain_core.outputs import ChatGenerationChunk
        from langchain_openai import ChatOpenAI

        instance = self._build()

        def fake_stream(model: Any, *_args: Any, **_kwargs: Any) -> Any:
            del model
            yield ChatGenerationChunk(
                message=AIMessageChunk(
                    content="partial",
                    usage_metadata={"input_tokens": 3, "output_tokens": 1, "total_tokens": 4},
                )
            )
            raise RuntimeError("boom")

        seen: list[Any] = []
        with (
            patch.object(ChatOpenAI, "_stream", new=fake_stream),
            pytest.raises(RuntimeError, match="boom"),
        ):
            for chunk in instance._stream([HumanMessage(content="ping")]):
                seen.append(chunk)

        assert len(seen) == 1
        assert seen[0].message.content == "partial"
        assert seen[0].message.usage_metadata["input_tokens"] == 3

    def test_chunk_without_usage_strips_wire_usage(self) -> None:
        from langchain_core.messages import AIMessageChunk
        from langchain_core.outputs import ChatGenerationChunk

        from octop_harness.llm.factory import _chunk_without_usage

        chunk = ChatGenerationChunk(
            message=AIMessageChunk(
                content="x",
                usage_metadata={"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
                response_metadata={"token_usage": {"prompt_tokens": 1}, "model_name": "demo"},
            )
        )
        cleaned = _chunk_without_usage(chunk)
        assert cleaned.message.usage_metadata is None
        assert "token_usage" not in cleaned.message.response_metadata
        assert cleaned.message.response_metadata["model_name"] == "demo"
        assert cleaned.message.content == "x"
        assert chunk.message.usage_metadata is not None


class TestGeminiToolCallThoughtSignatures:
    """Gemini OpenAI-compatible endpoints require tool-call thought signatures on replay."""

    def _build(
        self,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai",
        model_id: str = "gemini-4-neon",
    ) -> Any:
        provider = ProviderConfig(
            id="gemini",
            base_url=base_url,
            api_key="AIza-test",
            protocol="openai",
        )
        return build_chat_model(provider, ModelConfig(id=model_id))

    def test_create_chat_result_captures_signature_from_dict_and_sdk_response(self) -> None:
        from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
        from openai.types.chat import ChatCompletion

        instance = self._build()
        raw_response = {
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 1,
            "model": "gemini-4-neon",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_signed",
                                "type": "function",
                                "function": {"name": "read_file", "arguments": '{"path": "a.txt"}'},
                                "extra_content": {"google": {"thought_signature": "sig-alpha"}},
                            },
                            {
                                "id": "call_unsigned",
                                "type": "function",
                                "function": {"name": "read_file", "arguments": '{"path": "b.txt"}'},
                            },
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
        }

        for response in (raw_response, ChatCompletion.model_validate(raw_response)):
            result = instance._create_chat_result(response)
            msg = result.generations[0].message
            assert isinstance(msg, AIMessage)
            payload = instance._get_request_payload(
                [
                    HumanMessage(content="read both"),
                    msg,
                    ToolMessage(content="A", tool_call_id="call_signed"),
                    ToolMessage(content="B", tool_call_id="call_unsigned"),
                ]
            )
            assistant = next(m for m in payload["messages"] if m.get("role") == "assistant")
            by_id = {tc["id"]: tc for tc in assistant["tool_calls"]}
            assert by_id["call_signed"]["extra_content"] == {"google": {"thought_signature": "sig-alpha"}}
            assert "extra_content" not in by_id["call_unsigned"]

    def test_stream_chunk_backfills_missing_index_and_preserves_parallel_calls(self) -> None:
        from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage

        instance = self._build()
        chunk_1 = {
            "id": "chatcmpl-s1",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "read_file", "arguments": '{"path": "a.txt"}'},
                                "extra_content": {"google": {"thought_signature": "sig-stream-1"}},
                            }
                        ],
                    },
                }
            ],
        }
        chunk_2 = {
            "id": "chatcmpl-s1",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "id": "call_2",
                                "type": "function",
                                "function": {"name": "read_file", "arguments": '{"path": "b.txt"}'},
                            }
                        ],
                    },
                }
            ],
        }

        gen_1 = instance._convert_chunk_to_generation_chunk(chunk_1, AIMessageChunk, None)
        gen_2 = instance._convert_chunk_to_generation_chunk(chunk_2, AIMessageChunk, None)
        # Input chunk dicts should not be mutated in place.
        assert "index" not in chunk_1["choices"][0]["delta"]["tool_calls"][0]
        assert "index" not in chunk_2["choices"][0]["delta"]["tool_calls"][0]

        merged = gen_1.message + gen_2.message
        assert [tc["id"] for tc in merged.tool_calls] == ["call_1", "call_2"]

        replayed = AIMessage(
            content=merged.content,
            tool_calls=list(merged.tool_calls),
            additional_kwargs=dict(merged.additional_kwargs),
        )
        payload = instance._get_request_payload(
            [
                HumanMessage(content="read both"),
                replayed,
                ToolMessage(content="A", tool_call_id="call_1"),
                ToolMessage(content="B", tool_call_id="call_2"),
            ]
        )
        assistant = next(m for m in payload["messages"] if m.get("role") == "assistant")
        by_id = {tc["id"]: tc for tc in assistant["tool_calls"]}
        assert by_id["call_1"]["extra_content"] == {"google": {"thought_signature": "sig-stream-1"}}
        assert "extra_content" not in by_id["call_2"]

    def test_stream_chunk_bridges_late_signature_by_index_across_json_and_reordering(self) -> None:
        from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage

        instance = self._build()
        deltas = [
            {
                "id": "chatcmpl-s2",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_a",
                                    "type": "function",
                                    "function": {"name": "tool_a", "arguments": "{}"},
                                }
                            ],
                        },
                    }
                ],
            },
            {
                "id": "chatcmpl-s2",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 1,
                                    "id": "call_b",
                                    "type": "function",
                                    "function": {"name": "tool_b", "arguments": "{}"},
                                }
                            ],
                        },
                    }
                ],
            },
            {
                "id": "chatcmpl-s2",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 1,
                                    "function": {"arguments": ""},
                                    "extra_content": {"google": {"thought_signature": "sig-late-b"}},
                                }
                            ],
                        },
                    }
                ],
            },
        ]

        merged: Any = None
        for delta in deltas:
            gen = instance._convert_chunk_to_generation_chunk(delta, AIMessageChunk, None)
            merged = gen.message if merged is None else merged + gen.message

        rebuilt = AIMessage(
            content=merged.content,
            tool_calls=list(reversed(merged.tool_calls)),
            additional_kwargs=dict(merged.additional_kwargs),
        )
        restored = AIMessage.model_validate_json(rebuilt.model_dump_json())
        payload = instance._get_request_payload(
            [
                HumanMessage(content="run both"),
                restored,
                ToolMessage(content="B", tool_call_id="call_b"),
                ToolMessage(content="A", tool_call_id="call_a"),
            ]
        )
        assistant = next(m for m in payload["messages"] if m.get("role") == "assistant")
        by_id = {tc["id"]: tc for tc in assistant["tool_calls"]}
        assert by_id["call_b"]["extra_content"] == {"google": {"thought_signature": "sig-late-b"}}
        assert "extra_content" not in by_id["call_a"]

    @pytest.mark.parametrize(
        ("base_url", "expected"),
        [
            ("https://generativelanguage.googleapis.com/v1beta/openai", True),
            ("https://aiplatform.googleapis.com/v1/projects/p/locations/global/endpoints/openapi", True),
            (
                "https://us-central1-aiplatform.googleapis.com/v1/projects/p/locations/us-central1/endpoints/openapi",
                True,
            ),
            (
                "https://europe-west4-aiplatform.googleapis.com/v1beta1/projects/p/locations/europe-west4/endpoints/openapi",
                True,
            ),
            ("https://api.openai.com/v1", False),
            ("http://generativelanguage.googleapis.com/v1beta/openai", False),
            ("https://generativelanguage.googleapis.com.evil.invalid/v1", False),
            ("https://evil.generativelanguage.googleapis.com/v1", False),
            ("https://evil.us-central1-aiplatform.googleapis.com/v1", False),
            ("https://-aiplatform.googleapis.com/v1", False),
        ],
    )
    def test_endpoint_matching_and_isolation(self, base_url: str, expected: bool) -> None:
        from langchain_core.messages import HumanMessage, ToolMessage

        gemini_model = self._build()
        target_model = self._build(base_url=base_url)

        raw_response = {
            "id": "chatcmpl-iso",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_iso",
                                "type": "function",
                                "function": {"name": "read_file", "arguments": '{"path": "x"}'},
                                "extra_content": {"google": {"thought_signature": "sig-iso"}},
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
        }

        # Check capture isolation on target_model itself.
        captured = target_model._create_chat_result(raw_response).generations[0].message
        assert ("_harness_gemini_tool_calls" in captured.additional_kwargs) is expected

        # Check replay isolation when history came from Gemini (e.g. model switch).
        gemini_msg = gemini_model._create_chat_result(raw_response).generations[0].message
        payload = target_model._get_request_payload(
            [
                HumanMessage(content="read x"),
                gemini_msg,
                ToolMessage(content="ok", tool_call_id="call_iso"),
            ]
        )
        assistant = next(m for m in payload["messages"] if m.get("role") == "assistant")
        if expected:
            assert assistant["tool_calls"][0]["extra_content"] == {"google": {"thought_signature": "sig-iso"}}
        else:
            assert "extra_content" not in assistant["tool_calls"][0]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("mode", ["ainvoke", "astream"])
    async def test_http_two_turn_tool_round_trip(self, mode: str) -> None:
        import json

        import httpx
        from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
        from openai import AsyncOpenAI

        captured_bodies: list[dict[str, Any]] = []

        def handle(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            captured_bodies.append(body)
            if len(captured_bodies) == 1:
                if mode == "ainvoke":
                    return httpx.Response(
                        200,
                        json={
                            "id": "chatcmpl-turn1",
                            "object": "chat.completion",
                            "created": 1,
                            "model": "gemini-4-neon",
                            "choices": [
                                {
                                    "index": 0,
                                    "message": {
                                        "role": "assistant",
                                        "content": None,
                                        "tool_calls": [
                                            {
                                                "id": "call_turn1",
                                                "type": "function",
                                                "function": {"name": "read_file", "arguments": '{"path": "a.txt"}'},
                                                "extra_content": {"google": {"thought_signature": "sig-turn1"}},
                                            },
                                            {
                                                "id": "call_turn1_b",
                                                "type": "function",
                                                "function": {"name": "read_file", "arguments": '{"path": "b.txt"}'},
                                            },
                                        ],
                                    },
                                    "finish_reason": "tool_calls",
                                }
                            ],
                        },
                    )
                events = [
                    {
                        "id": "chatcmpl-turn1",
                        "object": "chat.completion.chunk",
                        "created": 1,
                        "model": "gemini-4-neon",
                        "choices": [
                            {
                                "index": 0,
                                "delta": {
                                    "role": "assistant",
                                    "tool_calls": [
                                        {
                                            "id": "call_turn1",
                                            "type": "function",
                                            "function": {"name": "read_file", "arguments": '{"path": "a.txt"}'},
                                            "extra_content": {"google": {"thought_signature": "sig-turn1"}},
                                        }
                                    ],
                                },
                                "finish_reason": None,
                            }
                        ],
                    },
                    {
                        "id": "chatcmpl-turn1",
                        "object": "chat.completion.chunk",
                        "created": 1,
                        "model": "gemini-4-neon",
                        "choices": [
                            {
                                "index": 0,
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "id": "call_turn1_b",
                                            "type": "function",
                                            "function": {"name": "read_file", "arguments": '{"path": "b.txt"}'},
                                        }
                                    ],
                                },
                                "finish_reason": "tool_calls",
                            }
                        ],
                    },
                ]
                sse = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"
                return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=sse)

            if mode == "ainvoke":
                return httpx.Response(
                    200,
                    json={
                        "id": "chatcmpl-turn2",
                        "object": "chat.completion",
                        "created": 2,
                        "model": "gemini-4-neon",
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": "done"},
                                "finish_reason": "stop",
                            }
                        ],
                    },
                )
            sse = (
                "data: "
                + json.dumps(
                    {
                        "id": "chatcmpl-turn2",
                        "object": "chat.completion.chunk",
                        "created": 2,
                        "model": "gemini-4-neon",
                        "choices": [
                            {"index": 0, "delta": {"role": "assistant", "content": "done"}, "finish_reason": "stop"}
                        ],
                    }
                )
                + "\n\ndata: [DONE]\n\n"
            )
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=sse)

        instance = self._build()
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
            client = AsyncOpenAI(
                api_key="AIza-test",
                base_url=instance.openai_api_base,
                http_client=http,
            )
            instance.root_async_client = client
            instance.async_client = client.chat.completions
            turn1_input = [HumanMessage(content="read files")]
            if mode == "ainvoke":
                turn1_msg = await instance.ainvoke(turn1_input)
            else:
                acc: Any = None
                async for chunk in instance.astream(turn1_input):
                    acc = chunk if acc is None else acc + chunk
                turn1_msg = AIMessage(
                    content=acc.content,
                    tool_calls=list(acc.tool_calls),
                    additional_kwargs=dict(acc.additional_kwargs),
                )

            assert [tc["id"] for tc in turn1_msg.tool_calls] == ["call_turn1", "call_turn1_b"]

            turn2_input = [
                HumanMessage(content="read files"),
                turn1_msg,
                ToolMessage(content="A", tool_call_id="call_turn1"),
                ToolMessage(content="B", tool_call_id="call_turn1_b"),
            ]
            if mode == "ainvoke":
                turn2_msg = await instance.ainvoke(turn2_input)
                assert turn2_msg.content == "done"
            else:
                text = "".join([str(chunk.content) async for chunk in instance.astream(turn2_input)])
                assert text == "done"

        assert len(captured_bodies) == 2
        assistant_out = next(m for m in captured_bodies[1]["messages"] if m.get("role") == "assistant")
        by_id = {tc["id"]: tc for tc in assistant_out["tool_calls"]}
        assert by_id["call_turn1"]["extra_content"] == {"google": {"thought_signature": "sig-turn1"}}
        assert "extra_content" not in by_id["call_turn1_b"]

    @pytest.mark.parametrize(
        ("first_sig", "second_sig", "expected_sig"),
        [
            ("SIG1", "SIG1", "SIG1"),
            ("SIG1", "SIG2", "SIG2"),
        ],
    )
    def test_stream_chunk_repeated_signature_does_not_concatenate(
        self,
        first_sig: str,
        second_sig: str,
        expected_sig: str,
    ) -> None:
        from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage

        instance = self._build()
        delta_1 = {
            "id": "chatcmpl-dup",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "id": "call_dup",
                                "type": "function",
                                "function": {"name": "read_file", "arguments": '{"path": '},
                                "extra_content": {"google": {"thought_signature": first_sig}},
                            }
                        ],
                    },
                }
            ],
        }
        delta_2 = {
            "id": "chatcmpl-dup",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "id": "call_dup",
                                "type": "function",
                                "function": {"arguments": '"a.txt"}'},
                                "extra_content": {"google": {"thought_signature": second_sig}},
                            }
                        ],
                    },
                }
            ],
        }

        gen_1 = instance._convert_chunk_to_generation_chunk(delta_1, AIMessageChunk, None)
        gen_2 = instance._convert_chunk_to_generation_chunk(delta_2, AIMessageChunk, None)
        merged = gen_1.message + gen_2.message

        replayed = AIMessage(
            content=merged.content,
            tool_calls=list(merged.tool_calls),
            additional_kwargs=dict(merged.additional_kwargs),
        )
        payload = instance._get_request_payload(
            [
                HumanMessage(content="read a"),
                replayed,
                ToolMessage(content="A", tool_call_id="call_dup"),
            ]
        )
        assistant = next(m for m in payload["messages"] if m.get("role") == "assistant")
        assert assistant["tool_calls"][0]["extra_content"] == {
            "google": {"thought_signature": expected_sig},
        }
