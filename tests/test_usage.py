"""Provider-neutral token usage normalization and aux callback tests."""

from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage

from octop_harness import AuxUsageEvent, HarnessAgentConfig
from octop_harness.memory.llm_client import HarnessAgentLLMClient
from octop_harness.usage import extract_message_usage, normalize_usage_metadata


def test_normalize_openai_cache_hit_is_disjoint() -> None:
    usage = normalize_usage_metadata(
        {
            "input_tokens": 1_000,
            "output_tokens": 80,
            "input_token_details": {"cache_read": 700},
            "output_token_details": {"reasoning": 30},
        }
    )

    assert usage == {
        "input_tokens": 1_000,
        "uncached_input_tokens": 300,
        "cache_read_tokens": 700,
        "cache_write_tokens": 0,
        "output_tokens": 80,
        "reasoning_tokens": 30,
        "total_tokens": 1_080,
    }


def test_normalize_anthropic_cache_creation_is_disjoint() -> None:
    usage = normalize_usage_metadata(
        {
            "input_tokens": 1_200,
            "output_tokens": 20,
            "input_token_details": {
                "cache_read": 800,
                "cache_creation": 250,
            },
        }
    )

    assert usage["uncached_input_tokens"] == 150
    assert usage["cache_read_tokens"] == 800
    assert usage["cache_write_tokens"] == 250
    assert usage["input_tokens"] == 1_200


def test_normalize_deepseek_wire_cache_hit() -> None:
    usage = normalize_usage_metadata(
        {
            "prompt_tokens": 900,
            "completion_tokens": 40,
            "prompt_cache_hit_tokens": 600,
        }
    )

    assert usage["uncached_input_tokens"] == 300
    assert usage["cache_read_tokens"] == 600
    assert usage["total_tokens"] == 940


def test_extract_message_usage_reads_metadata_and_response_model() -> None:
    msg = AIMessage(
        content="ok",
        usage_metadata={"input_tokens": 500, "output_tokens": 50, "total_tokens": 550},
        response_metadata={"model_name": "deepseek-v4.1-flash"},
    )
    extracted = extract_message_usage(msg)
    assert extracted is not None
    usage, resp_model = extracted
    assert usage["input_tokens"] == 500
    assert usage["output_tokens"] == 50
    assert usage["total_tokens"] == 550
    assert resp_model == "deepseek-v4.1-flash"


def test_config_on_aux_usage_is_skipped_in_serialization(tmp_path: Path) -> None:
    events: list[AuxUsageEvent] = []
    cfg = HarnessAgentConfig(workspace_dir=tmp_path, on_aux_usage=events.append)
    dumped = cfg.to_dict()
    assert "on_aux_usage" not in dumped
    restored = HarnessAgentConfig.from_dict({**dumped, "on_aux_usage": "ignored"})
    assert restored.on_aux_usage is None


def test_memory_llm_client_emits_aux_usage_and_isolates_callback_errors() -> None:
    class _FakeModel:
        def invoke(self, _messages: Any, **_kwargs: Any) -> AIMessage:
            return AIMessage(
                content='{"atoms": []}',
                usage_metadata={"input_tokens": 320, "output_tokens": 40, "total_tokens": 360},
                response_metadata={"model_name": "gpt-5-mini"},
            )

    class _FakeFactory:
        def get_chat_model(self, _ref: str, **_kwargs: Any) -> _FakeModel:
            return _FakeModel()

    received: list[AuxUsageEvent] = []
    client = HarnessAgentLLMClient(
        _FakeFactory(),  # type: ignore[arg-type]
        default_model="openai/gpt-5-mini",
        on_aux_usage=received.append,
    )
    assert client.call_llm("extract memory") == '{"atoms": []}'
    assert len(received) == 1
    assert received[0].source == "memory_extract"
    assert received[0].model_ref == "openai/gpt-5-mini"
    assert received[0].response_model == "gpt-5-mini"
    assert received[0].usage["total_tokens"] == 360

    def _boom(_event: AuxUsageEvent) -> None:
        raise RuntimeError("host hook error")

    resilient = HarnessAgentLLMClient(
        _FakeFactory(),  # type: ignore[arg-type]
        default_model="openai/gpt-5-mini",
        on_aux_usage=_boom,
    )
    assert resilient.call_llm("extract memory") == '{"atoms": []}'
