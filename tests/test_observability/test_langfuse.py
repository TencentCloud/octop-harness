"""Tests for Langfuse tracing in octop-harness."""

from __future__ import annotations

import logging
from unittest import mock

import pytest
from opentelemetry.sdk.trace.export import SpanExportResult

from octop_harness.observability.langfuse import (
    LangfuseConfig,
    LangfuseTracer,
    _ResilientSpanExporter,
)
from octop_harness.request import ChatRequest


def test_enrich_request_disabled_returns_unchanged() -> None:
    tracer = LangfuseTracer(None)
    req = ChatRequest(messages="hi", thread_id="t1")
    assert tracer.enrich_request(req) is req


def test_enrich_request_adds_metadata_only() -> None:
    cfg = LangfuseConfig(
        enabled=True,
        public_key="pk-test",
        host="http://langfuse.example",
        secret_key="k",
    )
    tracer = LangfuseTracer(cfg)
    req = ChatRequest(
        messages="hi",
        thread_id="thread-1",
        user="7",
        agent_id="agent-1",
        source="dashboard",
        metadata={"foo": "bar"},
    )

    out = tracer.enrich_request(req)

    assert out is not req
    assert out.callbacks is None
    assert out.metadata is not None
    assert out.metadata["langfuse_user_id"] == "7"
    assert out.metadata["langfuse_session_id"] == "thread-1"
    assert out.metadata["agent_id"] == "agent-1"
    assert out.metadata["foo"] == "bar"


def test_callbacks_for_graph_with_config() -> None:
    cfg = LangfuseConfig(
        enabled=True,
        public_key="pk-test",
        host="http://langfuse.example",
        secret_key="k",
    )
    tracer = LangfuseTracer(cfg)
    handler = object()

    with (
        mock.patch("langfuse.Langfuse"),
        mock.patch("langfuse.langchain.CallbackHandler", return_value=handler),
    ):
        cbs = tracer.callbacks

    assert cbs == [handler]


def test_set_langfuse_callbacks_wraps_graph() -> None:
    from octop_harness.agent import HarnessAgent

    base = mock.MagicMock(name="base_graph")
    wrapped = mock.MagicMock(name="wrapped_graph")
    base.with_config.return_value = wrapped

    agent = object.__new__(HarnessAgent)
    agent._langfuse_callbacks = None
    agent._base_graph = base
    agent._graph = base
    agent._protocols = {}

    handler = object()
    agent.set_langfuse_callbacks([handler])

    base.with_config.assert_called_once_with({"callbacks": [handler]})
    assert agent._graph is wrapped

    agent.set_langfuse_callbacks(None)
    assert agent._graph is base


def test_get_client_passes_default_and_custom_batch_settings() -> None:
    cfg = LangfuseConfig(
        enabled=True,
        public_key="pk-test",
        host="http://langfuse.example/",
        secret_key="sk-test",
    )
    tracer = LangfuseTracer(cfg)
    with (
        mock.patch("langfuse.Langfuse") as mock_langfuse,
        mock.patch("octop_harness.observability.langfuse._build_span_exporter", return_value=None),
    ):
        tracer._get_client()
    mock_langfuse.assert_called_once_with(
        secret_key="sk-test",
        public_key="pk-test",
        host="http://langfuse.example",
        timeout=30,
        flush_at=64,
        flush_interval=5.0,
    )

    custom = LangfuseConfig(
        enabled=True,
        public_key="pk-test",
        host="http://langfuse.example/",
        secret_key="sk-test",
        timeout_s=45,
        max_batch_size=32,
        flush_interval_s=8.0,
    )
    tracer.set_config(custom)
    fake_exporter = object()
    with (
        mock.patch("langfuse.Langfuse") as mock_langfuse,
        mock.patch("octop_harness.observability.langfuse._build_span_exporter", return_value=fake_exporter),
    ):
        tracer._get_client()
    mock_langfuse.assert_called_once_with(
        secret_key="sk-test",
        public_key="pk-test",
        host="http://langfuse.example",
        timeout=45,
        flush_at=32,
        flush_interval=8.0,
        span_exporter=fake_exporter,
    )


def test_resilient_exporter_chunks_large_batches() -> None:
    chunk_sizes: list[int] = []

    class _Inner:
        def export(self, spans: list[int]) -> SpanExportResult:
            chunk_sizes.append(len(spans))
            return SpanExportResult.SUCCESS

    exporter = _ResilientSpanExporter(_Inner(), max_batch_size=64)
    assert exporter.export(list(range(150))) is SpanExportResult.SUCCESS
    assert chunk_sizes == [64, 64, 22]


def test_resilient_exporter_circuit_breaker_backoff_recovery_and_log_limit(
    caplog: pytest.LogCaptureFixture,
) -> None:
    now = [100.0]
    calls = [0]
    should_fail = [True]

    class _Inner:
        def export(self, spans: list[int]) -> SpanExportResult:
            calls[0] += 1
            return SpanExportResult.FAILURE if should_fail[0] else SpanExportResult.SUCCESS

    exporter = _ResilientSpanExporter(
        _Inner(),
        max_batch_size=64,
        failure_threshold=3,
        base_backoff_s=30.0,
        max_backoff_s=600.0,
        log_interval_s=300.0,
        clock=lambda: now[0],
    )

    with caplog.at_level(logging.WARNING, logger="octop_harness.observability.langfuse"):
        assert exporter.export([1]) is SpanExportResult.FAILURE
        assert exporter.export([1]) is SpanExportResult.FAILURE
        assert exporter.export([1]) is SpanExportResult.FAILURE  # opens 30s circuit
        assert calls[0] == 3
        assert len(caplog.records) == 1  # rate-limited across repeated failures

        now[0] += 10.0
        assert exporter.export([1]) is SpanExportResult.FAILURE  # suppressed while open
        assert calls[0] == 3

        now[0] += 25.0  # past 30s cooldown -> probe fails -> 60s backoff
        assert exporter.export([1]) is SpanExportResult.FAILURE
        assert calls[0] == 4

        now[0] += 45.0  # still inside 60s cooldown
        assert exporter.export([1]) is SpanExportResult.FAILURE
        assert calls[0] == 4

        now[0] += 20.0  # past 60s cooldown -> probe succeeds and resets
        should_fail[0] = False
        assert exporter.export([1]) is SpanExportResult.SUCCESS
        assert calls[0] == 5

        assert exporter.export([1]) is SpanExportResult.SUCCESS
        assert calls[0] == 6
