"""Langfuse tracing via LangChain CallbackHandler."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import logging
import os
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any

from octop_harness.request import ChatRequest

logger = logging.getLogger(__name__)


def _span_export_results() -> tuple[Any, Any]:
    try:
        from opentelemetry.sdk.trace.export import SpanExportResult

        return SpanExportResult.SUCCESS, SpanExportResult.FAILURE
    except ImportError:
        return 0, 1


class _ResilientSpanExporter:
    """Chunk oversized OTLP batches, apply backoff circuit breaking, and rate-limit warnings."""

    def __init__(
        self,
        inner: Any,
        *,
        max_batch_size: int = 64,
        failure_threshold: int = 3,
        base_backoff_s: float = 30.0,
        max_backoff_s: float = 600.0,
        log_interval_s: float = 300.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._inner = inner
        self._max_batch_size = max(1, max_batch_size)
        self._failure_threshold = max(1, failure_threshold)
        self._base_backoff_s = max(0.0, base_backoff_s)
        self._max_backoff_s = max(self._base_backoff_s, max_backoff_s)
        self._log_interval_s = max(0.0, log_interval_s)
        self._clock = clock
        self._consecutive_failures = 0
        self._cooldown_until = 0.0
        self._failed_batches = 0
        self._suppressed_batches = 0
        self._last_log_at = -self._log_interval_s

    def _log_rate_limited(self, now: float, message: str, *args: Any) -> None:
        if now - self._last_log_at >= self._log_interval_s:
            self._last_log_at = now
            logger.warning(message, *args)

    def _is_failure(self, result: Any, failure_value: Any) -> bool:
        if result == failure_value:
            return True
        return getattr(result, "name", "") == "FAILURE"

    def export(self, spans: Sequence[Any]) -> Any:
        success_value, failure_value = _span_export_results()
        now = self._clock()
        if now < self._cooldown_until:
            self._suppressed_batches += 1
            self._log_rate_limited(
                now,
                "Langfuse OTLP export circuit open; suppressed %d batch(es) (%d failed, retry in %.0fs)",
                self._suppressed_batches,
                self._failed_batches,
                self._cooldown_until - now,
            )
            return failure_value

        batch = list(spans)
        for start in range(0, len(batch), self._max_batch_size):
            chunk = batch[start : start + self._max_batch_size]
            try:
                result = self._inner.export(chunk)
            except Exception as exc:
                self._record_failure(now, f"exception: {exc}")
                return failure_value
            if self._is_failure(result, failure_value):
                self._record_failure(now, f"status={result!r}")
                return failure_value

        self._consecutive_failures = 0
        self._cooldown_until = 0.0
        self._failed_batches = 0
        self._suppressed_batches = 0
        return success_value

    def _record_failure(self, now: float, reason: str) -> None:
        self._consecutive_failures += 1
        self._failed_batches += 1
        if self._consecutive_failures >= self._failure_threshold:
            exponent = self._consecutive_failures - self._failure_threshold
            backoff = min(self._max_backoff_s, self._base_backoff_s * (2**exponent))
            self._cooldown_until = now + backoff
            self._log_rate_limited(
                now,
                "Langfuse OTLP export failed (%s); opening circuit for %.0fs (%d consecutive failure(s))",
                reason,
                backoff,
                self._consecutive_failures,
            )
        else:
            self._log_rate_limited(
                now,
                "Langfuse OTLP export failed (%s); %d/%d before backoff",
                reason,
                self._consecutive_failures,
                self._failure_threshold,
            )

    def shutdown(self) -> None:
        shutdown = getattr(self._inner, "shutdown", None)
        if callable(shutdown):
            shutdown()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        force_flush = getattr(self._inner, "force_flush", None)
        if callable(force_flush):
            return bool(force_flush(timeout_millis))
        return True


def _build_span_exporter(config: LangfuseConfig) -> Any | None:
    try:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    except ImportError:
        return None
    base = config.host.rstrip("/")
    custom_path = os.environ.get("LANGFUSE_OTEL_TRACES_EXPORT_PATH")
    endpoint = f"{base}/{custom_path.lstrip('/')}" if custom_path else f"{base}/api/public/otel/v1/traces"
    basic_auth = base64.b64encode(f"{config.public_key}:{config.secret_key}".encode()).decode("ascii")
    headers = {
        "Authorization": f"Basic {basic_auth}",
        "x-langfuse-sdk-name": "python",
        "x-langfuse-public-key": config.public_key,
    }
    inner = OTLPSpanExporter(endpoint=endpoint, headers=headers, timeout=config.timeout_s)
    return _ResilientSpanExporter(inner, max_batch_size=config.max_batch_size)


@dataclass(frozen=True)
class LangfuseConfig:
    """Credentials for Langfuse tracing."""

    enabled: bool = False
    public_key: str = ""
    host: str = ""
    secret_key: str = ""
    timeout_s: int = 30
    max_batch_size: int = 64
    flush_interval_s: float = 5.0

    @property
    def configured(self) -> bool:
        return bool(self.enabled and self.public_key.strip() and self.host.strip() and self.secret_key.strip())


class LangfuseTracer:
    """Langfuse client + graph-level callbacks; per-request trace metadata only."""

    def __init__(self, config: LangfuseConfig | None = None) -> None:
        self._config: LangfuseConfig | None = config if config and config.configured else None
        self._client: Any | None = None
        self._handler: Any | None = None
        self._fingerprint = ""

    def set_config(self, config: LangfuseConfig | None) -> None:
        """Hot-update tracing credentials (e.g. after admin settings change)."""
        active = config if config and config.configured else None
        fp = self._fingerprint_for(active)
        if fp != self._fingerprint:
            self._shutdown_client()
            self._handler = None
        self._config = active
        self._fingerprint = fp

    @property
    def callbacks(self) -> list[Any] | None:
        """CallbackHandler list for ``graph.with_config``; ``None`` when disabled."""
        if self._config is None:
            return None
        if self._handler is None:
            from langfuse.langchain import CallbackHandler

            self._get_client()
            self._handler = CallbackHandler(public_key=self._config.public_key)
        return [self._handler]

    def enrich_request(self, request: ChatRequest) -> ChatRequest:
        """Attach per-invocation Langfuse metadata (session, user, agent)."""
        if self._config is None:
            return request

        metadata = {
            **dict(request.metadata or {}),
            "langfuse_user_id": str(request.user or ""),
            "langfuse_session_id": str(request.thread_id or ""),
            "agent_id": str(request.agent_id or ""),
            "source": str(request.source or "unknown"),
        }
        return replace(request, metadata=metadata)

    def flush(self) -> None:
        client = self._client
        if client is None:
            return
        with contextlib.suppress(Exception):
            client.flush()

    async def flush_async(self) -> None:
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, self.flush)

    def _fingerprint_for(self, config: LangfuseConfig | None) -> str:
        if config is None:
            return ""
        return (
            f"{config.public_key}:{config.host}:{config.secret_key}:"
            f"{config.timeout_s}:{config.max_batch_size}:{config.flush_interval_s}"
        )

    def _get_client(self) -> Any | None:
        if self._config is None:
            return None
        fp = self._fingerprint_for(self._config)
        if self._client is None or fp != self._fingerprint:
            from langfuse import Langfuse

            self._shutdown_client()
            kwargs: dict[str, Any] = {
                "secret_key": self._config.secret_key,
                "public_key": self._config.public_key,
                "host": self._config.host.rstrip("/"),
                "timeout": self._config.timeout_s,
                "flush_at": self._config.max_batch_size,
                "flush_interval": self._config.flush_interval_s,
            }
            exporter = _build_span_exporter(self._config)
            if exporter is not None:
                kwargs["span_exporter"] = exporter
            self._client = Langfuse(**kwargs)
            self._fingerprint = fp
        return self._client

    def _shutdown_client(self) -> None:
        if self._client is not None:
            with contextlib.suppress(Exception):
                self._client.shutdown()
        self._client = None
