"""Tests for the three-layer model stream watchdog."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from typing import Any

import pytest

from octop_harness.llm.factory import (
    ModelStreamTimeoutError,
    _watchdog_wrap,
)


class _FakeChatModel:
    """Minimal stand-in for a ChatOpenAI subclass with async streaming."""

    model_name = "fake-model"

    def __init__(self, chunks: list[Any] | None = None, delays: list[float] | None = None) -> None:
        self._chunks = chunks if chunks is not None else [object(), object()]
        self._delays = delays or []
        self.closed = False

    async def _astream(self, *args: Any, **kwargs: Any) -> AsyncIterator[Any]:
        try:
            for i, chunk in enumerate(self._chunks):
                if i < len(self._delays) and self._delays[i]:
                    await asyncio.sleep(self._delays[i])
                yield chunk
        finally:
            self.closed = True


def _wrapped_cls() -> type[Any]:
    # Route through the same public path _build_openai uses, minus the
    # langchain import: wrap a bare class.
    cls = _watchdog_wrap(_FakeChatModel)
    return cls


async def test_watchdog_passes_chunks_through(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OC_MODEL_TTFT_TIMEOUT_S", "30")
    monkeypatch.setenv("OC_MODEL_STREAM_IDLE_TIMEOUT_S", "30")
    monkeypatch.setenv("OC_MODEL_TOTAL_TIMEOUT_S", "30")
    chunks = [object(), object(), object()]
    model = _wrapped_cls()(chunks=chunks)
    out = [chunk async for chunk in model._astream()]
    assert out == chunks
    assert model.closed


async def test_watchdog_ttft_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OC_MODEL_TTFT_TIMEOUT_S", "1")
    monkeypatch.delenv("OC_MODEL_STREAM_IDLE_TIMEOUT_S", raising=False)
    monkeypatch.delenv("OC_MODEL_TOTAL_TIMEOUT_S", raising=False)
    monkeypatch.setenv("OC_MODEL_STREAM_IDLE_TIMEOUT_S", "0")
    monkeypatch.setenv("OC_MODEL_TOTAL_TIMEOUT_S", "0")
    model = _wrapped_cls()(chunks=[object()], delays=[5])
    t0 = time.monotonic()

    async def run() -> None:
        async for _ in model._astream():
            pass

    with pytest.raises(ModelStreamTimeoutError, match="ttft"):
        await asyncio.wait_for(run(), timeout=4)
    assert time.monotonic() - t0 < 4
    assert model.closed  # underlying stream really closed


async def test_watchdog_idle_timeout_after_first_chunk(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OC_MODEL_TTFT_TIMEOUT_S", "0")
    monkeypatch.setenv("OC_MODEL_STREAM_IDLE_TIMEOUT_S", "1")
    monkeypatch.setenv("OC_MODEL_TOTAL_TIMEOUT_S", "0")
    model = _wrapped_cls()(chunks=[object(), object()], delays=[0, 5])
    got: list[Any] = []

    async def run() -> None:
        async for chunk in model._astream():
            got.append(chunk)

    with pytest.raises(ModelStreamTimeoutError, match="idle"):
        await asyncio.wait_for(run(), timeout=4)
    assert len(got) == 1
    assert model.closed


async def test_watchdog_total_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OC_MODEL_TTFT_TIMEOUT_S", "0")
    monkeypatch.setenv("OC_MODEL_STREAM_IDLE_TIMEOUT_S", "0")
    monkeypatch.setenv("OC_MODEL_TOTAL_TIMEOUT_S", "1")
    model = _wrapped_cls()(chunks=[object()] * 50, delays=[0.4] * 50)

    async def run() -> None:
        async for _ in model._astream():
            pass

    with pytest.raises(ModelStreamTimeoutError, match="total"):
        await asyncio.wait_for(run(), timeout=4)
    assert model.closed


def test_watchdog_layer_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OC_MODEL_TIMEOUT_ENABLED", "0")
    cls = _watchdog_wrap(_FakeChatModel)
    assert cls is _FakeChatModel  # disabled -> unchanged


def test_watchdog_wrap_is_idempotent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OC_MODEL_TIMEOUT_ENABLED", raising=False)
    once = _watchdog_wrap(_FakeChatModel)
    twice = _watchdog_wrap(once)
    assert once is twice
