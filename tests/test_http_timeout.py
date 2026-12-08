"""Tests for the shared LLM HTTP timeout policy.

Regression coverage for octop-harness#336: the openai SDK 3.x moved to the
``httpx2`` fork and rejects a legacy ``httpx.Timeout`` with
``Invalid timeout: expected a number, `None`, a tuple or `httpx2.Timeout``.
"""

from __future__ import annotations

import httpx
import pytest

from octop_harness.llm.http_timeout import LLM_HTTP_TIMEOUT, LLMTimeout


def test_policy_keeps_documented_bounds() -> None:
    assert LLM_HTTP_TIMEOUT.connect == 5.0
    assert LLM_HTTP_TIMEOUT.read == 600.0
    assert LLM_HTTP_TIMEOUT.write == 600.0
    assert LLM_HTTP_TIMEOUT.pool == 600.0


def test_policy_is_a_plain_tuple_so_every_http_stack_accepts_it() -> None:
    # A tuple is the only timeout shape both httpx families parse into the
    # four bounds; a Timeout object from one family is silently mis-bound by
    # the other.
    assert isinstance(LLM_HTTP_TIMEOUT, tuple)
    assert tuple(LLM_HTTP_TIMEOUT) == (5.0, 600.0, 600.0, 600.0)


def test_legacy_httpx_client_parses_the_policy_into_four_bounds() -> None:
    client = httpx.Client(timeout=LLM_HTTP_TIMEOUT)
    try:
        assert client.timeout.connect == 5.0
        assert client.timeout.read == 600.0
        assert client.timeout.write == 600.0
        assert client.timeout.pool == 600.0
    finally:
        client.close()


def test_openai_sdk_accepts_the_policy() -> None:
    """The openai SDK must accept the shared policy as its ``timeout`` kwarg."""
    pytest.importorskip("openai")
    from langchain_openai import ChatOpenAI

    model = ChatOpenAI(model="gpt-4o-mini", api_key="sk-xxx", timeout=LLM_HTTP_TIMEOUT)
    assert model is not None


def test_openai3_rejects_a_legacy_httpx_timeout() -> None:
    """Guard the bug this policy avoids: openai >= 3.6 refuses httpx.Timeout."""
    pytest.importorskip("openai")
    openai_mod = pytest.importorskip("openai")
    if int(openai_mod.__version__.split(".")[0]) < 3:
        pytest.skip("httpx.Timeout is only rejected on openai >= 3.6")
    from langchain_openai import ChatOpenAI

    with pytest.raises(TypeError, match="Invalid timeout"):
        ChatOpenAI(model="gpt-4o-mini", api_key="sk-xxx", timeout=httpx.Timeout(timeout=600.0, connect=5.0))


def test_llm_timeout_constructor_orders_the_bounds() -> None:
    timeout = LLMTimeout(connect=1.0, read=2.0, write=3.0, pool=4.0)
    assert tuple(timeout) == (1.0, 2.0, 3.0, 4.0)
    assert (timeout.connect, timeout.read, timeout.write, timeout.pool) == (1.0, 2.0, 3.0, 4.0)
