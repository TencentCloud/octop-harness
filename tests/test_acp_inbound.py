"""Shared inbound ACP helpers used by both protocol servers."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest
from acp.exceptions import RequestError

from octop_harness.acp._inbound import (
    acp_thread_id,
    bind_experts,
    call_resolver,
    permission_allowed,
    reject_system_prompt,
)


def test_bind_experts_rejects_duplicate_ids() -> None:
    experts = (SimpleNamespace(value="a"), SimpleNamespace(value="a"))
    with pytest.raises(ValueError, match="unique"):
        bind_experts(object(), agent_id="a", experts=experts, resolve_harness=None)


def test_thread_id_includes_the_expert_only_in_multi_expert_mode() -> None:
    assert acp_thread_id("s1", "ops", multi_expert=True) == "acp:s1:ops"
    assert acp_thread_id("s1", "ops", multi_expert=False) == "s1"


def test_reject_system_prompt_refuses_either_spelling() -> None:
    reject_system_prompt({})
    with pytest.raises(RequestError, match="Invalid params") as camel:
        reject_system_prompt({"systemPrompt": "be brief"})
    assert camel.value.data == {"reason": "systemPrompt is not supported"}
    with pytest.raises(RequestError, match="Invalid params") as snake:
        reject_system_prompt({"system_prompt": "be brief"})
    assert snake.value.data == {"reason": "systemPrompt is not supported"}


@pytest.mark.asyncio
async def test_call_resolver_awaits_an_async_expert() -> None:
    async def resolve(expert_id: str) -> str:
        return expert_id

    assert await call_resolver(resolve, "ops") == "ops"
    assert await call_resolver(lambda expert_id: expert_id, "ops") == "ops"


@pytest.mark.asyncio
async def test_permission_allowed_cancels_the_pending_ask() -> None:
    started = asyncio.Event()

    async def hang() -> Any:
        started.set()
        await asyncio.Event().wait()

    ask = asyncio.ensure_future(hang())
    cancel = asyncio.Event()
    waiter = asyncio.create_task(permission_allowed(ask, cancel, session_id="s1", log_label="ACP"))
    await started.wait()
    cancel.set()
    assert await waiter is None
    assert ask.cancelled()
