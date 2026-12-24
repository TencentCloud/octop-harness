"""Reject ACP request ids the SDK would otherwise accept.

The JSON-RPC SDK treats ``null`` as a request id. ACP requires a string or an
integer, and a request whose id is missing that rule is answered with
``-32600`` and ``id: null``.
"""

from __future__ import annotations

from typing import Any, cast

_ID_MIN = -9007199254740991
_ID_MAX = 9007199254740991


def valid_request_id(value: Any) -> bool:
    """Whether *value* is an ACP request id."""
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return _ID_MIN <= value <= _ID_MAX
    return isinstance(value, str)


class RejectInvalidRequestIds:
    """Pass messages through, answering requests whose id ACP does not allow."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    async def send(self, message: dict[str, Any]) -> None:
        await self._inner.send(message)

    async def receive(self) -> dict[str, Any] | None:
        while True:
            message = await self._inner.receive()
            if message is None:
                return None
            payload = cast("dict[str, Any]", message)
            if "method" in payload and "id" in payload and not valid_request_id(payload["id"]):
                await self._inner.send(
                    {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {"code": -32600, "message": "Invalid request"},
                    },
                )
                continue
            return payload

    async def close(self) -> None:
        close = getattr(self._inner, "close", None)
        if callable(close):
            await close()
