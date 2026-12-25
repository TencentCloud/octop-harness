"""Reject ACP requests the SDK router would otherwise accept.

The JSON-RPC SDK treats ``null`` as a request id. ACP requires a string or an
integer, and a request whose id is missing that rule is answered with
``-32600`` and ``id: null``.

ACP v2 also rejects an ``initialize`` that is repeated after another request
with ``-32600``. The SDK negotiation router only refuses a repeat that selects a
higher version, so the guard lives here, on the transport.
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


class RejectRepeatedInitialize:
    """Answer a repeated ``initialize`` request with ``-32600``.

    The SDK version router refuses a repeated ``initialize`` only when it selects a
    higher protocol version than the one already negotiated. ACP v2 refuses every
    ``initialize`` that follows a completed handshake, at any version. The guard
    watches the wire in both directions: ``send`` sees the first ``initialize``
    reply go out, and ``receive`` refuses any later ``initialize``. A failed
    handshake (for example ``-32022``) does not count, so a client may retry with
    a supported version.
    """

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self._initialize_ids: set[Any] = set()
        self._handshake_done = False

    async def send(self, message: dict[str, Any]) -> None:
        if "method" not in message and message.get("id") in self._initialize_ids:
            if "result" in message:
                self._handshake_done = True
            self._initialize_ids.discard(message.get("id"))
        await self._inner.send(message)

    async def receive(self) -> dict[str, Any] | None:
        while True:
            message = await self._inner.receive()
            if message is None:
                return None
            payload = cast("dict[str, Any]", message)
            if payload.get("method") == "initialize" and "id" in payload:
                if self._handshake_done:
                    await self._inner.send(
                        {
                            "jsonrpc": "2.0",
                            "id": payload["id"],
                            "error": {
                                "code": -32600,
                                "message": "Invalid request",
                                "data": {"reason": "initialize already completed on this connection"},
                            },
                        }
                    )
                    continue
                self._initialize_ids.add(payload["id"])
            return payload

    async def close(self) -> None:
        close = getattr(self._inner, "close", None)
        if callable(close):
            await close()
