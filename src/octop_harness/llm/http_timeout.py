"""Shared HTTP timeout policy for LLM provider clients.

Kept outside ``session_header`` so every protocol path (with or without a
session header) uses the same knobs.
"""

from __future__ import annotations


class LLMTimeout(tuple[float, float, float, float]):
    """Timeout policy expressed as ``(connect, read, write, pool)``.

    A plain tuple is the one timeout form every HTTP stack in play accepts:
    legacy ``httpx`` and the ``httpx2`` fork the openai SDK 3.x moved to both
    parse a tuple into the four bounds, and the openai SDK validates a tuple
    explicitly ("expected a number, `None`, a tuple or `httpx2.Timeout`").

    A ``httpx.Timeout`` / ``httpx2.Timeout`` object is *not* portable: the two
    families do not accept each other's class, and passing one to the other
    silently mis-binds the bounds instead of raising.

    The named attributes keep the existing ``.read`` / ``.connect`` reads in
    the anthropic and bedrock paths working.
    """

    __slots__ = ()

    def __new__(cls, connect: float, read: float, write: float, pool: float) -> LLMTimeout:
        return super().__new__(cls, (connect, read, write, pool))

    @property
    def connect(self) -> float:
        return float(self[0])

    @property
    def read(self) -> float:
        return float(self[1])

    @property
    def write(self) -> float:
        return float(self[2])

    @property
    def pool(self) -> float:
        return float(self[3])


# Match OpenAI / Anthropic SDK defaults: a 10-minute overall request budget
# with a short connect bound. Caps hung upstreams without mistaking slow
# first-token / long-context reasoning for a stall. Retries (SDK + harness
# middleware) multiply wall time, so stay generous.
LLM_HTTP_TIMEOUT = LLMTimeout(connect=5.0, read=600.0, write=600.0, pool=600.0)

__all__ = ["LLM_HTTP_TIMEOUT", "LLMTimeout"]
