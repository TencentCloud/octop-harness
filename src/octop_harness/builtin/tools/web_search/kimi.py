"""Kimi (Moonshot AI) standalone web search tool.

Calls Moonshot's ``POST /v1/tools/search`` endpoint directly with
``MOONSHOT_API_KEY``. Supports explicit region selection (``"cn"`` →
``https://api.moonshot.cn`` by default, or ``"intl"`` →
``https://api.moonshot.ai``) or an explicit ``base_url`` without cross-region
retries on HTTP 401.
"""

from __future__ import annotations

import json
import os
from typing import Any, Literal
from urllib.parse import urlsplit

import httpx
from langchain_core.tools import tool

KimiSearchRegion = Literal["cn", "intl"]

CN_BASE_URL = "https://api.moonshot.cn"
INTL_BASE_URL = "https://api.moonshot.ai"
SEARCH_PATH = "/v1/tools/search"
DEFAULT_ENDPOINT = f"{CN_BASE_URL}{SEARCH_PATH}"
INTL_ENDPOINT = f"{INTL_BASE_URL}{SEARCH_PATH}"
REGION_ENV_VAR = "MOONSHOT_SEARCH_REGION"
REGION_BASE_URLS: dict[str, str] = {
    "cn": CN_BASE_URL,
    "intl": INTL_BASE_URL,
}
DEFAULT_TIMEOUT = 30.0


def _endpoint_host(endpoint: str) -> str:
    return urlsplit(endpoint).netloc or endpoint


def _resolve_endpoint(
    region: str | None = None,
    base_url: str | None = None,
) -> tuple[str, str | None]:
    if base_url is not None and base_url.strip():
        clean = base_url.strip().rstrip("/")
        endpoint = clean if clean.endswith(SEARCH_PATH) else f"{clean}{SEARCH_PATH}"
        return endpoint, None

    raw_region = region if region is not None else os.getenv(REGION_ENV_VAR, "")
    chosen = raw_region.strip().lower() or "cn"
    target_base = REGION_BASE_URLS.get(chosen)
    if target_base is None:
        return "", f"Error: Kimi Search region must be 'cn' or 'intl' (got {chosen!r})."
    return f"{target_base}{SEARCH_PATH}", None


def _http_error(status_code: int, endpoint: str) -> str:
    host = _endpoint_host(endpoint)
    if status_code in {401, 403}:
        return f"Error: Kimi Search authentication failed ({host}). Check MOONSHOT_API_KEY and the selected region."
    if status_code == 402:
        return "Error: Kimi Search account has insufficient balance."
    if status_code == 429:
        return "Error: Kimi Search rate limit reached. Retry later."
    return f"Error: Kimi Search ({host}) returned HTTP {status_code}."


def _render(response: httpx.Response, endpoint: str) -> str:
    if response.status_code >= 400:
        return _http_error(response.status_code, endpoint)
    try:
        body = response.json()
    except ValueError:
        return "Error: Kimi Search returned a non-JSON response."
    results = body.get("search_results") if isinstance(body, dict) else None
    if not isinstance(results, list):
        return "Error: Kimi Search returned an invalid response."
    return json.dumps(results, ensure_ascii=False) if results else "No results found."


def build_kimi_search_tool(
    region: KimiSearchRegion | str | None = None,
    *,
    base_url: str | None = None,
) -> Any:
    """Build the ``kimi_search`` tool bound to a specific region or base URL.

    When both ``region`` and ``base_url`` are ``None``, resolves the region
    from ``MOONSHOT_SEARCH_REGION`` at call time and defaults to ``"cn"``
    (``https://api.moonshot.cn``). Hits only the selected endpoint.
    """

    @tool
    async def kimi_search(
        query: str,
        limit: int = 5,
        include_content: bool = False,
    ) -> str:
        """Search the web with Kimi (Moonshot AI) and return ranked results.

        Requires ``MOONSHOT_API_KEY``. Uses the configured Moonshot endpoint
        (China ``api.moonshot.cn`` by default, or International
        ``api.moonshot.ai`` when configured by the host). Keep
        ``include_content`` disabled for normal searches so only lightweight
        snippets are returned; enable it only when full page text is needed.

        Args:
            query: Search query string.
            limit: Maximum number of search results to return (1 to 20, default 5).
            include_content: Include extracted full page content in each result's
                ``text`` field. The default is false.

        Returns:
            A JSON array of search result objects, ``"No results found."``, or a
            plain-text error message.
        """
        api_key = os.getenv("MOONSHOT_API_KEY", "").strip()
        if not api_key:
            return "Error: MOONSHOT_API_KEY environment variable is not set."

        endpoint, region_error = _resolve_endpoint(region=region, base_url=base_url)
        if region_error is not None:
            return region_error

        clean_query = query.strip()
        if not clean_query:
            return "Error: Kimi Search query must not be empty."
        if not 1 <= limit <= 20:
            return "Error: Kimi Search limit must be between 1 and 20."

        payload: dict[str, str | int | bool] = {
            "text_query": clean_query,
            "limit": limit,
            "include_content": include_content,
        }
        try:
            async with httpx.AsyncClient(timeout=DEFAULT_TIMEOUT) as client:
                response = await client.post(
                    endpoint,
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                )
        except httpx.HTTPError as exc:
            host = _endpoint_host(endpoint)
            detail = str(exc).replace(api_key, "[REDACTED]")
            return f"Error: Kimi Search ({host}) request failed: {detail}"
        return _render(response, endpoint)

    return kimi_search


kimi_search = build_kimi_search_tool()
