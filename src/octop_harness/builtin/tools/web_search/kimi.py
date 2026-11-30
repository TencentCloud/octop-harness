"""Kimi (Moonshot AI) standalone web search tool.

Calls Moonshot's ``POST /v1/tools/search`` endpoint directly with
``MOONSHOT_API_KEY`` (defaulting to the China host ``api.moonshot.cn`` and
automatically falling back to the international host ``api.moonshot.ai`` on
HTTP 401).
"""

from __future__ import annotations

import json
import os

import httpx
from langchain_core.tools import tool

DEFAULT_ENDPOINT = "https://api.moonshot.cn/v1/tools/search"
INTL_ENDPOINT = "https://api.moonshot.ai/v1/tools/search"
DEFAULT_TIMEOUT = 30.0


def _http_error(status_code: int) -> str:
    if status_code in {401, 403}:
        return "Error: Kimi Search authentication failed. Check MOONSHOT_API_KEY."
    if status_code == 402:
        return "Error: Kimi Search account has insufficient balance."
    if status_code == 429:
        return "Error: Kimi Search rate limit reached. Retry later."
    return f"Error: Kimi Search returned HTTP {status_code}."


async def _post_search(
    client: httpx.AsyncClient,
    api_key: str,
    payload: dict[str, str | int | bool],
) -> httpx.Response:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    response = await client.post(DEFAULT_ENDPOINT, headers=headers, json=payload)
    if response.status_code == 401:
        # China (.cn) and international (.ai) keys are isolated; a key for the
        # other region returns 401 here, so retry once against INTL_ENDPOINT.
        try:
            fallback = await client.post(INTL_ENDPOINT, headers=headers, json=payload)
        except httpx.HTTPError:
            fallback = None
        if fallback is not None and fallback.status_code != 401:
            response = fallback
    return response


def _render(response: httpx.Response) -> str:
    if response.status_code >= 400:
        return _http_error(response.status_code)
    try:
        body = response.json()
    except ValueError:
        return "Error: Kimi Search returned a non-JSON response."
    results = body.get("search_results") if isinstance(body, dict) else None
    if not isinstance(results, list):
        return "Error: Kimi Search returned an invalid response."
    return json.dumps(results, ensure_ascii=False) if results else "No results found."


@tool
async def kimi_search(
    query: str,
    limit: int = 5,
    include_content: bool = False,
) -> str:
    """Search the web with Kimi (Moonshot AI) and return ranked results.

    Requires ``MOONSHOT_API_KEY``. Tries ``api.moonshot.cn`` first and falls
    back to ``api.moonshot.ai`` automatically on HTTP 401 for international keys.
    Keep ``include_content`` disabled for normal searches so only lightweight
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
            response = await _post_search(client, api_key, payload)
    except httpx.HTTPError as exc:
        return f"Error: Kimi Search request failed: {exc}"
    return _render(response)
