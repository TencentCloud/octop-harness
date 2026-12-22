"""Tests for the OpenAI-compatible media provider."""

from __future__ import annotations

import base64
import json
from typing import Any

import httpx
import pytest

from octop_harness.config import MediaProviderConfig
from octop_harness.media.models import ImageGenerationRequest
from octop_harness.media.providers.openai_compatible import OpenAICompatibleMediaProvider
from octop_harness.media.registry import BUILTIN_MEDIA_PROVIDERS

_PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d494844520000000100000001080600000"
    "01f15c4890000000d4944415478da63f8cfc0f01f0005050201b7cc5c"
    "9f0000000049454e44ae426082"
)


def _config(base_url: str = "http://127.0.0.1:3001/v1") -> MediaProviderConfig:
    return MediaProviderConfig(
        id="newapi",
        provider="openai-compatible",
        api_key="newapi-key",
        base_url=base_url,
        image_model="sdxl-turbo",
        image_enabled=True,
        video_enabled=False,
    )


@pytest.mark.asyncio
async def test_openai_compatible_image_post_and_b64_response() -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("Authorization")
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "data": [
                    {"b64_json": base64.b64encode(_PNG).decode("ascii")},
                ]
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = OpenAICompatibleMediaProvider(_config(), client=client)
        result = await provider.generate_image(ImageGenerationRequest(prompt="a blue ball", size="512x512", count=2))

    assert seen["url"] == "http://127.0.0.1:3001/v1/images/generations"
    assert seen["auth"] == "Bearer newapi-key"
    assert seen["body"] == {
        "model": "sdxl-turbo",
        "prompt": "a blue ball",
        "n": 2,
        "response_format": "b64_json",
        "size": "512x512",
    }
    assert len(result) == 1
    assert result[0].data == _PNG
    assert result[0].media_type == "image/png"


def test_openai_compatible_registry_and_capabilities() -> None:
    assert BUILTIN_MEDIA_PROVIDERS["openai-compatible"] is OpenAICompatibleMediaProvider
    assert OpenAICompatibleMediaProvider(_config()).capabilities.image_generation
    assert not OpenAICompatibleMediaProvider(_config()).capabilities.video_generation
