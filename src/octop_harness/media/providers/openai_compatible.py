"""OpenAI-compatible image-generation provider.

This adapter is intentionally image-only. OpenAI Images is the only part of
the API with a broadly compatible request/response shape; vendor video and 3D
APIs remain provider-specific.
"""

from __future__ import annotations

import base64
from collections.abc import Mapping
from typing import Any
from urllib.parse import urlsplit

import httpx

from octop_harness.config import MediaGenerationConfig, MediaProviderConfig
from octop_harness.media.errors import MediaGenerationError
from octop_harness.media.http import BearerJsonMediaProvider
from octop_harness.media.models import (
    ImageGenerationRequest,
    MediaCapabilities,
    MediaJobUpdate,
    MediaSubmission,
    ProviderTask,
    RemoteArtifact,
    VideoGenerationRequest,
)


class OpenAICompatibleMediaProvider(BearerJsonMediaProvider):
    """Submit image jobs to ``POST {base_url}/images/generations``."""

    provider_id = "openai-compatible"
    capabilities = MediaCapabilities(
        image_generation=True,
        video_generation=False,
        image_references=False,
    )

    @property
    def image_model(self) -> str:
        if not self._config.image_model:
            raise MediaGenerationError(
                "An OpenAI-compatible media provider requires an image model.",
                code="model_access_required",
                category="configuration",
                remediation="configure_model",
                model_instruction=("Do not retry. Ask the user to select an image model for this provider."),
            )
        return self._config.image_model

    @property
    def video_model(self) -> str:
        return ""

    @staticmethod
    def _image_path(config: MediaGenerationConfig | MediaProviderConfig) -> str:
        base = config.base_url.rstrip("/")
        if not base:
            raise MediaGenerationError(
                "The OpenAI-compatible media provider has no API URL.",
                code="provider_unavailable",
                category="configuration",
                remediation="configure_provider",
                model_instruction=("Do not retry. Ask the user to configure the provider's API URL."),
            )
        parsed = urlsplit(base)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise MediaGenerationError(
                "The OpenAI-compatible media provider URL is invalid.",
                code="provider_unavailable",
                category="configuration",
                remediation="configure_provider",
                model_instruction=("Do not retry. Ask the user to configure an HTTP(S) API URL."),
            )
        return "/images/generations" if base.endswith("/v1") else "/v1/images/generations"

    async def _submit_image(
        self,
        client: httpx.AsyncClient,
        request: ImageGenerationRequest,
    ) -> MediaSubmission:
        if request.reference_images:
            raise MediaGenerationError(
                "The OpenAI-compatible image endpoint does not support reference images.",
                code="unsupported_capability",
                category="configuration",
                remediation="configure_provider",
                model_instruction=(
                    "Do not retry with the same references. Tell the user this provider "
                    "does not support image references."
                ),
            )

        body: dict[str, Any] = {
            "model": self.image_model,
            "prompt": request.prompt,
            "n": request.count,
            "response_format": "b64_json",
        }
        if request.size:
            body["size"] = request.size

        payload = await self._request_json(
            client,
            "POST",
            self._image_path(self._config),
            json=body,
        )
        rows = payload.get("data")
        if not isinstance(rows, list):
            raise MediaGenerationError("OpenAI-compatible image generation returned an invalid response")

        artifacts: list[RemoteArtifact] = []
        for row in rows:
            if not isinstance(row, Mapping):
                continue
            encoded = row.get("b64_json")
            if isinstance(encoded, str) and encoded:
                try:
                    data = base64.b64decode(encoded, validate=True)
                except ValueError as exc:
                    raise MediaGenerationError(
                        "OpenAI-compatible image generation returned invalid base64 data"
                    ) from exc
                artifacts.append(RemoteArtifact(data=data, media_type="image/png", extension="png"))
                continue
            url = row.get("url")
            if isinstance(url, str) and url:
                artifacts.append(RemoteArtifact(url=url, media_type="image/png", extension="png"))

        if not artifacts:
            raise MediaGenerationError("OpenAI-compatible image generation returned no usable images")
        return MediaSubmission(artifacts=tuple(artifacts))

    async def _submit_video(
        self,
        client: httpx.AsyncClient,
        request: VideoGenerationRequest,
    ) -> MediaSubmission:
        del client, request
        raise MediaGenerationError(
            "OpenAI-compatible media providers do not support video generation.",
            code="unsupported_capability",
            category="configuration",
            remediation="configure_provider",
            model_instruction=("Do not retry. Tell the user to configure a video-capable media provider."),
        )

    async def _poll_task(
        self,
        client: httpx.AsyncClient,
        task: ProviderTask,
    ) -> MediaJobUpdate:
        del client, task
        raise MediaGenerationError(
            "OpenAI-compatible media providers do not support asynchronous tasks.",
            code="unsupported_capability",
        )


__all__ = ["OpenAICompatibleMediaProvider"]
