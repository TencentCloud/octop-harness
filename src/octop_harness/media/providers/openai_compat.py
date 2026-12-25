"""OpenAI-compatible adapter for image and video generation."""

from __future__ import annotations

import base64
import binascii
import re
from collections.abc import Mapping
from typing import Any
from urllib.parse import quote, urljoin, urlsplit

import httpx

from octop_harness.media.errors import MediaGenerationError
from octop_harness.media.http import (
    BearerJsonMediaProvider,
    detect_media,
    provider_payload_error,
    response_error,
)
from octop_harness.media.models import (
    GeneratedMedia,
    ImageGenerationRequest,
    MediaCapabilities,
    MediaJobUpdate,
    MediaSubmission,
    ProviderTask,
    RemoteArtifact,
    VideoGenerationRequest,
)
from octop_harness.security.ssrf import UnsafeAgentFetchUrlError, validate_agent_fetch_url

_EXPLICIT_SIZE = re.compile(r"^(\d+)[xX*](\d+)$")
_DATA_URL = re.compile(r"^data:([^;,]+)(?:;[^;,=]+=[^;,]+)*;base64,(.+)$", re.DOTALL)
_MAX_REDIRECTS = 5
_MAX_REFERENCE_IMAGE_BYTES = 20 * 1024 * 1024

_IMAGE_RATIO_SIZES: dict[str, str] = {
    "1:1": "1024x1024",
    "16:9": "1536x1024",
    "3:2": "1536x1024",
    "4:3": "1536x1024",
    "9:16": "1024x1536",
    "2:3": "1024x1536",
    "3:4": "1024x1536",
}

_VIDEO_SIZES: dict[tuple[str, str], str] = {
    ("16:9", "480p"): "832x480",
    ("16:9", "720p"): "1280x720",
    ("16:9", "1080p"): "1920x1080",
    ("9:16", "480p"): "480x832",
    ("9:16", "720p"): "720x1280",
    ("9:16", "1080p"): "1080x1920",
    ("1:1", "480p"): "480x480",
    ("1:1", "720p"): "720x720",
    ("1:1", "1080p"): "1080x1080",
    ("4:3", "480p"): "640x480",
    ("4:3", "720p"): "960x720",
    ("4:3", "1080p"): "1440x1080",
    ("3:4", "480p"): "480x640",
    ("3:4", "720p"): "720x960",
    ("3:4", "1080p"): "1080x1440",
}

_MIME_EXTENSIONS: dict[str, str] = {
    "image/png": "png",
    "image/jpeg": "jpg",
    "image/jpg": "jpg",
    "image/webp": "webp",
    "image/gif": "gif",
}


class OpenAICompatibleMediaProvider(BearerJsonMediaProvider):
    """Call OpenAI-compatible ``/images/*`` and ``/videos`` HTTP APIs.

    Supports both official OpenAI endpoints and self-hosted / gateway services
    (such as vLLM-Omni, LiteLLM, or New-API) that implement the standard
    OpenAI Images and Videos APIs. API keys are optional for unauthenticated
    self-hosted deployments.
    """

    provider_id = "openai-compatible"
    capabilities = MediaCapabilities(
        image_generation=True,
        video_generation=True,
        image_references=True,
        video_first_frame=True,
        video_last_frame=False,
        video_references=False,
        video_audio=False,
        three_d_generation=False,
    )

    def _optional_api_key(self) -> str:
        return self._config.resolve_api_key().strip()

    def _auth_headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        api_key = self._optional_api_key()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        return headers

    def _multipart_auth_headers(self) -> dict[str, str]:
        api_key = self._optional_api_key()
        return {"Authorization": f"Bearer {api_key}"} if api_key else {}

    def _is_openrouter_endpoint(self) -> bool:
        host = (urlsplit(self._config.base_url).hostname or "").lower()
        return host == "openrouter.ai" or host.endswith(".openrouter.ai")

    def _api_path(self, subpath: str) -> str:
        base = self._config.base_url.rstrip("/")
        parsed = urlsplit(base)
        if not parsed.path.strip("/"):
            return f"/v1{subpath}"
        return subpath

    def _video_content_url(self, task_id: str) -> str:
        base = self._config.base_url.rstrip("/")
        encoded_id = quote(task_id, safe="")
        return f"{base}{self._api_path(f'/videos/{encoded_id}/content')}"

    async def _request_multipart(
        self,
        client: httpx.AsyncClient,
        method: str,
        path: str,
        *,
        data: dict[str, str],
        files: list[tuple[str, tuple[str, bytes, str]]],
        provider_task_id: str | None = None,
    ) -> dict[str, Any]:
        try:
            response = await client.request(
                method,
                f"{self._config.base_url.rstrip('/')}{path}",
                headers=self._multipart_auth_headers(),
                data=data,
                files=files,
            )
        except httpx.TimeoutException as exc:
            raise MediaGenerationError(
                "The media provider request timed out.",
                code="provider_timeout",
                retryable=True,
                safe_to_resubmit=False,
                remediation="retry_later",
                model_instruction=(
                    "Do not retry this tool call manually because the provider may have accepted it. "
                    "Tell the user the request timed out."
                ),
                provider_task_id=provider_task_id,
            ) from exc
        except httpx.RequestError as exc:
            raise MediaGenerationError(
                "The media provider could not be reached.",
                code="provider_unavailable",
                retryable=True,
                safe_to_resubmit=False,
                remediation="retry_later",
                model_instruction=(
                    "Do not retry this tool call manually. Tell the user the provider is temporarily unavailable."
                ),
                provider_task_id=provider_task_id,
            ) from exc
        if response.is_error:
            raise response_error(response, provider_task_id=provider_task_id)
        try:
            payload = response.json()
        except ValueError as exc:
            raise MediaGenerationError(
                "The media provider returned invalid JSON.",
                code="provider_response_invalid",
            ) from exc
        if not isinstance(payload, dict):
            raise MediaGenerationError("The media provider returned an unexpected response")
        return payload

    async def _submit_image(
        self,
        client: httpx.AsyncClient,
        request: ImageGenerationRequest,
    ) -> MediaSubmission:
        size = _normalize_image_size(request.size)
        if request.reference_images:
            data: dict[str, str] = {
                "model": self.image_model,
                "prompt": request.prompt,
                "n": str(request.count),
            }
            if size:
                data["size"] = size
            field_name = "image" if len(request.reference_images) == 1 else "image[]"
            files: list[tuple[str, tuple[str, bytes, str]]] = []
            for index, ref in enumerate(request.reference_images):
                raw, mime, ext = await _decode_image_reference(client, ref)
                files.append((field_name, (f"reference-{index}.{ext}", raw, mime)))
            payload = await self._request_multipart(
                client,
                "POST",
                self._api_path("/images/edits"),
                data=data,
                files=files,
            )
        else:
            body: dict[str, Any] = {
                "model": self.image_model,
                "prompt": request.prompt,
                "n": request.count,
            }
            if size:
                body["size"] = size
            payload = await self._request_json(
                client,
                "POST",
                self._api_path("/images/generations"),
                json=body,
            )

        error = payload.get("error")
        if error:
            raise provider_payload_error(error, fallback="OpenAI-compatible image generation failed")
        artifacts = _extract_image_artifacts(payload)
        if not artifacts:
            raise MediaGenerationError("OpenAI-compatible image generation returned no usable images")
        return MediaSubmission(artifacts=artifacts)

    async def _submit_video(
        self,
        client: httpx.AsyncClient,
        request: VideoGenerationRequest,
    ) -> MediaSubmission:
        if self._is_openrouter_endpoint():
            payload = await self._submit_openrouter_video(client, request)
        else:
            payload = await self._submit_openai_video(client, request)

        error = payload.get("error")
        if error:
            raise provider_payload_error(error, fallback="OpenAI-compatible video generation failed")

        task_id = _extract_task_id(payload)
        status = str(payload.get("status") or "").strip().lower()
        if status in {"completed", "succeeded"}:
            artifacts = _extract_video_artifacts(payload)
            if not artifacts and task_id:
                artifacts = (
                    RemoteArtifact(
                        url=self._video_content_url(task_id),
                        media_type="video/mp4",
                        extension="mp4",
                    ),
                )
            if artifacts:
                return MediaSubmission(artifacts=artifacts)
            raise MediaGenerationError("OpenAI-compatible video generation completed without a video artifact")
        if status in {"failed", "error", "cancelled", "canceled", "expired"}:
            err = provider_payload_error(
                payload.get("error") or payload.get("message"),
                fallback=f"OpenAI-compatible video generation {status}",
                provider_task_id=task_id,
            )
            if status in {"cancelled", "canceled"}:
                err.code = "generation_cancelled"
            raise err
        if not task_id:
            artifacts = _extract_video_artifacts(payload)
            if artifacts:
                return MediaSubmission(artifacts=artifacts)
            raise MediaGenerationError("OpenAI-compatible video generation did not return a task id")
        return MediaSubmission(task=ProviderTask(task_id=task_id, kind="video", model=self.video_model))

    async def _submit_openai_video(
        self,
        client: httpx.AsyncClient,
        request: VideoGenerationRequest,
    ) -> dict[str, Any]:
        size = _resolve_video_size(request.aspect_ratio, request.resolution)
        reference = request.first_frame or (request.reference_images[0] if request.reference_images else None)
        if reference:
            raw, mime, ext = await _decode_image_reference(client, reference)
            return await self._request_multipart(
                client,
                "POST",
                self._api_path("/videos"),
                data={
                    "model": self.video_model,
                    "prompt": request.prompt,
                    "seconds": str(request.duration),
                    "size": size,
                },
                files=[("input_reference", (f"input-reference.{ext}", raw, mime))],
            )
        body: dict[str, Any] = {
            "model": self.video_model,
            "prompt": request.prompt,
            "seconds": str(request.duration),
            "size": size,
        }
        return await self._request_json(
            client,
            "POST",
            self._api_path("/videos"),
            json=body,
        )

    async def _submit_openrouter_video(
        self,
        client: httpx.AsyncClient,
        request: VideoGenerationRequest,
    ) -> dict[str, Any]:
        # OpenRouter's /api/v1/videos accepts JSON only (multipart returns 400).
        body: dict[str, Any] = {
            "model": self.video_model,
            "prompt": request.prompt,
            "duration": request.duration,
            "resolution": request.resolution,
            "aspect_ratio": request.aspect_ratio,
        }
        frame_images: list[dict[str, Any]] = []
        if request.first_frame:
            frame_images.append(
                {
                    "type": "image_url",
                    "image_url": {"url": request.first_frame},
                    "frame_type": "first_frame",
                }
            )
        if request.last_frame:
            frame_images.append(
                {
                    "type": "image_url",
                    "image_url": {"url": request.last_frame},
                    "frame_type": "last_frame",
                }
            )
        if frame_images:
            body["frame_images"] = frame_images
        if request.reference_images:
            body["input_references"] = [
                {"type": "image_url", "image_url": {"url": ref}} for ref in request.reference_images
            ]
        return await self._request_json(
            client,
            "POST",
            self._api_path("/videos"),
            json=body,
        )

    async def _poll_task(
        self,
        client: httpx.AsyncClient,
        task: ProviderTask,
    ) -> MediaJobUpdate:
        encoded_id = quote(task.task_id, safe="")
        payload = await self._request_json(
            client,
            "GET",
            self._api_path(f"/videos/{encoded_id}"),
            provider_task_id=task.task_id,
        )
        status = str(payload.get("status") or "").strip().lower()
        if status in {"completed", "succeeded"}:
            artifacts = _extract_video_artifacts(payload)
            if not artifacts:
                artifacts = (
                    RemoteArtifact(
                        url=self._video_content_url(task.task_id),
                        media_type="video/mp4",
                        extension="mp4",
                    ),
                )
            return MediaJobUpdate(status="succeeded", artifacts=artifacts)
        if status in {"failed", "error", "cancelled", "canceled", "expired"}:
            err = provider_payload_error(
                payload.get("error") or payload.get("message"),
                fallback=f"OpenAI-compatible task {task.task_id} {status}",
                provider_task_id=task.task_id,
            )
            if status in {"cancelled", "canceled"}:
                err.code = "generation_cancelled"
            raise err
        if status in {"in_progress", "processing", "running"}:
            return MediaJobUpdate(status="running")
        return MediaJobUpdate(status="pending")

    async def _cancel_task(self, client: httpx.AsyncClient, task: ProviderTask) -> None:
        encoded_id = quote(task.task_id, safe="")
        try:
            await client.delete(
                f"{self._config.base_url.rstrip('/')}{self._api_path(f'/videos/{encoded_id}')}",
                headers=self._multipart_auth_headers(),
            )
        except (httpx.HTTPError, ValueError):
            return

    async def _load_artifact(
        self,
        client: httpx.AsyncClient,
        artifact: RemoteArtifact,
    ) -> GeneratedMedia:
        if artifact.data is not None:
            return await super()._load_artifact(client, artifact)
        assert artifact.url is not None
        if self._is_same_origin_url(artifact.url):
            data = await self._download_authenticated_content(client, artifact.url)
            media_type, extension = detect_media(
                data,
                fallback_type=artifact.media_type or "video/mp4",
                fallback_extension=artifact.extension or "mp4",
            )
            return GeneratedMedia(
                data=data,
                media_type=media_type,
                extension=extension,
                role=artifact.role,
            )
        return await super()._load_artifact(client, artifact)

    def _is_same_origin_url(self, url: str) -> bool:
        target_origin = _origin(url)
        base_origin = _origin(self._config.base_url)
        return bool(target_origin[1]) and target_origin == base_origin

    async def _download_authenticated_content(self, client: httpx.AsyncClient, url: str) -> bytes:
        base_origin = _origin(self._config.base_url)
        current_url = url
        for _ in range(_MAX_REDIRECTS + 1):
            parsed = urlsplit(current_url)
            if parsed.scheme not in {"http", "https"}:
                raise MediaGenerationError("Media provider returned an unsupported download URL")
            current_origin = _origin(current_url)
            same_origin = bool(current_origin[1]) and current_origin == base_origin
            headers = self._multipart_auth_headers() if same_origin else {}
            try:
                response = await client.get(current_url, headers=headers, follow_redirects=False)
            except httpx.TimeoutException as exc:
                raise MediaGenerationError(
                    "Generated media download timed out.",
                    code="provider_timeout",
                    retryable=True,
                    safe_to_resubmit=False,
                    remediation="retry_download",
                    model_instruction="Do not regenerate the media. Tell the user the result download timed out.",
                ) from exc
            except httpx.RequestError as exc:
                raise MediaGenerationError(
                    "Generated media could not be downloaded.",
                    code="provider_unavailable",
                    retryable=True,
                    safe_to_resubmit=False,
                    remediation="retry_download",
                    model_instruction=(
                        "Do not regenerate the media. Tell the user the result download is temporarily unavailable."
                    ),
                ) from exc

            if response.status_code in {301, 302, 303, 307, 308}:
                location = response.headers.get("location")
                if not location:
                    raise MediaGenerationError(
                        "Generated media download returned an empty redirect.",
                        code="download_failed",
                        safe_to_resubmit=False,
                        remediation="retry_download",
                    )
                current_url = urljoin(current_url, location)
                continue

            if response.is_error:
                raise MediaGenerationError(
                    f"Generated media download failed with HTTP {response.status_code}.",
                    code="download_failed",
                    retryable=response.status_code >= 500,
                    safe_to_resubmit=False,
                    remediation="retry_download",
                    model_instruction="Do not regenerate the media. Retry downloading the existing result.",
                    http_status=response.status_code,
                )

            content_type = response.headers.get("content-type", "").lower()
            if "application/json" in content_type:
                try:
                    payload = response.json()
                except ValueError as exc:
                    raise MediaGenerationError(
                        "Generated media download returned invalid JSON.",
                        code="download_failed",
                        safe_to_resubmit=False,
                        remediation="retry_download",
                    ) from exc
                if isinstance(payload, Mapping):
                    nested_url = _extract_first_url(payload)
                    if nested_url:
                        current_url = urljoin(current_url, nested_url)
                        continue
                raise MediaGenerationError(
                    "Generated media download returned JSON without a download URL.",
                    code="download_failed",
                    safe_to_resubmit=False,
                    remediation="retry_download",
                )

            if not response.content:
                raise MediaGenerationError(
                    "Generated media download returned an empty file.",
                    code="download_failed",
                    safe_to_resubmit=False,
                    remediation="retry_download",
                    model_instruction="Do not regenerate the media. The provider returned an empty file.",
                )
            return response.content

        raise MediaGenerationError(
            "Generated media download exceeded maximum redirects.",
            code="download_failed",
            safe_to_resubmit=False,
            remediation="retry_download",
        )


def _origin(url: str) -> tuple[str, str, int]:
    parsed = urlsplit(url)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    port = parsed.port
    if port is None:
        port = 443 if scheme == "https" else 80 if scheme == "http" else -1
    return (scheme, host, port)


def _normalize_image_size(raw: str | None) -> str | None:
    if raw is None:
        return None
    cleaned = raw.strip()
    if not cleaned:
        return None
    match = _EXPLICIT_SIZE.fullmatch(cleaned)
    if match:
        return f"{match.group(1)}x{match.group(2)}"
    if cleaned in _IMAGE_RATIO_SIZES:
        return _IMAGE_RATIO_SIZES[cleaned]
    return cleaned


def _resolve_video_size(aspect_ratio: str, resolution: str) -> str:
    ratio = aspect_ratio.strip()
    match = _EXPLICIT_SIZE.fullmatch(ratio)
    if match:
        return f"{match.group(1)}x{match.group(2)}"
    res = resolution.strip().lower()
    if (ratio, res) in _VIDEO_SIZES:
        return _VIDEO_SIZES[(ratio, res)]
    if (ratio, "720p") in _VIDEO_SIZES:
        return _VIDEO_SIZES[(ratio, "720p")]
    if res == "480p":
        return "832x480"
    if res == "1080p":
        return "1920x1080"
    return "1280x720"


def _extract_task_id(payload: Mapping[str, Any]) -> str | None:
    for key in ("id", "task_id"):
        raw = payload.get(key)
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
    return None


def _extract_image_artifacts(payload: Mapping[str, Any]) -> tuple[RemoteArtifact, ...]:
    rows = payload.get("data")
    if not isinstance(rows, list):
        return ()
    artifacts: list[RemoteArtifact] = []
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        encoded = row.get("b64_json")
        if isinstance(encoded, str) and encoded:
            try:
                raw = base64.b64decode(encoded, validate=True)
            except (binascii.Error, ValueError) as exc:
                raise MediaGenerationError("OpenAI-compatible provider returned invalid base64 image data") from exc
            media_type, extension = detect_media(raw, fallback_type="image/png", fallback_extension="png")
            artifacts.append(RemoteArtifact(data=raw, media_type=media_type, extension=extension))
            continue
        url = row.get("url")
        if isinstance(url, str) and url.strip():
            artifacts.append(RemoteArtifact(url=url.strip(), media_type="image/png", extension="png"))
    return tuple(artifacts)


def _extract_first_url(payload: Mapping[str, Any]) -> str | None:
    for key in ("video_url", "url", "file_url"):
        raw = payload.get(key)
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
    unsigned_urls = payload.get("unsigned_urls")
    if isinstance(unsigned_urls, list):
        for raw in unsigned_urls:
            if isinstance(raw, str) and raw.strip():
                return raw.strip()
    for container_key in ("content", "output", "result"):
        nested = payload.get(container_key)
        if isinstance(nested, Mapping):
            url = _extract_first_url(nested)
            if url:
                return url
    rows = payload.get("data")
    if isinstance(rows, list):
        for row in rows:
            if isinstance(row, Mapping):
                url = _extract_first_url(row)
                if url:
                    return url
    return None


def _extract_video_artifacts(payload: Mapping[str, Any]) -> tuple[RemoteArtifact, ...]:
    url = _extract_first_url(payload)
    if url:
        return (RemoteArtifact(url=url, media_type="video/mp4", extension="mp4"),)
    rows = payload.get("data")
    if isinstance(rows, list):
        for row in rows:
            if isinstance(row, Mapping):
                encoded = row.get("b64_json")
                if isinstance(encoded, str) and encoded:
                    try:
                        raw = base64.b64decode(encoded, validate=True)
                    except (binascii.Error, ValueError) as exc:
                        raise MediaGenerationError(
                            "OpenAI-compatible provider returned invalid base64 video data"
                        ) from exc
                    media_type, extension = detect_media(raw, fallback_type="video/mp4", fallback_extension="mp4")
                    return (RemoteArtifact(data=raw, media_type=media_type, extension=extension),)
    return ()


async def _decode_image_reference(client: httpx.AsyncClient, ref: str) -> tuple[bytes, str, str]:
    match = _DATA_URL.fullmatch(ref.strip())
    if match:
        mime = match.group(1).strip().lower()
        encoded = re.sub(r"\s+", "", match.group(2))
        try:
            raw = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise MediaGenerationError(
                "Reference image contains invalid base64 data.",
                code="invalid_request",
                category="validation",
            ) from exc
        if len(raw) > _MAX_REFERENCE_IMAGE_BYTES:
            raise MediaGenerationError(
                "Reference image exceeds the maximum allowed size.",
                code="invalid_request",
                category="validation",
            )
        detected_mime, detected_ext = detect_media(
            raw,
            fallback_type=mime if mime.startswith("image/") else "image/png",
            fallback_extension=_MIME_EXTENSIONS.get(mime, "png"),
        )
        return raw, detected_mime, detected_ext

    if urlsplit(ref).scheme in {"http", "https"}:
        return await _fetch_image_reference_url(client, ref.strip())

    raise MediaGenerationError(
        "Reference image must be a workspace path, HTTP(S) URL, or base64 data URL.",
        code="invalid_request",
        category="validation",
    )


async def _fetch_image_reference_url(client: httpx.AsyncClient, url: str) -> tuple[bytes, str, str]:
    current_url = url
    for _ in range(_MAX_REDIRECTS + 1):
        try:
            validate_agent_fetch_url(current_url)
        except UnsafeAgentFetchUrlError as exc:
            raise MediaGenerationError(
                "Reference image URL is not allowed.",
                code="invalid_request",
                category="validation",
            ) from exc
        try:
            async with client.stream("GET", current_url, follow_redirects=False) as response:
                if response.status_code in {301, 302, 303, 307, 308}:
                    location = response.headers.get("location")
                    if not location:
                        raise MediaGenerationError(
                            "Reference image download returned an empty redirect.",
                            code="invalid_request",
                            category="validation",
                        )
                    current_url = urljoin(current_url, location)
                    continue
                if response.is_error:
                    raise MediaGenerationError(
                        f"Reference image download failed with HTTP {response.status_code}.",
                        code="invalid_request",
                        category="validation",
                    )
                buffer = bytearray()
                async for chunk in response.aiter_bytes():
                    buffer.extend(chunk)
                    if len(buffer) > _MAX_REFERENCE_IMAGE_BYTES:
                        raise MediaGenerationError(
                            "Reference image exceeds the maximum allowed size.",
                            code="invalid_request",
                            category="validation",
                        )
                raw = bytes(buffer)
                content_type = response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
        except httpx.HTTPError as exc:
            raise MediaGenerationError(
                "Could not fetch reference image URL.",
                code="provider_unavailable",
                retryable=True,
            ) from exc

        if not raw:
            raise MediaGenerationError(
                "Reference image download returned an empty response.",
                code="invalid_request",
                category="validation",
            )
        return _validate_image_reference_bytes(raw, content_type=content_type)

    raise MediaGenerationError(
        "Reference image download exceeded maximum redirects.",
        code="invalid_request",
        category="validation",
    )


def _validate_image_reference_bytes(raw: bytes, *, content_type: str) -> tuple[bytes, str, str]:
    detected_mime, detected_ext = detect_media(raw, fallback_type="", fallback_extension="")
    if detected_mime.startswith("image/"):
        return raw, detected_mime, detected_ext
    if content_type.startswith("image/"):
        return raw, content_type, _MIME_EXTENSIONS.get(content_type, "png")
    raise MediaGenerationError(
        "Reference URL did not return a valid image.",
        code="invalid_request",
        category="validation",
    )


__all__ = ["OpenAICompatibleMediaProvider"]
