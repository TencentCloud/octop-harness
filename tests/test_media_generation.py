"""Tests for provider-neutral media tools and the Volcengine adapter."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import httpx
import pytest
from deepagents.backends import FilesystemBackend
from langchain_core.messages import ToolMessage

from octop_harness.agent import HarnessAgent
from octop_harness.backends.workspace import BackendWorkspace
from octop_harness.builtin.tools.media_generation import build_media_generation_tools
from octop_harness.config import (
    HarnessAgentConfig,
    MediaGenerationConfig,
    MediaProviderConfig,
    ModelConfig,
    ProviderConfig,
)
from octop_harness.media.base import BaseMediaProvider
from octop_harness.media.errors import MediaGenerationError
from octop_harness.media.manager import MediaManager
from octop_harness.media.models import (
    GeneratedMedia,
    ImageGenerationRequest,
    MediaCapabilities,
    MediaJob,
    MediaJobUpdate,
    MediaSubmission,
    ProviderTask,
    RemoteArtifact,
    ThreeDGenerationRequest,
    VideoGenerationRequest,
)
from octop_harness.media.providers.dashscope import DashScopeMediaProvider
from octop_harness.media.providers.minimax import MiniMaxMediaProvider
from octop_harness.media.providers.tencent_tokenhub import TencentTokenHubMediaProvider
from octop_harness.media.providers.volcengine import VolcengineMediaProvider
from octop_harness.media.registry import create_media_manager, create_media_provider

_PNG = b"\x89PNG\r\n\x1a\nimage-bytes"
_MP4 = b"\x00\x00\x00\x18ftypmp42video-bytes"
_GLB = b"glTF\x02\x00\x00\x00glb-bytes"
_ZIP = b"PK\x03\x04zip-bytes"


class _FakeProvider:
    provider_id = "fake"
    image_model = "fake-image"
    video_model = "fake-video"
    capabilities = MediaCapabilities()
    poll_interval_seconds = 0.001
    task_timeout_seconds = 1.0

    def __init__(self) -> None:
        self.image_request: ImageGenerationRequest | None = None
        self.video_request: VideoGenerationRequest | None = None

    async def submit_image(self, request: ImageGenerationRequest) -> MediaSubmission:
        self.image_request = request
        return MediaSubmission(artifacts=(RemoteArtifact(data=_PNG, media_type="image/png", extension="png"),))

    async def submit_video(self, request: VideoGenerationRequest) -> MediaSubmission:
        self.video_request = request
        return MediaSubmission(artifacts=(RemoteArtifact(data=_MP4, media_type="video/mp4", extension="mp4"),))

    async def poll(self, task: ProviderTask) -> MediaJobUpdate:
        del task
        return MediaJobUpdate(status="pending")

    async def cancel(self, task: ProviderTask) -> None:
        del task

    async def load_artifact(self, artifact: RemoteArtifact) -> GeneratedMedia:
        assert artifact.data is not None
        return GeneratedMedia(
            data=artifact.data,
            media_type=artifact.media_type or "application/octet-stream",
            extension=artifact.extension or "bin",
        )


class _FailingProvider(_FakeProvider):
    async def submit_image(self, request: ImageGenerationRequest) -> MediaSubmission:
        del request
        raise MediaGenerationError(
            "The configured image model is not enabled.",
            code="model_access_required",
            category="authorization",
            remediation="configure_model",
            model_instruction="Do not retry. Ask the user to enable the configured image model.",
        )


class _AsyncFakeProvider(_FakeProvider):
    def __init__(self) -> None:
        super().__init__()
        self.polls = 0

    async def submit_video(self, request: VideoGenerationRequest) -> MediaSubmission:
        self.video_request = request
        return MediaSubmission(task=ProviderTask(task_id="provider-task-1", kind="video", model=self.video_model))

    async def poll(self, task: ProviderTask) -> MediaJobUpdate:
        assert task.task_id == "provider-task-1"
        self.polls += 1
        if self.polls == 1:
            return MediaJobUpdate(status="running")
        return MediaJobUpdate(
            status="succeeded",
            artifacts=(RemoteArtifact(data=_MP4, media_type="video/mp4", extension="mp4"),),
        )


class _NeverCompletesProvider(_AsyncFakeProvider):
    task_timeout_seconds = 0.000000001

    def __init__(self) -> None:
        super().__init__()
        self.cancelled = False

    async def poll(self, task: ProviderTask) -> MediaJobUpdate:
        del task
        return MediaJobUpdate(status="running")

    async def cancel(self, task: ProviderTask) -> None:
        del task
        self.cancelled = True


class _RecordingJobStore:
    def __init__(self) -> None:
        self.jobs: dict[str, MediaJob] = {}

    async def save(self, job: MediaJob) -> None:
        self.jobs[job.id] = job

    async def get(self, job_id: str) -> MediaJob | None:
        return self.jobs.get(job_id)


def _media_config(**overrides: Any) -> MediaGenerationConfig:
    return MediaGenerationConfig(api_key="ark-test-key", **overrides)


def _workspace(tmp_path: Path) -> BackendWorkspace:
    backend = FilesystemBackend(root_dir=str(tmp_path), virtual_mode=True)
    return BackendWorkspace(backend, tmp_path)


@pytest.mark.asyncio
async def test_generate_image_tool_normalizes_reference_and_stores_workbuddy_result(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    workspace.upload_bytes("references/source.png", _PNG)
    provider = _FakeProvider()
    image_tool, _ = build_media_generation_tools(workspace, _media_config(), provider=provider)

    result = await image_tool.ainvoke(
        {
            "prompt": "  turn this into a paper sculpture  ",
            "reference_images": ["references/source.png"],
            "count": 1,
        }
    )

    assert provider.image_request is not None
    assert provider.image_request.prompt == "turn this into a paper sculpture"
    assert provider.image_request.reference_images[0].startswith("data:image/png;base64,")
    assert result["type"] == "image_gen_tool_result"
    assert result["status"] == "completed"
    assert result["is_error"] is False
    assert result["execution"] == {
        "provider": "fake",
        "model": "fake-image",
        "fallback_used": False,
    }
    assert result["provider"] == "fake"
    image = result["images"][0]
    assert image["path"].startswith("generated/images/image-")
    assert Path(image["localPath"]).read_bytes() == _PNG


@pytest.mark.asyncio
async def test_generate_video_tool_maps_frames_and_stores_result(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    provider = _FakeProvider()
    _, video_tool = build_media_generation_tools(workspace, _media_config(), provider=provider)

    result = await video_tool.ainvoke(
        {
            "prompt": "camera pushes in",
            "first_frame": "https://example.com/first.png",
            "last_frame": "https://example.com/last.png",
            "reference_images": ["data:image/png;base64,eA=="],
            "duration": 10,
            "aspect_ratio": "9:16",
            "resolution": "1080p",
            "generate_audio": False,
        }
    )

    assert provider.video_request == VideoGenerationRequest(
        prompt="camera pushes in",
        first_frame="https://example.com/first.png",
        last_frame="https://example.com/last.png",
        reference_images=("data:image/png;base64,eA==",),
        duration=10,
        aspect_ratio="9:16",
        resolution="1080p",
        generate_audio=False,
    )
    assert result["type"] == "video_gen_tool_result"
    video = result["videos"][0]
    assert video["path"].startswith("generated/videos/video-")
    assert Path(video["localPath"]).read_bytes() == _MP4


@pytest.mark.asyncio
async def test_generate_tool_validates_billable_request_before_provider_call(tmp_path: Path) -> None:
    provider = _FakeProvider()
    image_tool, video_tool = build_media_generation_tools(_workspace(tmp_path), _media_config(), provider=provider)

    image_result = await image_tool.ainvoke(
        {
            "name": "generate_image",
            "args": {"prompt": "x", "count": 5},
            "id": "invalid-image-call",
            "type": "tool_call",
        }
    )
    video_result = await video_tool.ainvoke(
        {
            "name": "generate_video",
            "args": {"prompt": "x", "duration": 16},
            "id": "invalid-video-call",
            "type": "tool_call",
        }
    )

    assert isinstance(image_result, ToolMessage)
    assert isinstance(video_result, ToolMessage)
    assert image_result.status == "error"
    assert video_result.status == "error"
    assert json.loads(image_result.text)["error"]["code"] == "invalid_request"
    assert json.loads(video_result.text)["remediation"]["action"] == "adjust_request"

    assert provider.image_request is None
    assert provider.video_request is None


def test_media_tool_schema_explains_routing_and_arguments(tmp_path: Path) -> None:
    image_tool, video_tool = build_media_generation_tools(
        _workspace(tmp_path),
        _media_config(),
        provider=_FakeProvider(),
    )

    assert "Do not use for image analysis" in image_tool.description
    assert "do not retry manually" in image_tool.description
    assert "billable and may take minutes" in video_tool.description
    assert "never invent a path" in image_tool.args["reference_images"]["description"]
    assert image_tool.args["count"]["minimum"] == 1
    assert image_tool.args["count"]["maximum"] == 4
    assert "synchronized audio" in video_tool.args["generate_audio"]["description"]


@pytest.mark.asyncio
async def test_media_operational_failure_becomes_model_visible_tool_error(tmp_path: Path) -> None:
    image_tool, _ = build_media_generation_tools(
        _workspace(tmp_path),
        _media_config(),
        provider=_FailingProvider(),
    )

    result = await image_tool.ainvoke(
        {
            "name": "generate_image",
            "args": {"prompt": "a footballer"},
            "id": "image-call-1",
            "type": "tool_call",
        }
    )

    assert isinstance(result, ToolMessage)
    assert result.status == "error"
    payload = json.loads(result.text)
    assert payload["status"] == "failed"
    assert payload["is_error"] is True
    assert payload["error"]["code"] == "model_access_required"
    assert payload["error"]["retryable"] is False
    assert payload["remediation"]["action"] == "configure_model"
    assert "Do not retry" in payload["remediation"]["model_instruction"]


@pytest.mark.asyncio
async def test_volcengine_image_request_uses_seedream_api_and_decodes_base64() -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["auth"] = request.headers.get("Authorization")
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"data": [{"b64_json": base64.b64encode(_PNG).decode()}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = VolcengineMediaProvider(_media_config(), client=client)
        result = await provider.generate_image(
            ImageGenerationRequest(
                prompt="a red panda",
                reference_images=("https://example.com/ref.png",),
                size="2048x2048",
                count=2,
                seed=7,
            )
        )

    assert seen["path"] == "/api/v3/images/generations"
    assert seen["auth"] == "Bearer ark-test-key"
    assert seen["body"] == {
        "model": "doubao-seedream-5-0-lite-260128",
        "prompt": "a red panda",
        "response_format": "b64_json",
        "watermark": False,
        "sequential_image_generation": "auto",
        "image": ["https://example.com/ref.png"],
        "size": "2048x2048",
        "seed": 7,
        "sequential_image_generation_options": {"max_images": 2},
    }
    assert result == [GeneratedMedia(data=_PNG, media_type="image/png", extension="png")]


@pytest.mark.asyncio
async def test_seedream_5_5_single_image_omits_sequential_generation_flag() -> None:
    seen_body: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen_body.update(json.loads(request.content))
        return httpx.Response(200, json={"data": [{"b64_json": base64.b64encode(_PNG).decode()}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = VolcengineMediaProvider(_media_config(image_model="doubao-seedream-5-5-261028"), client=client)
        await provider.generate_image(ImageGenerationRequest(prompt="a glass cup"))

    assert seen_body["model"] == "doubao-seedream-5-5-261028"
    assert "sequential_image_generation" not in seen_body
    assert "sequential_image_generation_options" not in seen_body


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model",
    # 5-0-pro / flash match the wide doubao-seedream-5-0 prefix in
    # _seedream_image_size but reject group images, so the rejection list must
    # stay narrower than that size check (#372).
    ["doubao-seedream-5-5-261028", "doubao-seedream-5-0-pro-260128", "doubao-seedream-5-0-flash-260915"],
)
async def test_seedream_non_group_models_reject_multiple_images_without_calling_provider(model: str) -> None:
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json={"data": [{"b64_json": base64.b64encode(_PNG).decode()}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = VolcengineMediaProvider(_media_config(image_model=model), client=client)
        with pytest.raises(MediaGenerationError) as excinfo:
            await provider.generate_image(ImageGenerationRequest(prompt="a glass cup", count=2))

    assert excinfo.value.code == "unsupported_input"
    assert excinfo.value.category == "validation"
    assert calls == []


@pytest.mark.asyncio
async def test_seedream_endpoint_id_sends_sequential_generation() -> None:
    # Endpoint IDs front an unknown model version, so the request goes out and
    # Ark decides whether the underlying model supports group images.
    seen_body: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen_body.update(json.loads(request.content))
        return httpx.Response(200, json={"data": [{"b64_json": base64.b64encode(_PNG).decode()}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = VolcengineMediaProvider(_media_config(image_model="ep-20260101-abc123"), client=client)
        await provider.generate_image(ImageGenerationRequest(prompt="a paper crane", count=2))

    assert seen_body["model"] == "ep-20260101-abc123"
    assert seen_body["sequential_image_generation"] == "auto"
    assert seen_body["sequential_image_generation_options"] == {"max_images": 2}


@pytest.mark.asyncio
async def test_seedream_single_image_omits_sequential_generation_flag() -> None:
    seen_body: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen_body.update(json.loads(request.content))
        return httpx.Response(200, json={"data": [{"b64_json": base64.b64encode(_PNG).decode()}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = VolcengineMediaProvider(_media_config(), client=client)
        await provider.generate_image(ImageGenerationRequest(prompt="a paper crane"))

    assert "sequential_image_generation" not in seen_body
    assert "sequential_image_generation_options" not in seen_body


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model",
    ["doubao-seedream-4-0-250828", "doubao-seedream-4-5-251128", "doubao-seedream-5-0-lite-260128"],
)
async def test_seedream_group_capable_models_send_sequential_generation(model: str) -> None:
    seen_body: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen_body.update(json.loads(request.content))
        return httpx.Response(200, json={"data": [{"b64_json": base64.b64encode(_PNG).decode()}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = VolcengineMediaProvider(_media_config(image_model=model), client=client)
        await provider.generate_image(ImageGenerationRequest(prompt="a paper crane", count=2))

    assert seen_body["sequential_image_generation"] == "auto"
    assert seen_body["sequential_image_generation_options"] == {"max_images": 2}


@pytest.mark.asyncio
async def test_seedream_5_upgrades_undersized_image_request_to_2k() -> None:
    seen_body: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen_body.update(json.loads(request.content))
        return httpx.Response(200, json={"data": [{"b64_json": base64.b64encode(_PNG).decode()}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = VolcengineMediaProvider(_media_config(), client=client)
        await provider.generate_image(ImageGenerationRequest(prompt="a ball", size="1024x1024"))

    assert seen_body["size"] == "2K"


@pytest.mark.asyncio
async def test_volcengine_video_request_polls_and_downloads_without_leaking_auth() -> None:
    polls = 0
    seen_body: dict[str, Any] = {}
    download_auth: str | None = "not-called"

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal polls, download_auth
        if request.url.host == "media.example":
            download_auth = request.headers.get("Authorization")
            return httpx.Response(200, content=_MP4)
        if request.method == "POST":
            seen_body.update(json.loads(request.content))
            return httpx.Response(200, json={"id": "cgt-1"})
        polls += 1
        if polls == 1:
            return httpx.Response(200, json={"id": "cgt-1", "status": "running"})
        return httpx.Response(
            200,
            json={"id": "cgt-1", "status": "succeeded", "content": {"video_url": "https://media.example/v.mp4"}},
        )

    config = _media_config(
        video_model="doubao-seedance-2-0-260128",
        video_poll_interval_seconds=0.001,
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = VolcengineMediaProvider(config, client=client)
        result = await provider.generate_video(
            VideoGenerationRequest(
                prompt="a moving camera",
                first_frame="https://example.com/first.png",
                reference_images=("data:image/png;base64,eA==",),
                duration=8,
                aspect_ratio="16:9",
                resolution="1080p",
                generate_audio=True,
            )
        )

    assert seen_body["model"] == "doubao-seedance-2-0-260128"
    assert seen_body["content"] == [
        {"type": "text", "text": "a moving camera"},
        {
            "type": "image_url",
            "image_url": {"url": "https://example.com/first.png"},
            "role": "first_frame",
        },
        {
            "type": "image_url",
            "image_url": {"url": "data:image/png;base64,eA=="},
            "role": "reference_image",
        },
    ]
    assert seen_body["duration"] == 8
    assert seen_body["generate_audio"] is True
    assert polls == 2
    assert download_auth is None
    assert result == [GeneratedMedia(data=_MP4, media_type="video/mp4", extension="mp4")]


@pytest.mark.asyncio
async def test_volcengine_video_failure_surfaces_provider_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(200, json={"id": "cgt-bad"})
        return httpx.Response(
            200,
            json={"status": "failed", "error": {"code": "Unsafe", "message": "blocked"}},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = VolcengineMediaProvider(_media_config(), client=client)
        with pytest.raises(MediaGenerationError, match=r"Unsafe: blocked") as exc_info:
            await provider.generate_video(VideoGenerationRequest(prompt="x"))

    assert exc_info.value.code == "content_rejected"
    assert exc_info.value.category == "safety"
    assert exc_info.value.safe_to_resubmit is False


@pytest.mark.asyncio
async def test_volcengine_http_auth_error_is_actionable() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401,
            json={"error": {"code": "InvalidAuthentication", "message": "bad key"}},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = VolcengineMediaProvider(_media_config(), client=client)
        with pytest.raises(MediaGenerationError) as exc_info:
            await provider.generate_image(ImageGenerationRequest(prompt="x"))

    error = exc_info.value
    assert error.code == "credential_invalid"
    assert error.category == "authentication"
    assert error.remediation == "configure_credentials"
    assert error.retryable is False


@pytest.mark.asyncio
async def test_volcengine_video_timeout_cancels_remote_task() -> None:
    methods: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        methods.append(request.method)
        if request.method == "POST":
            return httpx.Response(200, json={"id": "cgt-timeout"})
        if request.method == "DELETE":
            return httpx.Response(204)
        return httpx.Response(200, json={"id": "cgt-timeout", "status": "running"})

    config = _media_config(video_timeout_seconds=0.000000001)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = VolcengineMediaProvider(config, client=client)
        with pytest.raises(MediaGenerationError, match="timed out"):
            await provider.generate_video(VideoGenerationRequest(prompt="x"))

    assert methods == ["POST", "GET", "DELETE"]


@pytest.mark.parametrize(
    ("provider_name", "provider_type", "api_key_env", "image_model", "video_model"),
    [
        (
            "volcengine",
            VolcengineMediaProvider,
            "ARK_API_KEY",
            "doubao-seedream-5-0-lite-260128",
            "doubao-seedance-2-0-mini-260615",
        ),
        (
            "dashscope",
            DashScopeMediaProvider,
            "DASHSCOPE_API_KEY",
            "wan2.7-image-pro",
            "wan3.0-video-prime",
        ),
        ("minimax", MiniMaxMediaProvider, "MINIMAX_API_KEY", "image-01", "MiniMax-H3"),
        (
            "tencent-tokenhub",
            TencentTokenHubMediaProvider,
            "TENCENT_TOKENHUB_API_KEY",
            "hy-image-v3.5-preview",
            "hy-video-v1.5",
        ),
    ],
)
def test_media_provider_registry_applies_provider_defaults(
    provider_name: str,
    provider_type: type[BaseMediaProvider],
    api_key_env: str,
    image_model: str,
    video_model: str,
) -> None:
    config = MediaGenerationConfig(provider=provider_name, api_key="test")  # type: ignore[arg-type]

    provider = create_media_provider(config)

    assert isinstance(provider, provider_type)
    assert config.api_key_env == api_key_env
    assert config.image_model == image_model
    assert config.video_model == video_model


def test_media_manager_builds_named_multi_provider_routes_without_serializing_secrets(tmp_path: Path) -> None:
    config = MediaGenerationConfig(
        providers=[
            MediaProviderConfig(
                id="ark-images",
                provider="volcengine",
                api_key="ark-secret",
                video_enabled=False,
            ),
            MediaProviderConfig(
                id="minimax-videos",
                provider="minimax",
                api_key="minimax-secret",
                image_enabled=False,
            ),
        ],
        default_image_provider="ark-images",
        default_video_provider="minimax-videos",
    )

    manager = create_media_manager(config, _workspace(tmp_path))

    assert manager.route_info("image").provider_id == "ark-images"
    assert manager.route_info("image").provider_type == "volcengine"
    assert manager.route_info("video").provider_id == "minimax-videos"
    assert manager.route_info("video").provider_type == "minimax"
    serialized = config.to_dict()
    assert "ark-secret" not in json.dumps(serialized)
    assert MediaGenerationConfig.from_dict(serialized).to_dict() == serialized


@pytest.mark.asyncio
async def test_media_manager_owns_async_job_lifecycle_and_workspace_persistence(tmp_path: Path) -> None:
    provider = _AsyncFakeProvider()
    jobs = _RecordingJobStore()
    manager = MediaManager(_workspace(tmp_path), output_dir="generated", job_store=jobs)
    manager.add_provider("custom-video", provider, image_enabled=False)

    started = await manager.submit_video(VideoGenerationRequest(prompt="camera pushes in"))
    assert isinstance(started, MediaJob)
    assert started.status == "pending"

    result = await manager.wait(started.id)

    assert provider.polls == 2
    assert result.provider_id == "custom-video"
    assert result.provider_type == "fake"
    assert result.provider_task_id == "provider-task-1"
    assert len(jobs.jobs) == 1
    stored_job = next(iter(jobs.jobs.values()))
    assert stored_job.status == "succeeded"
    assert stored_job.result == result
    assert Path(result.artifacts[0].local_path).read_bytes() == _MP4


@pytest.mark.asyncio
async def test_media_manager_times_out_and_records_failed_job(tmp_path: Path) -> None:
    provider = _NeverCompletesProvider()
    jobs = _RecordingJobStore()
    manager = MediaManager(_workspace(tmp_path), output_dir="generated", job_store=jobs)
    manager.add_provider("custom-video", provider, image_enabled=False)
    started = await manager.submit_video(VideoGenerationRequest(prompt="never completes"))
    assert isinstance(started, MediaJob)

    with pytest.raises(MediaGenerationError, match="timed out") as exc_info:
        await manager.wait(started.id)

    assert exc_info.value.provider_task_id == "provider-task-1"
    assert provider.cancelled is True
    assert jobs.jobs[started.id].status == "failed"


@pytest.mark.asyncio
async def test_dashscope_wan_image_sync_request_and_download() -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "dashscope-result.example":
            seen["download_auth"] = request.headers.get("Authorization")
            return httpx.Response(200, content=_PNG)
        seen["path"] = request.url.path
        seen["auth"] = request.headers.get("Authorization")
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "output": {
                    "choices": [
                        {
                            "message": {
                                "content": [{"type": "image", "image": "https://dashscope-result.example/image.png"}]
                            }
                        }
                    ]
                }
            },
        )

    config = _media_config(provider="dashscope", image_model="wan2.6-t2i")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = DashScopeMediaProvider(config, client=client)
        result = await provider.generate_image(
            ImageGenerationRequest(prompt="水墨山水", size="1280x1280", count=2, seed=9)
        )

    assert seen["path"] == "/api/v1/services/aigc/multimodal-generation/generation"
    assert seen["auth"] == "Bearer ark-test-key"
    assert seen["download_auth"] is None
    assert seen["body"] == {
        "model": "wan2.6-t2i",
        "input": {"messages": [{"role": "user", "content": [{"text": "水墨山水"}]}]},
        "parameters": {"n": 2, "watermark": False, "size": "1280*1280", "seed": 9},
    }
    assert result == [GeneratedMedia(data=_PNG, media_type="image/png", extension="png")]


@pytest.mark.asyncio
async def test_dashscope_modern_image_model_accepts_reference_images() -> None:
    seen_body: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "dashscope-result.example":
            return httpx.Response(200, content=_PNG)
        seen_body.update(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "output": {
                    "choices": [
                        {
                            "message": {
                                "content": [{"type": "image", "image": "https://dashscope-result.example/image.png"}]
                            }
                        }
                    ]
                }
            },
        )

    config = _media_config(provider="dashscope", image_model="wan2.7-image-pro")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = DashScopeMediaProvider(config, client=client)
        result = await provider.generate_image(
            ImageGenerationRequest(
                prompt="把图一改成夜景",
                reference_images=("https://example.com/reference.png",),
                size="2K",
                count=2,
                seed=12,
                watermark=True,
            )
        )

    assert seen_body == {
        "model": "wan2.7-image-pro",
        "input": {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"image": "https://example.com/reference.png"},
                        {"text": "把图一改成夜景"},
                    ],
                }
            ]
        },
        "parameters": {"n": 2, "watermark": True, "size": "2K", "seed": 12},
    }
    assert result == [GeneratedMedia(data=_PNG, media_type="image/png", extension="png")]


@pytest.mark.asyncio
async def test_dashscope_wan_video_async_request_polls_and_downloads() -> None:
    seen_body: dict[str, Any] = {}
    seen_async_header: str | None = None

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal seen_async_header
        if request.url.host == "dashscope-result.example":
            return httpx.Response(200, content=_MP4)
        if request.method == "POST":
            seen_async_header = request.headers.get("X-DashScope-Async")
            seen_body.update(json.loads(request.content))
            return httpx.Response(200, json={"output": {"task_id": "wan-task", "task_status": "PENDING"}})
        return httpx.Response(
            200,
            json={
                "output": {
                    "task_id": "wan-task",
                    "task_status": "SUCCEEDED",
                    "video_url": "https://dashscope-result.example/video.mp4",
                }
            },
        )

    config = _media_config(
        provider="dashscope",
        video_model="wan2.7-t2v",
        video_poll_interval_seconds=0.001,
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = DashScopeMediaProvider(config, client=client)
        result = await provider.generate_video(
            VideoGenerationRequest(
                prompt="一只猫在月光下奔跑",
                duration=10,
                aspect_ratio="9:16",
                resolution="720p",
                watermark=True,
            )
        )

    assert seen_async_header == "enable"
    assert seen_body == {
        "model": "wan2.7-t2v",
        "input": {"prompt": "一只猫在月光下奔跑"},
        "parameters": {
            "resolution": "720P",
            "ratio": "9:16",
            "duration": 10,
            "watermark": True,
        },
    }
    assert result == [GeneratedMedia(data=_MP4, media_type="video/mp4", extension="mp4")]


@pytest.mark.asyncio
async def test_dashscope_wan3_video_maps_provider_neutral_media() -> None:
    seen_body: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen_body.update(json.loads(request.content))
        return httpx.Response(200, json={"output": {"task_id": "wan3-task", "task_status": "PENDING"}})

    config = _media_config(provider="dashscope", video_model="wan3.0-video-prime")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = DashScopeMediaProvider(config, client=client)
        submission = await provider.submit_video(
            VideoGenerationRequest(
                prompt="让角色转身看向镜头",
                first_frame="https://example.com/first.png",
                reference_images=("data:image/png;base64,eA==",),
                duration=12,
                aspect_ratio="9:16",
                resolution="1080p",
                generate_audio=True,
                seed=8,
                watermark=True,
            )
        )

    assert submission.task == ProviderTask(task_id="wan3-task", kind="video", model="wan3.0-video-prime")
    assert seen_body == {
        "model": "wan3.0-video-prime",
        "input": {
            "prompt": "让角色转身看向镜头",
            "media": [
                {"type": "first_frame", "url": "https://example.com/first.png"},
                {"type": "reference_image", "url": "data:image/png;base64,eA=="},
            ],
        },
        "parameters": {
            "resolution": "1080P",
            "ratio": "adaptive",
            "duration": 12,
            "watermark": True,
            "seed": 8,
            "audio": True,
        },
    }


@pytest.mark.asyncio
async def test_minimax_image_request_decodes_base64() -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "data": {"image_base64": [base64.b64encode(_PNG).decode()]},
                "base_resp": {"status_code": 0, "status_msg": "success"},
            },
        )

    config = _media_config(provider="minimax")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = MiniMaxMediaProvider(config, client=client)
        result = await provider.generate_image(
            ImageGenerationRequest(prompt="未来城市", size="16:9", count=2, seed=42, watermark=True)
        )

    assert seen["path"] == "/v1/image_generation"
    assert seen["body"] == {
        "model": "image-01",
        "prompt": "未来城市",
        "response_format": "base64",
        "n": 2,
        "prompt_optimizer": False,
        "aigc_watermark": True,
        "aspect_ratio": "16:9",
        "seed": 42,
    }
    assert result == [GeneratedMedia(data=_PNG, media_type="image/png", extension="png")]


@pytest.mark.asyncio
async def test_minimax_image_request_maps_subject_references() -> None:
    seen_body: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen_body.update(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "data": {"image_base64": [base64.b64encode(_PNG).decode()]},
                "base_resp": {"status_code": 0, "status_msg": "success"},
            },
        )

    config = _media_config(provider="minimax")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = MiniMaxMediaProvider(config, client=client)
        await provider.generate_image(
            ImageGenerationRequest(
                prompt="保留人物主体并改成油画风格",
                reference_images=("https://example.com/person.jpg",),
            )
        )

    assert seen_body["subject_reference"] == [{"type": "character", "image_file": "https://example.com/person.jpg"}]


@pytest.mark.asyncio
async def test_minimax_h3_max_rejects_unsupported_2k_resolution() -> None:
    config = _media_config(provider="minimax", video_model="MiniMax-H3-Max")
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(500))) as client:
        provider = MiniMaxMediaProvider(config, client=client)
        with pytest.raises(MediaGenerationError, match="supports only 480p or 768p"):
            await provider.submit_video(VideoGenerationRequest(prompt="x", duration=5, resolution="1080p"))


@pytest.mark.asyncio
async def test_minimax_h3_submit_and_poll_multimodal_video() -> None:
    seen_body: dict[str, Any] = {}
    queried = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal queried
        if request.url.host == "minimax-result.example":
            return httpx.Response(200, content=_MP4)
        if request.method == "POST":
            seen_body.update(json.loads(request.content))
            return httpx.Response(200, json={"task_id": "h3-task"})
        queried = True
        return httpx.Response(
            200,
            json={
                "task": {
                    "id": "h3-task",
                    "status": "succeeded",
                    "content": {"url": "https://minimax-result.example/video.mp4"},
                }
            },
        )

    config = _media_config(provider="minimax", video_poll_interval_seconds=0.001)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = MiniMaxMediaProvider(config, client=client)
        submission = await provider.submit_video(
            VideoGenerationRequest(
                prompt="镜头缓慢推进",
                first_frame="https://example.com/first.png",
                last_frame="data:image/png;base64,eA==",
                duration=8,
                aspect_ratio="16:9",
                resolution="1080p",
                watermark=True,
            )
        )
        assert submission.task == ProviderTask(task_id="h3-task", kind="video", model="MiniMax-H3")
        assert queried is False
        assert submission.task is not None
        update = await provider.poll(submission.task)
        assert update.status == "succeeded"
        assert update.artifacts[0].url == "https://minimax-result.example/video.mp4"
        assert queried is True
        queried = False

        result = await provider.generate_video(
            VideoGenerationRequest(
                prompt="镜头缓慢推进",
                first_frame="https://example.com/first.png",
                last_frame="data:image/png;base64,eA==",
                duration=8,
                aspect_ratio="16:9",
                resolution="1080p",
                watermark=True,
            )
        )

    assert queried is True
    assert seen_body == {
        "model": "MiniMax-H3",
        "content": [
            {"type": "text", "text": "镜头缓慢推进"},
            {
                "type": "image_url",
                "image_url": {"url": "https://example.com/first.png"},
                "role": "first_frame",
            },
            {
                "type": "image_url",
                "image_url": {"url": "data:image/png;base64,eA=="},
                "role": "last_frame",
            },
        ],
        "resolution": "2K",
        "duration": 8,
        "ratio": "adaptive",
        "aigc_watermark": True,
    }
    assert result == [GeneratedMedia(data=_MP4, media_type="video/mp4", extension="mp4")]


def test_agent_registers_media_tools_and_defers_them_by_default(tmp_path: Path) -> None:
    config = HarnessAgentConfig(
        workspace_dir=tmp_path,
        backend={"type": "filesystem", "root_dir": str(tmp_path), "virtual_mode": False},
        providers=[
            ProviderConfig(
                id="p",
                base_url="https://example.com/v1",
                api_key="test",
                models=[ModelConfig(id="text")],
            )
        ],
        default_model="p/text",
        media_generation=_media_config(),
        web_search_tools=False,
        memory_enabled=False,
        checkpointer=False,
    )
    captured: dict[str, Any] = {}

    def fake_create(**kwargs: Any) -> Any:
        captured.update(kwargs)
        return MagicMock()

    with (
        patch("langchain_openai.ChatOpenAI", return_value=MagicMock()),
        patch("deepagents.create_deep_agent", side_effect=fake_create),
    ):
        HarnessAgent(config)

    tool_names = {tool.name for tool in captured["tools"]}
    assert {"generate_image", "generate_video"} <= tool_names
    search = next(item for item in captured["middleware"] if type(item).__name__ == "ToolSearchMiddleware")
    assert search._deferred_tools >= {"generate_image", "generate_video"}


def test_agent_hides_media_tools_without_credentials_and_informs_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("ARK_API_KEY", raising=False)
    config = HarnessAgentConfig(
        workspace_dir=tmp_path,
        backend={"type": "filesystem", "root_dir": str(tmp_path), "virtual_mode": False},
        providers=[
            ProviderConfig(
                id="p",
                base_url="https://example.com/v1",
                api_key="test",
                models=[ModelConfig(id="text")],
            )
        ],
        default_model="p/text",
        media_generation=MediaGenerationConfig(),
        web_search_tools=False,
        memory_enabled=False,
        checkpointer=False,
    )
    captured: dict[str, Any] = {}

    def fake_create(**kwargs: Any) -> Any:
        captured.update(kwargs)
        return MagicMock()

    with (
        patch("langchain_openai.ChatOpenAI", return_value=MagicMock()),
        patch("deepagents.create_deep_agent", side_effect=fake_create),
    ):
        HarnessAgent(config)

    tool_names = {tool.name for tool in captured["tools"]}
    assert "generate_image" not in tool_names
    assert "generate_video" not in tool_names
    assert "credentials are missing" in captured["system_prompt"]
    assert "do not retry or claim success" in captured["system_prompt"]


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        (_media_config(video_enabled=False), {"generate_image"}),
        (_media_config(image_enabled=False), {"generate_video"}),
    ],
)
def test_agent_registers_only_enabled_media_tools(
    tmp_path: Path,
    config: MediaGenerationConfig,
    expected: set[str],
) -> None:
    harness_config = HarnessAgentConfig(
        workspace_dir=tmp_path,
        backend={"type": "filesystem", "root_dir": str(tmp_path), "virtual_mode": False},
        providers=[
            ProviderConfig(
                id="p",
                base_url="https://example.com/v1",
                api_key="test",
                models=[ModelConfig(id="text")],
            )
        ],
        default_model="p/text",
        media_generation=config,
        web_search_tools=False,
        memory_enabled=False,
        checkpointer=False,
    )
    captured: dict[str, Any] = {}

    def fake_create(**kwargs: Any) -> Any:
        captured.update(kwargs)
        return MagicMock()

    with (
        patch("langchain_openai.ChatOpenAI", return_value=MagicMock()),
        patch("deepagents.create_deep_agent", side_effect=fake_create),
    ):
        HarnessAgent(harness_config)

    media_names = {tool.name for tool in captured["tools"]} & {"generate_image", "generate_video"}
    assert media_names == expected
    search = next(item for item in captured["middleware"] if type(item).__name__ == "ToolSearchMiddleware")
    assert search._deferred_tools & {"generate_image", "generate_video"} == expected


@pytest.mark.asyncio
async def test_tokenhub_hy_image_v35_sync_request_and_download() -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "cos.example":
            seen["download_auth"] = request.headers.get("Authorization")
            return httpx.Response(200, content=_PNG)
        seen["path"] = request.url.path
        seen["auth"] = request.headers.get("Authorization")
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "id": "req-img",
                "object": "image.chat.completion.chunk",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "type": "image",
                            "image": {"url": "https://cos.example/main.png", "width": 1024, "height": 1024},
                        },
                        "finish_reason": None,
                    }
                ],
            },
        )

    config = _media_config(provider="tencent-tokenhub")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = TencentTokenHubMediaProvider(config, client=client)
        result = await provider.generate_image(
            ImageGenerationRequest(
                prompt="画一只橘猫",
                reference_images=("data:image/jpg;base64,eA==",),
                size="1024X1024",
                seed=7,
            )
        )

    assert seen["path"] == "/v1/wand/hunyuan-image/v35-generation"
    assert seen["auth"] == "Bearer ark-test-key"
    assert seen["download_auth"] is None
    assert seen["body"] == {
        "model": "hy-image-v3.5-preview",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "画一只橘猫"},
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,eA=="}},
                ],
            }
        ],
        "size": "1024x1024",
        "seed": 7,
    }
    assert result == [GeneratedMedia(data=_PNG, media_type="image/png", extension="png")]


@pytest.mark.asyncio
async def test_tokenhub_hy_image_v3_and_error_envelope() -> None:
    seen_body: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "cos.example":
            return httpx.Response(200, content=_PNG)
        seen_body.update(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "v3-1",
                "data": [{"url": "https://cos.example/v3.png"}],
            },
        )

    config = _media_config(provider="tencent-tokenhub", image_model="hy-image-v3")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = TencentTokenHubMediaProvider(config, client=client)
        result = await provider.generate_image(
            ImageGenerationRequest(prompt="一只小猫", reference_images=("https://example.com/a.png",))
        )

    assert seen_body == {
        "model": "hy-image-v3",
        "prompt": "一只小猫",
        "images": ["https://example.com/a.png"],
    }
    assert result == [GeneratedMedia(data=_PNG, media_type="image/png", extension="png")]

    def fail_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            451,
            json={
                "error": {
                    "code": "451001",
                    "message": "content filter triggered",
                    "type": "gateway_error",
                }
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(fail_handler)) as client:
        provider = TencentTokenHubMediaProvider(config, client=client)
        with pytest.raises(MediaGenerationError) as exc_info:
            await provider.generate_image(ImageGenerationRequest(prompt="blocked"))
    assert exc_info.value.code == "content_rejected"
    assert exc_info.value.category == "safety"


@pytest.mark.asyncio
async def test_tokenhub_hy_video_submit_and_poll_image_to_video() -> None:
    seen_bodies: list[dict[str, Any]] = []
    polls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal polls
        if request.url.host == "cos.example":
            return httpx.Response(200, content=_MP4)
        if request.method == "POST":
            seen_bodies.append(json.loads(request.content))
            return httpx.Response(200, json={"task_id": "vid-1", "created": 1700000000})
        polls += 1
        if polls == 1:
            return httpx.Response(200, json={"task_id": "vid-1", "status": "running"})
        return httpx.Response(
            200,
            json={
                "task_id": "vid-1",
                "status": "succeeded",
                "videos": [{"url": "https://cos.example/out.mp4"}],
            },
        )

    config = _media_config(provider="tencent-tokenhub", video_poll_interval_seconds=0.001)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = TencentTokenHubMediaProvider(config, client=client)
        result = await provider.generate_video(
            VideoGenerationRequest(
                prompt="微风吹拂",
                first_frame="data:image/jpg;base64,eA==",
                resolution="480p",
                aspect_ratio="16:9",
            )
        )

    assert seen_bodies == [
        {
            "model": "hy-video-v1.5",
            "prompt": "微风吹拂",
            "duration": 5,
            "resolution": "720p",
            "image": "data:image/jpeg;base64,eA==",
        }
    ]
    assert result == [GeneratedMedia(data=_MP4, media_type="video/mp4", extension="mp4")]


@pytest.mark.asyncio
async def test_tokenhub_hy3d_v36_image_to_3d_strips_data_url_and_downloads_artifacts(tmp_path: Path) -> None:
    seen_submit: dict[str, Any] = {}
    seen_query: dict[str, Any] = {}
    polls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal polls
        if request.url.host == "cos.example":
            if request.url.path.endswith(".glb"):
                return httpx.Response(200, content=_GLB)
            if request.url.path.endswith(".zip"):
                return httpx.Response(200, content=_ZIP)
            return httpx.Response(200, content=_PNG)
        if request.url.path.endswith("/api/3d/submit"):
            seen_submit.update(json.loads(request.content))
            return httpx.Response(200, json={"id": "3d-job-1", "status": "queued"})
        if request.url.path.endswith("/api/3d/query"):
            seen_query.update(json.loads(request.content))
            polls += 1
            if polls == 1:
                return httpx.Response(200, json={"status": "in_progress"})
            return httpx.Response(
                200,
                json={
                    "status": "completed",
                    "data": [
                        {
                            "type": "obj",
                            "url": "https://cos.example/model.zip?sign=1",
                            "preview_image_url": "https://cos.example/preview.png",
                        },
                        {
                            "type": "glb",
                            "url": "https://cos.example/model.glb?sign=2",
                            "preview_image_url": "https://cos.example/preview.png",
                        },
                    ],
                },
            )
        raise AssertionError(f"unexpected request: {request.url}")

    workspace = _workspace(tmp_path)
    workspace.upload_bytes("refs/cat.png", _PNG)
    config = MediaGenerationConfig(
        providers=[
            MediaProviderConfig(
                id="tokenhub-main",
                provider="tencent-tokenhub",
                api_key="th-secret",
                three_d_enabled=True,
                three_d_model="hy-3d-3.6",
                video_poll_interval_seconds=0.001,
            )
        ],
        default_three_d_provider="tokenhub-main",
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = TencentTokenHubMediaProvider(config.configured_providers()[0], client=client)
        manager = MediaManager(workspace, output_dir="generated")
        manager.add_provider(
            "tokenhub-main",
            provider,
            image_enabled=True,
            video_enabled=True,
            three_d_enabled=True,
        )
        _, _, three_d_tool = build_media_generation_tools(workspace, config, manager=manager)
        result = await three_d_tool.ainvoke(
            {
                "image": "refs/cat.png",
                "enable_pbr": True,
                "tex_res": "4k",
                "face_count": 500000,
            }
        )

    assert seen_submit == {
        "model": "hy-3d-3.6",
        "image_base64": base64.b64encode(_PNG).decode("ascii"),
        "generate_type": "Normal",
        "enable_pbr": True,
        "tex_res": "4k",
        "face_count": 500000,
    }
    assert seen_query == {"model": "hy-3d-3.6", "id": "3d-job-1"}
    assert result["type"] == "3d_gen_tool_result"
    assert result["tool"] == "generate_3d"
    assert len(result["models"]) == 2
    assert len(result["previews"]) == 1
    assert result["models"][0]["path"].startswith("generated/3d/3d-")
    assert result["models"][0]["path"].endswith(".zip")
    assert result["models"][1]["path"].endswith(".glb")
    assert result["previews"][0]["path"].startswith("generated/3d/3d-preview-")
    assert result["previews"][0]["path"].endswith(".png")
    assert Path(result["models"][1]["localPath"]).read_bytes() == _GLB


@pytest.mark.asyncio
async def test_tokenhub_hy3d_v36_text_only_guides_model_to_generate_image_first(tmp_path: Path) -> None:
    config = MediaGenerationConfig(
        provider="tencent-tokenhub",
        api_key="th-secret",
        three_d_enabled=True,
        three_d_model="hy-3d-3.6",
    )
    three_d_tool = next(
        t for t in build_media_generation_tools(_workspace(tmp_path), config) if t.name == "generate_3d"
    )

    result = await three_d_tool.ainvoke(
        {
            "name": "generate_3d",
            "args": {"prompt": "一只陶瓷小猫"},
            "id": "3d-text-1",
            "type": "tool_call",
        }
    )

    assert isinstance(result, ToolMessage)
    assert result.status == "error"
    payload = json.loads(result.text)
    assert payload["type"] == "3d_gen_tool_result"
    assert payload["error"]["code"] == "unsupported_input"
    assert "generate_image" in payload["remediation"]["model_instruction"]


@pytest.mark.asyncio
async def test_tokenhub_hy3d_v31_and_express_support_text_to_3d() -> None:
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"id": "3d-txt-1", "status": "queued"})

    for model, generate_type in (("hy-3d-3.1", "Normal"), ("hy-3d-express", "Geometry")):
        cfg = _media_config(provider="tencent-tokenhub", three_d_enabled=True, three_d_model=model)
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            provider = TencentTokenHubMediaProvider(cfg, client=client)
            sub = await provider.submit_3d(
                ThreeDGenerationRequest(prompt="一只赛博朋克机械猫", generate_type=generate_type, enable_pbr=True)
            )
            assert sub.task == ProviderTask(task_id="3d-txt-1", kind="3d", model=model, metadata={"family": "hy"})

    assert bodies[0] == {
        "model": "hy-3d-3.1",
        "prompt": "一只赛博朋克机械猫",
        "generate_type": "Normal",
        "enable_pbr": True,
    }
    assert bodies[1] == {
        "model": "hy-3d-express",
        "prompt": "一只赛博朋克机械猫",
        "enable_geometry": True,
    }


def test_tokenhub_auth_1002_error_maps_to_credential_invalid() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401,
            json={"error": {"code": "1002", "message": "Authorization is invalid"}},
        )

    async def _run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            provider = TencentTokenHubMediaProvider(_media_config(provider="tencent-tokenhub"), client=client)
            with pytest.raises(MediaGenerationError) as exc_info:
                await provider.submit_video(VideoGenerationRequest(prompt="x"))
            assert exc_info.value.code == "credential_invalid"

    import asyncio

    asyncio.run(_run())


def test_agent_registers_and_defers_generate_3d_when_enabled(tmp_path: Path) -> None:
    config = HarnessAgentConfig(
        workspace_dir=tmp_path,
        backend={"type": "filesystem", "root_dir": str(tmp_path), "virtual_mode": False},
        providers=[
            ProviderConfig(
                id="p",
                base_url="https://example.com/v1",
                api_key="test",
                models=[ModelConfig(id="text")],
            )
        ],
        default_model="p/text",
        media_generation=MediaGenerationConfig(
            provider="tencent-tokenhub",
            api_key="th-test",
            three_d_enabled=True,
        ),
        web_search_tools=False,
        memory_enabled=False,
        checkpointer=False,
    )
    captured: dict[str, Any] = {}

    def fake_create(**kwargs: Any) -> Any:
        captured.update(kwargs)
        return MagicMock()

    with (
        patch("langchain_openai.ChatOpenAI", return_value=MagicMock()),
        patch("deepagents.create_deep_agent", side_effect=fake_create),
    ):
        HarnessAgent(config)

    tool_names = {tool.name for tool in captured["tools"]}
    assert {"generate_image", "generate_video", "generate_3d"} <= tool_names
    search = next(item for item in captured["middleware"] if type(item).__name__ == "ToolSearchMiddleware")
    assert {"generate_image", "generate_video", "generate_3d"} <= search._deferred_tools


@pytest.mark.asyncio
async def test_tokenhub_expanded_image_families_wand_vidu_seedream_kling_hidream_minimax() -> None:
    seen_paths: list[str] = []
    responses: dict[str, dict[str, Any]] = {
        "/v1/wand/vega-images/generations": {"task_id": "w-img-1", "status": "queued"},
        "/v1/wand/vega-images/tasks/w-img-1": {"status": "completed", "data": [{"url": "https://cos.example/w.png"}]},
        "/v1/wand/vidu-image/generation": {"task_id": "v-img-1", "state": "created"},
        "/v1/wand/vidu-image/tasks/v-img-1": {
            "state": "success",
            "creations": [{"url": "https://cos.example/v.png"}],
        },
        "/v1/wand/si-image/generation": {"data": [{"url": "https://cos.example/s.png"}]},
        "/v1/wand/kling/image-generation": {"code": 0, "data": {"id": "k-img-1"}},
        "/v1/wand/kling-image/tasks/k-img-1": {
            "code": 0,
            "data": [
                {
                    "id": "k-img-1",
                    "status": "succeeded",
                    "outputs": [{"url": "https://cos.example/k.png"}],
                }
            ],
        },
        "/v1/wand/hidream-image/images/edits": {"data": [{"url": "https://cos.example/hm.png"}]},
        "/v1/wand/minimax-image/generation": {"data": [{"url": "https://cos.example/hm.png"}]},
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "cos.example":
            return httpx.Response(200, content=_PNG)
        seen_paths.append(f"{request.method} {request.url.path}")
        payload = responses.get(request.url.path)
        if payload is None:
            raise AssertionError(f"unexpected request: {request.method} {request.url}")
        return httpx.Response(200, json=payload)

    cases = [
        ("wand-vega-image-1.5-pro", ImageGenerationRequest(prompt="cat")),
        ("vidu-image-q2", ImageGenerationRequest(prompt="cat")),
        ("seedream-image-v5.5", ImageGenerationRequest(prompt="cat")),
        ("kling-image-v4", ImageGenerationRequest(prompt="cat")),
        (
            "hidream-image-o1-1.5-edit",
            ImageGenerationRequest(prompt="edit", reference_images=("https://example.com/a.png",)),
        ),
        ("minimax-image-h3", ImageGenerationRequest(prompt="cat")),
    ]
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        for model, req in cases:
            cfg = _media_config(
                provider="tencent-tokenhub",
                image_model=model,
                video_poll_interval_seconds=0.001,
            )
            provider = TencentTokenHubMediaProvider(cfg, client=client)
            result = await provider.generate_image(req)
            assert result == [GeneratedMedia(data=_PNG, media_type="image/png", extension="png")]

    assert "POST /v1/wand/vega-images/generations" in seen_paths
    assert "GET /v1/wand/vega-images/tasks/w-img-1" in seen_paths
    assert "POST /v1/wand/vidu-image/generation" in seen_paths
    assert "GET /v1/wand/vidu-image/tasks/v-img-1" in seen_paths
    assert "POST /v1/wand/si-image/generation" in seen_paths
    assert "POST /v1/wand/kling/image-generation" in seen_paths
    assert "GET /v1/wand/kling-image/tasks/k-img-1" in seen_paths
    assert "POST /v1/wand/hidream-image/images/edits" in seen_paths
    assert "POST /v1/wand/minimax-image/generation" in seen_paths


@pytest.mark.asyncio
async def test_tokenhub_expanded_video_families_wand_kling_vidu_pixverse_minimax_yt() -> None:
    seen_paths: list[str] = []
    responses: dict[str, dict[str, Any]] = {
        "/v1/wand/vega-videos/tasks": {"id": "wv-1", "status": "queued"},
        "/v1/wand/vega-videos/tasks/wv-1": {
            "status": "succeeded",
            "content": {"video_url": "https://cos.example/v.mp4"},
        },
        "/v1/wand/kling/text-to-video": {"code": 0, "data": {"id": "kv-1"}},
        "/v1/wand/kling/tasks/kv-1": {
            "code": 0,
            "data": [
                {
                    "id": "kv-1",
                    "status": "succeeded",
                    "outputs": [{"url": "https://cos.example/k.mp4"}],
                }
            ],
        },
        "/v1/wand/vidu/text-to-video": {"task_id": "vv-1", "state": "created"},
        "/v1/wand/vidu/tasks/vv-1": {"state": "success", "creations": [{"url": "https://cos.example/vi.mp4"}]},
        "/v1/wand/pixverse/text-to-video": {"ErrCode": 0, "Resp": {"video_id": 12345}},
        "/v1/wand/pixverse/tasks/12345": {"ErrCode": 0, "Resp": {"status": 1, "url": "https://cos.example/p.mp4"}},
        "/v1/wand/minimax-video-v2/generation": {"task_id": "mmv2-1"},
        "/v1/wand/minimax-video-v2/tasks/mmv2-1": {
            "task": {"id": "mmv2-1", "status": "succeeded", "content": {"url": "https://cos.example/m2.mp4"}}
        },
        "/v1/api/video/submit": {"id": "yt-1", "status": "queued"},
        "/v1/api/video/query": {"status": "completed", "data": {"url": "https://cos.example/yt.mp4"}},
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "cos.example":
            return httpx.Response(200, content=_MP4)
        seen_paths.append(f"{request.method} {request.url.path}")
        payload = responses.get(request.url.path)
        if payload is None:
            raise AssertionError(f"unexpected request: {request.method} {request.url}")
        return httpx.Response(200, json=payload)

    cases = [
        ("wand-vega-video-1.0-lite", VideoGenerationRequest(prompt="waves")),
        ("kling-video-v4", VideoGenerationRequest(prompt="waves")),
        ("vidu-video-q3-pro", VideoGenerationRequest(prompt="waves")),
        ("pixverse-video-v6.0", VideoGenerationRequest(prompt="waves")),
        ("minimax-video-h3", VideoGenerationRequest(prompt="waves")),
        ("yt-video-2.0", VideoGenerationRequest(prompt="waves", first_frame="https://example.com/a.png")),
    ]
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        for model, req in cases:
            cfg = _media_config(
                provider="tencent-tokenhub",
                video_model=model,
                video_poll_interval_seconds=0.001,
            )
            provider = TencentTokenHubMediaProvider(cfg, client=client)
            result = await provider.generate_video(req)
            assert result == [GeneratedMedia(data=_MP4, media_type="video/mp4", extension="mp4")]

    assert "POST /v1/wand/pixverse/text-to-video" in seen_paths
    assert "GET /v1/wand/pixverse/tasks/12345" in seen_paths
    assert "POST /v1/api/video/submit" in seen_paths
    assert "POST /v1/api/video/query" in seen_paths


@pytest.mark.asyncio
async def test_tokenhub_expanded_3d_families_tripo_hi3d_rodin() -> None:
    submits: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "cos.example":
            if request.url.path.endswith(".glb"):
                return httpx.Response(200, content=_GLB)
            return httpx.Response(200, content=_PNG)
        body = json.loads(request.content)
        if request.url.path.endswith("/api/3d/submit"):
            submits.append(body)
            return httpx.Response(200, json={"id": f"job-{body['model']}", "status": "queued"})
        if request.url.path.endswith("/api/3d/query"):
            model = body["model"]
            if model.startswith("tripo-"):
                return httpx.Response(
                    200,
                    json={
                        "status": "completed",
                        "output": {
                            "model_url": "https://cos.example/tripo.glb",
                            "rendered_image_url": "https://cos.example/tripo.png",
                        },
                    },
                )
            if model.startswith("hi3d-"):
                return httpx.Response(
                    200,
                    json={
                        "status": "completed",
                        "data": {
                            "url": "https://cos.example/hi3d.glb",
                            "cover_url": "https://cos.example/hi3d.png",
                        },
                    },
                )
            return httpx.Response(
                200,
                json={
                    "status": "completed",
                    "data": [
                        {"name": "model.glb", "url": "https://cos.example/rodin.glb"},
                        {"name": "preview.png", "url": "https://cos.example/rodin.png"},
                    ],
                },
            )
        raise AssertionError(f"unexpected request: {request.url}")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        for model, req in (
            ("tripo-3d-3.1", ThreeDGenerationRequest(prompt="a clay robot", enable_pbr=True)),
            ("hi3d-3.0", ThreeDGenerationRequest(image="https://example.com/cat.png")),
            ("rodin-gen-3d-2.5", ThreeDGenerationRequest(prompt="a wooden chair")),
        ):
            cfg = _media_config(
                provider="tencent-tokenhub",
                three_d_enabled=True,
                three_d_model=model,
                video_poll_interval_seconds=0.001,
            )
            provider = TencentTokenHubMediaProvider(cfg, client=client)
            items = await provider.generate_3d(req)
            assert any(item.role == "primary" and item.data == _GLB for item in items)
            assert any(item.role == "preview" and item.data == _PNG for item in items)

    assert submits[0]["model"] == "tripo-3d-3.1"
    assert submits[0]["pbr"] is True
    assert submits[1] == {
        "model": "hi3d-3.0",
        "image_url": "https://example.com/cat.png",
        "request_type": 3,
        "format": 2,
        "pbr": 0,
    }
    assert submits[2]["model"] == "rodin-gen-3d-2.5"
    assert submits[2]["tier"] == "Gen-2.5-Medium"


@pytest.mark.asyncio
async def test_tokenhub_hy_image_size_aliases_and_hy3d_result_format_rules() -> None:
    seen_img_bodies: list[dict[str, Any]] = []
    seen_3d_bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "cos.example":
            return httpx.Response(200, content=_PNG)
        body = json.loads(request.content)
        if request.url.path.endswith("/v35-generation"):
            seen_img_bodies.append(body)
            return httpx.Response(
                200,
                json={"choices": [{"delta": {"type": "image", "image": {"url": "https://cos.example/a.png"}}}]},
            )
        seen_3d_bodies.append(body)
        return httpx.Response(200, json={"id": "job-1", "status": "queued"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        img_provider = TencentTokenHubMediaProvider(_media_config(provider="tencent-tokenhub"), client=client)
        await img_provider.submit_image(ImageGenerationRequest(prompt="cat", size="4K"))
        await img_provider.submit_image(ImageGenerationRequest(prompt="cat", size="16:9"))

        d3_provider = TencentTokenHubMediaProvider(
            _media_config(provider="tencent-tokenhub", three_d_enabled=True, three_d_model="hy-3d-3.6"),
            client=client,
        )
        await d3_provider.submit_3d(ThreeDGenerationRequest(image="https://example.com/in.png", result_format="glb"))
        await d3_provider.submit_3d(ThreeDGenerationRequest(image="https://example.com/in.png", result_format="fbx"))

    assert seen_img_bodies[0]["size"] == "4096x4096"
    assert seen_img_bodies[1]["size"] == "2048x1152"
    assert "result_format" not in seen_3d_bodies[0]
    assert seen_3d_bodies[1]["result_format"] == "fbx"
