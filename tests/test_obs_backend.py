"""Offline tests for the Huawei OBS client construction."""

from __future__ import annotations

import socket
import sys
import types

import pytest

from octop_harness.backends.obs_backend import ObsBackend, ObsConfig


class _RecordingObsClient:
    def __init__(self, **kwargs: object) -> None:
        self.kwargs = kwargs


def _config(**overrides: object) -> ObsConfig:
    base: dict[str, object] = {
        "bucket": "bucket",
        "endpoint": "obs.cn-north-4.myhuaweicloud.com",
        "access_key_id": "ak",
        "secret_access_key": "sk",
    }
    base.update(overrides)
    return ObsConfig(**base)  # type: ignore[arg-type]


@pytest.fixture
def recording_obs(monkeypatch: pytest.MonkeyPatch) -> None:
    module = types.ModuleType("obs")
    module.ObsClient = _RecordingObsClient  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "obs", module)


def test_build_client_passes_scalar_socket_timeout(recording_obs: None) -> None:
    del recording_obs
    backend = ObsBackend(_config(connect_timeout=30, socket_timeout=45))
    timeout = backend._client.kwargs["timeout"]  # type: ignore[attr-defined]
    assert timeout == 45
    # http.client applies this value via socket.settimeout. A tuple raises
    # TypeError: 'tuple' object cannot be interpreted as an integer.
    sock = socket.socket()
    try:
        sock.settimeout(timeout)
        assert sock.gettimeout() == 45
    finally:
        sock.close()


def test_build_client_default_timeout_is_socket_timeout(recording_obs: None) -> None:
    del recording_obs
    backend = ObsBackend(_config())
    assert backend._client.kwargs["timeout"] == 60  # type: ignore[attr-defined]


def test_obs_bounded_range_read_and_metadata_stat() -> None:
    from types import SimpleNamespace

    class _FakeObsClient:
        def __init__(self) -> None:
            self.objects: dict[str, bytes] = {
                "empty.txt": b"",
                "big.txt": ("hello世界" * 20_000).encode("utf-8"),
                "big.bin": b"\xff\xfe\x00" * 20_000,
            }
            self.ranges: list[str] = []

        def getObject(self, **kwargs: object) -> object:  # noqa: N802
            key = str(kwargs["objectKey"])
            headers = kwargs.get("headers")
            rng = getattr(headers, "range", None)
            assert isinstance(rng, str), "bounded read must send GetObjectHeader.range"
            self.ranges.append(rng)
            if key not in self.objects:
                return SimpleNamespace(status=404, body=None, header=[])
            raw = self.objects[key]
            start_s, end_s = rng.split("-", 1)
            start, end = int(start_s), int(end_s)
            if len(raw) == 0 or start >= len(raw):
                return SimpleNamespace(status=416, body=None, header=[])
            chunk = raw[start : end + 1]
            return SimpleNamespace(
                status=206,
                body=SimpleNamespace(buffer=chunk),
                header=[("content-range", f"bytes {start}-{start + len(chunk) - 1}/{len(raw)}")],
            )

        def getObjectMetadata(self, **kwargs: object) -> object:  # noqa: N802
            key = str(kwargs["objectKey"])
            if key not in self.objects:
                return SimpleNamespace(status=404, body=None)
            return SimpleNamespace(status=200, body=SimpleNamespace(contentLength=len(self.objects[key])))

        def listObjects(self, **kwargs: object) -> object:  # noqa: N802
            prefix = str(kwargs.get("prefix") or "")
            contents = [SimpleNamespace(key=k) for k in self.objects if k.startswith(prefix)]
            return SimpleNamespace(status=200, body=SimpleNamespace(contents=contents))

    client = _FakeObsClient()
    backend = ObsBackend(_config(), client=client)  # type: ignore[arg-type]

    assert backend.read_text_bounded("/empty.txt") == ""
    assert backend.read_text_bounded("/big.txt", limit=7) == "hello世界"
    assert backend.read_text_bounded("/big.bin", limit=50) is None
    assert client.ranges

    st = backend.stat_file("/big.txt")
    assert st == {"size": len(client.objects["big.txt"]), "is_dir": False}
    assert backend.stat_file("/missing.txt") is None
