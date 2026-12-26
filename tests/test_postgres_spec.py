"""Tests for postgres spec normalization and factory."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pytest

from octop_harness.backends.postgres import postgres_config_kwargs


def test_postgres_config_kwargs_maps_uri() -> None:
    out = postgres_config_kwargs(
        {
            "connection_string": "postgresql://octop_app:p%40ss@127.0.0.1:5433/mydb?sslmode=require",
            "schema": "agent",
            "previewable": False,
        }
    )
    assert out["host"] == "127.0.0.1"
    assert out["port"] == 5433
    assert out["database"] == "mydb"
    assert out["user"] == "octop_app"
    assert out["password"] == "p@ss"
    assert out["sslmode"] == "require"
    assert out["schema"] == "agent"
    assert "connection_string" not in out
    assert "previewable" not in out


def test_postgres_config_kwargs_explicit_fields_win() -> None:
    out = postgres_config_kwargs(
        {
            "dsn": "postgresql://from-uri:pw@example:5432/uri-db",
            "host": "127.0.0.1",
            "database": "named",
        }
    )
    assert out["host"] == "127.0.0.1"
    assert out["database"] == "named"
    assert out["user"] == "from-uri"


def test_postgres_config_kwargs_drops_unknown_with_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING):
        out = postgres_config_kwargs({"host": "localhost", "previewable": True})
    assert out == {"host": "localhost"}
    assert any("previewable" in rec.message for rec in caplog.records)


def test_postgres_config_kwargs_invalid_uri_hides_secret() -> None:
    with pytest.raises(ValueError, match="invalid postgres connection_string") as exc_info:
        postgres_config_kwargs({"connection_string": "not-a-postgres-uri://x:secret@h/db"})
    assert "secret" not in str(exc_info.value)
    assert exc_info.value.__cause__ is None


def test_resolve_postgres_from_uri() -> None:
    pytest.importorskip("psycopg")
    from octop_harness.backends import resolve_backend
    from octop_harness.backends.postgres import PostgresBackend

    backend = resolve_backend(
        {
            "type": "postgres",
            "connection_string": "postgresql://octop_app:p%40ss@127.0.0.1/mydb",
            "connection_timeout": 1,
            "previewable": True,
        }
    )
    assert isinstance(backend, PostgresBackend)
    assert backend._config.host == "127.0.0.1"
    assert backend._config.user == "octop_app"
    assert backend._config.password == "p@ss"
    assert backend._config.database == "mydb"


def test_postgres_config_kwargs_fits_dataclass() -> None:
    from octop_harness.backends.postgres import PostgresConfig

    fitted = postgres_config_kwargs(
        {
            "connection_string": "postgresql://u:p@127.0.0.1:5432/db",
            "min_pool_size": 1,
            "previewable": True,
        },
        field_names={f.name for f in PostgresConfig.__dataclass_fields__.values()} - {"extra"},
    )
    assert set(fitted) <= set(PostgresConfig.__dataclass_fields__)
    PostgresConfig(**fitted)


class TestPostgresStatAndBoundedRead:
    """Offline tests for PostgresBackend true byte-size stat, ls, and SQL bounded read."""

    @staticmethod
    def _make_backend(rows: dict[str, tuple[object, object]]) -> Any:
        import base64
        from contextlib import contextmanager

        from octop_harness.backends.postgres import PostgresBackend, PostgresConfig, _content_byte_size

        backend = PostgresBackend.__new__(PostgresBackend)
        backend._config = PostgresConfig(host="127.0.0.1")
        backend._ready = True
        backend._qualified = "public.files"

        class _Cursor:
            def __init__(self, one: Any = None, many: list[Any] | None = None) -> None:
                self._one = one
                self._many = many if many is not None else []

            def fetchone(self) -> Any:
                return self._one

            def fetchall(self) -> list[Any]:
                return list(self._many)

        class _Conn:
            def __init__(self) -> None:
                self.queries: list[tuple[str, tuple[Any, ...]]] = []

            def _exec_stat(self, key: str) -> _Cursor:
                if key not in rows:
                    return _Cursor(one=None)
                content, mtime = rows[key]
                has_content = isinstance(content, str) or (isinstance(content, dict) and "content" in content)
                return _Cursor(one=(_content_byte_size(content), mtime, has_content))

            def _exec_read_text(self, char_limit: int, key: str) -> _Cursor:
                if key not in rows:
                    return _Cursor(one=None)
                content, _mtime = rows[key]
                result: str | None = None
                if isinstance(content, str):
                    result = content[:char_limit]
                elif (
                    isinstance(content, dict)
                    and "content" in content
                    and str(content.get("encoding") or "utf-8").lower() != "base64"
                ):
                    body = content.get("content")
                    if isinstance(body, str):
                        result = body[:char_limit]
                    elif isinstance(body, list):
                        result = "\n".join(str(x) for x in body)[:char_limit]
                return _Cursor(one=(result,))

            def _exec_read_bytes(self, start_1based: int, count: int, key: str) -> _Cursor:
                if key not in rows:
                    return _Cursor(one=None)
                content, _mtime = rows[key]
                raw: bytes | None = None
                if isinstance(content, str):
                    raw = content.encode()
                elif isinstance(content, dict) and "content" in content:
                    body = content.get("content")
                    if str(content.get("encoding") or "utf-8").lower() == "base64" and isinstance(body, str):
                        raw = base64.standard_b64decode(body)
                    elif isinstance(body, str):
                        raw = body.encode()
                    elif isinstance(body, list):
                        raw = "\n".join(str(x) for x in body).encode()
                return _Cursor(one=(None if raw is None else raw[start_1based - 1 : start_1based - 1 + count],))

            def execute(self, sql: str, params: tuple[Any, ...] = ()) -> _Cursor:
                self.queries.append((sql, params))
                norm = " ".join(sql.split())
                if "AS byte_size" in norm:
                    return self._exec_stat(str(params[0]))
                if "SELECT 1 FROM" in norm and "LIKE %s LIMIT 1" in norm:
                    prefix = str(params[0]).rstrip("%")
                    return _Cursor(one=(1,) if any(k.startswith(prefix) for k in rows) else None)
                if "left(content->>'content', %s)" in norm:
                    return self._exec_read_text(int(params[0]), str(params[3]))
                if "substring(" in norm:
                    return self._exec_read_bytes(int(params[0]), int(params[1]), str(params[-1]))
                if "SELECT path, content, modified_at" in norm:
                    prefix = str(params[0]).rstrip("%")
                    matched = [
                        (k, v[0], v[1])
                        for k, v in sorted(rows.items())
                        if k.startswith(prefix) and "/" not in k[len(prefix) :]
                    ]
                    return _Cursor(many=matched)
                if "SELECT DISTINCT split_part" in norm:
                    return _Cursor(many=[])
                raise AssertionError(f"Unexpected SQL in test: {norm}")

        conn = _Conn()

        @contextmanager
        def _connect() -> Any:
            yield conn

        backend._connect = _connect  # type: ignore[method-assign]
        return backend, conn

    def test_content_byte_size_computes_true_bytes(self) -> None:
        import base64

        from octop_harness.backends.postgres import _content_byte_size

        # UTF-8 string
        assert _content_byte_size({"content": "hello 世界", "encoding": "utf-8"}) == 12
        assert _content_byte_size({"content": "", "encoding": "utf-8"}) == 0
        # Base64 binary: 5 raw bytes -> 8 base64 chars; must report 5, NOT 8.
        b64 = base64.standard_b64encode(b"\x00\x01\x02\x03\x04").decode("ascii")
        assert len(b64) == 8
        assert _content_byte_size({"content": b64, "encoding": "base64"}) == 5
        # Legacy line array: must report joined UTF-8 byte size (11), NOT line count (2).
        assert _content_byte_size({"content": ["hello", "world"], "encoding": "utf-8"}) == 11
        assert _content_byte_size({"content": [], "encoding": "utf-8"}) == 0
        # Malformed / corrupt base64 or unrecognized shape -> None (never distorted).
        assert _content_byte_size({"content": "not-valid!", "encoding": "base64"}) is None
        assert _content_byte_size({"content": 12345, "encoding": "utf-8"}) is None
        assert _content_byte_size({}) is None

    def test_workspace_stat_and_read_text_on_postgres(self, tmp_path: Path) -> None:
        import base64

        from octop_harness.backends.workspace import BackendWorkspace, remote_workspace_virtual_root

        ws_dir = tmp_path / "pg_agent"
        ws_dir.mkdir()
        virt = remote_workspace_virtual_root(ws_dir).lstrip("/")

        raw_bin = b"\x89PNG\r\n\x1a\n" + b"\x00" * 100
        b64_bin = base64.standard_b64encode(raw_bin).decode("ascii")
        assert len(b64_bin) > len(raw_bin)

        rows: dict[str, tuple[object, object]] = {
            f"{virt}/utf8.txt": ({"content": "hello 世界", "encoding": "utf-8"}, 1700000000.0),
            f"{virt}/empty.txt": ({"content": "", "encoding": "utf-8"}, 1700000000.0),
            f"{virt}/legacy.txt": ({"content": ["first line", "second line"], "encoding": "utf-8"}, 1700000000.0),
            f"{virt}/image.png": ({"content": b64_bin, "encoding": "base64"}, 1700000000.0),
            f"{virt}/corrupt.bin": ({"content": "abc", "encoding": "base64"}, 1700000000.0),
            f"{virt}/dir/": ({}, 1700000000.0),
        }
        backend, _conn = self._make_backend(rows)

        # Prevent accidental fallback to full read() or _get_file_data().
        def _forbid(*_args: Any, **_kwargs: Any) -> Any:
            raise AssertionError("must not call _get_file_data / read")

        backend._get_file_data = _forbid  # type: ignore[method-assign]
        ws = BackendWorkspace(backend, ws_dir)

        # stat(): exact true byte size for UTF-8, legacy line array, and base64 binary.
        st_utf8 = ws.stat("utf8.txt")
        assert st_utf8 is not None
        assert st_utf8.size == len("hello 世界".encode())
        assert st_utf8.is_dir is False

        st_legacy = ws.stat("legacy.txt")
        assert st_legacy is not None
        assert st_legacy.size == len(b"first line\nsecond line")
        assert st_legacy.size != 2  # never line count

        st_bin = ws.stat("image.png")
        assert st_bin is not None
        assert st_bin.size == len(raw_bin)
        assert st_bin.size != len(b64_bin)  # never base64 length

        # Unreliable/corrupt row returns size=None (never a distorted number).
        st_corrupt = ws.stat("corrupt.bin")
        assert st_corrupt is not None
        assert st_corrupt.size is None

        st_dir = ws.stat("dir")
        assert st_dir is not None
        assert st_dir.is_dir is True
        assert st_dir.size == 0

        assert ws.stat("missing.txt") is None

        # read_text(): bounded SQL slice, empty returns "", binary returns None.
        assert ws.read_text("utf8.txt", limit=7) == "hello 世"
        assert ws.read_text("empty.txt") == ""
        assert ws.read_text("legacy.txt", limit=12) == "first line\ns"
        assert ws.read_text("image.png", limit=100) is None
        assert ws.read_text("missing.txt") is None

        # _ls_entries() also reports true decoded byte sizes, never line count or base64 len.
        entries = {e["path"]: e for e in backend._ls_entries(f"/{virt}")}
        assert entries[f"/{virt}/legacy.txt"]["size"] == len(b"first line\nsecond line")
        assert entries[f"/{virt}/image.png"]["size"] == len(raw_bin)
        assert "size" not in entries[f"/{virt}/corrupt.bin"]
