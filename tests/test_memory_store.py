"""Shared ``Memory`` store: rebuilds keep the same backend / checkpointer."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from octop_harness.agent import HarnessAgent
from octop_harness.config import HarnessAgentConfig, ModelConfig, ProviderConfig
from octop_harness.manager import HarnessAgentManager
from octop_harness.memory.runtime import MemoryRuntime
from octop_harness.memory.store import close_memory_resources, hold_shared_memory, memory_identity, shared_memory_store


def _cfg(tmp_path: Path, *, namespace: str = "ns", name: str = "agent") -> HarnessAgentConfig:
    return HarnessAgentConfig(
        name=name,
        workspace_dir=tmp_path,
        backend={"type": "filesystem", "root_dir": str(tmp_path), "virtual_mode": False},
        providers=[
            ProviderConfig(
                id="p",
                base_url="https://x",
                api_key="k",
                models=[ModelConfig(id="m")],
            )
        ],
        default_model="p/m",
        memory_enabled=True,
        memory_namespace=namespace,
        memory_backend={"type": "sqlite", "db_path": str(tmp_path / "mem.sqlite")},
        memory_aux_model_enabled=False,
        session_log_enabled=False,
        checkpointer=False,
    )


def _runtime(cfg: HarnessAgentConfig, tmp_path: Path) -> MemoryRuntime:
    return MemoryRuntime(config=cfg, workspace_path=tmp_path, model_factory=MagicMock())


class _IndexDriverError(Exception):
    """A third-party projection error outside the standard backend error hierarchy."""


class TestLocalEmbeddings:
    @staticmethod
    def _local(tmp_path: Path) -> dict[str, object]:
        return dict(enabled=True, provider="onnx", model=str(tmp_path / "encoder"), dimensions=768, min_similarity=0.32)

    @staticmethod
    def _interfaces(monkeypatch: pytest.MonkeyPatch, *, advanced: bool, pooling: bool) -> None:
        # Expose the public constructor signatures without importing any model.
        def managed(*, contextual_query=False, reranker=None):
            pass

        def encoder(*, pooling="mean"):
            pass

        modules = "octop_memory.storage.vector."
        monkeypatch.setitem(
            sys.modules,
            modules + "onnx",
            SimpleNamespace(
                __spec__=object(),
                OnnxEmbeddingProvider=encoder if pooling else object,
                OnnxReranker=object if advanced else None,
            ),
        )
        monkeypatch.setitem(
            sys.modules, modules + "managed", SimpleNamespace(ManagedEmbedding=managed if advanced else object)
        )

    def test_only_python_config_may_enable_local_inference(self, tmp_path: Path) -> None:
        opts = self._local(tmp_path)
        cfg = HarnessAgentConfig(workspace_dir=tmp_path, memory_embedding_config=opts)
        assert "memory_embedding_config" not in cfg.to_dict()
        assert "encoder" not in repr(cfg)
        supplied = {**cfg.to_dict(), "memory_embedding_config": opts}
        assert HarnessAgentConfig.from_dict(supplied).memory_embedding_config is None

    @pytest.mark.parametrize("kind", ["sqlite", "postgres"])
    def test_embedding_changes_do_not_reuse_a_stale_runtime(self, tmp_path: Path, kind: str) -> None:
        cfg = _cfg(tmp_path)
        if kind == "postgres":
            cfg.memory_backend = {"type": "postgres", "dsn": "postgresql://db/example"}
        default = memory_identity(cfg, tmp_path)
        cfg.memory_embedding_config = {"enabled": False}
        assert memory_identity(cfg, tmp_path) == default
        opts = self._local(tmp_path)
        cfg.memory_embedding_config = opts
        identity = memory_identity(cfg, tmp_path)
        assert identity != default and "encoder" not in repr(identity)
        cfg.memory_embedding_config = dict(reversed(list(opts.items())))
        assert memory_identity(cfg, tmp_path) == identity
        for change in (
            {"min_similarity": 0.6},
            {"threads": 4},
            {"revision": "two"},
            {"query_max_length": 128},
            {"contextual_query": True},
            {"pooling": "cls"},
            {"reranker": {"model": str(tmp_path / "ranker"), "threads": 2}},
        ):
            cfg.memory_embedding_config = {**opts, **change}
            assert memory_identity(cfg, tmp_path) != identity

    @pytest.mark.parametrize("opts", [{"enabled": True}, {"enabled": True, "provider": "openai"}, {"enabled": "false"}])
    def test_rejects_implicit_or_remote_providers_before_opening_memory(self, tmp_path: Path, opts: dict) -> None:
        cfg = _cfg(tmp_path)
        cfg.memory_embedding_config = opts
        with patch("octop_harness.memory.runtime.Memory") as build, pytest.raises(ValueError, match="embedding"):
            _runtime(cfg, tmp_path)
        build.assert_not_called()

    def test_old_library_cannot_silently_use_network_provider(self, tmp_path: Path) -> None:
        cfg = _cfg(tmp_path)
        cfg.memory_embedding_config = self._local(tmp_path)
        with (
            patch.dict(sys.modules, {"octop_memory.storage.vector.onnx": None}),
            patch("octop_harness.memory.runtime.Memory") as build,
            pytest.raises(RuntimeError, match="ONNX"),
        ):
            _runtime(cfg, tmp_path)
        build.assert_not_called()

    @pytest.mark.parametrize(
        ("requested", "advanced", "pooling", "missing"),
        [
            ({"contextual_query": True}, False, True, ["contextual_query"]),
            ({"reranker": {"model": "local"}}, False, True, ["reranker"]),
            ({"pooling": "cls"}, True, False, ["pooling"]),
            (
                {"contextual_query": True, "reranker": {"model": "local"}, "pooling": "cls"},
                False,
                False,
                ["contextual_query", "reranker", "pooling"],
            ),
        ],
    )
    def test_rejects_unsupported_features_before_construction(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        requested: dict,
        advanced: bool,
        pooling: bool,
        missing: list[str],
    ) -> None:
        self._interfaces(monkeypatch, advanced=advanced, pooling=pooling)
        cfg = _cfg(tmp_path)
        cfg.memory_embedding_config = {**self._local(tmp_path), **requested}
        with patch("octop_harness.memory.runtime.Memory") as build, pytest.raises(RuntimeError) as exc:
            _runtime(cfg, tmp_path)
        assert all(name in str(exc.value) for name in missing)
        assert "encoder" not in str(exc.value)
        build.assert_not_called()

    @pytest.mark.parametrize("settings", [{}, {"contextual_query": False, "reranker": None, "pooling": "mean"}])
    def test_legacy_onnx_accepts_default_options(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, settings: dict
    ) -> None:
        self._interfaces(monkeypatch, advanced=False, pooling=False)
        cfg = _cfg(tmp_path)
        cfg.memory_embedding_config = {**self._local(tmp_path), **settings}
        with patch("octop_harness.memory.runtime.Memory") as build, patch("octop_harness.memory.runtime.MemoryService"):
            runtime = _runtime(cfg, tmp_path)
            try:
                assert build.call_args.kwargs["embedding_config"] == cfg.memory_embedding_config
            finally:
                runtime.close()

    def test_failed_construction_cannot_release_a_later_owner(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._interfaces(monkeypatch, advanced=True, pooling=True)
        cfg = _cfg(tmp_path)
        cfg.memory_embedding_config = self._local(tmp_path)
        key = memory_identity(cfg, tmp_path)
        assert key is not None
        # Keep a failed constructor alive until another runtime claims the same key.
        failed = MemoryRuntime.__new__(MemoryRuntime)
        with (
            patch("octop_harness.memory.runtime.Memory", side_effect=RuntimeError("open failed")),
            pytest.raises(RuntimeError, match="open failed"),
        ):
            failed.__init__(config=cfg, workspace_path=tmp_path, model_factory=MagicMock())
        with patch("octop_harness.memory.runtime.Memory") as build, patch("octop_harness.memory.runtime.MemoryService"):
            live = _runtime(cfg, tmp_path)
            try:
                failed.close()
                assert shared_memory_store().refs(key) == 1
                build.return_value.close.assert_not_called()
            finally:
                live.close()
            build.return_value.close.assert_called_once()

    @pytest.mark.parametrize(
        "spec", ["sqlite", {"type": "sqlite"}, {"type": "postgres", "dsn": "postgresql://db/example"}, object()]
    )
    def test_runtime_passes_a_snapshot_and_releases_projection_on_last_close(
        self, tmp_path: Path, spec: object, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._interfaces(monkeypatch, advanced=True, pooling=True)
        cfg = _cfg(tmp_path)
        cfg.memory_backend = spec
        opts = self._local(tmp_path)
        reranker = {"model": str(tmp_path / "ranker"), "threads": 2}
        opts.update(contextual_query=True, reranker=reranker, pooling="cls")
        cfg.memory_embedding_config = opts
        with (
            patch("octop_harness.memory.runtime.Memory") as build,
            patch("octop_harness.memory.runtime.MemoryService"),
        ):
            first = _runtime(cfg, tmp_path)
            second = _runtime(cfg, tmp_path) if isinstance(spec, (str, dict)) else None
            try:
                build.assert_called_once()
                supplied = build.call_args.kwargs["embedding_config"]
                assert supplied["provider"] == "onnx" and supplied["min_similarity"] == 0.32
                opts["min_similarity"] = 0.6
                reranker["threads"] = 4
                assert supplied["min_similarity"] == 0.32
                assert supplied["contextual_query"] is True and supplied["reranker"]["threads"] == 2
                assert supplied["pooling"] == "cls"
                first.close()
                if second:
                    build.return_value.close.assert_not_called()
            finally:
                first.close()
                if second:
                    second.close()
            build.return_value.close.assert_called_once()

    @pytest.mark.parametrize("error", [RuntimeError, _IndexDriverError])
    def test_projection_close_error_keeps_private_paths_out_of_logs(
        self, caplog: pytest.LogCaptureFixture, error: type[Exception]
    ) -> None:
        memory = MagicMock(managed_embedding=object())
        memory.close.side_effect = error("cannot close /private/agent-index")
        close_memory_resources(memory)
        memory.close.assert_called_once()
        assert error.__name__ in caplog.text
        assert "/private/agent-index" not in caplog.text
        assert all(record.exc_info is None for record in caplog.records)

    @pytest.mark.parametrize("signal", [KeyboardInterrupt, SystemExit])
    def test_projection_close_preserves_process_signals(self, signal: type[BaseException]) -> None:
        memory = MagicMock(managed_embedding=object())
        memory.close.side_effect = signal()
        with pytest.raises(signal):
            close_memory_resources(memory)

    def test_disabled_keeps_the_original_constructor(self, tmp_path: Path) -> None:
        cfg = _cfg(tmp_path)
        with patch("octop_harness.memory.runtime.Memory") as build, patch("octop_harness.memory.runtime.MemoryService"):
            runtime = _runtime(cfg, tmp_path)
            try:
                assert "embedding_config" not in build.call_args.kwargs
            finally:
                runtime.close()


class TestMemoryIdentity:
    def test_sqlite_key_uses_resolved_path(self, tmp_path: Path) -> None:
        cfg = _cfg(tmp_path)
        ident = memory_identity(cfg, tmp_path)
        assert ident is not None
        assert ident.backend == "sqlite"
        assert ident.namespace == "ns"
        assert ident.location == str((tmp_path / "mem.sqlite").resolve())

    def test_postgres_key_is_namespace_plus_dsn(self, tmp_path: Path) -> None:
        cfg = HarnessAgentConfig(
            name="a",
            workspace_dir=tmp_path,
            memory_enabled=True,
            memory_namespace="hh",
            memory_backend={"type": "postgres", "dsn": "postgresql://u@h/db"},
        )
        ident = memory_identity(cfg, tmp_path)
        assert ident is not None
        assert ident.backend == "postgres"
        assert ident.namespace == "hh"
        assert ident.location == "postgresql://u@h/db"

    def test_disabled_or_instance_backend_is_not_shared(self, tmp_path: Path) -> None:
        off = HarnessAgentConfig(workspace_dir=tmp_path, memory_enabled=False)
        assert memory_identity(off, tmp_path) is None
        live = HarnessAgentConfig(workspace_dir=tmp_path, memory_backend=object())
        assert memory_identity(live, tmp_path) is None


class TestSharedMemoryRefs:
    def test_two_runtimes_share_one_memory(self, tmp_path: Path) -> None:
        cfg = _cfg(tmp_path)
        first = _runtime(cfg, tmp_path)
        second = _runtime(cfg, tmp_path)
        try:
            assert first.memory is second.memory
            ident = memory_identity(cfg, tmp_path)
            assert ident is not None
            assert shared_memory_store().refs(ident) == 2
            backend = first.memory.backend
            first.close()
            assert shared_memory_store().refs(ident) == 1
            assert getattr(backend, "_conn", None) is not None
            backend._conn.execute("SELECT 1")
        finally:
            second.close()
        ident = memory_identity(cfg, tmp_path)
        assert ident is not None
        assert shared_memory_store().refs(ident) == 0

    def test_last_close_releases_backend(self, tmp_path: Path) -> None:
        cfg = _cfg(tmp_path)
        runtime = _runtime(cfg, tmp_path)
        backend = runtime.memory.backend
        runtime.close()
        # sqlite connection is closed; further execute fails.
        with pytest.raises(sqlite3.ProgrammingError):
            backend._conn.execute("SELECT 1")

    def test_different_namespace_is_a_different_memory(self, tmp_path: Path) -> None:
        a = _runtime(_cfg(tmp_path, namespace="a"), tmp_path)
        b = _runtime(_cfg(tmp_path, namespace="b"), tmp_path)
        try:
            assert a.memory is not b.memory
        finally:
            a.close()
            b.close()

    def test_hold_survives_remove_then_create(self, tmp_path: Path) -> None:
        cfg = _cfg(tmp_path)
        first = _runtime(cfg, tmp_path)
        mem = first.memory
        with hold_shared_memory(cfg, tmp_path):
            first.close()
            assert getattr(mem.backend, "_conn", None) is not None
            second = _runtime(cfg, tmp_path)
        try:
            assert second.memory is mem
        finally:
            second.close()


class TestManagerRebuildKeepsMemory:
    @pytest.mark.asyncio
    async def test_arebuild_reuses_memory_object(self, tmp_path: Path) -> None:
        cfg = _cfg(tmp_path)
        providers = list(cfg.providers)
        with (
            patch("langchain_openai.ChatOpenAI", return_value=MagicMock()),
            patch("deepagents.create_deep_agent", return_value=MagicMock()),
        ):
            mgr = HarnessAgentManager(providers=providers)
            created = await mgr.acreate_agent(cfg, agent_id="aid1", init_workspace=False)
            mem = created.agent.memory
            assert mem is not None
            rebuilt = await mgr.arebuild_agent("aid1", cfg)
            assert rebuilt.agent is not created.agent
            assert rebuilt.agent.memory is mem
            mgr.close()

    def test_rebuild_agent_reuses_memory_object(self, tmp_path: Path) -> None:
        cfg = _cfg(tmp_path)
        providers = list(cfg.providers)
        with (
            patch("langchain_openai.ChatOpenAI", return_value=MagicMock()),
            patch("deepagents.create_deep_agent", return_value=MagicMock()),
        ):
            mgr = HarnessAgentManager(providers=providers)
            created = mgr.create_agent(cfg, agent_id="aid1", init_workspace=False)
            mem = created.agent.memory
            mgr._rebuild_agent("aid1")
            rebuilt = mgr.get_agent("aid1")
            assert rebuilt.agent is not created.agent
            assert rebuilt.agent.memory is mem
            assert isinstance(rebuilt.agent, HarnessAgent)
            mgr.close()
