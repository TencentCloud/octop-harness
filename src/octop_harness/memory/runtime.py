"""Runtime wiring for the structured ``octop-memory`` integration.

``HarnessAgent`` has several memory touchpoints: tools, middleware,
checkpointer reuse, and session-end extraction. This module keeps those
touchpoints behind one small component so the agent facade does not need to
know how ``Memory`` / ``MemoryService`` are assembled.
"""

from __future__ import annotations

import contextlib
import importlib
import inspect
import json
import logging
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any

from langgraph.channels.delta import DeltaChannel
from langgraph.graph.message import _messages_delta_reducer
from octop_memory import Memory, MemoryService

from octop_harness.builtin.tools.memory_tools import build_memory_tools
from octop_harness.memory.llm_client import HarnessAgentLLMClient
from octop_harness.memory.store import (
    MemoryIdentity,
    _embedding_key,
    close_memory_resources,
    memory_identity,
    resolve_backend_config,
    shared_memory_store,
)
from octop_harness.middleware.memory import MemoryMiddleware

if TYPE_CHECKING:
    from octop_harness.backends.workspace import BackendWorkspace
    from octop_harness.config import HarnessAgentConfig
    from octop_harness.llm.factory import ChatModelFactory

logger = logging.getLogger(__name__)

_CHECKPOINT_MESSAGES_CHANNEL = DeltaChannel(lambda state, writes: _messages_delta_reducer(state, list(writes)), list)


class MemoryRuntime:
    """Per-agent memory wiring: tools, middleware, aux LLM.

    Runtimes share the ``Memory`` backend and checkpointer pool when the
    namespace, backend location and local embedding settings match. Rebuilding
    the graph with the same settings keeps the existing store open.
    """

    def __init__(
        self,
        *,
        config: HarnessAgentConfig,
        workspace_path: Path,
        model_factory: ChatModelFactory,
        workspace: BackendWorkspace | None = None,
    ) -> None:
        self._config = config
        self._workspace_path = workspace_path
        self._model_factory = model_factory
        self._memory: Memory | None = None
        self._memory_key: MemoryIdentity | None = None
        self._service: MemoryService | None = None
        self._middleware: MemoryMiddleware | None = None
        self._middleware_kwargs: dict[str, Any] | None = None
        self._llm_client: HarnessAgentLLMClient | None = None
        self._lifecycle_lock = threading.RLock()
        self._closed = False
        # Retired middleware can still have accepted work using this memory.
        self._live_middlewares: set[MemoryMiddleware] = set()

        if config.memory_enabled:
            extraction_config = _extraction_service_config(config)
            self._memory = self._build_memory()
            self._llm_client = self._build_llm_client() if config.memory_aux_model_enabled else None
            self._service = MemoryService(
                self._memory,
                llm=self._llm_client,
                config=extraction_config,
                host="octop-harness",
                manual_documents_provider=(
                    lambda: {
                        name: (workspace.download_bytes(name) or b"").decode("utf-8")
                        for name in ("USER.md", "MEMORY.md")
                    }
                )
                if workspace is not None
                else None,
            )

    @property
    def memory(self) -> Any | None:
        """The backing ``Memory`` instance, or ``None`` when disabled."""
        return self._memory

    @property
    def service(self) -> Any | None:
        """The bound ``MemoryService``, or ``None`` when memory is disabled."""
        return self._service

    @property
    def middleware(self) -> MemoryMiddleware | None:
        """The cached middleware instance, once built for the graph."""
        return self._middleware

    def build_tools(self) -> list[Any]:
        """Return service-backed memory tools for the agent tool list."""
        if self._service is None:
            return []
        return list(build_memory_tools(self._service))

    def build_middleware(self) -> MemoryMiddleware | None:
        """Build ``MemoryMiddleware`` for memory capture and/or JSONL.

        ``MemoryMiddleware`` handles two concerns: the MemoryService lifecycle
        hooks and the daily JSONL session log. They can be toggled
        independently:

        * ``memory_enabled=False`` (or no service) -> JSONL only.
        * ``session_log_enabled=False`` -> MemoryService only.
        * Both off -> middleware skipped entirely (return ``None``).

        When Memory is on, JSONL additionally honors ``memory_jsonl_enabled``;
        when Memory is off, only ``session_log_enabled`` gates JSONL.
        """
        with self._lifecycle_lock:
            if self._closed:
                return None
            return self._build_middleware()

    def _build_middleware(self) -> MemoryMiddleware | None:
        cfg = self._config
        service = self._service
        if service is None and not cfg.session_log_enabled:
            return None

        jsonl_active = cfg.session_log_enabled and (service is None or cfg.memory_jsonl_enabled)
        jsonl_dir_cfg = cfg.memory_jsonl_dir if cfg.memory_jsonl_dir is not None else cfg.session_log_dir
        if jsonl_dir_cfg is None:
            prefix = str(cfg.system_files_path or "").strip()
            system = self._workspace_path / prefix if prefix else self._workspace_path
            jsonl_dir = system / "sessions"
        else:
            jsonl_dir = Path(jsonl_dir_cfg)
            if not jsonl_dir.is_absolute():
                jsonl_dir = self._workspace_path / jsonl_dir

        # Mutually exclusive automatic triggers: wire exactly one timer.
        extract_idle_seconds = 0.0
        extract_interval_seconds = 0.0
        if cfg.memory_extract_on_session_end:
            if cfg.memory_extract_trigger_mode == "interval":
                extract_interval_seconds = cfg.memory_extract_interval_seconds
            else:
                extract_idle_seconds = cfg.memory_extract_idle_seconds
        on_chat_model = self._llm_client.set_current_model if self._llm_client is not None else None
        # Slimming is host-scheduled (ADR-027). Default on when MemoryService
        # is bound; one-shot MemoryMiddleware() elsewhere stays off (0).
        maintenance_interval = 3600.0 if service is not None else 0.0
        kwargs: dict[str, Any] = {
            "service": service,
            "recall_inject_enabled": cfg.memory_recall_inject_enabled,
            "capture_enabled": cfg.memory_capture_enabled,
            "extract_idle_seconds": extract_idle_seconds,
            "extract_interval_seconds": extract_interval_seconds,
            "jsonl_enabled": jsonl_active,
            "jsonl_dir": jsonl_dir if jsonl_active else None,
            "jsonl_max_bytes": cfg.session_log_max_bytes,
            "on_chat_model": on_chat_model,
            "maintenance_interval_seconds": maintenance_interval,
            "checkpoint_messages_channel": _CHECKPOINT_MESSAGES_CHANNEL,
            # Start the first maintenance pass shortly after binding.
            "maintenance_initial_delay_seconds": 1.0,
        }
        # The middleware owns live timers (maintenance, interval/idle extract)
        # and per-session state; none of it depends on the graph shape. A
        # recompile (MCP tool injection, subagent reload, bootstrap) must
        # therefore reuse the running instance: building a second one would
        # arm a duplicate hourly timer, and the dropped instance is kept alive
        # by its own ``threading.Timer`` — it re-arms forever, so every
        # recompile used to leak one more maintenance beat.
        previous = self._middleware
        if previous is not None and self._middleware_kwargs == kwargs:
            self._bind_manual_review_scheduler(previous)
            return previous
        self._middleware = MemoryMiddleware(**kwargs)
        self._live_middlewares.add(self._middleware)
        self._middleware_kwargs = kwargs
        if previous is not None:
            # Config actually changed — retire the old timers rather than
            # letting them run beside the new ones.
            previous.shutdown(on_idle=lambda: self._forget_middleware(previous))
        self._bind_manual_review_scheduler(self._middleware)
        return self._middleware

    def _forget_middleware(self, middleware: MemoryMiddleware) -> None:
        with self._lifecycle_lock:
            self._live_middlewares.discard(middleware)

    def _bind_manual_review_scheduler(self, middleware: MemoryMiddleware) -> None:
        """Point saves at this middleware's background review, when the service supports it."""
        service = self._service
        setter = getattr(service, "set_manual_review_scheduler", None) if service is not None else None
        if setter is not None:
            setter(middleware.schedule_manual_review)

    def end_session(
        self,
        session_id: str,
        *,
        background: bool = True,
    ) -> None:
        """Trigger MemoryService extraction for a finished logical session."""
        if not self._config.memory_extract_on_session_end:
            return
        if self._service is None:
            return
        middleware = self._middleware
        if middleware is None:
            middleware = self.build_middleware()
        if middleware is not None:
            middleware.end_session(session_id, background=background)

    def close(self) -> None:
        """Stop new work and release ``Memory`` once accepted workers finish.

        This is idempotent and does not wait for background work. The shared
        backend + checkpointer claim stays alive until all current and retired
        middleware workers finish. Only then detach this service's review
        scheduler and release this runtime's claim on the shared memory.
        """
        with self._lifecycle_lock:
            if self._closed:
                return
            self._closed = True
            middlewares = list(self._live_middlewares)
            self._live_middlewares.clear()
            key, memory, service = self._memory_key, self._memory, self._service
            self._memory_key = None
            self._memory = None
            self._service = None
            self._middleware = None
            self._middleware_kwargs = None
            self._llm_client = None

        def release_memory() -> None:
            if key is not None:
                shared_memory_store().release(key)
            elif memory is not None:
                close_memory_resources(memory)

        if not middlewares:
            release_memory()
            return

        remaining = len(middlewares)
        release_lock = threading.Lock()

        def on_idle() -> None:
            nonlocal remaining
            with release_lock:
                remaining -= 1
                last = remaining == 0
            if last:
                # The bound method keeps the middleware, service and local models
                # in a cycle. Each runtime owns its service even when Memory is shared.
                try:
                    setter = getattr(service, "set_manual_review_scheduler", None)
                    if setter is not None:
                        setter(None)
                except Exception as exc:
                    # Do not forward service error details to the middleware's callback logger.
                    logger.warning("Error detaching memory review scheduler (%s)", type(exc).__name__)
                finally:
                    release_memory()

        for middleware in middlewares:
            middleware.shutdown(on_idle=on_idle)

    def __del__(self) -> None:
        with contextlib.suppress(Exception):  # pragma: no cover - destructor must not raise
            self.close()

    def _build_memory(self) -> Memory:
        """Acquire ``Memory`` by namespace, backend location and embedding settings.

        ``memory_backend`` may be a backend-type string, a dict spec
        (``{"type": "...", **kwargs}``), or a pre-built ``MemoryBackend``.
        SQLite defaults to a per-agent ``{workspace}/memory.sqlite``.
        Live backend instances are not shared.
        """
        identity = memory_identity(self._config, self._workspace_path)
        if identity is None:
            return self._construct_memory(_embedding_key(self._config))
        # A failed constructor owns no claim. Its finalizer must not release
        # another runtime that subsequently acquired the same key.
        memory = shared_memory_store().acquire(identity, lambda: self._construct_memory(identity.embedding))
        self._memory_key = identity
        return memory

    def _construct_memory(self, frozen: str | None) -> Memory:
        cfg = self._config
        spec = cfg.memory_backend
        namespace = cfg.memory_namespace or cfg.name
        options: dict[str, Any] = {}
        if frozen is not None:
            options["embedding_config"] = _checked_embedding_config(frozen)

        if isinstance(spec, str):
            return Memory(
                namespace=namespace,
                backend=spec,
                backend_config=self._memory_backend_config(spec, cfg.memory_backend_config),
                **options,
            )
        if isinstance(spec, dict):
            backend_type = spec.get("type", "sqlite")
            backend_config = {str(k): v for k, v in spec.items() if k != "type"}
            resolved_config = self._memory_backend_config(str(backend_type), backend_config)
            return Memory(namespace=namespace, backend=backend_type, backend_config=resolved_config, **options)
        return Memory(namespace=namespace, backend=spec, **options)

    def _memory_backend_config(
        self,
        backend_type: str,
        config: dict[str, Any] | None,
    ) -> dict[str, Any] | None:
        """Apply workspace-scoped defaults to the memory backend config."""
        return resolve_backend_config(self._config, self._workspace_path, backend_type, config)

    def _build_llm_client(self) -> HarnessAgentLLMClient | None:
        """Build the auxiliary LLM client used by extraction / promotion."""
        cfg = self._config
        aux = cfg.memory_aux_light_model or cfg.memory_aux_heavy_model
        default = cfg.default_model
        if aux is None and default is None:
            logger.info("memory aux LLM disabled: no aux / default model ref configured")
            return None
        try:
            return HarnessAgentLLMClient(
                self._model_factory,
                aux_model=aux,
                default_model=default,
                light_timeout_s=cfg.memory_aux_light_timeout_s,
                heavy_timeout_s=cfg.memory_aux_heavy_timeout_s,
                default_max_tokens=cfg.memory_aux_max_tokens,
                extra_body=cfg.memory_aux_extra_body,
                thinking=cfg.memory_aux_thinking,
                max_retries=cfg.memory_aux_max_retries,
                retry_backoff_s=cfg.memory_aux_retry_backoff_s,
                on_aux_usage=cfg.on_aux_usage,
            )
        except (ValueError, TypeError):  # pragma: no cover - defensive
            logger.warning(
                "memory aux LLM client construction failed; extraction will degrade",
                exc_info=True,
            )
            return None


def _constructor_options(factory: Any) -> set[str]:
    try:
        return set(inspect.signature(factory).parameters)
    except (TypeError, ValueError):
        return set()


def _checked_embedding_config(frozen: str) -> dict[str, Any]:
    """Reject ignored settings before opening a database, model or projection."""
    config: dict[str, Any] = json.loads(frozen)
    try:
        onnx = importlib.import_module("octop_memory.storage.vector.onnx")
    except ImportError:
        onnx = None
    encoder = getattr(onnx, "OnnxEmbeddingProvider", None)
    missing = []
    if not callable(encoder):
        # Pre-ONNX releases ignore provider and default to a network service.
        missing.append("ONNX")
    contextual = config.get("contextual_query", False) is not False
    rerank = config.get("reranker") is not None
    if contextual or rerank:
        try:
            managed = importlib.import_module("octop_memory.storage.vector.managed")
        except ImportError:
            managed = None
        supported = _constructor_options(getattr(managed, "ManagedEmbedding", None))
        if contextual and "contextual_query" not in supported:
            missing.append("contextual_query")
        if rerank and ("reranker" not in supported or not callable(getattr(onnx, "OnnxReranker", None))):
            missing.append("reranker")
    # Earlier local encoders always mean-pool, even when given a CLS setting.
    if config.get("pooling", "mean") != "mean" and "pooling" not in _constructor_options(encoder):
        missing.append("pooling")
    if missing:
        raise RuntimeError("Local ONNX embeddings require octop-memory support for " + ", ".join(missing))
    return config


def _extraction_service_config(config: HarnessAgentConfig) -> dict[str, Any] | None:
    """Extraction policy forwarded into octop-memory's ``extraction`` config.

    ``CandidateExtractor`` always sends its own ``max_tokens`` (default
    2048), so the host budget has to land in ``extraction.max_tokens``.
    Optional retention guidance lands in ``extraction.keep_rules`` and
    ``extraction.skip_rules``.
    """
    if (config.memory_extract_keep_rules or config.memory_extract_skip_rules) and not getattr(
        MemoryService, "supports_extraction_rules", False
    ):
        raise ValueError("Configured memory extraction rules require an octop-memory build with retention rule support")
    extraction: dict[str, Any] = {}
    if config.memory_extract_max_tokens is not None:
        extraction["max_tokens"] = config.memory_extract_max_tokens
    if config.memory_extract_keep_rules is not None:
        extraction["keep_rules"] = config.memory_extract_keep_rules
    if config.memory_extract_skip_rules is not None:
        extraction["skip_rules"] = config.memory_extract_skip_rules
    return {"extraction": extraction} if extraction else None


__all__ = ["MemoryRuntime"]
