"""Backend resolution: turn a ``backend`` config value into a real backend instance.

Per design discussion (round 3):
    - Users pass strings (``"local_shell"``, ``"filesystem"``, ``"state"``,
      ``"store"``, ``"composite"``, ``"s3"``, ``"postgres"``) **or** dicts
      with a ``"type"`` field plus per-type kwargs.
    - The default is ``"local_shell"`` rooted at ``"/"``. This gives the
      agent full host access by default; restrict via ``backend.root_dir``
      in production.
    - When resolved with a ``workspace_dir``, local backends are wrapped in
      a :class:`MountedCompositeBackend` whose ``artifacts_root`` points at
      the agent workspace (optionally under ``system_files_path``, e.g.
      ``{workspace}/.octop``). deepagents summarization / filesystem
      middleware then store conversation history, media, and large
      tool-result offloads with skills / sessions — not under the backend
      ``root_dir`` alone (host ``/`` is often not writable on macOS; a
      custom home-scoped ``root_dir`` would otherwise pollute ``~/``).
    - Local-class backends (``local_shell`` / ``filesystem``) accept
      ``root_dir`` in their spec. When the spec doesn't pin a root, the
      caller-supplied ``workspace_dir`` is used instead — keeping a
      ``HarnessAgent(config=...)`` with default backend rooted at the
      configured workspace. ``local_shell`` uses ``BubbledLocalShellBackend``
      only when ``resolve_bubbled_bwrap`` succeeds (Linux + ``virtual_mode`` +
      non-host ``root_dir`` + ``bwrap``); otherwise ``HarnessLocalShellBackend``
      conservatively translates credible virtual command / environment paths
      onto ``root_dir`` and executes from the host workspace.
    - Remote backends (``s3`` / ``postgres`` / ``cos``) ignore ``root_dir``
      entirely; they have their own addressing scheme (``bucket`` /
      ``prefix`` / host + table).
    - Pre-constructed backend instances (anything that quacks like
      ``BackendProtocol``) bypass the factory entirely.

COS users use ``type="s3"`` and pass ``endpoint_url="https://cos.<region>.myqcloud.com"``
plus ``addressing_style="virtual"``; no separate ``COSBackend`` is needed
because Tencent Cloud COS is fully S3-protocol compatible for the operations
this backend uses (put/get/list/delete/head/multipart).
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Collection
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from octop_harness.backends.composite import MountedCompositeBackend

if TYPE_CHECKING:
    from deepagents.backends.protocol import BackendProtocol

logger = logging.getLogger(__name__)

# One warning per workspace for the life of the process. Agent startup builds
# the same host-root shell more than once, and each build used to log again.
_HOST_ROOT_WARNED: set[str] = set()
_HOST_ROOT_WARN_LOCK = threading.Lock()

# String aliases that callers can use in ``HarnessAgentConfig.backend``.
_BUILTIN_TYPES: frozenset[str] = frozenset(
    {
        "local_shell",  # default
        "filesystem",
        "state",
        "store",
        "composite",
        "s3",
        "postgres",
        "cos",  # Tencent Cloud COS (uses official cos-python-sdk-v5)
        "oss",  # Alibaba Cloud OSS (uses official oss2)
        "obs",  # Huawei Cloud OBS (uses official esdk-obs-python)
        "docker",  # agent-scoped Docker sandbox ([docker] extra)
        "cubesandbox",  # remote CubeSandbox ([cubesandbox] extra)
        "e2b_compat",  # remote E2B-compatible sandbox ([e2b_compat] extra)
        "opensandbox",  # remote OpenSandbox ([opensandbox] extra)
    },
)

EXECUTION_BACKEND_TYPES: frozenset[str] = frozenset(
    {"local_shell", "docker", "opensandbox", "cubesandbox", "e2b_compat"}
)
_REMOTE_SANDBOX_TYPES: frozenset[str] = frozenset({"opensandbox", "cubesandbox", "e2b_compat"})

# Host-wide virtual root. deepagents middleware writes conversation history
# under ``{artifacts_root}/conversation_history``; without a workspace-scoped
# composite wrap that lands relative to the backend ``root_dir`` (often the
# real filesystem root, or a home directory when ``root_dir`` is narrowed).
_HOST_ROOT = "/"


# Applied when ``HarnessAgentConfig.backend`` is ``None`` (``resolve_backend(None)``).
DEFAULT_BACKEND_SPEC: dict[str, Any] = {
    "type": "local_shell",
    "root_dir": _HOST_ROOT,
    "virtual_mode": True,
}


def resolve_backend(
    spec: Any,
    *,
    workspace_dir: str | Path | None = None,
    system_files_path: str = "",
    _scope_host_artifacts: bool = True,
    explicit_virtual_paths: bool = False,
) -> BackendProtocol:
    """Turn a user-provided backend spec into a ``BackendProtocol`` instance.

    Args:
        spec: One of:
            - ``None`` → :data:`DEFAULT_BACKEND_SPEC` is used.
            - A string from ``_BUILTIN_TYPES``.
            - A dict with a ``"type"`` field and per-type kwargs.
            - An object that already implements ``BackendProtocol`` (returned as-is).
        workspace_dir: Used by local-class backends as their ``root_dir``
            when the spec doesn't pin one. Docker and remote sandboxes use
            the same path as the in-guest expert workspace. When set, also
            becomes the base for ``artifacts_root`` on a wrapping composite
            backend so deepagents offloads land under the agent workspace
            (see ``system_files_path``).
        system_files_path: Optional workspace-relative prefix (e.g. ``.octop``)
            for offload artifacts, matching skills / sessions layout. Empty
            keeps ``conversation_history`` at the workspace root (legacy).
        _scope_host_artifacts: Internal. When ``False``, skip the workspace
            artifacts wrap (used while resolving composite sub-backends so
            nesting does not double-wrap).

    Returns:
        A concrete backend instance ready to be passed to ``create_deep_agent``.

    Raises:
        ValueError: For unknown types or malformed specs.
        ImportError: For ``postgres`` when ``psycopg`` is not installed.
    """
    if spec is None:
        spec = DEFAULT_BACKEND_SPEC

    if isinstance(spec, str):
        spec = {"type": spec}

    if isinstance(spec, dict):
        if "type" not in spec:
            raise ValueError(
                "Backend spec dict must include a 'type' key (e.g. {'type': 'filesystem'}).",
            )
    elif _looks_like_backend_instance(spec):
        # Pre-built backend object — trust it.
        return spec  # type: ignore[no-any-return]
    else:
        raise ValueError(
            f"Backend spec must be None, a string, a dict with a 'type' key, "
            f"or a BackendProtocol instance; got {type(spec).__name__}.",
        )

    backend_type = spec["type"]
    if backend_type not in _BUILTIN_TYPES:
        raise ValueError(
            f"Unknown backend type {backend_type!r}; expected one of {sorted(_BUILTIN_TYPES)}",
        )

    # Per-type kwargs (everything except 'type').
    kwargs = {k: v for k, v in spec.items() if k != "type"}
    if backend_type == "local_shell":
        return _build_local_shell(
            kwargs,
            workspace_dir=workspace_dir,
            system_files_path=system_files_path,
            scope_host_artifacts=_scope_host_artifacts,
            explicit_virtual_paths=explicit_virtual_paths,
        )
    if backend_type == "filesystem":
        return _build_filesystem(
            kwargs,
            workspace_dir=workspace_dir,
            system_files_path=system_files_path,
            scope_host_artifacts=_scope_host_artifacts,
            explicit_virtual_paths=explicit_virtual_paths,
        )
    if backend_type == "state":
        return _build_state(kwargs)
    if backend_type == "store":
        return _build_store(kwargs)
    if backend_type == "composite":
        return _build_composite(
            kwargs,
            workspace_dir=workspace_dir,
            system_files_path=system_files_path,
            explicit_virtual_paths=explicit_virtual_paths,
        )
    if backend_type == "s3":
        return _build_s3(kwargs)
    if backend_type == "postgres":
        return _build_postgres(kwargs)
    if backend_type == "cos":
        return _build_cos(kwargs)
    if backend_type == "oss":
        return _build_oss(kwargs)
    if backend_type == "obs":
        return _build_obs(kwargs)
    if backend_type == "docker":
        return _build_docker(kwargs, workspace_dir=workspace_dir)
    if backend_type == "opensandbox":
        return _build_opensandbox(kwargs, workspace_dir=workspace_dir)
    if backend_type == "cubesandbox":
        return _build_cubesandbox(kwargs, workspace_dir=workspace_dir)
    if backend_type == "e2b_compat":
        return _build_e2b_compat(kwargs, workspace_dir=workspace_dir)
    # Unreachable: ``backend_type`` was already validated against ``_BUILTIN_TYPES``.
    raise AssertionError(f"unhandled backend type {backend_type!r}")  # pragma: no cover


# ---------------------------------------------------------------------------
# Per-type builders
# ---------------------------------------------------------------------------


def _artifacts_host_target(
    workspace_dir: str | Path,
    *,
    system_files_path: str = "",
) -> Path:
    """On-disk directory that should hold deepagents offload artifacts."""
    from octop_harness.backends.workspace import normalize_system_files_path

    ws = Path(workspace_dir).expanduser().resolve()
    prefix = normalize_system_files_path(system_files_path)
    return ws / prefix if prefix else ws


def _artifacts_root_for_workspace(
    workspace_dir: str | Path,
    *,
    root_dir: str | Path | None = None,
    system_files_path: str = "",
    explicit_virtual_paths: bool = False,
) -> str | None:
    """Backend path prefix for deepagents offloads, or ``None`` if unmappable.

    deepagents writes ``{artifacts_root}/conversation_history/…``. The value
    must be expressible through the backend's virtual root:

    - ``root_dir == "/"`` → host-absolute workspace (paths equal OS paths)
    - otherwise → workspace-relative virtual path under ``root_dir``
      (e.g. ``/.octop/workspaces/<id>/.octop`` when rooted at ``$HOME``)
    """
    host_target = _artifacts_host_target(workspace_dir, system_files_path=system_files_path)
    if root_dir is None:
        return str(host_target)

    root = Path(root_dir).expanduser().resolve()
    if not explicit_virtual_paths and root == Path(_HOST_ROOT).resolve():
        # Host-rooted backend: offloads must be redirected to the workspace
        # (host '/' is often not writable, e.g. macOS).
        return str(host_target)

    # Non-host root: scope offloads only when an explicit ``system_files_path``
    # prefix is set (e.g. ``.octop``). Otherwise the workspace already sits at
    # the backend root (or is nested under it) and a wrap would be a no-op that
    # only changes the returned backend type — keep the bare backend.
    from octop_harness.backends.workspace import normalize_system_files_path

    if not normalize_system_files_path(system_files_path):
        return None

    try:
        rel = host_target.relative_to(root)
    except ValueError:
        logger.warning(
            "workspace artifacts path %s is outside backend root_dir %s; skipping artifacts_root wrap",
            host_target,
            root,
        )
        return None
    return "/" + rel.as_posix()


def _maybe_wrap_workspace_artifacts(
    backend: BackendProtocol,
    *,
    root_dir: str | Path,
    workspace_dir: str | Path | None,
    system_files_path: str = "",
    scope_host_artifacts: bool,
    explicit_virtual_paths: bool = False,
) -> BackendProtocol:
    """Scope deepagents offloads to the agent workspace (under system_files_path)."""
    if not scope_host_artifacts or workspace_dir is None:
        return backend
    artifacts_root = _artifacts_root_for_workspace(
        workspace_dir,
        root_dir=root_dir,
        system_files_path=system_files_path,
        explicit_virtual_paths=explicit_virtual_paths,
    )
    if artifacts_root is None:
        return backend
    return MountedCompositeBackend(
        default=backend,
        routes={},
        artifacts_root=artifacts_root,
    )


def _warn_host_root_once(workspace_dir: str | Path | None) -> None:
    """Log the host-root shell warning at most once per workspace."""
    key = "<none>" if workspace_dir is None else str(workspace_dir)
    with _HOST_ROOT_WARN_LOCK:
        if key in _HOST_ROOT_WARNED:
            return
        _HOST_ROOT_WARNED.add(key)
    logger.warning(
        "⚠️  LocalShellBackend is rooted at '/' (workspace=%s): the agent has shell access "
        "to the entire host. Restrict ``backend.root_dir`` in production to limit exposure.",
        key,
    )


def _build_local_shell(
    kwargs: dict[str, Any],
    *,
    workspace_dir: str | Path | None,
    system_files_path: str = "",
    scope_host_artifacts: bool = True,
    explicit_virtual_paths: bool = False,
) -> BackendProtocol:
    from octop_harness.backends.bwrap_shell import (
        BubbledLocalShellBackend,
        resolve_bubbled_bwrap,
    )
    from octop_harness.backends.local_shell import HarnessLocalShellBackend, is_host_root

    root_dir = kwargs.pop("root_dir", None)
    if root_dir is None:
        root_dir = workspace_dir if workspace_dir is not None else _HOST_ROOT
    virtual_mode = kwargs.pop("virtual_mode", True)
    # Spec may pin system_files_path (docker / bubbled); prefer explicit kwarg.
    spec_system = kwargs.pop("system_files_path", None)
    effective_system = str(spec_system if spec_system is not None else system_files_path or "")
    kwargs.setdefault("inherit_env", True)

    if is_host_root(root_dir):
        _warn_host_root_once(workspace_dir)

    from_spec = bool(kwargs.pop("explicit_virtual_paths", False))
    shell_kwargs: dict[str, Any] = {
        "root_dir": str(root_dir),
        "virtual_mode": virtual_mode,
        "workspace_dir": workspace_dir,
        "explicit_virtual_paths": explicit_virtual_paths or from_spec,
        **kwargs,
    }
    bwrap = resolve_bubbled_bwrap(virtual_mode=bool(virtual_mode), root_dir=root_dir)
    if bwrap is not None:
        backend: BackendProtocol = BubbledLocalShellBackend(
            bwrap_path=bwrap,
            system_files_path=effective_system,
            **shell_kwargs,
        )
    else:
        backend = HarnessLocalShellBackend(**shell_kwargs)
    return _maybe_wrap_workspace_artifacts(
        backend,
        root_dir=root_dir,
        workspace_dir=workspace_dir,
        system_files_path=effective_system,
        scope_host_artifacts=scope_host_artifacts,
        explicit_virtual_paths=bool(shell_kwargs["explicit_virtual_paths"]),
    )


def _build_filesystem(
    kwargs: dict[str, Any],
    *,
    workspace_dir: str | Path | None,
    system_files_path: str = "",
    scope_host_artifacts: bool = True,
    explicit_virtual_paths: bool = False,
) -> BackendProtocol:
    from deepagents.backends import FilesystemBackend

    root_dir = kwargs.pop("root_dir", None)
    if root_dir is None:
        root_dir = workspace_dir if workspace_dir is not None else _HOST_ROOT
    virtual_mode = kwargs.pop("virtual_mode", True)
    spec_system = kwargs.pop("system_files_path", None)
    effective_system = str(spec_system if spec_system is not None else system_files_path or "")
    kwargs.pop("explicit_virtual_paths", None)
    backend = FilesystemBackend(root_dir=str(root_dir), virtual_mode=virtual_mode, **kwargs)
    return _maybe_wrap_workspace_artifacts(
        backend,
        root_dir=root_dir,
        workspace_dir=workspace_dir,
        system_files_path=effective_system,
        scope_host_artifacts=scope_host_artifacts,
        explicit_virtual_paths=explicit_virtual_paths,
    )


def _build_state(kwargs: dict[str, Any]) -> BackendProtocol:
    from deepagents.backends import StateBackend

    return StateBackend(**kwargs)


def _build_store(kwargs: dict[str, Any]) -> BackendProtocol:
    from deepagents.backends import StoreBackend

    # Convenience: accept ``namespace=("user", "thread")`` (a tuple) and wrap it
    # in a callable that the deepagents API expects.
    namespace = kwargs.pop("namespace", None)
    if namespace is not None and not callable(namespace):
        ns_tuple: tuple[str, ...] = tuple(namespace)
        kwargs["namespace"] = lambda _runtime: ns_tuple

    return StoreBackend(**kwargs)


def _build_composite(
    kwargs: dict[str, Any],
    *,
    workspace_dir: str | Path | None,
    system_files_path: str = "",
    explicit_virtual_paths: bool = False,
) -> BackendProtocol:
    default = kwargs.pop("default", None)
    if default is None:
        raise ValueError("composite backend requires a 'default' sub-spec")
    routes = kwargs.pop("routes", {})
    if not isinstance(routes, dict):
        raise ValueError("composite backend 'routes' must be a dict mapping path-prefix -> sub-spec")

    # Sub-backends must not independently wrap for artifacts — the composite owns
    # routing and ``artifacts_root``.
    resolved_default = resolve_backend(
        default,
        workspace_dir=workspace_dir,
        system_files_path=system_files_path,
        _scope_host_artifacts=False,
        explicit_virtual_paths=explicit_virtual_paths,
    )
    resolved_routes = {
        prefix: resolve_backend(
            sub,
            workspace_dir=workspace_dir,
            system_files_path=system_files_path,
            _scope_host_artifacts=False,
            explicit_virtual_paths=explicit_virtual_paths,
        )
        for prefix, sub in routes.items()
    }
    if "artifacts_root" not in kwargs and workspace_dir is not None:
        default_root = getattr(resolved_default, "root_dir", None) or getattr(resolved_default, "cwd", None)
        artifacts_root = _artifacts_root_for_workspace(
            workspace_dir,
            root_dir=default_root,
            system_files_path=system_files_path,
            explicit_virtual_paths=explicit_virtual_paths,
        )
        if artifacts_root is not None:
            kwargs["artifacts_root"] = artifacts_root
    return MountedCompositeBackend(default=resolved_default, routes=resolved_routes, **kwargs)


def spec_supports_execution(spec: Any, *, include_routes: bool = False) -> bool:
    """Predict ``deepagents.supports_execution`` for a backend *spec*.

    Answers "would the resolved backend run shell commands?" without
    instantiating it — useful for callers (e.g. security policies) that only
    need the capability, not a live backend.

    Mirrors the deepagents rule: a ``composite`` spec delegates to its
    ``default`` sub-spec (routes are ignored unless ``include_routes=True``),
    and ``local_shell`` / ``docker`` / ``opensandbox`` / ``cubesandbox`` /
    ``e2b_compat`` are the shell-capable builtins. Pre-built backend instances
    are inspected directly.
    """
    if spec is None:
        spec = DEFAULT_BACKEND_SPEC

    if isinstance(spec, str):
        spec = {"type": spec.strip().lower()}

    if not isinstance(spec, dict):
        from deepagents.middleware.filesystem import supports_execution

        return supports_execution(cast("BackendProtocol", spec))

    kind = str(spec.get("type") or "").strip().lower()
    if kind == "composite":
        default = spec.get("default")
        if default is not None and spec_supports_execution(default, include_routes=include_routes):
            return True
        if include_routes:
            routes = spec.get("routes")
            if isinstance(routes, dict):
                return any(spec_supports_execution(route, include_routes=True) for route in routes.values())
        return False
    return kind in EXECUTION_BACKEND_TYPES


def _iter_spec_leaves(spec: Any) -> list[Any]:
    """Flatten a spec tree (recursing into composite ``default`` and ``routes``)."""
    if isinstance(spec, dict) and str(spec.get("type") or "").strip().lower() == "composite":
        leaves: list[Any] = []
        if "default" in spec:
            leaves.extend(_iter_spec_leaves(spec.get("default")))
        routes = spec.get("routes")
        if isinstance(routes, dict):
            for route in routes.values():
                leaves.extend(_iter_spec_leaves(route))
        return leaves
    return [spec]


def spec_has_ephemeral_sandbox(spec: Any) -> bool:
    """True when *spec* (or any composite child) creates an ephemeral remote sandbox."""
    for leaf in _iter_spec_leaves(spec):
        if isinstance(leaf, str):
            if leaf.strip().lower() in {"opensandbox", "e2b_compat"}:
                return True
        elif isinstance(leaf, dict):
            kind = str(leaf.get("type") or "").strip().lower()
            if kind == "opensandbox":
                from octop_harness.backends.opensandbox_sandbox import opensandbox_spec_lifecycle

                if opensandbox_spec_lifecycle(leaf) == "ephemeral":
                    return True
                continue
            if kind == "e2b_compat" and e2b_compat_spec_lifecycle(leaf) == "ephemeral":
                return True
    return False


def spec_has_remote_sandbox(spec: Any) -> bool:
    """True when *spec* (or any composite child) resolves to a remote sandbox backend."""
    for leaf in _iter_spec_leaves(spec):
        if isinstance(leaf, str):
            if leaf.strip().lower() in _REMOTE_SANDBOX_TYPES:
                return True
        elif isinstance(leaf, dict):
            kind = str(leaf.get("type") or "").strip().lower()
            if kind in _REMOTE_SANDBOX_TYPES:
                return True
    return False


def destroy_persistent_sandbox(
    spec: Any,
    *,
    scopes: Collection[str] | None = None,
) -> int:
    """Destroy persistent remote sandboxes described by *spec*.

    Recurses through ``composite`` specs so every matching leaf is terminated.
    When *scopes* is provided (e.g. ``("agent",)``), only persistent sandboxes
    whose effective scope is in *scopes* are destroyed. Returns the number of
    remote sandboxes destroyed.
    """
    allowed_scopes = {s.strip().lower() for s in scopes} if scopes is not None else None
    destroyed = 0
    for leaf in _iter_spec_leaves(spec):
        if not isinstance(leaf, dict):
            continue
        kind = str(leaf.get("type") or "").strip().lower()
        if kind == "e2b_compat":
            if e2b_compat_spec_lifecycle(leaf) != "persistent":
                continue
            if allowed_scopes is not None and e2b_compat_spec_scope(leaf) not in allowed_scopes:
                continue
            if destroy_e2b_compat_sandbox(leaf):
                destroyed += 1
        elif kind == "cubesandbox":
            cube_scope = "agent"
            for key in ("sandbox_scope", "octop_scope"):
                raw_scope = str(leaf.get(key) or "").strip().lower()
                if raw_scope in {"agent", "user"}:
                    cube_scope = raw_scope
                    break
            if allowed_scopes is not None and cube_scope not in allowed_scopes:
                continue
            if destroy_cube_sandbox(leaf):
                destroyed += 1
        elif kind == "opensandbox":
            from octop_harness.backends.opensandbox_sandbox import (
                destroy_opensandbox_sandbox,
                opensandbox_spec_lifecycle,
            )

            if opensandbox_spec_lifecycle(leaf) != "persistent":
                continue
            if allowed_scopes is not None:
                scope = "agent"
                for key in ("sandbox_scope", "octop_scope"):
                    raw_scope = str(leaf.get(key) or "").strip().lower()
                    if raw_scope in {"agent", "user"}:
                        scope = raw_scope
                        break
                if scope not in allowed_scopes:
                    continue
            if destroy_opensandbox_sandbox(leaf):
                destroyed += 1
    return destroyed


def _looks_like_backend_instance(obj: Any) -> bool:
    """Duck-type check: does the object expose the BackendProtocol surface?"""
    return all(hasattr(obj, m) for m in ("read", "write", "ls", "edit", "glob", "grep"))


def _build_s3(kwargs: dict[str, Any]) -> BackendProtocol:
    """S3-compatible backend (AWS S3, MinIO, custom S3-compatible stores).

    Always uses the bundled :class:`~octop_harness.backends.s3_backend.S3Backend`
    (boto3). That implementation speaks the deepagents 0.7 ``BackendProtocol``
    (``WriteResult`` / ``ReadResult`` / ``ls`` / ``glob`` / ``grep``). The
    third-party ``deepagents-backends`` S3 client stays on the 0.5/0.6 protocol
    and must not be selected here.

    Community path-style aliases (``s3_force_path_style`` / ``path_style``)
    are translated by :meth:`S3Config.from_kwargs`. Unknown keys go into
    ``extra`` instead of raising.

    For Alibaba Cloud OSS use ``type="oss"`` and for Huawei Cloud OBS use
    ``type="obs"`` — both have dedicated backends that use the official SDKs.
    """
    from octop_harness.backends.s3_backend import S3Backend as _S3Backend
    from octop_harness.backends.s3_backend import S3Config as _S3Config

    return _S3Backend(_S3Config.from_kwargs(**kwargs))


def _build_postgres(kwargs: dict[str, Any]) -> BackendProtocol:
    """Postgres workspace backend (bundled, deepagents 0.7).

    Specs may use a libpq ``connection_string`` / ``dsn`` or split fields.
    Unknown keys are dropped. The table is created on first use (``psycopg``
    required; install ``octop-harness[remote-backends]``).
    """
    from octop_harness.backends.postgres import PostgresBackend, PostgresConfig

    return PostgresBackend(PostgresConfig.from_kwargs(**kwargs))


def _build_cos(kwargs: dict[str, Any]) -> BackendProtocol:
    """Tencent Cloud COS backend (uses the official ``cos-python-sdk-v5``).

    Available via the ``octop-harness[cos]`` extra. We use the
    official Tencent SDK rather than boto3 to avoid the v4-signature /
    addressing-style pitfalls that hit S3-compatible client libraries.
    """
    try:
        from octop_harness.backends.cos_backend import CosBackend, CosConfig
    except ImportError as exc:
        raise ImportError(
            "COS backend requires the optional dependency 'cos-python-sdk-v5'. "
            "Install with: pip install 'octop-harness[cos]'.",
        ) from exc

    config = CosConfig(**kwargs)
    return CosBackend(config)


def _build_oss(kwargs: dict[str, Any]) -> BackendProtocol:
    """Alibaba Cloud OSS backend (uses the official ``oss2`` SDK).

    Available via the ``octop-harness[oss]`` extra. Uses oss2
    directly instead of boto3 to avoid S3 addressing-style compatibility issues.
    """
    try:
        from octop_harness.backends.oss_backend import OssBackend, OssConfig
    except ImportError as exc:
        raise ImportError(
            "OSS backend requires the optional dependency 'oss2'. Install with: pip install 'octop-harness[oss]'.",
        ) from exc

    config = OssConfig(**kwargs)
    return OssBackend(config)


def _build_obs(kwargs: dict[str, Any]) -> BackendProtocol:
    """Huawei Cloud OBS backend (uses the official ``esdk-obs-python`` SDK).

    Available via the ``octop-harness[obs]`` extra. Uses the Huawei
    SDK directly instead of boto3 to avoid S3 addressing-style compatibility issues.
    """
    try:
        from octop_harness.backends.obs_backend import ObsBackend, ObsConfig
    except ImportError as exc:
        raise ImportError(
            "OBS backend requires the optional dependency 'esdk-obs-python'. "
            "Install with: pip install 'octop-harness[obs]'.",
        ) from exc

    config = ObsConfig(**kwargs)
    return ObsBackend(config)


def _build_docker(
    kwargs: dict[str, Any],
    *,
    workspace_dir: str | Path | None,
) -> BackendProtocol:
    """Agent-scoped Docker sandbox (optional ``[docker]`` extra).

    File tools and ``execute`` run inside the container via the Docker SDK.
    Host ``workspace_dir`` holds sessions/memory; the same absolute path is the
    default in-container agent workspace (not bind-mounted). Optional
    ``volumes`` / ``workspace_path`` come from the spec dict.
    """
    from octop_harness.backends.docker_sandbox import DockerSandbox

    if "workspace_dir" not in kwargs and workspace_dir is not None:
        kwargs["workspace_dir"] = workspace_dir
    return DockerSandbox(**kwargs)


def _guest_workspace_from_resolve(
    kwargs: dict[str, Any],
    workspace_dir: str | Path | None,
) -> None:
    """Fill sandbox ``workspace_dir`` from resolve_backend when the spec omitted it."""
    if str(kwargs.get("workspace_dir") or "").strip():
        return
    if workspace_dir is None:
        return
    text = str(workspace_dir).strip()
    if text:
        kwargs["workspace_dir"] = text


def _build_opensandbox(
    kwargs: dict[str, Any],
    *,
    workspace_dir: str | Path | None,
) -> BackendProtocol:
    """Remote OpenSandbox (optional ``[opensandbox]`` extra).

    Creates a sandbox on construct; ``close()`` destroys it. File tools and
    ``execute`` run through the official ``opensandbox`` SDK. The guest
    workspace mirrors ``workspace_dir`` when one is supplied.
    """
    from octop_harness.backends.opensandbox_sandbox import OpenSandbox

    _guest_workspace_from_resolve(kwargs, workspace_dir)
    return OpenSandbox(**kwargs)


def _build_cubesandbox(
    kwargs: dict[str, Any],
    *,
    workspace_dir: str | Path | None = None,
) -> BackendProtocol:
    """Build a remote CubeSandbox using its optional SDK.

    ``workspace_backup`` (a nested backend spec such as ``{"type": "cos", ...}``)
    turns object storage into the durable copy of the sandbox workspace: it is
    restored into every freshly created sandbox and can be pushed back with
    ``CubeSandbox.archive_workspace()``. The storage prefix defaults to
    ``/cube-workspaces/<user>/<agent>`` so all replicas share one mirror.
    """
    from octop_harness.backends.cube_sandbox import CubeSandbox
    from octop_harness.backends.cube_workspace import default_workspace_prefix, workspace_backup_from_spec

    spec = dict(kwargs)
    _guest_workspace_from_resolve(spec, workspace_dir)
    backup_spec = spec.pop("workspace_backup", None)
    from octop_harness.backends.utils import guest_workspace_dir

    cube_scope = "agent"
    for key in ("sandbox_scope", "octop_scope"):
        raw_scope = str(spec.get(key) or "").strip().lower()
        if raw_scope in {"agent", "user"}:
            cube_scope = raw_scope
            break
    spec["octop_scope"] = cube_scope
    spec.pop("sandbox_scope", None)
    default_guest = guest_workspace_dir(
        workspace_dir=str(spec["workspace_dir"]) if spec.get("workspace_dir") else None,
    )
    backup_path = spec.pop("workspace_backup_path", default_guest)
    backup_prefix = spec.pop("workspace_backup_prefix", None)
    backup_max_files = spec.pop("workspace_backup_max_files", 5000)
    if backup_spec is None:
        if backup_prefix is not None or backup_max_files != 5000 or backup_path != default_guest:
            raise ValueError("workspace_backup_* options require a workspace_backup spec")
        return CubeSandbox(**spec)
    if "restore_workspace" in spec:
        raise ValueError("Pass either restore_workspace or workspace_backup, not both")
    user, agent = spec.get("octop_user"), spec.get("octop_agent")
    if not user or not agent:
        raise ValueError("workspace_backup requires octop_user and octop_agent")
    prefix = backup_prefix or default_workspace_prefix(str(user), str(agent), str(spec.get("octop_scope", "agent")))
    spec["workspace_backup"] = workspace_backup_from_spec(
        backup_spec,
        prefix=prefix,
        sandbox_dir=str(backup_path),
        max_files=int(backup_max_files),
    )
    return CubeSandbox(**spec)


def _build_e2b_compat(
    kwargs: dict[str, Any],
    *,
    workspace_dir: str | Path | None,
) -> BackendProtocol:
    """Build a remote E2B-compatible sandbox using its optional ``[e2b_compat]`` extra."""
    from octop_harness.backends.e2b_compat_sandbox import e2b_compat_backend_from_spec

    spec = dict(kwargs)
    _guest_workspace_from_resolve(spec, workspace_dir)
    return e2b_compat_backend_from_spec(spec)


__all__ = [
    "DEFAULT_BACKEND_SPEC",
    "EXECUTION_BACKEND_TYPES",
    "BackendWorkspace",
    "BubbledLocalShellBackend",
    "CubeSandbox",
    "E2BCompatSandbox",
    "HarnessLocalShellBackend",
    "MountedCompositeBackend",
    "ProbeResult",
    "anchor_at_backend_root",
    "cos_spec_to_s3_compat",
    "destroy_cube_sandbox",
    "destroy_e2b_compat_sandbox",
    "destroy_persistent_sandbox",
    "e2b_compat_spec_lifecycle",
    "e2b_compat_spec_scope",
    "probe_backend",
    "resolve_backend",
    "spec_has_ephemeral_sandbox",
    "spec_has_remote_sandbox",
    "spec_supports_execution",
]

from octop_harness.backends.bwrap_shell import BubbledLocalShellBackend
from octop_harness.backends.cube_sandbox import CubeSandbox, destroy_cube_sandbox
from octop_harness.backends.e2b_compat_sandbox import (
    E2BCompatSandbox,
    destroy_e2b_compat_sandbox,
    e2b_compat_spec_lifecycle,
    e2b_compat_spec_scope,
)
from octop_harness.backends.local_shell import HarnessLocalShellBackend
from octop_harness.backends.probe import ProbeResult, probe_backend
from octop_harness.backends.s3_backend import cos_spec_to_s3_compat
from octop_harness.backends.utils import anchor_at_backend_root
from octop_harness.backends.workspace import BackendWorkspace
