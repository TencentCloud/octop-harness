"""Sync packaged built-in skills and agents into the workspace via :class:`BackendWorkspace`."""

from __future__ import annotations

import logging
import re
import sys
from dataclasses import dataclass, field
from importlib import resources
from importlib.resources.abc import Traversable
from typing import TYPE_CHECKING

import yaml

from octop_harness.backends.workspace import DEFAULT_AGENTS_DIR, DEFAULT_BUILTIN_SKILLS_DIR

if TYPE_CHECKING:
    from octop_harness.backends.workspace import BackendWorkspace

logger = logging.getLogger(__name__)

VERSION_FILE = ".version"
BUILTIN_SKILLS_PACKAGE = "octop_harness.builtin.skills"
BUILTIN_AGENTS_PACKAGE = "octop_harness.builtin.agents"

# compatibility frontmatter tokens (lowercase) mapped to sys.platform values.
_COMPATIBILITY_PLATFORMS = {
    "linux": "linux",
    "macos": "darwin",
    "darwin": "darwin",
    "windows": "win32",
    "win32": "win32",
}
_COMPATIBILITY_TOKEN_RE = re.compile("|".join(sorted(_COMPATIBILITY_PLATFORMS, key=len, reverse=True)))

# sys.platform values the compatibility field can describe.
_KNOWN_PLATFORMS = frozenset(_COMPATIBILITY_PLATFORMS.values())
_FRONTMATTER_RE = re.compile(r"\A---\r?\n(.*?)\r?\n---", re.DOTALL)


@dataclass
class SeedAgentsResult:
    """Outcome of seeding packaged agent markdown into the workspace."""

    created: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    overwritten: list[str] = field(default_factory=list)
    fallback: list[str] = field(default_factory=list)


def sync_builtin_skills_to_backend(
    workspace: BackendWorkspace,
    agent_version: str,
    *,
    language: str = "en",
    target_dir: str | None = None,
    platform: str | None = None,
) -> tuple[bool, list[str]]:
    """Copy packaged built-in skills into the workspace backend.

    Args:
        workspace: Scoped workspace facade (all writes go through it).
        agent_version: Package version used as cache key.
        language: Language code (``"en"`` / ``"zh"``).  When the
            language subdirectory does not exist, falls back to ``"en"``
            and records the fallback paths.

            When *language* is not ``"en"``, implements **file-level
            fallback**: the ``"en"`` tree is copied first, then
            *language* files are overlaid on top.  This allows
            ``zh/`` to contain only translated ``SKILL.md`` files while
            inheriting supplemental files (``templates/``,
            ``references/``, ``.sh`` scripts, etc.) from ``en/``.
        target_dir: Relative directory under ``workspace_dir``; defaults to
            ``DEFAULT_BUILTIN_SKILLS_DIR``.
        platform: ``sys.platform`` value used to keep skills whose
            ``compatibility`` frontmatter excludes this platform out of the
            workspace (a macOS-only skill in a Linux workspace is dead weight
            the model still sees). Defaults to the current interpreter.

    Returns:
        ``(synced, fallback_paths)`` where *fallback_paths* lists the
        workspace paths served from the ``"en"`` fallback.

        Note: when *language* directory exists but only contains a
        subset of files (the normal case for ``zh/``), individual
        missing files are silently filled from ``en/`` and are **not**
        recorded in *fallback_paths*.  Only the case where the entire
        language directory is absent populates *fallback_paths*.
    """
    root = target_dir or DEFAULT_BUILTIN_SKILLS_DIR
    resolved_platform = platform or sys.platform
    fallback_paths: list[str] = []
    try:
        if _is_up_to_date(workspace, root, agent_version):
            return False, []

        package_root: Traversable = resources.files(BUILTIN_SKILLS_PACKAGE)

        if language == "en":
            # Simple case: just copy "en".
            _copy_tree_to_workspace(
                workspace,
                package_root.joinpath("en"),
                root,
                platform=resolved_platform,
            )
            workspace.write_text(f"{root}/{VERSION_FILE}", agent_version, force=True)
            return True, []

        # File-level merge: copy "en" first, then overlay "language".
        lang_dir = package_root.joinpath(language)
        try:
            list(lang_dir.iterdir())
            has_language = True
        except (FileNotFoundError, TypeError, OSError):
            has_language = False

        # Always start with "en" as the base.
        en_dir = package_root.joinpath("en")
        _copy_tree_to_workspace(workspace, en_dir, root, platform=resolved_platform)

        if has_language:
            # Overlay "language" files on top of "en".
            _copy_tree_to_workspace(workspace, lang_dir, root, platform=resolved_platform)
        else:
            # No language directory at all -> record all paths as fallback.
            fallback_paths.extend(_collect_skill_paths(en_dir, root, platform=resolved_platform))

        workspace.write_text(f"{root}/{VERSION_FILE}", agent_version, force=True)
        return True, fallback_paths
    except (OSError, ModuleNotFoundError):
        logger.warning(
            "Failed to sync built-in skills to %s; agent will continue without them.",
            root,
            exc_info=True,
        )
        return False, []


def _collect_skill_paths(lang_dir: Traversable, dest_root: str, *, platform: str | None = None) -> list[str]:
    """Return workspace paths for every file under *lang_dir*."""
    out: list[str] = []
    for entry in lang_dir.iterdir():
        if entry.name.startswith(("__", ".")):
            continue
        if not entry.is_dir():
            continue
        if platform is not None and not _skill_supports_platform(entry, platform):
            continue
        _collect_paths_recursive(entry, f"{dest_root}/{entry.name}", out)
    return out


def _collect_paths_recursive(source: Traversable, dest_prefix: str, out: list[str]) -> None:
    """Recursively collect workspace paths into *out*."""
    for entry in source.iterdir():
        if entry.name.startswith(("__", ".")):
            continue
        if entry.is_dir():
            _collect_paths_recursive(entry, f"{dest_prefix}/{entry.name}", out)
        else:
            out.append(f"{dest_prefix}/{entry.name}")


def _is_up_to_date(workspace: BackendWorkspace, target_dir: str, agent_version: str) -> bool:
    version_path = f"{target_dir}/{VERSION_FILE}"
    if not workspace.exists(version_path):
        return False
    existing = workspace.read_text(version_path)
    if existing is None:
        return False
    return existing.strip() == agent_version


def _copy_tree_to_workspace(
    workspace: BackendWorkspace,
    source: Traversable,
    dest_dir: str,
    *,
    platform: str | None = None,
) -> None:
    """Recursively write a packaged Traversable tree through *workspace*.

    *platform* applies to the top level only: each entry there is a skill
    directory, and one whose ``compatibility`` excludes the platform is left
    out. Nested calls drop the filter so a skipped tree is never half-copied.
    """
    for entry in source.iterdir():
        if entry.name.startswith(("__", ".")):
            continue
        entry_path = f"{dest_dir}/{entry.name}"
        if entry.is_dir():
            if platform is not None and not _skill_supports_platform(entry, platform):
                logger.debug("Skipping built-in skill %s: not compatible with %s", entry.name, platform)
                continue
            _copy_tree_to_workspace(workspace, entry, entry_path)
        else:
            workspace.write_text(entry_path, entry.read_text(encoding="utf-8"), force=True)


def _skill_supports_platform(skill_dir: Traversable, platform: str) -> bool:
    """True when a skill's ``compatibility`` frontmatter allows *platform*.

    A skill that declares nothing, or whose value names no known platform, is
    kept: this filters skills that say where they run, it is not a gate on all
    of them.
    """
    declared = _skill_compatibility(skill_dir)
    if declared is None or platform not in _KNOWN_PLATFORMS:
        return True
    tokens = {_COMPATIBILITY_PLATFORMS[token] for token in _COMPATIBILITY_TOKEN_RE.findall(declared.lower())}
    return not tokens or platform in tokens


def _skill_compatibility(skill_dir: Traversable) -> str | None:
    """Return the skill's raw ``compatibility`` frontmatter value, if any."""
    try:
        text = skill_dir.joinpath("SKILL.md").read_text(encoding="utf-8")
    except (FileNotFoundError, OSError):
        return None
    match = _FRONTMATTER_RE.match(text)
    if match is None:
        return None
    try:
        data = yaml.safe_load(match.group(1))
    except yaml.YAMLError:
        return None
    if not isinstance(data, dict):
        return None
    value = data.get("compatibility")
    return None if value is None else str(value)


def seed_builtin_agents_to_workspace(
    workspace: BackendWorkspace,
    *,
    language: str = "en",
    target_dir: str | None = None,
    overwrite: bool = False,
) -> SeedAgentsResult:
    """Copy packaged built-in agent markdown into ``agents/`` (idempotent).

    Existing files are left untouched unless ``overwrite=True``.
    When *language* is not found, falls back to ``"en"`` and records
    fallback paths in ``result.fallback``.
    """
    root = target_dir or DEFAULT_AGENTS_DIR
    result = SeedAgentsResult()
    try:
        package_root: Traversable = resources.files(BUILTIN_AGENTS_PACKAGE)
        lang_dir = package_root.joinpath(language)

        try:
            list(lang_dir.iterdir())
        except (FileNotFoundError, TypeError, OSError):
            logger.warning(
                "Built-in agents language %r not found, falling back to 'en'",
                language,
            )
            lang_dir = package_root.joinpath("en")
            # Collect fallback paths.
            for entry in lang_dir.iterdir():
                if entry.name.startswith(("__", ".", "README")):
                    continue
                if entry.is_file() and entry.name.endswith(".md"):
                    result.fallback.append(f"{root}/{entry.name}")

        _seed_tree_to_workspace(workspace, lang_dir, root, overwrite=overwrite, result=result)
    except (OSError, ModuleNotFoundError):
        logger.warning(
            "Failed to seed built-in agents to %s; agent will continue without them.",
            root,
            exc_info=True,
        )
    return result


def _seed_tree_to_workspace(
    workspace: BackendWorkspace,
    source: Traversable,
    dest_dir: str,
    *,
    overwrite: bool,
    result: SeedAgentsResult,
) -> None:
    for entry in source.iterdir():
        if entry.name.startswith("__"):
            continue
        entry_path = f"{dest_dir}/{entry.name}"
        if entry.is_dir():
            _seed_tree_to_workspace(workspace, entry, entry_path, overwrite=overwrite, result=result)
            continue
        exists = workspace.exists(entry_path)
        resolved = workspace.resolve_path(entry_path)
        if exists and not overwrite:
            result.skipped.append(resolved)
            continue
        workspace.write_text(entry_path, entry.read_text(encoding="utf-8"), force=True)
        if exists:
            result.overwritten.append(resolved)
        else:
            result.created.append(resolved)


__all__ = ["SeedAgentsResult", "seed_builtin_agents_to_workspace", "sync_builtin_skills_to_backend"]
