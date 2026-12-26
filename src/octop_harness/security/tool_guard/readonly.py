"""Conservative read-only shell classification for smart approval.

A command qualifies only when it is a single simple invocation of a known
read-only program. Anything with shell syntax that could chain, redirect,
substitute, or assign is rejected, so an unrecognised shape falls back to
asking a person instead of guessing.
"""

from __future__ import annotations

import shlex

# Programs whose normal form only reads. ``find`` and ``sort`` are handled
# separately because they have write modes.
_READONLY_PROGRAMS = frozenset(
    {
        "ls",
        "cat",
        "head",
        "tail",
        "wc",
        "pwd",
        "rg",
        "grep",
        "stat",
        "file",
        "du",
        "df",
        "echo",
        "printf",
        "which",
        "type",
    }
)

# Read-only ``git`` subcommands. Branch/tag/stash management is excluded:
# those create, move, or delete refs.
_READONLY_GIT_SUBCOMMANDS = frozenset(
    {
        "status",
        "log",
        "diff",
        "show",
        "ls-files",
        "rev-parse",
        "blame",
        "grep",
    }
)

# Flags that turn an otherwise read-only program into a writer.
_WRITE_FLAGS = frozenset({"-o", "--output", "--in-place", "-i"})

# ``find`` actions that mutate or execute.
_FIND_WRITE_ACTIONS = frozenset(
    {"-delete", "-exec", "-execdir", "-ok", "-okdir", "-fls", "-fprint", "-fprint0", "-fprintf"}
)

_SHELL_METACHARS = frozenset(";&|<>`$(){}[]*?~\n\r")


def _has_shell_syntax(command: str) -> bool:
    return any(char in _SHELL_METACHARS for char in command)


def is_readonly_shell_command(command: object) -> bool:
    """Return True when *command* is plainly a single read-only invocation."""
    if not isinstance(command, str):
        return False
    text = command.strip()
    if not text or _has_shell_syntax(text):
        return False
    try:
        parts = shlex.split(text)
    except ValueError:
        return False
    if not parts:
        return False
    head, args = parts[0], parts[1:]
    # Environment assignment (``FOO=bar ls``) or a path-qualified program is
    # not the plain form this classifier promises to recognise.
    if "=" in head or "/" in head or any(flag in _WRITE_FLAGS for flag in args):
        return False
    readonly = head in _READONLY_PROGRAMS
    if head == "git":
        readonly = bool(args) and args[0] in _READONLY_GIT_SUBCOMMANDS
    elif head == "find":
        readonly = not any(flag in _FIND_WRITE_ACTIONS for flag in args)
    elif head == "sort":
        readonly = not any(flag.startswith("--output") for flag in args)
    return readonly


__all__ = ["is_readonly_shell_command"]
