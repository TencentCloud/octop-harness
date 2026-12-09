"""Apply ACP session config options without silent model fallbacks.

The client only sets values the agent actually advertised in ``configOptions``.
The model is applied before the thinking level because changing the model can
change the thinking-level directory.  Every setter response is checked against
the requested value; an unsupported option, value, or a mismatched
``currentValue`` raises :class:`ACPSessionConfigError`.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from typing import Any

from octop_harness.acp.models import ACPSessionError

ConfigValue = str | bool

_THINKING_IDS = ("thought_level", "thinking_level")


class ACPSessionConfigError(ACPSessionError):
    """The agent rejected, omitted, or did not apply a requested session option."""

    def __init__(
        self,
        message: str,
        *,
        runner: str | None = None,
        session_id: str | None = None,
        config_id: str | None = None,
        value: ConfigValue | None = None,
    ) -> None:
        super().__init__(message, runner=runner)
        self.session_id = session_id
        self.config_id = config_id
        self.value = value


def config_options_from_session(response: Any) -> tuple[Any, ...]:
    """Return the config options carried by a new/load/resume/update response."""
    raw = getattr(response, "config_options", None)
    if raw is None:
        return ()
    return tuple(item for item in raw if item is not None)


def validate_desired_config(desired: Mapping[str, ConfigValue]) -> None:
    """Reject malformed values and options owned by the existing mode path."""
    for key, value in desired.items():
        if not isinstance(key, str) or not key.strip():
            raise ACPSessionConfigError("session_config_options contains an empty config id")
        if key == "mode":
            raise ACPSessionConfigError(
                "session_config_options must not contain 'mode'; use session_mode / set_session_mode instead",
                config_id=key,
            )
        if not isinstance(value, bool) and not isinstance(value, str):
            raise ACPSessionConfigError(
                f"session_config_options[{key!r}] must be a string or boolean",
                config_id=key,
            )


def desired_config_satisfied(options: Sequence[Any], desired: Mapping[str, ConfigValue]) -> bool:
    """True when every requested value is already the agent's current value."""
    validate_desired_config(desired)
    if not desired:
        return True
    if not options:
        return False
    for config_id, value in desired.items():
        option = _find_option(options, config_id)
        if option is None or _current_value(option) != value:
            return False
    return True


async def apply_session_config_options(
    conn: Any,
    *,
    session_id: str,
    desired: Mapping[str, ConfigValue],
    initial_options: Sequence[Any] = (),
    runner: str = "",
    timeout: float = 30.0,
) -> tuple[Any, ...]:
    """Apply ``desired`` and return the agent's full updated option directory.

    ``desired`` is empty: no request is sent, preserving the pre-change behavior.
    ``desired`` is non-empty but the agent exposes no options: explicit error.
    """
    validate_desired_config(desired)
    current = tuple(initial_options)
    if not desired:
        return current
    if not current:
        raise ACPSessionConfigError(
            f"ACP runner {runner or '<unknown>'!r} did not expose configOptions; cannot apply session_config_options",
            runner=runner,
            session_id=session_id,
        )

    ordered = _ordered_config_ids(current, desired)
    for config_id in ordered:
        value = desired[config_id]
        option = _find_option(current, config_id)
        if option is None:
            raise ACPSessionConfigError(
                f"ACP config option {config_id!r} is not offered for session {session_id}; "
                f"available: {_available_ids(current)}",
                runner=runner,
                session_id=session_id,
                config_id=config_id,
            )
        if _option_category(option) == "mode":
            raise ACPSessionConfigError(
                f"ACP config option {config_id!r} is a mode option; use set_session_mode instead",
                runner=runner,
                session_id=session_id,
                config_id=config_id,
            )
        _validate_value(option, config_id, value, runner=runner, session_id=session_id)

        try:
            response = await asyncio.wait_for(
                conn.set_config_option(
                    config_id=config_id,
                    session_id=session_id,
                    value=value,
                ),
                timeout=timeout,
            )
        except TimeoutError as exc:
            raise ACPSessionConfigError(
                f"ACP set_config_option {config_id}={value!r} timed out after {timeout:.1f}s for session {session_id}",
                runner=runner,
                session_id=session_id,
                config_id=config_id,
                value=value,
            ) from exc
        except Exception as exc:
            raise ACPSessionConfigError(
                f"ACP set_config_option {config_id}={value!r} failed for session {session_id}: {exc}",
                runner=runner,
                session_id=session_id,
                config_id=config_id,
                value=value,
            ) from exc

        if response is None:
            raise ACPSessionConfigError(
                f"ACP set_config_option {config_id}={value!r} returned no response for session {session_id}",
                runner=runner,
                session_id=session_id,
                config_id=config_id,
                value=value,
            )
        updated = config_options_from_session(response)
        if not updated:
            raise ACPSessionConfigError(
                f"ACP set_config_option {config_id}={value!r} returned no configOptions; "
                "cannot verify the applied value",
                runner=runner,
                session_id=session_id,
                config_id=config_id,
                value=value,
            )
        actual_option = _find_option(updated, config_id)
        if actual_option is None:
            raise ACPSessionConfigError(
                f"ACP config option {config_id!r} disappeared after setting {value!r}; "
                f"available: {_available_ids(updated)}",
                runner=runner,
                session_id=session_id,
                config_id=config_id,
                value=value,
            )
        actual = _current_value(actual_option)
        if actual != value:
            raise ACPSessionConfigError(
                f"ACP config option {config_id!r} reported currentValue {actual!r}, expected {value!r}",
                runner=runner,
                session_id=session_id,
                config_id=config_id,
                value=value,
            )
        current = updated
    return current


def _ordered_config_ids(options: Sequence[Any], desired: Mapping[str, ConfigValue]) -> list[str]:
    keys = list(desired)
    indexed = list(enumerate(keys))

    def sort_key(item: tuple[int, str]) -> tuple[int, int]:
        index, config_id = item
        option = _find_option(options, config_id)
        priority = 2 if option is None else _priority(option, config_id)
        return priority, index

    return [config_id for _, config_id in sorted(indexed, key=sort_key)]


def _priority(option: Any, config_id: str) -> int:
    category = _option_category(option)
    if config_id == "model" or category == "model":
        return 0
    if config_id in _THINKING_IDS or category in _THINKING_IDS:
        return 1
    return 2


def _find_option(options: Sequence[Any], config_id: str) -> Any | None:
    for option in options:
        if _option_id(option) == config_id:
            return option
    return None


def _available_ids(options: Sequence[Any]) -> str:
    ids = sorted({_option_id(option) for option in options if _option_id(option)})
    return ", ".join(ids) if ids else "(none)"


def _option_id(option: Any) -> str:
    raw = getattr(option, "id", "")
    return raw if isinstance(raw, str) else ""


def _option_type(option: Any) -> str:
    raw = getattr(option, "type", "")
    if isinstance(raw, str) and raw:
        return raw
    return "select" if getattr(option, "options", None) is not None else ""


def _option_category(option: Any) -> str:
    raw = getattr(option, "category", "")
    return raw if isinstance(raw, str) else ""


def _current_value(option: Any) -> ConfigValue | None:
    raw = getattr(option, "current_value", None)
    if isinstance(raw, (bool, str)):
        return raw
    return None


def _select_values(option: Any) -> list[str]:
    raw = getattr(option, "options", None)
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        return []
    values: list[str] = []
    for item in raw:
        value = getattr(item, "value", None)
        if isinstance(value, str):
            values.append(value)
            continue
        nested = getattr(item, "options", None)
        if isinstance(nested, Sequence) and not isinstance(nested, (str, bytes)):
            values.extend(_select_values_from_items(nested))
    return values


def _select_values_from_items(items: Sequence[Any]) -> list[str]:
    values: list[str] = []
    for item in items:
        value = getattr(item, "value", None)
        if isinstance(value, str):
            values.append(value)
    return values


def _validate_value(
    option: Any,
    config_id: str,
    value: ConfigValue,
    *,
    runner: str,
    session_id: str,
) -> None:
    kind = _option_type(option)
    if kind == "boolean":
        if not isinstance(value, bool):
            raise ACPSessionConfigError(
                f"ACP config option {config_id!r} is boolean; got {value!r}",
                runner=runner,
                session_id=session_id,
                config_id=config_id,
                value=value,
            )
        return
    if kind == "select":
        if not isinstance(value, str):
            raise ACPSessionConfigError(
                f"ACP config option {config_id!r} is a select; got {value!r}",
                runner=runner,
                session_id=session_id,
                config_id=config_id,
                value=value,
            )
        allowed = _select_values(option)
        if value not in allowed:
            raise ACPSessionConfigError(
                f"ACP config option {config_id!r} does not offer {value!r}; allowed: {', '.join(allowed) or '(none)'}",
                runner=runner,
                session_id=session_id,
                config_id=config_id,
                value=value,
            )
        return
    raise ACPSessionConfigError(
        f"ACP config option {config_id!r} has unsupported type {kind!r}",
        runner=runner,
        session_id=session_id,
        config_id=config_id,
        value=value,
    )
