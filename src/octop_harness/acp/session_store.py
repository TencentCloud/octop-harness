"""Keep inbound ACP session records on disk so a restarted agent can list and resume them.

One JSON file per session. The conversation itself stays in the harness
checkpoint; this only stores what the ACP layer needs to find it again.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from pathlib import Path
from typing import Any
from uuid import uuid4

logger = logging.getLogger(__name__)

_SESSION_ID = re.compile(r"^[A-Za-z0-9_\-]{1,128}$")


def is_storable_session_id(session_id: str) -> bool:
    """True when ``session_id`` is safe to use as a file name."""
    return bool(_SESSION_ID.match(session_id))


class ACPSessionStore:
    def __init__(self, root: str | Path) -> None:
        self._root = Path(root)

    def _path(self, session_id: str) -> Path | None:
        if not is_storable_session_id(session_id):
            return None
        return self._root / f"{session_id}.json"

    def load(self, session_id: str) -> dict[str, Any] | None:
        path = self._path(session_id)
        if path is None:
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except (OSError, ValueError):
            logger.warning("ACP session record unreadable: %s", path, exc_info=True)
            return None
        return data if isinstance(data, dict) else None

    def save(self, session_id: str, record: dict[str, Any]) -> None:
        path = self._path(session_id)
        if path is None:
            return
        try:
            self._root.mkdir(parents=True, exist_ok=True)
            # A unique temp name keeps two agent processes from sharing one partial file.
            temporary = path.with_name(f"{path.name}.{uuid4().hex}.tmp")
            temporary.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
            os.replace(temporary, path)
        except OSError:
            logger.warning("ACP session record not saved: %s", path, exc_info=True)

    def records(self) -> list[dict[str, Any]]:
        try:
            paths = sorted(self._root.glob("*.json"))
        except OSError:
            return []
        records: list[dict[str, Any]] = []
        for path in paths:
            record = self.load(path.stem)
            if record is not None:
                record.setdefault("sessionId", path.stem)
                records.append(record)
        return records

    async def aload(self, session_id: str) -> dict[str, Any] | None:
        return await asyncio.to_thread(self.load, session_id)

    async def asave(self, session_id: str, record: dict[str, Any]) -> None:
        await asyncio.to_thread(self.save, session_id, record)

    async def arecords(self) -> list[dict[str, Any]]:
        return await asyncio.to_thread(self.records)
