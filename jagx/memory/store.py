"""SQLite memory store with explicit consent and strict user scoping.

This module is deliberately separate from the model training data pipeline.
It does not ingest conversations automatically or feed saved memories to training.
"""
from __future__ import annotations

import json
import re
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

_WORD_RE = re.compile(r"[a-z0-9]{2,}", re.IGNORECASE)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(value: datetime) -> str:
    if value.tzinfo is None:
        raise ValueError("timestamps must be timezone-aware")
    return value.astimezone(timezone.utc).isoformat()


@dataclass(frozen=True)
class MemoryRecord:
    memory_id: str
    user_id: str
    content: str
    source: str
    created_at: str
    expires_at: str | None


class MemoryStore:
    """Local SQLite store. Callers must authenticate user_id server-side."""

    def __init__(self, database: str | Path) -> None:
        self.database = Path(database)
        self.database.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute(
                """CREATE TABLE IF NOT EXISTS memories (
                    memory_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    content TEXT NOT NULL,
                    source TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    expires_at TEXT
                )"""
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_memories_user_created "
                "ON memories(user_id, created_at DESC)"
            )

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.database), timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    @staticmethod
    def _record(row: sqlite3.Row) -> MemoryRecord:
        return MemoryRecord(**dict(row))

    def add(
        self,
        *,
        user_id: str,
        content: str,
        consent: bool,
        source: str = "user_provided",
        ttl_days: int | None = None,
    ) -> MemoryRecord:
        if consent is not True:
            raise PermissionError("explicit user consent is required to save memory")
        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("user_id must be non-empty")
        if not isinstance(content, str) or not content.strip() or len(content) > 20_000:
            raise ValueError("content must contain 1 to 20000 characters")
        if not isinstance(source, str) or not source.strip() or len(source) > 80:
            raise ValueError("source must contain 1 to 80 characters")
        if ttl_days is not None and (not isinstance(ttl_days, int) or not 1 <= ttl_days <= 3650):
            raise ValueError("ttl_days must be between 1 and 3650")
        created = _now()
        expires = _iso(created + timedelta(days=ttl_days)) if ttl_days else None
        record = MemoryRecord(
            memory_id=str(uuid.uuid4()), user_id=user_id, content=content.strip(),
            source=source.strip(), created_at=_iso(created), expires_at=expires,
        )
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO memories(memory_id,user_id,content,source,created_at,expires_at) "
                "VALUES(?,?,?,?,?,?)",
                (record.memory_id, record.user_id, record.content, record.source,
                 record.created_at, record.expires_at),
            )
        return record

    def search(self, *, user_id: str, query: str, limit: int = 5) -> list[MemoryRecord]:
        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("user_id must be non-empty")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be non-empty")
        if not isinstance(limit, int) or not 1 <= limit <= 50:
            raise ValueError("limit must be between 1 and 50")
        terms = set(_WORD_RE.findall(query.lower()))
        if not terms:
            return []
        now = _iso(_now())
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM memories WHERE user_id=? AND (expires_at IS NULL OR expires_at>?) "
                "ORDER BY created_at DESC LIMIT 500", (user_id, now)
            ).fetchall()
        ranked: list[tuple[float, str, MemoryRecord]] = []
        for row in rows:
            record = self._record(row)
            words = set(_WORD_RE.findall(record.content.lower()))
            overlap = len(terms & words)
            if overlap:
                score = overlap / max(1, len(terms))
                ranked.append((score, record.created_at, record))
        ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [item[2] for item in ranked[:limit]]

    def delete(self, *, user_id: str, memory_id: str) -> bool:
        with self._connect() as conn:
            result = conn.execute(
                "DELETE FROM memories WHERE user_id=? AND memory_id=?",
                (user_id, memory_id),
            )
        return result.rowcount > 0

    def export(self, *, user_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM memories WHERE user_id=? ORDER BY created_at ASC",
                (user_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def prune_expired(self) -> int:
        with self._connect() as conn:
            result = conn.execute(
                "DELETE FROM memories WHERE expires_at IS NOT NULL AND expires_at<=?",
                (_iso(_now()),),
            )
        return result.rowcount
