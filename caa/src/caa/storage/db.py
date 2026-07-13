"""SQLite-backed session store for per-chat workflow state.

Only one JSON payload is stored per chat ID, which keeps the implementation
simple but makes the store unsuitable for analytics or audit queries by itself.
That is intentional: long-form history belongs in the event log, not in this
table.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from caa.schemas import SessionState


class SessionStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                create table if not exists sessions (
                    chat_id text primary key,
                    payload text not null
                )
                """
            )

    def load(self, chat_id: str) -> SessionState | None:
        with self._connect() as conn:
            row = conn.execute(
                "select payload from sessions where chat_id = ?",
                (chat_id,),
            ).fetchone()
        if row is None:
            return None
        return SessionState.model_validate_json(row[0])

    def save(self, state: SessionState) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                insert into sessions(chat_id, payload) values(?, ?)
                on conflict(chat_id) do update set payload = excluded.payload
                """,
                (state.chat_id, state.model_dump_json()),
            )

    def delete(self, chat_id: str) -> int:
        with self._connect() as conn:
            cursor = conn.execute("delete from sessions where chat_id = ?", (chat_id,))
            return int(cursor.rowcount or 0)
