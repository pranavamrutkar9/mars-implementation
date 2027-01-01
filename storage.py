from __future__ import annotations

from pathlib import Path
import sqlite3

from models import ResearchReport


class ResearchHistoryStore:
    """SQLite persistence layer for completed research sessions."""

    def __init__(self, db_path: str | Path = "research_history.db") -> None:
        self.db_path = Path(db_path)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS research_sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    topic TEXT NOT NULL,
                    depth TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    duration_seconds REAL NOT NULL,
                    total_tokens INTEGER NOT NULL,
                    estimated_cost_usd REAL NOT NULL,
                    critic_score INTEGER NOT NULL,
                    report_markdown TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def save_session(self, report: ResearchReport) -> int:
        """Persist a ResearchReport and return its assigned database session ID."""
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO research_sessions (
                    topic,
                    depth,
                    created_at,
                    duration_seconds,
                    total_tokens,
                    estimated_cost_usd,
                    critic_score,
                    report_markdown,
                    payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    report.topic,
                    report.depth.value,
                    report.created_at,
                    report.total_duration_seconds,
                    report.usage.total_tokens,
                    report.usage.estimated_cost_usd,
                    report.critique.score,
                    report.report_markdown,
                    report.model_dump_json(),
                ),
            )
            conn.commit()
            session_id = int(cursor.lastrowid)
            report.session_id = session_id
            return session_id

    def list_sessions(self, limit: int = 50) -> list[dict]:
        """Return recent research session summaries ordered newest first."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    id,
                    topic,
                    depth,
                    created_at,
                    duration_seconds,
                    total_tokens,
                    estimated_cost_usd,
                    critic_score
                FROM research_sessions
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_session(self, session_id: int) -> ResearchReport | None:
        """Retrieve a full ResearchReport by session ID."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, payload_json FROM research_sessions WHERE id = ?",
                (session_id,),
            ).fetchone()
        if row is None:
            return None
        report = ResearchReport.model_validate_json(row["payload_json"])
        report.session_id = int(row["id"])
        return report

    def delete_session(self, session_id: int) -> bool:
        """Delete a stored session by ID and return True if a row was removed."""
        with self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM research_sessions WHERE id = ?",
                (session_id,),
            )
            conn.commit()
            return cursor.rowcount > 0
