"""SQLite-трекер с независимой историей каждого сеанса."""

from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "artifacts" / "experiments.db"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ExperimentTracker:
    def __init__(self, db_path: Path | str | None = None) -> None:
        self.db_path = Path(db_path or os.getenv("AUTOLAB_DB_PATH") or DEFAULT_DB_PATH)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect(write=True) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS experiments (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, task_name TEXT NOT NULL,
                    parent_run_id INTEGER, hypothesis TEXT NOT NULL, code TEXT NOT NULL,
                    status TEXT NOT NULL, metric_name TEXT, score REAL, delta REAL DEFAULT 0.0,
                    error_text TEXT, duration_sec REAL DEFAULT 0.0, created_at TEXT NOT NULL,
                    session_id TEXT NOT NULL DEFAULT 'legacy'
                )
            """)
            columns = {row["name"] for row in conn.execute("PRAGMA table_info(experiments)")}
            if "session_id" not in columns:
                conn.execute("ALTER TABLE experiments ADD COLUMN session_id TEXT NOT NULL DEFAULT 'legacy'")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY, task_name TEXT NOT NULL, metric_name TEXT NOT NULL,
                    mode TEXT NOT NULL, created_at TEXT NOT NULL, state TEXT NOT NULL DEFAULT 'open',
                    final_run_id INTEGER, test_score REAL, test_error TEXT
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS experiments_by_session
                ON experiments(task_name, session_id, id)
            """)

    @contextmanager
    def _connect(self, *, write: bool = False):
        conn = sqlite3.connect(self.db_path, timeout=15)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                if write:
                    conn.execute("BEGIN IMMEDIATE")
                yield conn
        finally:
            conn.close()

    def create_session(self, task_name: str, metric_name: str, mode: str) -> str:
        session_id = uuid4().hex
        with self._connect(write=True) as conn:
            conn.execute(
                "INSERT INTO sessions(id, task_name, metric_name, mode, created_at) VALUES (?, ?, ?, ?, ?)",
                (session_id, task_name, metric_name, mode, _now()),
            )
        return session_id

    @staticmethod
    def _session(conn: sqlite3.Connection, task_name: str, session_id: str) -> sqlite3.Row:
        row = conn.execute(
            "SELECT * FROM sessions WHERE id = ? AND task_name = ?", (session_id, task_name)
        ).fetchone()
        if row is None:
            raise ValueError("Сеанс не найден.")
        return row

    def get_session(self, task_name: str, session_id: str) -> dict[str, Any]:
        with self._connect() as conn:
            return dict(self._session(conn, task_name, session_id))

    def list_sessions(self, task_name: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM sessions WHERE task_name = ? ORDER BY created_at DESC", (task_name,)
            ).fetchall()
        return [dict(row) for row in rows]

    @staticmethod
    def _best(conn: sqlite3.Connection, task_name: str, session_id: str) -> sqlite3.Row | None:
        return conn.execute(
            """SELECT * FROM experiments
               WHERE task_name = ? AND session_id = ? AND status = 'success' AND score IS NOT NULL
               ORDER BY score DESC, id ASC LIMIT 1""",
            (task_name, session_id),
        ).fetchone()

    def log_run(
        self, task_name: str, hypothesis: str, code: str, status: str,
        metric_name: str | None = None, score: float | None = None,
        error_text: str | None = None, duration_sec: float = 0.0,
        parent_run_id: int | None = None, *, session_id: str = "legacy",
    ) -> dict[str, Any]:
        with self._connect(write=True) as conn:
            if session_id != "legacy":
                session = self._session(conn, task_name, session_id)
                if session["state"] != "open" or metric_name != session["metric_name"]:
                    raise ValueError("Сеанс закрыт или указана другая метрика.")
                if parent_run_id is not None and not conn.execute(
                    "SELECT 1 FROM experiments WHERE id = ? AND session_id = ?",
                    (parent_run_id, session_id),
                ).fetchone():
                    raise ValueError("Родительский запуск должен принадлежать этому сеансу.")
            best = self._best(conn, task_name, session_id)
            prev_score = best["score"] if best else None
            delta = score - prev_score if score is not None and prev_score is not None else 0.0
            run_id = conn.execute(
                """INSERT INTO experiments
                   (task_name, session_id, parent_run_id, hypothesis, code, status,
                    metric_name, score, delta, error_text, duration_sec, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (task_name, session_id, parent_run_id, hypothesis, code, status,
                 metric_name, score, delta, error_text, duration_sec, _now()),
            ).lastrowid
        return {"run_id": run_id, "status": status, "metric_name": metric_name, "score": score, "delta": delta}

    def get_history(self, task_name: str, session_id: str = "legacy") -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """SELECT id, task_name, session_id, parent_run_id, hypothesis, status, metric_name,
                          score, delta, error_text, duration_sec, created_at
                   FROM experiments WHERE task_name = ? AND session_id = ? ORDER BY id""",
                (task_name, session_id),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_best_run(self, task_name: str, session_id: str = "legacy") -> dict[str, Any] | None:
        with self._connect() as conn:
            row = self._best(conn, task_name, session_id)
        return dict(row) if row else None

    def claim_final(self, task_name: str, session_id: str) -> dict[str, Any]:
        with self._connect(write=True) as conn:
            session = self._session(conn, task_name, session_id)
            best = self._best(conn, task_name, session_id)
            if session["state"] != "open" or best is None:
                raise ValueError("Сеанс уже закрывается или в нём нет успешного запуска.")
            conn.execute(
                "UPDATE sessions SET state = 'evaluating', final_run_id = ? WHERE id = ?",
                (best["id"], session_id),
            )
        return dict(best)

    def store_final(
        self, task_name: str, session_id: str, score: float | None, error: str | None
    ) -> None:
        with self._connect(write=True) as conn:
            session = self._session(conn, task_name, session_id)
            if session["state"] != "evaluating":
                raise ValueError("Финальная оценка не была запрошена.")
            conn.execute(
                "UPDATE sessions SET state = 'complete', test_score = ?, test_error = ? WHERE id = ?",
                (score, error, session_id),
            )
