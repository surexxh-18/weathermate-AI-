"""SQLite persistence layer for WeatherMate AI email schedules and execution history."""

from __future__ import annotations

import os
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

DEFAULT_DB_PATH = str(Path(__file__).resolve().parent / "schedules.db")

VALID_SCHEDULE_TYPES = ("one_time", "daily")
VALID_STATUSES = ("Scheduled", "Paused", "Completed", "Failed", "Disabled")
VALID_HISTORY_STATUSES = ("InProgress", "Success", "Failed")

_DB_LOCKS_GUARD = threading.Lock()
_DB_LOCKS: dict[str, threading.RLock] = {}


class ScheduleDatabaseError(Exception):
    """Raised when reading or writing schedule persistence fails."""


def _get_lock(db_path: str) -> threading.RLock:
    """Return a re-entrant lock scoped to a specific SQLite file path."""
    resolved = os.path.abspath(db_path)
    with _DB_LOCKS_GUARD:
        lock = _DB_LOCKS.get(resolved)
        if lock is None:
            lock = threading.RLock()
            _DB_LOCKS[resolved] = lock
        return lock


def _utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO 8601 format."""
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def _connect(db_path: str = DEFAULT_DB_PATH) -> Iterator[sqlite3.Connection]:
    """Open a thread-safe SQLite transaction with foreign keys and WAL enabled."""
    lock = _get_lock(db_path)
    with lock:
        conn = sqlite3.connect(db_path, timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute("PRAGMA journal_mode = WAL;")
            with conn:
                yield conn
        except sqlite3.Error as exc:
            raise ScheduleDatabaseError(f"Database operation failed: {exc}") from exc
        finally:
            conn.close()


def init_db(db_path: str = DEFAULT_DB_PATH) -> None:
    """Create schedule and execution history tables if they do not exist."""
    with _connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS schedules (
                schedule_id TEXT PRIMARY KEY,
                recipient_email TEXT NOT NULL,
                location_name TEXT NOT NULL,
                latitude REAL NOT NULL,
                longitude REAL NOT NULL,
                schedule_type TEXT NOT NULL CHECK(schedule_type IN ('one_time', 'daily')),
                scheduled_date TEXT,
                scheduled_time TEXT NOT NULL,
                timezone TEXT NOT NULL DEFAULT 'Asia/Kolkata',
                status TEXT NOT NULL CHECK(status IN ('Scheduled', 'Paused', 'Completed', 'Failed', 'Disabled')),
                next_execution TEXT,
                last_execution TEXT,
                last_delivery_result TEXT,
                completed_at TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS execution_history (
                execution_id TEXT PRIMARY KEY,
                schedule_id TEXT NOT NULL,
                slot_key TEXT NOT NULL,
                executed_at TEXT NOT NULL,
                recipient_email TEXT NOT NULL,
                location_name TEXT NOT NULL,
                status TEXT NOT NULL CHECK(status IN ('InProgress', 'Success', 'Failed')),
                weather_summary TEXT,
                error_details TEXT,
                smtp_attempted INTEGER NOT NULL DEFAULT 0,
                FOREIGN KEY (schedule_id) REFERENCES schedules(schedule_id) ON DELETE CASCADE
            );
            """
        )
        conn.execute(
            """
            CREATE UNIQUE INDEX IF NOT EXISTS idx_unique_success_slot
            ON execution_history(schedule_id, slot_key)
            WHERE status = 'Success';
            """
        )
        conn.execute(
            """
            CREATE UNIQUE INDEX IF NOT EXISTS idx_unique_smtp_slot
            ON execution_history(schedule_id, slot_key)
            WHERE smtp_attempted = 1;
            """
        )


def generate_schedule_id() -> str:
    """Generate a unique identifier for a saved schedule."""
    return f"sched_{uuid.uuid4().hex[:12]}"


def generate_execution_id() -> str:
    """Generate a unique identifier for a schedule execution attempt."""
    return f"exec_{uuid.uuid4().hex[:16]}"


def insert_schedule(
    *,
    schedule_id: str,
    recipient_email: str,
    location_name: str,
    latitude: float,
    longitude: float,
    schedule_type: str,
    scheduled_date: str | None,
    scheduled_time: str,
    timezone_name: str,
    status: str,
    next_execution: str | None,
    db_path: str = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Persist a new schedule record and return it."""
    if schedule_type not in VALID_SCHEDULE_TYPES:
        raise ScheduleDatabaseError(f"Invalid schedule_type: {schedule_type}")
    if status not in VALID_STATUSES:
        raise ScheduleDatabaseError(f"Invalid status: {status}")

    init_db(db_path)
    now = _utc_now_iso()
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO schedules (
                schedule_id, recipient_email, location_name, latitude, longitude,
                schedule_type, scheduled_date, scheduled_time, timezone, status,
                next_execution, last_execution, last_delivery_result, completed_at,
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL, ?, ?);
            """,
            (
                schedule_id,
                recipient_email,
                location_name,
                float(latitude),
                float(longitude),
                schedule_type,
                scheduled_date,
                scheduled_time,
                timezone_name,
                status,
                next_execution,
                now,
                now,
            ),
        )
    record = get_schedule(schedule_id, db_path=db_path)
    if record is None:
        raise ScheduleDatabaseError("Failed to read back newly inserted schedule.")
    return record


def get_schedule(
    schedule_id: str, *, db_path: str = DEFAULT_DB_PATH
) -> dict[str, Any] | None:
    """Fetch a single schedule by ID."""
    init_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM schedules WHERE schedule_id = ?;", (schedule_id,)
        ).fetchone()
    return dict(row) if row is not None else None


def list_schedules(*, db_path: str = DEFAULT_DB_PATH) -> list[dict[str, Any]]:
    """Return all saved schedules ordered newest first."""
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM schedules ORDER BY created_at DESC;"
        ).fetchall()
    return [dict(row) for row in rows]


def update_schedule(
    schedule_id: str,
    *,
    db_path: str = DEFAULT_DB_PATH,
    **fields: Any,
) -> dict[str, Any] | None:
    """Atomically update allowed fields on a schedule record."""
    allowed = {
        "status",
        "next_execution",
        "last_execution",
        "last_delivery_result",
        "completed_at",
    }
    updates = {k: v for k, v in fields.items() if k in allowed}
    if "status" in updates and updates["status"] not in VALID_STATUSES:
        raise ScheduleDatabaseError(f"Invalid status: {updates['status']}")
    if not updates:
        return get_schedule(schedule_id, db_path=db_path)

    init_db(db_path)
    updates["updated_at"] = _utc_now_iso()
    assignments = ", ".join(f"{col} = ?" for col in updates)
    params = list(updates.values()) + [schedule_id]
    with _connect(db_path) as conn:
        conn.execute(
            f"UPDATE schedules SET {assignments} WHERE schedule_id = ?;",
            params,
        )
    return get_schedule(schedule_id, db_path=db_path)


def delete_schedule_record(
    schedule_id: str, *, db_path: str = DEFAULT_DB_PATH
) -> bool:
    """Permanently delete a schedule record (and cascaded history)."""
    init_db(db_path)
    with _connect(db_path) as conn:
        cur = conn.execute(
            "DELETE FROM schedules WHERE schedule_id = ?;", (schedule_id,)
        )
        return cur.rowcount > 0


def claim_execution_slot(
    *,
    schedule_id: str,
    slot_key: str,
    executed_at: str,
    recipient_email: str,
    location_name: str,
    db_path: str = DEFAULT_DB_PATH,
) -> str | None:
    """Atomically claim a schedule slot for execution.

    Returns the new execution_id if safe to proceed, or None if this slot already
    succeeded or had an uncertain/in-progress SMTP submission.
    """
    init_db(db_path)
    execution_id = generate_execution_id()
    with _connect(db_path) as conn:
        existing = conn.execute(
            """
            SELECT execution_id, status, smtp_attempted
            FROM execution_history
            WHERE schedule_id = ? AND slot_key = ?
              AND (status IN ('Success', 'InProgress') OR smtp_attempted = 1);
            """,
            (schedule_id, slot_key),
        ).fetchone()
        if existing is not None:
            return None

        conn.execute(
            """
            INSERT INTO execution_history (
                execution_id, schedule_id, slot_key, executed_at,
                recipient_email, location_name, status,
                weather_summary, error_details, smtp_attempted
            ) VALUES (?, ?, ?, ?, ?, ?, 'InProgress', NULL, NULL, 0);
            """,
            (
                execution_id,
                schedule_id,
                slot_key,
                executed_at,
                recipient_email,
                location_name,
            ),
        )
    return execution_id


def mark_smtp_attempted(
    execution_id: str, *, db_path: str = DEFAULT_DB_PATH
) -> None:
    """Mark an execution record right before SMTP submission to prevent blind retries."""
    init_db(db_path)
    with _connect(db_path) as conn:
        conn.execute(
            "UPDATE execution_history SET smtp_attempted = 1 WHERE execution_id = ?;",
            (execution_id,),
        )


def finalize_execution(
    execution_id: str,
    *,
    status: str,
    weather_summary: str | None = None,
    error_details: str | None = None,
    db_path: str = DEFAULT_DB_PATH,
) -> None:
    """Finalize an execution history record as Success or Failed."""
    if status not in ("Success", "Failed"):
        raise ScheduleDatabaseError(f"Invalid final execution status: {status}")
    init_db(db_path)
    with _connect(db_path) as conn:
        conn.execute(
            """
            UPDATE execution_history
            SET status = ?, weather_summary = ?, error_details = ?
            WHERE execution_id = ?;
            """,
            (status, weather_summary, error_details, execution_id),
        )


def list_execution_history(
    *,
    schedule_id: str | None = None,
    limit: int = 100,
    db_path: str = DEFAULT_DB_PATH,
) -> list[dict[str, Any]]:
    """Return execution history entries ordered newest first."""
    init_db(db_path)
    with _connect(db_path) as conn:
        if schedule_id:
            rows = conn.execute(
                """
                SELECT * FROM execution_history
                WHERE schedule_id = ?
                ORDER BY executed_at DESC
                LIMIT ?;
                """,
                (schedule_id, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT * FROM execution_history
                ORDER BY executed_at DESC
                LIMIT ?;
                """,
                (limit,),
            ).fetchall()
    return [dict(row) for row in rows]
