"""SQLite-backed model registry and activity log."""

import json
import sqlite3
from datetime import datetime, timezone
from typing import Optional

from .db import DB_PATH

VALID_STATUSES = {"LIVE", "SHADOW", "ARCHIVED", "FAILED"}

METRIC_FIELDS = (
    "accuracy",
    "precision",
    "recall",
    "f1_score",
    "training_sample_count",
    "feedback_sample_count",
)


def init_registry() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS models (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                version TEXT NOT NULL UNIQUE,
                storage_path TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                promoted_at TEXT,
                accuracy REAL,
                precision REAL,
                recall REAL,
                f1_score REAL,
                training_sample_count INTEGER,
                feedback_sample_count INTEGER
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS activity_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_type TEXT NOT NULL,
                model_id INTEGER,
                details TEXT,
                created_at TEXT NOT NULL
            )
            """
        )


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _log_activity(
    conn,
    event_type: str,
    model_id: Optional[int] = None,
    details: Optional[dict] = None,
    created_at: Optional[str] = None,
) -> None:
    conn.execute(
        """
        INSERT INTO activity_log (event_type, model_id, details, created_at)
        VALUES (?, ?, ?, ?)
        """,
        (event_type, model_id, json.dumps(details) if details is not None else None, created_at or _now()),
    )


def register_model(
    version: str,
    storage_path: str,
    status: str = "SHADOW",
    training_sample_count: int = 0,
    feedback_sample_count: int = 0,
) -> int:
    if status not in VALID_STATUSES:
        raise ValueError(f"invalid status: {status}")

    with sqlite3.connect(DB_PATH) as conn:
        if status == "LIVE":
            # Single-writer assumption: this check-then-insert is not atomic
            # against concurrent registrants. Fine for the current
            # single-pipeline usage; a concurrent caller would instead hit a
            # UNIQUE/lock error from SQLite rather than this ValueError.
            existing = conn.execute("SELECT id FROM models WHERE status = 'LIVE'").fetchone()
            if existing is not None:
                raise ValueError("a LIVE model already exists; use promote() instead")

        cursor = conn.execute(
            """
            INSERT INTO models (
                version, storage_path, status, created_at,
                training_sample_count, feedback_sample_count
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (version, storage_path, status, _now(), training_sample_count, feedback_sample_count),
        )
        model_id = cursor.lastrowid
        _log_activity(conn, "MODEL_REGISTERED", model_id, {"version": version, "status": status})
        return model_id


def get_model(model_id: int) -> Optional[dict]:
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM models WHERE id = ?", (model_id,)).fetchone()
        return dict(row) if row else None


def get_live_model() -> Optional[dict]:
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM models WHERE status = 'LIVE'").fetchone()
        return dict(row) if row else None


def get_latest_shadow_model() -> Optional[dict]:
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT * FROM models WHERE status = 'SHADOW' ORDER BY id DESC LIMIT 1"
        ).fetchone()
        return dict(row) if row else None


def list_models(status: Optional[str] = None) -> list[dict]:
    query = "SELECT * FROM models"
    params: tuple = ()
    if status is not None:
        query += " WHERE status = ?"
        params = (status,)
    query += " ORDER BY id"
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(query, params).fetchall()
        return [dict(row) for row in rows]


def update_metrics(model_id: int, **metrics) -> bool:
    fields = {k: v for k, v in metrics.items() if k in METRIC_FIELDS}
    if not fields:
        return False

    with sqlite3.connect(DB_PATH) as conn:
        set_clause = ", ".join(f"{key} = ?" for key in fields)
        cursor = conn.execute(
            f"UPDATE models SET {set_clause} WHERE id = ?",
            (*fields.values(), model_id),
        )
        if cursor.rowcount == 0:
            return False
        _log_activity(conn, "METRICS_UPDATED", model_id, fields)
        return True


def promote(model_id: int) -> dict:
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        target = conn.execute("SELECT * FROM models WHERE id = ?", (model_id,)).fetchone()
        if target is None:
            raise ValueError(f"model {model_id} not found")

        if target["status"] == "LIVE":
            return {"promoted": model_id, "archived": None}

        now = _now()
        current_live = conn.execute("SELECT * FROM models WHERE status = 'LIVE'").fetchone()
        archived_id = None
        if current_live is not None:
            conn.execute("UPDATE models SET status = 'ARCHIVED' WHERE id = ?", (current_live["id"],))
            _log_activity(conn, "MODEL_ARCHIVED", current_live["id"], {"version": current_live["version"]}, created_at=now)
            archived_id = current_live["id"]

        conn.execute(
            "UPDATE models SET status = 'LIVE', promoted_at = ? WHERE id = ?",
            (now, model_id),
        )
        _log_activity(conn, "MODEL_PROMOTED", model_id, {"version": target["version"]}, created_at=now)
        return {"promoted": model_id, "archived": archived_id}


def mark_failed(model_id: int, reason: str) -> bool:
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.execute("UPDATE models SET status = 'FAILED' WHERE id = ?", (model_id,))
        if cursor.rowcount == 0:
            return False
        _log_activity(conn, "MODEL_FAILED", model_id, {"reason": reason})
        return True


def list_activity(model_id: Optional[int] = None, limit: int = 50) -> list[dict]:
    query = "SELECT * FROM activity_log"
    params: list = []
    if model_id is not None:
        query += " WHERE model_id = ?"
        params.append(model_id)
    query += " ORDER BY id DESC LIMIT ?"
    params.append(limit)

    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(query, params).fetchall()
        results = []
        for row in rows:
            entry = dict(row)
            if entry["details"] is not None:
                entry["details"] = json.loads(entry["details"])
            results.append(entry)
        return results
