"""SQLite storage for predictions and feedback."""

import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

load_dotenv()

DATA_DIR = Path(os.environ.get("INFERENCE_DATA_DIR", str(Path(__file__).parent / "data")))
DB_PATH = DATA_DIR / "predictions.db"


def init_db() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                image_path TEXT NOT NULL,
                live_model TEXT NOT NULL,
                live_class TEXT NOT NULL,
                live_confidence REAL NOT NULL,
                shadow_model TEXT NOT NULL,
                shadow_class TEXT NOT NULL,
                shadow_confidence REAL NOT NULL,
                correct_label TEXT,
                feedback_notes TEXT,
                feedback_at TEXT
            )
            """
        )


def insert_prediction(image_path: str, live: dict, shadow: dict) -> int:
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.execute(
            """
            INSERT INTO predictions (
                created_at, image_path,
                live_model, live_class, live_confidence,
                shadow_model, shadow_class, shadow_confidence
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now(timezone.utc).isoformat(),
                image_path,
                live["model"], live["class"], live["confidence"],
                shadow["model"], shadow["class"], shadow["confidence"],
            ),
        )
        return cursor.lastrowid


def add_feedback(prediction_id: int, correct_label: str, notes: Optional[str]) -> bool:
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.execute(
            """
            UPDATE predictions
            SET correct_label = ?, feedback_notes = ?, feedback_at = ?
            WHERE id = ?
            """,
            (correct_label, notes, datetime.now(timezone.utc).isoformat(), prediction_id),
        )
        return cursor.rowcount > 0


def get_prediction(prediction_id: int) -> Optional[dict]:
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT * FROM predictions WHERE id = ?", (prediction_id,)
        ).fetchone()
        return dict(row) if row else None


def list_predictions(has_feedback: Optional[bool] = None) -> list[dict]:
    query = "SELECT * FROM predictions"
    if has_feedback is True:
        query += " WHERE correct_label IS NOT NULL"
    elif has_feedback is False:
        query += " WHERE correct_label IS NULL"
    query += " ORDER BY id"
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(query).fetchall()
        return [dict(row) for row in rows]


def delete_prediction(prediction_id: int) -> Optional[dict]:
    record = get_prediction(prediction_id)
    if record is None:
        return None
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("DELETE FROM predictions WHERE id = ?", (prediction_id,))
    return record
