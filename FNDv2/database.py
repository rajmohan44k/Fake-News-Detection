"""
database.py — Handles SQLite storage for news analysis history.
"""

import sqlite3
import os
from datetime import datetime

DB_PATH = os.path.join(os.path.dirname(__file__), "history.db")


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def initialize_db():
    """Create the history table if it doesn't exist."""
    with get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS history (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                news_text   TEXT    NOT NULL,
                prediction  TEXT    NOT NULL,
                confidence  REAL    NOT NULL,
                analyzed_at TEXT    NOT NULL
            )
            """
        )
        conn.commit()


def save_analysis(news_text: str, prediction: str, confidence: float):
    """Persist one analysis result."""
    analyzed_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with get_connection() as conn:
        conn.execute(
            "INSERT INTO history (news_text, prediction, confidence, analyzed_at) VALUES (?, ?, ?, ?)",
            (news_text, prediction, round(confidence, 4), analyzed_at),
        )
        conn.commit()


def fetch_history(limit: int = 50):
    """Return the most recent *limit* records, newest first."""
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM history ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(r) for r in rows]


def delete_all_history():
    """Wipe the history table."""
    with get_connection() as conn:
        conn.execute("DELETE FROM history")
        conn.commit()


# Auto-initialise on import
initialize_db()