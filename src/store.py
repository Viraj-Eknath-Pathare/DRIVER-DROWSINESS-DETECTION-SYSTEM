"""
Persistence layer for the Driver Drowsiness Detection System.

Provides DataStore with:
    save_event(session_id, timestamp, events, risk_score, risk_level) -> None
    get_session(session_id) -> dict | None
    list_sessions() -> list[str]

Backed by SQLite (single file at data/sessions.db).
Thread-safe via per-call connections + WAL mode.
Missing/partial session data is tolerated; get_session returns
a stable dict shape even when only a few events have been stored.
"""
from __future__ import annotations

import json
import os
import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from loguru import logger


_DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "sessions.db"


class DataStore:
    """SQLite-backed session/event store."""

    def __init__(self, db_path: Optional[str | Path] = None):
        self.db_path = Path(db_path) if db_path else _DEFAULT_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()
        logger.info(f"DataStore initialized at {self.db_path}")

    # ---------------- Schema ----------------

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS events (
                    id          INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id  TEXT    NOT NULL,
                    timestamp   TEXT    NOT NULL,
                    event_type  TEXT    NOT NULL,
                    severity    REAL    NOT NULL DEFAULT 0.0,
                    risk_score  REAL    NOT NULL DEFAULT 0.0,
                    risk_level  TEXT    NOT NULL DEFAULT 'LOW'
                );
                CREATE INDEX IF NOT EXISTS idx_events_session
                    ON events(session_id);
                """
            )

    # ---------------- Helpers ----------------

    @staticmethod
    def _normalize_events(events: Iterable[Any]) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for e in events or []:
            if e is None:
                continue
            if isinstance(e, dict):
                out.append(e)
                continue
            etype = getattr(e, "type", None) or getattr(e, "name", None)
            if hasattr(etype, "value"):
                etype = etype.value
            severity = float(getattr(e, "severity", 0.5))
            metadata = getattr(e, "metadata", {}) or {}
            out.append({
                "type": str(etype) if etype is not None else "UNKNOWN",
                "severity": severity,
                "metadata": metadata,
            })
        return out

    @staticmethod
    def _coerce_level(level: Any) -> str:
        if level is None:
            return "LOW"
        val = getattr(level, "value", None)
        return str(val) if val is not None else str(level)

    # ---------------- Writes ----------------

    def save_event(
        self,
        session_id: str,
        timestamp: datetime | str,
        events: Iterable[Any],
        risk_score: float,
        risk_level: Any,
    ) -> None:
        """Persist a single frame's events (0..N rows) for a session."""
        if isinstance(timestamp, datetime):
            ts = timestamp.isoformat(timespec="seconds")
        else:
            ts = str(timestamp)

        normalized = self._normalize_events(events)
        level = self._coerce_level(risk_level)
        score = float(risk_score)

        # Always store one row per frame, even if zero events,
        # so frame counts and avg-risk are computable.
        rows = normalized or [{"type": "NONE", "severity": 0.0}]

        with self._lock, self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO events
                    (session_id, timestamp, event_type, severity, risk_score, risk_level)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        str(session_id),
                        ts,
                        r["type"],
                        float(r.get("severity", 0.0)),
                        score,
                        level,
                    )
                    for r in rows
                ],
            )

    # ---------------- Reads ----------------

    def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        """
        Return an aggregate dict for a session, or None if unknown.

        Shape:
            {
              session_id, duration, total_frames, event_counts,
              avg_risk, max_risk, max_risk_level, alert_count,
              first_seen, last_seen, timeline: [...]
            }
        """
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                SELECT
                    session_id,
                    MIN(timestamp)  AS first_seen,
                    MAX(timestamp)  AS last_seen,
                    COUNT(*)        AS row_count,
                    AVG(risk_score) AS avg_risk,
                    MAX(risk_score) AS max_risk
                FROM events
                WHERE session_id = ?
                """,
                (str(session_id),),
            )
            head = cur.fetchone()
            if not head or head["row_count"] == 0:
                return None

            # Distinct frame timestamps = total_frames
            frame_cur = conn.execute(
                "SELECT COUNT(DISTINCT timestamp) AS n FROM events WHERE session_id = ?",
                (str(session_id),),
            )
            total_frames = int(frame_cur.fetchone()["n"] or 0)

            # Event counts by type (exclude the synthetic NONE marker)
            ec_cur = conn.execute(
                """
                SELECT event_type, COUNT(*) AS n
                FROM events
                WHERE session_id = ? AND event_type != 'NONE'
                GROUP BY event_type
                """,
                (str(session_id),),
            )
            event_counts = {r["event_type"]: int(r["n"]) for r in ec_cur.fetchall()}

            # Max risk level seen
            lvl_cur = conn.execute(
                """
                SELECT risk_level FROM events
                WHERE session_id = ?
                ORDER BY
                    CASE risk_level
                        WHEN 'HIGH' THEN 3
                        WHEN 'MEDIUM' THEN 2
                        ELSE 1
                    END DESC
                LIMIT 1
                """,
                (str(session_id),),
            )
            max_level_row = lvl_cur.fetchone()
            max_level = max_level_row["risk_level"] if max_level_row else "LOW"

            # Alert count (frames at HIGH)
            alert_cur = conn.execute(
                """
                SELECT COUNT(DISTINCT timestamp) AS n FROM events
                WHERE session_id = ? AND risk_level = 'HIGH'
                """,
                (str(session_id),),
            )
            alert_count = int(alert_cur.fetchone()["n"] or 0)

            # Timeline (latest 500 rows)
            tl_cur = conn.execute(
                """
                SELECT timestamp, event_type, severity, risk_score, risk_level
                FROM events
                WHERE session_id = ?
                ORDER BY id ASC
                LIMIT 500
                """,
                (str(session_id),),
            )
            timeline = [
                {
                    "timestamp": r["timestamp"],
                    "type": r["event_type"],
                    "severity": float(r["severity"]),
                    "risk_score": float(r["risk_score"]),
                    "risk_level": r["risk_level"],
                }
                for r in tl_cur.fetchall()
            ]

        # Duration from first/last timestamps (best-effort)
        duration = 0.0
        try:
            t0 = datetime.fromisoformat(head["first_seen"])
            t1 = datetime.fromisoformat(head["last_seen"])
            duration = max(0.0, (t1 - t0).total_seconds())
        except Exception:
            pass

        return {
            "session_id": str(session_id),
            "duration": duration,
            "total_frames": total_frames,
            "event_counts": event_counts,
            "avg_risk": float(head["avg_risk"] or 0.0),
            "max_risk": float(head["max_risk"] or 0.0),
            "max_risk_level": max_level,
            "alert_count": alert_count,
            "first_seen": head["first_seen"],
            "last_seen": head["last_seen"],
            "timeline": timeline,
        }

    def list_sessions(self) -> List[str]:
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "SELECT DISTINCT session_id FROM events ORDER BY session_id"
            )
            return [r["session_id"] for r in cur.fetchall()]