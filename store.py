"""SQLite-backed storage for content records and the structured audit log.

Two tables:
  content    one row per submitted piece, carries the current status
  audit_log  append-only event stream (classification + appeal events)

Everything is keyed on content_id so an appeal can be tied back to the
original decision. The audit log is never updated in place; an appeal
writes a new row, which keeps the decision history intact for review.
"""

import json
import os
import sqlite3
from contextlib import contextmanager

DB_PATH = os.environ.get("PROVENANCE_DB", "provenance.db")


@contextmanager
def _conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db():
    with _conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS content (
                content_id      TEXT PRIMARY KEY,
                creator_id      TEXT NOT NULL,
                text            TEXT NOT NULL,
                attribution     TEXT NOT NULL,
                ai_likelihood   REAL NOT NULL,
                confidence      REAL NOT NULL,
                llm_score       REAL,
                stylometry_score REAL,
                status          TEXT NOT NULL,
                created_at      TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS audit_log (
                id               INTEGER PRIMARY KEY AUTOINCREMENT,
                content_id       TEXT NOT NULL,
                creator_id       TEXT,
                event_type       TEXT NOT NULL,
                timestamp        TEXT NOT NULL,
                attribution      TEXT,
                ai_likelihood    REAL,
                confidence       REAL,
                llm_score        REAL,
                stylometry_score REAL,
                signals_used     TEXT,
                status           TEXT,
                appeal_reasoning TEXT,
                label_text       TEXT
            );

            CREATE TABLE IF NOT EXISTS certificates (
                certificate_id TEXT PRIMARY KEY,
                content_id     TEXT NOT NULL,
                creator_id     TEXT,
                method         TEXT NOT NULL,
                evidence       TEXT,
                issued_at      TEXT NOT NULL
            );
            """
        )


def save_content(record: dict):
    with _conn() as conn:
        conn.execute(
            """
            INSERT INTO content
                (content_id, creator_id, text, attribution, ai_likelihood,
                 confidence, llm_score, stylometry_score, status, created_at)
            VALUES (:content_id, :creator_id, :text, :attribution, :ai_likelihood,
                    :confidence, :llm_score, :stylometry_score, :status, :created_at)
            """,
            record,
        )


def get_content(content_id: str):
    with _conn() as conn:
        row = conn.execute(
            "SELECT * FROM content WHERE content_id = ?", (content_id,)
        ).fetchone()
        return dict(row) if row else None


def update_status(content_id: str, status: str) -> bool:
    with _conn() as conn:
        cur = conn.execute(
            "UPDATE content SET status = ? WHERE content_id = ?",
            (status, content_id),
        )
        return cur.rowcount > 0


def append_audit(entry: dict):
    """Insert one structured audit row. signals_used is stored as JSON text."""
    row = dict(entry)
    if isinstance(row.get("signals_used"), (list, tuple)):
        row["signals_used"] = json.dumps(list(row["signals_used"]))
    with _conn() as conn:
        conn.execute(
            """
            INSERT INTO audit_log
                (content_id, creator_id, event_type, timestamp, attribution,
                 ai_likelihood, confidence, llm_score, stylometry_score,
                 signals_used, status, appeal_reasoning, label_text)
            VALUES (:content_id, :creator_id, :event_type, :timestamp, :attribution,
                    :ai_likelihood, :confidence, :llm_score, :stylometry_score,
                    :signals_used, :status, :appeal_reasoning, :label_text)
            """,
            {
                "content_id": row.get("content_id"),
                "creator_id": row.get("creator_id"),
                "event_type": row.get("event_type"),
                "timestamp": row.get("timestamp"),
                "attribution": row.get("attribution"),
                "ai_likelihood": row.get("ai_likelihood"),
                "confidence": row.get("confidence"),
                "llm_score": row.get("llm_score"),
                "stylometry_score": row.get("stylometry_score"),
                "signals_used": row.get("signals_used"),
                "status": row.get("status"),
                "appeal_reasoning": row.get("appeal_reasoning"),
                "label_text": row.get("label_text"),
            },
        )


def recent_audit(limit: int = 50):
    with _conn() as conn:
        rows = conn.execute(
            "SELECT * FROM audit_log ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        if d.get("signals_used"):
            try:
                d["signals_used"] = json.loads(d["signals_used"])
            except (ValueError, TypeError):
                pass
        out.append(d)
    return out


def save_certificate(record: dict):
    with _conn() as conn:
        conn.execute(
            """
            INSERT INTO certificates
                (certificate_id, content_id, creator_id, method, evidence, issued_at)
            VALUES (:certificate_id, :content_id, :creator_id, :method, :evidence, :issued_at)
            """,
            record,
        )


def get_certificate(content_id: str):
    with _conn() as conn:
        row = conn.execute(
            "SELECT * FROM certificates WHERE content_id = ? ORDER BY issued_at DESC LIMIT 1",
            (content_id,),
        ).fetchone()
        return dict(row) if row else None


def analytics() -> dict:
    """Aggregate metrics for the dashboard (computed live from the tables)."""
    with _conn() as conn:
        total = conn.execute("SELECT COUNT(*) AS c FROM content").fetchone()["c"]
        verdict_rows = conn.execute(
            "SELECT attribution, COUNT(*) AS c FROM content GROUP BY attribution"
        ).fetchall()
        appeals = conn.execute(
            "SELECT COUNT(*) AS c FROM audit_log WHERE event_type = 'appeal'"
        ).fetchone()["c"]
        certs = conn.execute("SELECT COUNT(*) AS c FROM certificates").fetchone()["c"]
        avg_conf_row = conn.execute(
            "SELECT AVG(confidence) AS a FROM content"
        ).fetchone()
        avg_conf = avg_conf_row["a"] if avg_conf_row["a"] is not None else 0.0

    verdicts = {r["attribution"]: r["c"] for r in verdict_rows}
    ai_n = verdicts.get("likely_ai", 0)
    human_n = verdicts.get("likely_human", 0)
    uncertain_n = verdicts.get("uncertain", 0)

    def ratio(n):
        return round(n / total, 3) if total else 0.0

    return {
        "total_submissions": total,
        "verdict_counts": {
            "likely_ai": ai_n,
            "uncertain": uncertain_n,
            "likely_human": human_n,
        },
        "ai_vs_human_ratio": {
            "ai_share": ratio(ai_n),
            "human_share": ratio(human_n),
            "uncertain_share": ratio(uncertain_n),
        },
        "appeal_rate": round(appeals / total, 3) if total else 0.0,
        "appeals_filed": appeals,
        "certificates_issued": certs,
        "average_confidence": round(avg_conf, 3),
    }
