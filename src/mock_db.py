"""Seeded SQLite ticket store used by the ticket and SQL tools.

The database is local runtime state (ticket_create writes to it), so it is not
tracked in git. It is created from the seed below on first use.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE tickets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    description TEXT NOT NULL,
    priority TEXT NOT NULL DEFAULT 'medium',
    status TEXT NOT NULL DEFAULT 'open',
    resolution TEXT
)
"""

SEED_TICKETS = [
    ("Docker container exits after startup", "Container crashed on boot, missing .env variable",
     "high", "resolved", "Added missing DATABASE_URL to .env; redeployed successfully."),
    ("PostgreSQL connections exhausted", "App reported too many clients already",
     "high", "resolved", "Killed idle-in-transaction sessions and lowered pool size to 5 per worker."),
    ("API returns 503 after deployment", "Chat endpoint unavailable for ~2 minutes post-deploy",
     "medium", "resolved", "Root cause: health check ran before DB container was ready; added startup delay."),
    ("VPN causes API timeouts", "Requests time out only when connected to office VPN",
     "medium", "resolved", "Stale VPN route table; disconnect/reconnect fixed it."),
    ("MFA reset request", "User lost phone, needs MFA reset", "medium", "resolved",
     "Admin ran reset-mfa command; new QR code issued."),
    ("CUDA not detected during training", "GPU idle while training runs on CPU", "low", "resolved",
     "torch was installed without CUDA support; reinstalled with correct wheel."),
    ("Suspicious login attempts on admin console", "Multiple failed logins from unknown IP",
     "critical", "escalated", None),
]


def create_mock_db(path: Path) -> None:
    """(Re)create the ticket database at `path` with the seed tickets."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    con = sqlite3.connect(path)
    try:
        con.execute(SCHEMA)
        con.executemany(
            "INSERT INTO tickets (title, description, priority, status, resolution) VALUES (?, ?, ?, ?, ?)",
            SEED_TICKETS,
        )
        con.commit()
    finally:
        con.close()


def ensure_mock_db(path: Path) -> None:
    """Create the seeded database only if it does not exist yet."""
    if not path.exists():
        create_mock_db(path)
