"""Private, append-only issuer mapping for versioned protected certificates."""

import secrets
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Dict


class IssuerEventRegistry:
    """Persist private event identity and enforce opaque-ID uniqueness."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS protected_events (
                    event_key TEXT PRIMARY KEY,
                    client_id INTEGER NOT NULL,
                    method TEXT NOT NULL,
                    deletion_request_hash TEXT NOT NULL,
                    original_model_hash TEXT NOT NULL,
                    unlearned_model_hash TEXT NOT NULL,
                    event_sequence INTEGER NOT NULL UNIQUE,
                    protected_event_id TEXT NOT NULL UNIQUE,
                    baseline_certificate_path TEXT NOT NULL,
                    protected_certificate_path TEXT NOT NULL UNIQUE,
                    salt_path TEXT NOT NULL,
                    unlearned_model_path TEXT NOT NULL,
                    salt_hex TEXT NOT NULL,
                    UNIQUE (
                        client_id, method, deletion_request_hash,
                        original_model_hash, unlearned_model_hash
                    )
                )
                """
            )
            connection.commit()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=30)
        connection.execute("PRAGMA busy_timeout = 30000")
        connection.row_factory = sqlite3.Row
        return connection

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> Dict:
        return dict(row)

    def get_or_create_event(
        self,
        *,
        client_id: int,
        method: str,
        deletion_request_hash: str,
        original_model_hash: str,
        unlearned_model_hash: str,
        unlearned_model_path: str,
        first_sequence: int,
        baseline_dir: Path,
        protected_dir: Path,
        private_dir: Path,
    ) -> Dict:
        """Reuse an existing logical event or atomically reserve a new ID."""
        identity = (
            client_id,
            method,
            deletion_request_hash,
            original_model_hash,
            unlearned_model_hash,
        )
        with closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            existing = connection.execute(
                """
                SELECT * FROM protected_events
                WHERE client_id = ? AND method = ?
                  AND deletion_request_hash = ? AND original_model_hash = ?
                  AND unlearned_model_hash = ?
                """,
                identity,
            ).fetchone()
            if existing is not None:
                connection.commit()
                return self._row_to_dict(existing)

            max_sequence = connection.execute(
                "SELECT MAX(event_sequence) FROM protected_events"
            ).fetchone()[0]
            sequence = max(first_sequence, (max_sequence or 0) + 1)
            while (
                Path(baseline_dir)
                / f"cert_event_{sequence}_client_{client_id}.json"
            ).exists():
                sequence += 1

            for _ in range(10):
                event_id = secrets.token_hex(16)
                baseline_path = (
                    Path(baseline_dir)
                    / f"cert_event_{sequence}_client_{client_id}.json"
                )
                protected_path = Path(protected_dir) / f"cert_event_{event_id}.json"
                salt_path = Path(private_dir) / "salts" / f"{event_id}.json"
                salt_hex = secrets.token_hex(32)
                if protected_path.exists():
                    continue
                event_key = (
                    f"{client_id}:{method}:{deletion_request_hash}:"
                    f"{original_model_hash}:{unlearned_model_hash}"
                )
                try:
                    connection.execute(
                        """
                        INSERT INTO protected_events (
                            event_key, client_id, method,
                            deletion_request_hash, original_model_hash,
                            unlearned_model_hash, event_sequence,
                            protected_event_id, baseline_certificate_path,
                            protected_certificate_path, salt_path,
                            unlearned_model_path, salt_hex
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            event_key,
                            client_id,
                            method,
                            deletion_request_hash,
                            original_model_hash,
                            unlearned_model_hash,
                            sequence,
                            event_id,
                            str(baseline_path),
                            str(protected_path),
                            str(salt_path),
                            unlearned_model_path,
                            salt_hex,
                        ),
                    )
                    row = connection.execute(
                        "SELECT * FROM protected_events WHERE event_key = ?",
                        (event_key,),
                    ).fetchone()
                    connection.commit()
                    return self._row_to_dict(row)
                except sqlite3.IntegrityError as error:
                    connection.rollback()
                    error_text = str(error)
                    if not any(
                        constraint in error_text
                        for constraint in (
                            "protected_events.protected_event_id",
                            "protected_events.protected_certificate_path",
                        )
                    ):
                        raise
                    connection.execute("BEGIN IMMEDIATE")
                    sequence = connection.execute(
                        "SELECT COALESCE(MAX(event_sequence), 0) + 1 "
                        "FROM protected_events"
                    ).fetchone()[0]

        raise RuntimeError("Could not reserve a unique protected event identifier.")

    def events(self) -> list[Dict]:
        with closing(self._connect()) as connection:
            rows = connection.execute(
                "SELECT * FROM protected_events ORDER BY event_sequence"
            ).fetchall()
        return [self._row_to_dict(row) for row in rows]
