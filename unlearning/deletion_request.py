"""
unlearning/deletion_request.py
-------------------------------
Represents and persists a client's data deletion request.

Research note:
    In real deployments this would be a signed, timestamped legal document.
    Here we model it as a lightweight dataclass so the rest of the pipeline
    can load and inspect what was requested and when — important for
    reproducibility in the certification audit trail (Steps 5+).
"""

import json
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path


@dataclass
class DeletionRequest:
    """
    Formal record of a client's request to be forgotten.

    Attributes:
        client_id:  Zero-based index of the requesting client.
        reason:     Legal or policy ground (e.g. "GDPR Article 17").
        timestamp:  ISO 8601 UTC timestamp when the request was created.
    """
    client_id: int
    reason: str
    timestamp: str

    def __post_init__(self) -> None:
        if (
            isinstance(self.client_id, bool)
            or not isinstance(self.client_id, int)
            or self.client_id < 0
        ):
            raise ValueError("client_id must be a non-negative integer.")
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise ValueError("reason must be a non-empty string.")
        if not isinstance(self.timestamp, str):
            raise ValueError("timestamp must be an ISO 8601 string.")
        try:
            parsed = datetime.fromisoformat(
                self.timestamp.replace("Z", "+00:00")
            )
        except ValueError as error:
            raise ValueError("timestamp must be a valid ISO 8601 value.") from error
        if parsed.tzinfo is None:
            raise ValueError("timestamp must include a timezone.")

    @staticmethod
    def now(client_id: int, reason: str = "GDPR Article 17") -> "DeletionRequest":
        """Create a DeletionRequest with the current UTC timestamp."""
        ts = datetime.now(tz=timezone.utc).isoformat()
        return DeletionRequest(client_id=client_id, reason=reason, timestamp=ts)


def save_deletion_request(request: DeletionRequest, path: Path) -> None:
    """Persist a DeletionRequest to *path* as JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(asdict(request), f, indent=2)


def load_deletion_request(path: Path) -> DeletionRequest:
    """Load a DeletionRequest from a JSON file at *path*."""
    with Path(path).open("r") as f:
        data = json.load(f)
    return DeletionRequest(**data)
