from __future__ import annotations

import json

import pytest

from unlearning.deletion_request import (
    DeletionRequest,
    load_deletion_request,
    save_deletion_request,
)


@pytest.mark.parametrize("client_id", [-1, True, 1.5, "1"])
def test_deletion_request_rejects_invalid_client_id(client_id):
    with pytest.raises(ValueError, match="client_id"):
        DeletionRequest(client_id, "privacy request", "2026-11-04T10:00:00+00:00")


@pytest.mark.parametrize("reason", ["", "  ", None, 1])
def test_deletion_request_rejects_invalid_reason(reason):
    with pytest.raises(ValueError, match="reason"):
        DeletionRequest(0, reason, "2026-11-04T10:00:00+00:00")


@pytest.mark.parametrize(
    "timestamp",
    ["", "not-a-time", "2026-11-04T10:00:00", None],
)
def test_deletion_request_rejects_invalid_or_naive_timestamp(timestamp):
    with pytest.raises(ValueError, match="timestamp"):
        DeletionRequest(0, "privacy request", timestamp)


def test_deletion_request_round_trips_valid_utc_timestamp(tmp_path):
    request = DeletionRequest.now(3, "user requested")
    path = tmp_path / "request.json"

    save_deletion_request(request, path)

    assert load_deletion_request(path) == request


def test_loading_request_with_unknown_field_fails_explicitly(tmp_path):
    path = tmp_path / "request.json"
    path.write_text(
        json.dumps({
            "client_id": 0,
            "reason": "request",
            "timestamp": "2026-11-04T10:00:00+00:00",
            "unexpected": True,
        }),
        encoding="utf-8",
    )
    with pytest.raises(TypeError):
        load_deletion_request(path)
