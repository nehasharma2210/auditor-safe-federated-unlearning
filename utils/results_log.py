"""Append experiment-stage metrics to a consolidated Markdown results log."""

from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional


def append_experiment_result(
    path: Path,
    *,
    stage: str,
    method: str,
    event: str,
    metrics: Dict[str, object],
    artifact: str = "",
) -> None:
    """Append one completed result, creating a shared Markdown table if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if not path.exists() or path.stat().st_size == 0:
        with path.open("w", encoding="utf-8", newline="\n") as log:
            log.write(
                "# Federated Learning Experiment Results\n\n"
                "This consolidated log is appended as each pipeline stage completes. "
                "Raw JSON, CSV, model, and certificate artifacts remain in their "
                "respective output folders.\n\n"
                "| Timestamp (UTC) | Stage | Method | Event | Metrics | Artifact |\n"
                "|---|---|---|---|---|---|\n"
            )

    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    metric_text = "; ".join(
        f"{key}={value:.4f}" if isinstance(value, float) else f"{key}={value}"
        for key, value in metrics.items()
    )
    values = (stage, method, event, metric_text, artifact)
    escaped = [
        value.replace("|", "\\|").replace("\n", " ")
        for value in values
    ]
    stage_text, method_text, event_text, metrics_text, artifact_text = escaped

    with path.open("a", encoding="utf-8", newline="\n") as log:
        log.write(
            f"| {timestamp} | {stage_text} | {method_text} | {event_text} | "
            f"{metrics_text} | {artifact_text} |\n"
        )


def append_training_result(
    path: Path,
    *,
    method: str,
    phase: str,
    round_idx: str,
    train_loss: Optional[float],
    test_accuracy: float,
    test_loss: float,
    elapsed_sec: float,
    details: str = "",
) -> None:
    """Append a training/unlearning result in the consolidated table."""
    metrics: Dict[str, object] = {
        "test_accuracy_percent": f"{test_accuracy * 100:.2f}%",
        "test_loss": test_loss,
        "elapsed_sec": elapsed_sec,
    }
    if train_loss is not None:
        metrics["train_loss"] = train_loss
    if details:
        metrics["notes"] = details

    append_experiment_result(
        path,
        stage=phase,
        method=method,
        event=round_idx,
        metrics=metrics,
    )
