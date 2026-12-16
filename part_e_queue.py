"""Part E5: Risk-Aware Ticket Priority Queue and evaluation against urgency-only FIFO."""

from __future__ import annotations

import csv
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
OUTPUTS_DIR = BASE_DIR / "outputs"
DATA_CLEAN_DIR = BASE_DIR / "data" / "clean"

QUEUE_SIZE = 25
URGENCY_ORDER = {"urgent": 0, "normal": 1, "low": 2}
RISK_BAND_ORDER = {"High": 0, "Medium": 1, "Low": 2}

PRIORITY_QUEUE_FIELDS = [
    "ticket_id",
    "subscriber_id",
    "urgency",
    "issue_type",
    "risk_band",
    "churn_probability",
]


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    """Read all rows from a UTF-8 CSV file as dictionaries."""
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def load_accepted_tickets(
    extraction_path: Path,
    tickets_path: Path,
    churn_scores_path: Path,
) -> list[dict[str, object]]:
    """Load accepted extractions joined with ticket timestamps and churn scores."""
    extractions = [
        row
        for row in _read_csv_rows(extraction_path)
        if row["status"].strip().lower() == "accepted"
    ]
    if not extractions:
        raise ValueError(f"No accepted tickets found in {extraction_path}")

    ticket_by_id = {
        row["ticket_id"]: {
            "subscriber_id": row["subscriber_id"],
            "created_at": row["created_at"],
        }
        for row in _read_csv_rows(tickets_path)
    }
    score_by_sub = {
        row["subscriber_id"]: {
            "churn_probability": round(float(row["churn_probability"]), 4),
            "risk_band": row["risk_band"],
        }
        for row in _read_csv_rows(churn_scores_path)
    }

    joined: list[dict[str, object]] = []
    for ext in extractions:
        ticket_id = ext["ticket_id"]
        if ticket_id not in ticket_by_id:
            raise KeyError(f"Missing ticket metadata for accepted ticket {ticket_id}")

        ticket_meta = ticket_by_id[ticket_id]
        subscriber_id = ticket_meta["subscriber_id"]
        if subscriber_id not in score_by_sub:
            raise KeyError(f"Missing churn score for subscriber {subscriber_id}")

        urgency = ext["urgency"]
        if urgency not in URGENCY_ORDER:
            raise ValueError(f"Unexpected urgency {urgency!r} on ticket {ticket_id}")

        score_meta = score_by_sub[subscriber_id]
        risk_band = str(score_meta["risk_band"])
        if risk_band not in RISK_BAND_ORDER:
            raise ValueError(f"Unexpected risk_band {risk_band!r} for {subscriber_id}")

        joined.append(
            {
                "ticket_id": ticket_id,
                "subscriber_id": subscriber_id,
                "urgency": urgency,
                "issue_type": ext["issue_type"],
                "risk_band": risk_band,
                "churn_probability": score_meta["churn_probability"],
                "created_at": ticket_meta["created_at"],
            }
        )

    return joined


def load_feature_churn(features_path: Path) -> dict[str, int]:
    """Load subscriber churn labels from the subscriber feature table."""
    churn_by_sub: dict[str, int] = {}
    for row in _read_csv_rows(features_path):
        churn_by_sub[row["subscriber_id"]] = int(float(row["churned"]))
    if not churn_by_sub:
        raise ValueError(f"No rows found in feature table {features_path}")
    return churn_by_sub


def build_queues(
    tickets: list[dict[str, object]],
    queue_size: int = QUEUE_SIZE,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Build top-N urgency-only FIFO and risk-aware queues."""
    urgency_only = sorted(
        tickets,
        key=lambda row: (
            URGENCY_ORDER[str(row["urgency"])],
            str(row["created_at"]),
            str(row["ticket_id"]),
        ),
    )[:queue_size]

    risk_aware = sorted(
        tickets,
        key=lambda row: (
            URGENCY_ORDER[str(row["urgency"])],
            RISK_BAND_ORDER[str(row["risk_band"])],
            str(row["created_at"]),
            str(row["ticket_id"]),
        ),
    )[:queue_size]

    return urgency_only, risk_aware


def _queue_churn_metrics(
    queue: list[dict[str, object]],
    churn_by_sub: dict[str, int],
) -> tuple[int, float]:
    """Compute distinct subscriber count and churn rate over distinct subscribers."""
    distinct_subs = {str(row["subscriber_id"]) for row in queue}
    for sub_id in distinct_subs:
        if sub_id not in churn_by_sub:
            raise KeyError(f"Missing feature-table churn label for {sub_id}")

    n_distinct = len(distinct_subs)
    if n_distinct == 0:
        return 0, 0.0
    n_churned = sum(churn_by_sub[sub_id] for sub_id in distinct_subs)
    return n_distinct, n_churned / n_distinct


def evaluate_queues(
    urgency_only: list[dict[str, object]],
    risk_aware: list[dict[str, object]],
    churn_by_sub: dict[str, int],
) -> dict[str, float | int]:
    """Compute queue comparison metrics matching Part E5 evaluation schema."""
    base_rate = sum(churn_by_sub.values()) / len(churn_by_sub)
    uo_distinct, uo_rate = _queue_churn_metrics(urgency_only, churn_by_sub)
    ra_distinct, ra_rate = _queue_churn_metrics(risk_aware, churn_by_sub)
    lift = (ra_rate / base_rate) if base_rate > 0 else 0.0
    uo_low_band = sum(1 for row in urgency_only if row["risk_band"] == "Low")

    return {
        "base_churn_rate": round(base_rate, 4),
        "urgency_only_distinct_subscribers": uo_distinct,
        "urgency_only_churn_rate": round(uo_rate, 4),
        "risk_aware_distinct_subscribers": ra_distinct,
        "risk_aware_churn_rate": round(ra_rate, 4),
        "risk_aware_lift": round(lift, 2),
        "urgency_only_low_band_tickets": uo_low_band,
    }


def write_priority_queue(path: Path, queue: list[dict[str, object]]) -> None:
    """Write the priority queue rows to CSV with exact required column order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=PRIORITY_QUEUE_FIELDS)
        writer.writeheader()
        for row in queue:
            writer.writerow({field: row[field] for field in PRIORITY_QUEUE_FIELDS})


def write_evaluation(path: Path, evaluation: dict[str, float | int]) -> None:
    """Write queue evaluation metrics JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(evaluation, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    """Build priority queues and write Part E5 deliverables."""
    accepted = load_accepted_tickets(
        extraction_path=OUTPUTS_DIR / "extraction_results.csv",
        tickets_path=DATA_CLEAN_DIR / "tickets.csv",
        churn_scores_path=OUTPUTS_DIR / "churn_scores.csv",
    )
    churn_by_sub = load_feature_churn(OUTPUTS_DIR / "subscriber_features.csv")
    urgency_only, risk_aware = build_queues(accepted, queue_size=QUEUE_SIZE)
    evaluation = evaluate_queues(urgency_only, risk_aware, churn_by_sub)

    write_priority_queue(OUTPUTS_DIR / "priority_queue.csv", risk_aware)
    write_evaluation(OUTPUTS_DIR / "queue_evaluation.json", evaluation)
    print(f"Accepted tickets: {len(accepted)} | Queue size: {len(risk_aware)}")
    print(json.dumps(evaluation, indent=2))


if __name__ == "__main__":
    main()
