"""Part E1: Contract-driven ticket extraction, retry policy, and prompt-cleaning benchmark."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from contract import build_prompt, check, parse
from guards import clean_for_prompt
from mock_llm import mock_extract

BASE_DIR = Path(__file__).resolve().parent
TICKETS_PATH = BASE_DIR / "data" / "clean" / "tickets.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

SAMPLE_SIZE = 300
ATTEMPT_POLICIES = (1, 2, 3)
SELECTED_POLICY = 2

CATEGORY_MAP: dict[str, str] = {
    "billing": "billing",
    "router": "technical",
    "roaming": "technical",
    "sim": "technical",
    "cancellation": "cancellation",
    "other": "other",
}


def load_sample_tickets(
    csv_path: Path = TICKETS_PATH,
    limit: int = SAMPLE_SIZE,
) -> list[dict[str, str]]:
    """Load the first `limit` rows from cleaned tickets ordered by ticket_id."""
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    rows.sort(key=lambda row: row["ticket_id"])
    return rows[:limit]


def extract(ticket_id: str, text: str, max_attempts: int = SELECTED_POLICY) -> dict[str, Any]:
    """Run mock extraction up to `max_attempts`, retrying with contract feedback on failure."""
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1.")

    feedback = ""
    prompt_chars = 0
    failure_reason = ""

    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback=feedback)
        prompt_chars += len(prompt)
        raw = mock_extract(prompt, ticket_id, attempt)

        try:
            parsed = parse(raw)
        except ValueError:
            failure_reason = "parse"
            feedback = (
                "Your previous response was invalid: "
                "reply must be a valid JSON object without markdown fences or prose."
            )
            continue

        problems = check(parsed)
        if not problems:
            return {
                "ticket_id": ticket_id,
                "status": "accepted",
                "attempts": attempt,
                "failure_reason": "",
                "result": parsed,
                "prompt_chars": prompt_chars,
            }

        failure_reason = "validation"
        feedback = f"Your previous response was invalid: {'; '.join(problems)}"

    return {
        "ticket_id": ticket_id,
        "status": "rejected",
        "attempts": max_attempts,
        "failure_reason": failure_reason,
        "result": None,
        "prompt_chars": prompt_chars,
    }


def compute_cleaning_stats(
    tickets: list[dict[str, str]],
) -> tuple[list[str], dict[str, int | float]]:
    """Clean ticket messages with `guards.clean_for_prompt` and summarize char savings."""
    raw_texts = [row["text"] for row in tickets]
    cleaned_texts = [clean_for_prompt(text) for text in raw_texts]
    chars_before = sum(len(text) for text in raw_texts)
    chars_after = sum(len(text) for text in cleaned_texts)
    reduction_pct = (
        round((chars_before - chars_after) / chars_before * 100, 2)
        if chars_before
        else 0.0
    )
    return cleaned_texts, {
        "chars_before": chars_before,
        "chars_after": chars_after,
        "reduction_pct": reduction_pct,
    }


def evaluate_policy(
    tickets: list[dict[str, str]],
    cleaned_texts: list[str],
    max_attempts: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Execute extraction for one `max_attempts` setting and return records plus summary."""
    outcomes = [
        extract(row["ticket_id"], text, max_attempts=max_attempts)
        for row, text in zip(tickets, cleaned_texts)
    ]
    total = len(outcomes)
    accepted = sum(1 for item in outcomes if item["status"] == "accepted")
    rejected = total - accepted
    mean_attempts = sum(item["attempts"] for item in outcomes) / total if total else 0.0
    prompt_chars = sum(item["prompt_chars"] for item in outcomes)
    summary = {
        "max_attempts": max_attempts,
        "accepted": accepted,
        "rejected": rejected,
        "mean_attempts": f"{mean_attempts:.4f}",
        "prompt_chars": prompt_chars,
    }
    return outcomes, summary


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    """Write rows to CSV using UTF-8 encoding."""
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write a formatted JSON object to disk."""
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")


def compute_quality_metrics(
    tickets: list[dict[str, str]],
    outcomes: list[dict[str, Any]],
) -> dict[str, int | float]:
    """Compare accepted extracted issue types against mapped source ticket categories."""
    accepted_pairs = [
        (row, item["result"])
        for row, item in zip(tickets, outcomes)
        if item["status"] == "accepted" and item["result"] is not None
    ]
    matches = sum(
        1
        for row, parsed in accepted_pairs
        if parsed["issue_type"] == CATEGORY_MAP[row["category"]]
    )
    accepted_count = len(accepted_pairs)
    agreement = round(matches / accepted_count, 4) if accepted_count else 0.0
    return {
        "accepted": accepted_count,
        "issue_type_agreement": agreement,
    }


def main() -> None:
    """Run the Part E1 extraction benchmark and write all four output files."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    tickets = load_sample_tickets()
    cleaned_texts, cleaning_stats = compute_cleaning_stats(tickets)

    tradeoff_rows: list[dict[str, Any]] = []
    outcomes_by_policy: dict[int, list[dict[str, Any]]] = {}
    for policy in ATTEMPT_POLICIES:
        outcomes, summary = evaluate_policy(tickets, cleaned_texts, max_attempts=policy)
        outcomes_by_policy[policy] = outcomes
        tradeoff_rows.append(summary)

    selected_outcomes = outcomes_by_policy[SELECTED_POLICY]
    result_rows = [
        {
            "ticket_id": item["ticket_id"],
            "status": item["status"],
            "attempts": item["attempts"],
            "failure_reason": item["failure_reason"],
            "issue_type": item["result"]["issue_type"] if item["result"] else "",
            "urgency": item["result"]["urgency"] if item["result"] else "",
        }
        for item in selected_outcomes
    ]
    quality_metrics = compute_quality_metrics(tickets, selected_outcomes)

    write_json(OUTPUT_DIR / "prompt_cleaning.json", cleaning_stats)
    write_csv(
        OUTPUT_DIR / "extraction_tradeoff.csv",
        ["max_attempts", "accepted", "rejected", "mean_attempts", "prompt_chars"],
        tradeoff_rows,
    )
    write_csv(
        OUTPUT_DIR / "extraction_results.csv",
        ["ticket_id", "status", "attempts", "failure_reason", "issue_type", "urgency"],
        result_rows,
    )
    write_json(OUTPUT_DIR / "extraction_quality.json", quality_metrics)


if __name__ == "__main__":
    main()
