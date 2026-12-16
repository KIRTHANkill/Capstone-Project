"""Paginated, rate-limited ticket ingestion client for MockTicketAPI."""

import json
import os
import re
import time
from pathlib import Path

import requests

try:
    from mock_api import MockTicketAPI
except ImportError:  # pragma: no cover - fallback when imported outside repo root
    import sys

    _repo_root = str(Path(__file__).resolve().parent)
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)
    from mock_api import MockTicketAPI

DEFAULT_TICKET_STORE = "data/ticket_store.json"
DEFAULT_REPORT_PATH = "outputs/ingest_report.json"
MAX_CONSECUTIVE_FAILURES = 5


def _parse_retry_after(headers, consecutive_failures):
    """Return Retry-After delay using exact header casing, else 2**(attempt-1) backoff."""
    # MockTicketAPI returns a plain dict with exact key "Retry-After", not CaseInsensitiveDict.
    raw_delay = (headers or {}).get("Retry-After")
    if raw_delay is not None:
        try:
            delay = float(raw_delay)
            return int(delay) if delay.is_integer() else delay
        except (TypeError, ValueError):
            pass
    return 2 ** (consecutive_failures - 1)


def _fetch_page(
    api,
    page,
    per_page,
    headers,
    sleep,
    stats,
    max_failures=MAX_CONSECUTIVE_FAILURES,
):
    """Fetch one page, failing fast on 400/401 and retrying 429/Timeout up to max_failures."""
    consecutive_failures = 0
    while True:
        stats["api_calls"] += 1
        try:
            response = api.get(page=page, per_page=per_page, headers=headers)
        except requests.exceptions.Timeout as exc:
            stats["timeouts"] += 1
            consecutive_failures += 1
            if consecutive_failures >= max_failures:
                raise RuntimeError(
                    f"Request timed out {consecutive_failures} consecutive times on page {page}"
                ) from exc
            wait_seconds = 2 ** (consecutive_failures - 1)
            sleep(wait_seconds)
            stats["simulated_wait_seconds"] += wait_seconds
            continue

        if response.status_code in (400, 401):
            raise RuntimeError(
                f"API request failed with status {response.status_code} on page {page}"
            )

        if response.status_code == 429:
            stats["rate_limited_429"] += 1
            consecutive_failures += 1
            if consecutive_failures >= max_failures:
                raise RuntimeError(
                    f"API rate limited (429) {consecutive_failures} consecutive times on page {page}"
                )
            wait_seconds = _parse_retry_after(response.headers, consecutive_failures)
            sleep(wait_seconds)
            stats["simulated_wait_seconds"] += wait_seconds
            continue

        if not response.ok:
            raise RuntimeError(
                f"Unexpected API status {response.status_code} on page {page}"
            )

        return response.json()


def _deduplicate_by_ticket_id(rows):
    """Deduplicate ticket records by ticket_id while preserving first-seen order."""
    seen_ids = set()
    unique_rows = []
    for row in rows:
        ticket_id = row.get("ticket_id")
        if ticket_id is not None:
            if ticket_id in seen_ids:
                continue
            seen_ids.add(ticket_id)
        unique_rows.append(row)
    return unique_rows


def fetch_all(api, per_page=50, sleep=time.sleep, headers=None):
    """Paginate through MockTicketAPI until an empty page, retrying transient faults."""
    if headers is None:
        token = os.environ.get("CARE_API_TOKEN", "demo-key")
        request_headers = {"Authorization": f"Bearer {token}"}
    else:
        request_headers = dict(headers)

    stats = {
        "raw_rows_fetched": 0,
        "unique_tickets": 0,
        "duplicates_removed": 0,
        "api_calls": 0,
        "pages_with_data": 0,
        "rate_limited_429": 0,
        "timeouts": 0,
        "simulated_wait_seconds": 0,
    }

    raw_rows = []
    page = 1
    while True:
        page_rows = _fetch_page(
            api=api,
            page=page,
            per_page=per_page,
            headers=request_headers,
            sleep=sleep,
            stats=stats,
        )
        if not page_rows:
            break
        stats["pages_with_data"] += 1
        raw_rows.extend(page_rows)
        page += 1

    unique_rows = _deduplicate_by_ticket_id(raw_rows)
    stats["raw_rows_fetched"] = len(raw_rows)
    stats["unique_tickets"] = len(unique_rows)
    stats["duplicates_removed"] = len(raw_rows) - len(unique_rows)
    return unique_rows, stats


def check_auth_failure(api, sleep=lambda s: None):
    """Call an API instance once without Authorization through _fetch_page and record outcome."""
    probe_stats = {
        "api_calls": 0,
        "rate_limited_429": 0,
        "timeouts": 0,
        "simulated_wait_seconds": 0,
    }
    status = None
    try:
        _fetch_page(
            api=api,
            page=1,
            per_page=50,
            headers=None,
            sleep=sleep,
            stats=probe_stats,
        )
    except RuntimeError as exc:
        match = re.search(r"\b(\d{3})\b", str(exc))
        status = int(match.group(1)) if match else None

    return {
        "auth_failure_status": status,
        "auth_failure_retried": probe_stats["api_calls"] > 1,
    }


def _open_ticket_api(ticket_store_path=DEFAULT_TICKET_STORE):
    """Instantiate MockTicketAPI, using its default constructor path when unchanged."""
    if ticket_store_path == DEFAULT_TICKET_STORE:
        return MockTicketAPI()
    return MockTicketAPI(path=ticket_store_path)


def run_ingest(
    ticket_store_path=DEFAULT_TICKET_STORE,
    output_path=DEFAULT_REPORT_PATH,
    per_page=50,
    sleep=lambda s: None,
):
    """Run full ticket ingestion, probe unauthenticated 401 handling, and write report JSON."""
    api = _open_ticket_api(ticket_store_path)
    rows, stats = fetch_all(api, per_page=per_page, sleep=sleep)

    probe_api = _open_ticket_api(ticket_store_path)
    auth_info = check_auth_failure(probe_api, sleep=sleep)

    report = {
        "raw_rows_fetched": stats["raw_rows_fetched"],
        "unique_tickets": stats["unique_tickets"],
        "duplicates_removed": stats["duplicates_removed"],
        "api_calls": stats["api_calls"],
        "pages_with_data": stats["pages_with_data"],
        "rate_limited_429": stats["rate_limited_429"],
        "timeouts": stats["timeouts"],
        "simulated_wait_seconds": stats["simulated_wait_seconds"],
        "auth_failure_status": auth_info["auth_failure_status"],
        "auth_failure_retried": auth_info["auth_failure_retried"],
    }

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")

    return rows, report


def main():
    """CLI entry point for batch ticket ingestion."""
    run_ingest()


if __name__ == "__main__":
    main()
