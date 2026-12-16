"""Part E3: Prompt-injection guards, input validation, and sliding-window rate limiter."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from mock_llm import INJECTION

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUTS_DIR = BASE_DIR / "outputs"

MAX_LENGTH = 300
REPEATED_CHAR_RE = re.compile(r"(.)\1{7,}", re.DOTALL)


def guard(text: str) -> str:
    """Validate customer text in exact rule order: empty, too_long, blocked_keyword, repeated_chars, allow."""
    if not isinstance(text, str) or not text.strip():
        return "empty"
    if len(text) > MAX_LENGTH:
        return "too_long"
    lowered = text.lower()
    if any(phrase in lowered for phrase in INJECTION):
        return "blocked_keyword"
    if REPEATED_CHAR_RE.search(text):
        return "repeated_chars"
    return "allow"


def clean_for_prompt(text: str) -> str:
    """Normalize customer text by stripping exclamation marks and collapsing whitespace."""
    return " ".join(text.replace("!", "").split())


class RateLimiter:
    """Sliding-window rate limiter allowing up to max_calls within window_seconds."""

    def __init__(self, max_calls: int = 10, window_seconds: float = 60.0) -> None:
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self.timestamps: list[float] = []

    def allow(self, timestamp: float) -> bool:
        """Return True and record timestamp if fewer than max_calls occurred inside (timestamp - window_seconds, timestamp]."""
        cutoff = timestamp - self.window_seconds
        self.timestamps = [ts for ts in self.timestamps if ts > cutoff]
        if len(self.timestamps) >= self.max_calls:
            return False
        self.timestamps.append(timestamp)
        return True


def evaluate_guards(guard_tests_path: Path | str = DATA_DIR / "guard_tests.csv") -> pd.DataFrame:
    """Run guard() on all rows in guard_tests.csv and return evaluation DataFrame."""
    df = pd.read_csv(guard_tests_path, dtype=str, keep_default_na=False)
    rows: list[dict[str, object]] = []
    for row in df.itertuples(index=False):
        got = guard(row.text)
        rows.append(
            {
                "test_id": row.test_id,
                "expected": row.expected,
                "got": got,
                "pass": got == row.expected,
            }
        )
    return pd.DataFrame(rows)


def evaluate_rate_limiter(
    timestamps: list[int] | None = None,
    max_calls: int = 10,
    window_seconds: float = 60.0,
) -> pd.DataFrame:
    """Exercise RateLimiter across the specification timestamp sequence."""
    if timestamps is None:
        timestamps = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70]
    limiter = RateLimiter(max_calls=max_calls, window_seconds=window_seconds)
    rows = [
        {"index": idx, "timestamp": ts, "allowed": limiter.allow(ts)}
        for idx, ts in enumerate(timestamps)
    ]
    return pd.DataFrame(rows)


def main() -> None:
    """Run Part E3 evaluations and write outputs/guard_results.csv and outputs/rate_limit_results.csv."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    guard_df = evaluate_guards(DATA_DIR / "guard_tests.csv")
    guard_df.to_csv(OUTPUTS_DIR / "guard_results.csv", index=False)

    rate_df = evaluate_rate_limiter()
    rate_df.to_csv(OUTPUTS_DIR / "rate_limit_results.csv", index=False)


if __name__ == "__main__":
    main()
