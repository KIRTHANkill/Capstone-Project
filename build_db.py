"""Build SQLite database data/care.db from schema.sql and Part A clean CSVs,
write outputs/db_counts.csv, and run rolled-back constraint verification tests
to outputs/constraint_tests.csv.
"""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Callable

import pandas as pd

DB_PATH = Path("data/care.db")
SCHEMA_PATH = Path("schema.sql")
OUTPUTS_DIR = Path("outputs")

BOOKKEEPING_COLS = (
    "tenure_months_imputed",
    "monthly_charges_inr_imputed",
    "support_calls_30d_imputed",
    "billing_mismatch",
    "signup_date_invalid",
)

AUTOPAY_MAP = {"Yes": 1, "No": 0}


def connect_db(db_path: Path = DB_PATH, isolation_level: str | None = "") -> sqlite3.Connection:
    """Open a SQLite connection with PRAGMA foreign_keys = ON enforced."""
    con = sqlite3.connect(db_path, isolation_level=isolation_level)
    con.execute("PRAGMA foreign_keys = ON")
    return con


def _null_if_empty(value: str) -> str | None:
    return None if value == "" else value


def _float_or_none(value: str) -> float | None:
    return None if value == "" else float(value)


def _read_csv_str(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _load_tables(con: sqlite3.Connection) -> dict[str, int]:
    """Load plans, agents, subscribers, tickets, and monthly_usage in FK order."""
    plans_df = _read_csv_str("data/plans.csv")
    agents_df = _read_csv_str("data/agents.csv")
    subs_df = _read_csv_str("data/clean/subscribers.csv").drop(columns=list(BOOKKEEPING_COLS))
    tickets_df = _read_csv_str("data/clean/tickets.csv")
    usage_df = _read_csv_str("data/clean/monthly_usage.csv")

    if not set(subs_df["autopay"]).issubset(AUTOPAY_MAP):
        bad = sorted(set(subs_df["autopay"]) - set(AUTOPAY_MAP))
        raise ValueError(f"Unexpected autopay values: {bad}")

    with con:
        con.executemany(
            """
            INSERT INTO plans (plan_id, plan_name, line, monthly_price_inr, data_cap_gb)
            VALUES (?, ?, ?, ?, ?)
            """,
            [
                (
                    r["plan_id"],
                    r["plan_name"],
                    r["line"],
                    int(r["monthly_price_inr"]),
                    int(r["data_cap_gb"]),
                )
                for r in plans_df.to_dict("records")
            ],
        )

        con.executemany(
            """
            INSERT INTO agents (agent_id, agent_name, city, hours_before, hours_after)
            VALUES (?, ?, ?, ?, ?)
            """,
            [
                (
                    r["agent_id"],
                    r["agent_name"],
                    r["city"],
                    float(r["hours_before"]),
                    float(r["hours_after"]),
                )
                for r in agents_df.to_dict("records")
            ],
        )

        # Omit `country` so SQLite populates DEFAULT 'India' across all loaded rows.
        con.executemany(
            """
            INSERT INTO subscribers (
                subscriber_id, name, phone, city, plan_id, contract,
                tenure_months, monthly_charges_inr, total_billed_inr,
                support_calls_30d, autopay, signup_date, last_updated,
                cancellation_reason, retention_offer_declined, churned
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    r["subscriber_id"],
                    r["name"],
                    r["phone"],
                    r["city"],
                    r["plan_id"],
                    r["contract"],
                    int(r["tenure_months"]),
                    int(r["monthly_charges_inr"]),
                    int(r["total_billed_inr"]),
                    int(r["support_calls_30d"]),
                    AUTOPAY_MAP[r["autopay"]],
                    _null_if_empty(r["signup_date"]),
                    r["last_updated"],
                    _null_if_empty(r["cancellation_reason"]),
                    int(r["retention_offer_declined"]),
                    int(r["churned"]),
                )
                for r in subs_df.to_dict("records")
            ],
        )

        con.executemany(
            """
            INSERT INTO tickets (
                ticket_id, subscriber_id, created_at, category, channel,
                priority, city, agent_id, resolution_hours, text
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    r["ticket_id"],
                    r["subscriber_id"],
                    r["created_at"],
                    r["category"],
                    r["channel"],
                    r["priority"],
                    r["city"],
                    r["agent_id"],
                    _float_or_none(r["resolution_hours"]),
                    r["text"],
                )
                for r in tickets_df.to_dict("records")
            ],
        )

        con.executemany(
            """
            INSERT INTO monthly_usage (subscriber_id, month, data_gb)
            VALUES (?, ?, ?)
            """,
            [
                (r["subscriber_id"], r["month"], float(r["data_gb"]))
                for r in usage_df.to_dict("records")
            ],
        )

    return _fetch_table_counts(con)


def _fetch_table_counts(con: sqlite3.Connection) -> dict[str, int]:
    tables = ("plans", "subscribers", "agents", "tickets", "monthly_usage")
    return {t: int(con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]) for t in tables}


def _insert_dummy_subscriber(
    con: sqlite3.Connection,
    *,
    subscriber_id: str,
    name: str | None,
    phone: str,
    plan_id: str,
) -> None:
    con.execute(
        """
        INSERT INTO subscribers (
            subscriber_id, name, phone, city, plan_id, contract,
            tenure_months, monthly_charges_inr, total_billed_inr,
            support_calls_30d, autopay, signup_date, last_updated,
            cancellation_reason, retention_offer_declined, churned
        )
        VALUES (?, ?, ?, 'Delhi', ?, 'month-to-month', 12, 299, 3588, 0, 1,
                '2025-01-01', '2026-10-31', NULL, 0, 0)
        """,
        (subscriber_id, name, phone, plan_id),
    )


def _run_rolled_back_test(
    con: sqlite3.Connection,
    name: str,
    fn: Callable[[sqlite3.Connection], str],
) -> dict[str, object]:
    """Execute one constraint check inside an explicit transaction and always ROLLBACK."""
    con.execute("BEGIN")
    try:
        message = fn(con)
        return {"test": name, "raised": False, "message": message}
    except sqlite3.IntegrityError as exc:
        return {"test": name, "raised": True, "message": str(exc)}
    finally:
        if con.in_transaction:
            con.execute("ROLLBACK")


def run_constraint_tests(con: sqlite3.Connection) -> pd.DataFrame:
    """Run all 6 Part B constraint & default-value checks without mutating data/care.db."""
    existing_phone = con.execute(
        "SELECT phone FROM subscribers WHERE subscriber_id = 'S0001'"
    ).fetchone()[0]

    def test_fk_unknown_plan(c: sqlite3.Connection) -> str:
        _insert_dummy_subscriber(
            c, subscriber_id="S9991", name="Test FK Plan", phone="+91-9999999991", plan_id="P99"
        )
        return "unexpectedly succeeded"

    def test_pk_duplicate(c: sqlite3.Connection) -> str:
        _insert_dummy_subscriber(
            c, subscriber_id="S0001", name="Test Dup PK", phone="+91-9999999992", plan_id="P01"
        )
        return "unexpectedly succeeded"

    def test_unique_phone(c: sqlite3.Connection) -> str:
        _insert_dummy_subscriber(
            c,
            subscriber_id="S9993",
            name="Test Dup Phone",
            phone=existing_phone,
            plan_id="P01",
        )
        return "unexpectedly succeeded"

    def test_not_null_name(c: sqlite3.Connection) -> str:
        _insert_dummy_subscriber(
            c, subscriber_id="S9994", name=None, phone="+91-9999999994", plan_id="P01"
        )
        return "unexpectedly succeeded"

    def test_fk_unknown_subscriber(c: sqlite3.Connection) -> str:
        c.execute(
            """
            INSERT INTO tickets (
                ticket_id, subscriber_id, created_at, category, channel,
                priority, city, agent_id, resolution_hours, text
            )
            VALUES (
                'T99999', 'S9999', '2026-10-01', 'billing', 'app',
                'Low', 'Delhi', 'A01', 12.0, 'synthetic fk check'
            )
            """
        )
        return "unexpectedly succeeded"

    def test_defaults(c: sqlite3.Connection) -> str:
        # Omit `country` and `support_calls_30d` so SQLite applies both column DEFAULTs.
        c.execute(
            """
            INSERT INTO subscribers (
                subscriber_id, name, phone, city, plan_id, contract,
                tenure_months, monthly_charges_inr, total_billed_inr,
                autopay, signup_date, last_updated,
                cancellation_reason, retention_offer_declined, churned
            )
            VALUES (
                'S9996', 'Test Defaults', '+91-9999999996', 'Delhi', 'P01',
                'month-to-month', 6, 299, 1794, 0,
                '2026-04-01', '2026-10-31', NULL, 0, 0
            )
            """
        )
        country, calls = c.execute(
            "SELECT country, support_calls_30d FROM subscribers WHERE subscriber_id = 'S9996'"
        ).fetchone()
        return f"country={country};support_calls_30d={calls}"

    cases = [
        ("fk_unknown_plan", test_fk_unknown_plan),
        ("pk_duplicate", test_pk_duplicate),
        ("unique_phone", test_unique_phone),
        ("not_null_name", test_not_null_name),
        ("fk_unknown_subscriber", test_fk_unknown_subscriber),
        ("defaults", test_defaults),
    ]
    rows = [_run_rolled_back_test(con, test_name, fn) for test_name, fn in cases]
    return pd.DataFrame(rows, columns=["test", "raised", "message"])


def main() -> None:
    os.makedirs(DB_PATH.parent, exist_ok=True)
    os.makedirs(OUTPUTS_DIR, exist_ok=True)

    if DB_PATH.exists():
        DB_PATH.unlink()

    schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
    load_con = connect_db(DB_PATH, isolation_level="")
    try:
        load_con.executescript(schema_sql)
        load_con.execute("PRAGMA foreign_keys = ON")
        counts = _load_tables(load_con)
    finally:
        load_con.close()

    counts_df = pd.DataFrame(
        [{"table": table, "rows": n_rows} for table, n_rows in counts.items()],
        columns=["table", "rows"],
    )
    counts_df.to_csv(OUTPUTS_DIR / "db_counts.csv", index=False)

    test_con = connect_db(DB_PATH, isolation_level=None)
    try:
        tests_df = run_constraint_tests(test_con)
        post_counts = _fetch_table_counts(test_con)
    finally:
        test_con.close()

    if post_counts != counts:
        raise RuntimeError(f"Constraint tests mutated DB counts: {post_counts} != {counts}")

    tests_df.to_csv(OUTPUTS_DIR / "constraint_tests.csv", index=False)
    print("db_counts:")
    print(counts_df.to_string(index=False))
    print("\nconstraint_tests:")
    print(tests_df.to_string(index=False))


if __name__ == "__main__":
    main()
