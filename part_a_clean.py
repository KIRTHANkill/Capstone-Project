"""Part A data audit, validation reporting, imputation experiment, and cleaning pipeline."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import random
import re
from typing import Any

import numpy as np
import pandas as pd

from mock_api import MockTicketAPI
import part_a_ingest
import schema_check


MISSING_TOKENS = schema_check.MISSING_VALUES
CLEAN_SUBSCRIBER_COLUMNS = [
    "subscriber_id",
    "name",
    "phone",
    "city",
    "plan_id",
    "contract",
    "tenure_months",
    "monthly_charges_inr",
    "total_billed_inr",
    "support_calls_30d",
    "autopay",
    "signup_date",
    "last_updated",
    "cancellation_reason",
    "retention_offer_declined",
    "churned",
    "tenure_months_imputed",
    "monthly_charges_inr_imputed",
    "support_calls_30d_imputed",
    "billing_mismatch",
    "signup_date_invalid",
]
TICKET_COLUMNS = [
    "ticket_id",
    "subscriber_id",
    "created_at",
    "category",
    "channel",
    "priority",
    "city",
    "agent_id",
    "resolution_hours",
    "text",
]
USAGE_COLUMNS = ["subscriber_id", "month", "data_gb"]


def _normalize_whitespace(value: Any) -> str:
    """Strip outer whitespace and collapse repeated inner whitespace runs."""
    return re.sub(r"\s+", " ", str(value).strip())


def _is_missing_series(series: pd.Series) -> pd.Series:
    """Return boolean mask where trimmed values match schema missing tokens."""
    return series.astype(str).str.strip().isin(MISSING_TOKENS)


def _format_integer_if_exact(series: pd.Series) -> pd.Series:
    """Convert whole-valued numeric series to int so CSV serialization avoids '.0'."""
    numeric = pd.to_numeric(series, errors="raise")
    if (numeric % 1 == 0).all():
        return numeric.astype(int)
    return numeric


def _file_sha256(path: Path) -> str:
    """Return lowercase hexadecimal SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_valid_plan_ids(plans_path: Path) -> set[str]:
    """Load valid plan identifiers from plans.csv."""
    plans_df = pd.read_csv(plans_path, dtype=str, keep_default_na=False)
    return set(plans_df["plan_id"].map(_normalize_whitespace))


def audit_subscribers(raw_path: Path, plans_path: Path, output_path: Path) -> list[tuple[str, int]]:
    """Compute the 14 Part A raw-subscriber audit metrics and write audit_report.csv."""
    raw_df = pd.read_csv(raw_path, dtype=str, keep_default_na=False)
    valid_plans = load_valid_plan_ids(plans_path)

    tenure_missing = _is_missing_series(raw_df["tenure_months"])
    charges_missing = _is_missing_series(raw_df["monthly_charges_inr"])
    calls_missing = _is_missing_series(raw_df["support_calls_30d"])
    plan_missing = _is_missing_series(raw_df["plan_id"])

    tenure_num = pd.to_numeric(raw_df["tenure_months"].where(~tenure_missing), errors="coerce")
    charges_num = pd.to_numeric(raw_df["monthly_charges_inr"].where(~charges_missing), errors="coerce")
    total_billed_num = pd.to_numeric(
        raw_df["total_billed_inr"].where(~_is_missing_series(raw_df["total_billed_inr"])),
        errors="coerce",
    )
    signup_parsed = pd.to_datetime(
        raw_df["signup_date"].where(~_is_missing_series(raw_df["signup_date"])),
        errors="coerce",
    )

    valid_bill_mask = (
        tenure_num.between(1, 72)
        & (charges_num > 0)
        & total_billed_num.notna()
    )
    billing_mismatch_count = int(
        (total_billed_num[valid_bill_mask] != tenure_num[valid_bill_mask] * charges_num[valid_bill_mask]).sum()
    )
    after_exact = raw_df.drop_duplicates(keep="first")

    rows: list[tuple[str, int]] = [
        ("rows", int(len(raw_df))),
        ("exact_duplicate_rows", int(raw_df.duplicated(keep="first").sum())),
        ("key_duplicate_rows_after_exact", int(after_exact.duplicated(subset=["subscriber_id"], keep="first").sum())),
        ("missing_tenure_months", int(tenure_missing.sum())),
        ("missing_monthly_charges_inr", int(charges_missing.sum())),
        ("missing_support_calls_30d", int(calls_missing.sum())),
        ("missing_plan_id", int(plan_missing.sum())),
        ("contract_distinct_raw", int(raw_df["contract"].nunique())),
        ("city_distinct_raw", int(raw_df["city"].nunique())),
        ("tenure_out_of_range", int(((tenure_num < 1) | (tenure_num > 72)).sum())),
        ("monthly_charges_not_positive", int((charges_num <= 0).sum())),
        ("billing_total_mismatch", billing_mismatch_count),
        ("unparseable_signup_date", int(signup_parsed.isna().sum())),
        (
            "unknown_plan_id",
            int((~plan_missing & ~raw_df["plan_id"].map(_normalize_whitespace).isin(valid_plans)).sum()),
        ),
    ]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["check", "value"]).to_csv(output_path, index=False)
    return rows


def clean_subscribers(
    raw_df: pd.DataFrame,
    valid_plans: set[str],
) -> tuple[pd.DataFrame, dict[str, int], list[dict[str, str]]]:
    """Run the 10-step deterministic cleaning pipeline on a copy of raw_subscribers."""
    df = raw_df.copy(deep=True)

    # Step i: normalize outer and repeated inner whitespace across all columns.
    df = df.map(_normalize_whitespace)

    # Step ii: normalize sentinel missing tokens except cancellation_reason where "" is valid.
    for col in df.columns:
        if col != "cancellation_reason":
            df[col] = df[col].where(~df[col].isin(MISSING_TOKENS), pd.NA)

    # Step iii: canonicalize names, 10-digit phones, contract tokens, and cities cleanly without coercing NA to "nan".
    df["name"] = df["name"].where(df["name"].isna(), df["name"].astype(str).str.title())
    df["phone"] = df["phone"].where(
        df["phone"].isna(),
        df["phone"].map(lambda value: re.sub(r"\D", "", str(value))[-10:] if pd.notna(value) else pd.NA),
    )
    df["contract"] = df["contract"].where(
        df["contract"].isna(),
        df["contract"]
        .astype(str)
        .str.lower()
        .str.replace(" ", "-", regex=False)
        .replace({"mnth-to-month": "month-to-month"}),
    )
    df["city"] = df["city"].where(df["city"].isna(), df["city"].astype(str).str.title())

    # Step iv: drop exact duplicates first, then keep latest last_updated (later file row on ties).
    before_exact = len(df)
    df = df.drop_duplicates(keep="first").copy()
    exact_duplicates_dropped = before_exact - len(df)

    df["_row_order"] = np.arange(len(df))
    df = (
        df.sort_values(["last_updated", "_row_order"], ascending=[True, True], kind="mergesort")
        .drop_duplicates(subset=["subscriber_id"], keep="last")
        .drop(columns=["_row_order"])
        .copy()
    )
    stale_key_duplicates_dropped = (before_exact - exact_duplicates_dropped) - len(df)

    # Step v: reject missing or unknown plan_id rows.
    missing_plan_mask = df["plan_id"].isna()
    unknown_plan_mask = ~missing_plan_mask & ~df["plan_id"].isin(valid_plans)

    rejected_records: list[dict[str, str]] = []
    for sub_id in df.loc[missing_plan_mask, "subscriber_id"]:
        rejected_records.append(
            {"entity": "subscriber", "record_id": str(sub_id), "reason": "missing_plan_id"}
        )
    for sub_id in df.loc[unknown_plan_mask, "subscriber_id"]:
        rejected_records.append(
            {"entity": "subscriber", "record_id": str(sub_id), "reason": "unknown_plan_id"}
        )

    df = df.loc[~(missing_plan_mask | unknown_plan_mask)].copy()

    # Step vi: parse numerics and null out impossible tenure and monthly charge values.
    for num_col in (
        "tenure_months",
        "monthly_charges_inr",
        "total_billed_inr",
        "support_calls_30d",
        "retention_offer_declined",
        "churned",
    ):
        df[num_col] = pd.to_numeric(df[num_col], errors="coerce")

    df.loc[(df["tenure_months"] < 1) | (df["tenure_months"] > 72), "tenure_months"] = np.nan
    df.loc[df["monthly_charges_inr"] <= 0, "monthly_charges_inr"] = np.nan

    # Step vii: flag and impute missing/invalid numeric fields.
    df["tenure_months_imputed"] = df["tenure_months"].isna()
    df["monthly_charges_inr_imputed"] = df["monthly_charges_inr"].isna()
    df["support_calls_30d_imputed"] = df["support_calls_30d"].isna()

    tenure_median = df["tenure_months"].median()
    calls_median = df["support_calls_30d"].median()
    global_charge_median = df["monthly_charges_inr"].median()
    plan_charge_medians = df.groupby("plan_id")["monthly_charges_inr"].transform("median")

    df["tenure_months"] = df["tenure_months"].fillna(tenure_median)
    df["support_calls_30d"] = df["support_calls_30d"].fillna(calls_median)
    df["monthly_charges_inr"] = (
        df["monthly_charges_inr"].fillna(plan_charge_medians).fillna(global_charge_median)
    )

    df["tenure_months"] = _format_integer_if_exact(df["tenure_months"])
    df["monthly_charges_inr"] = _format_integer_if_exact(df["monthly_charges_inr"])
    df["total_billed_inr"] = _format_integer_if_exact(df["total_billed_inr"])
    df["support_calls_30d"] = _format_integer_if_exact(df["support_calls_30d"])
    df["retention_offer_declined"] = df["retention_offer_declined"].astype(int)
    df["churned"] = df["churned"].astype(int)

    # Step viii: normalize valid signup dates to YYYY-MM-DD and clear invalid ones.
    parsed_signup = pd.to_datetime(df["signup_date"], errors="coerce")
    df["signup_date_invalid"] = parsed_signup.isna()
    df["signup_date"] = parsed_signup.dt.strftime("%Y-%m-%d").fillna("")

    # Step ix: flag arithmetic billing mismatches only where both terms are non-imputed.
    can_check_billing = (~df["tenure_months_imputed"]) & (~df["monthly_charges_inr_imputed"])
    df["billing_mismatch"] = can_check_billing & (
        df["total_billed_inr"] != df["tenure_months"] * df["monthly_charges_inr"]
    )

    # Step x: enforce canonical column order and deterministic subscriber_id sort.
    df = df.sort_values("subscriber_id", kind="mergesort").reset_index(drop=True)
    df = df[CLEAN_SUBSCRIBER_COLUMNS]

    metrics = {
        "exact_duplicates_dropped": int(exact_duplicates_dropped),
        "stale_key_duplicates_dropped": int(stale_key_duplicates_dropped),
        "rejected_subscribers": int(len(rejected_records)),
        "imputed_tenure_months": int(df["tenure_months_imputed"].sum()),
        "imputed_monthly_charges_inr": int(df["monthly_charges_inr_imputed"].sum()),
        "imputed_support_calls_30d": int(df["support_calls_30d_imputed"].sum()),
        "billing_mismatch_flagged": int(df["billing_mismatch"].sum()),
        "signup_date_invalid_flagged": int(df["signup_date_invalid"].sum()),
        "subscribers_out": int(len(df)),
    }
    return df, metrics, rejected_records


def clean_tickets(
    ticket_rows: list[dict[str, Any]],
    clean_subscriber_ids: set[str],
) -> tuple[pd.DataFrame, list[dict[str, str]]]:
    """Filter orphan tickets and normalize non-text metadata while keeping raw text intact."""
    tickets_df = pd.DataFrame(ticket_rows).copy(deep=True)
    for col in ("ticket_id", "subscriber_id", "category", "channel", "priority", "city", "agent_id"):
        tickets_df[col] = tickets_df[col].map(_normalize_whitespace)

    parsed_created = pd.to_datetime(tickets_df["created_at"], errors="coerce")
    tickets_df["created_at"] = parsed_created.dt.strftime("%Y-%m-%dT%H:%M:%S")
    tickets_df["resolution_hours"] = pd.to_numeric(tickets_df["resolution_hours"], errors="coerce")

    orphan_mask = ~tickets_df["subscriber_id"].isin(clean_subscriber_ids)
    rejected = [
        {"entity": "ticket", "record_id": str(ticket_id), "reason": "orphan_subscriber"}
        for ticket_id in tickets_df.loc[orphan_mask, "ticket_id"]
    ]

    cleaned = (
        tickets_df.loc[~orphan_mask, TICKET_COLUMNS]
        .sort_values("ticket_id", kind="mergesort")
        .reset_index(drop=True)
    )
    return cleaned, rejected


def clean_monthly_usage(
    usage_df: pd.DataFrame,
    clean_subscriber_ids: set[str],
) -> tuple[pd.DataFrame, list[dict[str, str]]]:
    """Filter orphan monthly_usage rows and emit pipe-delimited rejection records."""
    df = usage_df.copy(deep=True)
    df["subscriber_id"] = df["subscriber_id"].map(_normalize_whitespace)
    df["month"] = df["month"].map(_normalize_whitespace)
    df["data_gb"] = pd.to_numeric(df["data_gb"], errors="coerce")

    orphan_mask = ~df["subscriber_id"].isin(clean_subscriber_ids)
    rejected = [
        {
            "entity": "monthly_usage",
            "record_id": f"{row.subscriber_id}|{row.month}",
            "reason": "orphan_subscriber",
        }
        for row in df.loc[orphan_mask, ["subscriber_id", "month"]].itertuples(index=False)
    ]

    cleaned = (
        df.loc[~orphan_mask, USAGE_COLUMNS]
        .sort_values(["subscriber_id", "month"], kind="mergesort")
        .reset_index(drop=True)
    )
    return cleaned, rejected


def run_imputation_experiment(
    clean_subs_df: pd.DataFrame,
    output_path: Path,
    holdout_size: int = 200,
    seed: int = 7,
) -> pd.DataFrame:
    """Evaluate 200-row holdout MAE for global_mean, global_median, and plan_median."""
    valid_df = (
        clean_subs_df.loc[~clean_subs_df["monthly_charges_inr_imputed"]]
        .sort_values("subscriber_id", kind="mergesort")
        .reset_index(drop=True)
    )
    holdout_indices = set(random.Random(seed).sample(range(len(valid_df)), holdout_size))
    holdout_mask = valid_df.index.isin(holdout_indices)

    train_df = valid_df.loc[~holdout_mask]
    test_df = valid_df.loc[holdout_mask]

    global_mean = float(train_df["monthly_charges_inr"].mean())
    global_median = float(train_df["monthly_charges_inr"].median())
    plan_medians = train_df.groupby("plan_id")["monthly_charges_inr"].median()
    plan_preds = test_df["plan_id"].map(plan_medians).fillna(global_median)

    strategies = [
        ("global_mean", round(float((test_df["monthly_charges_inr"] - global_mean).abs().mean()), 2)),
        ("global_median", round(float((test_df["monthly_charges_inr"] - global_median).abs().mean()), 2)),
        ("plan_median", round(float((test_df["monthly_charges_inr"] - plan_preds).abs().mean()), 2)),
    ]
    result_df = pd.DataFrame(strategies, columns=["strategy", "mae_inr"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(output_path, index=False)
    return result_df


def _execute_clean_pass(
    raw_subs_df: pd.DataFrame,
    usage_df: pd.DataFrame,
    ticket_rows: list[dict[str, Any]],
    valid_plans: set[str],
    clean_dir: Path,
) -> tuple[pd.DataFrame, dict[str, int], list[dict[str, str]]]:
    """Run one complete cleaning pass over subscribers, tickets, and monthly usage."""
    clean_dir.mkdir(parents=True, exist_ok=True)

    clean_subs_df, metrics, sub_rejected = clean_subscribers(raw_subs_df, valid_plans)
    clean_ids = set(clean_subs_df["subscriber_id"])

    clean_tickets_df, ticket_rejected = clean_tickets(ticket_rows, clean_ids)
    clean_usage_df, usage_rejected = clean_monthly_usage(usage_df, clean_ids)

    clean_subs_df.to_csv(clean_dir / "subscribers.csv", index=False)
    clean_tickets_df.to_csv(clean_dir / "tickets.csv", index=False)
    clean_usage_df.to_csv(clean_dir / "monthly_usage.csv", index=False)

    metrics["tickets_out"] = int(len(clean_tickets_df))
    metrics["usage_rows_out"] = int(len(clean_usage_df))
    metrics["rejected_tickets"] = int(len(ticket_rejected))
    metrics["rejected_usage_rows"] = int(len(usage_rejected))

    all_rejected = sub_rejected + ticket_rejected + usage_rejected
    return clean_subs_df, metrics, all_rejected


def run_pipeline(base_dir: Path | None = None) -> dict[str, Any]:
    """Execute full Part A audit, twice-verified cleaning, validation, and imputation."""
    root = Path(base_dir) if base_dir is not None else Path(__file__).resolve().parent
    data_dir = root / "data"
    clean_dir = data_dir / "clean"
    outputs_dir = root / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)

    raw_subs_path = data_dir / "raw_subscribers.csv"
    plans_path = data_dir / "plans.csv"
    usage_path = data_dir / "monthly_usage.csv"
    ticket_store_path = data_dir / "ticket_store.json"

    audit_subscribers(raw_subs_path, plans_path, outputs_dir / "audit_report.csv")

    raw_subs_df = pd.read_csv(raw_subs_path, dtype=str, keep_default_na=False)
    usage_df = pd.read_csv(usage_path, dtype=str, keep_default_na=False)
    valid_plans = load_valid_plan_ids(plans_path)
    ticket_rows, _ = part_a_ingest.fetch_all(
        MockTicketAPI(ticket_store_path),
        per_page=50,
        sleep=lambda _seconds: None,
    )

    clean_subs_df, metrics, rejected_rows = _execute_clean_pass(
        raw_subs_df, usage_df, ticket_rows, valid_plans, clean_dir
    )
    sha256_run1 = _file_sha256(clean_dir / "subscribers.csv")

    clean_subs_df, metrics, rejected_rows = _execute_clean_pass(
        raw_subs_df, usage_df, ticket_rows, valid_plans, clean_dir
    )
    sha256_run2 = _file_sha256(clean_dir / "subscribers.csv")
    if sha256_run1 != sha256_run2:
        raise RuntimeError(f"Non-deterministic output detected: {sha256_run1} != {sha256_run2}")

    rejected_path = outputs_dir / "rejected_rows.csv"
    with rejected_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["entity", "record_id", "reason"])
        writer.writeheader()
        writer.writerows(rejected_rows)

    clean_log = {
        "exact_duplicates_dropped": metrics["exact_duplicates_dropped"],
        "stale_key_duplicates_dropped": metrics["stale_key_duplicates_dropped"],
        "rejected_subscribers": metrics["rejected_subscribers"],
        "imputed_tenure_months": metrics["imputed_tenure_months"],
        "imputed_monthly_charges_inr": metrics["imputed_monthly_charges_inr"],
        "imputed_support_calls_30d": metrics["imputed_support_calls_30d"],
        "billing_mismatch_flagged": metrics["billing_mismatch_flagged"],
        "signup_date_invalid_flagged": metrics["signup_date_invalid_flagged"],
        "subscribers_out": metrics["subscribers_out"],
        "tickets_out": metrics["tickets_out"],
        "usage_rows_out": metrics["usage_rows_out"],
        "rejected_tickets": metrics["rejected_tickets"],
        "rejected_usage_rows": metrics["rejected_usage_rows"],
        "sha256_run1": sha256_run1,
        "sha256_run2": sha256_run2,
    }
    (outputs_dir / "clean_log.json").write_text(
        json.dumps(clean_log, indent=2) + "\n",
        encoding="utf-8",
    )

    raw_records = schema_check.read_csv_as_records(raw_subs_path)
    clean_records = schema_check.read_csv_as_records(clean_dir / "subscribers.csv")
    schema_check.write_validation_report(
        raw_records,
        clean_records,
        output_path=outputs_dir / "validation_report.csv",
    )

    run_imputation_experiment(
        clean_subs_df,
        output_path=outputs_dir / "imputation_experiment.csv",
    )
    return clean_log


if __name__ == "__main__":
    summary = run_pipeline()
    print(json.dumps(summary, indent=2))
