"""Part B cross-engine reconciliations (SQLite vs pandas vs DuckDB) and deliverables.

Note on rounding tolerance:
SQLite ROUND(x, 2) uses round-half-away-from-zero, whereas Python/pandas/NumPy
round(..., 2) uses round-half-to-even (banker's rounding). On exact midpoints
such as subscriber S1861 in q08_usage_trend (-15.625 -> -15.63 in SQLite vs
-15.62 in pandas), the two engines differ by 0.01. Numeric reconciliation
therefore checks `abs(a - b) <= 0.01 + 1e-9` rather than exact float equality.
"""

from __future__ import annotations

import os
import re
import shutil
import sqlite3
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

OUTPUTS_DIR = Path("outputs")
DB_PATH = Path("data/care.db")
QUERIES_PATH = Path("queries.sql")

ROUND_TOL = 0.01 + 1e-9


def _load_clean_frames() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    plans = pd.read_csv("data/plans.csv", dtype=str, keep_default_na=False)
    subs = pd.read_csv("data/clean/subscribers.csv", dtype=str, keep_default_na=False)
    tickets = pd.read_csv("data/clean/tickets.csv", dtype=str, keep_default_na=False)
    usage = pd.read_csv("data/clean/monthly_usage.csv", dtype=str, keep_default_na=False)

    subs["tenure_months"] = subs["tenure_months"].astype(int)
    subs["monthly_charges_inr"] = subs["monthly_charges_inr"].astype(int)
    subs["churned"] = subs["churned"].astype(int)
    usage["data_gb"] = usage["data_gb"].astype(float)
    return plans, subs, tickets, usage


def _load_named_queries() -> dict[str, str]:
    text = QUERIES_PATH.read_text(encoding="utf-8")
    parts = re.split(r"^-- name: (\w+)\s*$", text, flags=re.M)
    return {
        name: sql.strip().rstrip(";")
        for name, sql in zip(parts[1::2], parts[2::2])
    }


def _pandas_q02(plans: pd.DataFrame, subs: pd.DataFrame) -> pd.DataFrame:
    merged = subs.merge(plans[["plan_id"]], on="plan_id", how="inner")
    out = (
        merged.groupby("plan_id", as_index=False)
        .agg(
            subscribers=("subscriber_id", "count"),
            avg_charges_inr=("monthly_charges_inr", "mean"),
            churn_rate_pct=("churned", "mean"),
        )
        .sort_values("plan_id", kind="mergesort")
        .reset_index(drop=True)
    )
    out["avg_charges_inr"] = out["avg_charges_inr"].round(2)
    out["churn_rate_pct"] = (100.0 * out["churn_rate_pct"]).round(2)
    return out


def _pandas_q03(plans: pd.DataFrame, subs: pd.DataFrame) -> pd.DataFrame:
    counts = subs.groupby("plan_id", as_index=False)["subscriber_id"].count().rename(
        columns={"subscriber_id": "subscribers"}
    )
    out = (
        plans[["plan_id", "plan_name"]]
        .merge(counts, on="plan_id", how="left")
        .sort_values("plan_id", kind="mergesort")
        .reset_index(drop=True)
    )
    out["subscribers"] = out["subscribers"].fillna(0).astype(int)
    return out


def _pandas_q05(tickets: pd.DataFrame) -> pd.DataFrame:
    billing = set(tickets.loc[tickets["category"] == "billing", "subscriber_id"])
    router = set(tickets.loc[tickets["category"] == "router", "subscriber_id"])
    return pd.DataFrame(
        [
            {
                "n_union_all": len(billing) + len(router),
                "n_union": len(billing | router),
                "n_intersect": len(billing & router),
                "n_billing_only": len(billing - router),
            }
        ]
    )


def _pandas_q07(subs: pd.DataFrame) -> pd.DataFrame:
    ordered = subs.sort_values(
        ["city", "monthly_charges_inr", "subscriber_id"],
        ascending=[True, False, True],
        kind="mergesort",
    ).copy()
    grp = ordered.groupby("city", sort=False)
    ordered["row_num"] = grp.cumcount() + 1
    ordered["rnk"] = grp["monthly_charges_inr"].rank(method="min", ascending=False).astype(int)
    ordered["dense_rnk"] = (
        grp["monthly_charges_inr"].rank(method="dense", ascending=False).astype(int)
    )
    ordered["city_avg_charges_inr"] = grp["monthly_charges_inr"].transform("mean").round(2)
    return (
        ordered.loc[
            ordered["row_num"] <= 3,
            [
                "city",
                "subscriber_id",
                "monthly_charges_inr",
                "row_num",
                "rnk",
                "dense_rnk",
                "city_avg_charges_inr",
            ],
        ]
        .sort_values(["city", "row_num"], kind="mergesort")
        .reset_index(drop=True)
    )


def _pandas_q08(usage: pd.DataFrame) -> pd.DataFrame:
    ordered = usage.sort_values(["subscriber_id", "month"], kind="mergesort").copy()
    grp = ordered.groupby("subscriber_id", sort=False)["data_gb"]
    ordered["usage_sep_gb"] = grp.shift(1)
    ordered["usage_3m_avg_gb"] = grp.transform(
        lambda s: s.rolling(3, min_periods=1).mean()
    ).round(2)
    oct_df = ordered.loc[ordered["month"] == "2026-10"].copy()
    oct_df["usage_oct_gb"] = oct_df["data_gb"]
    oct_df["usage_change_pct"] = (
        100.0 * (oct_df["usage_oct_gb"] - oct_df["usage_sep_gb"]) / oct_df["usage_sep_gb"]
    ).round(2)
    return (
        oct_df[
            [
                "subscriber_id",
                "usage_oct_gb",
                "usage_sep_gb",
                "usage_change_pct",
                "usage_3m_avg_gb",
            ]
        ]
        .sort_values("subscriber_id", kind="mergesort")
        .reset_index(drop=True)
    )


def _duckdb_q07(con: duckdb.DuckDBPyConnection, q07_sql: str) -> pd.DataFrame:
    return con.execute(q07_sql).df()


def _duckdb_q08(con: duckdb.DuckDBPyConnection, q08_sql: str) -> pd.DataFrame:
    return con.execute(q08_sql).df()


def _frames_match(sql_df: pd.DataFrame, other_df: pd.DataFrame, tol: float = ROUND_TOL) -> bool:
    """Compare shapes, columns, strings, and numerics within rounding tolerance."""
    if list(sql_df.columns) != list(other_df.columns) or sql_df.shape != other_df.shape:
        return False
    left = sql_df.reset_index(drop=True)
    right = other_df.reset_index(drop=True)
    for col in left.columns:
        s_col = left[col]
        o_col = right[col]
        if pd.api.types.is_numeric_dtype(s_col) and pd.api.types.is_numeric_dtype(o_col):
            s_vals = s_col.astype(float).to_numpy()
            o_vals = o_col.astype(float).to_numpy()
            if not np.all(np.isnan(s_vals) == np.isnan(o_vals)):
                return False
            mask = ~np.isnan(s_vals)
            if not np.all(np.abs(s_vals[mask] - o_vals[mask]) <= tol):
                return False
        else:
            if not (s_col.astype(str) == o_col.astype(str)).all():
                return False
    return True


def _time_call(fn) -> tuple[pd.DataFrame, float]:
    t0 = time.perf_counter()
    res = fn()
    return res, round(time.perf_counter() - t0, 6)


def main() -> None:
    os.makedirs(OUTPUTS_DIR, exist_ok=True)

    # Keep Part D input synchronized with SQL q09_features output.
    shutil.copyfile(OUTPUTS_DIR / "sql_q09_features.csv", OUTPUTS_DIR / "subscriber_features.csv")

    plans, subs, tickets, usage = _load_clean_frames()
    named_queries = _load_named_queries()

    sq_con = sqlite3.connect(DB_PATH)
    sq_con.execute("PRAGMA foreign_keys = ON")
    try:
        q01_unpaged_sql = int(
            sq_con.execute(
                """
                SELECT COUNT(*)
                FROM subscribers
                WHERE city IN ('Delhi', 'Pune')
                  AND monthly_charges_inr BETWEEN 600 AND 900
                  AND name LIKE 'A%'
                """
            ).fetchone()[0]
        )
        q01_unpaged_pd = int(
            (
                subs["city"].isin(["Delhi", "Pune"])
                & subs["monthly_charges_inr"].between(600, 900)
                & subs["name"].str.startswith("A")
            ).sum()
        )
        if q01_unpaged_sql != q01_unpaged_pd:
            raise RuntimeError(
                f"q01 unpaged mismatch: sql={q01_unpaged_sql} vs pandas={q01_unpaged_pd}"
            )
        (OUTPUTS_DIR / "q01_unpaged_rows.txt").write_text(f"{q01_unpaged_sql}\n", encoding="utf-8")

        _, sq_q07_sec = _time_call(lambda: pd.read_sql_query(named_queries["q07_top_per_city"], sq_con))
        _, sq_q08_sec = _time_call(lambda: pd.read_sql_query(named_queries["q08_usage_trend"], sq_con))
    finally:
        sq_con.close()

    pd_q02 = _pandas_q02(plans, subs)
    pd_q03 = _pandas_q03(plans, subs)
    pd_q05 = _pandas_q05(tickets)
    pd_q07, pd_q07_sec = _time_call(lambda: _pandas_q07(subs))
    pd_q08, pd_q08_sec = _time_call(lambda: _pandas_q08(usage))

    dk_con = duckdb.connect()
    try:
        dk_con.register("subscribers", subs)
        dk_con.register("monthly_usage", usage)
        dk_q07, dk_q07_sec = _time_call(
            lambda: _duckdb_q07(dk_con, named_queries["q07_top_per_city"])
        )
        dk_q08, dk_q08_sec = _time_call(
            lambda: _duckdb_q08(dk_con, named_queries["q08_usage_trend"])
        )
    finally:
        dk_con.close()

    if not _frames_match(pd.read_csv(OUTPUTS_DIR / "sql_q08_usage_trend.csv"), dk_q08):
        raise RuntimeError("DuckDB q08_usage_trend reconciliation failed unexpectedly")

    reconciliations = [
        ("q02_plan_summary", "pandas", pd_q02),
        ("q03_plan_leftjoin", "pandas", pd_q03),
        ("q05_set_operations", "pandas", pd_q05),
        ("q07_top_per_city", "pandas", pd_q07),
        ("q08_usage_trend", "pandas", pd_q08),
        ("q07_top_per_city", "duckdb", dk_q07),
    ]
    rec_rows = []
    for query_name, engine_name, other_df in reconciliations:
        sql_df = pd.read_csv(OUTPUTS_DIR / f"sql_{query_name}.csv")
        rec_rows.append(
            {
                "query": query_name,
                "engine": engine_name,
                "rows_sql": len(sql_df),
                "rows_other": len(other_df),
                "match": _frames_match(sql_df, other_df),
            }
        )
    rec_df = pd.DataFrame(
        rec_rows, columns=["query", "engine", "rows_sql", "rows_other", "match"]
    )
    rec_df.to_csv(OUTPUTS_DIR / "sql_pandas_reconciliation.csv", index=False)

    comp_df = pd.DataFrame(
        [
            {"engine": "sqlite", "query": "q07_top_per_city", "seconds": sq_q07_sec},
            {"engine": "pandas", "query": "q07_top_per_city", "seconds": pd_q07_sec},
            {"engine": "duckdb", "query": "q07_top_per_city", "seconds": dk_q07_sec},
            {"engine": "sqlite", "query": "q08_usage_trend", "seconds": sq_q08_sec},
            {"engine": "pandas", "query": "q08_usage_trend", "seconds": pd_q08_sec},
            {"engine": "duckdb", "query": "q08_usage_trend", "seconds": dk_q08_sec},
        ],
        columns=["engine", "query", "seconds"],
    )
    comp_df.to_csv(OUTPUTS_DIR / "engine_comparison.csv", index=False)

    print("q01_unpaged_rows:", q01_unpaged_sql)
    print("\nsql_pandas_reconciliation:")
    print(rec_df.to_string(index=False))
    print("\nengine_comparison:")
    print(comp_df.to_string(index=False))


if __name__ == "__main__":
    main()
