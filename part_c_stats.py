"""Part C statistical analysis for Airtel Care Capstone."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

ALPHA = 0.05
TARGET_HOURS = 24.0
IQR_MULTIPLIERS = [1.0, 1.5, 3.0]
ZSCORE_THRESHOLD = 3
SAMPLE_SIZE = 400
SAMPLE_RANDOM_STATE = 7
CLT_SEED = 42
CLT_N_SAMPLES = 500
CLT_SAMPLE_SIZE = 50
ERROR_RATE_SEED = 11
ERROR_RATE_N_STUDIES = 2000
ERROR_RATE_SCENARIOS = [(24, 40), (28, 40), (24, 160), (28, 160)]
METRO_CITIES = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def load_closed_tickets(tickets_path: Path = Path("data/clean/tickets.csv")) -> pd.DataFrame:
    """Load clean tickets and return rows with non-empty resolution_hours."""
    tickets = pd.read_csv(tickets_path)
    return tickets.loc[tickets["resolution_hours"].notna()].copy()


def compute_descriptives_and_outliers(
    closed: pd.DataFrame,
) -> tuple[list[tuple[str, Any]], list[tuple[str, str, int]], dict[str, float]]:
    """Compute descriptive metrics and upper-tail / z-score outlier counts."""
    values = closed["resolution_hours"].to_numpy(dtype=float)
    n = int(len(values))
    mean_val = float(np.mean(values))
    median_val = float(np.median(values))
    std_sample = float(np.std(values, ddof=1))
    std_pop = float(np.std(values, ddof=0))
    skew_val = float(closed["resolution_hours"].skew())
    q1 = float(np.percentile(values, 25))
    q3 = float(np.percentile(values, 75))
    iqr = q3 - q1

    descriptives = [
        ("n", n),
        ("mean", round(mean_val, 4)),
        ("median", round(median_val, 4)),
        ("std_sample", round(std_sample, 4)),
        ("std_population", round(std_pop, 4)),
        ("skew", round(skew_val, 4)),
        ("q1", round(q1, 4)),
        ("q3", round(q3, 4)),
    ]

    outliers: list[tuple[str, str, int]] = []
    for k in IQR_MULTIPLIERS:
        upper_fence = q3 + k * iqr
        lower_fence = q1 - k * iqr
        count = int(np.sum((values > upper_fence) | (values < lower_fence)))
        outliers.append(("IQR", f"{k:.1f}", count))

    z_scores = (values - mean_val) / std_pop
    z_count = int(np.sum(np.abs(z_scores) > ZSCORE_THRESHOLD))
    outliers.append(("z-score", str(ZSCORE_THRESHOLD), z_count))

    summary = {
        "n": float(n),
        "mean": mean_val,
        "std_sample": std_sample,
        "std_population": std_pop,
        "skew": skew_val,
    }
    return descriptives, outliers, summary


def compute_sampling_and_clt(
    closed: pd.DataFrame,
    summary: dict[str, float],
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """Evaluate SRS, stratified, and convenience sampling plus CLT bootstrap means."""
    pop_mean = summary["mean"]
    pop_city_shares = closed["city"].value_counts(normalize=True)

    srs = closed.sample(SAMPLE_SIZE, random_state=SAMPLE_RANDOM_STATE)
    stratified = closed.groupby("city", group_keys=False).sample(
        frac=SAMPLE_SIZE / len(closed),
        random_state=SAMPLE_RANDOM_STATE,
    )
    convenience = closed.sort_values(["city", "ticket_id"]).iloc[:SAMPLE_SIZE]

    sampling_rows: list[dict[str, Any]] = []
    for method, sample_df in [
        ("srs", srs),
        ("stratified", stratified),
        ("convenience", convenience),
    ]:
        mean_error = float(abs(sample_df["resolution_hours"].mean() - pop_mean))
        sample_shares = (
            sample_df["city"]
            .value_counts(normalize=True)
            .reindex(pop_city_shares.index, fill_value=0.0)
        )
        city_tvd = float(0.5 * (sample_shares - pop_city_shares).abs().sum())
        sampling_rows.append(
            {
                "method": method,
                "n": int(len(sample_df)),
                "mean_error": round(mean_error, 4),
                "city_tvd": round(city_tvd, 4),
            }
        )

    values = closed["resolution_hours"].to_numpy(dtype=float)
    rng = np.random.default_rng(CLT_SEED)
    clt_means = np.array(
        [rng.choice(values, size=CLT_SAMPLE_SIZE, replace=True).mean() for _ in range(CLT_N_SAMPLES)]
    )
    empirical_sd = float(np.std(clt_means, ddof=1))
    theoretical_se = float(summary["std_population"] / np.sqrt(CLT_SAMPLE_SIZE))
    clt_data = {
        "empirical_sd_of_means": round(empirical_sd, 6),
        "theoretical_se": round(theoretical_se, 6),
        "ratio": round(empirical_sd / theoretical_se, 6),
        "skew_of_means": round(float(pd.Series(clt_means).skew()), 6),
        "skew_of_population": round(float(summary["skew"]), 6),
    }
    return sampling_rows, clt_data


def _decision(p_value: float) -> str:
    return "reject_H0" if p_value < ALPHA else "fail_to_reject_H0"


def compute_hypothesis_tests(closed: pd.DataFrame, agents: pd.DataFrame) -> list[dict[str, Any]]:
    """Run T1-T5 at alpha=0.05 using NumPy formulas for t-stats and SciPy for p/F/chi2."""
    values = closed["resolution_hours"].to_numpy(dtype=float)
    n1_total = len(values)
    t1_stat = float((np.mean(values) - TARGET_HOURS) / (np.std(values, ddof=1) / np.sqrt(n1_total)))
    df1 = int(n1_total - 1)
    p1 = float(2.0 * stats.t.sf(abs(t1_stat), df=df1))

    created_dt = pd.to_datetime(closed["created_at"])
    is_weekend = created_dt.dt.day_of_week >= 5
    weekday_vals = closed.loc[~is_weekend, "resolution_hours"].to_numpy(dtype=float)
    weekend_vals = closed.loc[is_weekend, "resolution_hours"].to_numpy(dtype=float)
    n_wkday, n_wknd = len(weekday_vals), len(weekend_vals)
    s_wkday = float(np.std(weekday_vals, ddof=1))
    s_wknd = float(np.std(weekend_vals, ddof=1))
    # Deliberate simplified df = n1 + n2 - 2 paired with Welch SE per brief specification
    t2_stat = float(
        (np.mean(weekday_vals) - np.mean(weekend_vals))
        / np.sqrt((s_wkday**2) / n_wkday + (s_wknd**2) / n_wknd)
    )
    df2 = int(n_wkday + n_wknd - 2)
    p2 = float(2.0 * stats.t.sf(abs(t2_stat), df=df2))

    diff = (agents["hours_before"] - agents["hours_after"]).to_numpy(dtype=float)
    n_agents = len(diff)
    t3_stat = float(np.mean(diff) / (np.std(diff, ddof=1) / np.sqrt(n_agents)))
    df3 = int(n_agents - 1)
    p3 = float(2.0 * stats.t.sf(abs(t3_stat), df=df3))

    metro_groups = [
        closed.loc[closed["city"] == city, "resolution_hours"].to_numpy(dtype=float)
        for city in METRO_CITIES
    ]
    f4_stat, p4 = stats.f_oneway(*metro_groups)
    df4 = int(len(METRO_CITIES) - 1)  # Between-groups df only per brief specification

    metro_df = closed.loc[closed["city"].isin(METRO_CITIES)]
    contingency = pd.crosstab(metro_df["city"], metro_df["channel"])
    chi2_stat, p5, df5, _ = stats.chi2_contingency(contingency)

    return [
        {
            "test_id": "T1",
            "description": "One-sample t-test vs H0 mean resolution = 24 hours (closed tickets)",
            "statistic": round(t1_stat, 4),
            "df": df1,
            "p_value": p1,
            "decision": _decision(p1),
        },
        {
            "test_id": "T2",
            "description": "Two-sample weekday vs weekend mean resolution (Welch SE, df=n1+n2-2)",
            "statistic": round(t2_stat, 4),
            "df": df2,
            "p_value": p2,
            "decision": _decision(p2),
        },
        {
            "test_id": "T3",
            "description": "Paired t-test on agent hours_before - hours_after (30 agents)",
            "statistic": round(t3_stat, 4),
            "df": df3,
            "p_value": p3,
            "decision": _decision(p3),
        },
        {
            "test_id": "T4",
            "description": "One-way ANOVA across 4 metro cities (between-groups df=3)",
            "statistic": round(float(f4_stat), 4),
            "df": df4,
            "p_value": float(p4),
            "decision": _decision(float(p4)),
        },
        {
            "test_id": "T5",
            "description": "Chi-square test of independence: 4 metro cities x channel",
            "statistic": round(float(chi2_stat), 4),
            "df": int(df5),
            "p_value": float(p5),
            "decision": _decision(float(p5)),
        },
    ]


def compute_confidence_intervals(closed: pd.DataFrame) -> list[dict[str, Any]]:
    """Compute 95% t-intervals for closed-ticket mean resolution across 4 metro cities."""
    rows: list[dict[str, Any]] = []
    for city in METRO_CITIES:
        vals = closed.loc[closed["city"] == city, "resolution_hours"].to_numpy(dtype=float)
        nc = int(len(vals))
        mean_c = float(np.mean(vals))
        std_c = float(np.std(vals, ddof=1))
        t_crit = float(stats.t.ppf(0.975, df=nc - 1))
        margin = t_crit * std_c / np.sqrt(nc)
        rows.append(
            {
                "city": city,
                "n": nc,
                "mean": round(mean_c, 4),
                "ci_low": round(mean_c - margin, 4),
                "ci_high": round(mean_c + margin, 4),
            }
        )
    return rows


def compute_error_rates(closed: pd.DataFrame) -> list[dict[str, Any]]:
    """Simulate Type I error and power over 2,000 bootstrap samples per scenario."""
    values = closed["resolution_hours"].to_numpy(dtype=float)
    pop_zero = values - float(np.mean(values))
    rows: list[dict[str, Any]] = []
    for true_mean, sample_size in ERROR_RATE_SCENARIOS:
        pop_shifted = pop_zero + float(true_mean)
        rng = np.random.default_rng(ERROR_RATE_SEED)
        t_crit = float(stats.t.ppf(0.975, df=sample_size - 1))
        rejections = 0
        for _ in range(ERROR_RATE_N_STUDIES):
            sample = rng.choice(pop_shifted, size=sample_size, replace=True)
            se = float(np.std(sample, ddof=1) / np.sqrt(sample_size))
            t_stat = (float(np.mean(sample)) - TARGET_HOURS) / se
            if abs(t_stat) > t_crit:
                rejections += 1
        rows.append(
            {
                "true_mean": true_mean,
                "sample_size": sample_size,
                "rejection_rate": round(rejections / ERROR_RATE_N_STUDIES, 4),
            }
        )
    return rows


def main(
    tickets_path: Path = Path("data/clean/tickets.csv"),
    agents_path: Path = Path("data/agents.csv"),
    output_dir: Path = Path("outputs"),
) -> None:
    """Run all Part C statistical computations and write the 7 output files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    closed = load_closed_tickets(tickets_path)
    agents = pd.read_csv(agents_path)

    descriptives, outliers, summary = compute_descriptives_and_outliers(closed)
    with (output_dir / "descriptives.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["metric", "value"])
        writer.writerows(descriptives)

    with (output_dir / "outliers.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["method", "parameter", "count"])
        writer.writerows(outliers)

    sampling_rows, clt_data = compute_sampling_and_clt(closed, summary)
    pd.DataFrame(sampling_rows).to_csv(output_dir / "sampling.csv", index=False)
    with (output_dir / "clt.json").open("w", encoding="utf-8") as fh:
        json.dump(clt_data, fh, indent=2)

    hypothesis_rows = compute_hypothesis_tests(closed, agents)
    pd.DataFrame(hypothesis_rows).to_csv(output_dir / "hypothesis_tests.csv", index=False)

    ci_rows = compute_confidence_intervals(closed)
    pd.DataFrame(ci_rows).to_csv(output_dir / "confidence_intervals.csv", index=False)

    error_rows = compute_error_rates(closed)
    pd.DataFrame(error_rows).to_csv(output_dir / "error_rates.csv", index=False)


if __name__ == "__main__":
    main()
