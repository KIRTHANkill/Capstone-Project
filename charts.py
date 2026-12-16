"""Part C visualization builders returning headless Matplotlib Figures (never writes files)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure

METRO_CITIES = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def chart_city_bar(tickets: pd.DataFrame) -> Figure:
    """Return a bar chart of mean closed-ticket resolution hours for the four metro cities."""
    closed = tickets.loc[tickets["resolution_hours"].notna()].copy()
    metro = closed.loc[closed["city"].isin(METRO_CITIES)]
    if metro.empty:
        metro = closed

    city_means = (
        metro.groupby("city")["resolution_hours"]
        .mean()
        .reindex([c for c in METRO_CITIES if c in metro["city"].unique()])
    )
    if city_means.empty:
        city_means = metro.groupby("city")["resolution_hours"].mean()

    top_city = str(city_means.idxmax())
    low_city = str(city_means.idxmin())
    top_val = float(city_means.loc[top_city])
    low_val = float(city_means.loc[low_city])

    fig, ax = plt.subplots(figsize=(7, 4.5))
    colors = ["#4c78a8" if c != top_city else "#e45756" for c in city_means.index]
    ax.bar(city_means.index.tolist(), city_means.to_numpy(dtype=float), color=colors)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Metro City")
    ax.set_ylabel("Mean Resolution Hours")
    ax.set_title(
        f"{top_city} is slowest at {top_val:.1f}h vs {low_city} {low_val:.1f}h (n={len(metro)})"
    )
    fig.tight_layout()
    return fig


def chart_resolution_hist(tickets: pd.DataFrame) -> Figure:
    """Return a histogram of closed-ticket resolution hours."""
    values = tickets["resolution_hours"].dropna().to_numpy(dtype=float)
    mean_val = float(np.mean(values))
    median_val = float(np.median(values))

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(values, bins=30, color="#4c78a8", edgecolor="white")
    ax.axvline(24.0, color="#e45756", linestyle="--", linewidth=1.5)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Resolution Hours")
    ax.set_ylabel("Closed Tickets")
    ax.set_title(
        f"Resolution times skew right: mean {mean_val:.1f}h vs median {median_val:.1f}h (n={len(values)})"
    )
    fig.tight_layout()
    return fig


def chart_corr_heatmap(features: pd.DataFrame) -> Figure:
    """Return a correlation heatmap Figure over numeric columns in features."""
    corr = features.corr(numeric_only=True)
    n_cols = len(corr.columns)

    if "churned" in corr.columns and n_cols > 1:
        churn_corr = corr["churned"].drop(labels=["churned"], errors="ignore").dropna()
        if not churn_corr.empty:
            top_feat = str(churn_corr.abs().idxmax())
            top_r = float(churn_corr.loc[top_feat])
            title = f"{n_cols} numeric features: strongest churn correlation {top_feat} (r={top_r:.2f})"
        else:
            title = f"Subscriber feature correlation matrix ({n_cols} numeric features)"
    elif n_cols > 1:
        mask = ~np.eye(n_cols, dtype=bool)
        off_diag = corr.to_numpy(dtype=float)[mask]
        finite_vals = off_diag[np.isfinite(off_diag)]
        max_abs_r = float(np.max(np.abs(finite_vals))) if len(finite_vals) else 0.0
        title = f"Feature correlation matrix ({n_cols} features, max |r|={max_abs_r:.2f})"
    else:
        title = f"Feature correlation matrix ({n_cols} feature)"

    fig, ax = plt.subplots(figsize=(9.5, 7.5))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        square=True,
        linewidths=0.4,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title(title)
    fig.tight_layout()
    return fig
