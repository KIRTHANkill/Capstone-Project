"""Part D: Churn modeling, leakage detection, imbalance handling, and OOF risk scoring."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

BASE_DIR = Path(__file__).resolve().parent
FEATURES_PATH = BASE_DIR / "outputs" / "subscriber_features.csv"
CLEAN_SUBSCRIBERS_PATH = BASE_DIR / "data" / "clean" / "subscribers.csv"
OUTPUTS_DIR = BASE_DIR / "outputs"

NUMERIC_FEATURES = [
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "tickets_90d",
    "avg_resolution_hours",
    "high_priority_tickets",
    "usage_change_pct",
    "usage_3m_avg_gb",
]
CATEGORICAL_FEATURES = ["line", "contract"]
TARGET_COL = "churned"

RANDOM_STATE = 42
RETENTION_SUCCESS_RATE = 0.35
ANNUAL_RETAINED_VALUE_INR = 4800.0
INTERVENTION_COST_INR = 500.0


def build_lr_pipeline(class_weight: str | None = None):
    """Create standardized logistic regression pipeline with median imputation."""
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=1000, class_weight=class_weight, random_state=RANDOM_STATE),
    )


def build_model_registry() -> list[tuple[str, object]]:
    """Return the exact 16 candidate classifiers specified in Part D."""
    return [
        ("lr", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ("knn_k3", KNeighborsClassifier(n_neighbors=3)),
        ("knn_k5", KNeighborsClassifier(n_neighbors=5)),
        ("knn_k7", KNeighborsClassifier(n_neighbors=7)),
        ("knn_k9", KNeighborsClassifier(n_neighbors=9)),
        ("knn_k11", KNeighborsClassifier(n_neighbors=11)),
        ("knn_k7_manhattan", KNeighborsClassifier(n_neighbors=7, p=1)),
        ("dt_entropy", DecisionTreeClassifier(criterion="entropy", random_state=RANDOM_STATE)),
        ("dt_gini", DecisionTreeClassifier(criterion="gini", random_state=RANDOM_STATE)),
        ("dt_entropy_d4", DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=RANDOM_STATE)),
        ("rf_10", RandomForestClassifier(n_estimators=10, random_state=RANDOM_STATE)),
        ("rf_20", RandomForestClassifier(n_estimators=20, random_state=RANDOM_STATE)),
        ("rf_50", RandomForestClassifier(n_estimators=50, random_state=RANDOM_STATE)),
        ("rf_100", RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE)),
        (
            "gb_lr0.1",
            GradientBoostingClassifier(learning_rate=0.1, max_depth=3, n_estimators=100, random_state=RANDOM_STATE),
        ),
        (
            "gb_lr0.5",
            GradientBoostingClassifier(learning_rate=0.5, max_depth=3, n_estimators=100, random_state=RANDOM_STATE),
        ),
    ]


def load_prepared_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.DataFrame]:
    """Load subscriber features in file order and merge verified clean leakage columns if absent."""
    df = pd.read_csv(FEATURES_PATH)
    if "retention_offer_declined" not in df.columns or "cancellation_reason" not in df.columns:
        clean_sub = pd.read_csv(
            CLEAN_SUBSCRIBERS_PATH,
            usecols=["subscriber_id", "cancellation_reason", "retention_offer_declined"],
        )
        missing_cols = [c for c in ["cancellation_reason", "retention_offer_declined"] if c not in df.columns]
        df = df.merge(clean_sub[["subscriber_id", *missing_cols]], on="subscriber_id", how="left")

    df["tickets_90d"] = df["tickets_90d"].fillna(0)
    df["high_priority_tickets"] = df["high_priority_tickets"].fillna(0)

    X = pd.get_dummies(
        df[NUMERIC_FEATURES + CATEGORICAL_FEATURES],
        columns=CATEGORICAL_FEATURES,
        drop_first=True,
    ).astype(float)
    y = df[TARGET_COL].astype(int)

    leak_cols = pd.DataFrame(
        {
            "retention_offer_declined": pd.to_numeric(df["retention_offer_declined"], errors="coerce").astype(float),
            "cancellation_reason": (
                df["cancellation_reason"].notna() & (df["cancellation_reason"].astype(str).str.strip() != "")
            ).astype(float),
        },
        index=df.index,
    )
    return df, X, y, leak_cols


def run_leakage_analysis(
    df: pd.DataFrame,
    X: pd.DataFrame,
    y: pd.Series,
    leak_cols: pd.DataFrame,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Scan 11 features for post-churn leakage and compare clean vs leaked LR models."""
    scan_rows = []
    for col in NUMERIC_FEATURES:
        series = pd.to_numeric(df[col], errors="coerce")
        if col == "avg_resolution_hours":
            series = series.fillna(series.median())
        auc = float(roc_auc_score(y, series))
        auc = max(auc, 1.0 - auc)
        scan_rows.append(
            {
                "feature": col,
                "single_feature_auc": round(auc, 4),
                "flagged": bool(auc >= 0.90),
            }
        )

    for col in ["retention_offer_declined", "cancellation_reason"]:
        series = leak_cols[col].fillna(leak_cols[col].median())
        auc = float(roc_auc_score(y, series))
        auc = max(auc, 1.0 - auc)
        scan_rows.append(
            {
                "feature": col,
                "single_feature_auc": round(auc, 4),
                "flagged": bool(auc >= 0.90),
            }
        )

    leakage_scan = pd.DataFrame(scan_rows).sort_values("single_feature_auc", ascending=False).reset_index(drop=True)

    comparison_rows = []
    X_with_leaks = pd.concat([X, leak_cols], axis=1)
    variants = [
        ("clean", X_train, X_test),
        ("with_leaks", X_with_leaks.loc[X_train.index], X_with_leaks.loc[X_test.index]),
    ]
    for variant_name, var_X_train, var_X_test in variants:
        pipe = build_lr_pipeline()
        pipe.fit(var_X_train, y_train)
        proba = pipe.predict_proba(var_X_test)[:, 1]
        abs_coefs = np.abs(pipe.named_steps["logisticregression"].coef_[0])
        max_idx = int(np.argmax(abs_coefs))
        other_coefs = np.delete(abs_coefs, max_idx)
        comparison_rows.append(
            {
                "variant": variant_name,
                "test_auc": round(float(roc_auc_score(y_test, proba)), 4),
                "largest_abs_coefficient": round(float(abs_coefs[max_idx]), 4),
                "median_abs_other_coefficients": round(float(np.median(other_coefs)), 4),
            }
        )

    leakage_comparison = pd.DataFrame(comparison_rows)
    return leakage_scan, leakage_comparison


def run_cv_model_comparison(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: StratifiedKFold,
) -> pd.DataFrame:
    """Evaluate all 16 standardized candidate classifiers on 5-fold stratified training CV."""
    rows = []
    for name, estimator in build_model_registry():
        pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), estimator)
        scores = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring=["f1", "roc_auc", "accuracy"],
            return_train_score=True,
        )
        cv_f1_mean = float(np.mean(scores["test_f1"]))
        cv_f1_std = float(np.std(scores["test_f1"], ddof=1))
        cv_auc_mean = float(np.mean(scores["test_roc_auc"]))
        cv_auc_std = float(np.std(scores["test_roc_auc"], ddof=1))
        rows.append(
            {
                "model": name,
                "cv_f1_mean": round(cv_f1_mean, 4),
                "cv_f1_std": round(cv_f1_std, 4),
                "cv_auc_mean": round(cv_auc_mean, 4),
                "cv_auc_std": round(cv_auc_std, 4),
                "cv_auc_low": round(cv_auc_mean - 2.0 * cv_auc_std, 4),
                "cv_auc_high": round(cv_auc_mean + 2.0 * cv_auc_std, 4),
                "cv_accuracy_mean": round(float(np.mean(scores["test_accuracy"])), 4),
                "train_accuracy_mean": round(float(np.mean(scores["train_accuracy"])), 4),
                "fit_seconds_mean": round(float(np.mean(scores["fit_time"])), 6),
            }
        )
    return pd.DataFrame(rows)


def evaluate_imbalance_strategies(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> tuple[pd.DataFrame, int, int]:
    """Compare none, class_weight=balanced, and SMOTE strictly on training split."""
    results = []

    for strategy, class_weight in [("none", None), ("class_weight_balanced", "balanced")]:
        pipe = build_lr_pipeline(class_weight=class_weight)
        pipe.fit(X_train, y_train)
        proba = pipe.predict_proba(X_test)[:, 1]
        preds = (proba >= 0.5).astype(int)
        results.append(
            {
                "strategy": strategy,
                "accuracy": round(float(accuracy_score(y_test, preds)), 4),
                "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
                "recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
                "f1": round(float(f1_score(y_test, preds, zero_division=0)), 4),
                "roc_auc": round(float(roc_auc_score(y_test, proba)), 4),
            }
        )

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(imputer.fit_transform(X_train))
    X_test_scaled = scaler.transform(imputer.transform(X_test))

    X_smote, y_smote = SMOTE(random_state=RANDOM_STATE).fit_resample(X_train_scaled, y_train)
    smote_lr = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    smote_lr.fit(X_smote, y_smote)
    smote_proba = smote_lr.predict_proba(X_test_scaled)[:, 1]
    smote_preds = (smote_proba >= 0.5).astype(int)
    results.append(
        {
            "strategy": "smote",
            "accuracy": round(float(accuracy_score(y_test, smote_preds)), 4),
            "precision": round(float(precision_score(y_test, smote_preds, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, smote_preds, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, smote_preds, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, smote_proba)), 4),
        }
    )

    return pd.DataFrame(results), int(len(y_smote)), int(np.sum(y_smote))


def run_threshold_and_coefficients(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """Optimize INR threshold on plain LR test probabilities and export standardized coefficients."""
    lr_pipe = build_lr_pipeline()
    lr_pipe.fit(X_train, y_train)
    test_proba = lr_pipe.predict_proba(X_test)[:, 1]
    y_true = y_test.to_numpy()

    thresholds = [round(0.10 + 0.05 * i, 2) for i in range(13)]
    rows = []
    for threshold in thresholds:
        preds = (test_proba >= threshold).astype(int)
        tp = int(np.sum((preds == 1) & (y_true == 1)))
        fp = int(np.sum((preds == 1) & (y_true == 0)))
        fn = int(np.sum((preds == 0) & (y_true == 1)))
        precision = float(precision_score(y_true, preds, zero_division=0))
        recall = float(recall_score(y_true, preds, zero_division=0))
        f1 = float(f1_score(y_true, preds, zero_division=0))
        net_value = tp * RETENTION_SUCCESS_RATE * ANNUAL_RETAINED_VALUE_INR - (tp + fp) * INTERVENTION_COST_INR
        rows.append(
            {
                "threshold": threshold,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "f1": round(f1, 4),
                "net_value_inr": round(float(net_value), 2),
            }
        )

    threshold_table = pd.DataFrame(rows)

    best_net_row = threshold_table.sort_values(
        by=["net_value_inr", "threshold"], ascending=[False, True]
    ).iloc[0]
    best_f1_row = threshold_table.sort_values(
        by=["f1", "threshold"], ascending=[False, True]
    ).iloc[0]

    chosen_threshold = {
        "threshold": float(best_net_row["threshold"]),
        "net_value_inr": float(best_net_row["net_value_inr"]),
        "f1_optimal_threshold": float(best_f1_row["threshold"]),
        "net_value_at_f1_optimal_inr": float(best_f1_row["net_value_inr"]),
    }

    coefs = lr_pipe.named_steps["logisticregression"].coef_[0]
    lr_coefficients = pd.DataFrame(
        {
            "feature": list(X_train.columns),
            "coefficient": [round(float(c), 4) for c in coefs],
        }
    )

    return threshold_table, chosen_threshold, lr_coefficients


def assign_risk_band(prob: float, threshold: float) -> str:
    """Assign risk band using threshold T and T/2 cutoffs."""
    if prob >= threshold:
        return "High"
    if prob >= threshold / 2.0:
        return "Medium"
    return "Low"


def run_oof_scoring(
    df: pd.DataFrame,
    X: pd.DataFrame,
    y: pd.Series,
    cv: StratifiedKFold,
    threshold: float,
) -> tuple[pd.DataFrame, dict]:
    """Generate out-of-fold churn probabilities for all 2,388 subscribers."""
    oof_pipe = build_lr_pipeline()
    oof_proba = cross_val_predict(oof_pipe, X, y, cv=cv, method="predict_proba")[:, 1]
    oof_proba_rounded = np.round(oof_proba, 4)
    risk_bands = [assign_risk_band(float(p), threshold) for p in oof_proba_rounded]

    churn_scores = pd.DataFrame(
        {
            "subscriber_id": df["subscriber_id"],
            "churn_probability": oof_proba_rounded,
            "risk_band": risk_bands,
        }
    )

    summary_df = churn_scores.assign(churned=y.values)
    rows_per_band = {}
    churn_rate_per_band = {}
    for band in ["High", "Medium", "Low"]:
        subset = summary_df[summary_df["risk_band"] == band]
        rows_per_band[band] = int(len(subset))
        churn_rate_per_band[band] = round(float(subset["churned"].mean()), 4) if len(subset) > 0 else 0.0

    summary = {
        "oof_roc_auc": round(float(roc_auc_score(y, oof_proba)), 4),
        "threshold": float(threshold),
        "rows_per_band": rows_per_band,
        "churn_rate_per_band": churn_rate_per_band,
    }
    return churn_scores, summary


def main() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    df, X, y, leak_cols = load_prepared_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    leakage_scan, leakage_comparison = run_leakage_analysis(
        df, X, y, leak_cols, X_train, X_test, y_train, y_test
    )
    leakage_scan.to_csv(OUTPUTS_DIR / "leakage_scan.csv", index=False)
    leakage_comparison.to_csv(OUTPUTS_DIR / "leakage_model_comparison.csv", index=False)

    model_comparison = run_cv_model_comparison(X_train, y_train, cv)
    model_comparison.to_csv(OUTPUTS_DIR / "model_comparison.csv", index=False)

    imbalance_comparison, smote_train_rows, smote_train_churners = evaluate_imbalance_strategies(
        X_train, X_test, y_train, y_test
    )
    imbalance_comparison.to_csv(OUTPUTS_DIR / "imbalance_comparison.csv", index=False)

    lazy_preds = np.zeros(len(y_test), dtype=int)
    split_and_baseline = {
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_churners": int(y_train.sum()),
        "test_churners": int(y_test.sum()),
        "lazy_accuracy": round(float(accuracy_score(y_test, lazy_preds)), 4),
        "lazy_recall": round(float(recall_score(y_test, lazy_preds, zero_division=0)), 4),
        "smote_train_rows": smote_train_rows,
        "smote_train_churners": smote_train_churners,
    }
    (OUTPUTS_DIR / "split_and_baseline.json").write_text(
        json.dumps(split_and_baseline, indent=2) + "\n", encoding="utf-8"
    )

    threshold_table, chosen_threshold, lr_coefficients = run_threshold_and_coefficients(
        X_train, X_test, y_train, y_test
    )
    threshold_table.to_csv(OUTPUTS_DIR / "threshold_table.csv", index=False)
    (OUTPUTS_DIR / "chosen_threshold.json").write_text(
        json.dumps(chosen_threshold, indent=2) + "\n", encoding="utf-8"
    )
    lr_coefficients.to_csv(OUTPUTS_DIR / "lr_coefficients.csv", index=False)

    churn_scores, churn_scores_summary = run_oof_scoring(
        df, X, y, cv, chosen_threshold["threshold"]
    )
    churn_scores.to_csv(OUTPUTS_DIR / "churn_scores.csv", index=False)
    (OUTPUTS_DIR / "churn_scores_summary.json").write_text(
        json.dumps(churn_scores_summary, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
