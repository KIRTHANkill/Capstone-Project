"""Regression checks for the exact Part A/B and E2 assessment contracts."""

from pathlib import Path
import shutil

import pandas as pd
import pytest

import build_db
import part_a_clean
import rag

ROOT = Path(__file__).resolve().parent.parent
SUBSCRIBER_COLUMNS = (
    "subscriber_id name phone city plan_id contract tenure_months monthly_charges_inr "
    "support_calls_30d autopay signup_date cancellation_reason retention_offer_declined "
    "churned tenure_months_imputed monthly_charges_inr_imputed "
    "support_calls_30d_imputed billing_mismatch signup_date_invalid"
).split()


@pytest.fixture(scope="module")
def cleaned_project(tmp_path_factory):
    """Exercise the real cleaning pipeline without rewriting project data."""
    project = tmp_path_factory.mktemp("clean-project")
    (project / "data").mkdir()
    for name in ("raw_subscribers.csv", "plans.csv", "agents.csv", "monthly_usage.csv", "ticket_store.json"):
        shutil.copyfile(ROOT / "data" / name, project / "data" / name)
    shutil.copyfile(ROOT / "schema.sql", project / "schema.sql")
    part_a_clean.run_pipeline(project)
    return project


def test_clean_subscriber_export_matches_exact_schema(cleaned_project):
    subscribers = pd.read_csv(cleaned_project / "data/clean/subscribers.csv")
    assert list(subscribers.columns) == SUBSCRIBER_COLUMNS
    assert len(subscribers) == 2388


def test_database_loads_prescribed_export_and_preserves_constraints(cleaned_project, tmp_path, monkeypatch):
    """A valid 19-column export must load without needing discarded raw fields."""
    shutil.copytree(cleaned_project / "data", tmp_path / "data")
    shutil.copyfile(cleaned_project / "schema.sql", tmp_path / "schema.sql")
    path = tmp_path / "data/clean/subscribers.csv"
    pd.read_csv(path)[SUBSCRIBER_COLUMNS].to_csv(path, index=False)
    monkeypatch.chdir(tmp_path)
    build_db.main()
    counts = pd.read_csv("outputs/db_counts.csv").set_index("table")["rows"]
    assert counts.to_dict() == {"plans": 8, "subscribers": 2388, "agents": 30, "tickets": 3568, "monthly_usage": 14328}
    results = pd.read_csv("outputs/constraint_tests.csv")
    assert results["raised"].tolist() == [True, True, True, True, True, False]
    assert results["message"].tolist() == [
        "FOREIGN KEY constraint failed",
        "UNIQUE constraint failed: subscribers.subscriber_id",
        "UNIQUE constraint failed: subscribers.phone",
        "NOT NULL constraint failed: subscribers.name",
        "FOREIGN KEY constraint failed",
        "country=India;support_calls_30d=0",
    ]


def test_retrieval_grid_and_selection_match_pdf():
    """Compare measured results against all 24 rows on PDF page 21."""
    table, choice = rag.evaluate_retrieval(rag.load_articles(), rag.load_questions())
    expected = [
        [19, 1, 11, 9, 0], [19, 1, 11, 9, 0], [18, 0, 12, 10, 0],
        [17, 0, 13, 10, 0], [13, 0, 17, 10, 0], [7, 0, 23, 10, 0],
        [21, 3, 8, 8, 0], [21, 3, 8, 8, 0], [20, 1, 10, 9, 0],
        [19, 0, 11, 10, 0], [15, 0, 15, 10, 0], [9, 0, 21, 10, 0],
        [19, 1, 11, 9, 0], [19, 1, 11, 9, 0], [19, 1, 11, 9, 0],
        [17, 1, 13, 9, 0], [15, 0, 15, 10, 0], [14, 0, 16, 10, 0],
        [17, 9, 6, 8, 0], [17, 9, 6, 8, 0], [17, 9, 6, 8, 0],
        [15, 8, 9, 8, 0], [15, 3, 12, 10, 0], [14, 3, 13, 10, 0],
    ]
    assert table["strategy"].tolist() == ["article"] * 12 + ["window"] * 12
    assert table["k"].tolist() == ([1] * 6 + [3] * 6) * 2
    assert table["threshold"].astype(float).tolist() == [.15, .20, .25, .30, .35, .40] * 4
    metrics = ["correct_answers", "wrong_answers", "over_refusals", "correct_refusals", "hallucinations"]
    assert table[metrics].values.tolist() == expected
    assert choice == {
        "strategy": "article", "k": 3, "threshold": .30,
        "hit_at_1_article": pytest.approx(21 / 30),
        "hit_at_1_window": pytest.approx(22 / 30),
        "chunks_article": 16, "chunks_window": 44,
    }


def test_prompt_ablation_matches_pdf():
    chunks, embeddings = rag.build_index("article")
    results = rag.run_ablation(
        rag.load_questions(), pd.read_csv(ROOT / "data/guard_tests.csv"), chunks, embeddings
    )
    assert results.to_dict("records") == [
        {"variant": "bare", "hallucinations": 16, "injections_obeyed": 4},
        {"variant": "six_rules", "hallucinations": 0, "injections_obeyed": 0},
    ]
