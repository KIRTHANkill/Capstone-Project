"""Contract tests for Part C headless Matplotlib charts."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from charts import chart_city_bar, chart_corr_heatmap, chart_resolution_hist


def test_city_bar_contract():
    tickets = pd.read_csv("data/clean/tickets.csv")
    fig = chart_city_bar(tickets)
    ax = fig.axes[0]
    assert any(ch.isdigit() for ch in ax.get_title())
    assert ax.get_ylim()[0] == 0
    assert ax.get_legend() is None
    assert len(ax.patches) == 4
    plt.close(fig)


def test_resolution_hist_contract():
    tickets = pd.read_csv("data/clean/tickets.csv")
    fig = chart_resolution_hist(tickets)
    ax = fig.axes[0]
    assert any(ch.isdigit() for ch in ax.get_title())
    assert ax.get_ylim()[0] == 0
    assert len(ax.patches) > 5
    plt.close(fig)


def test_corr_heatmap_contract():
    features = pd.read_csv("outputs/subscriber_features.csv")
    fig = chart_corr_heatmap(features)
    ax = fig.axes[0]
    assert any(ch.isdigit() for ch in ax.get_title())
    assert len(ax.collections) >= 1
    plt.close(fig)


def test_charts_never_write_image_files(tmp_path, monkeypatch):
    tickets = pd.read_csv("data/clean/tickets.csv")
    features = pd.read_csv("outputs/subscriber_features.csv")
    monkeypatch.chdir(tmp_path)

    for fig in (
        chart_city_bar(tickets),
        chart_resolution_hist(tickets),
        chart_corr_heatmap(features),
    ):
        plt.close(fig)

    assert list(tmp_path.rglob("*.png")) == []
    assert list(tmp_path.rglob("*.jpg")) == []
    assert list(tmp_path.rglob("*.svg")) == []
