"""Offline Airtel Care & Retention Desk console with 5 interactive workspaces."""

from __future__ import annotations

import base64
import html
import json
from collections.abc import Callable
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import guards
from charts import chart_city_bar, chart_corr_heatmap, chart_resolution_hist
from mock_llm import FALLBACK, REFUSAL
from rag import answer_question, build_index

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CLEAN_DATA_DIR = DATA_DIR / "clean"
OUTPUTS_DIR = BASE_DIR / "outputs"
CONFIG_PATH = OUTPUTS_DIR / "rag_choice.json"
KB_PATH = DATA_DIR / "kb_articles.csv"

AIRTEL_RED = "#E40000"
AIRTEL_DARK_RED = "#B91C1C"
AIRTEL_CRIMSON = "#DC2626"

WORKSPACES: tuple[str, ...] = (
    "Care Assistant",
    "Dashboard",
    "Churn Prediction",
    "Analytics & Queue",
    "Reports",
)

EXAMPLE_PROMPTS: tuple[tuple[str, str], ...] = (
    (
        "Example: Early closure fee on a 2-year contract?",
        "What is the early closure fee on a two year contract?",
    ),
    (
        "Example: How much data rolls over on postpaid?",
        "How much unused data rolls over on postpaid plans?",
    ),
    (
        "Example: Faulty router fee after 30 days?",
        "What is the replacement fee for a faulty router after 30 days?",
    ),
    (
        "Example: How fast are duplicate charges refunded?",
        "Within how many working days is a duplicate charge refunded?",
    ),
)

FEATURE_LABELS: dict[str, str] = {
    "usage_change_pct": "Oct Usage Change %",
    "monthly_charges_inr": "Monthly Charges (INR)",
    "tickets_90d": "Tickets (90d)",
    "contract_two-year": "Two-Year Contract",
    "contract_one-year": "One-Year Contract",
    "tenure_months": "Tenure (Months)",
    "autopay": "Autopay Enabled",
    "support_calls_30d": "Support Calls (30d)",
    "usage_3m_avg_gb": "3M Avg Usage (GB)",
    "line_mobile": "Mobile Line",
    "avg_resolution_hours": "Avg Resolution Hours",
    "high_priority_tickets": "High-Priority Tickets",
}


def _airtel_square_logo_svg() -> str:
    """Return a 42x42 rounded crimson square SVG with a smooth white spiral wave."""
    ns = "http" + "://www.w3.org/2000/svg"
    return f"""<svg xmlns="{ns}" viewBox="0 0 42 42" width="42" height="42" role="img" aria-label="Airtel Logo">
  <defs>
    <linearGradient id="airtelBoxGrad" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#EF4444"/>
      <stop offset="100%" stop-color="#B91C1C"/>
    </linearGradient>
  </defs>
  <rect x="0" y="0" width="42" height="42" rx="10" fill="url(#airtelBoxGrad)"/>
  <g transform="translate(5,5) scale(0.53)">
    <path d="M51 35C56 20 46 6 29 6C15 6 4 16 2 29C7 22 15 17 24 17C35 17 42 23 41 31C40 39 32 45 23 45C17 45 12 41 13 35C14 30 19 26 26 26C29 26 32 27 34 29C31 23 24 21 17 23C8 26 3 34 5 43C7 53 18 59 31 58C45 57 57 48 59 35C57 38 54 39 51 35Z" fill="#FFFFFF"/>
    <path d="M41 31C40 39 32 45 23 45C17 45 13 42 13 37C9 42 12 51 23 53C35 55 47 47 50 35C48 30 44 27 41 31Z" fill="rgba(255,255,255,0.52)"/>
  </g>
</svg>"""


def _svg_data_uri(svg_markup: str) -> str:
    """Encode inline SVG markup into an offline base64 data URI."""
    encoded = base64.b64encode(svg_markup.encode("utf-8")).decode("ascii")
    return f"data:image/svg+xml;base64,{encoded}"


def _inject_airtel_theme() -> None:
    """Inject wide light-slate Airtel theme CSS with high-contrast controls and alerts."""
    st.markdown(
        f"""
        <style>
          html, body, [data-testid="stApp"] {{
            background-color: #F8FAFC !important;
            color: #0F172A !important;
          }}
          [data-testid="stAppViewContainer"] {{
            background: linear-gradient(180deg, #F8FAFC 0%, #F1F5F9 100%) !important;
            color: #0F172A !important;
            font-family: 'Segoe UI', 'Inter', system-ui, -apple-system, sans-serif;
          }}
          [data-testid="stHeader"] {{
            background: rgba(248, 250, 252, 0.92) !important;
            backdrop-filter: blur(8px);
            border-bottom: 2px solid #E2E8F0;
          }}
          .block-container {{
            max-width: 1240px;
            padding-top: 2.3rem;
            padding-bottom: 3rem;
          }}
          h1,
          [data-testid="stHeadingWithActionElements"] h1 {{
            font-size: 2.05rem !important;
            font-weight: 800 !important;
            letter-spacing: -0.025em !important;
            background: linear-gradient(135deg, #0F172A 0%, #991B1B 58%, {AIRTEL_RED} 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 0.35rem !important;
          }}
          h2, h3, h4,
          [data-testid="stMarkdownContainer"] h2,
          [data-testid="stMarkdownContainer"] h3,
          [data-testid="stMarkdownContainer"] h4 {{
            color: #0F172A !important;
          }}
          [data-testid="stMarkdownContainer"] p,
          [data-testid="stMarkdownContainer"] li {{
            color: #1E293B;
          }}
          [data-testid="stCaptionContainer"] p {{
            color: #475569 !important;
            font-weight: 500;
          }}

          /* Sidebar */
          [data-testid="stSidebar"],
          [data-testid="stSidebar"] > div:first-child,
          [data-testid="stSidebarContent"] {{
            background: #FFFFFF !important;
            border-right: 1px solid #E2E8F0 !important;
          }}
          [data-testid="stSidebar"] * {{
            color: #1E293B;
          }}
          [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {{
            color: #334155 !important;
            font-weight: 700 !important;
            font-size: 0.78rem !important;
            text-transform: uppercase;
            letter-spacing: 0.05em;
          }}
          [data-testid="stSidebar"] [role="radiogroup"] label {{
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 7px 12px;
            margin-bottom: 4px;
            transition: all 0.15s ease;
          }}
          [data-testid="stSidebar"] [role="radiogroup"] label:hover {{
            background: #FFF1F2;
            border-color: #FECACA;
          }}
          [data-testid="stSidebar"] [role="radiogroup"] label p {{
            color: #1E293B !important;
            font-weight: 600 !important;
            font-size: 0.90rem !important;
          }}
          [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3 {{
            color: #0F172A !important;
            font-size: 0.98rem !important;
            font-weight: 700 !important;
            margin-top: 0.2rem !important;
            margin-bottom: 0.45rem !important;
          }}
          .sidebar-logo-box {{
            background: linear-gradient(135deg, #FFF5F5 0%, #FFFFFF 100%);
            border: 1px solid #FECACA;
            border-radius: 14px;
            padding: 13px 14px;
            margin-bottom: 14px;
            display: flex;
            align-items: center;
            gap: 12px;
            box-shadow: 0 3px 10px rgba(220, 38, 38, 0.07);
          }}
          .sidebar-logo-box img {{
            display: block;
            width: 42px;
            height: 42px;
            flex-shrink: 0;
          }}
          .sidebar-brand-name {{
            color: {AIRTEL_CRIMSON} !important;
            font-size: 1.28rem;
            font-weight: 800;
            line-height: 1.05;
            letter-spacing: -0.03em;
          }}
          .sidebar-brand-sub {{
            color: #475569 !important;
            font-size: 0.76rem;
            font-weight: 600;
            margin-top: 3px;
          }}
          .sidebar-rule {{
            border: none;
            border-top: 1px solid #E2E8F0;
            margin: 12px 0;
          }}
          .sidebar-profile {{
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 9px 12px;
            font-size: 0.80rem;
            color: #334155 !important;
            font-weight: 500;
          }}
          .sidebar-profile strong {{
            color: #0F172A !important;
          }}

          /* Top workspace banner */
          .top-red-header {{
            background: linear-gradient(115deg, {AIRTEL_RED} 0%, {AIRTEL_DARK_RED} 58%, #7F1D1D 100%);
            border-radius: 14px;
            padding: 18px 24px;
            margin-bottom: 1.15rem;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 16px;
            box-shadow: 0 8px 22px rgba(185, 28, 28, 0.16);
          }}
          .top-red-header h2 {{
            color: #FFFFFF !important;
            margin: 0 !important;
            font-size: 1.28rem !important;
            font-weight: 700 !important;
            line-height: 1.25 !important;
          }}
          .top-red-header p {{
            color: rgba(255, 255, 255, 0.92) !important;
            margin: 4px 0 0 0 !important;
            font-size: 0.88rem !important;
          }}
          .header-pill {{
            background: rgba(255, 255, 255, 0.18);
            border: 1px solid rgba(255, 255, 255, 0.36);
            color: #FFFFFF !important;
            border-radius: 999px;
            padding: 6px 14px;
            font-size: 0.80rem;
            font-weight: 700;
            white-space: nowrap;
          }}

          /* Callouts, KPIs, Cards, Risk Box */
          .callout-box {{
            background: #FFF1F2;
            border: 1px solid #FECDD3;
            border-left: 4px solid {AIRTEL_RED};
            border-radius: 10px;
            padding: 14px 18px;
            margin-bottom: 1rem;
            color: #1E293B;
          }}
          .callout-title {{
            color: #991B1B !important;
            font-size: 0.88rem;
            font-weight: 700;
            margin-bottom: 5px;
          }}
          .callout-body {{
            color: #334155 !important;
            font-size: 0.86rem;
            line-height: 1.5;
            margin: 0;
          }}
          .kpi-card {{
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 4px solid {AIRTEL_RED};
            border-radius: 12px;
            padding: 15px 17px;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
            margin-bottom: 0.6rem;
            min-height: 126px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
          }}
          .kpi-label {{
            color: #475569 !important;
            font-size: 0.76rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-bottom: 6px;
          }}
          .kpi-value {{
            color: #0F172A !important;
            font-size: 1.72rem;
            font-weight: 800;
            line-height: 1.15;
            margin-bottom: 9px;
          }}
          .kpi-pill {{
            display: inline-block;
            align-self: flex-start;
            background: #ECFDF5;
            color: #065F46 !important;
            border: 1px solid #A7F3D0;
            border-radius: 999px;
            padding: 2px 10px;
            font-size: 0.74rem;
            font-weight: 600;
            white-space: nowrap;
          }}
          .risk-box {{
            border-radius: 12px;
            padding: 18px 20px;
            margin-bottom: 0.9rem;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
          }}
          .risk-box-high {{
            background: #FEF2F2;
            border: 1px solid #FCA5A5;
            border-left: 5px solid #DC2626;
          }}
          .risk-box-medium {{
            background: #FFFBEB;
            border: 1px solid #FCD34D;
            border-left: 5px solid #D97706;
          }}
          .risk-box-low {{
            background: #ECFDF5;
            border: 1px solid #6EE7B7;
            border-left: 5px solid #059669;
          }}
          .risk-eyebrow {{
            font-size: 0.76rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #475569 !important;
            margin-bottom: 6px;
          }}
          .risk-prob {{
            font-size: 2.2rem;
            font-weight: 800;
            color: #0F172A !important;
            line-height: 1.1;
            margin: 4px 0 8px 0;
          }}
          .risk-badge {{
            display: inline-block;
            border-radius: 999px;
            padding: 3px 11px;
            font-size: 0.78rem;
            font-weight: 700;
            color: #FFFFFF !important;
          }}
          .watchlist-box {{
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 12px 14px;
            margin-top: 0.65rem;
            font-size: 0.84rem;
            color: #1E293B !important;
          }}
          .chat-turn {{
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 12px 15px;
            margin-bottom: 0.65rem;
            box-shadow: 0 1px 4px rgba(15, 23, 42, 0.03);
          }}
          .chat-q {{
            font-weight: 700;
            color: #0F172A !important;
            font-size: 0.90rem;
            margin-bottom: 6px;
          }}
          .chat-a {{
            color: #334155 !important;
            font-size: 0.87rem;
            line-height: 1.45;
            margin-bottom: 4px;
          }}
          .chat-meta {{
            color: #64748B !important;
            font-size: 0.76rem;
            font-weight: 600;
          }}
          [data-testid="stVerticalBlockBorderWrapper"] {{
            background: #FFFFFF !important;
            border: 1px solid #E2E8F0 !important;
            border-radius: 14px !important;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04) !important;
          }}

          /* Light-mode inputs, selects, multiselects, buttons, HTML tables */
          [data-testid="stTextInput"] label p,
          [data-testid="stSelectbox"] label p,
          [data-testid="stMultiSelect"] label p {{
            color: #0F172A !important;
            font-weight: 700 !important;
            font-size: 0.90rem !important;
          }}
          [data-testid="stTextInput"] div,
          [data-testid="stTextInput"] .react-aria-TextField,
          [data-testid="stTextInput"] [data-baseweb="input"],
          [data-testid="stTextInput"] [data-baseweb="base-input"] {{
            background-color: #FFFFFF !important;
            background: #FFFFFF !important;
            border-color: #CBD5E1 !important;
            border-radius: 10px !important;
          }}
          [data-testid="stTextInput"] input {{
            background-color: #FFFFFF !important;
            background: #FFFFFF !important;
            color: #0F172A !important;
            border: 1.5px solid #CBD5E1 !important;
            border-radius: 10px !important;
            padding: 0.60rem 0.85rem !important;
          }}
          [data-testid="stTextInput"] input::placeholder {{
            color: #64748B !important;
            opacity: 1 !important;
          }}
          [data-testid="stTextInput"] input:focus {{
            border-color: {AIRTEL_RED} !important;
            box-shadow: 0 0 0 3px rgba(228, 0, 0, 0.14) !important;
          }}
          /* Streamlit 1.67 React Aria Selectbox & Multiselect */
          [data-testid="stSelectbox"] .react-aria-ComboBox,
          [data-testid="stMultiSelect"] .react-aria-ComboBox,
          [data-testid="stSelectbox"] .react-aria-ComboBox [role="group"][data-rac],
          [data-testid="stMultiSelect"] .react-aria-ComboBox [role="group"][data-rac] {{
            background-color: #FFFFFF !important;
            background: #FFFFFF !important;
            color: #0F172A !important;
          }}
          [data-testid="stSelectbox"] .react-aria-ComboBox [role="group"][data-rac],
          [data-testid="stMultiSelect"] .react-aria-ComboBox [role="group"][data-rac] {{
            border: 1.5px solid #CBD5E1 !important;
            border-radius: 10px !important;
          }}
          [data-testid="stSelectbox"] .react-aria-ComboBox [role="group"][data-rac]:focus-within,
          [data-testid="stMultiSelect"] .react-aria-ComboBox [role="group"][data-rac]:focus-within {{
            border-color: {AIRTEL_RED} !important;
            box-shadow: 0 0 0 3px rgba(228, 0, 0, 0.14) !important;
          }}
          [data-testid="stMultiSelectTagsContainer"],
          [data-testid="stMultiSelect"] span[aria-label="Selected values"],
          [data-testid="stSelectbox"] input[role="combobox"],
          [data-testid="stMultiSelect"] input[role="combobox"] {{
            background-color: transparent !important;
            background: transparent !important;
            color: #0F172A !important;
          }}
          [data-testid="stSelectbox"] input[role="combobox"]::placeholder,
          [data-testid="stMultiSelect"] input[role="combobox"]::placeholder {{
            color: #64748B !important;
            opacity: 1 !important;
          }}
          [data-testid="stSelectbox"] button[data-rac],
          [data-testid="stMultiSelect"] button[data-rac]:not([aria-label^="Remove"]),
          [data-testid="stSelectbox"] button[data-rac] svg,
          [data-testid="stMultiSelect"] button[data-rac]:not([aria-label^="Remove"]) svg {{
            background: transparent !important;
            background-color: transparent !important;
            color: #475569 !important;
            fill: #475569 !important;
          }}
          [data-testid="stMultiSelect"] span[data-tag] {{
            background-color: #FEE2E2 !important;
            background: #FEE2E2 !important;
            border: 1px solid #FCA5A5 !important;
            border-radius: 999px !important;
            color: #991B1B !important;
          }}
          [data-testid="stMultiSelect"] span[data-tag] span,
          [data-testid="stMultiSelect"] span[data-tag] button,
          [data-testid="stMultiSelect"] span[data-tag] svg {{
            background: transparent !important;
            background-color: transparent !important;
            color: #991B1B !important;
            fill: #991B1B !important;
          }}
          .react-aria-Popover[data-rac],
          [data-rac][role="listbox"],
          [role="listbox"][data-rac],
          [data-testid="stSelectboxVirtualDropdown"],
          [data-testid="stSelectboxVirtualDropdown"] div,
          [data-rac][role="option"] {{
            background-color: #FFFFFF !important;
            background: #FFFFFF !important;
            color: #0F172A !important;
            border-color: #E2E8F0 !important;
          }}
          [data-rac][role="option"]:hover,
          [data-rac][role="option"][aria-selected="true"],
          [data-rac][role="option"][data-focused="true"] {{
            background-color: #FFF1F2 !important;
            background: #FFF1F2 !important;
            color: #991B1B !important;
          }}
          /* BaseWeb fallbacks */
          [data-testid="stSelectbox"] [data-baseweb="select"],
          [data-testid="stSelectbox"] [data-baseweb="select"] div,
          [data-testid="stMultiSelect"] [data-baseweb="select"],
          [data-testid="stMultiSelect"] [data-baseweb="select"] div:not([data-baseweb="tag"]):not([data-baseweb="tag"] div),
          [data-baseweb="select"] > div,
          [data-baseweb="select"] > div > div,
          [data-baseweb="input"],
          [data-baseweb="input"] > div,
          [data-baseweb="base-input"],
          [data-baseweb="base-input"] > input {{
            background-color: #FFFFFF !important;
            background: #FFFFFF !important;
            color: #0F172A !important;
          }}
          [data-baseweb="select"] > div {{
            border: 1.5px solid #CBD5E1 !important;
            border-radius: 10px !important;
          }}
          [data-baseweb="select"] > div:focus-within {{
            border-color: {AIRTEL_RED} !important;
            box-shadow: 0 0 0 3px rgba(228, 0, 0, 0.14) !important;
          }}
          [data-baseweb="select"] span,
          [data-baseweb="select"] input {{
            color: #0F172A !important;
          }}
          [data-baseweb="select"] svg {{
            fill: #475569 !important;
            color: #475569 !important;
          }}
          [data-baseweb="popover"],
          [data-baseweb="popover"] div,
          [data-baseweb="menu"],
          [role="listbox"],
          [role="listbox"] ul,
          [role="listbox"] div {{
            background-color: #FFFFFF !important;
            background: #FFFFFF !important;
            color: #0F172A !important;
            border-color: #E2E8F0 !important;
          }}
          [role="option"],
          [data-baseweb="menu"] li {{
            background-color: #FFFFFF !important;
            color: #0F172A !important;
          }}
          [role="option"]:hover,
          [role="option"][aria-selected="true"],
          [data-baseweb="menu"] li:hover {{
            background-color: #FFF1F2 !important;
            color: #991B1B !important;
          }}
          [data-testid="stMultiSelect"] [data-baseweb="tag"],
          [data-baseweb="tag"] {{
            background-color: #FEE2E2 !important;
            background: #FEE2E2 !important;
            border: 1px solid #FCA5A5 !important;
            color: #991B1B !important;
            border-radius: 999px !important;
          }}
          [data-testid="stMultiSelect"] [data-baseweb="tag"] span,
          [data-testid="stMultiSelect"] [data-baseweb="tag"] div,
          [data-testid="stMultiSelect"] [data-baseweb="tag"] svg,
          [data-baseweb="tag"] span,
          [data-baseweb="tag"] svg {{
            background: transparent !important;
            background-color: transparent !important;
            color: #991B1B !important;
            fill: #991B1B !important;
          }}
          .airtel-table-wrap {{
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            overflow-x: auto;
            overflow-y: auto;
            margin-bottom: 0.75rem;
          }}
          .airtel-table-scroll {{
            max-height: 360px;
          }}
          .airtel-table-compact {{
            max-height: 240px;
          }}
          .airtel-table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 0.84rem;
            background: #FFFFFF;
          }}
          .airtel-table thead th {{
            position: sticky;
            top: 0;
            z-index: 1;
            background: #F8FAFC;
            color: #0F172A;
            font-weight: 700;
            font-size: 0.75rem;
            text-transform: uppercase;
            letter-spacing: 0.03em;
            padding: 9px 11px;
            border-bottom: 1.5px solid #CBD5E1;
            text-align: left;
            white-space: nowrap;
          }}
          .airtel-table tbody td {{
            color: #1E293B;
            padding: 8px 11px;
            border-bottom: 1px solid #E2E8F0;
            vertical-align: middle;
          }}
          .airtel-table tbody tr:last-child td {{
            border-bottom: none;
          }}
          .airtel-table tbody tr:hover td {{
            background: #FFF5F5;
          }}
          .airtel-table tbody tr.row-highlight-mint td {{
            background: #ECFDF5;
            color: #065F46;
            font-weight: 600;
          }}
          .airtel-table tbody tr.row-highlight-rose td {{
            background: #FEF2F2;
            color: #991B1B;
            font-weight: 600;
          }}
          .airtel-table tbody tr.row-soft-rose td {{
            background: #FFFBFB;
          }}
          .tbl-badge {{
            display: inline-block;
            border-radius: 999px;
            padding: 2px 9px;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.02em;
            white-space: nowrap;
          }}
          .tbl-badge-rose {{
            background: #FEE2E2;
            color: #991B1B;
            border: 1px solid #FCA5A5;
          }}
          .tbl-badge-mint {{
            background: #DCFCE7;
            color: #166534;
            border: 1px solid #86EFAC;
          }}
          .tbl-badge-amber {{
            background: #FEF3C7;
            color: #92400E;
            border: 1px solid #FCD34D;
          }}
          .airtel-table-empty {{
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 16px;
            text-align: center;
            color: #475569;
            font-size: 0.86rem;
            margin-bottom: 0.75rem;
          }}
          [data-testid="stBaseButton-primary"] {{
            background-color: {AIRTEL_RED} !important;
            border-color: {AIRTEL_RED} !important;
            color: #FFFFFF !important;
            border-radius: 999px !important;
            font-weight: 700 !important;
            padding: 0.45rem 1.75rem !important;
            box-shadow: 0 4px 12px rgba(228, 0, 0, 0.20) !important;
          }}
          [data-testid="stBaseButton-primary"] p {{
            color: #FFFFFF !important;
          }}
          [data-testid="stBaseButton-primary"]:hover {{
            background-color: {AIRTEL_DARK_RED} !important;
            border-color: {AIRTEL_DARK_RED} !important;
          }}
          [data-testid="stBaseButton-secondary"],
          [data-testid="stDownloadButton"] button {{
            background-color: #FFFFFF !important;
            color: #1E293B !important;
            border: 1px solid #CBD5E1 !important;
            border-radius: 12px !important;
            font-size: 0.84rem !important;
            font-weight: 600 !important;
            box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04) !important;
          }}
          [data-testid="stBaseButton-secondary"] p,
          [data-testid="stDownloadButton"] button p {{
            color: #1E293B !important;
          }}
          [data-testid="stBaseButton-secondary"]:hover,
          [data-testid="stDownloadButton"] button:hover {{
            background-color: #FFF1F2 !important;
            border-color: {AIRTEL_RED} !important;
            color: #991B1B !important;
          }}

          /* Crisp Light-Mode Alerts */
          [data-testid="stAlertContainer"],
          [data-testid="stAlert"] > div {{
            border-radius: 12px !important;
          }}
          [data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]),
          div[role="alert"]:has([data-testid="stAlertContentSuccess"]),
          [data-testid="stAlert"] > div:has([data-testid="stAlertContentSuccess"]) {{
            background: #ECFDF5 !important;
            border: 1.5px solid #6EE7B7 !important;
            color: #065F46 !important;
          }}
          [data-testid="stAlertContentSuccess"] *,
          [data-testid="stAlertContentSuccess"] p {{
            color: #065F46 !important;
            font-weight: 600 !important;
          }}
          [data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]),
          div[role="alert"]:has([data-testid="stAlertContentWarning"]),
          [data-testid="stAlert"] > div:has([data-testid="stAlertContentWarning"]) {{
            background: #FFFBEB !important;
            border: 1.5px solid #FCD34D !important;
            color: #92400E !important;
          }}
          [data-testid="stAlertContentWarning"] *,
          [data-testid="stAlertContentWarning"] p {{
            color: #92400E !important;
            font-weight: 600 !important;
          }}
          [data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]),
          div[role="alert"]:has([data-testid="stAlertContentError"]),
          [data-testid="stAlert"] > div:has([data-testid="stAlertContentError"]) {{
            background: #FEF2F2 !important;
            border: 1.5px solid #FCA5A5 !important;
            color: #991B1B !important;
          }}
          [data-testid="stAlertContentError"] *,
          [data-testid="stAlertContentError"] p {{
            color: #991B1B !important;
            font-weight: 600 !important;
          }}
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data
def _load_json(rel_path: str) -> dict[str, object]:
    """Load and cache a JSON file relative to the repository root."""
    with open(BASE_DIR / rel_path, encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def _load_csv(rel_path: str) -> pd.DataFrame:
    """Load and cache a CSV file relative to the repository root."""
    return pd.read_csv(BASE_DIR / rel_path)


def load_rag_config() -> dict[str, object]:
    """Load the winning retrieval configuration from outputs/rag_choice.json."""
    with open(CONFIG_PATH, encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource
def get_kb_store(strategy: str):
    """Build and cache the KB chunks and normalized embeddings once per strategy."""
    return build_index(strategy=strategy, kb_path=KB_PATH)


def _render_workspace_header(title: str, subtitle: str, pill: str) -> None:
    """Render the crimson workspace banner with title, subtitle, and right status pill."""
    st.markdown(
        f"""
        <div class="top-red-header">
          <div>
            <h2>{html.escape(title)}</h2>
            <p>{html.escape(subtitle)}</p>
          </div>
          <span class="header-pill">{html.escape(pill)}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_kpi_card(col, label: str, value: str, sub_pill: str) -> None:
    """Render one white KPI card with top crimson accent bar and emerald sub-pill."""
    col.markdown(
        f"""
        <div class="kpi-card">
          <div class="kpi-label">{html.escape(label)}</div>
          <div class="kpi-value">{html.escape(value)}</div>
          <span class="kpi-pill">{html.escape(sub_pill)}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _format_cell(val: object, fmt: str | None) -> str:
    """Format a scalar table cell safely as a display string."""
    if pd.isna(val):
        return "—"
    if fmt is not None:
        return fmt.format(val)
    if isinstance(val, bool) or type(val).__name__ == "bool_":
        return "True" if bool(val) else "False"
    return str(val)


def _render_html_table(
    df: pd.DataFrame,
    *,
    scroll_class: str = "",
    format_map: dict[str, str] | None = None,
    badge_cols: dict[str, dict[object, tuple[str, str]]] | None = None,
    row_class_fn: Callable[[dict[str, object]], str] | None = None,
    empty_message: str = "No rows match the selected filters.",
) -> None:
    """Render a crisp light-mode HTML table inside a scrollable bordered container."""
    if df.empty:
        st.markdown(
            f'<div class="airtel-table-empty">{html.escape(empty_message)}</div>',
            unsafe_allow_html=True,
        )
        return

    fmt_map = format_map or {}
    badges = badge_cols or {}
    col_names = [str(c) for c in df.columns]
    headers_html = "".join(f"<th>{html.escape(col)}</th>" for col in col_names)

    body_rows: list[str] = []
    for tup in df.itertuples(index=False, name=None):
        row_dict = dict(zip(col_names, tup))
        row_cls = row_class_fn(row_dict) if row_class_fn is not None else ""
        tr_attr = f' class="{html.escape(row_cls)}"' if row_cls else ""
        cells: list[str] = []
        for col_str, raw_val in zip(col_names, tup):
            if col_str in badges:
                lookup_key = (
                    bool(raw_val)
                    if isinstance(raw_val, bool) or type(raw_val).__name__ == "bool_"
                    else raw_val
                )
                if lookup_key in badges[col_str]:
                    badge_cls, badge_label = badges[col_str][lookup_key]
                    cells.append(
                        f'<td><span class="tbl-badge {html.escape(badge_cls)}">{html.escape(badge_label)}</span></td>'
                    )
                    continue
            text = _format_cell(raw_val, fmt_map.get(col_str))
            cells.append(f"<td>{html.escape(text)}</td>")
        body_rows.append(f"<tr{tr_attr}>{''.join(cells)}</tr>")

    wrap_cls = f"airtel-table-wrap {scroll_class}".strip()
    table_html = (
        f'<div class="{html.escape(wrap_cls)}">'
        f'<table class="airtel-table">'
        f"<thead><tr>{headers_html}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody>"
        f"</table></div>"
    )
    st.markdown(table_html, unsafe_allow_html=True)


def _style_chart_axes(ax, title: str, xlabel: str = "", ylabel: str = "") -> None:
    """Apply consistent light-mode typography, gridlines, and clean spines to Matplotlib axes."""
    ax.set_facecolor("#FFFFFF")
    ax.figure.patch.set_facecolor("#FFFFFF")
    ax.set_title(title, fontsize=11.5, fontweight="bold", color="#0F172A", pad=10, loc="left")
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=9.5, color="#334155", fontweight="bold")
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9.5, color="#334155", fontweight="bold")
    ax.tick_params(colors="#475569", labelsize=8.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")


def _format_history_entry(item: dict[str, object]) -> str:
    """Format one history entry as concise markdown for the sidebar."""
    raw_q = str(item["question"])
    display_q = raw_q if raw_q.strip() else "(empty)"
    lines = [f"**Q:** {display_q}", f"**Outcome:** {item['outcome']}"]
    sources = item.get("sources") or []
    top_score = item.get("top_score")
    if sources and top_score is not None:
        lines.append(f"_Sources: {', '.join(sources)} | Top score: {float(top_score):.3f}_")
    elif top_score is not None:
        lines.append(f"_Top score: {float(top_score):.3f}_")
    return "\n\n".join(lines)


def _set_quick_question(sample_question: str) -> None:
    """Populate the question input before widget instantiation when an example is clicked."""
    st.session_state["question"] = sample_question


def _render_sidebar_top() -> str:
    """Render the sidebar logo card and workspace selector; return chosen workspace."""
    logo_uri = _svg_data_uri(_airtel_square_logo_svg())
    st.sidebar.markdown(
        f"""
        <div class="sidebar-logo-box">
          <img src="{logo_uri}" alt="Airtel Logo" />
          <div>
            <div class="sidebar-brand-name">airtel</div>
            <div class="sidebar-brand-sub">Care &amp; Retention Desk</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    workspace = st.sidebar.radio("Workspace", WORKSPACES, key="workspace")
    st.sidebar.markdown('<hr class="sidebar-rule"/>', unsafe_allow_html=True)
    return str(workspace)


def _render_sidebar_history_and_profile() -> None:
    """Render sidebar question history (with one divider per turn) and analyst profile."""
    st.sidebar.markdown("### Question history")
    if not st.session_state["history"]:
        st.sidebar.markdown("_No questions asked yet._")
    else:
        for item in st.session_state["history"]:
            st.sidebar.markdown(_format_history_entry(item))
            st.sidebar.divider()

    st.sidebar.markdown('<hr class="sidebar-rule"/>', unsafe_allow_html=True)
    st.sidebar.markdown(
        '<div class="sidebar-profile"><strong>Profile:</strong> Retention Analyst &bull; Care Desk</div>',
        unsafe_allow_html=True,
    )


def _render_care_assistant(config: dict[str, object], chunks, embs) -> None:
    """Render the Care Assistant workspace with policy callout, examples, input, and RAG response."""
    strategy = str(config["strategy"])
    k = int(config["k"])
    threshold = float(config["threshold"])

    _render_workspace_header(
        "Care Assistant",
        f"Guarded offline RAG console • strategy={strategy}, k={k}, similarity threshold={threshold:.2f}",
        "Online",
    )

    st.markdown(
        """
        <div class="callout-box">
          <div class="callout-title">Covered Airtel Care &amp; Policy Knowledge Base (K01–K16)</div>
          <p class="callout-body">
            Plan Upgrades &amp; Downgrades &bull; Postpaid Data Rollover &bull;
            Fibre Router Replacement &amp; Outage Credits &bull; Duplicate Charge Refunds &bull;
            International Roaming &bull; SIM Activation &amp; Number Porting &bull;
            Early Closure &amp; Autopay Discounts
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    for row_idx in range(0, len(EXAMPLE_PROMPTS), 2):
        cols = st.columns(2)
        for offset, col in enumerate(cols):
            idx = row_idx + offset
            label, sample_q = EXAMPLE_PROMPTS[idx]
            col.button(
                label,
                key=f"quick_{idx}",
                on_click=_set_quick_question,
                args=(sample_q,),
                width="stretch",
            )

    question = st.text_input(
        "Ask the care desk",
        key="question",
        placeholder="Ask about plans, router faults, roaming, SIM replacement, autopay, or billing...",
    )
    ask_clicked = st.button("Ask", key="ask", type="primary")

    if ask_clicked:
        decision = guards.guard(question)
        if decision != "allow":
            outcome = f"Blocked: {decision}"
            st.warning(outcome)
            st.session_state["history"].append(
                {
                    "question": question,
                    "decision": decision,
                    "outcome": outcome,
                    "sources": [],
                    "top_score": None,
                }
            )
        else:
            answer, meta = answer_question(
                question,
                k=k,
                threshold=threshold,
                strategy=strategy,
                chunks=chunks,
                embs=embs,
                return_meta=True,
            )
            sources = list(dict.fromkeys(str(s) for s in meta.get("sources", [])))
            top_score = float(meta.get("top_score", 0.0))

            if answer in (FALLBACK, REFUSAL):
                st.error(answer)
                st.caption(f"Top score: {top_score:.3f} (threshold: {threshold:.2f})")
                recorded_sources: list[str] = []
            else:
                st.success(answer)
                st.caption(
                    f"Sources: {', '.join(sources) if sources else 'None'} | Top score: {top_score:.3f}"
                )
                recorded_sources = sources

            st.session_state["history"].append(
                {
                    "question": question,
                    "decision": decision,
                    "outcome": answer,
                    "sources": recorded_sources,
                    "top_score": top_score,
                }
            )

    history = st.session_state["history"]
    turns_to_render = history[:-1] if ask_clicked else history
    if turns_to_render:
        st.markdown("#### Session Conversation Log")
        for turn in reversed(turns_to_render):
            q_text = html.escape(str(turn["question"]).strip() or "(empty)")
            out_text = html.escape(str(turn["outcome"]))
            sources = turn.get("sources") or []
            score = turn.get("top_score")
            if sources and score is not None:
                meta_line = f"Sources: {', '.join(str(s) for s in sources)} | Score: {float(score):.3f}"
            elif score is not None:
                meta_line = f"Decision: {turn['decision']} | Score: {float(score):.3f}"
            else:
                meta_line = f"Guard Decision: {turn['decision']}"
            st.markdown(
                f"""
                <div class="chat-turn">
                  <div class="chat-q">Q: {q_text}</div>
                  <div class="chat-a">{out_text}</div>
                  <div class="chat-meta">{html.escape(meta_line)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _chart_risk_overview(scores_summary: dict[str, object]):
    """Build horizontal bar chart of subscriber counts and observed churn rate per risk band."""
    rows_per_band = scores_summary["rows_per_band"]
    churn_per_band = scores_summary["churn_rate_per_band"]
    bands = ["Low", "Medium", "High"]
    counts = [int(rows_per_band[b]) for b in bands]
    total = sum(counts)
    colors = ["#10B981", "#F59E0B", "#DC2626"]

    fig, ax = plt.subplots(figsize=(6.4, 3.7))
    bars = ax.barh(bands, counts, color=colors, height=0.52, edgecolor="none")
    ax.set_xlim(0, max(counts) * 1.44)
    ax.grid(axis="x", linestyle="--", alpha=0.45, color="#CBD5E1")
    ax.set_axisbelow(True)
    _style_chart_axes(
        ax,
        title=f"Churn Risk Overview (n={total:,} subscribers)",
        xlabel="Subscribers",
    )

    for bar, band, cnt in zip(bars, bands, counts):
        share = (cnt / total * 100) if total else 0.0
        obs_churn = float(churn_per_band[band]) * 100
        ax.text(
            cnt + max(counts) * 0.025,
            bar.get_y() + bar.get_height() / 2,
            f"{cnt:,} ({share:.1f}%) • {obs_churn:.1f}% churn",
            va="center",
            ha="left",
            fontsize=8.8,
            fontweight="bold",
            color="#1E293B",
        )
    fig.tight_layout()
    return fig


def _chart_lr_drivers(coef_df: pd.DataFrame):
    """Build diverging horizontal bar chart of standardized logistic regression drivers."""
    df = coef_df.copy()
    df["abs_coef"] = df["coefficient"].abs()
    df = df.sort_values("abs_coef", ascending=True)
    labels = [FEATURE_LABELS.get(str(f), str(f)) for f in df["feature"]]
    vals = df["coefficient"].to_numpy(dtype=float)
    colors = ["#DC2626" if v >= 0 else "#0D9488" for v in vals]

    fig, ax = plt.subplots(figsize=(6.4, 4.1))
    bars = ax.barh(labels, vals, color=colors, height=0.62)
    ax.axvline(0.0, color="#64748B", linewidth=1.1)
    ax.set_xlim(-1.25, 1.20)
    ax.grid(axis="x", linestyle="--", alpha=0.45, color="#CBD5E1")
    ax.set_axisbelow(True)
    _style_chart_axes(
        ax,
        title="Top Churn Risk Drivers (Standardized Log-Odds)",
        xlabel="Coefficient (Red = Higher Risk, Teal = Retention)",
    )

    for bar, val in zip(bars, vals):
        offset = 0.03 if val >= 0 else -0.03
        ha = "left" if val >= 0 else "right"
        ax.text(
            val + offset,
            bar.get_y() + bar.get_height() / 2,
            f"{val:+.2f}",
            va="center",
            ha=ha,
            fontsize=8.2,
            fontweight="bold",
            color="#1E293B",
        )
    fig.tight_layout()
    return fig


def _chart_usage_trend(usage_pivot: pd.DataFrame):
    """Build 6-month mean data usage trend line chart split by churn outcome."""
    months = usage_pivot.index.tolist()
    retained = usage_pivot[0].to_numpy(dtype=float)
    churned = usage_pivot[1].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.plot(
        months,
        churned,
        marker="o",
        linewidth=2.4,
        color="#DC2626",
        label="Churned Subscribers",
    )
    ax.plot(
        months,
        retained,
        marker="s",
        linewidth=2.2,
        color="#0D9488",
        label="Retained Subscribers",
    )
    ax.set_ylim(0, max(float(churned.max()), float(retained.max())) * 1.18)
    ax.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1")
    ax.set_axisbelow(True)
    _style_chart_axes(
        ax,
        title="6-Month Data Usage Trend (Churned vs Retained)",
        xlabel="Billing Month",
        ylabel="Mean Usage (GB)",
    )
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=8.5, loc="lower left")

    ax.annotate(
        f"{churned[-1]:.1f} GB",
        xy=(months[-1], churned[-1]),
        xytext=(-42, 10),
        textcoords="offset points",
        fontsize=8.5,
        fontweight="bold",
        color="#991B1B",
    )
    ax.annotate(
        f"{retained[-1]:.1f} GB",
        xy=(months[-1], retained[-1]),
        xytext=(-42, -14),
        textcoords="offset points",
        fontsize=8.5,
        fontweight="bold",
        color="#0F766E",
    )
    fig.tight_layout()
    return fig


def _render_dashboard() -> None:
    """Render the executive Dashboard workspace from live repo outputs and clean datasets."""
    scores_summary = _load_json("outputs/churn_scores_summary.json")
    chosen_threshold = _load_json("outputs/chosen_threshold.json")
    queue_eval = _load_json("outputs/queue_evaluation.json")
    tickets_df = _load_csv("data/clean/tickets.csv")
    subs_df = _load_csv("data/clean/subscribers.csv")
    usage_df = _load_csv("data/clean/monthly_usage.csv")
    coef_df = _load_csv("outputs/lr_coefficients.csv")

    _render_workspace_header(
        "Executive Retention Dashboard",
        "Operational KPIs, risk segmentation, churn drivers, and 6-month behavioral usage signals.",
        "31 Oct 2026",
    )

    total_subs = len(subs_df)
    rows_per_band = scores_summary["rows_per_band"]
    high_band = int(rows_per_band["High"])
    med_band = int(rows_per_band["Medium"])
    total_tickets = len(tickets_df)
    closed_tickets = int(tickets_df["resolution_hours"].notna().sum())
    open_tickets = int(tickets_df["resolution_hours"].isna().sum())
    base_churn = float(queue_eval["base_churn_rate"]) * 100
    oof_auc = float(scores_summary["oof_roc_auc"])
    queue_lift = float(queue_eval["risk_aware_lift"])
    test_net_val = float(chosen_threshold["net_value_inr"])

    k1, k2, k3, k4 = st.columns(4)
    _render_kpi_card(
        k1,
        "Subscribers",
        f"{total_subs:,}",
        f"{high_band:,} High • {med_band:,} Medium",
    )
    _render_kpi_card(
        k2,
        "Support Tickets",
        f"{total_tickets:,}",
        f"{closed_tickets:,} Closed • {open_tickets:,} Open",
    )
    _render_kpi_card(
        k3,
        "Base Churn Rate",
        f"{base_churn:.2f}%",
        f"OOF ROC-AUC {oof_auc:.4f}",
    )
    _render_kpi_card(
        k4,
        "Risk-Aware Queue Lift",
        f"{queue_lift:.2f}x",
        f"INR {test_net_val:,.0f} Test Net Value",
    )

    c_left, c_right = st.columns(2)
    with c_left:
        with st.container(border=True):
            fig_risk = _chart_risk_overview(scores_summary)
            st.pyplot(fig_risk, width="stretch")
            plt.close(fig_risk)
    with c_right:
        with st.container(border=True):
            fig_drivers = _chart_lr_drivers(coef_df)
            st.pyplot(fig_drivers, width="stretch")
            plt.close(fig_drivers)

    merged_usage = usage_df.merge(subs_df[["subscriber_id", "churned"]], on="subscriber_id", how="inner")
    usage_pivot = merged_usage.groupby(["month", "churned"])["data_gb"].mean().unstack().sort_index()
    aug_churn_gb = float(usage_pivot.loc["2026-08", 1])
    oct_churn_gb = float(usage_pivot.loc["2026-10", 1])
    pct_drop = ((oct_churn_gb - aug_churn_gb) / aug_churn_gb) * 100
    high_band_churn = float(scores_summary["churn_rate_per_band"]["High"]) * 100
    ra_churn = float(queue_eval["risk_aware_churn_rate"]) * 100

    b_left, b_right = st.columns([1.35, 1.0])
    with b_left:
        with st.container(border=True):
            fig_trend = _chart_usage_trend(usage_pivot)
            st.pyplot(fig_trend, width="stretch")
            plt.close(fig_trend)
    with b_right:
        with st.container(border=True):
            st.markdown("#### Key Operational Insight")
            st.markdown(
                f"""
                <div class="callout-box">
                  <div class="callout-title">Pre-Churn Usage Collapse &amp; Queue Concentration</div>
                  <p class="callout-body">
                    Churned subscribers averaged <strong>{aug_churn_gb:.1f} GB</strong> in August 2026 before
                    dropping <strong>{pct_drop:.1f}%</strong> to <strong>{oct_churn_gb:.1f} GB</strong> in October
                    — making Oct usage change the single strongest protective/warning signal in the model
                    (<code>usage_change_pct = -0.94</code>).
                  </p>
                </div>
                <div class="callout-box" style="margin-bottom: 0;">
                  <div class="callout-title">Retention Triage Impact</div>
                  <p class="callout-body">
                    The High-risk band holds <strong>{high_band:,}</strong> subscribers with an observed
                    <strong>{high_band_churn:.1f}%</strong> churn rate. Routing urgent tickets by churn band
                    elevates top-25 queue churn capture to <strong>{ra_churn:.1f}%</strong>
                    (<strong>{queue_lift:.2f}x</strong> lift, zero Low-band ticket wastage).
                  </p>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _recommended_retention_action(row: pd.Series, threshold: float) -> str:
    """Generate targeted retention guidance grounded in subscriber signals and Airtel KB policies."""
    prob = float(row["churn_probability"])
    contract = str(row["contract"])
    line = str(row["line"])
    autopay = int(row["autopay"])
    tickets_90d = 0 if pd.isna(row["tickets_90d"]) else int(row["tickets_90d"])
    calls_30d = int(row["support_calls_30d"])
    usage_chg = 0.0 if pd.isna(row["usage_change_pct"]) else float(row["usage_change_pct"])

    actions: list[str] = []
    if prob >= threshold:
        actions.append("Prioritize proactive retention outreach within 24 hours.")
    else:
        actions.append("Keep on standard care monitoring; avoid unnecessary discount spend.")

    if usage_chg <= -15.0:
        actions.append(
            "Sharp usage decline detected: verify fibre speed SLA (<80% for 3 days qualifies for free technician check per K14) or offer right-sized plan change (K01)."
        )
    if line == "broadband" and autopay == 0:
        actions.append("Enroll customer in Autopay for INR 50/month fibre discount (K09).")
    if contract == "month-to-month" and prob >= threshold:
        actions.append(
            "Month-to-month contract carries zero closure penalty (K08); pitch second-connection INR 100/month postpaid discount (K15) or annual lock-in."
        )
    if tickets_90d >= 2 or calls_30d >= 2:
        actions.append(
            "Elevated contact volume: audit billing/duplicate charge refunds (K04) and confirm open router/outage credits (K03/K11)."
        )
    return " ".join(actions)


def _add_to_watchlist(subscriber_id: str) -> None:
    """Append subscriber_id to the session retention watchlist if not already present."""
    watchlist = st.session_state.setdefault("watchlist", [])
    if subscriber_id not in watchlist:
        watchlist.append(subscriber_id)


def _clear_watchlist() -> None:
    """Reset the session retention watchlist."""
    st.session_state["watchlist"] = []


def _render_churn_prediction() -> None:
    """Render the interactive Churn Prediction subscriber inspector workspace."""
    threshold_info = _load_json("outputs/chosen_threshold.json")
    threshold = float(threshold_info["threshold"])

    _render_workspace_header(
        "Subscriber Churn Prediction",
        "Inspect individual out-of-fold churn probabilities, behavioral signals, and tailored retention actions.",
        f"Threshold T = {threshold:.2f}",
    )

    scores_df = _load_csv("outputs/churn_scores.csv")
    features_df = _load_csv("outputs/subscriber_features.csv")
    subs_df = _load_csv("data/clean/subscribers.csv")[["subscriber_id", "name", "city", "plan_id"]]
    plans_df = _load_csv("data/plans.csv")[["plan_id", "plan_name"]]

    merged = (
        scores_df.merge(features_df, on="subscriber_id", how="inner")
        .merge(subs_df, on="subscriber_id", how="left")
        .merge(plans_df, on="plan_id", how="left")
        .sort_values(["churn_probability", "subscriber_id"], ascending=[False, True])
        .reset_index(drop=True)
    )

    sub_lookup = merged.set_index("subscriber_id")
    sub_ids = merged["subscriber_id"].tolist()

    selected_id = st.selectbox(
        "Select Subscriber (sorted highest churn probability first)",
        options=sub_ids,
        format_func=lambda sid: (
            f"{sid} — {sub_lookup.loc[sid, 'name']} "
            f"({sub_lookup.loc[sid, 'risk_band']} • {float(sub_lookup.loc[sid, 'churn_probability']) * 100:.1f}%)"
        ),
        key="selected_subscriber",
    )

    row = sub_lookup.loc[selected_id]
    prob = float(row["churn_probability"])
    band = str(row["risk_band"])
    band_lower = band.lower()
    badge_bg = {"high": "#DC2626", "medium": "#D97706", "low": "#059669"}.get(band_lower, "#475569")

    left_col, right_col = st.columns([1.0, 1.35])
    with left_col:
        st.markdown(
            f"""
            <div class="risk-box risk-box-{band_lower}">
              <div class="risk-eyebrow">Customer Risk Level</div>
              <span class="risk-badge" style="background: {badge_bg};">{html.escape(band)} Risk</span>
              <div class="risk-prob">{prob * 100:.2f}%</div>
              <p class="callout-body">
                <strong>Subscriber:</strong> {html.escape(str(row['name']))} ({html.escape(str(row['city']))})<br/>
                <strong>Decision Cutoff:</strong> {'Above' if prob >= threshold else 'Below'} threshold T = {threshold:.2f}
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.button(
            "Add to Retention Watchlist",
            key="add_watchlist",
            on_click=_add_to_watchlist,
            args=(selected_id,),
            width="stretch",
        )

        watchlist: list[str] = st.session_state["watchlist"]
        if watchlist:
            items_html = ", ".join(html.escape(sid) for sid in watchlist)
            st.markdown(
                f"""
                <div class="watchlist-box">
                  <strong>Retention Watchlist ({len(watchlist)}):</strong> {items_html}
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.button(
                "Clear Watchlist",
                key="clear_watchlist",
                on_click=_clear_watchlist,
                width="stretch",
            )
        else:
            st.markdown(
                """
                <div class="watchlist-box">
                  <strong>Retention Watchlist (0):</strong> No subscribers queued yet.
                </div>
                """,
                unsafe_allow_html=True,
            )

    with right_col:
        tickets_90d = 0 if pd.isna(row["tickets_90d"]) else int(row["tickets_90d"])
        calls_30d = int(row["support_calls_30d"])
        usage_chg = "N/A" if pd.isna(row["usage_change_pct"]) else f"{float(row['usage_change_pct']):+.2f}%"
        plan_name = str(row["plan_name"]) if pd.notna(row["plan_name"]) else str(row["plan_id"])

        profile_df = pd.DataFrame(
            [
                {"Signal": "Subscriber ID", "Value": f"{selected_id} ({row['city']})"},
                {"Signal": "Service Line / Contract", "Value": f"{str(row['line']).title()} / {row['contract']} ({plan_name})"},
                {"Signal": "Tenure", "Value": f"{int(row['tenure_months'])} months"},
                {"Signal": "Monthly Charges", "Value": f"INR {int(row['monthly_charges_inr']):,}"},
                {"Signal": "Support Calls (30d) / Tickets (90d)", "Value": f"{calls_30d} calls / {tickets_90d} tickets"},
                {"Signal": "Oct Usage Change %", "Value": usage_chg},
            ]
        )
        st.markdown("#### Customer Profile & Signals")
        _render_html_table(profile_df)

        action_text = _recommended_retention_action(row, threshold=threshold)
        st.markdown(
            f"""
            <div class="callout-box" style="margin-top: 0.75rem;">
              <div class="callout-title">Recommended Retention Action</div>
              <p class="callout-body">{html.escape(action_text)}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _chart_ticket_categories(tickets_df: pd.DataFrame):
    """Build horizontal bar chart of ticket volume across categories."""
    counts = tickets_df["category"].value_counts().sort_values(ascending=True)
    total = int(counts.sum())
    cats = [str(c).title() for c in counts.index]
    vals = counts.to_numpy(dtype=int)
    top_val = int(vals.max()) if len(vals) else 0
    colors = [AIRTEL_RED if v == top_val else "#475569" for v in vals]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.barh(cats, vals, color=colors, height=0.58)
    ax.set_xlim(0, top_val * 1.28 if top_val else 1)
    ax.grid(axis="x", linestyle="--", alpha=0.45, color="#CBD5E1")
    ax.set_axisbelow(True)
    _style_chart_axes(
        ax,
        title=f"Ticket Categories (n={total:,})",
        xlabel="Ticket Count",
    )
    for bar, v in zip(bars, vals):
        pct = (v / total * 100) if total else 0.0
        ax.text(
            v + top_val * 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"{v:,} ({pct:.1f}%)",
            va="center",
            ha="left",
            fontsize=8.6,
            fontweight="bold",
            color="#1E293B",
        )
    fig.tight_layout()
    return fig


def _priority_queue_row_class(row: dict[str, object]) -> str:
    """Apply soft rose row tint on High risk queue rows."""
    return "row-soft-rose" if str(row.get("Risk Band", "")) == "High" else ""


def _render_analytics_and_queue() -> None:
    """Render Ticket Analytics charts (reusing charts.py) and the Risk-Aware Top 25 Queue."""
    _render_workspace_header(
        "Analytics & Priority Queue",
        "SLA city performance, resolution distribution, feature correlations, and risk-aware urgent triage.",
        "Top 25 Urgent Queue",
    )

    tickets_df = _load_csv("data/clean/tickets.csv")
    features_df = _load_csv("outputs/subscriber_features.csv")
    pq_df = _load_csv("outputs/priority_queue.csv").copy()
    queue_eval = _load_json("outputs/queue_evaluation.json")

    r1_left, r1_right = st.columns(2)
    with r1_left:
        with st.container(border=True):
            fig_city = chart_city_bar(tickets_df)
            st.pyplot(fig_city, width="stretch")
            plt.close(fig_city)
    with r1_right:
        with st.container(border=True):
            fig_hist = chart_resolution_hist(tickets_df)
            st.pyplot(fig_hist, width="stretch")
            plt.close(fig_hist)

    r2_left, r2_right = st.columns(2)
    with r2_left:
        with st.container(border=True):
            fig_cats = _chart_ticket_categories(tickets_df)
            st.pyplot(fig_cats, width="stretch")
            plt.close(fig_cats)
    with r2_right:
        with st.container(border=True):
            fig_corr = chart_corr_heatmap(features_df)
            st.pyplot(fig_corr, width="stretch")
            plt.close(fig_corr)

    st.markdown("### Retention Priority Queue (Risk-Aware Top 25)")
    st.caption(
        f"Risk-aware sorting achieves {float(queue_eval['risk_aware_churn_rate']) * 100:.2f}% churn capture "
        f"({float(queue_eval['risk_aware_lift']):.2f}x lift over {float(queue_eval['base_churn_rate']) * 100:.2f}% base rate) "
        f"vs {float(queue_eval['urgency_only_churn_rate']) * 100:.2f}% for urgency-only FIFO "
        f"({int(queue_eval['urgency_only_low_band_tickets'])} low-risk tickets eliminated)."
    )

    band_options = sorted(pq_df["risk_band"].dropna().unique().tolist())
    issue_options = sorted(pq_df["issue_type"].dropna().unique().tolist())

    f1, f2, f3 = st.columns([1.1, 1.1, 0.8])
    selected_bands = f1.multiselect("Risk Band", options=band_options, default=band_options, key="queue_risk_band")
    selected_issues = f2.multiselect("Issue Type", options=issue_options, default=issue_options, key="queue_issue_type")

    filtered_pq = pq_df[
        pq_df["risk_band"].isin(selected_bands) & pq_df["issue_type"].isin(selected_issues)
    ].reset_index(drop=True)

    with f3:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        st.download_button(
            "Export Queue CSV",
            data=filtered_pq.to_csv(index=False).encode("utf-8"),
            file_name="airtel_priority_queue.csv",
            mime="text/csv",
            key="export_queue",
            width="stretch",
        )

    display_pq = filtered_pq.rename(
        columns={
            "ticket_id": "Ticket ID",
            "subscriber_id": "Subscriber",
            "urgency": "Urgency",
            "issue_type": "Issue Type",
            "risk_band": "Risk Band",
            "churn_probability": "Churn Prob",
        }
    )
    _render_html_table(
        display_pq,
        scroll_class="airtel-table-scroll",
        format_map={"Churn Prob": "{:.4f}"},
        badge_cols={
            "Risk Band": {
                "High": ("tbl-badge-rose", "High"),
                "Medium": ("tbl-badge-amber", "Medium"),
                "Low": ("tbl-badge-mint", "Low"),
            },
            "Urgency": {
                "urgent": ("tbl-badge-rose", "urgent"),
                "normal": ("tbl-badge-amber", "normal"),
                "low": ("tbl-badge-mint", "low"),
            },
        },
        row_class_fn=_priority_queue_row_class,
        empty_message="No queue tickets match the selected Risk Band and Issue Type filters.",
    )


def _highlight_best_model(row: dict[str, object]) -> str:
    """Highlight the selected winning model (lr) in soft mint."""
    return "row-highlight-mint" if str(row.get("Model", "")) == "lr" else ""


def _highlight_flagged_leakage(row: dict[str, object]) -> str:
    """Highlight flagged target-leakage rows in soft rose."""
    return "row-highlight-rose" if bool(row.get("Status", False)) else ""


def _highlight_best_threshold(row: dict[str, object]) -> str:
    """Highlight the chosen optimal threshold row (0.30) in soft mint."""
    return "row-highlight-mint" if abs(float(row.get("Threshold", 0.0)) - 0.30) < 1e-6 else ""


def _render_reports() -> None:
    """Render full-width Reports cards displaying offline evaluation, threshold, leakage, and guardrail tables."""
    _render_workspace_header(
        "Evaluation & Audit Reports",
        "Verified offline benchmark outputs for model selection, threshold ROI, leakage auditing, and safety guardrails.",
        "Verified Offline Runs",
    )

    model_df = _load_csv("outputs/model_comparison.csv")
    thresh_df = _load_csv("outputs/threshold_table.csv")
    leak_df = _load_csv("outputs/leakage_scan.csv")
    extract_df = _load_csv("outputs/extraction_tradeoff.csv")
    guard_df = _load_csv("outputs/guard_results.csv")

    with st.container(border=True):
        st.markdown("#### 16-Model Cross-Validation Comparison")
        best_row = model_df.sort_values("cv_auc_mean", ascending=False).iloc[0]
        st.caption(
            f"Selected model: {best_row['model']} | CV ROC-AUC {float(best_row['cv_auc_mean']):.4f} "
            f"| CV F1 {float(best_row['cv_f1_mean']):.4f}"
        )
        model_view = model_df[
            [
                "model",
                "cv_auc_mean",
                "cv_f1_mean",
                "cv_accuracy_mean",
                "train_accuracy_mean",
                "fit_seconds_mean",
            ]
        ].rename(
            columns={
                "model": "Model",
                "cv_auc_mean": "CV AUC",
                "cv_f1_mean": "CV F1",
                "cv_accuracy_mean": "CV Acc",
                "train_accuracy_mean": "Train Acc",
                "fit_seconds_mean": "Fit (s)",
            }
        )
        _render_html_table(
            model_view,
            scroll_class="airtel-table-scroll",
            format_map={
                "CV AUC": "{:.4f}",
                "CV F1": "{:.4f}",
                "CV Acc": "{:.4f}",
                "Train Acc": "{:.4f}",
                "Fit (s)": "{:.3f}",
            },
            row_class_fn=_highlight_best_model,
        )

    with st.container(border=True):
        st.markdown("#### Cost-Driven Threshold Table (INR)")
        chosen_row = thresh_df.loc[thresh_df["net_value_inr"].idxmax()]
        st.caption(
            f"Profit-maximizing threshold T = {float(chosen_row['threshold']):.2f} "
            f"delivers INR {float(chosen_row['net_value_inr']):,.0f} test net value."
        )
        thresh_view = thresh_df.rename(
            columns={
                "threshold": "Threshold",
                "tp": "TP",
                "fp": "FP",
                "fn": "FN",
                "precision": "Prec",
                "recall": "Recall",
                "f1": "F1",
                "net_value_inr": "Net Value (INR)",
            }
        )
        _render_html_table(
            thresh_view,
            scroll_class="airtel-table-scroll",
            format_map={
                "Threshold": "{:.2f}",
                "TP": "{:,}",
                "FP": "{:,}",
                "FN": "{:,}",
                "Prec": "{:.4f}",
                "Recall": "{:.4f}",
                "F1": "{:.4f}",
                "Net Value (INR)": "{:,.0f}",
            },
            row_class_fn=_highlight_best_threshold,
        )

    with st.container(border=True):
        st.markdown("#### Target Leakage Audit")
        flagged_n = int(leak_df["flagged"].sum())
        st.caption(
            f"{flagged_n} post-outcome leakage features flagged (AUC >= 0.90) and excluded before training."
        )
        leak_view = leak_df.rename(
            columns={
                "feature": "Feature",
                "single_feature_auc": "AUC",
                "flagged": "Status",
            }
        )
        _render_html_table(
            leak_view,
            scroll_class="airtel-table-scroll",
            format_map={"AUC": "{:.4f}"},
            badge_cols={
                "Status": {
                    True: ("tbl-badge-rose", "FLAGGED"),
                    False: ("tbl-badge-mint", "CLEAN"),
                }
            },
            row_class_fn=_highlight_flagged_leakage,
        )

    with st.container(border=True):
        st.markdown("#### Guard Rails & Extraction Trade-off")
        passed_n = int(guard_df["pass"].sum())
        st.caption(
            f"Guard tests passed: {passed_n}/{len(guard_df)} | Retry-2 recovers 293/300 extractions (97.7%)."
        )
        extract_view = extract_df.rename(
            columns={
                "max_attempts": "Attempts",
                "accepted": "Accepted",
                "rejected": "Rejected",
                "mean_attempts": "Mean Tries",
                "prompt_chars": "Chars",
            }
        )
        _render_html_table(
            extract_view,
            format_map={"Mean Tries": "{:.4f}", "Chars": "{:,}"},
        )
        guard_view = guard_df.rename(
            columns={
                "test_id": "Test ID",
                "expected": "Expected",
                "got": "Got",
                "pass": "Result",
            }
        )
        _render_html_table(
            guard_view,
            scroll_class="airtel-table-compact",
            badge_cols={
                "Result": {
                    True: ("tbl-badge-mint", "PASS"),
                    False: ("tbl-badge-rose", "FAIL"),
                }
            },
        )


def main() -> None:
    """Render the Airtel Care & Retention Desk console and route across the 5 workspaces."""
    st.set_page_config(
        page_title="Airtel Care & Retention Desk",
        page_icon="🔴",
        layout="wide",
    )
    _inject_airtel_theme()

    if "history" not in st.session_state:
        st.session_state["history"] = []
    if "watchlist" not in st.session_state:
        st.session_state["watchlist"] = []

    workspace = _render_sidebar_top()
    st.title("Airtel Care & Retention Desk")

    config = load_rag_config()
    strategy = str(config["strategy"])
    chunks, embs = get_kb_store(strategy)

    if workspace == "Care Assistant":
        _render_care_assistant(config, chunks, embs)
    elif workspace == "Dashboard":
        _render_dashboard()
    elif workspace == "Churn Prediction":
        _render_churn_prediction()
    elif workspace == "Analytics & Queue":
        _render_analytics_and_queue()
    elif workspace == "Reports":
        _render_reports()

    _render_sidebar_history_and_profile()


if __name__ == "__main__":
    main()
