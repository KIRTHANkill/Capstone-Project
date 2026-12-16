"""Part E4: Offline Airtel-themed Streamlit care console backed by input guards and grounded RAG."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import streamlit as st

from guards import guard
from mock_llm import FALLBACK, REFUSAL
from rag import answer_question, build_index

BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "outputs" / "rag_choice.json"
KB_PATH = BASE_DIR / "data" / "kb_articles.csv"

AIRTEL_RED = "#E40000"
AIRTEL_DARK_RED = "#B50000"

QUICK_TOPICS: tuple[tuple[str, str], ...] = (
    ("Plan Closure Fee", "What is the early closure fee on a two year contract?"),
    ("Support Timings", "What are your customer support timings?"),
    ("Router Replacement", "Is router replacement free in the first month?"),
    ("Lost SIM Fee", "I lost my SIM. What does a replacement cost?"),
)


def _airtel_hero_logo_svg() -> str:
    """Return a clean inline SVG featuring the sweeping Airtel-style crimson wave and wordmark."""
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 380 68" width="350" height="62" role="img" aria-label="Airtel Thanks Care Logo">
  <g transform="translate(2,4)">
    <path d="M51 35C56 20 46 6 29 6C15 6 4 16 2 29C7 22 15 17 24 17C35 17 42 23 41 31C40 39 32 45 23 45C17 45 12 41 13 35C14 30 19 26 26 26C29 26 32 27 34 29C31 23 24 21 17 23C8 26 3 34 5 43C7 53 18 59 31 58C45 57 57 48 59 35C57 38 54 39 51 35Z" fill="{AIRTEL_RED}"/>
    <path d="M41 31C40 39 32 45 23 45C17 45 13 42 13 37C9 42 12 51 23 53C35 55 47 47 50 35C48 30 44 27 41 31Z" fill="{AIRTEL_DARK_RED}" opacity="0.55"/>
  </g>
  <text x="72" y="45" font-family="'Segoe UI', 'Inter', system-ui, -apple-system, sans-serif" font-size="39" font-weight="800" letter-spacing="-1.6" fill="{AIRTEL_RED}">airtel</text>
  <rect x="176" y="15" width="1.5" height="38" rx="0.75" fill="#E5E7EB"/>
  <text x="192" y="33" font-family="'Segoe UI', 'Inter', system-ui, -apple-system, sans-serif" font-size="14" font-weight="700" letter-spacing="0.9" fill="{AIRTEL_RED}">THANKS CARE</text>
  <text x="192" y="50" font-family="'Segoe UI', 'Inter', system-ui, -apple-system, sans-serif" font-size="12" font-weight="500" fill="#4B5563">Retention &amp; Support Desk</text>
</svg>"""


def _airtel_sidebar_logo_svg() -> str:
    """Return a crisp white vector Airtel-style wave and wordmark sized cleanly for the sidebar card."""
    return """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 220 44" width="210" height="42" role="img" aria-label="Airtel Care">
  <g transform="translate(2,2) scale(0.68)">
    <path d="M51 35C56 20 46 6 29 6C15 6 4 16 2 29C7 22 15 17 24 17C35 17 42 23 41 31C40 39 32 45 23 45C17 45 12 41 13 35C14 30 19 26 26 26C29 26 32 27 34 29C31 23 24 21 17 23C8 26 3 34 5 43C7 53 18 59 31 58C45 57 57 48 59 35C57 38 54 39 51 35Z" fill="#FFFFFF"/>
    <path d="M41 31C40 39 32 45 23 45C17 45 13 42 13 37C9 42 12 51 23 53C35 55 47 47 50 35C48 30 44 27 41 31Z" fill="rgba(255,255,255,0.45)"/>
  </g>
  <text x="50" y="31" font-family="'Segoe UI', 'Inter', system-ui, -apple-system, sans-serif" font-size="27" font-weight="800" letter-spacing="-1.0" fill="#FFFFFF">airtel</text>
  <rect x="124" y="10" width="1.5" height="24" rx="0.75" fill="rgba(255,255,255,0.35)"/>
  <text x="135" y="27" font-family="'Segoe UI', 'Inter', system-ui, -apple-system, sans-serif" font-size="13" font-weight="700" letter-spacing="0.8" fill="#FFFFFF">CARE</text>
</svg>"""


def _svg_data_uri(svg_markup: str) -> str:
    """Encode inline SVG markup into an offline base64 data URI."""
    encoded = base64.b64encode(svg_markup.encode("utf-8")).decode("ascii")
    return f"data:image/svg+xml;base64,{encoded}"


def _inject_airtel_theme() -> None:
    """Apply clean Airtel Red, Snow White, and light-mode card/alert styling."""
    st.markdown(
        f"""
        <style>
          [data-testid="stAppViewContainer"] {{
            background: linear-gradient(180deg, #FFF5F5 0%, #F7F7F9 220px, #F7F7F9 100%);
            color: #18181B;
          }}
          [data-testid="stHeader"] {{
            background: rgba(255, 255, 255, 0.92);
            backdrop-filter: blur(8px);
            border-bottom: 3px solid {AIRTEL_RED};
          }}
          [data-testid="stSidebar"] {{
            background-color: #FFFFFF;
            border-right: 1px solid #ECEEF2;
          }}
          [data-testid="stSidebar"] * {{
            color: #1F2937;
          }}
          .block-container {{
            max-width: 780px;
            padding-top: 4.5rem;
            padding-bottom: 3rem;
          }}
          .airtel-hero {{
            background: #FFFFFF;
            border: 1px solid #ECEEF2;
            border-top: 4px solid {AIRTEL_RED};
            border-radius: 16px;
            padding: 18px 22px 16px 22px;
            margin-bottom: 1rem;
            box-shadow: 0 8px 24px rgba(17, 24, 39, 0.05);
          }}
          .airtel-badges {{
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            margin-top: 12px;
          }}
          .airtel-badge {{
            background: #FFF1F2;
            color: {AIRTEL_DARK_RED};
            border: 1px solid #FECDD3;
            border-radius: 999px;
            padding: 3px 11px;
            font-size: 0.76rem;
            font-weight: 600;
          }}
          .airtel-sidebar-card {{
            background: linear-gradient(135deg, {AIRTEL_RED} 0%, {AIRTEL_DARK_RED} 100%);
            border-radius: 12px;
            padding: 14px 14px 12px 14px;
            margin-bottom: 14px;
            box-shadow: 0 4px 12px rgba(228, 0, 0, 0.18);
          }}
          .airtel-sidebar-card img {{
            display: block;
            max-width: 100%;
            height: auto;
          }}
          .airtel-sidebar-note {{
            color: rgba(255,255,255,0.92) !important;
            font-size: 0.78rem;
            margin: 6px 0 0 0;
          }}
          h1 {{
            color: #111827 !important;
            font-weight: 800 !important;
            letter-spacing: -0.02em;
            margin-bottom: 0.15rem !important;
          }}
          [data-testid="stCaptionContainer"] p {{
            color: #4B5563 !important;
            font-weight: 500;
          }}
          [data-testid="stTextInput"] label p {{
            color: #111827 !important;
            font-weight: 700 !important;
            font-size: 0.96rem !important;
          }}
          [data-testid="stTextInput"] input {{
            background-color: #FFFFFF !important;
            color: #111827 !important;
            border: 1.5px solid #D1D5DB !important;
            border-radius: 10px !important;
            padding: 0.65rem 0.9rem !important;
          }}
          [data-testid="stTextInput"] input::placeholder {{
            color: #6B7280 !important;
            opacity: 1 !important;
          }}
          [data-testid="stTextInput"] input:focus {{
            border-color: {AIRTEL_RED} !important;
            box-shadow: 0 0 0 3px rgba(228, 0, 0, 0.14) !important;
          }}
          [data-testid="stBaseButton-primary"] {{
            background-color: {AIRTEL_RED} !important;
            border-color: {AIRTEL_RED} !important;
            color: #FFFFFF !important;
            border-radius: 999px !important;
            font-weight: 700 !important;
            padding: 0.45rem 1.75rem !important;
            box-shadow: 0 4px 12px rgba(228, 0, 0, 0.22) !important;
          }}
          [data-testid="stBaseButton-primary"]:hover {{
            background-color: {AIRTEL_DARK_RED} !important;
            border-color: {AIRTEL_DARK_RED} !important;
          }}
          [data-testid="stBaseButton-secondary"] {{
            background-color: #FFFFFF !important;
            color: {AIRTEL_DARK_RED} !important;
            border: 1px solid #FCA5A5 !important;
            border-radius: 999px !important;
            font-size: 0.80rem !important;
            font-weight: 600 !important;
          }}
          [data-testid="stBaseButton-secondary"]:hover {{
            background-color: #FFF1F2 !important;
            border-color: {AIRTEL_RED} !important;
          }}
          [data-testid="stAlertContainer"],
          [data-testid="stAlert"] > div {{
            border-radius: 12px !important;
          }}
          [data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]),
          div[role="alert"]:has([data-testid="stAlertContentSuccess"]),
          [data-testid="stAlert"] > div:has([data-testid="stAlertContentSuccess"]) {{
            background-color: #ECFDF5 !important;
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
            background-color: #FFFBEB !important;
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
            background-color: #FEF2F2 !important;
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


def load_rag_config() -> dict[str, object]:
    """Load the winning retrieval configuration from outputs/rag_choice.json."""
    with open(CONFIG_PATH, encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource
def get_kb_store(strategy: str):
    """Build and cache the KB chunks and normalized embeddings once per strategy."""
    return build_index(strategy=strategy, kb_path=KB_PATH)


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
    """Populate the question input before widget instantiation when a quick topic is clicked."""
    st.session_state["question"] = sample_question


def main() -> None:
    """Render the Airtel Care support console and process user questions."""
    st.set_page_config(page_title="Airtel Care Desk", page_icon="🔴", layout="centered")
    _inject_airtel_theme()

    config = load_rag_config()
    strategy = str(config["strategy"])
    k = int(config["k"])
    threshold = float(config["threshold"])
    chunks, embs = get_kb_store(strategy)

    hero_logo_uri = _svg_data_uri(_airtel_hero_logo_svg())
    st.markdown(
        f"""
        <div class="airtel-hero">
          <img src="{hero_logo_uri}" alt="Airtel Thanks Care Logo" />
          <div class="airtel-badges">
            <span class="airtel-badge">Mobile Prepaid &amp; Postpaid</span>
            <span class="airtel-badge">Xstream Broadband</span>
            <span class="airtel-badge">International Roaming</span>
            <span class="airtel-badge">Guarded Offline KB</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.title("Airtel Care Desk")
    st.caption(f"Grounded KB retrieval: strategy={strategy}, k={k}, threshold={threshold:.2f}")

    if "history" not in st.session_state:
        st.session_state["history"] = []

    cols = st.columns(len(QUICK_TOPICS))
    for idx, (col, (label, sample_q)) in enumerate(zip(cols, QUICK_TOPICS)):
        col.button(
            label,
            key=f"quick_{idx}",
            on_click=_set_quick_question,
            args=(sample_q,),
            use_container_width=True,
        )

    question = st.text_input(
        "Ask the care desk",
        key="question",
        placeholder="Ask about plans, router faults, roaming, SIM replacement, autopay, or billing...",
    )
    ask_clicked = st.button("Ask", key="ask", type="primary")

    if ask_clicked:
        decision = guard(question)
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

    sidebar_logo_uri = _svg_data_uri(_airtel_sidebar_logo_svg())
    st.sidebar.markdown(
        f"""
        <div class="airtel-sidebar-card">
          <img src="{sidebar_logo_uri}" alt="Airtel Care" />
          <p class="airtel-sidebar-note">Guarded Telecom Support &amp; Retention Console (Synthetic Demo)</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.sidebar.markdown("### Conversation History")
    if not st.session_state["history"]:
        st.sidebar.markdown("_No questions asked yet._")
    else:
        for item in st.session_state["history"]:
            st.sidebar.markdown(_format_history_entry(item))
            st.sidebar.divider()


if __name__ == "__main__":
    main()
