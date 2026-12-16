"""Part E4: Offline Streamlit care console backed by input guards and grounded RAG."""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from guards import guard
from mock_llm import FALLBACK, REFUSAL
from rag import answer_question, build_index

BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "outputs" / "rag_choice.json"
KB_PATH = BASE_DIR / "data" / "kb_articles.csv"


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


def main() -> None:
    """Render the Airtel Care support console and process user questions."""
    st.title("Airtel Care Desk")

    config = load_rag_config()
    strategy = str(config["strategy"])
    k = int(config["k"])
    threshold = float(config["threshold"])
    chunks, embs = get_kb_store(strategy)

    st.caption(f"Grounded KB retrieval: strategy={strategy}, k={k}, threshold={threshold:.2f}")

    if "history" not in st.session_state:
        st.session_state["history"] = []

    question = st.text_input("Ask the care desk", key="question")
    ask_clicked = st.button("Ask", key="ask")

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

    st.sidebar.markdown("### Conversation History")
    if not st.session_state["history"]:
        st.sidebar.markdown("_No questions asked yet._")
    else:
        for item in st.session_state["history"]:
            st.sidebar.markdown(_format_history_entry(item))
            st.sidebar.divider()


if __name__ == "__main__":
    main()
