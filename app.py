"""
app.py — Persona-Adaptive Customer Support Agent
Streamlit chat UI that wires together:
  • RAG pipeline (ChromaDB + Gemini embeddings)
  • Persona classifier (Gemini structured output)
  • Adaptive response generator (Gemini chat)
  • Escalation engine
"""

import os
import sys
import json
import time

import streamlit as st
from dotenv import load_dotenv

# Allow running from the repo root without installing the package
sys.path.insert(0, os.path.dirname(__file__))
load_dotenv()

from src.config import GEMINI_API_KEY, DATA_DIR
from src.rag_pipeline import LocalRAGPipeline
from src.classifier import classify_customer_persona
from src.generator import generate_adaptive_response

# ─── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Support Agent",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Global ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* ── Main background ── */
.stApp { background: #0f1117; color: #e2e8f0; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: #161b27;
    border-right: 1px solid #1e2433;
}
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 { color: #7dd3fc; }

/* ── Chat messages ── */
[data-testid="stChatMessage"] {
    border-radius: 12px;
    margin-bottom: 8px;
    padding: 4px 8px;
}

/* ── Input box ── */
[data-testid="stChatInput"] textarea {
    background: #1e2433 !important;
    border: 1px solid #334155 !important;
    border-radius: 10px !important;
    color: #e2e8f0 !important;
    font-family: 'Inter', sans-serif !important;
}

/* ── Persona badge ── */
.persona-badge {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 99px;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    margin-bottom: 4px;
}
.badge-technical  { background: #1e3a5f; color: #7dd3fc; border: 1px solid #2563eb; }
.badge-frustrated { background: #3b1a1a; color: #fca5a5; border: 1px solid #dc2626; }
.badge-executive  { background: #1a2e1a; color: #86efac; border: 1px solid #16a34a; }

/* ── Escalation banner ── */
.escalation-banner {
    background: linear-gradient(135deg, #3b1a1a, #1a0a0a);
    border: 1px solid #dc2626;
    border-radius: 10px;
    padding: 12px 16px;
    margin-top: 8px;
    font-size: 0.85rem;
    color: #fca5a5;
}

/* ── Metric card ── */
.metric-card {
    background: #1e2433;
    border: 1px solid #334155;
    border-radius: 10px;
    padding: 12px;
    text-align: center;
    margin-bottom: 8px;
}
.metric-value { font-size: 1.4rem; font-weight: 600; color: #7dd3fc; }
.metric-label { font-size: 0.72rem; color: #64748b; text-transform: uppercase; letter-spacing: 0.06em; }

/* ── Code blocks ── */
code { font-family: 'JetBrains Mono', monospace !important; }

/* ── Spinner text ── */
.stSpinner > div { border-top-color: #7dd3fc !important; }
</style>
""", unsafe_allow_html=True)


# ─── Session-state initialisation ─────────────────────────────────────────────
def _init_state():
    defaults = {
        "messages": [],              # list of {role, content, meta}
        "rag": None,                 # LocalRAGPipeline instance
        "kb_ready": False,           # knowledge base ingested?
        "total_queries": 0,
        "escalations": 0,
        "frustrated_turns": 0,       # consecutive frustrated turns
        "persona_history": [],       # list of persona strings
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()


# ─── RAG bootstrap (runs once per session) ────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_rag_pipeline() -> LocalRAGPipeline:
    pipeline = LocalRAGPipeline()
    if pipeline.is_empty():
        pipeline.ingest_all_documents(data_dir=DATA_DIR)
    return pipeline


# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🤖 Support Agent")
    st.markdown("---")

    # API key input (fallback if not in .env)
    api_key_input = st.text_input(
        "Gemini API Key",
        value=GEMINI_API_KEY or "",
        type="password",
        placeholder="AIza...",
        help="Add to .env file as GEMINI_API_KEY to persist across sessions.",
    )
    if api_key_input:
        os.environ["GEMINI_API_KEY"] = api_key_input

    st.markdown("---")

    # Knowledge-base bootstrap button
    if not st.session_state.kb_ready:
        if st.button("⚡ Load Knowledge Base", use_container_width=True):
            if not os.environ.get("GEMINI_API_KEY"):
                st.error("Enter your Gemini API key first.")
            else:
                with st.spinner("Ingesting documents…"):
                    try:
                        st.session_state.rag = load_rag_pipeline()
                        st.session_state.kb_ready = True
                        st.success("Knowledge base ready!")
                    except Exception as exc:
                        st.error(f"Error: {exc}")
    else:
        st.success("✅ Knowledge base loaded")

    st.markdown("---")

    # Session metrics
    st.markdown("### 📊 Session Stats")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{st.session_state.total_queries}</div>
            <div class="metric-label">Queries</div>
        </div>""", unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{st.session_state.escalations}</div>
            <div class="metric-label">Escalated</div>
        </div>""", unsafe_allow_html=True)

    # Persona distribution
    if st.session_state.persona_history:
        from collections import Counter
        counts = Counter(st.session_state.persona_history)
        st.markdown("### 🎭 Persona Distribution")
        for p, c in counts.most_common():
            pct = c / len(st.session_state.persona_history) * 100
            st.markdown(f"**{p}** — {c} ({pct:.0f}%)")

    st.markdown("---")
    st.markdown("### 🧪 Quick Test Prompts")
    test_prompts = {
        "🔧 Technical": "What are the header parameter requirements for your bearer token auth implementation?",
        "😤 Frustrated": "I'm SO frustrated! My login has been broken for an hour and nothing works!!!",
        "💼 Executive": "Our uptime is impacted. What is the timeline to resolve billing disputes?",
        "💳 Billing (escalates)": "My billing statement has unexpected duplicate charges. I demand an immediate refund!",
    }
    for label, prompt in test_prompts.items():
        if st.button(label, use_container_width=True, key=f"quick_{label}"):
            st.session_state["_prefill"] = prompt

    st.markdown("---")
    if st.button("🗑️ Clear Conversation", use_container_width=True):
        for k in ["messages", "total_queries", "escalations", "frustrated_turns", "persona_history"]:
            st.session_state[k] = [] if isinstance(st.session_state[k], list) else 0
        st.rerun()


# ─── Helper: persona badge HTML ───────────────────────────────────────────────
_BADGE_CLASS = {
    "Technical Expert": "badge-technical",
    "Frustrated User":  "badge-frustrated",
    "Business Executive": "badge-executive",
    "Unknown": "badge-frustrated",
}
_PERSONA_EMOJI = {
    "Technical Expert": "⚙️",
    "Frustrated User":  "😤",
    "Business Executive": "💼",
}

def persona_badge(persona: str) -> str:
    cls = _BADGE_CLASS.get(persona, "badge-frustrated")
    emoji = _PERSONA_EMOJI.get(persona, "🤖")
    return f'<span class="persona-badge {cls}">{emoji} {persona}</span>'


# ─── Main chat area ───────────────────────────────────────────────────────────
st.markdown("## Persona-Adaptive Customer Support")
st.markdown(
    "Ask your question below. The agent will classify your communication style "
    "and adapt its response accordingly.",
    help="Personas: Technical Expert · Frustrated User · Business Executive",
)
st.markdown("---")

# Render existing conversation
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant" and msg.get("meta"):
            meta = msg["meta"]
            st.markdown(persona_badge(meta.get("persona", "Unknown")), unsafe_allow_html=True)
        st.markdown(msg["content"])

        # Render escalation handoff if present
        if msg.get("handoff_json"):
            with st.expander("📋 Human Agent Handoff Ticket", expanded=False):
                st.markdown(
                    '<div class="escalation-banner">🚨 This conversation has been escalated. '
                    "The ticket below has been generated for the support team.</div>",
                    unsafe_allow_html=True,
                )
                st.code(msg["handoff_json"], language="json")

        # Render retrieved context if present
        if msg.get("context_chunks"):
            with st.expander(f"📚 Retrieved Context ({len(msg['context_chunks'])} chunks)", expanded=False):
                for i, chunk in enumerate(msg["context_chunks"], 1):
                    st.markdown(f"**Chunk {i}** — `{chunk['source']}` | score: `{chunk['score']:.3f}`")
                    st.markdown(chunk["text"])
                    st.markdown("---")


# ─── Handle quick-test prefill ────────────────────────────────────────────────
prefill = st.session_state.pop("_prefill", None)

# ─── Chat input ───────────────────────────────────────────────────────────────
user_input = st.chat_input("Type your support question…", key="chat_input")
if prefill:
    user_input = prefill

if user_input:
    # Guard: API key required
    if not os.environ.get("GEMINI_API_KEY"):
        st.error("⚠️ Please enter your Gemini API key in the sidebar before chatting.")
        st.stop()

    # Guard: knowledge base required
    if not st.session_state.kb_ready:
        st.warning("⚠️ Click **Load Knowledge Base** in the sidebar first.")
        st.stop()

    # Store user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # ── Process pipeline ──────────────────────────────────────────────────────
    with st.chat_message("assistant"):
        status_placeholder = st.empty()

        # Step 1: classify
        status_placeholder.markdown("🔍 *Classifying persona…*")
        try:
            classification = classify_customer_persona(user_input)
            persona = classification.get("persona", "Frustrated User")
            confidence = classification.get("confidence", 0.0)
            reasoning = classification.get("reasoning", "")
        except Exception as exc:
            st.error(f"Classification error: {exc}")
            st.stop()

        # Track frustrated turns for escalation logic
        if persona == "Frustrated User":
            st.session_state.frustrated_turns += 1
        else:
            st.session_state.frustrated_turns = 0

        st.session_state.persona_history.append(persona)

        # Step 2: retrieve context
        status_placeholder.markdown("📚 *Searching knowledge base…*")
        try:
            pipeline: LocalRAGPipeline = st.session_state.rag
            context_chunks = pipeline.retrieve_context(user_input)
        except Exception as exc:
            st.error(f"Retrieval error: {exc}")
            st.stop()

        # Step 3: generate response
        status_placeholder.markdown("✍️ *Generating adaptive response…*")
        try:
            result = generate_adaptive_response(
                user_query=user_input,
                persona=persona,
                context_chunks=context_chunks,
                conversation_history=st.session_state.messages,
                frustrated_turn_count=st.session_state.frustrated_turns,
            )
        except Exception as exc:
            st.error(f"Generation error: {exc}")
            st.stop()

        status_placeholder.empty()

        # ── Render response ───────────────────────────────────────────────────
        st.markdown(persona_badge(persona), unsafe_allow_html=True)

        if result["escalated"]:
            st.session_state.escalations += 1
            st.markdown(
                '<div class="escalation-banner">🚨 <strong>Escalated to Human Agent</strong> — '
                f"Reason: <code>{result['escalation_reason']}</code></div>",
                unsafe_allow_html=True,
            )

        st.markdown(result["response"])

        # Show classification meta in subtle expander
        with st.expander("🔬 Classification Details", expanded=False):
            col_a, col_b = st.columns(2)
            col_a.metric("Persona", persona)
            col_b.metric("Confidence", f"{confidence:.0%}")
            st.caption(f"Reasoning: {reasoning}")

        # Show handoff ticket if escalated
        if result.get("handoff_json"):
            with st.expander("📋 Human Agent Handoff Ticket", expanded=True):
                st.code(result["handoff_json"], language="json")

        # Show retrieved chunks
        if context_chunks:
            with st.expander(f"📚 Retrieved Context ({len(context_chunks)} chunks)", expanded=False):
                for i, chunk in enumerate(context_chunks, 1):
                    st.markdown(f"**Chunk {i}** — `{chunk['source']}` | score: `{chunk['score']:.3f}`")
                    st.markdown(chunk["text"])
                    st.markdown("---")

    # Store assistant message
    st.session_state.messages.append({
        "role": "assistant",
        "content": result["response"],
        "meta": {
            "persona": persona,
            "confidence": confidence,
            "escalated": result["escalated"],
        },
        "handoff_json": result.get("handoff_json"),
        "context_chunks": context_chunks,
    })

    st.session_state.total_queries += 1
    st.rerun()


# ─── Empty state ──────────────────────────────────────────────────────────────
if not st.session_state.messages:
    st.markdown("""
    <div style="text-align:center; padding: 60px 20px; color: #475569;">
        <div style="font-size: 3rem; margin-bottom: 12px;">🤖</div>
        <div style="font-size: 1.1rem; font-weight: 500; color: #94a3b8; margin-bottom: 8px;">
            Persona-Adaptive Support Agent
        </div>
        <div style="font-size: 0.875rem; max-width: 480px; margin: 0 auto; line-height: 1.6;">
            Load the knowledge base using the sidebar, then type your question.<br>
            The agent will classify your communication style and adapt accordingly.
        </div>
    </div>
    """, unsafe_allow_html=True)