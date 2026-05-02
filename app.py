"""
app.py — Streamlit UI for the Agentic RAG System.

Run:
    streamlit run app.py
"""
from __future__ import annotations

import sys
import time
import traceback

import streamlit as st

# ── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Agentic RAG — Enterprise Knowledge Assistant",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

  html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

  .main-header {
    background: linear-gradient(135deg, #0f1117 0%, #1a1f2e 50%, #0d1421 100%);
    border: 1px solid rgba(99,179,237,0.2);
    border-radius: 16px;
    padding: 2rem 2.5rem;
    margin-bottom: 1.5rem;
  }
  .main-header h1 { color: #e2e8f0; font-size: 1.8rem; font-weight: 700; margin: 0 0 0.25rem 0; }
  .main-header p  { color: #94a3b8; font-size: 0.95rem; margin: 0; }

  .agent-card {
    background: #1e2433;
    border: 1px solid #2d3748;
    border-radius: 12px;
    padding: 1rem 1.25rem;
    margin-bottom: 0.75rem;
  }
  .agent-card h4 { color: #63b3ed; font-size: 0.85rem; font-weight: 600; margin: 0 0 0.25rem 0; text-transform: uppercase; letter-spacing: 0.05em; }
  .agent-card p  { color: #cbd5e0; font-size: 0.88rem; margin: 0; }

  .metric-pill {
    display: inline-block;
    background: #2d3748;
    border: 1px solid #4a5568;
    border-radius: 999px;
    padding: 0.2rem 0.75rem;
    font-size: 0.78rem;
    color: #a0aec0;
    margin: 0.15rem 0.15rem 0.15rem 0;
    font-family: 'JetBrains Mono', monospace;
  }
  .metric-pill.green  { border-color: #48bb78; color: #68d391; }
  .metric-pill.amber  { border-color: #ed8936; color: #fbd38d; }
  .metric-pill.red    { border-color: #fc8181; color: #feb2b2; }
  .metric-pill.blue   { border-color: #63b3ed; color: #90cdf4; }

  .trace-step {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    padding: 0.4rem 0.75rem;
    border-radius: 6px;
    margin-bottom: 0.3rem;
  }
  .trace-step.completed { background: rgba(72,187,120,0.08); border-left: 3px solid #48bb78; color: #9ae6b4; }
  .trace-step.started   { background: rgba(99,179,237,0.08); border-left: 3px solid #63b3ed; color: #90cdf4; }
  .trace-step.error     { background: rgba(252,129,129,0.08); border-left: 3px solid #fc8181; color: #feb2b2; }

  .answer-box {
    background: #1a202c;
    border: 1px solid #2d3748;
    border-radius: 12px;
    padding: 1.5rem;
    color: #ffffff;
  }
  .answer-box *, .answer-box p, .answer-box li, .answer-box strong, .answer-box em, .answer-box code {
    color: #ffffff !important;
  }

  .compliance-flag {
    background: rgba(237,137,54,0.08);
    border: 1px solid rgba(237,137,54,0.3);
    border-radius: 8px;
    padding: 0.6rem 1rem;
    margin-bottom: 0.5rem;
    font-size: 0.85rem;
    color: #fbd38d;
  }

  .citation-item {
    font-size: 0.8rem;
    color: #718096;
    padding: 0.25rem 0;
    border-bottom: 1px solid #2d3748;
    font-style: italic;
  }

  .sample-query {
    background: #1e2433;
    border: 1px solid #2d3748;
    border-radius: 8px;
    padding: 0.5rem 0.9rem;
    font-size: 0.83rem;
    color: #a0aec0;
    cursor: pointer;
    margin-bottom: 0.4rem;
    transition: border-color 0.2s;
  }

  div[data-testid="stExpander"] > div { border-radius: 8px !important; }
  .stTextArea textarea { font-family: 'Inter', sans-serif !important; background: #1a202c !important; border-color: #2d3748 !important; color: #e2e8f0 !important; }
  .stButton > button { border-radius: 8px !important; font-weight: 600 !important; }
</style>
""", unsafe_allow_html=True)


# ── Session State ──────────────────────────────────────────────────────────────

def _init_state() -> None:
    defaults = {
        "kb_ready": False,
        "orchestrator": None,
        "history": [],
        "query_input": "",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()


# ── KB Initialisation (cached) ─────────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def _load_system():
    """Load and initialise KB + Orchestrator once per session."""
    from rag.knowledge_base import KnowledgeBase
    from orchestrator import OrchestratorAgent
    kb = KnowledgeBase()
    kb.initialise()
    orch = OrchestratorAgent(kb)
    return kb, orch


# ── Sidebar ────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("### 🧠 Agentic RAG")
    st.caption("Enterprise Knowledge Assistant")
    st.divider()

    # Agent overview
    st.markdown("**Pipeline Agents**")
    agents_info = [
        ("🔍", "Query Refinement", "Rewrites & expands the user query"),
        ("📊", "Relevance Ranking", "Re-ranks, filters & validates context"),
        ("🛠️", "Tool Enrichment", "Glossary, metadata, citations, compliance"),
        ("🎯", "Orchestrator", "Manages workflow & generates response"),
    ]
    for icon, name, desc in agents_info:
        st.markdown(
            f'<div class="agent-card">'
            f'<h4>{icon} {name}</h4><p>{desc}</p>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.divider()

    # Sources
    st.markdown("**Knowledge Sources**")
    col1, col2 = st.columns(2)
    col1.metric("📚 Internal KB", "8 docs", delta=None)
    col2.metric("📄 External PDFs", "4 docs", delta=None)

    st.divider()

    # Settings
    st.markdown("**Settings**")
    force_rebuild = st.checkbox("Force KB rebuild", value=False)
    show_trace = st.checkbox("Show agent trace", value=True)
    show_chunks = st.checkbox("Show retrieved chunks", value=False)

    st.divider()
    st.caption("Built with ChatCohere · CohereEmbeddings · ChromaDB")


# ── Main Header ────────────────────────────────────────────────────────────────

st.markdown("""
<div class="main-header">
  <h1>🧠 Agentic RAG — Enterprise Knowledge Assistant</h1>
  <p>Multi-agent pipeline with iterative retrieval, reranking, tool enrichment & structured generation</p>
</div>
""", unsafe_allow_html=True)


# ── System Initialisation ──────────────────────────────────────────────────────

if not st.session_state.kb_ready:
    with st.status("🚀 Initialising knowledge base...", expanded=True) as status:
        try:
            st.write("Loading Cohere embeddings model...")
            kb, orch = _load_system()
            st.session_state.orchestrator = orch
            st.session_state.kb_ready = True
            stats = kb.collection_stats()
            st.write(f"✅ Internal KB: {stats.get('knowledge_base', {}).get('count', 0)} chunks")
            st.write(f"✅ External Docs: {stats.get('external_docs', {}).get('count', 0)} chunks")
            status.update(label="✅ System ready!", state="complete")
        except Exception as e:
            status.update(label=f"❌ Initialisation failed: {e}", state="error")
            st.error(f"**Error:** {e}\n\n**Traceback:**\n```\n{traceback.format_exc()}\n```")
            st.stop()
else:
    # Already loaded — get from cache
    kb, orch = _load_system()
    st.session_state.orchestrator = orch


# ── Sample Queries ─────────────────────────────────────────────────────────────

SAMPLE_QUERIES = [
    "What is the process for submitting an expense report and what are the approval limits?",
    "How do I set up VPN access and what are the password requirements?",
    "What are the parental leave entitlements and how do I apply?",
    "Explain the GDPR data breach notification requirements and timelines.",
    "What was the company's revenue performance in Q4 2024 and what is the 2025 outlook?",
    "How does the code review process work and what are the release management procedures?",
    "What is the customer health score methodology and when are accounts escalated?",
    "Describe the ML training pipeline infrastructure and model serving setup.",
]

st.markdown("#### 💬 Ask a Question")
st.markdown("*Try a sample query or type your own:*")

# Sample query buttons in a grid
cols = st.columns(2)
for i, sample in enumerate(SAMPLE_QUERIES[:6]):
    if cols[i % 2].button(f"📎 {sample[:65]}…" if len(sample) > 65 else f"📎 {sample}", key=f"sq_{i}"):
        st.session_state.query_input = sample


# ── Query Input ────────────────────────────────────────────────────────────────

query = st.text_area(
    label="Your query",
    value=st.session_state.query_input,
    placeholder="Ask anything about company policies, financials, product, engineering, compliance…",
    height=100,
    label_visibility="collapsed",
)

col_btn1, col_btn2, col_btn3 = st.columns([1, 1, 5])
run_btn = col_btn1.button("🚀 Run", type="primary", use_container_width=True)
clear_btn = col_btn2.button("🗑️ Clear", use_container_width=True)

if clear_btn:
    st.session_state.query_input = ""
    st.rerun()


# ── Pipeline Execution ─────────────────────────────────────────────────────────

if run_btn and query.strip():
    orch: "OrchestratorAgent" = st.session_state.orchestrator

    with st.status("⚙️ Running agentic pipeline…", expanded=True) as pipeline_status:
        status_placeholder = st.empty()

        def show_step(msg: str) -> None:
            status_placeholder.markdown(f"`{msg}`")

        show_step("Step 1/4 — Query Refinement Agent analysing query…")
        t_start = time.time()
        result = orch.run(query.strip())
        elapsed = (time.time() - t_start)

        if result.is_success():
            pipeline_status.update(
                label=f"✅ Pipeline complete in {elapsed:.1f}s  ({result.iterations} iteration{'s' if result.iterations > 1 else ''})",
                state="complete"
            )
        else:
            pipeline_status.update(label=f"❌ Pipeline error: {result.error}", state="error")

    # ── Results Layout ─────────────────────────────────────────────────────────
    st.divider()

    # ── Top metrics ────────────────────────────────────────────────────────────
    mc1, mc2, mc3, mc4, mc5 = st.columns(5)
    coverage = result.ranking.coverage_score if result.ranking else 0
    accepted = len(result.ranking.accepted_chunks()) if result.ranking else 0
    color = "green" if coverage >= 0.7 else "amber" if coverage >= 0.4 else "red"
    mc1.metric("⏱ Duration", f"{result.total_duration_ms/1000:.1f}s")
    mc2.metric("🔄 Iterations", result.iterations)
    mc3.metric("📄 Chunks Used", accepted)
    mc4.metric("📈 Coverage", f"{coverage:.0%}")
    mc5.metric("🛠 Tools Run", len(result.enrichment.tools_invoked) if result.enrichment else 0)

    st.divider()

    # ── Two-column layout: Answer + Sidebar ───────────────────────────────────
    left, right = st.columns([3, 1.2])

    with left:
        st.markdown("### 📋 Answer")
        st.markdown(
            f'<div class="answer-box">{result.final_answer}</div>',
            unsafe_allow_html=True,
        )

        # Citations
        if result.citations:
            with st.expander(f"📚 References ({len(result.citations)})", expanded=False):
                for i, cite in enumerate(result.citations, 1):
                    st.markdown(
                        f'<div class="citation-item">[{i}] {cite}</div>',
                        unsafe_allow_html=True,
                    )

    with right:
        # Query Refinement panel
        if result.refinement:
            with st.expander("🔍 Query Refinement", expanded=True):
                ref = result.refinement
                st.markdown(
                    f'<span class="metric-pill blue">domain: {ref.domain}</span>'
                    f'<span class="metric-pill">intent: {ref.intent}</span>',
                    unsafe_allow_html=True,
                )
                st.caption("**Refined query:**")
                st.info(ref.refined_query)
                if ref.sub_queries:
                    st.caption("**Sub-queries:**")
                    for sq in ref.sub_queries:
                        st.markdown(f"• {sq}")
                if ref.key_terms:
                    st.caption("**Key terms:**")
                    pills = "".join(f'<span class="metric-pill">{t}</span>' for t in ref.key_terms)
                    st.markdown(pills, unsafe_allow_html=True)

        # Compliance flags
        if result.compliance_flags:
            with st.expander(f"⚠️ Compliance ({len(result.compliance_flags)})", expanded=True):
                for flag in result.compliance_flags:
                    st.markdown(
                        f'<div class="compliance-flag">'
                        f'<strong>{flag["regulation"]}</strong><br>{flag["note"]}'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

        # Glossary
        if result.glossary_expansions:
            with st.expander(f"📖 Glossary ({len(result.glossary_expansions)} terms)", expanded=False):
                for term, defn in list(result.glossary_expansions.items())[:8]:
                    st.markdown(f"**{term}** — {defn}")
                    st.divider()

        # Related topics
        if result.related_topics:
            with st.expander("💡 Related Topics", expanded=False):
                for topic in result.related_topics:
                    st.markdown(f"• {topic}")

    # ── Agent Trace ────────────────────────────────────────────────────────────
    if show_trace and result.trace:
        st.divider()
        with st.expander(f"🔬 Agent Execution Trace ({len(result.trace)} steps)", expanded=False):
            for step in result.trace:
                css = step.status if step.status in ("completed", "started", "error") else "started"
                duration_str = f" [{step.duration_ms:.0f}ms]" if step.duration_ms > 0 else ""
                st.markdown(
                    f'<div class="trace-step {css}">'
                    f'<strong>Step {step.step}</strong> · {step.agent} · {step.status}{duration_str}'
                    f'{"<br>" + step.detail if step.detail else ""}'
                    f'</div>',
                    unsafe_allow_html=True,
                )

    # ── Retrieved Chunks (debug) ───────────────────────────────────────────────
    if show_chunks and result.ranking:
        st.divider()
        with st.expander(f"🔎 Retrieved & Ranked Chunks ({len(result.ranking.ranked_chunks)} total)", expanded=False):
            for i, rc in enumerate(result.ranking.ranked_chunks):
                badge = "✅" if rc.include else "❌"
                color_map = {"high": "🟢", "medium": "🟡", "low": "🔴"}
                st.markdown(
                    f"{badge} {color_map.get(rc.relevance_label, '⚪')} "
                    f"**[{rc.chunk.source}]** {rc.chunk.title} "
                    f"— rerank: `{rc.rerank_score:.3f}` | label: `{rc.relevance_label}`"
                )
                if rc.include:
                    with st.container():
                        st.caption(rc.chunk.content[:300] + "…" if len(rc.chunk.content) > 300 else rc.chunk.content)
                st.divider()

    # Save to history
    st.session_state.history.append({
        "query": query,
        "answer": result.final_answer[:200] + "…",
        "coverage": coverage,
    })

elif run_btn and not query.strip():
    st.warning("Please enter a query before running.")


# ── Query History ──────────────────────────────────────────────────────────────

if st.session_state.history:
    st.divider()
    with st.expander(f"📜 Query History ({len(st.session_state.history)} queries)", expanded=False):
        for i, h in enumerate(reversed(st.session_state.history[-10:]), 1):
            cov_color = "🟢" if h["coverage"] >= 0.7 else "🟡" if h["coverage"] >= 0.4 else "🔴"
            st.markdown(f"**{i}.** {cov_color} `{h['coverage']:.0%}` — **{h['query']}**")
            st.caption(h["answer"])
            st.divider()
