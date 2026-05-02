# 🧠 Agentic RAG — Enterprise Knowledge Assistant

A production-grade **Agentic Retrieval-Augmented Generation** system that goes beyond
naive single-pass RAG by orchestrating multiple specialised AI agents in an iterative
pipeline with coverage-based loop control.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                        USER INTERFACE (Streamlit / CLI)                 │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │ User Query
                                ▼
┌────────────────────────────────────────────────────────────────────────┐
│                      ORCHESTRATOR AGENT (ChatCohere)                   │
│  • Manages state machine and agent handoffs                            │
│  • Implements iterative retrieval loop (max 2 iterations)              │
│  • Triggers re-retrieval when coverage < 60%                           │
│  • Synthesises final structured response                               │
└──────┬──────────────────┬──────────────────┬───────────────────────────┘
       │                  │                  │
       ▼                  ▼                  ▼
┌──────────────┐  ┌────────────────┐  ┌─────────────────────┐
│    AGENT 1   │  │    AGENT 2     │  │      AGENT 3        │
│   Query      │  │  Relevance     │  │  Tool Enrichment    │
│  Refinement  │  │  Ranking &     │  │                     │
│              │  │  Validation    │  │  • GlossaryTool     │
│ • Rewrites   │  │                │  │  • MetadataLookup   │
│   query      │  │ • Cohere       │  │  • CitationFormat   │
│ • Generates  │  │   Rerank API   │  │  • ComplianceCheck  │
│   sub-queries│  │ • Coverage     │  │  • RelatedTopics    │
│ • Detects    │  │   assessment   │  │                     │
│   domain     │  │ • Contradiction│  │  All tools are      │
│   & intent   │  │   detection    │  │  LLM-selected per   │
│              │  │ • Re-retrieval │  │  query context      │
│ ChatCohere   │  │   flag         │  │  ChatCohere         │
└──────┬───────┘  └───────┬────────┘  └──────────┬──────────┘
       │                  │                      │
       ▼                  ▼                      ▼
┌──────────────────────────────────────────────────────────────────────┐
│                      KNOWLEDGE BASE LAYER                            │
│                                                                      │
│   ┌────────────────────────────┐   ┌──────────────────────────────┐  │
│   │    Internal KB             │   │  External Docs (PDF/S3 Mock) │  │
│   │    (ChromaDB Collection)   │   │  (ChromaDB Collection)       │  │
│   │                            │   │                              │  │
│   │  • HR FAQ & Policies       │   │  • Q4 2024 Financial Report  │  │
│   │  • IT Security Policy      │   │  • Product Roadmap 2025      │  │
│   │  • IT Support FAQ          │   │  • Customer Success Playbook │  │
│   │  • Finance / Expenses      │   │  • ML Infrastructure Guide   │  │
│   │  • Engineering SDLC        │   │                              │  │
│   │  • API Design Standards    │   │  CohereEmbeddings            │  │
│   │  • GDPR Compliance         │   │  (embed-english-v3.0)        │  │
│   │  CohereEmbeddings          │   └──────────────────────────────┘  │
│   └────────────────────────────┘                                     │
│                                                                      │
│   ChromaDB PersistentClient (./chroma_db)                            │
│   Paragraph-aware chunking (600 chars, 80 overlap)                   │
└──────────────────────────────────────────────────────────────────────┘
```

## Screenshots

**UI — Query Input**
![UI overview showing the sidebar pipeline agents and sample query buttons](assets/image_one.png)

**Pipeline Results — Answer & Query Refinement Panel**
![Pipeline complete status, metrics (duration, iterations, coverage) and the answer box with the query refinement sidebar](assets/image_two.png)

**Answer Continued — Glossary & Compliance Panel**
![Bottom of the answer with next steps, glossary expansions and compliance flags](assets/image_three.png)

**Agent Execution Trace & Query History**
![Full 16-step agent execution trace with colour-coded statuses and the query history expander](assets/image_four.png)

---

## Pipeline Flow

```
1. User Query
      │
      ▼
2. Agent 1: Query Refinement
   • Refine query + generate 2-3 sub-queries
   • Detect domain (hr/it/finance/engineering/legal/product)
   • Detect intent (policy lookup / howto / financial data…)
   • Extract key terms
      │
      ▼
3. Multi-Query Retrieval
   • Retrieve from Internal KB + External Docs
   • Each of refined query + sub-queries retrieves top-8 chunks
   • Deduplicate across all queries and sources
      │
      ▼
4. Agent 2: Relevance Ranking & Validation
   • Cohere Rerank API → re-score all chunks
   • Filter chunks below MIN_RELEVANCE_SCORE (0.35)
   • LLM coverage assessment → score 0.0–1.0
   • Detect contradictions between chunks
   • Flag missing aspects
      │
      ├─── coverage < 60% ──► expand sub-queries, re-retrieve (max 2x)
      │
      ▼
5. Agent 3: Tool Enrichment
   • LLM selects tools relevant to query domain
   • GlossaryTool    → expand acronyms (ARR, GDPR, MFA…)
   • MetadataTool    → document author, version, last updated
   • CitationTool    → APA-style citations
   • ComplianceTool  → regulatory flag detection
   • RelatedTopics   → follow-up suggestions
      │
      ▼
6. Response Generation (Orchestrator)
   • Structured prompt: context + enrichment + coverage metadata
   • ChatCohere generates: Answer + Summary + Next Steps
      │
      ▼
7. Structured Output
   • Final answer with citations
   • Compliance flags
   • Glossary expansions
   • Related topics
   • Full agent execution trace
```

---

## Setup

### Prerequisites
- Python 3.10+
- A [Cohere API key](https://dashboard.cohere.com/api-keys)

### Installation

```bash
# Clone / copy the project
cd agentic_rag

# Create virtual environment
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Configure API key
echo "COHERE_API_KEY=your_key_here" > .env
```

### Running

**Streamlit UI** (recommended):
```bash
streamlit run app.py
```

**CLI — interactive REPL**:
```bash
python cli.py
```

**CLI — single query**:
```bash
python cli.py --query "What are the expense approval limits?"
```

**Force knowledge base rebuild**:
```bash
python cli.py --rebuild --query "What is the parental leave policy?"
```

---

## Configuration (`config.py`)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `COHERE_CHAT_MODEL` | `command-r-plus-08-2024` | LLM for all agents |
| `COHERE_EMBED_MODEL` | `embed-english-v3.0` | Embedding model |
| `COHERE_RERANK_MODEL` | `rerank-english-v3.0` | Reranker |
| `CHUNK_SIZE` | `600` | Characters per chunk |
| `CHUNK_OVERLAP` | `80` | Overlap between chunks |
| `TOP_K_RETRIEVAL` | `8` | Chunks retrieved per query |
| `TOP_K_RERANK` | `5` | Chunks kept after reranking |
| `MIN_RELEVANCE_SCORE` | `0.35` | Minimum rerank score to include |
| `COVERAGE_THRESHOLD` | `0.60` | Coverage score to skip re-retrieval |
| `MAX_ITERATIONS` | `2` | Maximum retrieval iterations |

---

## Project Structure

```
agentic_rag/
├── app.py                          # Streamlit UI
├── cli.py                          # Command-line interface
├── orchestrator.py                 # Orchestrator Agent (main coordinator)
├── config.py                       # Configuration
├── requirements.txt
│
├── agents/
│   ├── query_refinement_agent.py   # Agent 1: Query Refinement
│   ├── relevance_ranking_agent.py  # Agent 2: Relevance Ranking & Validation
│   └── tool_enrichment_agent.py    # Agent 3: Tool Enrichment (5 mock tools)
│
├── rag/
│   └── knowledge_base.py           # ChromaDB + CohereEmbeddings + retrieval
│
└── data/
    └── sample_data.py              # Internal KB docs + PDF mocks + Glossary
```

---

## Knowledge Base

### Internal KB (8 documents)
| Document | Source |
|----------|--------|
| Employee Onboarding FAQ | hr_faq |
| Leave and Absence Policy | hr_policy |
| Information Security Policy | it_security |
| IT Support FAQ | it_faq |
| Expense and Reimbursement Policy | finance_policy |
| SDLC Guide | engineering_docs |
| API Design Standards | engineering_docs |
| GDPR Compliance Guidelines | compliance |

### External Docs / PDF Mocks (4 documents)
| Document | Source |
|----------|--------|
| Q4 2024 Financial Report | external_pdf |
| Product Roadmap 2025 | external_pdf |
| Customer Success Playbook | external_pdf |
| ML Infrastructure Architecture | external_pdf |

---

## Sample Queries to Try

1. *"What is the process for submitting an expense report and what are the approval limits?"*
2. *"How do I set up VPN access and what are the password requirements?"*
3. *"What are the parental leave entitlements and how do I apply?"*
4. *"Explain the GDPR data breach notification requirements and timelines."*
5. *"What was the company's revenue performance in Q4 2024 and what is the 2025 outlook?"*
6. *"How does the code review process work and what are the release management procedures?"*
7. *"What is the customer health score methodology and when are accounts escalated?"*
8. *"Describe the ML training pipeline infrastructure and model serving setup."*

---

## Technologies

| Component | Technology |
|-----------|------------|
| LLM | `ChatCohere` — `command-r-plus-08-2024` |
| Embeddings | `CohereEmbeddings` — `embed-english-v3.0` |
| Reranking | `cohere.Client.rerank` — `rerank-english-v3.0` |
| Vector Store | `ChromaDB` (persistent) |
| LangChain | `langchain-cohere`, `langchain-chroma` |
| UI | `Streamlit` |
| CLI | `rich` |
