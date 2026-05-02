"""
orchestrator.py — Orchestrator Agent: Master coordinator for the Agentic RAG pipeline.

Workflow:
  1. Accept user query
  2. Call QueryRefinementAgent  → refined query + sub-queries
  3. Retrieve from KB + External sources (per refined + sub-queries)
  4. Call RelevanceRankingAgent → re-ranked, filtered, validated context
  5. If coverage insufficient → refine query further and re-retrieve (up to MAX_ITERATIONS)
  6. Call ToolEnrichmentAgent   → glossary, metadata, citations, compliance
  7. Generate final LLM response with structured answer, citations, next steps
  8. Return OrchestratorResult with full trace for observability
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from langchain_cohere import ChatCohere
from langchain_core.messages import HumanMessage, SystemMessage

import config
from rag.knowledge_base import KnowledgeBase, RetrievedChunk
from agents.query_refinement_agent import QueryRefinementAgent, QueryRefinementResult
from agents.relevance_ranking_agent import RelevanceRankingAgent, RankingResult
from agents.tool_enrichment_agent import ToolEnrichmentAgent, EnrichmentResult


# ── Trace / State ─────────────────────────────────────────────────────────────

@dataclass
class AgentStep:
    """A single recorded step in the orchestration trace."""
    step: int
    agent: str
    status: str       # "started" | "completed" | "skipped" | "error"
    detail: str = ""
    duration_ms: float = 0.0


@dataclass
class OrchestratorResult:
    """Full result returned to the UI / caller."""
    query: str
    final_answer: str
    structured_answer: str      # answer body
    citations: list[str]
    compliance_flags: list[dict]
    related_topics: list[str]
    glossary_expansions: dict[str, str]
    refinement: QueryRefinementResult | None
    ranking: RankingResult | None
    enrichment: EnrichmentResult | None
    iterations: int
    trace: list[AgentStep]
    total_duration_ms: float
    error: str = ""

    def is_success(self) -> bool:
        return not self.error

    def context_chunks_used(self) -> list[str]:
        if self.ranking:
            return [rc.chunk.title for rc in self.ranking.accepted_chunks()]
        return []


# ── Generation Prompt ─────────────────────────────────────────────────────────

GENERATION_SYSTEM_PROMPT = """You are an expert enterprise knowledge assistant.

Using the retrieved context and enrichment data provided, generate a comprehensive,
accurate, and well-structured answer to the user's query.

Your response must be formatted as follows:

## Answer
<Clear, direct answer to the query. Use bullet points or numbered lists where appropriate.
Cite sources inline as [Source Name].>

## Summary
<2–3 sentence summary of the key takeaways.>

## Recommended Next Steps
<2–4 concrete actionable steps the user should take, based on the answer.>

Guidelines:
- Answer ONLY from the provided context. Do not hallucinate.
- If the context is insufficient, clearly state what is missing.
- Use precise, professional language appropriate for an enterprise audience.
- Highlight any compliance considerations prominently.
- Keep the total response under 600 words unless the query requires more detail.
"""


# ── Orchestrator ──────────────────────────────────────────────────────────────

class OrchestratorAgent:
    """
    Central coordinator that manages the full Agentic RAG pipeline.

    Implements iterative retrieval with coverage-based loop control.
    All agent invocations are recorded in the execution trace.
    """

    def __init__(self, knowledge_base: KnowledgeBase) -> None:
        self._kb = knowledge_base
        self._refinement_agent = QueryRefinementAgent()
        self._ranking_agent = RelevanceRankingAgent()
        self._enrichment_agent = ToolEnrichmentAgent()
        self._llm = ChatCohere(
            cohere_api_key=config.COHERE_API_KEY,
            model=config.COHERE_CHAT_MODEL,
            temperature=0.2,
        )

    def run(self, query: str) -> OrchestratorResult:
        """
        Execute the full agentic RAG pipeline for the given query.
        """
        start_time = time.time()
        trace: list[AgentStep] = []
        step = 0

        def log(agent: str, status: str, detail: str = "", t0: float | None = None) -> None:
            nonlocal step
            step += 1
            duration = (time.time() - t0) * 1000 if t0 else 0.0
            trace.append(AgentStep(step=step, agent=agent, status=status, detail=detail, duration_ms=duration))
            if config.LOG_AGENT_STEPS:
                marker = "✓" if status == "completed" else "→" if status == "started" else "✗"
                print(f"  [{marker}] Step {step} | {agent} | {status}: {detail[:80]}")

        try:
            # ── Step 1: Query Refinement ───────────────────────────────────────
            log("QueryRefinementAgent", "started")
            t0 = time.time()
            refinement = self._refinement_agent.run(query)
            log("QueryRefinementAgent", "completed",
                f"Refined: '{refinement.refined_query}' | Domain: {refinement.domain}", t0)

            # ── Steps 2–4: Iterative Retrieval + Ranking ───────────────────────
            ranking: RankingResult | None = None
            all_chunks: list[RetrievedChunk] = []
            iterations = 0

            for iteration in range(config.MAX_ITERATIONS):
                iterations = iteration + 1
                retrieval_queries = refinement.retrieval_queries()

                # ── Retrieval ─────────────────────────────────────────────────
                log("KnowledgeBase", "started", f"Iteration {iterations} — {len(retrieval_queries)} query/queries")
                t0 = time.time()
                chunks = self._retrieve_multi_query(retrieval_queries)
                log("KnowledgeBase", "completed",
                    f"Retrieved {len(chunks)} unique chunks from KB + External", t0)

                # ── Re-ranking & Validation ───────────────────────────────────
                log("RelevanceRankingAgent", "started", f"Re-ranking {len(chunks)} chunks")
                t0 = time.time()
                ranking = self._ranking_agent.run(
                    query=refinement.refined_query,
                    chunks=chunks,
                )
                log("RelevanceRankingAgent", "completed",
                    f"Coverage: {ranking.coverage_score:.2f} | "
                    f"Accepted: {len(ranking.accepted_chunks())} chunks | "
                    f"Needs re-retrieval: {ranking.needs_reretrieval}", t0)

                all_chunks = chunks

                # ── Loop control ──────────────────────────────────────────────
                if not ranking.needs_reretrieval:
                    log("Orchestrator", "completed",
                        f"Sufficient coverage achieved after {iterations} iteration(s)")
                    break

                if iteration < config.MAX_ITERATIONS - 1:
                    log("Orchestrator", "started",
                        f"Coverage insufficient ({ranking.coverage_score:.2f}). "
                        f"Expanding query for iteration {iterations + 1}.")
                    # Expand with missing aspects as additional sub-queries
                    extra_queries = ranking.missing_aspects[:2]
                    refinement.sub_queries.extend(extra_queries)
                else:
                    log("Orchestrator", "completed",
                        f"Max iterations reached. Proceeding with coverage={ranking.coverage_score:.2f}")

            # ── Step 5: Tool Enrichment ────────────────────────────────────────
            accepted_chunks = ranking.accepted_chunks() if ranking else []
            context_text = ranking.context_string() if ranking else ""

            log("ToolEnrichmentAgent", "started")
            t0 = time.time()
            enrichment = self._enrichment_agent.run(
                query=refinement.refined_query,
                domain=refinement.domain,
                chunks=[rc.chunk for rc in accepted_chunks],
                context_text=context_text,
            )
            log("ToolEnrichmentAgent", "completed", enrichment.enrichment_summary, t0)

            # ── Step 6: Response Generation ───────────────────────────────────
            log("ResponseGenerator", "started")
            t0 = time.time()
            final_answer = self._generate_response(
                original_query=query,
                refined_query=refinement.refined_query,
                context=context_text,
                enrichment_data=enrichment.format_for_prompt(),
                coverage_score=ranking.coverage_score if ranking else 0.0,
                missing_aspects=ranking.missing_aspects if ranking else [],
            )
            log("ResponseGenerator", "completed",
                f"Generated {len(final_answer)} character response", t0)

            total_ms = (time.time() - start_time) * 1000

            return OrchestratorResult(
                query=query,
                final_answer=final_answer,
                structured_answer=final_answer,
                citations=enrichment.citations,
                compliance_flags=enrichment.compliance_flags,
                related_topics=enrichment.related_topics,
                glossary_expansions=enrichment.glossary_expansions,
                refinement=refinement,
                ranking=ranking,
                enrichment=enrichment,
                iterations=iterations,
                trace=trace,
                total_duration_ms=total_ms,
            )

        except Exception as exc:
            total_ms = (time.time() - start_time) * 1000
            error_msg = str(exc)
            log("Orchestrator", "error", error_msg)
            return OrchestratorResult(
                query=query,
                final_answer=f"An error occurred during processing: {error_msg}",
                structured_answer="",
                citations=[],
                compliance_flags=[],
                related_topics=[],
                glossary_expansions={},
                refinement=None,
                ranking=None,
                enrichment=None,
                iterations=0,
                trace=trace,
                total_duration_ms=total_ms,
                error=error_msg,
            )

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _retrieve_multi_query(
        self, queries: list[str]
    ) -> list[RetrievedChunk]:
        """Retrieve from both sources across all queries, deduplicate."""
        all_chunks: list[RetrievedChunk] = []
        seen_content: set[str] = set()

        for q in queries:
            for chunk in self._kb.retrieve_all(q, top_k=config.TOP_K_RETRIEVAL):
                key = chunk.content[:100]
                if key not in seen_content:
                    seen_content.add(key)
                    all_chunks.append(chunk)

        all_chunks.sort(key=lambda c: c.score, reverse=True)
        return all_chunks[:config.TOP_K_RETRIEVAL * 2]

    def _generate_response(
        self,
        original_query: str,
        refined_query: str,
        context: str,
        enrichment_data: str,
        coverage_score: float,
        missing_aspects: list[str],
    ) -> str:
        """Generate the final answer using retrieved context and enrichment."""
        coverage_note = ""
        if coverage_score < 0.5:
            coverage_note = (
                f"\n\n⚠️ Note: Context coverage is limited ({coverage_score:.0%}). "
                f"Missing aspects: {', '.join(missing_aspects[:3])}. "
                f"The answer may be incomplete."
            )

        user_message = (
            f"Original user query: {original_query}\n"
            f"Refined query: {refined_query}\n\n"
            f"--- Retrieved Context ---\n{context}\n\n"
            f"--- Enrichment Data ---\n{enrichment_data}\n"
            f"{coverage_note}"
        )

        messages = [
            SystemMessage(content=GENERATION_SYSTEM_PROMPT),
            HumanMessage(content=user_message),
        ]

        response = self._llm.invoke(messages)
        return response.content.strip()
