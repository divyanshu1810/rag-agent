"""
agents/relevance_ranking_agent.py — Agent 2: Relevance Ranking, Filtering & Validation

Responsibilities:
  • Re-rank retrieved chunks using Cohere Rerank API
  • Filter out low-relevance chunks below a configurable threshold
  • Assess overall context coverage for the refined query
  • Flag missing evidence and determine if re-retrieval is needed
  • Detect contradictions between chunks

Returns a structured RankingResult consumed by the orchestrator.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

import cohere
from langchain_cohere import ChatCohere
from langchain_core.messages import HumanMessage, SystemMessage

import config
from rag.knowledge_base import RetrievedChunk


# ── Output Model ──────────────────────────────────────────────────────────────

@dataclass
class RankedChunk:
    """A chunk after re-ranking with updated relevance score."""
    chunk: RetrievedChunk
    rerank_score: float
    relevance_label: str      # "high", "medium", "low"
    include: bool             # whether to pass to generation

    def to_context_str(self) -> str:
        return (
            f"[Source: {self.chunk.title} | {self.chunk.source} | "
            f"Relevance: {self.relevance_label}]\n{self.chunk.content}"
        )


@dataclass
class RankingResult:
    """Structured output from the Relevance Ranking Agent."""
    ranked_chunks: list[RankedChunk]
    coverage_score: float          # 0.0 – 1.0
    coverage_assessment: str       # human-readable assessment
    missing_aspects: list[str]     # aspects of the query not covered
    needs_reretrieval: bool        # orchestrator should try again
    contradictions_found: bool
    contradiction_note: str = ""

    def accepted_chunks(self) -> list[RankedChunk]:
        """Return only chunks flagged for inclusion."""
        return [c for c in self.ranked_chunks if c.include]

    def context_string(self) -> str:
        """Format accepted chunks for LLM context."""
        parts = []
        for i, rc in enumerate(self.accepted_chunks(), 1):
            parts.append(f"--- Context Block {i} ---\n{rc.to_context_str()}")
        return "\n\n".join(parts)

    def summary(self) -> str:
        total = len(self.ranked_chunks)
        accepted = len(self.accepted_chunks())
        lines = [
            f"Chunks retrieved: {total} → accepted: {accepted}",
            f"Coverage score  : {self.coverage_score:.2f} — {self.coverage_assessment}",
            f"Missing aspects : {self.missing_aspects}",
            f"Needs re-retrieval: {self.needs_reretrieval}",
        ]
        if self.contradictions_found:
            lines.append(f"⚠ Contradictions: {self.contradiction_note}")
        return "\n".join(lines)


# ── Prompts ───────────────────────────────────────────────────────────────────

COVERAGE_SYSTEM_PROMPT = """You are a Context Validation Agent in an enterprise RAG pipeline.

Given a user query and a set of retrieved context chunks, your job is to:
1. Estimate coverage_score (0.0–1.0): how well the context collectively answers the query.
   - 0.0 = no relevant information
   - 0.5 = partial information, key aspects missing
   - 1.0 = comprehensive coverage
2. List missing_aspects: specific sub-topics or facts the context does NOT address.
3. Set needs_reretrieval: true if coverage_score < 0.60 or critical information is absent.
4. Set contradictions_found: true if chunks contain conflicting information.
5. Write a short coverage_assessment (one sentence).
6. If contradictions found, describe them in contradiction_note.

Return ONLY a valid JSON object — no markdown, no prose, no code fences.

JSON schema:
{
  "coverage_score": 0.75,
  "coverage_assessment": "<one sentence>",
  "missing_aspects": ["aspect 1", "aspect 2"],
  "needs_reretrieval": false,
  "contradictions_found": false,
  "contradiction_note": ""
}"""


# ── Agent ─────────────────────────────────────────────────────────────────────

class RelevanceRankingAgent:
    """
    Agent 2: Re-ranks chunks via Cohere Rerank, filters weak evidence,
    and validates coverage sufficiency.
    """

    def __init__(self) -> None:
        self._cohere_client = cohere.Client(api_key=config.COHERE_API_KEY)
        self._llm = ChatCohere(
            cohere_api_key=config.COHERE_API_KEY,
            model=config.COHERE_CHAT_MODEL,
            temperature=0.0,
        )
        self._min_score = config.MIN_RELEVANCE_SCORE

    def run(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_k: int = config.TOP_K_RERANK,
    ) -> RankingResult:
        """
        Re-rank chunks, filter, and assess coverage.
        Falls back to score-based ranking if Rerank API fails.
        """
        if not chunks:
            return RankingResult(
                ranked_chunks=[],
                coverage_score=0.0,
                coverage_assessment="No context was retrieved.",
                missing_aspects=["All aspects are uncovered — no context available."],
                needs_reretrieval=True,
                contradictions_found=False,
            )

        ranked = self._rerank(query, chunks, top_k)
        coverage = self._assess_coverage(query, ranked)
        return coverage

    # ── Re-ranking ────────────────────────────────────────────────────────────

    def _rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_k: int,
    ) -> list[RankedChunk]:
        """Use Cohere Rerank to re-score chunks; fallback to embedding scores."""
        documents = [c.content for c in chunks]

        try:
            response = self._cohere_client.rerank(
                model=config.COHERE_RERANK_MODEL,
                query=query,
                documents=documents,
                top_n=min(top_k, len(documents)),
            )
            ranked: list[RankedChunk] = []
            for result in response.results:
                chunk = chunks[result.index]
                score = float(result.relevance_score)
                ranked.append(
                    RankedChunk(
                        chunk=chunk,
                        rerank_score=score,
                        relevance_label=self._label(score),
                        include=score >= self._min_score,
                    )
                )
            # Always include at least 2 chunks even if below threshold
            if sum(1 for r in ranked if r.include) < 2 and ranked:
                for r in ranked[:2]:
                    r.include = True
            return ranked

        except Exception:
            # Fallback: sort by original embedding score
            sorted_chunks = sorted(chunks, key=lambda c: c.score, reverse=True)[:top_k]
            return [
                RankedChunk(
                    chunk=c,
                    rerank_score=c.score,
                    relevance_label=self._label(c.score),
                    include=c.score >= self._min_score,
                )
                for c in sorted_chunks
            ]

    def _label(self, score: float) -> str:
        if score >= 0.70:
            return "high"
        if score >= 0.40:
            return "medium"
        return "low"

    # ── Coverage Validation ───────────────────────────────────────────────────

    def _assess_coverage(
        self,
        query: str,
        ranked: list[RankedChunk],
    ) -> RankingResult:
        """Ask the LLM to assess coverage given the re-ranked context."""
        accepted = [r for r in ranked if r.include]

        if not accepted:
            return RankingResult(
                ranked_chunks=ranked,
                coverage_score=0.0,
                coverage_assessment="No chunks passed the relevance threshold.",
                missing_aspects=["All query aspects are unaddressed."],
                needs_reretrieval=True,
                contradictions_found=False,
            )

        context_preview = "\n\n".join(
            f"Chunk {i+1} [score={r.rerank_score:.3f}]:\n{r.chunk.content[:400]}"
            for i, r in enumerate(accepted[:6])
        )

        messages = [
            SystemMessage(content=COVERAGE_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"User query: {query}\n\n"
                    f"Retrieved context ({len(accepted)} chunks):\n\n{context_preview}"
                )
            ),
        ]

        try:
            response = self._llm.invoke(messages)
            raw = response.content.strip()
            data = self._parse_json(raw)
            return RankingResult(
                ranked_chunks=ranked,
                coverage_score=float(data.get("coverage_score", 0.5)),
                coverage_assessment=data.get("coverage_assessment", ""),
                missing_aspects=data.get("missing_aspects", []),
                needs_reretrieval=bool(data.get("needs_reretrieval", False)),
                contradictions_found=bool(data.get("contradictions_found", False)),
                contradiction_note=data.get("contradiction_note", ""),
            )
        except Exception:
            # Fallback coverage estimate
            avg_score = sum(r.rerank_score for r in accepted) / len(accepted)
            coverage = min(avg_score + 0.1, 1.0)
            return RankingResult(
                ranked_chunks=ranked,
                coverage_score=coverage,
                coverage_assessment=f"Coverage estimated from average rerank score ({avg_score:.2f}).",
                missing_aspects=[],
                needs_reretrieval=coverage < config.COVERAGE_THRESHOLD,
                contradictions_found=False,
            )

    def _parse_json(self, text: str) -> dict:
        text = re.sub(r"```(?:json)?", "", text).strip().rstrip("`").strip()
        start = text.find("{")
        end = text.rfind("}") + 1
        if start == -1 or end == 0:
            raise ValueError("No JSON found")
        return json.loads(text[start:end])
