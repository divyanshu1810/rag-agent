"""
agents/query_refinement_agent.py — Agent 1: Query Refinement & Context Augmentation

Responsibilities:
  • Detect vague, ambiguous, or incomplete queries
  • Rewrite the query for improved retrieval precision
  • Generate sub-queries to improve coverage
  • Identify the domain/intent of the query
  • Expand domain-specific terminology (acronyms, synonyms)

Returns a structured QueryRefinementResult consumed by the orchestrator.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from langchain_cohere import ChatCohere
from langchain_core.messages import HumanMessage, SystemMessage

import config


# ── Output Model ──────────────────────────────────────────────────────────────

@dataclass
class QueryRefinementResult:
    """Structured output from the Query Refinement Agent."""
    original_query: str
    refined_query: str
    sub_queries: list[str]
    intent: str                       # e.g. "policy lookup", "technical howto", "financial data"
    domain: str                       # e.g. "hr", "it", "finance", "engineering", "legal"
    key_terms: list[str]
    is_ambiguous: bool
    clarification_note: str = ""
    confidence: float = 1.0

    def retrieval_queries(self) -> list[str]:
        """All queries to use for retrieval (primary + sub-queries, deduplicated)."""
        queries = [self.refined_query] + self.sub_queries
        seen: set[str] = set()
        result = []
        for q in queries:
            if q.lower() not in seen:
                seen.add(q.lower())
                result.append(q)
        return result

    def summary(self) -> str:
        lines = [
            f"Original  : {self.original_query}",
            f"Refined   : {self.refined_query}",
            f"Intent    : {self.intent}  |  Domain: {self.domain}",
            f"Sub-queries: {self.sub_queries}",
            f"Key terms : {self.key_terms}",
            f"Ambiguous : {self.is_ambiguous}",
        ]
        if self.clarification_note:
            lines.append(f"Note      : {self.clarification_note}")
        return "\n".join(lines)


# ── Agent ─────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a Query Refinement Agent in an enterprise Agentic RAG pipeline.

Your job is to analyse a user query and produce a JSON object that helps downstream retrieval
and generation stages work more precisely.

Steps:
1. Identify the user's true intent (policy lookup, technical how-to, financial data, 
   product feature question, compliance check, etc.).
2. Identify the domain (hr, it, finance, engineering, legal, product, customer_success, general).
3. Rewrite the query to be more specific, removing ambiguity, expanding acronyms,
   and adding relevant domain context. Keep it one concise sentence.
4. Generate 2–3 focused sub-queries that cover different facets of the main query.
   Sub-queries help retrieve context that the main query might miss.
5. Extract the 3–6 most important key terms for keyword filtering.
6. Flag if the query is ambiguous and add a short clarification_note if useful.
7. Assign a confidence score (0.0–1.0) for how well you understood the intent.

Return ONLY a valid JSON object — no markdown, no prose, no code fences.

JSON schema:
{
  "refined_query": "<rewritten query>",
  "sub_queries": ["<sub-query 1>", "<sub-query 2>", "<sub-query 3>"],
  "intent": "<intent label>",
  "domain": "<domain label>",
  "key_terms": ["term1", "term2", "term3"],
  "is_ambiguous": false,
  "clarification_note": "",
  "confidence": 0.95
}"""


class QueryRefinementAgent:
    """
    Agent 1: Rewrites and augments the user query to improve retrieval quality.
    Uses ChatCohere with structured JSON output.
    """

    def __init__(self) -> None:
        self._llm = ChatCohere(
            cohere_api_key=config.COHERE_API_KEY,
            model=config.COHERE_CHAT_MODEL,
            temperature=0.1,   # low temp for deterministic refinement
        )

    def run(self, query: str) -> QueryRefinementResult:
        """
        Refine the user query and return a structured result.
        Falls back gracefully if LLM returns malformed JSON.
        """
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=f"User query: {query}"),
        ]

        response = self._llm.invoke(messages)
        raw = response.content.strip()

        try:
            data = self._parse_json(raw)
            return QueryRefinementResult(
                original_query=query,
                refined_query=data.get("refined_query", query),
                sub_queries=data.get("sub_queries", []),
                intent=data.get("intent", "general"),
                domain=data.get("domain", "general"),
                key_terms=data.get("key_terms", []),
                is_ambiguous=data.get("is_ambiguous", False),
                clarification_note=data.get("clarification_note", ""),
                confidence=float(data.get("confidence", 0.9)),
            )
        except Exception:
            # Fallback: return unmodified query
            return QueryRefinementResult(
                original_query=query,
                refined_query=query,
                sub_queries=[],
                intent="general",
                domain="general",
                key_terms=query.split()[:5],
                is_ambiguous=False,
                confidence=0.5,
            )

    def _parse_json(self, text: str) -> dict:
        """Strip markdown fences and parse JSON."""
        text = re.sub(r"```(?:json)?", "", text).strip().rstrip("`").strip()
        # Find the outermost JSON object
        start = text.find("{")
        end = text.rfind("}") + 1
        if start == -1 or end == 0:
            raise ValueError("No JSON object found")
        return json.loads(text[start:end])
