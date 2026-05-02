"""
agents/tool_enrichment_agent.py — Agent 3: Tool / API Enrichment Agent

Provides structured enrichment via a suite of mock tools:
  1. GlossaryTool       — expands acronyms and domain terms
  2. MetadataLookupTool — retrieves document metadata (author, date, version)
  3. CitationFormatterTool — generates formatted citations from chunk metadata
  4. ComplianceCheckerTool — flags regulatory / policy implications
  5. RelatedTopicsTool  — suggests related topics for follow-up queries

The agent decides which tools to invoke based on context, then consolidates
the enrichment data into a structured EnrichmentResult.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime

from langchain_cohere import ChatCohere
from langchain_core.messages import HumanMessage, SystemMessage

import config
from rag.knowledge_base import RetrievedChunk
from data.sample_data import GLOSSARY


# ── Mock Tool Implementations ─────────────────────────────────────────────────

class GlossaryTool:
    """Expand known acronyms and technical terms found in text."""

    def run(self, text: str) -> dict[str, str]:
        found: dict[str, str] = {}
        words = set(re.findall(r'\b[A-Z]{2,10}\b', text))
        for word in words:
            if word in GLOSSARY:
                found[word] = GLOSSARY[word]
        # Also check lowercase multi-word terms
        for term, definition in GLOSSARY.items():
            if term.lower() in text.lower() and term not in found:
                found[term] = definition
        return found


class MetadataLookupTool:
    """Return structured metadata for retrieved documents."""

    _METADATA_DB: dict[str, dict] = {
        "hr_faq":          {"author": "HR Department",     "last_updated": "2024-11-15", "version": "3.2", "review_cycle": "Annual"},
        "hr_policy":       {"author": "People Operations", "last_updated": "2025-01-08", "version": "5.0", "review_cycle": "Annual"},
        "it_security":     {"author": "CISO Office",       "last_updated": "2024-12-01", "version": "4.1", "review_cycle": "Semi-annual"},
        "it_faq":          {"author": "IT Helpdesk",       "last_updated": "2025-02-20", "version": "2.8", "review_cycle": "Quarterly"},
        "finance_policy":  {"author": "Finance & Accounting", "last_updated": "2024-09-30", "version": "6.3", "review_cycle": "Annual"},
        "engineering_docs": {"author": "Engineering Leadership", "last_updated": "2025-03-01", "version": "1.9", "review_cycle": "Quarterly"},
        "compliance":      {"author": "Legal & Compliance", "last_updated": "2024-10-15", "version": "2.5", "review_cycle": "Semi-annual"},
        "external_pdf":    {"author": "Strategy Team",     "last_updated": "2025-01-31", "version": "N/A",  "review_cycle": "Ad-hoc"},
    }

    def run(self, sources: list[str]) -> list[dict]:
        results = []
        seen: set[str] = set()
        for source in sources:
            if source not in seen and source in self._METADATA_DB:
                meta = self._METADATA_DB[source].copy()
                meta["source"] = source
                results.append(meta)
                seen.add(source)
        return results


class CitationFormatterTool:
    """Generate APA-style citations from chunk metadata."""

    def run(self, chunks: list[RetrievedChunk]) -> list[str]:
        citations: list[str] = []
        seen_titles: set[str] = set()
        year = datetime.now().year
        for chunk in chunks:
            if chunk.title not in seen_titles:
                citation = (
                    f"{chunk.source.replace('_', ' ').title()} ({year}). "
                    f"*{chunk.title}*. Internal Document. "
                    f"Retrieved from internal knowledge base."
                )
                citations.append(citation)
                seen_titles.add(chunk.title)
        return citations


class ComplianceCheckerTool:
    """Flag regulatory / policy implications in the context."""

    _COMPLIANCE_RULES: list[dict] = [
        {
            "keywords": ["gdpr", "personal data", "pii", "data subject", "erasure", "consent"],
            "regulation": "GDPR",
            "note": "Response involves personal data processing. Ensure GDPR Article 5 principles are adhered to.",
        },
        {
            "keywords": ["password", "mfa", "multi-factor", "authentication", "encryption"],
            "regulation": "ISO 27001 / SOC2",
            "note": "Security controls referenced. Verify alignment with current IS Policy version.",
        },
        {
            "keywords": ["expense", "reimbursement", "approval", "procurement", "finance"],
            "regulation": "Internal Finance Policy",
            "note": "Financial transaction referenced. Approval authority limits apply.",
        },
        {
            "keywords": ["leave", "parental", "sick", "absence", "probation"],
            "regulation": "Employment Law / HR Policy",
            "note": "Leave entitlements may vary by jurisdiction. Verify local employment law compliance.",
        },
        {
            "keywords": ["api", "authentication", "jwt", "oauth", "rate limit"],
            "regulation": "API Security Standards",
            "note": "API security standards apply. Confirm OAuth2 scopes are correctly scoped.",
        },
    ]

    def run(self, text: str) -> list[dict]:
        text_lower = text.lower()
        flags: list[dict] = []
        for rule in self._COMPLIANCE_RULES:
            if any(kw in text_lower for kw in rule["keywords"]):
                flags.append({
                    "regulation": rule["regulation"],
                    "note": rule["note"],
                })
        return flags


class RelatedTopicsTool:
    """Suggest related topics based on query domain."""

    _RELATED_TOPICS: dict[str, list[str]] = {
        "hr":          ["Employee handbook", "Performance management", "Compensation and benefits", "Disciplinary procedures"],
        "it":          ["IT asset management", "Patch management", "Data backup and recovery", "Remote work setup"],
        "finance":     ["Budget planning", "Vendor management", "Audit procedures", "Tax compliance"],
        "engineering": ["Architecture review board", "Tech debt management", "On-call procedures", "Incident management"],
        "legal":       ["Contract management", "IP policy", "Whistleblower policy", "Third-party risk"],
        "product":     ["Feature prioritisation framework", "User research process", "Beta testing guidelines"],
        "customer_success": ["NPS methodology", "Account expansion playbook", "Churn prediction model"],
        "general":     ["Company intranet", "org chart", "Company values and mission"],
    }

    def run(self, domain: str) -> list[str]:
        return self._RELATED_TOPICS.get(domain, self._RELATED_TOPICS["general"])


# ── Output Model ──────────────────────────────────────────────────────────────

@dataclass
class EnrichmentResult:
    """Structured output from the Tool Enrichment Agent."""
    glossary_expansions: dict[str, str] = field(default_factory=dict)
    document_metadata: list[dict] = field(default_factory=list)
    citations: list[str] = field(default_factory=list)
    compliance_flags: list[dict] = field(default_factory=list)
    related_topics: list[str] = field(default_factory=list)
    tools_invoked: list[str] = field(default_factory=list)
    enrichment_summary: str = ""

    def has_enrichment(self) -> bool:
        return bool(
            self.glossary_expansions
            or self.compliance_flags
            or self.citations
        )

    def format_for_prompt(self) -> str:
        """Format enrichment data for inclusion in the generation prompt."""
        sections: list[str] = []

        if self.glossary_expansions:
            defs = "\n".join(f"  • {k}: {v}" for k, v in self.glossary_expansions.items())
            sections.append(f"Glossary / Term Definitions:\n{defs}")

        if self.document_metadata:
            meta_lines = []
            for m in self.document_metadata:
                meta_lines.append(
                    f"  • [{m['source']}] Author: {m.get('author', 'N/A')}, "
                    f"Updated: {m.get('last_updated', 'N/A')}, "
                    f"Version: {m.get('version', 'N/A')}"
                )
            sections.append("Document Metadata:\n" + "\n".join(meta_lines))

        if self.compliance_flags:
            flags = "\n".join(
                f"  ⚠ [{f['regulation']}]: {f['note']}"
                for f in self.compliance_flags
            )
            sections.append(f"Compliance Flags:\n{flags}")

        if self.related_topics:
            sections.append(
                "Related Topics for Follow-up:\n"
                + "\n".join(f"  • {t}" for t in self.related_topics[:4])
            )

        return "\n\n".join(sections) if sections else "No additional enrichment data."

    def format_citations(self) -> str:
        if not self.citations:
            return ""
        return "References:\n" + "\n".join(f"[{i+1}] {c}" for i, c in enumerate(self.citations))


# ── Agent ─────────────────────────────────────────────────────────────────────

TOOL_SELECTION_PROMPT = """You are a Tool Enrichment Agent in an enterprise RAG pipeline.

Given a user query, domain, and list of available tools, decide which tools to invoke
and return a JSON object.

Available tools:
- "glossary"    — expand acronyms and domain terms found in context
- "metadata"    — retrieve document authorship, version, and update dates
- "citation"    — generate formatted citations for retrieved sources
- "compliance"  — check for regulatory / policy implications
- "related"     — suggest related topics for follow-up

Return ONLY a valid JSON object — no markdown, no prose.

JSON schema:
{
  "tools_to_invoke": ["glossary", "metadata", "citation", "compliance", "related"],
  "reasoning": "<one sentence>"
}"""


class ToolEnrichmentAgent:
    """
    Agent 3: Runs a suite of mock tools to enrich the retrieval context
    with glossary expansions, metadata, citations, and compliance flags.
    """

    def __init__(self) -> None:
        self._llm = ChatCohere(
            cohere_api_key=config.COHERE_API_KEY,
            model=config.COHERE_CHAT_MODEL,
            temperature=0.0,
        )
        self._glossary = GlossaryTool()
        self._metadata = MetadataLookupTool()
        self._citation = CitationFormatterTool()
        self._compliance = ComplianceCheckerTool()
        self._related = RelatedTopicsTool()

    def run(
        self,
        query: str,
        domain: str,
        chunks: list[RetrievedChunk],
        context_text: str,
    ) -> EnrichmentResult:
        """
        Select and invoke relevant tools; return consolidated enrichment.
        """
        tools_to_use = self._select_tools(query, domain)
        result = EnrichmentResult(tools_invoked=tools_to_use)

        full_text = context_text + " " + query

        if "glossary" in tools_to_use:
            result.glossary_expansions = self._glossary.run(full_text)

        if "metadata" in tools_to_use:
            sources = list({c.source for c in chunks})
            result.document_metadata = self._metadata.run(sources)

        if "citation" in tools_to_use:
            result.citations = self._citation.run(chunks)

        if "compliance" in tools_to_use:
            result.compliance_flags = self._compliance.run(full_text)

        if "related" in tools_to_use:
            result.related_topics = self._related.run(domain)

        result.enrichment_summary = (
            f"Invoked {len(tools_to_use)} tool(s): {', '.join(tools_to_use)}. "
            f"Found {len(result.glossary_expansions)} term definitions, "
            f"{len(result.compliance_flags)} compliance flag(s), "
            f"{len(result.citations)} citation(s)."
        )
        return result

    def _select_tools(self, query: str, domain: str) -> list[str]:
        """Ask LLM to decide which tools to invoke."""
        messages = [
            SystemMessage(content=TOOL_SELECTION_PROMPT),
            HumanMessage(content=f"Query: {query}\nDomain: {domain}"),
        ]
        try:
            response = self._llm.invoke(messages)
            raw = response.content.strip()
            raw = re.sub(r"```(?:json)?", "", raw).strip().rstrip("`")
            start, end = raw.find("{"), raw.rfind("}") + 1
            data = json.loads(raw[start:end])
            tools = data.get("tools_to_invoke", [])
            valid = {"glossary", "metadata", "citation", "compliance", "related"}
            return [t for t in tools if t in valid]
        except Exception:
            # Always run core tools as fallback
            return ["glossary", "metadata", "citation", "compliance"]
