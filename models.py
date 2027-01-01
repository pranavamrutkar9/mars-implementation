from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Literal
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from pydantic import BaseModel, Field

TRACKING_QUERY_PARAMS = {
    "utm_source",
    "utm_medium",
    "utm_campaign",
    "utm_term",
    "utm_content",
    "fbclid",
    "gclid",
    "mc_cid",
    "mc_eid",
    "ref",
}


class ResearchDepth(str, Enum):
    """Supported research depth modes."""

    QUICK = "Quick"
    STANDARD = "Standard"
    DEEP = "Deep"


class DepthSettings(BaseModel):
    """Configuration limits per research depth mode."""

    max_sub_questions: int
    max_sources_per_query: int
    max_scrape_urls: int
    max_revisions: int = 2


DEPTH_CONFIGS: dict[ResearchDepth, DepthSettings] = {
    ResearchDepth.QUICK: DepthSettings(
        max_sub_questions=1,
        max_sources_per_query=3,
        max_scrape_urls=2,
        max_revisions=1,
    ),
    ResearchDepth.STANDARD: DepthSettings(
        max_sub_questions=3,
        max_sources_per_query=5,
        max_scrape_urls=4,
        max_revisions=2,
    ),
    ResearchDepth.DEEP: DepthSettings(
        max_sub_questions=5,
        max_sources_per_query=6,
        max_scrape_urls=6,
        max_revisions=2,
    ),
}


def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def canonicalize_url(url: str) -> str:
    """Normalize a URL for reliable deduplication across tracking params and slashes."""
    parsed = urlparse(url.strip())
    scheme = parsed.scheme.lower()
    netloc = parsed.netloc.lower()
    if netloc.endswith(":80") and scheme == "http":
        netloc = netloc[:-3]
    elif netloc.endswith(":443") and scheme == "https":
        netloc = netloc[:-4]

    path = parsed.path or "/"
    if path != "/" and path.endswith("/"):
        path = path.rstrip("/")

    filtered_params = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=True)
        if k.lower() not in TRACKING_QUERY_PARAMS
    ]
    query = urlencode(sorted(filtered_params))
    return urlunparse((scheme, netloc, path, "", query, ""))


def extract_domain(url: str) -> str:
    """Extract normalized domain name without leading www."""
    host = (urlparse(url).hostname or "").lower()
    return host[4:] if host.startswith("www.") else host


class SourceRecord(BaseModel):
    """Metadata and extracted evidence for a single retrieved web source."""

    source_id: str
    url: str
    canonical_url: str
    title: str = ""
    domain: str = ""
    snippet: str = ""
    published_at: str | None = None
    retrieved_at: str = Field(default_factory=utc_now_iso)
    sub_questions: list[str] = Field(default_factory=list)
    credibility_score: float = 0.5
    credibility_tier: Literal["high", "medium", "low"] = "medium"
    credibility_reasons: list[str] = Field(default_factory=list)
    extracted_content: str = ""
    extraction_status: Literal["pending", "scraped", "tavily_fallback", "failed"] = "pending"
    extraction_error: str | None = None


class SourceRegistry(BaseModel):
    """Deduplicated registry of retrieved sources keyed by stable source IDs."""

    sources: dict[str, SourceRecord] = Field(default_factory=dict)
    url_to_id: dict[str, str] = Field(default_factory=dict)
    next_index: int = 1

    def register_source(
        self,
        *,
        url: str,
        title: str = "",
        snippet: str = "",
        published_at: str | None = None,
        retrieved_at: str | None = None,
        sub_question: str | None = None,
        credibility_score: float = 0.5,
        credibility_tier: Literal["high", "medium", "low"] = "medium",
        credibility_reasons: list[str] | None = None,
    ) -> SourceRecord:
        """Register a source or merge new metadata if its canonical URL already exists."""
        canon = canonicalize_url(url)
        existing_id = self.url_to_id.get(canon)
        if existing_id is not None:
            record = self.sources[existing_id]
            if not record.title and title:
                record.title = title
            if len(snippet) > len(record.snippet):
                record.snippet = snippet
            if not record.published_at and published_at:
                record.published_at = published_at
            if sub_question and sub_question not in record.sub_questions:
                record.sub_questions.append(sub_question)
            if credibility_score > record.credibility_score:
                record.credibility_score = credibility_score
                record.credibility_tier = credibility_tier
                if credibility_reasons:
                    record.credibility_reasons = credibility_reasons
            return record

        source_id = f"S{self.next_index}"
        self.next_index += 1
        record = SourceRecord(
            source_id=source_id,
            url=url.strip(),
            canonical_url=canon,
            title=title.strip(),
            domain=extract_domain(url),
            snippet=snippet.strip(),
            published_at=published_at,
            retrieved_at=retrieved_at or utc_now_iso(),
            sub_questions=[sub_question] if sub_question else [],
            credibility_score=credibility_score,
            credibility_tier=credibility_tier,
            credibility_reasons=credibility_reasons or [],
        )
        self.sources[source_id] = record
        self.url_to_id[canon] = source_id
        return record

    def list_sources(self) -> list[SourceRecord]:
        """Return all registered sources in insertion order."""
        return list(self.sources.values())

    def get(self, source_id: str) -> SourceRecord | None:
        """Look up a source record by source_id."""
        return self.sources.get(source_id)

    def valid_ids(self) -> set[str]:
        """Return the set of all registered source IDs."""
        return set(self.sources.keys())

    def valid_canonical_urls(self) -> set[str]:
        """Return the set of all registered canonical URLs."""
        return set(self.url_to_id.keys())

    def format_for_reader(self) -> str:
        """Format registered sources with full metadata for the Reader stage."""
        blocks: list[str] = []
        for src in self.list_sources():
            blocks.append(
                f"Source ID: {src.source_id}\n"
                f"Title: {src.title or 'Untitled'}\n"
                f"URL: {src.url}\n"
                f"Domain: {src.domain}\n"
                f"Published: {src.published_at or 'Unknown'}\n"
                f"Retrieved: {src.retrieved_at}\n"
                f"Credibility: {src.credibility_tier} ({src.credibility_score:.2f})\n"
                f"Snippet: {src.snippet}"
            )
        return "\n----\n".join(blocks)

    def format_for_writer(self) -> str:
        """Format verified registry entries and scraped content for the Writer stage."""
        blocks: list[str] = []
        for src in self.list_sources():
            body = src.extracted_content or src.snippet
            blocks.append(
                f"[{src.source_id}] {src.title or 'Untitled'}\n"
                f"URL: {src.url}\n"
                f"Domain: {src.domain} | Credibility: {src.credibility_tier} ({src.credibility_score:.2f})\n"
                f"Published: {src.published_at or 'Unknown'} | Retrieved: {src.retrieved_at}\n"
                f"Status: {src.extraction_status}\n"
                f"Evidence Excerpt:\n{body}"
            )
        return "\n\n====\n\n".join(blocks)


class QueryDecompositionOutput(BaseModel):
    """Structured output for breaking a complex topic into sub-questions."""

    sub_questions: list[str] = Field(default_factory=list)


class ResearchFinding(BaseModel):
    """A single evidence-backed finding attributed to source IDs."""

    claim: str
    evidence: str
    supporting_source_ids: list[str] = Field(default_factory=list)
    sub_question: str = ""
    confidence: Literal["High", "Medium", "Low"] = "Medium"


class Contradiction(BaseModel):
    """A detected disagreement or discrepancy between two groups of sources."""

    topic_aspect: str
    claim_a: str
    source_ids_a: list[str] = Field(default_factory=list)
    claim_b: str
    source_ids_b: list[str] = Field(default_factory=list)
    resolution_note: str = ""


class EvidenceAnalysisOutput(BaseModel):
    """Structured synthesis of findings and cross-source contradictions."""

    findings: list[ResearchFinding] = Field(default_factory=list)
    contradictions: list[Contradiction] = Field(default_factory=list)


class CitationValidationResult(BaseModel):
    """Validation summary checking inline citations and URLs against the registry."""

    is_valid: bool
    cited_source_ids: list[str] = Field(default_factory=list)
    invalid_source_ids: list[str] = Field(default_factory=list)
    cited_urls: list[str] = Field(default_factory=list)
    unverified_urls: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class CriticEvaluation(BaseModel):
    """Structured multi-criteria evaluation from the Critic Chain."""

    score: int = Field(ge=1, le=10)
    factual_accuracy_score: int = Field(ge=1, le=10)
    citation_quality_score: int = Field(ge=1, le=10)
    completeness_relevance_score: int = Field(ge=1, le=10)
    passed: bool
    strengths: list[str] = Field(default_factory=list)
    areas_to_improve: list[str] = Field(default_factory=list)
    one_line_verdict: str = ""


class StageTiming(BaseModel):
    """Execution time recorded for a pipeline stage."""

    stage: str
    duration_seconds: float


class UsageMetrics(BaseModel):
    """Aggregated token usage and estimated USD cost across LLM calls."""

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    llm_calls: int = 0


class ResearchState(BaseModel):
    """Mutable structured state shared across all research pipeline stages."""

    topic: str
    depth: ResearchDepth = ResearchDepth.STANDARD
    max_sources: int = 4
    sub_questions: list[str] = Field(default_factory=list)
    registry: SourceRegistry = Field(default_factory=SourceRegistry)
    findings: list[ResearchFinding] = Field(default_factory=list)
    contradictions: list[Contradiction] = Field(default_factory=list)
    report_markdown: str = ""
    citation_validation: CitationValidationResult | None = None
    critique: CriticEvaluation | None = None
    revision_count: int = 0
    stage_timings: list[StageTiming] = Field(default_factory=list)
    usage: UsageMetrics = Field(default_factory=UsageMetrics)
    created_at: str = Field(default_factory=utc_now_iso)


class ResearchReport(BaseModel):
    """Structured final output returned by the research pipeline."""

    session_id: int | None = None
    topic: str
    depth: ResearchDepth
    sub_questions: list[str] = Field(default_factory=list)
    report_markdown: str
    sources: list[SourceRecord] = Field(default_factory=list)
    findings: list[ResearchFinding] = Field(default_factory=list)
    contradictions: list[Contradiction] = Field(default_factory=list)
    citation_validation: CitationValidationResult
    critique: CriticEvaluation
    revision_count: int = 0
    stage_timings: list[StageTiming] = Field(default_factory=list)
    total_duration_seconds: float = 0.0
    usage: UsageMetrics = Field(default_factory=UsageMetrics)
    created_at: str = Field(default_factory=utc_now_iso)
