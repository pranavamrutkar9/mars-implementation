from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda

from exporters import export_docx, export_markdown, export_pdf
from models import (
    Contradiction,
    CriticEvaluation,
    EvidenceAnalysisOutput,
    QueryDecompositionOutput,
    ResearchDepth,
    ResearchFinding,
    SourceRegistry,
)
import pipeline
from storage import ResearchHistoryStore


class ScriptedModel(BaseChatModel):
    """BaseChatModel stub returning scripted outputs and token metadata across stages."""

    writer_outputs: list[str]
    critic_outputs: list[CriticEvaluation]
    writer_idx: int = 0
    critic_idx: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted-mock"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        idx = min(self.writer_idx, len(self.writer_outputs) - 1)
        self.writer_idx += 1
        msg = AIMessage(
            content=self.writer_outputs[idx],
            usage_metadata={"input_tokens": 120, "output_tokens": 80, "total_tokens": 200},
        )
        return ChatResult(generations=[ChatGeneration(message=msg)])

    def with_structured_output(self, schema: Any, **kwargs: Any):
        if schema is QueryDecompositionOutput:
            return RunnableLambda(
                lambda _: QueryDecompositionOutput(
                    sub_questions=["Sensex recent level", "Sensex key market drivers"]
                )
            )
        if schema is EvidenceAnalysisOutput:
            return RunnableLambda(
                lambda _: EvidenceAnalysisOutput(
                    findings=[
                        ResearchFinding(
                            claim="Sensex traded near 80,000",
                            evidence="Closed at 80,100 on Dec 12.",
                            supporting_source_ids=["S1"],
                            sub_question="Sensex recent level",
                            confidence="High",
                        )
                    ],
                    contradictions=[
                        Contradiction(
                            topic_aspect="Near-term outlook",
                            claim_a="Bullish inflows expected",
                            source_ids_a=["S1"],
                            claim_b="FII outflows remain a drag",
                            source_ids_b=["S2"],
                            resolution_note="Depends on global rate cues.",
                        )
                    ],
                )
            )
        if schema is CriticEvaluation:
            def _critic(_):
                idx = min(self.critic_idx, len(self.critic_outputs) - 1)
                self.critic_idx += 1
                return self.critic_outputs[idx]

            return RunnableLambda(_critic)
        raise ValueError(f"Unexpected schema: {schema}")


def _fake_search(query: str, max_results: int) -> list[dict]:
    return [
        {
            "url": "https://www.reuters.com/markets/sensex-update/?utm_source=rss",
            "title": "Sensex Update",
            "domain": "reuters.com",
            "snippet": "Sensex rose on banking gains.",
            "published_at": "2026-12-12T09:00:00Z",
            "retrieved_at": "2026-12-14T06:00:00Z",
            "credibility_score": 0.9,
            "credibility_tier": "high",
            "credibility_reasons": ["authoritative/institutional domain"],
        },
        {
            "url": "https://www.reuters.com/markets/sensex-update",
            "title": "Sensex Update",
            "domain": "reuters.com",
            "snippet": "Sensex rose on banking gains — detailed.",
            "published_at": "2026-12-12T09:00:00Z",
            "retrieved_at": "2026-12-14T06:00:00Z",
            "credibility_score": 0.9,
            "credibility_tier": "high",
            "credibility_reasons": ["authoritative/institutional domain"],
        },
        {
            "url": "https://www.bbc.com/news/business-india-123",
            "title": "India Markets Overview",
            "domain": "bbc.com",
            "snippet": "Foreign flows mixed this week.",
            "published_at": "2026-12-11T15:00:00Z",
            "retrieved_at": "2026-12-14T06:00:00Z",
            "credibility_score": 0.85,
            "credibility_tier": "high",
            "credibility_reasons": ["authoritative/institutional domain"],
        },
    ][:max_results]


def _fake_scrape(urls: list[str], max_workers: int) -> list[dict]:
    return [
        {
            "url": u,
            "final_url": u,
            "title": "Scraped Title",
            "domain": "reuters.com",
            "published_at": "2026-12-12T09:00:00Z",
            "retrieved_at": "2026-12-14T06:01:00Z",
            "content": "Full scraped article evidence about Sensex.",
            "status": "scraped",
            "error": None,
            "credibility_score": 0.9,
            "credibility_tier": "high",
            "credibility_reasons": ["authoritative/institutional domain"],
        }
        for u in urls
    ]


def test_source_registry_deduplication_and_citation_validation():
    registry = SourceRegistry()
    s1 = registry.register_source(url="https://example.com/a/?utm_source=x", title="A")
    s1_dup = registry.register_source(url="https://example.com/a", title="A", snippet="Longer snippet")
    assert s1.source_id == s1_dup.source_id == "S1"
    assert len(registry.sources) == 1

    good = pipeline.validate_report_citations(
        "Claim supported [S1]. Source: https://example.com/a",
        registry,
    )
    assert good.is_valid is True

    bad = pipeline.validate_report_citations(
        "Hallucinated [S9] and https://fake-url.example/x",
        registry,
    )
    assert bad.is_valid is False
    assert bad.invalid_source_ids == ["S9"]
    assert bad.unverified_urls == ["https://fake-url.example/x"]


def test_e2e_pipeline_revision_loop_history_and_exports(tmp_path):
    db_file = tmp_path / "history.db"

    bad_critic = CriticEvaluation(
        score=5,
        factual_accuracy_score=6,
        citation_quality_score=4,
        completeness_relevance_score=6,
        passed=False,
        strengths=["Clear headings"],
        areas_to_improve=["Remove invalid citation [S99]"],
        one_line_verdict="Needs citation fix.",
    )
    good_critic = CriticEvaluation(
        score=9,
        factual_accuracy_score=9,
        citation_quality_score=9,
        completeness_relevance_score=9,
        passed=True,
        strengths=["Accurate and cited"],
        areas_to_improve=[],
        one_line_verdict="High quality report.",
    )

    model = ScriptedModel(
        writer_outputs=[
            "## Executive Summary\nDraft with bad cite [S99] — unicode dash.",
            "## Executive Summary\nVerified report [S1] and [S2] — https://www.reuters.com/markets/sensex-update/?utm_source=rss",
        ],
        critic_outputs=[bad_critic, good_critic],
    )

    report = pipeline.run_research_pipeline(
        "Current state of Sensex in India",
        depth=ResearchDepth.STANDARD,
        max_sources=2,
        save_history=True,
        db_path=str(db_file),
        model=model,
        search_fn=_fake_search,
        scrape_fn=_fake_scrape,
    )

    assert report.depth == ResearchDepth.STANDARD
    assert len(report.sub_questions) == 2
    assert len(report.sources) == 2
    assert report.sources[0].source_id == "S1"
    assert len(report.findings) == 1
    assert len(report.contradictions) == 1
    assert report.revision_count == 1
    assert report.critique.passed is True
    assert report.citation_validation.is_valid is True
    assert report.total_duration_seconds >= 0.0
    assert report.usage.total_tokens > 0
    assert len(report.stage_timings) >= 4
    assert report.session_id is not None

    store = ResearchHistoryStore(db_file)
    sessions = store.list_sessions()
    assert len(sessions) == 1
    loaded = store.get_session(report.session_id)
    assert loaded is not None
    assert loaded.topic == report.topic
    assert store.delete_session(report.session_id) is True

    md = export_markdown(report)
    pdf_bytes = export_pdf(report)
    docx_bytes = export_docx(report)
    assert "## Executive Summary" in md
    assert pdf_bytes.startswith(b"%PDF")
    assert len(docx_bytes) > 500


def test_pipeline_caps_revisions_at_two(tmp_path):
    always_fail = CriticEvaluation(
        score=4,
        factual_accuracy_score=4,
        citation_quality_score=4,
        completeness_relevance_score=4,
        passed=False,
        strengths=[],
        areas_to_improve=["Still needs work"],
        one_line_verdict="Failed.",
    )
    model = ScriptedModel(
        writer_outputs=["Draft [S1]", "Rev 1 [S1]", "Rev 2 [S1]"],
        critic_outputs=[always_fail, always_fail, always_fail],
    )
    report = pipeline.run_research_pipeline(
        "Sensex outlook",
        depth=ResearchDepth.DEEP,
        max_sources=2,
        save_history=False,
        model=model,
        search_fn=_fake_search,
        scrape_fn=_fake_scrape,
    )
    assert report.revision_count == 2
    assert report.critique.passed is False
