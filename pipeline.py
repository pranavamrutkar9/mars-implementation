from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import re
import time
from typing import Any, Callable

from rich import print

from agents import (
    DEFAULT_MODEL_NAME,
    build_critic_chain,
    build_decomposer_chain,
    build_evidence_analyzer_chain,
    build_revision_chain,
    build_writer_chain,
)
from models import (
    CitationValidationResult,
    Contradiction,
    CriticEvaluation,
    DEPTH_CONFIGS,
    ResearchDepth,
    ResearchFinding,
    ResearchReport,
    ResearchState,
    SourceRegistry,
    canonicalize_url,
)
from storage import ResearchHistoryStore
from telemetry import TokenCostTracker, get_logger, track_stage
from tools import (
    scrape_urls_concurrently,
    search_web_structured,
    validate_query,
)

SOURCE_ID_PATTERN = re.compile(r"\bS\d+\b")
URL_PATTERN = re.compile(r"https?://[^\s\)\]>\"'`]+")


def _parse_depth(depth: str | ResearchDepth) -> ResearchDepth:
    """Normalize string or enum depth values into ResearchDepth."""
    if isinstance(depth, ResearchDepth):
        return depth
    normalized = str(depth).strip().lower()
    for member in ResearchDepth:
        if member.value.lower() == normalized:
            return member
    raise ValueError(f"Unsupported research depth '{depth}'. Choose Quick, Standard, or Deep.")


def _format_evidence_for_writer(
    findings: list[ResearchFinding],
    contradictions: list[Contradiction],
    sub_questions: list[str],
) -> str:
    """Format structured findings and contradictions into writer input text."""
    sections: list[str] = ["Sub-Questions Investigated:"]
    sections.extend(f"- {q}" for q in sub_questions)

    sections.append("\nStructured Findings:")
    if findings:
        for idx, finding in enumerate(findings, start=1):
            cites = ", ".join(f"[{sid}]" for sid in finding.supporting_source_ids) or "[No source ID]"
            sections.append(
                f"{idx}. Claim ({finding.confidence} confidence): {finding.claim}\n"
                f"   Evidence: {finding.evidence}\n"
                f"   Supporting Sources: {cites}"
            )
    else:
        sections.append("- Use the verified source excerpts directly.")

    sections.append("\nDetected Contradictions:")
    if contradictions:
        for c in contradictions:
            cites_a = ", ".join(f"[{sid}]" for sid in c.source_ids_a)
            cites_b = ", ".join(f"[{sid}]" for sid in c.source_ids_b)
            sections.append(
                f"- {c.topic_aspect}: {c.claim_a} ({cites_a}) vs. {c.claim_b} ({cites_b}). "
                f"Note: {c.resolution_note}"
            )
    else:
        sections.append("- None detected.")

    return "\n".join(sections)


def validate_report_citations(
    report_markdown: str,
    registry: SourceRegistry,
) -> CitationValidationResult:
    """Validate every inline [S#] citation and URL in the report against the registry."""
    valid_ids = registry.valid_ids()
    valid_urls = registry.valid_canonical_urls()

    found_ids: list[str] = []
    for match in re.findall(r"\[([^\]]+)\]", report_markdown):
        for sid in SOURCE_ID_PATTERN.findall(match):
            if sid not in found_ids:
                found_ids.append(sid)

    invalid_ids = [sid for sid in found_ids if sid not in valid_ids]

    cited_urls: list[str] = []
    unverified_urls: list[str] = []
    for raw_url in URL_PATTERN.findall(report_markdown):
        cleaned = raw_url.rstrip(".,;:!?")
        if cleaned not in cited_urls:
            cited_urls.append(cleaned)
        if canonicalize_url(cleaned) not in valid_urls and cleaned not in unverified_urls:
            unverified_urls.append(cleaned)

    warnings: list[str] = []
    if invalid_ids:
        warnings.append(f"Unknown source IDs cited: {', '.join(invalid_ids)}")
    if unverified_urls:
        warnings.append(f"Unverified URLs not in registry: {', '.join(unverified_urls)}")
    if registry.sources and not found_ids:
        warnings.append("Report contains no inline [S#] citations matching the source registry.")

    is_valid = len(invalid_ids) == 0 and len(unverified_urls) == 0 and (
        bool(found_ids) or not registry.sources
    )
    return CitationValidationResult(
        is_valid=is_valid,
        cited_source_ids=found_ids,
        invalid_source_ids=invalid_ids,
        cited_urls=cited_urls,
        unverified_urls=unverified_urls,
        warnings=warnings,
    )


def _format_critic_feedback(critique: CriticEvaluation) -> str:
    """Render structured CriticEvaluation into actionable revision instructions."""
    lines = [
        f"Score: {critique.score}/10 "
        f"(Accuracy: {critique.factual_accuracy_score}/10, "
        f"Citations: {critique.citation_quality_score}/10, "
        f"Completeness: {critique.completeness_relevance_score}/10)",
        f"Verdict: {critique.one_line_verdict}",
    ]
    if critique.areas_to_improve:
        lines.append("Areas to Improve:")
        lines.extend(f"- {item}" for item in critique.areas_to_improve)
    return "\n".join(lines)


def run_research_pipeline(
    topic: str,
    depth: str | ResearchDepth = ResearchDepth.STANDARD,
    max_sources: int | None = None,
    *,
    save_history: bool = True,
    db_path: str = "research_history.db",
    model: Any | None = None,
    search_fn: Callable[[str, int], list[dict]] = search_web_structured,
    scrape_fn: Callable[[list[str], int], list[dict]] = scrape_urls_concurrently,
    callbacks: list[Any] | None = None,
) -> ResearchReport:
    """Run the end-to-end multi-stage research pipeline and return a structured ResearchReport."""
    pipeline_start = time.perf_counter()
    logger = get_logger()

    validated_topic = validate_query(topic, max_length=300)
    resolved_depth = _parse_depth(depth)
    settings = DEPTH_CONFIGS[resolved_depth]

    effective_max_sources = max_sources if max_sources is not None else settings.max_scrape_urls
    if effective_max_sources < 1 or effective_max_sources > 20:
        raise ValueError("max_sources must be between 1 and 20.")

    tracker = TokenCostTracker(model_name=DEFAULT_MODEL_NAME)
    run_callbacks = [tracker, *(callbacks or [])]
    invoke_config = {"callbacks": run_callbacks}

    state = ResearchState(
        topic=validated_topic,
        depth=resolved_depth,
        max_sources=effective_max_sources,
    )

    decomposer_chain = build_decomposer_chain(model)
    evidence_analyzer_chain = build_evidence_analyzer_chain(model)
    writer_chain = build_writer_chain(model)
    revision_chain = build_revision_chain(model)
    critic_chain = build_critic_chain(model)

    # 1. Query decomposition
    with track_stage("query_decomposition", state.stage_timings, logger):
        if settings.max_sub_questions == 1:
            state.sub_questions = [validated_topic]
        else:
            try:
                decomp = decomposer_chain.invoke(
                    {
                        "topic": validated_topic,
                        "max_sub_questions": settings.max_sub_questions,
                    },
                    config=invoke_config,
                )
                cleaned_qs = [
                    q.strip()
                    for q in getattr(decomp, "sub_questions", [])
                    if isinstance(q, str) and q.strip()
                ]
                state.sub_questions = cleaned_qs[: settings.max_sub_questions] or [validated_topic]
            except Exception as err:
                logger.warning("Query decomposition failed, using original topic: %s", err)
                state.sub_questions = [validated_topic]

    # 2. Independent sub-question search + source registry + deduplication
    with track_stage("web_search_and_registry", state.stage_timings, logger):
        def _search_sub_question(sub_q: str) -> tuple[str, list[dict]]:
            try:
                return sub_q, search_fn(sub_q, settings.max_sources_per_query)
            except Exception as err:
                logger.warning("Search failed for sub-question '%s': %s", sub_q, err)
                return sub_q, []

        if len(state.sub_questions) == 1:
            search_batches = [_search_sub_question(state.sub_questions[0])]
        else:
            with ThreadPoolExecutor(max_workers=min(4, len(state.sub_questions))) as executor:
                search_batches = list(executor.map(_search_sub_question, state.sub_questions))

        for sub_q, items in search_batches:
            for item in items:
                url = (item.get("url") or "").strip()
                if not url:
                    continue
                state.registry.register_source(
                    url=url,
                    title=item.get("title", ""),
                    snippet=item.get("snippet", ""),
                    published_at=item.get("published_at"),
                    retrieved_at=item.get("retrieved_at"),
                    sub_question=sub_q,
                    credibility_score=float(item.get("credibility_score", 0.5)),
                    credibility_tier=item.get("credibility_tier", "medium"),
                    credibility_reasons=item.get("credibility_reasons", []),
                )

    reader_metadata_view = state.registry.format_for_reader()
    logger.info(
        "Registered %d deduplicated sources across %d sub-questions.",
        len(state.registry.sources),
        len(state.sub_questions),
    )

    # 3. Concurrent webpage scraping (preserving metadata) + credibility + evidence synthesis
    with track_stage("concurrent_scraping", state.stage_timings, logger):
        ranked_sources = sorted(
            state.registry.list_sources(),
            key=lambda s: (s.credibility_score, len(s.sub_questions)),
            reverse=True,
        )[: state.max_sources]

        urls_to_scrape = [src.url for src in ranked_sources]
        scraped_results = scrape_fn(urls_to_scrape, min(4, max(1, len(urls_to_scrape))))

        for src, scraped in zip(ranked_sources, scraped_results):
            src.extraction_status = scraped.get("status", "failed")
            src.extraction_error = scraped.get("error")
            if scraped.get("title") and not src.title:
                src.title = scraped["title"]
            if scraped.get("published_at") and not src.published_at:
                src.published_at = scraped["published_at"]
            if scraped.get("content"):
                src.extracted_content = scraped["content"]
            if scraped.get("credibility_score"):
                src.credibility_score = float(scraped["credibility_score"])
                src.credibility_tier = scraped.get("credibility_tier", src.credibility_tier)
                src.credibility_reasons = scraped.get("credibility_reasons", src.credibility_reasons)

    formatted_sources = state.registry.format_for_writer() or reader_metadata_view

    with track_stage("evidence_synthesis_and_contradictions", state.stage_timings, logger):
        valid_ids = state.registry.valid_ids()
        if state.registry.sources:
            try:
                analysis = evidence_analyzer_chain.invoke(
                    {
                        "topic": validated_topic,
                        "sub_questions": "\n".join(f"- {q}" for q in state.sub_questions),
                        "sources": formatted_sources,
                    },
                    config=invoke_config,
                )
                for finding in getattr(analysis, "findings", []):
                    filtered_ids = [sid for sid in finding.supporting_source_ids if sid in valid_ids]
                    if filtered_ids:
                        finding.supporting_source_ids = filtered_ids
                        state.findings.append(finding)

                for contradiction in getattr(analysis, "contradictions", []):
                    ids_a = [sid for sid in contradiction.source_ids_a if sid in valid_ids]
                    ids_b = [sid for sid in contradiction.source_ids_b if sid in valid_ids]
                    if ids_a and ids_b:
                        contradiction.source_ids_a = ids_a
                        contradiction.source_ids_b = ids_b
                        state.contradictions.append(contradiction)
            except Exception as err:
                logger.warning("Structured evidence synthesis failed, falling back to source excerpts: %s", err)

        if not state.findings and state.registry.sources:
            for src in ranked_sources[:3]:
                excerpt = (src.extracted_content or src.snippet)[:300]
                if excerpt:
                    state.findings.append(
                        ResearchFinding(
                            claim=src.title or f"Evidence from {src.domain}",
                            evidence=excerpt,
                            supporting_source_ids=[src.source_id],
                            sub_question=src.sub_questions[0] if src.sub_questions else validated_topic,
                            confidence="Medium",
                        )
                    )

    formatted_evidence = _format_evidence_for_writer(
        state.findings, state.contradictions, state.sub_questions
    )

    # 4. Initial report generation
    with track_stage("writer_generation", state.stage_timings, logger):
        state.report_markdown = writer_chain.invoke(
            {
                "topic": validated_topic,
                "evidence": formatted_evidence,
                "sources": formatted_sources or "No sources retrieved.",
            },
            config=invoke_config,
        )

    # 5. Citation validation + critic feedback loop (max 2 revisions)
    def _evaluate_report(report_text: str) -> tuple[CitationValidationResult, CriticEvaluation]:
        cit_val = validate_report_citations(report_text, state.registry)
        try:
            crit = critic_chain.invoke(
                {
                    "topic": validated_topic,
                    "evidence": formatted_evidence,
                    "sources": formatted_sources or "No sources retrieved.",
                    "report": report_text,
                },
                config=invoke_config,
            )
        except Exception as err:
            logger.warning("Critic evaluation failed: %s", err)
            crit = CriticEvaluation(
                score=7,
                factual_accuracy_score=7,
                citation_quality_score=7 if cit_val.is_valid else 4,
                completeness_relevance_score=7,
                passed=cit_val.is_valid,
                strengths=["Generated structured report from retrieved evidence."],
                areas_to_improve=cit_val.warnings,
                one_line_verdict="Fallback critic evaluation used due to critic error.",
            )
        if not cit_val.is_valid:
            crit.passed = False
            for warning in cit_val.warnings:
                if warning not in crit.areas_to_improve:
                    crit.areas_to_improve.append(warning)
        return cit_val, crit

    with track_stage("critic_and_revisions", state.stage_timings, logger):
        state.citation_validation, state.critique = _evaluate_report(state.report_markdown)
        max_revisions = min(2, settings.max_revisions)

        while (
            (not state.critique.passed or not state.citation_validation.is_valid)
            and state.revision_count < max_revisions
        ):
            state.revision_count += 1
            logger.info(
                "Revision attempt %d/%d triggered (score=%d, citations_valid=%s).",
                state.revision_count,
                max_revisions,
                state.critique.score,
                state.citation_validation.is_valid,
            )
            state.report_markdown = revision_chain.invoke(
                {
                    "topic": validated_topic,
                    "report": state.report_markdown,
                    "critic_feedback": _format_critic_feedback(state.critique),
                    "citation_warnings": "\n".join(state.citation_validation.warnings) or "None",
                    "evidence": formatted_evidence,
                    "sources": formatted_sources or "No sources retrieved.",
                },
                config=invoke_config,
            )
            state.citation_validation, state.critique = _evaluate_report(state.report_markdown)

    total_duration = round(time.perf_counter() - pipeline_start, 3)
    state.usage = tracker.to_metrics()

    report = ResearchReport(
        topic=state.topic,
        depth=state.depth,
        sub_questions=state.sub_questions,
        report_markdown=state.report_markdown,
        sources=state.registry.list_sources(),
        findings=state.findings,
        contradictions=state.contradictions,
        citation_validation=state.citation_validation,
        critique=state.critique,
        revision_count=state.revision_count,
        stage_timings=state.stage_timings,
        total_duration_seconds=total_duration,
        usage=state.usage,
        created_at=state.created_at,
    )

    if save_history:
        store = ResearchHistoryStore(db_path=db_path)
        store.save_session(report)

    logger.info(
        "Research pipeline completed in %.2fs | score=%d/10 | revisions=%d | tokens=%d | cost=$%.6f",
        total_duration,
        report.critique.score,
        report.revision_count,
        report.usage.total_tokens,
        report.usage.estimated_cost_usd,
    )
    return report


if __name__ == "__main__":
    try:
        topic_input = input("Enter a topic to research: ")
        depth_input = input("Research depth (Quick / Standard / Deep) [Standard]: ").strip() or "Standard"
        final_report = run_research_pipeline(topic_input, depth=depth_input)
        print("\n================ FINAL REPORT ================\n")
        print(final_report.report_markdown)
        print(
            f"\n[bold]Critique:[/bold] {final_report.critique.score}/10 — {final_report.critique.one_line_verdict} "
            f"(Revisions: {final_report.revision_count}, Time: {final_report.total_duration_seconds:.2f}s, "
            f"Tokens: {final_report.usage.total_tokens}, Cost: ${final_report.usage.estimated_cost_usd:.6f})"
        )
    except ValueError as err:
        print(f"[red]Invalid input:[/red] {err}")
