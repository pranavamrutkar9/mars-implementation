from __future__ import annotations

import re

import streamlit as st

from exporters import export_docx, export_markdown, export_pdf
from models import DEPTH_CONFIGS, ResearchDepth, ResearchReport
from pipeline import run_research_pipeline
from storage import ResearchHistoryStore

DB_PATH = "research_history.db"

st.set_page_config(
    page_title="Multi-Agent Research System",
    page_icon="🔎",
    layout="wide",
)


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", text.strip().lower()).strip("_")
    return slug[:50] or "research_report"


def _render_report_view(report: ResearchReport, store: ResearchHistoryStore) -> None:
    file_stem = _slugify(report.topic)

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Depth", report.depth.value)
    col2.metric("Critic Score", f"{report.critique.score}/10")
    col3.metric("Revisions", report.revision_count)
    col4.metric("Duration", f"{report.total_duration_seconds:.2f}s")
    col5.metric("Est. Cost", f"${report.usage.estimated_cost_usd:.5f}")

    tab_report, tab_sources, tab_critique = st.tabs(
        ["Report & Export", "Sources & Evidence", "Critique & Telemetry"]
    )

    with tab_report:
        dl1, dl2, dl3 = st.columns(3)
        with dl1:
            st.download_button(
                "Download Markdown (.md)",
                data=export_markdown(report),
                file_name=f"{file_stem}.md",
                mime="text/markdown",
                use_container_width=True,
            )
        with dl2:
            st.download_button(
                "Download PDF (.pdf)",
                data=export_pdf(report),
                file_name=f"{file_stem}.pdf",
                mime="application/pdf",
                use_container_width=True,
            )
        with dl3:
            st.download_button(
                "Download Word (.docx)",
                data=export_docx(report),
                file_name=f"{file_stem}.docx",
                mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                use_container_width=True,
            )

        st.markdown("---")
        st.markdown(report.report_markdown)

    with tab_sources:
        st.subheader("Decomposed Sub-Questions")
        for idx, q in enumerate(report.sub_questions, start=1):
            st.markdown(f"{idx}. {q}")

        st.subheader(f"Source Registry ({len(report.sources)} deduplicated sources)")
        if report.sources:
            source_rows = [
                {
                    "ID": s.source_id,
                    "Title": s.title or "Untitled",
                    "Domain": s.domain,
                    "Credibility": f"{s.credibility_tier} ({s.credibility_score:.2f})",
                    "Published": s.published_at or "Unknown",
                    "Retrieved": s.retrieved_at,
                    "Status": s.extraction_status,
                    "URL": s.url,
                }
                for s in report.sources
            ]
            st.dataframe(source_rows, use_container_width=True, hide_index=True)
        else:
            st.info("No sources recorded.")

        st.subheader("Structured Findings")
        for f in report.findings:
            cites = ", ".join(f"[{sid}]" for sid in f.supporting_source_ids)
            st.markdown(f"- **{f.claim}** ({f.confidence} confidence) {cites}\n  - {f.evidence}")

        st.subheader("Detected Contradictions")
        if report.contradictions:
            for c in report.contradictions:
                st.warning(
                    f"**{c.topic_aspect}**: {c.claim_a} ({', '.join(c.source_ids_a)}) "
                    f"vs. {c.claim_b} ({', '.join(c.source_ids_b)}). {c.resolution_note}"
                )
        else:
            st.success("No cross-source contradictions detected.")

    with tab_critique:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Overall Score", f"{report.critique.score}/10")
        c2.metric("Factual Accuracy", f"{report.critique.factual_accuracy_score}/10")
        c3.metric("Citation Quality", f"{report.critique.citation_quality_score}/10")
        c4.metric("Completeness", f"{report.critique.completeness_relevance_score}/10")

        st.info(f"**Verdict:** {report.critique.one_line_verdict}")

        if report.critique.strengths:
            st.markdown("**Strengths:**")
            for item in report.critique.strengths:
                st.markdown(f"- {item}")

        if report.critique.areas_to_improve:
            st.markdown("**Areas to Improve:**")
            for item in report.critique.areas_to_improve:
                st.markdown(f"- {item}")

        st.subheader("Citation Validation")
        cit = report.citation_validation
        if cit.is_valid:
            st.success(f"All cited IDs ({', '.join(cit.cited_source_ids) or 'none'}) verified against registry.")
        else:
            st.error("Citation validation warnings: " + "; ".join(cit.warnings))

        st.subheader("Pipeline Stage Timings & Token Usage")
        if report.stage_timings:
            st.dataframe(
                [{"Stage": t.stage, "Duration (s)": t.duration_seconds} for t in report.stage_timings],
                use_container_width=True,
                hide_index=True,
            )
        st.json(report.usage.model_dump())


def main() -> None:
    store = ResearchHistoryStore(DB_PATH)
    st.title("Multi-Agent Research System")
    st.caption("Query decomposition, concurrent scraping, credibility scoring, citation verification, and critic refinement.")

    with st.sidebar:
        st.header("Research Settings")
        depth_label = st.selectbox(
            "Research Depth",
            options=[d.value for d in ResearchDepth],
            index=1,
        )
        selected_depth = ResearchDepth(depth_label)
        default_sources = DEPTH_CONFIGS[selected_depth].max_scrape_urls
        max_sources = st.slider(
            "Max Sources to Scrape",
            min_value=1,
            max_value=12,
            value=default_sources,
        )

        st.divider()
        st.header("Research History")
        sessions = store.list_sessions(limit=25)
        if not sessions:
            st.caption("No saved sessions yet.")
        else:
            for sess in sessions:
                label = f"#{sess['id']} [{sess['depth']}] {sess['topic'][:35]}"
                row_col1, row_col2 = st.columns([4, 1])
                if row_col1.button(label, key=f"load_{sess['id']}", use_container_width=True):
                    loaded = store.get_session(sess["id"])
                    if loaded is not None:
                        st.session_state["current_report"] = loaded
                if row_col2.button("X", key=f"del_{sess['id']}"):
                    store.delete_session(sess["id"])
                    current = st.session_state.get("current_report")
                    if current is not None and current.session_id == sess["id"]:
                        st.session_state.pop("current_report", None)
                    st.rerun()

    with st.form("research_form", clear_on_submit=False):
        topic = st.text_input(
            "Research Topic",
            placeholder="e.g., Current state of Sensex and Nifty in India",
        )
        submitted = st.form_submit_button("Run Research", type="primary")

    if submitted:
        try:
            with st.spinner(f"Running {selected_depth.value} research pipeline..."):
                report = run_research_pipeline(
                    topic=topic,
                    depth=selected_depth,
                    max_sources=max_sources,
                    db_path=DB_PATH,
                )
            st.session_state["current_report"] = report
            st.rerun()
        except ValueError as err:
            st.error(f"Invalid input: {err}")
        except Exception as err:
            st.error(f"Pipeline execution failed: {err}")

    active_report: ResearchReport | None = st.session_state.get("current_report")
    if active_report is not None:
        _render_report_view(active_report, store)


if __name__ == "__main__":
    main()
