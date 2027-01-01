from __future__ import annotations

from io import BytesIO
import re

from docx import Document
from fpdf import FPDF

from models import ResearchReport

_UNICODE_REPLACEMENTS = {
    "\u2014": "--",
    "\u2013": "-",
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2022": "-",
    "\u2026": "...",
    "\u00a0": " ",
    "\u20b9": "INR ",
    "\u20ac": "EUR ",
    "\u00a3": "GBP ",
}


def _latin1_safe(text: str) -> str:
    """Normalize common Unicode punctuation so core PDF fonts never fail."""
    cleaned = text
    for src, dst in _UNICODE_REPLACEMENTS.items():
        cleaned = cleaned.replace(src, dst)
    return cleaned.encode("latin-1", errors="replace").decode("latin-1")


def _strip_markdown_inline(text: str) -> str:
    """Remove simple Markdown emphasis/link syntax for plain PDF/DOCX lines."""
    text = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r"\1 (\2)", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    return text


def export_markdown(report: ResearchReport) -> str:
    """Render a ResearchReport with metadata header as a Markdown document."""
    header = (
        f"# Research Report: {report.topic}\n\n"
        f"- **Depth:** {report.depth.value}\n"
        f"- **Generated (UTC):** {report.created_at}\n"
        f"- **Critic Score:** {report.critique.score}/10 "
        f"(Accuracy: {report.critique.factual_accuracy_score}/10, "
        f"Citations: {report.critique.citation_quality_score}/10, "
        f"Completeness: {report.critique.completeness_relevance_score}/10)\n"
        f"- **Duration:** {report.total_duration_seconds:.2f}s | "
        f"**Tokens:** {report.usage.total_tokens} | "
        f"**Est. Cost:** ${report.usage.estimated_cost_usd:.6f}\n\n"
        f"---\n\n"
    )
    return header + report.report_markdown.strip() + "\n"


def export_pdf(report: ResearchReport) -> bytes:
    """Export a ResearchReport to PDF bytes using fpdf2."""
    pdf = FPDF()
    pdf.set_margins(15, 15, 15)
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    def _write_block(text: str, line_height: float) -> None:
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(pdf.epw, line_height, text, wrapmode="CHAR")

    pdf.set_font("Helvetica", "B", 16)
    _write_block(_latin1_safe(f"Research Report: {report.topic}"), 8)
    pdf.ln(2)

    pdf.set_font("Helvetica", size=10)
    meta = (
        f"Depth: {report.depth.value} | Critic Score: {report.critique.score}/10 | "
        f"Duration: {report.total_duration_seconds:.2f}s | Tokens: {report.usage.total_tokens}"
    )
    _write_block(_latin1_safe(meta), 6)
    pdf.ln(4)

    for raw_line in report.report_markdown.splitlines():
        line = raw_line.strip()
        if not line:
            pdf.ln(3)
            continue

        plain = _latin1_safe(_strip_markdown_inline(line))
        if line.startswith("### "):
            pdf.set_font("Helvetica", "B", 12)
            _write_block(plain[4:], 7)
            pdf.set_font("Helvetica", size=11)
        elif line.startswith("## "):
            pdf.ln(2)
            pdf.set_font("Helvetica", "B", 13)
            _write_block(plain[3:], 7)
            pdf.set_font("Helvetica", size=11)
        elif line.startswith("# "):
            pdf.ln(2)
            pdf.set_font("Helvetica", "B", 15)
            _write_block(plain[2:], 8)
            pdf.set_font("Helvetica", size=11)
        elif line.startswith(("- ", "* ")):
            pdf.set_font("Helvetica", size=11)
            _write_block(f"  - {plain[2:]}", 6)
        else:
            pdf.set_font("Helvetica", size=11)
            _write_block(plain, 6)

    raw_output = pdf.output()
    return bytes(raw_output)


def export_docx(report: ResearchReport) -> bytes:
    """Export a ResearchReport to DOCX bytes using python-docx."""
    doc = Document()
    doc.add_heading(f"Research Report: {report.topic}", level=0)

    meta_para = doc.add_paragraph()
    meta_para.add_run(
        f"Depth: {report.depth.value} | "
        f"Generated: {report.created_at} | "
        f"Critic Score: {report.critique.score}/10 | "
        f"Duration: {report.total_duration_seconds:.2f}s | "
        f"Tokens: {report.usage.total_tokens} | "
        f"Est. Cost: ${report.usage.estimated_cost_usd:.6f}"
    )

    for raw_line in report.report_markdown.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        plain = _strip_markdown_inline(line)
        if line.startswith("### "):
            doc.add_heading(plain[4:], level=3)
        elif line.startswith("## "):
            doc.add_heading(plain[3:], level=2)
        elif line.startswith("# "):
            doc.add_heading(plain[2:], level=1)
        elif line.startswith(("- ", "* ")):
            doc.add_paragraph(plain[2:], style="List Bullet")
        else:
            doc.add_paragraph(plain)

    buffer = BytesIO()
    doc.save(buffer)
    return buffer.getvalue()
