from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from app.reports.brief import as_dict, brief_match_row


class PDFReportGenerator:
    """Generates a brief faculty-review PDF report using ReportLab."""

    def generate(self, matches: Sequence[Any], output_path: str | Path, summary: dict | None = None) -> Path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            from reportlab.lib import colors
            from reportlab.lib.pagesizes import A4
            from reportlab.lib.styles import getSampleStyleSheet
            from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
        except Exception as exc:
            raise RuntimeError("PDF report generation requires reportlab. Install reportlab to enable PDF reports.") from exc

        styles = getSampleStyleSheet()
        doc = SimpleDocTemplate(str(output_path), pagesize=A4, rightMargin=28, leftMargin=28, topMargin=28, bottomMargin=28)
        story = []

        title = "Intra-PDF Question Dependency Report" if summary and summary.get("mode") == "intra_pdf" else "Question Leak Detection Report"
        story.append(Paragraph(title, styles["Title"]))
        story.append(Spacer(1, 10))

        if summary:
            keep_keys = [
                "pdf",
                "total_questions_checked",
                "questions_with_possible_dependency",
                "total_internal_matches",
                "precision_mode",
                "llm_review_enabled",
                "llm_confirmed_pairs",
                "llm_confidence_threshold",
            ]
            for key in keep_keys:
                if key in summary:
                    story.append(Paragraph(f"<b>{key.replace('_', ' ').title()}:</b> {self._escape(str(summary[key]))}", styles["Normal"]))
            story.append(Spacer(1, 12))

        rows = [[
            Paragraph("<b>#</b>", styles["BodyText"]),
            Paragraph("<b>Question Pair</b>", styles["BodyText"]),
            Paragraph("<b>Matched Location</b>", styles["BodyText"]),
            Paragraph("<b>Matched Part</b>", styles["BodyText"]),
            Paragraph("<b>Score</b>", styles["BodyText"]),
            Paragraph("<b>Verification</b>", styles["BodyText"]),
        ]]

        for idx, match in enumerate(matches, start=1):
            row = brief_match_row(match)
            pair = f"Q{row.get('source_question_number', '')} ↔ Q{row.get('target_question_number', '')}"
            verification = row.get("verification") or ""
            if row.get("llm_fallback_used"):
                verification = f"{verification} / fallback"
            rows.append([
                str(idx),
                Paragraph(self._escape(pair), styles["BodyText"]),
                Paragraph(self._escape(row.get("matched_location", "")), styles["BodyText"]),
                Paragraph(self._escape(row.get("matched_part", "")), styles["BodyText"]),
                f"{float(row.get('final_score') or row.get('score') or 0.0):.4f}",
                Paragraph(self._escape(verification), styles["BodyText"]),
            ])

        if len(rows) == 1:
            story.append(Paragraph("No high-probability question dependency found.", styles["BodyText"]))
        else:
            table = Table(rows, repeatRows=1, colWidths=[24, 64, 125, 210, 45, 95])
            table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ]))
            story.append(table)

        doc.build(story)
        return output_path

    @staticmethod
    def _to_dict(item: Any) -> dict:
        return as_dict(item)

    @staticmethod
    def _escape(text: str) -> str:
        return (text or "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")[:700]
