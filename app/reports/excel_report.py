from __future__ import annotations

from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from app.reports.brief import brief_match_row


class ExcelReportGenerator:
    """Generates a brief Excel report for faculty review."""

    BRIEF_COLUMNS = [
        "source_question_number",
        "target_question_number",
        "matched_location",
        "source_matched_location",
        "target_matched_location",
        "hint_question_number",
        "helped_question_number",
        "matched_part",
        "final_score",
        "clue_type",
        "verification",
        "llm_checked",
        "llm_confidence",
        "llm_fallback_used",
    ]

    BASE_COLUMNS = [
        "new_question_number",
        "matched_question_number",
        "similarity",
        "status",
        "new_text",
        "matched_text",
    ]

    def generate(self, matches: Sequence[Any], output_path: str | Path, summary: dict | None = None) -> Path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if summary and summary.get("mode") == "intra_pdf":
            rows = [brief_match_row(match) for match in matches]
            df = pd.DataFrame(rows)
            if df.empty:
                df = pd.DataFrame(columns=self.BRIEF_COLUMNS)
            else:
                ordered = [column for column in self.BRIEF_COLUMNS if column in df.columns]
                extra = [column for column in df.columns if column not in ordered]
                df = df[ordered + extra]
        else:
            rows = [self._to_dict(match) for match in matches]
            df = pd.DataFrame(rows)
            if df.empty:
                df = pd.DataFrame(columns=self.BASE_COLUMNS)

        with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
            summary_df = pd.DataFrame([summary or {}])
            summary_df.to_excel(writer, index=False, sheet_name="Summary")
            df.to_excel(writer, index=False, sheet_name="Matches")

            for sheet_name in writer.sheets:
                worksheet = writer.sheets[sheet_name]
                worksheet.freeze_panes = "A2"
                for column_cells in worksheet.columns:
                    max_length = max(len(str(cell.value or "")) for cell in column_cells)
                    worksheet.column_dimensions[column_cells[0].column_letter].width = min(max(max_length + 2, 12), 80)

        return output_path

    @staticmethod
    def _to_dict(item: Any) -> dict:
        if hasattr(item, "to_dict"):
            return item.to_dict()
        if is_dataclass(item):
            return asdict(item)
        return dict(item)
