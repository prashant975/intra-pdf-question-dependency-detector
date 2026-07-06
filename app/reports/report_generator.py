from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Sequence

from app.reports.excel_report import ExcelReportGenerator
from app.reports.json_report import JSONReportGenerator
from app.reports.pdf_report import PDFReportGenerator


class ReportGenerator:
    """Convenience facade for Excel, PDF, and JSON reports."""

    def __init__(self):
        self.excel = ExcelReportGenerator()
        self.pdf = PDFReportGenerator()
        self.json = JSONReportGenerator()

    def generate_all(self, matches: Sequence[Any], output_dir: str | Path, summary: dict | None = None, prefix: str = "leak_report") -> Dict[str, Path]:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        paths = {
            "excel": self.excel.generate(matches, output_dir / f"{prefix}.xlsx", summary=summary),
            "json": self.json.generate(matches, output_dir / f"{prefix}.json", summary=summary),
        }

        try:
            paths["pdf"] = self.pdf.generate(matches, output_dir / f"{prefix}.pdf", summary=summary)
        except RuntimeError:
            # Keep the pipeline usable even if reportlab is absent.
            pass

        return paths
