from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Sequence

from app.reports.brief import brief_match_row


class JSONReportGenerator:
    """Writes brief detection results as JSON."""

    def generate(self, matches: Sequence[Any], output_path: str | Path, summary: dict | None = None) -> Path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if summary and summary.get("mode") == "intra_pdf":
            match_rows = [brief_match_row(match) for match in matches]
        else:
            match_rows = [self._to_dict(match) for match in matches]

        payload = {
            "summary": summary or {},
            "matches": match_rows,
        }

        with open(output_path, "w", encoding="utf-8") as file:
            json.dump(payload, file, ensure_ascii=False, indent=2)

        return output_path

    @staticmethod
    def _to_dict(item: Any) -> dict:
        if hasattr(item, "to_dict"):
            return item.to_dict()
        if is_dataclass(item):
            return asdict(item)
        return dict(item)
