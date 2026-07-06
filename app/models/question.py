from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class Question:
    question_number: int
    page_number: int

    stem: str = ""
    body: str = ""

    options: Dict[str, str] = field(default_factory=dict)

    raw_text: str = ""

    metadata: Dict[str, Any] = field(default_factory=dict)

    embedding: Any = None

    candidates: List[Any] = field(default_factory=list)

    leak_matches: List[Any] = field(default_factory=list)

    confidence: float = 0.0

    def full_text(self) -> str:
        text = self.stem

        if self.body:
            text += "\n" + self.body

        return text