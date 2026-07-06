from dataclasses import dataclass, field
from typing import List

from app.models.page import Page
from app.models.question import Question


@dataclass
class Document:

    filename: str

    pages: List[Page] = field(default_factory=list)

    questions: List[Question] = field(default_factory=list)