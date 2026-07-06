from __future__ import annotations

import re
from typing import Dict, Iterable, List

from app.models.document import Document
from app.models.question import Question


class AnswerKeyParser:
    """Parse simple NEET-style answer keys from the same PDF.

    The parser is intentionally optional: if no answer-key page is found, the
    detector still works from question text alone.  When a key exists, it is
    used only as a precision signal to avoid treating obviously wrong MCQ
    distractors as solving clues.
    """

    QUESTION_ANSWER_RE = re.compile(r"Q\s*(\d{1,3})\s*\(?\s*([0-9](?:\s*,\s*[0-9])*)\s*\)?", re.IGNORECASE)

    @classmethod
    def parse_document(cls, document: Document) -> Dict[int, List[str]]:
        answers: Dict[int, List[str]] = {}
        for page in document.pages:
            text = page.text or ""
            if "answer key" not in text.lower():
                continue
            for question_number, labels in cls.QUESTION_ANSWER_RE.findall(text):
                parsed = [label.strip() for label in labels.split(",") if label.strip()]
                if parsed:
                    answers[int(question_number)] = parsed
        return answers

    @classmethod
    def attach_to_questions(cls, questions: Iterable[Question], answer_key: Dict[int, List[str]]) -> None:
        for question in questions:
            labels = answer_key.get(int(question.question_number), [])
            if labels:
                question.metadata["correct_options"] = labels
                question.metadata["answer_key_available"] = True
                question.metadata["answer_key_multiple_options"] = len(labels) > 1
            else:
                question.metadata.setdefault("correct_options", [])
                question.metadata["answer_key_available"] = False
                question.metadata["answer_key_multiple_options"] = False
