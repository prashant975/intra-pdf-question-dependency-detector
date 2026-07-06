from __future__ import annotations

import re
import unicodedata
from typing import Dict

from app.models.document import Document
from app.models.question import Question


class QuestionCleaner:
    QUESTION_PREFIX_PATTERN = re.compile(r"^\s*(?:Q|Question)\s*\d{1,4}\s*(?:[|:.)\]-]?\s*)", re.IGNORECASE)

    """
    Normalises parsed question text for downstream embedding/search.

    Responsibilities
    ----------------
    - Unicode and whitespace normalisation.
    - Conservative removal of repeated paper headers/footers.
    - Create clean text suitable for embeddings.

    This class intentionally DOES NOT:
    - Parse question starts.
    - Extract options.
    - Generate embeddings.
    """

    DEFAULT_DROP_LINE_PATTERNS = [
        r"^\s*NEET\s*$",
        r"^\s*JEE\s*(Main|Advanced)?\s*$",
        r"^\s*Page\s*\d+\s*(of\s*\d+)?\s*$",
        r"^\s*\d+\s*$",
        r"^\s*(Physics|Chemistry|Biology|Botany|Zoology|Mathematics)\s*$",
        r"^\s*Question\s*Paper\s*$",
        r"^\s*Answer\s*Key\s*$",
        r"^\s*Master\s+NCERT.*$",
        r"^\s*Download\s+.*APP\s*$",
    ]

    def __init__(self, drop_line_patterns: list[str] | None = None):
        patterns = drop_line_patterns or self.DEFAULT_DROP_LINE_PATTERNS
        self.drop_line_regexes = [re.compile(pattern, re.IGNORECASE) for pattern in patterns]

    def clean(self, text: str) -> str:
        """Clean a text string without needing a Question object."""

        if text is None:
            return ""

        text = unicodedata.normalize("NFKC", text)
        text = self.QUESTION_PREFIX_PATTERN.sub("", text, count=1)
        text = text.replace("\u00a0", " ")
        text = text.replace("\u200b", "")
        text = text.replace("\ufeff", "")

        # Standardise common dashes/minus signs while preserving meaning.
        text = text.replace("−", "-")
        text = text.replace("–", "-")
        text = text.replace("—", "-")

        # Make line handling predictable.
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        text = re.sub(r"[\t ]+", " ", text)
        text = re.sub(r" *\n *", "\n", text)

        lines = []
        for line in text.split("\n"):
            line = line.strip()
            if not line:
                continue
            if self._drop_line(line):
                continue
            lines.append(line)

        text = "\n".join(lines)
        text = self._join_soft_line_breaks(text)
        text = re.sub(r"[ ]{2,}", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)

        return text.strip()

    def clean_question(self, question: Question, include_options: bool = True) -> Question:
        """Clean one Question object and store clean text in metadata."""

        base_text = question.metadata.get("text_without_options") or question.full_text() or question.raw_text
        clean_text = self.clean(base_text)

        clean_options: Dict[str, str] = {
            str(label): self.clean(value)
            for label, value in question.options.items()
        }

        question.stem, question.body = self._split_stem_body(clean_text)
        question.options = clean_options
        question.metadata["clean_text"] = self.text_for_embedding(question, include_options=include_options)

        return question

    def clean_document(self, document: Document, include_options: bool = True) -> Document:
        """Clean every question in a Document."""

        for question in document.questions:
            self.clean_question(question, include_options=include_options)
        return document

    def text_for_embedding(self, question: Question, include_options: bool = True) -> str:
        """Build the canonical text used for embeddings."""

        parts = [question.stem, question.body]
        text = "\n".join(part for part in parts if part).strip()

        if include_options and question.options:
            option_lines = [f"({label}) {value}" for label, value in sorted(question.options.items())]
            text = (text + "\n" + "\n".join(option_lines)).strip()

        return text

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _drop_line(self, line: str) -> bool:
        return any(pattern.match(line) for pattern in self.drop_line_regexes)

    @staticmethod
    def _join_soft_line_breaks(text: str) -> str:
        """
        Join line breaks that are likely PDF wrapping, but keep structural
        breaks before option labels and statement/list markers.
        """

        protected = re.sub(r"\n(?=\(?[1-4A-D]\)?[\).]?\s)", "\uE000", text)
        protected = re.sub(r"\n(?=(Assertion|Reason|Statement|List|Column)\b)", "\uE000", protected, flags=re.IGNORECASE)
        protected = re.sub(r"(?<![.:;?!])\n(?!\s*$)", " ", protected)
        protected = protected.replace("\uE000", "\n")
        return protected

    @staticmethod
    def _split_stem_body(text: str) -> tuple[str, str]:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if not lines:
            return "", ""
        return lines[0], "\n".join(lines[1:]).strip()
