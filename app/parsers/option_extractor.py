from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

from app.models.document import Document
from app.models.question import Question


@dataclass(frozen=True)
class OptionExtractionResult:
    """Result returned by OptionExtractor.extract_with_text()."""

    options: Dict[str, str]
    text_without_options: str
    option_format: str


class OptionExtractor:
    """
    Extracts objective-question options from parsed Question objects.

    Responsibilities
    ----------------
    - Detect option labels in common exam formats:
      (1) (2) (3) (4), 1. 2. 3. 4., (A) (B) (C) (D), A. B. C. D.
    - Store extracted options in ``Question.options``.
    - Preserve ``Question.raw_text``.

    This class intentionally DOES NOT:
    - Detect question starts.
    - Clean or normalise text beyond minimal option-boundary parsing.
    - Generate embeddings or determine leaks.
    """

    # Inline-friendly numeric markers used in many NEET/JEE papers.
    _NUMERIC_MARKER = re.compile(
        r"(?:(?<=^)|(?<=\n)|(?<=\s))(\(([1-4])\)|([1-4])[\).])\s*",
        re.MULTILINE,
    )

    # Alphabet markers are restricted mostly to line starts to avoid matching
    # ordinary prose such as "A cell ...". Parenthesised markers are allowed
    # inline because options often appear as (A), (B), ... .
    _ALPHA_PAREN_MARKER = re.compile(
        r"(?:(?<=^)|(?<=\n)|(?<=\s))(\(([A-Da-d])\))\s*",
        re.MULTILINE,
    )
    _ALPHA_LINE_MARKER = re.compile(
        r"(?m)^\s*([A-Da-d])[\).]\s+",
    )

    def extract(self, text: str) -> Dict[str, str]:
        """Backward-compatible text-only extraction API."""
        return self.extract_with_text(text).options

    def extract_with_text(self, text: str) -> OptionExtractionResult:
        """
        Extract options from raw question text.

        Returns
        -------
        OptionExtractionResult
            options, text before the option area, and detected option format.
        """

        if not text:
            return OptionExtractionResult({}, "", "none")

        candidates = [
            self._extract_by_pattern(text, self._NUMERIC_MARKER, "numeric"),
            self._extract_by_pattern(text, self._ALPHA_PAREN_MARKER, "alpha"),
            self._extract_by_pattern(text, self._ALPHA_LINE_MARKER, "alpha"),
        ]

        # Prefer numeric options because biology/chemistry questions often use
        # (A), (B), ... inside statement lists or match-the-column tables.
        candidates = [candidate for candidate in candidates if candidate.options]
        if not candidates:
            return OptionExtractionResult({}, text.strip(), "none")

        numeric = [candidate for candidate in candidates if candidate.option_format == "numeric"]
        if numeric:
            return max(numeric, key=lambda candidate: len(candidate.options))

        return max(candidates, key=lambda candidate: len(candidate.options))

    def extract_question(self, question: Question) -> Question:
        """Extract and store options for one Question object."""

        source_text = question.raw_text or question.full_text()
        result = self.extract_with_text(source_text)

        question.options = result.options
        question.metadata["option_format"] = result.option_format
        question.metadata["text_without_options"] = result.text_without_options

        return question

    def extract_document(self, document: Document) -> Document:
        """Extract and store options for every question in a Document."""

        for question in document.questions:
            self.extract_question(question)
        return document

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _extract_by_pattern(
        self,
        text: str,
        pattern: re.Pattern,
        option_format: str,
    ) -> OptionExtractionResult:
        markers = self._valid_markers(text, pattern, option_format)
        if len(markers) < 2:
            return OptionExtractionResult({}, text.strip(), "none")

        options: Dict[str, str] = {}
        for index, (label, start, content_start) in enumerate(markers):
            end = markers[index + 1][1] if index + 1 < len(markers) else len(text)
            value = text[content_start:end].strip()
            value = self._strip_trailing_noise(value)
            if value:
                options[label] = value

        if len(options) < 2:
            return OptionExtractionResult({}, text.strip(), "none")

        text_without_options = text[: markers[0][1]].strip()
        return OptionExtractionResult(options, text_without_options, option_format)

    def _valid_markers(
        self,
        text: str,
        pattern: re.Pattern,
        option_format: str,
    ) -> List[Tuple[str, int, int]]:
        raw_markers: List[Tuple[str, int, int]] = []

        for match in pattern.finditer(text):
            label = self._label_from_match(match)
            if label is None:
                continue
            label = label.upper() if option_format == "alpha" else label
            raw_markers.append((label, match.start(), match.end()))

        if not raw_markers:
            return []

        # Keep the longest plausible monotonic sequence. This avoids treating
        # match-list labels (A), (B), (C) as final MCQ options when numeric
        # options are also present later in the text.
        expected_order = ["1", "2", "3", "4"] if option_format == "numeric" else ["A", "B", "C", "D"]
        best_sequence: List[Tuple[str, int, int]] = []

        for start_index, marker in enumerate(raw_markers):
            try:
                expected_index = expected_order.index(marker[0])
            except ValueError:
                continue

            sequence = [marker]
            next_expected = expected_index + 1

            for candidate in raw_markers[start_index + 1 :]:
                if next_expected >= len(expected_order):
                    break
                if candidate[0] == expected_order[next_expected]:
                    sequence.append(candidate)
                    next_expected += 1

            if len(sequence) > len(best_sequence):
                best_sequence = sequence

        return best_sequence if len(best_sequence) >= 2 else []

    @staticmethod
    def _label_from_match(match: re.Match) -> Optional[str]:
        # The regexes contain alternative groups; exactly one of these holds
        # the useful label.
        for group in match.groups()[1:] or match.groups():
            if group and re.fullmatch(r"[1-4A-Da-d]", group):
                return group

        token = match.group(1)
        token = token.strip("(). ")
        return token if re.fullmatch(r"[1-4A-Da-d]", token) else None

    @staticmethod
    def _strip_trailing_noise(value: str) -> str:
        value = value.strip()
        # Common footer/header fragments are left mainly for QuestionCleaner,
        # but removing a final page number here prevents it becoming option text.
        value = re.sub(r"\n\s*Page\s+\d+\s*$", "", value, flags=re.IGNORECASE)
        return value.strip()
