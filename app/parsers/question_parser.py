from __future__ import annotations

import re
from typing import Iterable, List, Optional, Tuple

from app.models.block import Block
from app.models.document import Document
from app.models.page import Page
from app.models.question import Question


class QuestionParser:
    """
    Parses question pages into Question objects.

    Responsibilities
    ----------------
    - Detect question starts such as ``Q1``, ``Q 1`` and ``Question 1``.
    - Accumulate all following text blocks until the next question starts.
    - Create and attach Question objects to the Document.

    This class intentionally DOES NOT:
    - Extract options.
    - Clean/normalise text.
    - Generate embeddings.
    """

    QUESTION_START_PATTERN = re.compile(
        r"(?<![A-Za-z0-9])(?:Q(?:uestion)?\.?\s*)(\d{1,4})\b\s*(?:[|:.)\]-]?\s*)",
        re.IGNORECASE,
    )

    def __init__(
        self,
        question_start_pattern: re.Pattern | None = None,
        page_types: Iterable[str] = ("questions",),
        use_column_order: bool = True,
    ):
        self.question_start_pattern = (
            question_start_pattern or self.QUESTION_START_PATTERN
        )
        self.page_types = set(page_types)
        self.use_column_order = use_column_order

    # ---------------------------------------------------------
    # Public API
    # ---------------------------------------------------------

    def parse(self, document: Document) -> Document:
        """
        Parse all question pages and store the result in document.questions.
        """

        questions: List[Question] = []
        current_question: Optional[Question] = None

        for page in document.pages:
            if page.page_type not in self.page_types:
                continue

            for block in self._ordered_blocks(page):
                chunks = self._split_text_by_question_start(block.text)

                for number, text in chunks:
                    text = text.strip()

                    if not text:
                        continue

                    if number is not None:
                        if current_question is not None:
                            self._finalize_question(current_question)
                            questions.append(current_question)

                        current_question = self._new_question(
                            question_number=number,
                            page_number=page.page_number,
                            block=block,
                        )

                    if current_question is not None:
                        self._append_text(current_question, text, page, block)

        if current_question is not None:
            self._finalize_question(current_question)
            questions.append(current_question)

        document.questions = questions
        return document

    # ---------------------------------------------------------
    # Question construction
    # ---------------------------------------------------------

    def _new_question(
        self,
        question_number: int,
        page_number: int,
        block: Block,
    ) -> Question:
        return Question(
            question_number=question_number,
            page_number=page_number,
            raw_text="",
            stem="",
            body="",
            metadata={
                "start_page_number": page_number,
                "start_block_number": block.block_number,
                "source_blocks": [],
            },
        )

    def _append_text(
        self,
        question: Question,
        text: str,
        page: Page,
        block: Block,
    ) -> None:
        if question.raw_text:
            question.raw_text += "\n"

        question.raw_text += text

        question.metadata.setdefault("source_blocks", []).append(
            {
                "page_number": page.page_number,
                "block_number": block.block_number,
                "bbox": [block.x0, block.y0, block.x1, block.y1],
            }
        )

        question.metadata["end_page_number"] = page.page_number
        question.metadata["end_block_number"] = block.block_number

    def _finalize_question(self, question: Question) -> None:
        """
        Populate stem/body from raw_text without cleaning or extracting options.
        """

        raw_text = question.raw_text.strip()
        question.raw_text = raw_text

        if not raw_text:
            question.stem = ""
            question.body = ""
            return

        text_without_prefix = self._remove_question_prefix(raw_text).strip()
        text_without_prefix = text_without_prefix.lstrip(" |:-\t\n")

        lines = [
            line.strip()
            for line in text_without_prefix.splitlines()
            if line.strip()
        ]

        if not lines:
            question.stem = ""
            question.body = ""
            return

        question.stem = lines[0]
        question.body = "\n".join(lines[1:]).strip()

    # ---------------------------------------------------------
    # Text splitting
    # ---------------------------------------------------------

    def _split_text_by_question_start(
        self,
        text: str,
    ) -> List[Tuple[Optional[int], str]]:
        """
        Split a block if it contains one or more question starts.

        Returns a list of ``(question_number, text)`` pairs.  The number is
        None for continuation text that belongs to the current question.
        """

        if not text:
            return []

        matches = list(self.question_start_pattern.finditer(text))

        if not matches:
            return [(None, text)]

        chunks: List[Tuple[Optional[int], str]] = []

        first_match = matches[0]
        if first_match.start() > 0:
            chunks.append((None, text[: first_match.start()]))

        for index, match in enumerate(matches):
            next_start = (
                matches[index + 1].start()
                if index + 1 < len(matches)
                else len(text)
            )

            number = int(match.group(1))
            chunks.append((number, text[match.start() : next_start]))

        return chunks

    def _remove_question_prefix(self, text: str) -> str:
        return self.question_start_pattern.sub("", text, count=1)

    # ---------------------------------------------------------
    # Reading order
    # ---------------------------------------------------------

    def _ordered_blocks(self, page: Page) -> List[Block]:
        blocks = [block for block in page.blocks if block.text and block.text.strip()]

        if not self.use_column_order or len(blocks) <= 5:
            return sorted(blocks, key=lambda block: (block.y0, block.x0))

        if not self._looks_two_column(page, blocks):
            return sorted(blocks, key=lambda block: (block.y0, block.x0))

        split_x = self._page_split_x(page, blocks)

        left_column = []
        right_column = []

        for block in blocks:
            if block.center_x <= split_x:
                left_column.append(block)
            else:
                right_column.append(block)

        left_column.sort(key=lambda block: (block.y0, block.x0))
        right_column.sort(key=lambda block: (block.y0, block.x0))

        return left_column + right_column

    def _looks_two_column(self, page: Page, blocks: List[Block]) -> bool:
        page_width = page.metadata.get("width") if page.metadata else None

        if page_width is None:
            page_width = max(block.x1 for block in blocks) - min(
                block.x0 for block in blocks
            )

        if page_width < 350:
            return False

        split_x = self._page_split_x(page, blocks)

        left_count = sum(1 for block in blocks if block.center_x <= split_x)
        right_count = len(blocks) - left_count

        return left_count >= 3 and right_count >= 3

    def _page_split_x(self, page: Page, blocks: List[Block]) -> float:
        if page.metadata and page.metadata.get("width"):
            return float(page.metadata["width"]) / 2

        min_x = min(block.x0 for block in blocks)
        max_x = max(block.x1 for block in blocks)
        return (min_x + max_x) / 2
