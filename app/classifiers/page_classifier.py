import re
from typing import Dict

from app.models.document import Document
from app.models.page import Page


class PageClassifier:
    """
    Classifies each page of a document into one of the following types:

        - questions
        - answer_key
        - solutions
        - unknown

    This module DOES NOT:
        - Parse questions
        - Extract options
        - Use AI

    Responsibility:
        Only classify page type.
    """

    # -------------------------------------------------------
    # Regular Expressions
    # -------------------------------------------------------

    QUESTION_PATTERN = re.compile(
        r"\bQ\s*\d+\b",
        re.IGNORECASE
    )

    ANSWER_KEY_TITLE = re.compile(
        r"^\s*answer\s*key",
        re.IGNORECASE | re.MULTILINE
    )

    SOLUTION_TITLE = re.compile(
        r"^\s*(hints?\s*&\s*solutions?|text\s*solution)",
        re.IGNORECASE | re.MULTILINE
    )

    ANSWER_LINE_PATTERN = re.compile(
        r"Q\s*\d+\s*\(?[1-4]\)?",
        re.IGNORECASE
    )

    TEXT_SOLUTION_PATTERN = re.compile(
        r"Text\s*Solution",
        re.IGNORECASE
    )

    # -------------------------------------------------------

    def classify(self, page: Page) -> str:
        """
        Classify a single page.

        Parameters
        ----------
        page : Page

        Returns
        -------
        str
            questions
            answer_key
            solutions
            unknown
        """

        text = page.text

        scores: Dict[str, int] = {
            "questions": 0,
            "answer_key": 0,
            "solutions": 0
        }

        # -----------------------------------------
        # Question Score
        # -----------------------------------------

        question_matches = self.QUESTION_PATTERN.findall(text)

        scores["questions"] += len(question_matches)

        # -----------------------------------------
        # Answer Key Score
        # -----------------------------------------

        if self.ANSWER_KEY_TITLE.search(text):
            scores["answer_key"] += 100

        answer_lines = self.ANSWER_LINE_PATTERN.findall(text)

        if len(answer_lines) >= 10:
            scores["answer_key"] += 50

        # -----------------------------------------
        # Solution Score
        # -----------------------------------------

        if self.SOLUTION_TITLE.search(text):
            scores["solutions"] += 100

        text_solution_count = len(
            self.TEXT_SOLUTION_PATTERN.findall(text)
        )

        scores["solutions"] += text_solution_count * 20

        # -----------------------------------------
        # Choose Highest Score
        # -----------------------------------------

        best_page_type = max(scores, key=scores.get)

        if scores[best_page_type] == 0:
            return "unknown"

        return best_page_type

    # -------------------------------------------------------

    def classify_document(self, document: Document) -> Document:
        """
        Classify every page in the document.
        """

        for page in document.pages:
            page.page_type = self.classify(page)

        return document

    # -------------------------------------------------------

    def get_question_pages(self, document: Document):

        return [
            page
            for page in document.pages
            if page.page_type == "questions"
        ]

    # -------------------------------------------------------

    def get_answer_key_pages(self, document: Document):

        return [
            page
            for page in document.pages
            if page.page_type == "answer_key"
        ]

    # -------------------------------------------------------

    def get_solution_pages(self, document: Document):

        return [
            page
            for page in document.pages
            if page.page_type == "solutions"
        ]

    # -------------------------------------------------------

    def get_unknown_pages(self, document: Document):

        return [
            page
            for page in document.pages
            if page.page_type == "unknown"
        ]

    # -------------------------------------------------------

    def summary(self, document: Document) -> dict:
        """
        Returns page statistics.
        """

        return {

            "total_pages": len(document.pages),

            "questions": len(
                self.get_question_pages(document)
            ),

            "answer_key": len(
                self.get_answer_key_pages(document)
            ),

            "solutions": len(
                self.get_solution_pages(document)
            ),

            "unknown": len(
                self.get_unknown_pages(document)
            )

        }