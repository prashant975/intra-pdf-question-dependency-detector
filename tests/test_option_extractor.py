from app.parsers.option_extractor import OptionExtractor
from app.models.question import Question


def test_extract_numeric_inline_options():
    extractor = OptionExtractor()
    text = "Q1 What is 2 + 2? (1) 3 (2) 4 (3) 5 (4) 6"

    result = extractor.extract_with_text(text)

    assert result.option_format == "numeric"
    assert result.options == {"1": "3", "2": "4", "3": "5", "4": "6"}
    assert result.text_without_options == "Q1 What is 2 + 2?"


def test_numeric_options_preferred_over_match_list_labels():
    extractor = OptionExtractor()
    text = "Q1 Match List-I and List-II (A) Alpha (B) Beta (C) Gamma (D) Delta (1) A-I B-II (2) A-II B-I"

    result = extractor.extract_with_text(text)

    assert result.option_format == "numeric"
    assert set(result.options) == {"1", "2"}


def test_extract_question_mutates_options_only():
    q = Question(question_number=1, page_number=1, raw_text="Q1 Choose (1) A (2) B")
    extractor = OptionExtractor()

    extractor.extract_question(q)

    assert q.options == {"1": "A", "2": "B"}
    assert q.raw_text == "Q1 Choose (1) A (2) B"
