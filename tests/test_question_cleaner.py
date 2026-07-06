from app.models.question import Question
from app.parsers.question_cleaner import QuestionCleaner


def test_clean_removes_question_prefix_and_common_artifacts():
    cleaner = QuestionCleaner()
    text = "Q12\nNEET\nWhich structure forms rRNA?\nMaster NCERT with PW Books APP\n(1) A"

    cleaned = cleaner.clean(text)

    assert cleaned == "Which structure forms rRNA?\n(1) A"


def test_clean_question_uses_extracted_text_and_options():
    cleaner = QuestionCleaner()
    q = Question(question_number=5, page_number=1, stem="", raw_text="Q5 Pick one (1) A (2) B")
    q.options = {"1": " A ", "2": "Master NCERT with PW Books APP\n B"}
    q.metadata["text_without_options"] = "Q5 Pick one"

    cleaner.clean_question(q)

    assert q.stem == "Pick one"
    assert q.options == {"1": "A", "2": "B"}
    assert "Pick one" in q.metadata["clean_text"]
