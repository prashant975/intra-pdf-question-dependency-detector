from app.dependency.concept_extractor import ConceptExtractor
from app.models.question import Question


def test_concept_extractor_ignores_match_list_codes_as_concepts_or_formulas():
    extractor = ConceptExtractor()
    question = Question(
        question_number=1,
        page_number=1,
        stem="Match List-I with List-II. A Chromoplasts I pigments B Nucleus II organelle",
        options={"1": "A-II, B-I", "2": "A-I, B-II"},
    )

    profile = extractor.build_profile(question)

    assert "list-i" not in profile.concept_terms
    assert "list-ii" not in profile.concept_terms
    assert "a-ii" not in profile.concept_terms
    assert profile.formulas == set()
    assert "chromoplasts" in profile.concept_terms
    assert "pigments" in profile.concept_terms


def test_concept_extractor_builds_fact_fragments_from_options_and_statements():
    extractor = ConceptExtractor()
    question = Question(
        question_number=2,
        page_number=1,
        stem="Read statements. (A) The outer nuclear membrane is continuous with ER. (B) Nucleolus is membrane bound.",
        options={"1": "outer nuclear membrane", "2": "mitochondria"},
    )

    profile = extractor.build_profile(question)

    assert any("outer nuclear membrane" in fragment.lower() for fragment in profile.clue_fragments)
    assert "outer nuclear" in profile.key_phrases
