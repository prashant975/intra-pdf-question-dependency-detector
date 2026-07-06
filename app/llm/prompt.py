from __future__ import annotations

from typing import Any

from app.retrieval.intra_paper_detector import IntraPaperMatch


INTRA_DEPENDENCY_SYSTEM_PROMPT = """
You are an expert exam-integrity reviewer for NEET-style objective papers.
Your task is NOT duplicate-question detection. Your task is to decide whether
one question in the SAME paper gives a useful solving hint for another question.

A dependency exists only when reading or solving one question would materially
reduce the work required for the other question. Accept these clue types:
- a direct factual statement or definition reused by another question,
- an answer option that reveals or eliminates an option in another question,
- a formula, sequence, classification, location, or named concept needed by another question,
- a statement/list item that directly supports the answer of another question.

Be strict:
- Reject pairs that are merely from the same chapter or share broad terms.
- Reject pairs that only share the same organelle/entity/keyword without the same answer-bearing fact.
- Reject pairs where overlap is only generic exam wording, list codes, or common words.
- Accept only when a repeated fact/definition/table-row/option-level clue would directly reduce solving work.
- Do not invent facts outside the two questions.
- If there is a partial but real answer-bearing clue, use possible_dependency.

Return ONLY one valid JSON object with exactly these keys:
{
  "verdict": "strong_dependency | possible_dependency | same_topic_only | unrelated",
  "direction": "source_to_target | target_to_source | bidirectional | none",
  "confidence": 0.0,
  "revised_risk_score": 0.0,
  "rationale": "short reason, max 45 words",
  "shared_clues": ["specific clue/fact/phrase, max 12 words each"]
}
""".strip()


def build_intra_dependency_user_prompt(match: IntraPaperMatch) -> str:
    hint_label = _direction_label(match)
    return f"""
Review this candidate pair from the same exam paper.

DETERMINISTIC CANDIDATE SIGNALS
- embedding_similarity: {match.similarity:.4f}
- text_overlap: {match.text_overlap:.4f}
- concept_overlap: {match.concept_overlap:.4f}
- phrase_overlap: {match.phrase_overlap:.4f}
- option_or_fact_overlap: {match.option_overlap:.4f}
- preliminary_risk_score: {match.risk_score:.4f}
- preliminary_direction: {getattr(match, 'deterministic_direction', 'unknown')}
- preliminary_clue_type: {getattr(match, 'clue_type', 'unknown')}
- preliminary_reason: {match.reason}
- evidence_summary: {getattr(match, 'evidence_summary', '') or 'none'}
- evidence_terms: {_format_list(getattr(match, 'evidence_terms', []))}
- evidence_phrases: {_format_list(getattr(match, 'evidence_phrases', []))}

QUESTION A / SOURCE CANDIDATE
Question number: Q{match.source_question_number}
Page: {match.source_page_number}
Text:
{_clip(match.source_text)}
Options:
{_format_options(match.source_options)}

QUESTION B / TARGET CANDIDATE
Question number: Q{match.target_question_number}
Page: {match.target_page_number}
Text:
{_clip(match.target_text)}
Options:
{_format_options(match.target_options)}

Current deterministic guess: {hint_label}.

Decide whether Q{match.source_question_number} helps solve Q{match.target_question_number},
Q{match.target_question_number} helps solve Q{match.source_question_number}, both, or neither.
Return only JSON.
""".strip()


def _direction_label(match: IntraPaperMatch) -> str:
    direction = str(getattr(match, "deterministic_direction", "") or "").lower()
    if direction == "source_to_target":
        return f"Q{match.source_question_number} may give a hint for Q{match.target_question_number}"
    if direction == "target_to_source":
        return f"Q{match.target_question_number} may give a hint for Q{match.source_question_number}"
    if direction == "bidirectional":
        return "both questions may help each other"
    return "direction needs review"


def _format_options(options: dict[str, str] | None) -> str:
    if not options:
        return "No extracted options"
    lines = []
    for key, value in options.items():
        lines.append(f"{key}. {_clip(str(value), limit=240)}")
    return "\n".join(lines)


def _format_list(values: Any, limit: int = 12) -> str:
    if not values:
        return "none"
    if isinstance(values, (list, tuple, set)):
        return ", ".join(str(item) for item in list(values)[:limit])
    return str(values)


def _clip(value: Any, limit: int = 1800) -> str:
    text = " ".join(str(value or "").split())
    return text[:limit]
