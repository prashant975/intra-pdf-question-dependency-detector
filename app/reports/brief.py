from __future__ import annotations

import re
from dataclasses import asdict, is_dataclass
from typing import Any


_LOW_VALUE_PARTS = {
    "precision_rule",
    "direct_fact_reuse",
    "near_direct_fact_reuse",
    "entity_fact_reuse",
    "match_table_entity_reuse",
    "shared_technical_phrase",
    "same_entity_property_reuse",
    "conceptual_relation",
}

_GENERIC_LOCATION_TERMS = {
    "cell",
    "cells",
    "membrane",
    "question",
    "statement",
    "option",
    "correct",
    "incorrect",
    "true",
    "false",
    "present",
    "only",
    "following",
}


# ---------------------------------------------------------------------------
# Generic conversion helpers
# ---------------------------------------------------------------------------


def as_dict(item: Any) -> dict[str, Any]:
    if hasattr(item, "to_dict"):
        return item.to_dict()
    if is_dataclass(item):
        return asdict(item)
    return dict(item)


def as_list(value: Any) -> list[str]:
    if not value:
        return []
    if isinstance(value, (list, tuple, set)):
        return [str(item).strip() for item in value if str(item).strip()]
    return [part.strip() for part in re.split(r"[,;]", str(value)) if part.strip()]


def _clean_piece(value: Any) -> str:
    text = " ".join(str(value or "").split())
    text = re.sub(r"^(phrases?|terms?|shared clues?|evidence|precision_rule)\s*:\s*", "", text, flags=re.I)
    return text.strip(" .,:;|-/")


def _is_useful_piece(text: str) -> bool:
    cleaned = _clean_piece(text)
    if not cleaned:
        return False
    lowered = cleaned.lower()
    if lowered in _LOW_VALUE_PARTS or lowered.startswith("precision_rule"):
        return False
    if len(cleaned.split()) == 1 and lowered in {"cell", "cells", "membrane", "question", "statement", "option"}:
        return False
    return True


def _normalise(text: str) -> str:
    text = re.sub(r"[^a-z0-9]+", " ", (text or "").lower())
    return re.sub(r"\s+", " ", text).strip()


def _tokens(text: str) -> list[str]:
    tokens = re.findall(r"[A-Za-z][A-Za-z0-9+-]*|[0-9]+", (text or "").lower())
    return [tok.strip("._-+") for tok in tokens if len(tok.strip("._-+")) > 2 and tok not in _GENERIC_LOCATION_TERMS]


# ---------------------------------------------------------------------------
# Brief matched phrase shown in reports/UI
# ---------------------------------------------------------------------------


def _evidence_items(data: dict[str, Any]) -> list[str]:
    """Return candidate clue phrases/terms ordered from cleanest to noisiest."""
    items: list[str] = []
    # Gemini shared clues are usually the cleanest. Deterministic phrases are next.
    for key in ("llm_shared_clues", "evidence_phrases"):
        items.extend(as_list(data.get(key)))

    # If no phrase exists, use technical terms.
    if not items:
        items.extend(as_list(data.get("llm_evidence_terms")))
        items.extend(as_list(data.get("evidence_terms")))

    # Fallback: parse compact deterministic evidence summary only when no direct
    # clues/terms were available.
    if not items and data.get("evidence_summary"):
        items.extend(as_list(data.get("evidence_summary")))

    unique: list[str] = []
    seen: set[str] = set()
    for item in items:
        clean = _clean_piece(item)
        key = clean.lower()
        if not _is_useful_piece(clean) or key in seen:
            continue
        seen.add(key)
        unique.append(clean)
    return unique


def brief_matched_part(data: dict[str, Any] | Any, max_items: int = 3) -> str:
    """Return only the answer-bearing overlap shown to faculty reviewers.

    The frontend/report should not show full question text or long reasoning.
    It should show only the repeated phrase/term that caused the match.
    """
    if not isinstance(data, dict):
        data = as_dict(data)

    items = _evidence_items(data)
    if items:
        return "; ".join(items[:max_items])

    # Last-resort short fallback, still brief.
    fallback = data.get("llm_reason") or data.get("reason") or data.get("status") or ""
    fallback = _clean_piece(fallback)
    return fallback[:220]


# ---------------------------------------------------------------------------
# Matched location shown in reports/UI
# ---------------------------------------------------------------------------


def _score_piece_against_text(pieces: list[str], candidate_text: str) -> float:
    """Score how well any evidence piece appears inside a candidate location."""
    candidate_norm = _normalise(candidate_text)
    if not candidate_norm:
        return 0.0

    best = 0.0
    candidate_tokens = set(_tokens(candidate_text))
    for piece in pieces:
        piece = _clean_piece(piece)
        if not piece:
            continue
        piece_norm = _normalise(piece)
        piece_tokens = set(_tokens(piece))
        if not piece_tokens and len(piece_norm) < 4:
            continue
        if piece_norm and len(piece_norm) >= 5 and piece_norm in candidate_norm:
            best = max(best, 1.0 + min(len(piece_norm), 80) / 1000)
            continue
        if piece_tokens:
            shared = piece_tokens & candidate_tokens
            # Favour containment of the smaller clue phrase, not long question text.
            containment = len(shared) / max(1, min(len(piece_tokens), max(1, len(candidate_tokens))))
            # Single rare terms such as cytoskeleton/chromatophores can be useful,
            # but should not outrank an exact phrase match.
            if len(piece_tokens) == 1 and shared:
                containment = 0.62
            best = max(best, containment)
    return best


def _statement_chunks(text: str) -> list[tuple[str, str]]:
    """Extract labelled statement/table chunks such as (A), (B), Statement I."""
    text = " ".join(str(text or "").split())
    chunks: list[tuple[str, str]] = []

    # Statement I / II / III / IV chunks.
    statement_matches = list(re.finditer(r"\bStatement\s+([IVX]+)\s*[:\-]?\s*", text, flags=re.I))
    for idx, match in enumerate(statement_matches):
        end = statement_matches[idx + 1].start() if idx + 1 < len(statement_matches) else len(text)
        label = match.group(1).upper()
        value = text[match.end():end]
        if value.strip():
            chunks.append((f"Statement {label}", value.strip()))

    # Assertion / Reason chunks.
    ar_matches = list(re.finditer(r"\b(Assertion|Reason)\s*\(([AR])\)\s*[:\-]?\s*", text, flags=re.I))
    for idx, match in enumerate(ar_matches):
        end = ar_matches[idx + 1].start() if idx + 1 < len(ar_matches) else len(text)
        label = f"{match.group(1).title()} ({match.group(2).upper()})"
        value = text[match.end():end]
        if value.strip():
            chunks.append((label, value.strip()))

    # Statement/list/table rows labelled (A) to (E). This catches statement-list
    # items and match-the-column rows. Numeric MCQ options are handled separately
    # using the parsed Question.options dict.
    matches = list(re.finditer(r"\(([A-Ea-e])\)\s*", text))
    for idx, match in enumerate(matches):
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        value = text[match.end():end].strip()
        # Stop chunks before final numeric options when possible.
        value = re.split(r"\s+\(1\)\s+|\s+1[\).]\s+", value, maxsplit=1)[0].strip()
        if value:
            chunks.append((f"statement/row ({match.group(1).upper()})", value))

    return chunks


def _best_location_for_question(question_number: Any, question_text: str, options: dict[str, Any], pieces: list[str]) -> str:
    q_label = f"Q{question_number}" if question_number not in {None, ""} else "Question"
    best_label = "question/stem"
    best_score = 0.0

    # Parsed MCQ options are the most useful location, e.g. Q8 option (3).
    for label, value in (options or {}).items():
        score = _score_piece_against_text(pieces, str(value))
        if score > best_score:
            best_score = score
            best_label = f"option ({label})"

    # Statement/table rows are next, e.g. Q15 statement/row (D).
    for label, value in _statement_chunks(question_text):
        score = _score_piece_against_text(pieces, value)
        if score > best_score:
            best_score = score
            best_label = label

    # If no specific part matched, but the clue is present in the question text,
    # show question/stem instead of a vague question number.
    if best_score < 0.34 and _score_piece_against_text(pieces, question_text) < 0.34:
        return q_label
    return f"{q_label} {best_label}"


def matched_locations(data: dict[str, Any] | Any) -> tuple[str, str, str]:
    """Return source, target, and combined matched locations.

    Examples:
    - Q8 option (3) ↔ Q12 option (4)
    - Q1 statement/row (A) ↔ Q18 statement/row (D)
    - Q6 question/stem ↔ Q23 statement/row (A)
    """
    if not isinstance(data, dict):
        data = as_dict(data)

    pieces = _evidence_items(data)
    if not pieces:
        pieces = as_list(brief_matched_part(data, max_items=3))
    if not pieces:
        pieces = [str(data.get("matched_part") or data.get("reason") or "")]

    source_q = data.get("source_question_number", data.get("new_question_number"))
    target_q = data.get("target_question_number", data.get("matched_question_number"))
    source_text = str(data.get("source_text") or data.get("hint_text") or "")
    target_text = str(data.get("target_text") or data.get("helped_text") or "")
    source_options = data.get("source_options") or {}
    target_options = data.get("target_options") or {}

    source_location = _best_location_for_question(source_q, source_text, source_options, pieces)
    target_location = _best_location_for_question(target_q, target_text, target_options, pieces)
    combined = f"{source_location} ↔ {target_location}"
    return source_location, target_location, combined


# ---------------------------------------------------------------------------
# Public row builder used by frontend/API/Excel/PDF/JSON
# ---------------------------------------------------------------------------


def verification_label(data: dict[str, Any]) -> str:
    if data.get("llm_checked"):
        verdict = data.get("llm_verdict") or "Gemini checked"
        confidence = data.get("llm_confidence")
        if confidence is not None:
            try:
                return f"{verdict} ({float(confidence):.2f})"
            except Exception:
                return str(verdict)
        return str(verdict)
    return "Not Gemini checked"


def brief_match_row(item: Any) -> dict[str, Any]:
    data = as_dict(item)
    score = data.get("final_score") or data.get("risk_score") or data.get("similarity") or 0.0
    try:
        score = round(float(score), 4)
    except Exception:
        score = 0.0

    source_q = data.get("source_question_number", data.get("new_question_number"))
    target_q = data.get("target_question_number", data.get("matched_question_number"))
    source_location, target_location, combined_location = matched_locations(data)

    return {
        "source_question_number": source_q,
        "target_question_number": target_q,
        "hint_question_number": data.get("hint_question_number", source_q),
        "helped_question_number": data.get("helped_question_number", target_q),
        "source_matched_location": source_location,
        "target_matched_location": target_location,
        "matched_location": combined_location,
        "matched_part": brief_matched_part(data),
        "score": score,
        "risk_score": round(float(data.get("risk_score") or 0.0), 4) if data.get("risk_score") is not None else score,
        "final_score": score,
        "clue_type": data.get("clue_type", ""),
        "verification": verification_label(data),
        "llm_checked": bool(data.get("llm_checked", False)),
        "llm_verdict": data.get("llm_verdict"),
        "llm_confidence": data.get("llm_confidence"),
        "llm_fallback_used": bool(data.get("llm_fallback_used", False)),
        "llm_error": data.get("llm_error"),
    }
