from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Sequence

import numpy as np

from app.dependency.concept_extractor import ConceptExtractor, ConceptProfile
from app.embeddings.embedding_service import EmbeddingService
from app.models.document import Document
from app.models.question import Question


@dataclass
class IntraPaperMatch:
    """
    Possible same-paper question dependency.

    source_* = the question that may contain the clue.
    target_* = the question that may become easier because of that clue.

    The detector is intentionally conservative: a pair should be reported only
    when there is at least one meaningful clue signal, not merely because both
    questions are from the same chapter.
    """

    source_question_id: str
    source_question_number: int
    source_page_number: int
    target_question_id: str
    target_question_number: int
    target_page_number: int
    similarity: float
    text_overlap: float
    concept_overlap: float
    phrase_overlap: float
    option_overlap: float
    risk_score: float
    status: str
    reason: str
    source_text: str
    target_text: str
    source_options: Dict[str, str]
    target_options: Dict[str, str]

    # Human-friendly oriented fields for reports. The deterministic detector
    # fills a best-effort direction. The LLM reviewer rewrites these using its
    # direction verdict.
    hint_question_number: int | None = None
    helped_question_number: int | None = None
    dependency_direction_label: str = "bidirectional_review"
    hint_text: str = ""
    helped_text: str = ""

    final_score: float = 0.0
    deterministic_risk_score: float | None = None

    # Clue/explainability fields used by CLI, reports, and the LLM prompt.
    deterministic_direction: str = "bidirectional_review"
    clue_type: str = "conceptual_relation"
    evidence_terms: List[str] = field(default_factory=list)
    evidence_phrases: List[str] = field(default_factory=list)
    evidence_summary: str = ""

    # Optional LLM review fields. They remain empty/false unless CLI/UI is run
    # with LLM review enabled.
    llm_checked: bool = False
    llm_provider: str = ""
    llm_model: str = ""
    llm_is_dependency: bool = False
    llm_verdict: str | None = None
    llm_direction: str | None = None
    llm_confidence: float | None = None
    llm_risk_score: float | None = None
    llm_relation_type: str = ""
    llm_reason: str | None = None
    llm_shared_clues: List[str] = field(default_factory=list)
    llm_evidence_terms: List[str] = field(default_factory=list)
    llm_error: str | None = None
    llm_fallback_used: bool = False

    def to_dict(self) -> Dict:
        data = asdict(self)
        if not self.llm_checked:
            # Keep normal deterministic reports clean.
            for key in [
                "llm_checked",
                "llm_provider",
                "llm_model",
                "llm_is_dependency",
                "llm_verdict",
                "llm_direction",
                "llm_confidence",
                "llm_risk_score",
                "llm_relation_type",
                "llm_reason",
                "llm_shared_clues",
                "llm_evidence_terms",
                "llm_error",
                "llm_fallback_used",
            ]:
                data.pop(key, None)
        return data


@dataclass(frozen=True)
class _OptionSignal:
    score: float
    direction: str
    label: str = ""
    option_text: str = ""
    signal_kind: str = "option"
    terms: tuple[str, ...] = ()
    phrases: tuple[str, ...] = ()


class IntraPaperDetector:
    """
    Detect whether one question in a single PDF gives a hint for another.

    This detector is NOT a duplicate-question checker. It looks for clue-style
    relations such as:
    - an answer option in one question restating a fact needed by another,
    - a statement/list item in one question containing the definition asked in
      another,
    - repeated technical phrases that materially narrow the answer.

    Embeddings are only used for candidate scoring. PDF parsing is still
    deterministic and self-matches are always excluded.
    """

    def __init__(
        self,
        threshold: float = 0.35,
        top_k: int = 8,
        review_top_n: int = 50,
    ):
        self.threshold = threshold
        self.top_k = top_k
        self.review_top_n = review_top_n

    def detect_document(
        self,
        document: Document,
        embedding_service: EmbeddingService | None = None,
    ) -> List[IntraPaperMatch]:
        return self.detect(document.questions, document.filename, embedding_service=embedding_service)

    def detect(
        self,
        questions: Sequence[Question],
        document_filename: str | None = None,
        embedding_service: EmbeddingService | None = None,
    ) -> List[IntraPaperMatch]:
        if len(questions) < 2:
            return []

        embedding_service = embedding_service or EmbeddingService()
        if any(question.embedding is None for question in questions):
            embedding_service.embed_questions(questions)

        embeddings = np.asarray([question.embedding for question in questions], dtype="float32")
        similarity_matrix = embeddings @ embeddings.T

        concept_extractor = ConceptExtractor()
        profiles: dict[int, ConceptProfile] = {id(question): concept_extractor.build_profile(question) for question in questions}

        candidates: List[IntraPaperMatch] = []

        # Exhaustive pairwise scan is deliberate. A hint can be conceptually
        # useful even when it is not the single nearest embedding neighbour.
        for first_index in range(len(questions)):
            for second_index in range(first_index + 1, len(questions)):
                first_question = questions[first_index]
                second_question = questions[second_index]
                semantic_similarity = float(similarity_matrix[first_index, second_index])

                match = self._build_match(
                    source_question=first_question,
                    target_question=second_question,
                    semantic_similarity=semantic_similarity,
                    document_filename=document_filename,
                    source_profile=profiles[id(first_question)],
                    target_profile=profiles[id(second_question)],
                )
                if match.risk_score >= self.threshold:
                    candidates.append(match)

        candidates.sort(key=lambda item: item.risk_score, reverse=True)

        # Keep a limited number per question so the report is reviewable.
        selected: List[IntraPaperMatch] = []
        per_question_count: dict[int, int] = {}
        for match in candidates:
            if per_question_count.get(match.source_question_number, 0) >= self.top_k:
                continue
            if per_question_count.get(match.target_question_number, 0) >= self.top_k:
                continue
            selected.append(match)
            per_question_count[match.source_question_number] = per_question_count.get(match.source_question_number, 0) + 1
            per_question_count[match.target_question_number] = per_question_count.get(match.target_question_number, 0) + 1

        return selected

    def summarize(self, matches: Sequence[IntraPaperMatch], total_questions: int) -> Dict:
        affected_questions = set()
        for match in matches:
            affected_questions.add(match.source_question_id)
            affected_questions.add(match.target_question_id)
        return {
            "mode": "intra_pdf",
            "total_questions_checked": total_questions,
            "questions_with_possible_dependency": len(affected_questions),
            "total_internal_matches": len(matches),
            "threshold": self.threshold,
            "top_k": self.top_k,
            "review_top_n": self.review_top_n,
            "score_note": "Intra-PDF risk is a clue/dependency review score, not cross-PDF duplicate similarity.",
        }

    # ------------------------------------------------------------------
    # Match construction
    # ------------------------------------------------------------------

    def _build_match(
        self,
        source_question: Question,
        target_question: Question,
        semantic_similarity: float,
        document_filename: str | None,
        source_profile: ConceptProfile,
        target_profile: ConceptProfile,
    ) -> IntraPaperMatch:
        source_text = source_profile.text or self._question_text(source_question)
        target_text = target_profile.text or self._question_text(target_question)
        source_statement = source_profile.stem_text or self._statement_text(source_question)
        target_statement = target_profile.stem_text or self._statement_text(target_question)

        text_overlap = self._token_jaccard(source_text, target_text)
        concept_overlap = max(
            self._concept_overlap(source_text, target_text),
            self._set_containment(source_profile.concept_terms, target_profile.concept_terms),
        )
        phrase_overlap = max(
            self._phrase_overlap(source_text, target_text),
            self._set_containment(source_profile.key_phrases, target_profile.key_phrases),
        )

        option_signals = [
            self._option_leak_signal(source_question.options, target_statement, "source_to_target"),
            self._option_leak_signal(target_question.options, source_statement, "target_to_source"),
            # Option-to-option/full-text reuse is weaker than option-to-stem or
            # option-to-statement, so it is scaled down.
            self._scale_signal(self._option_leak_signal(source_question.options, target_text, "source_to_target"), 0.88),
            self._scale_signal(self._option_leak_signal(target_question.options, source_text, "target_to_source"), 0.88),
            self._fragment_clue_signal(source_profile, target_profile, "source_to_target"),
            self._fragment_clue_signal(target_profile, source_profile, "target_to_source"),
        ]
        best_option_signal = max(option_signals, key=lambda item: item.score, default=_OptionSignal(0.0, "none"))
        option_overlap = best_option_signal.score

        shared_terms = self._shared_terms_from_profiles(source_profile, target_profile)
        shared_phrases = self._shared_phrases_from_profiles(source_profile, target_profile)
        clue_type = self._clue_type(option_overlap, phrase_overlap, concept_overlap, semantic_similarity)
        direction = self._deterministic_direction(option_signals, clue_type)
        risk_score = self._risk_score(
            semantic_similarity,
            text_overlap,
            concept_overlap,
            phrase_overlap,
            option_overlap,
            clue_type,
        )
        status = self._status(risk_score)
        reason = self._reason(
            semantic_similarity,
            text_overlap,
            concept_overlap,
            phrase_overlap,
            option_overlap,
            clue_type,
            direction,
        )

        evidence_terms = list(dict.fromkeys([*best_option_signal.terms, *shared_terms]))[:12]
        evidence_phrases = list(dict.fromkeys([*best_option_signal.phrases, *shared_phrases]))[:10]
        evidence_summary = self._evidence_summary(evidence_terms, evidence_phrases, best_option_signal)

        return IntraPaperMatch(
            source_question_id=self._question_id(source_question, document_filename),
            source_question_number=source_question.question_number,
            source_page_number=source_question.page_number,
            target_question_id=self._question_id(target_question, document_filename),
            target_question_number=target_question.question_number,
            target_page_number=target_question.page_number,
            similarity=semantic_similarity,
            text_overlap=text_overlap,
            concept_overlap=concept_overlap,
            phrase_overlap=phrase_overlap,
            option_overlap=option_overlap,
            risk_score=risk_score,
            status=status,
            reason=reason,
            source_text=self._preview(source_text),
            target_text=self._preview(target_text),
            source_options=dict(source_question.options or {}),
            target_options=dict(target_question.options or {}),
            hint_question_number=source_question.question_number if direction != "target_to_source" else target_question.question_number,
            helped_question_number=target_question.question_number if direction != "target_to_source" else source_question.question_number,
            dependency_direction_label=direction,
            hint_text=self._preview(source_text) if direction != "target_to_source" else self._preview(target_text),
            helped_text=self._preview(target_text) if direction != "target_to_source" else self._preview(source_text),
            final_score=risk_score,
            deterministic_risk_score=risk_score,
            deterministic_direction=direction,
            clue_type=clue_type,
            evidence_terms=evidence_terms,
            evidence_phrases=evidence_phrases,
            evidence_summary=evidence_summary,
        )

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------

    def _risk_score(
        self,
        semantic_similarity: float,
        text_overlap: float,
        concept_overlap: float,
        phrase_overlap: float,
        option_overlap: float,
        clue_type: str,
    ) -> float:
        semantic_similarity = self._clamp(semantic_similarity)
        text_overlap = self._clamp(text_overlap)
        concept_overlap = self._clamp(concept_overlap)
        phrase_overlap = self._clamp(phrase_overlap)
        option_overlap = self._clamp(option_overlap)

        # A clue is usually created by option/fact overlap or repeated technical
        # phrases. Pure embedding similarity alone is kept in a manual-review
        # band because same-chapter questions can be semantically close.
        weighted = (
            0.22 * semantic_similarity
            + 0.12 * text_overlap
            + 0.24 * concept_overlap
            + 0.20 * phrase_overlap
            + 0.22 * option_overlap
        )

        score = weighted
        if option_overlap >= 0.80:
            score = max(score, 0.82 + 0.10 * min(1.0, semantic_similarity))
        elif option_overlap >= 0.62 and (concept_overlap >= 0.16 or phrase_overlap >= 0.10 or semantic_similarity >= 0.35):
            score = max(score, 0.72)
        elif option_overlap >= 0.45 and (concept_overlap >= 0.22 or phrase_overlap >= 0.16):
            score = max(score, 0.62)

        if phrase_overlap >= 0.32 and concept_overlap >= 0.24:
            score = max(score, 0.78)
        elif phrase_overlap >= 0.20 and concept_overlap >= 0.20 and semantic_similarity >= 0.25:
            score = max(score, 0.64)

        if concept_overlap >= 0.55 and semantic_similarity >= 0.30:
            score = max(score, 0.70)
        elif concept_overlap >= 0.40 and semantic_similarity >= 0.45:
            score = max(score, 0.62)

        if semantic_similarity >= 0.75 and concept_overlap >= 0.20:
            score = max(score, 0.60)

        # Guardrail: no meaningful anchor means no hint claim.
        anchor_strength = max(concept_overlap, phrase_overlap, option_overlap)
        if anchor_strength < 0.16:
            score = min(score, 0.42)

        # Match-the-column answer-code duplicates such as A-I/B-II are generic.
        if clue_type == "generic_exam_pattern":
            score = min(score, 0.50)

        return round(min(1.0, float(score)), 4)

    @staticmethod
    def _status(risk_score: float) -> str:
        if risk_score >= 0.82:
            return "High Risk: one question may reveal a clue for another"
        if risk_score >= 0.62:
            return "Medium Risk: likely useful clue / dependency"
        return "Review: weak but potentially useful relation"

    @staticmethod
    def _reason(
        semantic_similarity: float,
        text_overlap: float,
        concept_overlap: float,
        phrase_overlap: float,
        option_overlap: float,
        clue_type: str,
        direction: str,
    ) -> str:
        reasons = []
        if option_overlap >= 0.80:
            reasons.append("strong option/fact reuse")
        elif option_overlap >= 0.45:
            reasons.append("partial option/fact reuse")

        if phrase_overlap >= 0.32:
            reasons.append("strong shared technical phrase")
        elif phrase_overlap >= 0.20:
            reasons.append("shared technical phrase")

        if concept_overlap >= 0.55:
            reasons.append("very strong shared concept terms")
        elif concept_overlap >= 0.35:
            reasons.append("shared concept terms")
        elif text_overlap >= 0.18:
            reasons.append("keyword overlap")

        if semantic_similarity >= 0.75:
            reasons.append("high embedding similarity")
        elif semantic_similarity >= 0.55:
            reasons.append("moderate embedding similarity")

        if clue_type and clue_type != "conceptual_relation":
            reasons.append(f"clue type: {clue_type.replace('_', ' ')}")
        if direction and direction != "bidirectional_review":
            reasons.append(f"likely direction: {direction.replace('_', ' ')}")

        return "; ".join(reasons) if reasons else "weak relation; review manually"

    @staticmethod
    def _clue_type(option_overlap: float, phrase_overlap: float, concept_overlap: float, semantic_similarity: float) -> str:
        if option_overlap >= 0.62:
            return "option_or_fact_reuse"
        if phrase_overlap >= 0.24 and concept_overlap >= 0.20:
            return "shared_technical_phrase"
        if concept_overlap >= 0.40 and semantic_similarity >= 0.30:
            return "same_concept_with_possible_clue"
        if semantic_similarity >= 0.70:
            return "semantic_similarity_review"
        return "conceptual_relation"

    @staticmethod
    def _deterministic_direction(option_signals: Sequence[_OptionSignal], clue_type: str) -> str:
        source_score = max((signal.score for signal in option_signals if signal.direction == "source_to_target"), default=0.0)
        target_score = max((signal.score for signal in option_signals if signal.direction == "target_to_source"), default=0.0)

        if max(source_score, target_score) < 0.38:
            return "bidirectional_review" if clue_type != "semantic_similarity_review" else "none"
        if abs(source_score - target_score) <= 0.08 and min(source_score, target_score) >= 0.38:
            return "bidirectional"
        return "source_to_target" if source_score > target_score else "target_to_source"

    # ------------------------------------------------------------------
    # Feature extraction
    # ------------------------------------------------------------------

    @classmethod
    def _fragment_clue_signal(cls, source: ConceptProfile, target: ConceptProfile, direction: str) -> _OptionSignal:
        """Score whether one question's fact/option fragment appears useful for another."""

        best = _OptionSignal(0.0, direction, signal_kind="fragment")

        target_regions = [
            (target.stem_text, 1.00),
            (target.text, 0.86),
            (target.option_text, 0.72),
        ]
        fragments = list(dict.fromkeys([*source.option_fragments, *source.statement_fragments, *source.clue_fragments]))

        for fragment in fragments:
            for target_text, weight in target_regions:
                if not target_text:
                    continue
                score, terms, phrases = ConceptExtractor.overlap_score(fragment, target_text)
                score *= weight
                if not terms and not phrases:
                    continue

                # A statement/option that exactly appears in another question is a
                # strong hint, especially for incorrect-statement or match-list
                # questions.
                if len(ConceptExtractor.normalise_text(fragment)) >= 22 and ConceptExtractor.normalise_text(fragment) in ConceptExtractor.normalise_text(target_text):
                    score = max(score, 0.96)

                # Formula/fact reuse should reach review even if text is short.
                if source.formulas and target.formulas and source.formulas & target.formulas:
                    score = max(score, 0.92)
                    terms = list(dict.fromkeys([*terms, *sorted(source.formulas & target.formulas)]))

                # Fragment evidence needs at least two technical terms or one
                # technical phrase unless it is an exact/formula signal.
                if score < 0.90 and len(terms) < 2 and not phrases:
                    score *= 0.55

                candidate = _OptionSignal(
                    score=round(min(1.0, score), 4),
                    direction=direction,
                    label="fragment",
                    option_text=cls._preview(fragment, limit=220),
                    signal_kind="fragment",
                    terms=tuple(terms[:10]),
                    phrases=tuple(phrases[:8]),
                )
                if candidate.score > best.score:
                    best = candidate

        return best

    @classmethod
    def _option_leak_signal(cls, options: Dict[str, str], other_text: str, direction: str) -> _OptionSignal:
        if not options or not other_text:
            return _OptionSignal(0.0, direction)

        other_tokens = cls._tokens(other_text)
        other_phrases = cls._phrase_set(other_text)
        other_norm = cls._normalise_text(other_text)
        if not other_tokens and not other_phrases:
            return _OptionSignal(0.0, direction)

        best = _OptionSignal(0.0, direction)
        for label, option_text in options.items():
            option_tokens = cls._tokens(option_text)
            if not option_tokens:
                continue

            option_phrases = cls._phrase_set(option_text)
            shared_terms = tuple(sorted(option_tokens & other_tokens))
            shared_phrases = tuple(sorted(option_phrases & other_phrases, key=lambda value: (-len(value), value)))
            if not shared_terms and not shared_phrases:
                continue

            option_norm = cls._normalise_text(option_text)
            exact_score = 0.0
            if len(option_norm) >= 22 and option_norm in other_norm:
                exact_score = 1.0

            token_containment = len(shared_terms) / max(1, len(option_tokens))
            phrase_strength = min(1.0, len(shared_phrases) / max(1, min(len(option_phrases), 3))) if option_phrases else 0.0

            # Single-token answer options such as "Mitochondria" can be useful,
            # but they should not dominate unless supported by other shared clue
            # words/phrases in the pair.
            if len(option_tokens) == 1:
                score = 0.46 if shared_terms else 0.0
            else:
                score = max(exact_score, 0.62 * token_containment + 0.38 * phrase_strength)

            # If there is no shared phrase and only weak containment, reduce the
            # score because this is often just a broad topic overlap.
            if not shared_phrases and token_containment < 0.50:
                score *= 0.62

            signal = _OptionSignal(
                score=round(min(1.0, score), 4),
                direction=direction,
                label=str(label),
                option_text=cls._preview(option_text, limit=220),
                terms=shared_terms[:8],
                phrases=shared_phrases[:6],
            )
            if signal.score > best.score:
                best = signal

        return best

    @staticmethod
    def _scale_signal(signal: _OptionSignal, factor: float) -> _OptionSignal:
        return _OptionSignal(
            score=round(signal.score * factor, 4),
            direction=signal.direction,
            label=signal.label,
            option_text=signal.option_text,
            signal_kind=signal.signal_kind,
            terms=signal.terms,
            phrases=signal.phrases,
        )

    @classmethod
    def _token_jaccard(cls, first: str, second: str) -> float:
        first_tokens = cls._tokens(first)
        second_tokens = cls._tokens(second)
        if not first_tokens or not second_tokens:
            return 0.0
        return len(first_tokens & second_tokens) / len(first_tokens | second_tokens)

    @classmethod
    def _concept_overlap(cls, first: str, second: str) -> float:
        first_tokens = cls._tokens(first)
        second_tokens = cls._tokens(second)
        if not first_tokens or not second_tokens:
            return 0.0
        intersection = first_tokens & second_tokens
        return len(intersection) / max(1, min(len(first_tokens), len(second_tokens)))

    @classmethod
    def _phrase_overlap(cls, first: str, second: str) -> float:
        first_phrases = cls._phrase_set(first)
        second_phrases = cls._phrase_set(second)
        if not first_phrases or not second_phrases:
            return 0.0
        return len(first_phrases & second_phrases) / max(1, min(len(first_phrases), len(second_phrases)))

    @staticmethod
    def _set_containment(first: set[str], second: set[str]) -> float:
        if not first or not second:
            return 0.0
        return len(first & second) / max(1, min(len(first), len(second)))

    @classmethod
    def _shared_terms_from_profiles(cls, first: ConceptProfile, second: ConceptProfile) -> list[str]:
        terms = sorted(first.concept_terms & second.concept_terms)
        return [term for term in terms if term not in cls._low_value_domain_terms()][:12]

    @classmethod
    def _shared_phrases_from_profiles(cls, first: ConceptProfile, second: ConceptProfile) -> list[str]:
        phrases = sorted(first.key_phrases & second.key_phrases, key=lambda value: (-len(value), value))
        return phrases[:12]

    @classmethod
    def _shared_terms(cls, first: str, second: str) -> list[str]:
        terms = sorted(cls._tokens(first) & cls._tokens(second))
        return [term for term in terms if term not in cls._low_value_domain_terms()][:12]

    @classmethod
    def _shared_phrases(cls, first: str, second: str) -> list[str]:
        phrases = sorted(cls._phrase_set(first) & cls._phrase_set(second), key=lambda value: (-len(value), value))
        return phrases[:10]

    @classmethod
    def _phrase_set(cls, text: str) -> set[str]:
        return ConceptExtractor.phrases(text)

    @staticmethod
    def _tokens_in_order(text: str) -> list[str]:
        return ConceptExtractor.tokens_in_order(text)

    @staticmethod
    def _tokens(text: str) -> set[str]:
        return ConceptExtractor.tokens(text)

    @staticmethod
    def _is_generic_token(token: str) -> bool:
        return ConceptExtractor.is_generic_token(token)

    @staticmethod
    def _stop_words() -> set[str]:
        return ConceptExtractor.stop_words()

    @staticmethod
    def _low_value_domain_terms() -> set[str]:
        return ConceptExtractor.low_value_domain_terms()

    @staticmethod
    def _question_id(question: Question, document_filename: str | None = None) -> str:
        source = question.metadata.get("document_filename") or document_filename or question.metadata.get("source_file") or "document"
        return f"{source}:Q{question.question_number}"

    @staticmethod
    def _question_text(question: Question) -> str:
        return question.metadata.get("clean_text") or question.full_text() or question.raw_text or ""

    @staticmethod
    def _statement_text(question: Question) -> str:
        # Prefer the cleaned stem/body after QuestionCleaner. It excludes options
        # and removes page/header noise better than the parser's early metadata.
        text = question.full_text() or ""
        if text.strip():
            return text
        return question.metadata.get("text_without_options") or question.raw_text or ""

    @staticmethod
    def _normalise_text(text: str) -> str:
        text = re.sub(r"\s+", " ", (text or "").lower()).strip()
        return text

    @staticmethod
    def _preview(text: str, limit: int = 800) -> str:
        text = " ".join((text or "").split())
        return text[:limit]

    @staticmethod
    def _clamp(value: float) -> float:
        return max(0.0, min(1.0, float(value)))

    @staticmethod
    def _evidence_summary(terms: Sequence[str], phrases: Sequence[str], option_signal: _OptionSignal) -> str:
        parts = []
        if option_signal.score > 0 and option_signal.label:
            if option_signal.signal_kind == "fragment":
                parts.append(f"fact/statement fragment overlap={option_signal.score:.2f}")
            else:
                parts.append(f"option {option_signal.label} overlap={option_signal.score:.2f}")
            if option_signal.option_text:
                parts.append("clue: " + option_signal.option_text[:120])
        if phrases:
            parts.append("phrases: " + ", ".join(phrases[:4]))
        if terms:
            parts.append("terms: " + ", ".join(terms[:8]))
        return "; ".join(parts)
