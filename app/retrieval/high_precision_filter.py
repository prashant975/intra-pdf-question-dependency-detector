from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple

from app.dependency.concept_extractor import ConceptExtractor, ConceptProfile
from app.models.question import Question
from app.retrieval.intra_paper_detector import IntraPaperMatch


@dataclass(frozen=True)
class _Fragment:
    text: str
    kind: str  # stem, statement, option
    label: str = ""
    trusted: bool = True


@dataclass(frozen=True)
class _Decision:
    keep: bool
    score: float = 0.0
    category: str = ""
    reason: str = ""
    terms: Tuple[str, ...] = ()
    phrases: Tuple[str, ...] = ()


class HighPrecisionIntraPaperFilter:
    """Conservative PDF-only filter for intra-paper hint matches.

    The broad detector can find many same-chapter similarities.  This filter
    keeps only pairs where one question repeats a usable fact, definition,
    entity-property relation, match-table row, or sequence clue that could
    materially help solve a different question.

    It does not use any external verified file, JSON mapping, or hard-coded
    question pairs. If an answer key exists inside the same PDF, it is used only
    to down-weight clear distractor options; statement/table text is still
    evaluated directly.
    """

    # Terms that often make pairs look similar but rarely solve each other by
    # themselves.  They are still allowed as supporting terms when a real focal
    # entity or repeated phrase is present.
    GENERIC_HIGH_PRECISION_TERMS = {
        "active", "transport", "diffusion", "simple", "facilitated", "osmosis", "concentration",
        "gradient", "atp", "carrier", "using", "across", "membrane", "plasma", "cell", "cells", "cellular",
        "statement", "statements", "correct", "incorrect", "option", "options", "choose", "identify",
        "function", "functions", "present", "absent", "found", "formed", "part", "single", "outer", "inner",
        "circular", "than", "observed", "active", "simple", "facilitated", "endoplasmic", "reticulum",
        "golgi", "complex", "apparatus", "mitochondria", "chloroplasts", "chloroplast", "bacterial", "dna", "nucleus", "across", "space",
    }

    ENTITY_BLACKLIST = {
        "cell", "cells", "cellular", "membrane", "plasma", "protein", "proteins", "statement",
        "statements", "option", "options", "question", "list", "plant", "animal", "bacterial",
        "eukaryotic", "prokaryotic", "prokaryotes", "nucleus", "cytoplasm", "mitochondria",
        "chloroplasts", "outer", "inner", "single", "other", "various", "many", "active",
        "transport", "diffusion", "synthesis", "site", "material", "wall", "atp", "carrier",
        "facilitated", "simple", "osmosis", "concentration", "gradient", "chromosome", "centromere",
        "metacentric", "acrocentric", "observed", "found", "bacterial", "nuclear", "circular", "than",
        "part", "endoplasmic", "reticulum", "golgi", "complex", "apparatus", "nucleus", "dna", "chloroplast", "across", "space",
    }

    def __init__(
        self,
        min_score: float = 0.74,
        max_matches: int | None = None,
        collapse_near_duplicate_focal_links: bool = False,
        answer_reuse_only: bool = False,
    ) -> None:
        self.min_score = min_score
        self.max_matches = max_matches
        self.collapse_near_duplicate_focal_links = collapse_near_duplicate_focal_links
        # most_relatable mode: keep only answer-bearing fact reuse, not same-entity/topic reuse.
        self.answer_reuse_only = answer_reuse_only
        self.extractor = ConceptExtractor()

    def filter(self, questions: Sequence[Question], matches: Sequence[IntraPaperMatch]) -> List[IntraPaperMatch]:
        question_by_number = {int(question.question_number): question for question in questions}
        profiles = {int(question.question_number): self.extractor.build_profile(question) for question in questions}
        document_frequency = self._document_frequency(profiles.values())

        selected: List[tuple[IntraPaperMatch, _Decision]] = []
        for match in matches:
            source = question_by_number.get(int(match.source_question_number))
            target = question_by_number.get(int(match.target_question_number))
            if source is None or target is None:
                continue
            decision = self._decide(match, source, target, profiles[source.question_number], profiles[target.question_number], document_frequency)
            if not decision.keep or decision.score < self.min_score:
                continue
            self._apply_decision(match, decision)
            selected.append((match, decision))

        selected.sort(key=lambda item: (item[1].score, item[0].similarity, item[0].risk_score), reverse=True)
        if self.collapse_near_duplicate_focal_links:
            selected = self._collapse_focal_duplicates(selected)
        if self.max_matches is not None:
            selected = selected[: self.max_matches]
        return [match for match, _ in selected]

    def _decide(
        self,
        match: IntraPaperMatch,
        source_question: Question,
        target_question: Question,
        source_profile: ConceptProfile,
        target_profile: ConceptProfile,
        document_frequency: Counter[str],
    ) -> _Decision:
        shared_terms = self._shared_content_terms(source_profile, target_profile)
        shared_phrases = self._shared_phrases(source_profile, target_profile)
        rare_shared_terms = tuple(term for term in shared_terms if document_frequency.get(term, 99) <= 3)
        source_focal = self._focal_terms(source_question, source_profile, document_frequency)
        target_focal = self._focal_terms(target_question, target_profile, document_frequency)
        shared_focal = tuple(sorted((source_focal & target_profile.concept_terms) | (target_focal & source_profile.concept_terms)))

        best_score, best_terms, best_phrases, best_kind = self._best_trusted_fragment_overlap(source_question, target_question, source_profile, target_profile)
        evidence_terms = tuple(dict.fromkeys([*best_terms, *shared_focal, *rare_shared_terms, *shared_terms]))[:12]
        evidence_phrases = tuple(dict.fromkeys([*best_phrases, *shared_phrases]))[:8]

        if self._looks_generic_only(evidence_terms, evidence_phrases, shared_focal):
            return _Decision(False, reason="generic process/topic overlap only", terms=evidence_terms, phrases=evidence_phrases)

        useful_terms = [
            term for term in evidence_terms
            if term not in self.GENERIC_HIGH_PRECISION_TERMS
            and term not in ConceptExtractor.low_value_domain_terms()
            and term not in self.ENTITY_BLACKLIST
        ]
        useful_phrases = [phrase for phrase in evidence_phrases if not self._generic_phrase(phrase)]
        shared_focal_set = set(shared_focal)
        answer_bearing_categories = {"direct_fact_reuse", "near_direct_fact_reuse", "entity_fact_reuse", "match_table_entity_reuse", "shared_technical_phrase"}

        if (source_question.metadata.get("answer_key_multiple_options") or target_question.metadata.get("answer_key_multiple_options")) and not shared_focal and best_score < 0.94:
            return _Decision(False, reason="multi-answer key; conservative high-precision rejection", terms=evidence_terms, phrases=evidence_phrases)

        score = 0.0
        category = ""
        reason_bits: List[str] = []

        # Very strong: one statement/table row/valid option is directly repeated.
        if best_score >= 0.92 and (len(evidence_terms) >= 3 or evidence_phrases):
            score = max(score, 0.95)
            category = "direct_fact_reuse"
            reason_bits.append(f"direct repeated fact/statement overlap={best_score:.2f}")
        elif best_score >= 0.68 and (
            shared_focal
            or len(rare_shared_terms) >= 3
            or (evidence_phrases and len(evidence_terms) >= 4)
        ):
            score = max(score, 0.88)
            category = "near_direct_fact_reuse"
            reason_bits.append(f"near-direct repeated fact/statement overlap={best_score:.2f}")
        elif best_score >= 0.74 and evidence_phrases and len(useful_terms) >= 2:
            score = max(score, 0.86)
            category = "near_direct_fact_reuse"
            reason_bits.append(f"near-direct repeated multi-term fact overlap={best_score:.2f}")
        elif best_score >= 0.62 and evidence_phrases and len(useful_terms) >= 3:
            score = max(score, 0.84)
            category = "near_direct_fact_reuse"
            reason_bits.append(f"near-direct repeated multi-term fact overlap={best_score:.2f}")
        elif best_score >= 0.58 and shared_focal and (
            len([term for term in useful_terms if term not in shared_focal]) >= 1
            or (useful_phrases and len(useful_terms) >= 2)
        ):
            score = max(score, 0.82)
            category = "entity_fact_reuse"
            reason_bits.append(f"same entity with repeated fact fragment overlap={best_score:.2f}")

        # Broad/high mode may keep same-entity + property/function clues.
        # most_relatable mode rejects these because they are often just same-topic
        # questions, not answer-bearing repetitions.
        property_terms = [term for term in useful_terms if term not in shared_focal_set]
        if (
            not self.answer_reuse_only
            and shared_focal
            and len(property_terms) >= 1
            and (len(evidence_terms) >= 3 or evidence_phrases)
        ):
            if match.similarity >= 0.32 or match.concept_overlap >= 0.25 or best_score >= 0.28:
                entity_score = 0.80 if best_score < 0.58 else 0.86
                score = max(score, entity_score)
                category = category or "same_entity_property_reuse"
                reason_bits.append("same focal entity plus repeated property/function terms")

        # Match-table rows are often parsed imperfectly; allow an entity + one
        # descriptor when at least one side is a match-the-column question.
        if shared_focal and len(evidence_terms) >= 2 and (
            source_profile.question_intent == "match_the_column" or target_profile.question_intent == "match_the_column"
        ):
            descriptor_terms = [term for term in useful_terms if term not in shared_focal_set]
            # In most_relatable mode, a match-table hit must carry a richer
            # answer-bearing row/descriptor, not just entity + one property.
            min_useful_terms = 3 if self.answer_reuse_only else 2
            if len(useful_terms) >= min_useful_terms and (descriptor_terms or shared_focal or useful_phrases):
                score = max(score, 0.78)
                category = category or "match_table_entity_reuse"
                reason_bits.append("match-table entity/descriptor repeated")

        # Phrase-level fact reuse, but not if it is just the same generic exam
        # wording or answer-code pattern.
        if useful_phrases and len(useful_terms) >= 3:
            score = max(score, 0.76)
            category = category or "shared_technical_phrase"
            reason_bits.append("shared technical phrase with supporting terms")

        # Without a focal entity, keep only very explicit multi-term fact reuse.
        if not shared_focal and score < 0.90 and not (
            (best_score >= 0.74 and len(useful_terms) >= 2 and useful_phrases)
            or (best_kind == "option-option" and best_score >= 0.80 and len(evidence_terms) >= 5 and useful_phrases)
            or (useful_phrases and len(useful_terms) >= 3 and best_score >= 0.30)
        ):
            return _Decision(False, reason="no focal entity and insufficient direct fact reuse", terms=evidence_terms, phrases=evidence_phrases)

        # Answer-choice-only overlaps are too noisy unless they are near-exact,
        # trusted, multi-term statement options such as repeated true/false facts.
        if best_kind == "option-option" and not shared_focal and not (best_score >= 0.80 and len(evidence_terms) >= 5 and useful_phrases):
            return _Decision(False, reason="answer-option-only overlap", terms=evidence_terms, phrases=evidence_phrases)

        # Prevent classic same-topic false positives: two questions share a type
        # or class name, but no repeated property/fact is available.
        if category != "match_table_entity_reuse" and not evidence_phrases and len(property_terms) == 0 and score < 0.90:
            return _Decision(False, reason="same topic without solving fact", terms=evidence_terms, phrases=evidence_phrases)

        if score <= 0:
            return _Decision(False, reason="below high-precision clue rules", terms=evidence_terms, phrases=evidence_phrases)

        if self.answer_reuse_only:
            # Reject relations that are merely same entity / same organelle / same topic.
            if category == "same_entity_property_reuse":
                return _Decision(False, reason="same entity/property only; not answer-bearing reuse", terms=evidence_terms, phrases=evidence_phrases)
            if category == "match_table_entity_reuse" and len(useful_terms) < 3 and not useful_phrases:
                return _Decision(False, reason="match-table entity only; descriptor too thin", terms=evidence_terms, phrases=evidence_phrases)
            if category not in answer_bearing_categories:
                return _Decision(False, reason="not an answer-bearing fact reuse", terms=evidence_terms, phrases=evidence_phrases)

        reason = "; ".join(dict.fromkeys(reason_bits))
        return _Decision(True, round(score, 4), category, reason, evidence_terms, evidence_phrases)

    def _apply_decision(self, match: IntraPaperMatch, decision: _Decision) -> None:
        match.risk_score = max(float(match.risk_score or 0.0), decision.score)
        match.final_score = match.risk_score
        match.deterministic_risk_score = match.risk_score
        match.status = "High Precision: likely question-to-question clue"
        if decision.category:
            match.clue_type = decision.category
        if decision.reason:
            original = match.reason or ""
            match.reason = f"{decision.reason}. Original signal: {original}" if original else decision.reason
        merged_terms = list(dict.fromkeys([*decision.terms, *getattr(match, "evidence_terms", [])]))[:12]
        merged_phrases = list(dict.fromkeys([*decision.phrases, *getattr(match, "evidence_phrases", [])]))[:10]
        match.evidence_terms = merged_terms
        match.evidence_phrases = merged_phrases
        pieces = []
        if merged_phrases:
            pieces.append("phrases: " + ", ".join(merged_phrases[:4]))
        if merged_terms:
            pieces.append("terms: " + ", ".join(merged_terms[:8]))
        if decision.category:
            pieces.append("precision_rule: " + decision.category)
        if pieces:
            match.evidence_summary = "; ".join(pieces)

    def _collapse_focal_duplicates(self, selected: List[tuple[IntraPaperMatch, _Decision]]) -> List[tuple[IntraPaperMatch, _Decision]]:
        """Avoid reporting too many links from the same repeated entity cluster.

        A question can still appear in several matches if each match has a
        distinct clue.  We collapse only lower-scoring links that share the same
        exact focal evidence and one endpoint.
        """
        kept: List[tuple[IntraPaperMatch, _Decision]] = []
        seen_endpoint_focal: set[tuple[int, str]] = set()
        for match, decision in selected:
            focal_terms = [term for term in decision.terms if term not in self.GENERIC_HIGH_PRECISION_TERMS]
            # Use only clear focal terms, not descriptors such as colourless.
            focal_terms = [term for term in focal_terms if term not in {"colourless", "pigments", "enzymes", "bound", "vesicles", "shape", "motility", "proteinaceous"}]
            if not focal_terms:
                kept.append((match, decision))
                continue
            focal = focal_terms[0]
            endpoints = [int(match.source_question_number), int(match.target_question_number)]
            # Do not collapse high-confidence direct fact reuses.
            if decision.score >= 0.88:
                kept.append((match, decision))
                continue
            key_hit = False
            for endpoint in endpoints:
                key = (endpoint, focal)
                if key in seen_endpoint_focal:
                    key_hit = True
                    break
            if key_hit:
                continue
            for endpoint in endpoints:
                seen_endpoint_focal.add((endpoint, focal))
            kept.append((match, decision))
        return kept

    def _best_trusted_fragment_overlap(
        self,
        source_question: Question,
        target_question: Question,
        source_profile: ConceptProfile,
        target_profile: ConceptProfile,
    ) -> tuple[float, tuple[str, ...], tuple[str, ...], str]:
        source_fragments = self._fragments(source_question, source_profile)
        target_fragments = self._fragments(target_question, target_profile)
        best: tuple[float, tuple[str, ...], tuple[str, ...], str] = (0.0, (), (), "")
        for source_fragment in source_fragments:
            for target_fragment in target_fragments:
                score, terms, phrases = ConceptExtractor.overlap_score(source_fragment.text, target_fragment.text)
                if score <= 0:
                    continue
                # Untrusted options can still provide weak context, but not a high
                # precision clue.
                if not source_fragment.trusted or not target_fragment.trusted:
                    score *= 0.35
                kind = f"{source_fragment.kind}-{target_fragment.kind}"
                # Statement/table/stem repetitions are more reliable than pure
                # answer-option repetitions.
                if kind == "option-option":
                    score *= 0.82
                if score > best[0]:
                    best = (round(min(1.0, score), 4), tuple(terms), tuple(phrases), kind)
        return best

    def _fragments(self, question: Question, profile: ConceptProfile) -> List[_Fragment]:
        fragments: List[_Fragment] = []
        if profile.stem_text:
            fragments.append(_Fragment(profile.stem_text, "stem", trusted=True))
        for fragment in profile.statement_fragments:
            fragments.append(_Fragment(fragment, "statement", trusted=True))
        trusted_labels = self._trusted_option_labels(question, profile)
        for label, text in (question.options or {}).items():
            clean = " ".join((text or "").split())
            if not clean:
                continue
            trusted = str(label) in trusted_labels if trusted_labels is not None else True
            fragments.append(_Fragment(clean, "option", label=str(label), trusted=trusted))
        return fragments

    def _trusted_option_labels(self, question: Question, profile: ConceptProfile) -> set[str] | None:
        answer_key_available = bool(question.metadata.get("answer_key_available"))
        correct = {str(label) for label in question.metadata.get("correct_options", [])}
        if not answer_key_available or not correct:
            return None
        labels = {str(label) for label in (question.options or {}).keys()}
        if profile.question_intent == "find_incorrect_statement":
            # In incorrect-statement questions, the non-answer options normally
            # represent true/correct statements and are useful as clues.
            return labels - correct
        return correct

    def _shared_content_terms(self, first: ConceptProfile, second: ConceptProfile) -> tuple[str, ...]:
        terms = sorted((first.concept_terms & second.concept_terms) - ConceptExtractor.low_value_domain_terms())
        return tuple(term for term in terms if not ConceptExtractor.is_generic_token(term))

    def _shared_phrases(self, first: ConceptProfile, second: ConceptProfile) -> tuple[str, ...]:
        phrases = sorted(first.key_phrases & second.key_phrases, key=lambda value: (-len(value), value))
        return tuple(phrase for phrase in phrases if not self._generic_phrase(phrase))

    def _document_frequency(self, profiles: Iterable[ConceptProfile]) -> Counter[str]:
        counts: Counter[str] = Counter()
        for profile in profiles:
            counts.update(profile.concept_terms)
        return counts

    def _focal_terms(self, question: Question, profile: ConceptProfile, document_frequency: Counter[str]) -> set[str]:
        text = profile.stem_text or profile.text
        terms: set[str] = set()

        # Short/specific answer options often contain the concept being asked for.
        for option_text in (question.options or {}).values():
            option_terms = ConceptExtractor.tokens(option_text)
            if 1 <= len(option_terms) <= 3:
                terms.update(option_terms)

        lower = (text or "").lower()
        focus_patterns = [
            r"functions? of\s+([a-z][a-z\- ]{3,40}?)(?:\s+in\b|\s+w\.r\.t|\s+are\b|\?|\.|;|$)",
            r"regarding\s+(?:the\s+)?([a-z][a-z\- ]{3,40}?)(?:\.|;|\?|$)",
            r"about\s+(?:the\s+)?([a-z][a-z\- ]{3,40}?)(?:\s+is\b|\.|;|\?|$)",
            r"the\s+([a-z][a-z\- ]{3,35}?)(?:\s*;|\s+is\b|\s+are\b)",
            r"in\s+([a-z][a-z\- ]{3,35}?),",
        ]
        for pattern in focus_patterns:
            for match in re.findall(pattern, lower):
                terms.update(ConceptExtractor.tokens(match))

        # Match-the-column questions are lists of entity-definition pairs; rare
        # terms inside them are likely focal row entries.
        if profile.question_intent == "match_the_column":
            for term in profile.concept_terms:
                if document_frequency.get(term, 99) <= 4:
                    terms.add(term)

        # Keep rare/technical terms and remove generic descriptors.
        filtered = {
            term
            for term in terms
            if term not in self.ENTITY_BLACKLIST
            and term not in self.GENERIC_HIGH_PRECISION_TERMS
            and term not in ConceptExtractor.low_value_domain_terms()
            and document_frequency.get(term, 99) <= 5
            and len(term) >= 4
        }
        return filtered

    def _looks_generic_only(self, terms: Sequence[str], phrases: Sequence[str], shared_focal: Sequence[str]) -> bool:
        if shared_focal:
            return False
        if phrases:
            # Technical phrases can rescue a pair if at least one phrase contains a
            # non-generic token.
            for phrase in phrases:
                if not self._generic_phrase(phrase):
                    return False
        content = [term for term in terms if term]
        if not content:
            return True
        return all(term in self.GENERIC_HIGH_PRECISION_TERMS or term in ConceptExtractor.low_value_domain_terms() for term in content)

    def _generic_phrase(self, phrase: str) -> bool:
        tokens = ConceptExtractor.tokens(phrase)
        if not tokens:
            return True
        return all(token in self.GENERIC_HIGH_PRECISION_TERMS or token in ConceptExtractor.low_value_domain_terms() for token in tokens)
