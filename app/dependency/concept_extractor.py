from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Sequence, Set

from app.models.question import Question


@dataclass(frozen=True)
class ConceptProfile:
    """Structured, deterministic representation of one parsed question.

    The profile is intentionally lightweight and does not call an LLM. It is
    used to build a reviewable candidate graph before Gemini is asked to reason
    about the strongest pairs.
    """

    question_number: int
    page_number: int
    text: str
    stem_text: str
    option_text: str
    options: Dict[str, str]
    concept_terms: Set[str] = field(default_factory=set)
    key_phrases: Set[str] = field(default_factory=set)
    clue_fragments: List[str] = field(default_factory=list)
    option_fragments: List[str] = field(default_factory=list)
    statement_fragments: List[str] = field(default_factory=list)
    formulas: Set[str] = field(default_factory=set)
    question_intent: str = "general"

    @property
    def all_fragments(self) -> List[str]:
        return list(dict.fromkeys([*self.clue_fragments, *self.option_fragments, *self.statement_fragments]))

    def compact_summary(self, max_terms: int = 18, max_phrases: int = 10) -> str:
        terms = ", ".join(sorted(self.concept_terms)[:max_terms]) or "none"
        phrases = ", ".join(sorted(self.key_phrases, key=lambda v: (-len(v), v))[:max_phrases]) or "none"
        return f"intent={self.question_intent}; terms={terms}; phrases={phrases}"


class ConceptExtractor:
    """Extract concepts, statements, options, and clue fragments from questions.

    This is a deterministic alternative to AI-first parsing. It prepares the
    information the dependency detector and LLM reviewer need for higher
    accuracy: exact clue fragments, technical terms, and shared phrases.
    """

    FACT_VERB_PATTERN = re.compile(
        r"\b(is|are|was|were|has|have|contains?|consists?|includes?|forms?|helps?|called|known|located|classified|"
        r"synthesi[sz]es?|transported?|moves?|divides?|bears?|possess(?:es)?|responds?|developed|found)\b",
        re.IGNORECASE,
    )
    FORMULA_PATTERN = re.compile(r"\b[A-Za-z][A-Za-z0-9]*\s*[=→+\-*/]\s*[A-Za-z0-9()]+(?:\s*[+\-*/]\s*[A-Za-z0-9()]+)*")
    STATEMENT_MARKER_PATTERN = re.compile(r"(?=(?:^|\s)\(([A-Ea-e])\)\s+)")

    def build_profile(self, question: Question) -> ConceptProfile:
        text = self._question_text(question)
        stem_text = self._stem_text(question)
        options = {str(key): self._clean(value) for key, value in (question.options or {}).items() if self._clean(value)}
        option_text = " ".join(options.values())

        option_fragments = [self._clip(value, 260) for value in options.values() if self._useful_fragment(value)]
        statement_fragments = self._statement_fragments(stem_text)
        sentence_fragments = self._sentence_fragments(stem_text)
        formula_fragments = sorted(self._formulae(text))

        clue_fragments: List[str] = []
        for fragment in [*option_fragments, *statement_fragments, *sentence_fragments, *formula_fragments]:
            if self._useful_fragment(fragment):
                clue_fragments.append(self._clip(fragment, 300))
        clue_fragments = list(dict.fromkeys(clue_fragments))[:24]

        concept_terms = self.tokens(text)
        key_phrases = self.phrases(text)
        formulas = self._formulae(text)
        intent = self._question_intent(stem_text)

        return ConceptProfile(
            question_number=question.question_number,
            page_number=question.page_number,
            text=text,
            stem_text=stem_text,
            option_text=option_text,
            options=options,
            concept_terms=concept_terms,
            key_phrases=key_phrases,
            clue_fragments=clue_fragments,
            option_fragments=option_fragments,
            statement_fragments=statement_fragments,
            formulas=formulas,
            question_intent=intent,
        )

    @classmethod
    def tokens(cls, text: str) -> Set[str]:
        return set(cls.tokens_in_order(text))

    @classmethod
    def tokens_in_order(cls, text: str, keep_low_value: bool = False) -> List[str]:
        stop_words = cls.stop_words()
        low_value = cls.low_value_domain_terms()
        raw = re.findall(r"[A-Za-z][A-Za-z0-9+-]*|[0-9]+", (text or "").lower())
        tokens: List[str] = []
        for token in raw:
            token = token.strip(".-_+")
            if len(token) <= 2:
                continue
            if token in stop_words:
                continue
            if cls.is_generic_token(token):
                continue
            if token in low_value and not keep_low_value:
                continue
            tokens.append(token)
        return tokens

    @classmethod
    def phrases(cls, text: str) -> Set[str]:
        ordered = cls.tokens_in_order(text)
        low_value = cls.low_value_domain_terms()
        phrases: Set[str] = set()
        for n in (2, 3, 4):
            if len(ordered) < n:
                continue
            for index in range(len(ordered) - n + 1):
                phrase_tokens = ordered[index : index + n]
                if all(token in low_value for token in phrase_tokens):
                    continue
                phrases.add(" ".join(phrase_tokens))
        return phrases

    @classmethod
    def overlap_score(cls, source_fragment: str, target_text: str) -> tuple[float, List[str], List[str]]:
        """Return clue-fragment overlap with evidence terms and phrases."""

        source_terms = cls.tokens(source_fragment)
        target_terms = cls.tokens(target_text)
        source_phrases = cls.phrases(source_fragment)
        target_phrases = cls.phrases(target_text)

        if not source_terms or not target_terms:
            return 0.0, [], []

        shared_terms = sorted(source_terms & target_terms)
        shared_phrases = sorted(source_phrases & target_phrases, key=lambda value: (-len(value), value))
        token_containment = len(shared_terms) / max(1, min(len(source_terms), len(target_terms)))
        source_containment = len(shared_terms) / max(1, len(source_terms))
        phrase_strength = 0.0
        if source_phrases and target_phrases:
            phrase_strength = len(shared_phrases) / max(1, min(len(source_phrases), len(target_phrases), 4))

        normalised_source = cls.normalise_text(source_fragment)
        normalised_target = cls.normalise_text(target_text)
        exact = 0.0
        if len(normalised_source) >= 18 and normalised_source in normalised_target:
            exact = 1.0

        score = max(exact, 0.42 * token_containment + 0.28 * source_containment + 0.30 * min(1.0, phrase_strength))
        if len(shared_terms) < 2 and not shared_phrases:
            score *= 0.45
        return round(min(1.0, score), 4), shared_terms[:12], shared_phrases[:8]

    @staticmethod
    def normalise_text(text: str) -> str:
        return re.sub(r"\s+", " ", (text or "").lower()).strip()

    @staticmethod
    def is_generic_token(token: str) -> bool:
        token = (token or "").strip().lower()
        if token in {"true", "false", "correct", "incorrect", "only", "both"}:
            return True
        if token.isdigit() and len(token) <= 2:
            return True
        if token in {"a", "b", "c", "d", "e", "i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x", "xi", "xii"}:
            return True
        # Match-list/table labels and answer codes are generic: List-I, A-II, B-IV.
        if re.fullmatch(r"list-?[ivx]+", token):
            return True
        if re.fullmatch(r"[a-e]-?[ivx]+", token):
            return True
        if re.fullmatch(r"[a-e][0-9]+", token):
            return True
        return False

    @staticmethod
    def stop_words() -> Set[str]:
        return {
            "a", "an", "and", "are", "as", "be", "been", "being", "but", "by", "can", "choose", "correct",
            "each", "for", "from", "given", "has", "have", "having", "in", "into", "is", "it", "its",
            "may", "not", "of", "on", "one", "or", "paper", "question", "select", "statement", "statements", "the",
            "their", "them", "these", "this", "that", "those", "to", "was", "were", "which", "with", "within",
            "wrt", "following", "option", "options", "true", "false", "match", "matched", "list", "answer",
            "answers", "below", "most", "appropriate", "light", "above", "identify", "read", "regarding",
            "labelled", "label", "labels", "assertion", "reason", "type", "types", "column", "pair", "pairs",
            "shown", "called", "known", "like", "respect", "respectively", "sequence", "events", "features",
            "feature", "functions", "function", "include", "includes", "including", "number", "how", "do", "does",
            "did", "while", "about", "typically", "organism", "organisms", "will", "would", "could", "should",
            "present", "absent", "very", "also", "all", "any", "some", "using", "used", "via", "through",
            "only", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "first", "second",
            "explain", "describe", "find", "based", "basis", "basis", "developed", "procedure",
        }

    @staticmethod
    def low_value_domain_terms() -> Set[str]:
        return {
            "cell", "cells", "cellular", "structure", "structures", "molecule", "molecules", "protein", "proteins",
            "membrane", "system", "process", "activity", "activities", "formed", "forms", "group", "groups",
            "living", "nonliving", "different", "similar", "component", "components", "organised", "organization",
            "organisation", "ncert", "neet", "paper", "exam", "biology", "biological", "organism", "organisms", "list-i", "list-ii", "list-iii", "list-iv",
        }

    def _question_text(self, question: Question) -> str:
        return self._clean(question.metadata.get("clean_text") or question.full_text() or question.raw_text or "")

    def _stem_text(self, question: Question) -> str:
        text = question.full_text() or question.metadata.get("text_without_options") or question.raw_text or ""
        return self._clean(text)

    @staticmethod
    def _clean(text: str) -> str:
        return re.sub(r"\s+", " ", (text or "").strip())

    def _statement_fragments(self, text: str) -> List[str]:
        if not text:
            return []
        fragments: List[str] = []
        matches = list(re.finditer(r"\(([A-Ea-e])\)\s*", text))
        for index, match in enumerate(matches):
            start = match.end()
            end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
            fragment = self._clean(text[start:end])
            if self._useful_fragment(fragment):
                fragments.append(self._clip(fragment, 260))
        return list(dict.fromkeys(fragments))[:12]

    def _sentence_fragments(self, text: str) -> List[str]:
        fragments: List[str] = []
        # Split conservatively; PDF extraction often removes full stops, so also
        # split before option/statement labels when present.
        chunks = re.split(r"(?<=[.;?!])\s+|\s+(?=\([A-Ea-e]\)\s+)", text or "")
        for chunk in chunks:
            chunk = self._clean(chunk)
            if not self._useful_fragment(chunk):
                continue
            if self.FACT_VERB_PATTERN.search(chunk) or len(self.tokens(chunk)) >= 4:
                fragments.append(self._clip(chunk, 260))
        return list(dict.fromkeys(fragments))[:12]

    def _formulae(self, text: str) -> Set[str]:
        formulas: Set[str] = set()
        for match in self.FORMULA_PATTERN.finditer(text or ""):
            value = self._clean(match.group(0))
            lowered = value.lower()
            # Do not treat match-the-column labels/codes as formulas.
            if re.fullmatch(r"(?:list-?[ivx]+|[a-e]-?[ivx]+)", lowered):
                continue
            formulas.add(value)
        return formulas

    def _question_intent(self, text: str) -> str:
        lower = (text or "").lower()
        if "incorrect" in lower or "not correct" in lower or "false" in lower:
            return "find_incorrect_statement"
        if "match" in lower and "list" in lower:
            return "match_the_column"
        if "sequence" in lower or "order" in lower:
            return "sequence_ordering"
        if "assertion" in lower and "reason" in lower:
            return "assertion_reason"
        if "which" in lower or "identify" in lower or "choose" in lower:
            return "mcq_concept_selection"
        return "general"

    def _useful_fragment(self, text: str) -> bool:
        clean = self._clean(text)
        if len(clean) < 8:
            return False
        if len(self.tokens(clean)) < 2 and not self._formulae(clean):
            return False
        return True

    @staticmethod
    def _clip(text: str, limit: int = 260) -> str:
        text = re.sub(r"\s+", " ", (text or "").strip())
        return text[:limit]
