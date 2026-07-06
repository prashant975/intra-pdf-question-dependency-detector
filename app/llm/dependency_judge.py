from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence

from app.llm.client import ChatLLMClient, JSONChatClient, LLMConfig
from app.llm.prompt import INTRA_DEPENDENCY_SYSTEM_PROMPT, build_intra_dependency_user_prompt
from app.retrieval.intra_paper_detector import IntraPaperMatch


@dataclass
class LLMReviewSummary:
    enabled: bool
    provider: str
    model: str
    reviewed_pairs: int = 0
    confirmed_pairs: int = 0
    rejected_pairs: int = 0
    failed_pairs: int = 0
    fallback_pairs: int = 0
    confidence_threshold: float = 0.60
    review_limit: int = 20

    def to_dict(self) -> Dict[str, Any]:
        return {
            "llm_review_enabled": self.enabled,
            "llm_provider": self.provider,
            "llm_model": self.model,
            "llm_reviewed_pairs": self.reviewed_pairs,
            "llm_confirmed_pairs": self.confirmed_pairs,
            "llm_rejected_pairs": self.rejected_pairs,
            "llm_failed_pairs": self.failed_pairs,
            "llm_fallback_pairs": self.fallback_pairs,
            "llm_confidence_threshold": self.confidence_threshold,
            "llm_review_limit": self.review_limit,
            # Alias names used by the CLI/UI table copy.
            "candidate_pairs_reviewed_by_llm": self.reviewed_pairs,
            "candidate_pairs_accepted_by_llm": self.confirmed_pairs,
            "candidate_pairs_rejected_by_llm": self.rejected_pairs,
            "candidate_pairs_failed_by_llm": self.failed_pairs,
            "candidate_pairs_reviewed_by_heuristic_fallback": self.fallback_pairs,
        }


class LLMQuestionDependencyJudge:
    """Second-stage LLM verifier for intra-PDF dependency candidates.

    The deterministic detector still creates candidate pairs. The LLM only
    reviews those pairs and decides whether the relation is actually useful for
    solving another question. If the API fails, a deterministic heuristic
    fallback can keep the program functional and mark the report accordingly.
    """

    ACCEPTED_VERDICTS = {"strong_dependency", "possible_dependency"}

    def __init__(
        self,
        config: LLMConfig | None = None,
        client: JSONChatClient | None = None,
        confidence_threshold: float = 0.60,
        fail_open: bool = False,
        fallback_to_heuristic: bool | None = None,
    ):
        self.config = config or LLMConfig()
        provider = str(self.config.provider).strip().lower()
        self.client = client or (None if provider == "heuristic" else ChatLLMClient(self.config))
        self.confidence_threshold = confidence_threshold
        self.fail_open = fail_open
        if fallback_to_heuristic is None:
            fallback_to_heuristic = os.getenv("LLM_FALLBACK_TO_HEURISTIC", "true").strip().lower() not in {
                "0",
                "false",
                "no",
                "off",
            }
        self.fallback_to_heuristic = bool(fallback_to_heuristic)

    def review_matches(
        self,
        matches: Sequence[IntraPaperMatch],
        max_pairs: int = 20,
        filter_results: bool = True,
    ) -> tuple[List[IntraPaperMatch], Dict[str, Any]]:
        selected = list(matches[: max(0, max_pairs)])
        accepted: List[IntraPaperMatch] = []
        reviewed_count = 0
        rejected_count = 0
        failed_count = 0
        fallback_count = 0
        last_error = ""

        # If the remote provider fails because of a missing/wrong key, bad quota,
        # or endpoint issue, do not keep making the same failing API call for all
        # pairs. Review the rest with the deterministic fallback and clearly mark
        # those rows in the report.
        primary_unavailable_error: Exception | None = None

        for match in selected:
            try:
                if primary_unavailable_error is not None and self.fallback_to_heuristic:
                    raise primary_unavailable_error
                judgment = self.review_match(match)
                reviewed_count += 1
                self._apply_judgment(match, judgment)
                if self._is_accepted(match):
                    accepted.append(match)
                else:
                    rejected_count += 1
            except Exception as exc:
                last_error = str(exc)[:500]
                if self.fallback_to_heuristic:
                    if primary_unavailable_error is None:
                        primary_unavailable_error = exc
                    fallback_count += 1
                    judgment = self._normalise_judgment(self._heuristic_judgment(match))
                    reviewed_count += 1
                    self._apply_judgment(match, judgment, fallback_error=exc)
                    if self._is_accepted(match):
                        accepted.append(match)
                    else:
                        rejected_count += 1
                else:
                    failed_count += 1
                    self._apply_failure(match, exc)
                    if self.fail_open:
                        accepted.append(match)

        accepted.sort(key=lambda item: item.final_score or item.risk_score, reverse=True)
        selected.sort(key=lambda item: item.final_score or item.risk_score, reverse=True)
        final_matches = accepted if filter_results else selected
        summary = LLMReviewSummary(
            enabled=True,
            provider=self.config.provider,
            model=self.config.model,
            reviewed_pairs=reviewed_count,
            confirmed_pairs=len(accepted),
            rejected_pairs=rejected_count,
            failed_pairs=failed_count,
            fallback_pairs=fallback_count,
            confidence_threshold=self.confidence_threshold,
            review_limit=max_pairs,
        ).to_dict()
        if last_error:
            summary["llm_last_error"] = last_error
        if fallback_count:
            summary["llm_fallback_note"] = (
                "The configured LLM could not review some pairs, so the offline heuristic fallback was used."
            )
        return final_matches, summary

    def review_match(self, match: IntraPaperMatch) -> Dict[str, Any]:
        provider = str(self.config.provider).strip().lower()
        if provider == "heuristic":
            return self._normalise_judgment(self._heuristic_judgment(match))
        if self.client is None:
            raise RuntimeError("LLM client is not configured")
        user_prompt = build_intra_dependency_user_prompt(match)
        judgment = self.client.complete_json(INTRA_DEPENDENCY_SYSTEM_PROMPT, user_prompt)
        return self._normalise_judgment(judgment)

    def _normalise_judgment(self, data: Dict[str, Any]) -> Dict[str, Any]:
        verdict = str(data.get("verdict", "unrelated")).strip().lower()
        if verdict not in {"strong_dependency", "possible_dependency", "same_topic_only", "unrelated"}:
            verdict = "unrelated"

        direction = str(data.get("direction", "none")).strip().lower()
        if direction not in {"source_to_target", "target_to_source", "bidirectional", "none"}:
            direction = "none"

        confidence = self._as_score(data.get("confidence", 0.0))
        revised_risk_score = self._as_score(data.get("revised_risk_score", confidence))
        rationale = " ".join(str(data.get("rationale", "")).split())[:500]

        shared_clues_raw = data.get("shared_clues", [])
        if isinstance(shared_clues_raw, list):
            shared_clues = [" ".join(str(item).split())[:160] for item in shared_clues_raw if str(item).strip()]
        elif shared_clues_raw:
            shared_clues = [" ".join(str(shared_clues_raw).split())[:160]]
        else:
            shared_clues = []

        return {
            "verdict": verdict,
            "direction": direction,
            "confidence": confidence,
            "revised_risk_score": revised_risk_score,
            "rationale": rationale,
            "shared_clues": shared_clues,
        }

    def _apply_judgment(self, match: IntraPaperMatch, judgment: Dict[str, Any], fallback_error: Exception | None = None) -> None:
        match.deterministic_risk_score = match.risk_score
        match.llm_checked = True
        match.llm_provider = self.config.provider
        match.llm_model = self.config.model
        match.llm_verdict = judgment["verdict"]
        match.llm_direction = judgment["direction"]
        match.llm_confidence = judgment["confidence"]
        match.llm_risk_score = judgment["revised_risk_score"]
        match.llm_reason = judgment["rationale"]
        match.llm_shared_clues = judgment["shared_clues"]
        match.llm_evidence_terms = judgment["shared_clues"] or getattr(match, "evidence_terms", [])
        match.llm_error = "" if fallback_error is None else str(fallback_error)[:500]
        match.llm_fallback_used = fallback_error is not None
        self._apply_direction_fields(match)

        if self._is_accepted(match):
            match.llm_is_dependency = True
            match.llm_relation_type = str(match.llm_verdict or "")
            match.risk_score = max(match.risk_score, float(match.llm_risk_score or 0.0))
            match.final_score = round(
                (0.30 * float(match.deterministic_risk_score or 0.0)) + (0.70 * float(match.llm_confidence or 0.0)),
                4,
            )
            label = "Strong" if match.llm_verdict == "strong_dependency" else "Possible"
            prefix = "Heuristic Fallback Confirmed" if fallback_error is not None else "LLM Confirmed"
            match.status = f"{prefix}: {label} Dependency"
            if match.llm_reason:
                match.reason = match.llm_reason
        else:
            match.llm_is_dependency = False
            match.llm_relation_type = str(match.llm_verdict or "")
            match.final_score = round(min(float(match.risk_score or 0.0), float(match.llm_confidence or 0.0) * 0.50), 4)
            prefix = "Heuristic Fallback Rejected" if fallback_error is not None else "LLM Rejected"
            match.status = f"{prefix}: same topic only / unrelated"
            if match.llm_reason:
                match.reason = match.llm_reason

    def _apply_failure(self, match: IntraPaperMatch, exc: Exception) -> None:
        match.deterministic_risk_score = match.risk_score
        match.llm_checked = True
        match.llm_provider = self.config.provider
        match.llm_model = self.config.model
        match.llm_is_dependency = False
        match.llm_verdict = "review_failed"
        match.llm_direction = "none"
        match.llm_confidence = 0.0
        match.llm_risk_score = match.risk_score
        match.llm_relation_type = "review_failed"
        match.llm_reason = ""
        match.llm_shared_clues = []
        match.llm_evidence_terms = []
        match.llm_error = str(exc)[:500]
        match.llm_fallback_used = False
        match.final_score = 0.0
        match.status = "LLM Review Failed"
        self._apply_direction_fields(match)

    def _apply_direction_fields(self, match: IntraPaperMatch) -> None:
        direction = (match.llm_direction or getattr(match, "deterministic_direction", "") or "none").strip().lower()
        if direction == "target_to_source":
            match.hint_question_number = match.target_question_number
            match.helped_question_number = match.source_question_number
            match.hint_text = match.target_text
            match.helped_text = match.source_text
            match.dependency_direction_label = "target_to_source"
        elif direction == "source_to_target":
            match.hint_question_number = match.source_question_number
            match.helped_question_number = match.target_question_number
            match.hint_text = match.source_text
            match.helped_text = match.target_text
            match.dependency_direction_label = "source_to_target"
        elif direction == "bidirectional":
            match.hint_question_number = match.source_question_number
            match.helped_question_number = match.target_question_number
            match.hint_text = match.source_text
            match.helped_text = match.target_text
            match.dependency_direction_label = "bidirectional"
        else:
            match.hint_question_number = match.source_question_number
            match.helped_question_number = match.target_question_number
            match.hint_text = match.source_text
            match.helped_text = match.target_text
            match.dependency_direction_label = "none"

    def _is_accepted(self, match: IntraPaperMatch) -> bool:
        return (
            match.llm_verdict in self.ACCEPTED_VERDICTS
            and float(match.llm_confidence or 0.0) >= self.confidence_threshold
            and match.llm_direction in {"source_to_target", "target_to_source", "bidirectional"}
        )

    def _heuristic_judgment(self, match: IntraPaperMatch) -> Dict[str, Any]:
        """Strict offline reviewer for tests/demos when no API key or local LLM is available."""

        verdict = "same_topic_only"
        direction = getattr(match, "deterministic_direction", "none") or "none"
        if direction == "bidirectional_review":
            direction = "bidirectional"

        confidence = min(float(match.risk_score or 0.0), 0.54)
        revised_risk_score = min(float(match.risk_score or 0.0), confidence)
        shared_clues: List[str] = []

        evidence_phrases = list(getattr(match, "evidence_phrases", []) or [])
        evidence_terms = list(getattr(match, "evidence_terms", []) or [])
        evidence = [*evidence_phrases[:3], *evidence_terms[:5]]

        # Be stricter than the first-stage detector. The heuristic confirms only
        # option/fact reuse or strong technical phrase/concept signals. Broad
        # same-chapter similarity remains same_topic_only.
        if match.option_overlap >= 0.78 and (
            match.concept_overlap >= 0.14 or match.phrase_overlap >= 0.08 or match.similarity >= 0.30
        ):
            verdict = "strong_dependency"
            confidence = max(0.76, min(0.94, float(match.risk_score or 0.0) + 0.06))
            revised_risk_score = max(float(match.risk_score or 0.0), confidence)
            shared_clues = evidence or ["strong option/fact reuse"]
        elif match.option_overlap >= 0.55 and (match.concept_overlap >= 0.20 or match.phrase_overlap >= 0.15):
            verdict = "possible_dependency"
            confidence = max(0.66, min(0.86, float(match.risk_score or 0.0) + 0.04))
            revised_risk_score = max(float(match.risk_score or 0.0), confidence)
            shared_clues = evidence or ["option/fact reuse"]
        elif match.phrase_overlap >= 0.30 and match.concept_overlap >= 0.24:
            verdict = "possible_dependency"
            confidence = max(0.66, min(0.84, float(match.risk_score or 0.0) + 0.03))
            revised_risk_score = max(float(match.risk_score or 0.0), confidence)
            shared_clues = evidence or ["shared technical phrase"]
        elif match.concept_overlap >= 0.55 and match.similarity >= 0.45:
            verdict = "possible_dependency"
            confidence = max(0.62, min(0.80, float(match.risk_score or 0.0) + 0.02))
            revised_risk_score = max(float(match.risk_score or 0.0), confidence)
            shared_clues = evidence_terms[:5] or ["strong concept overlap"]
        else:
            direction = "none"

        rationale = (
            f"Heuristic review: similarity={match.similarity:.3f}, "
            f"concept={match.concept_overlap:.3f}, phrase={match.phrase_overlap:.3f}, "
            f"option={match.option_overlap:.3f}."
        )
        if verdict == "same_topic_only":
            rationale += " Related topic detected, but no strong solving clue was proven."

        return {
            "verdict": verdict,
            "direction": direction,
            "confidence": round(float(confidence), 4),
            "revised_risk_score": round(float(revised_risk_score), 4),
            "rationale": rationale,
            "shared_clues": shared_clues,
        }

    @staticmethod
    def _as_score(value: Any) -> float:
        try:
            score = float(value)
        except Exception:
            return 0.0
        return max(0.0, min(1.0, score))
