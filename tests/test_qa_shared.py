"""Shared scripted model for QA tests that need a call flagged for a missed human request."""

from __future__ import annotations

from core.qa.fakes import FakeQAModel
from core.qa.rubric import STAGE_MAX
from core.qa.schemas import (
    CallSummary,
    ClaimsAndJudgments,
    CriticReview,
    Scorecard,
    StageScore,
)


def problem_result() -> FakeQAModel:
    stages = [
        StageScore(stage=name, score=m, max_score=m, rationale="r")  # type: ignore[arg-type]
        for name, m in STAGE_MAX.items()
    ]
    return FakeQAModel(
        {
            "summary": CallSummary(
                intent="other",
                resolution="unresolved",
                callback_needed=True,
                sentiment="negative",
            ),
            "score": Scorecard(stages=stages, overall_comment="ok"),
            "claims": ClaimsAndJudgments(claims=[], judgments=[]),
            "critic": CriticReview(verdict="agree", comment="ok"),
        }
    )
