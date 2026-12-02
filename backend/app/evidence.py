"""How far a verdict can be relied on, kept as four separate answers.

    statistical    could this be ordinary variation?
    practical      is the difference large enough to matter?
    contribution   how much of the change or variation does it account for?
    reliability    taking those with the problems found: how much to lean on it

A single "supported" badge hides which of these were established. Everything here is read from figures the analyses
computed; nothing is estimated."""
from __future__ import annotations

from app import config

STATISTICAL = {
    "clear": "Distinguishable from ordinary variation",
    "clear_overall": "The change as a whole is distinguishable from ordinary variation; this part was not tested alone",
    "within_variation": "Within ordinary variation",
    "not_tested": "Not tested statistically",
}
PRACTICAL = {"material": "Large enough to matter", "modest": "Modest in size", "small": "Too small to matter much",
             "not_assessed": "Size not assessed"}
CONTRIBUTION = {"large": "Accounts for a large share", "partial": "Accounts for part", "small": "Accounts for little",
                "not_applicable": "Not a share of anything"}
RELIABILITY = {"high": "strong evidence", "moderate": "limited evidence", "low": "weak evidence"}


def share_size(share: float | None) -> str:
    if share is None:
        return "not_applicable"
    return "large" if share >= config.HYP_STRONG_SHARE else "partial" if share >= config.HYP_WEAK_SHARE else "small"


def practical_size(band_name: str | None) -> str:
    """The practical answer for an effect-size band (negligible, small, moderate, large)."""
    return {"negligible": "small", "small": "modest", "moderate": "material", "large": "material"}.get(band_name, "not_assessed")


def with_problem(grades: dict, problem: str) -> dict:
    """The same answers with a problem found afterwards, which lowers the reliability."""
    return grade(statistical=grades["statistical"], practical=grades["practical"], contribution=grades["contribution"],
                 problems=[*grades.get("problems", []), problem])


def grade(*, statistical: str, practical: str = "not_assessed", share: float | None = None, contribution: str | None = None,
          problems: list[str] | None = None) -> dict:
    """The four answers. Reliability is high only for a difference that was itself tested, is clear, is large enough to
    matter and has no known problem; it is low whenever it may be noise, was not tested, or a problem was found."""
    problems = [p for p in problems or [] if p]
    contribution = contribution or share_size(share)
    if problems or statistical in ("within_variation", "not_tested"):
        reliability = "low"
    elif statistical == "clear" and practical == "material":
        reliability = "high"
    else:
        reliability = "moderate"
    out = {"statistical": statistical, "practical": practical, "contribution": contribution, "reliability": reliability,
           "problems": problems}
    return {**out, "label": RELIABILITY[reliability], "summary": describe(out)}


def describe(grades: dict) -> str:
    """The four answers in a line."""
    parts = [f"Statistical: {STATISTICAL[grades['statistical']]}", f"Practical: {PRACTICAL[grades['practical']]}",
             f"Contribution: {CONTRIBUTION[grades['contribution']]}", f"Reliability: {RELIABILITY[grades['reliability']]}"]
    if grades.get("problems"):
        parts.append("Because: " + "; ".join(grades["problems"]))
    return ". ".join(parts) + "."
