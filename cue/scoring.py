"""Evidence-based scoring for typed practice interviews."""
from __future__ import annotations

import re

RUBRIC = {
    "relevance": (25, "Answers the question and its constraints",
                  ("off topic", "addresses a related topic without answering the main ask",
                   "answers the main ask but omits an explicit major part",
                   "answers all major parts with one minor omission", "directly answers all parts and constraints")),
    "competency": (35, "Demonstrates the job skill or judgment being tested",
                   ("no usable skill signal or a materially wrong approach", "names an action with weak or unsound reasoning",
                    "describes a reasonable core approach with limited rationale",
                    "demonstrates a sound approach and explains a relevant decision",
                    "demonstrates strong, role-appropriate judgment about a consequential constraint or trade-off")),
    "evidence": (30, "Supports the answer with specific actions, reasoning, or outcomes",
                 ("no relevant example or support", "only general assertions or vague team actions",
                  "gives a specific detail but leaves central claims unsupported",
                  "supports key claims with concrete detail and clear ownership or validation where relevant",
                  "supports all key claims with specific, credible evidence and shows the outcome, lesson, or check the question needs")),
    "clarity": (10, "Makes the reasoning easy to follow in the written answer",
                ("meaning is hard to recover", "requires the reader to infer key links",
                 "understandable with some disorganization", "clear with minor repetition or a weak transition",
                 "clear, concise and logically ordered")),
}
QUESTION_TYPES = {
    "behavioral": "Use past actions, personal ownership, and the outcome or learning.",
    "situational": "Use proposed actions, reasoning, trade-offs, and how to check success.",
    "technical": "Use correctness, method, constraints, and validation or a concrete example when relevant.",
    "motivation": "Use a specific, credible link between the candidate's goals or experience and the role.",
    "other": "Judge the specific support needed for the question's stated intent.",
}


def rubric_instructions() -> str:
    criteria = "\n".join(f"- {key} ({weight}%): {criterion}. "
                         + "; ".join(f"{number} = {anchor}" for number, anchor in enumerate(anchors, 1)) + "."
                         for key, (weight, criterion, anchors) in RUBRIC.items())
    question_types = "\n".join(f"- {key}: {hint}" for key, hint in QUESTION_TYPES.items())
    return (
        "Set the INTENT and question type from the question and role context before judging the answer. "
        "If the role context is blank, use only the question and prepared note. Use the written answer as the "
        "scoring evidence; the note is reference context and never earns credit for an unsaid fact. Give reasonable "
        "alternative approaches credit. Treat gaps and unverifiable claims as such, without calling them false. "
        "Do not infer age, identity, personality, accent, tone, confidence, or fluency. Do not score estimated duration, "
        "grammar that does not impede meaning, length by itself, keyword counts, or STAR format by itself.\n"
        "A concrete qualitative result or verification can earn full evidence credit. Require numbers only when "
        "the question actually needs them. Avoid penalizing the same omission twice unless it independently affects "
        "two criteria. A polished answer with no supporting detail can rate high for clarity and low for evidence.\n"
        f"QUESTION TYPES:\n{question_types}\n"
        f"RUBRIC (integer levels 1–5):\n{criteria}\n"
        "For each criterion quote a short, continuous, exact excerpt from the candidate answer (required at "
        "levels 3–5). Use an empty quote where there is no evidence. Explain the level using the response, "
        "and name one specific improvement if below level 5. Never invent or paraphrase quotations. "
        "Return four ratings and leave the overall score to the application.\n"
    )


def _text(value: object, limit: int) -> str:
    return " ".join(value.split())[:limit] if isinstance(value, str) else ""


def read_ratings(data: dict, answer: str) -> dict | None:
    """Return only a complete scorecard whose positive ratings cite the typed answer."""
    raw = data.get("ratings")
    kind = data.get("question_type")
    intent = _text(data.get("intent"), 300)
    if not isinstance(raw, dict) or not isinstance(kind, str) or kind not in QUESTION_TYPES or not intent:
        return None
    normalized = " ".join(answer.split())
    ratings = {}
    for key, (weight, *_) in RUBRIC.items():
        item = raw.get(key)
        if not isinstance(item, dict):
            return None
        level = item.get("level")
        if type(level) is not int or not 1 <= level <= 5:
            return None
        quote = _text(item.get("quote"), len(normalized) + 1)
        reason = _text(item.get("reason"), 500)
        improve = _text(item.get("improve"), 500)
        if not reason or (level < 5 and not improve) or (level >= 3 and len(quote) < min(8, len(normalized))):
            return None
        if len(quote) > 350 or (quote and re.search(r"(?<![A-Za-z0-9_])" + re.escape(quote) +
                                                  r"(?![A-Za-z0-9_])", normalized) is None):
            return None
        ratings[key] = {"level": level, "weight": weight, "quote": quote, "reason": reason, "improve": improve}
    score = sum(item["level"] * item["weight"] for item in ratings.values()) / 5
    return {"score": score, "scores": {key: r["level"] for key, r in ratings.items()},
            "ratings": ratings, "question_type": kind, "intent": intent, "scoring": "structured"}


def scoring_priority(scores: dict[str, float]) -> str | None:
    """Choose the criterion with the most available points to recover."""
    if not scores or all(level == 5 for level in scores.values()):
        return None
    return max(scores, key=lambda key: (5 - scores[key]) * RUBRIC[key][0])
