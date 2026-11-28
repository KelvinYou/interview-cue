from __future__ import annotations

import json
import unittest
from unittest.mock import patch

from cue.core import (feedback_prompt, is_private_card, load_cards, parse_feedback, practice_questions_prompt,
                      router_system_prompt, session_averages)
from cue.engine import PracticeConflict
from cue.resume import resume_bullets, resume_prompt, resume_suggestions
from cue.scoring import RUBRIC
from cue.session import Session, make_args

NOTES = """# Interview
## Public questions
| Question | Answer |
| --- | --- |
| What did you do? | I ran the rollout. |
| How did you check it? | I checked the logs. |
## Private examples
~~~md
## Looks public but is inside a fence
~~~
### Interview examples
| Question | Answer |
| --- | --- |
| What was the private number? | HIDDEN-MARKER |
## Public example
I checked the logs.
"""
ANSWER = "I compared traces, then rolled back.\nI checked the error rate."


def scorecard(answer: str = ANSWER, levels=(5, 4, 3, 4)) -> dict:
    return {"score": 99, "question_type": "behavioral", "intent": "Incident judgment",
            "ratings": {key: {"level": level, "quote": answer.splitlines()[0], "reason": "Related to the question",
                              "improve": "Explain the rollback decision"}
                        for key, level in zip(RUBRIC, levels)}}


class ScoringTests(unittest.TestCase):
    def test_totals_use_local_weights_and_session_averages_use_valid_scores(self):
        scored = parse_feedback(json.dumps(scorecard()), ANSWER)
        self.assertEqual(scored["score"], 79)
        self.assertEqual(scored["scores"], dict(zip(RUBRIC, (5, 4, 3, 4))))
        second = parse_feedback(json.dumps(scorecard(levels=(3, 2, 1, 3))), ANSWER)
        averages = session_averages([{**scored, "seconds": 34}, {**second, "seconds": 42}])
        self.assertEqual(averages["overall"], (79 + 41) / 2)
        self.assertEqual(averages["scores"]["competency"], 3)
        self.assertEqual(averages["seconds"], 38)

    def test_missing_or_fabricated_evidence_never_yields_an_overall_score(self):
        for invalid in ("I improved uptime by 50%.", "", "compared trace"):
            with self.subTest(quote=invalid):
                result = scorecard()
                result["ratings"]["evidence"]["quote"] = invalid
                feedback = parse_feedback(json.dumps(result), ANSWER)
                self.assertIsNone(feedback["score"])
                self.assertIn("error", feedback)
        result = scorecard()
        result["ratings"]["competency"]["level"] = True
        self.assertIn("error", parse_feedback(json.dumps(result), ANSWER))
        del result["ratings"]["evidence"]
        self.assertIn("error", parse_feedback(json.dumps(result), ANSWER))

    def test_private_parent_and_fenced_heading_do_not_leak_to_model(self):
        cards = load_cards([("notes.md", NOTES)])
        private_question = next(c for c in cards if "private number" in c.title)
        self.assertTrue(is_private_card(private_question))
        prompts = (router_system_prompt(cards, 3), practice_questions_prompt(cards, 8),
                   feedback_prompt("What happened?", private_question, ANSWER))
        self.assertTrue(all("HIDDEN-MARKER" not in prompt for prompt in prompts))


class PracticeFlowTests(unittest.TestCase):
    def setUp(self):
        self.session = Session([("notes.md", NOTES)], make_args(no_claude=True), "Site reliability engineer")
        self.addCleanup(self.session.close)

    def test_offline_answer_saves_and_skips_entire_model_path(self):
        with patch("cue.engine.claude_once") as coach:
            self.session.act("practice/next", "")
            self.session.act("practice/done", ANSWER)
            self.session.act("practice/report", "")
            coach.assert_not_called()
        p = self.session.hub.practice
        self.assertEqual(p["answer"], ANSWER)
        self.assertIn("disabled", p["feedback"]["notice"])
        self.assertEqual(p["log"], [])

    def test_late_feedback_does_not_follow_a_question_and_stale_submission_conflicts(self):
        threads = []

        class Deferred:
            def __init__(self, *, target, daemon):
                self.target = target
            def start(self):
                threads.append(self.target)

        self.session.act("practice/next", "")
        question_id = self.session.hub.practice["question_id"]
        payload = json.dumps({"question_id": question_id, "answer": ANSWER})
        self.session.args.no_claude = False
        self.session.practice.generated = True
        with (patch("cue.engine.threading.Thread", Deferred),
              patch("cue.engine.claude_once", return_value=json.dumps(scorecard()))):
            self.session.act("practice/done", payload)
            self.session.act("practice/next", "")
            with self.assertRaises(PracticeConflict):
                self.session.act("practice/done", payload)
            threads.pop(0)()
        self.assertNotEqual(self.session.hub.practice["question_id"], question_id)
        self.assertIsNone(self.session.hub.practice["feedback"])
        self.assertEqual(self.session.hub.practice["log"], [])


class ResumeTests(unittest.TestCase):
    def test_suggestions_reference_original_bullets_and_preserve_numbers(self):
        markdown = ("# Résumé\n## Experience\n- Helped build a tool used by 20 staff.\n"
                    "- Checked logs weekly and fixed alerts.\n\n## Private\n"
                    "### Details\n- Handled private negotiations for 50 staff.\n")
        bullets = resume_bullets(markdown)
        self.assertEqual(set(bullets), {2, 3})
        self.assertNotIn("negotiations", resume_prompt(bullets))
        self.assertIn("X-Y-Z", resume_prompt(bullets))  # action, result, method; only stated facts
        reply = {"suggestions": [
            {"line": 2, "replacement": "Helped build a tool for 200 staff.", "reason": "Invented"},
            {"line": 6, "replacement": "Other", "reason": "Private"},
            {"line": 2, "replacement": "Helped build a tool for 20 staff.", "reason": "Clearer wording"},
            {"line": 3, "replacement": "Checked logs.\n- Added a bullet.", "reason": "Malformed"},
        ]}
        self.assertEqual(resume_suggestions(json.dumps(reply), bullets), [
            {"line": 2, "source": "Helped build a tool used by 20 staff.",
             "replacement": "Helped build a tool for 20 staff.", "reason": "Clearer wording"},
        ])
