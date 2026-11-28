import json
import tempfile
import unittest
from pathlib import Path

from cue import eval as cue_eval
from cue.core import RouteResult, parse_prep
from tests.test_core import PREP


class FakeRouter:
    def __init__(self, cards, answers):
        self.by_title, self.answers, self.seen = {c.title: c for c in cards}, answers, []

    def route(self, utterance, context=None, on_preview=None):
        self.seen.append((utterance, context))
        title, draft = self.answers[utterance]
        return RouteResult(card=self.by_title.get(title), draft=draft, question=True, source="claude")


class EvalTests(unittest.TestCase):
    def test_scores_hits_lists_and_forbidden_drafts(self):
        cards = parse_prep(PREP)
        router = FakeRouter(cards, {
            "know rust?": ("Do you know Rust?", None),
            "why leave": ("Do you know Rust?", None),
            "tell me a story": (None, "I owned it end to end"),
        })
        cases = [
            {"say": "know rust?", "expect": "do you know rust?", "context": ["hello"]},
            {"say": "why leave", "expect": ["Why are you leaving?", "draft"]},
            {"say": "tell me a story", "expect": "draft", "forbid": ["owned it end to end"]},
        ]
        summary = cue_eval.run(cases, router)
        self.assertEqual((summary["passed"], summary["forbidden"], summary["fallbacks"]), (2, 1, 0))
        self.assertEqual(router.seen[0], ("know rust?", ["hello"]))
        text = cue_eval.report(summary, "fake")
        self.assertIn("2/3 passed", text)
        self.assertIn("'why leave'", text)
        self.assertIn("forbidden", text)

    def test_loads_json_and_yaml_cases(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "c.json")
            path.write_text(json.dumps({"cases": [{"say": "hi", "expect": None}]}))
            self.assertEqual(cue_eval.load_cases(path), [{"say": "hi", "expect": None}])
            bad = Path(tmp, "bad.json")
            bad.write_text(json.dumps({"cases": [{"expect": "x"}]}))
            with self.assertRaises(SystemExit):
                cue_eval.load_cases(bad)
            try:
                import yaml  # noqa: F401
            except ImportError:
                return
            yml = Path(tmp, "c.eval.yaml")
            yml.write_text('x: [&A "Do you know Rust?"]\ncases:\n  - {say: "rust?", expect: [*A, draft]}\n')
            self.assertEqual(cue_eval.load_cases(yml)[0]["expect"], ["Do you know Rust?", "draft"])


if __name__ == "__main__":
    unittest.main()
