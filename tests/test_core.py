"""Tests for the cue logic (cue/core.py) and engine pieces (cue/engine.py)."""
from __future__ import annotations

import argparse
import json
import queue
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cue import engine  # noqa: E402
from cue.core import (RouteResult, avoid_phrases, case_passes, clean_utterance,  # noqa: E402
                      forbidden_hits, grounded_draft, grounded_keywords, grounded_more, latency_summary,
                      lexical_match, load_cards, parse_feedback, parse_practice_questions,
                      parse_prep, parse_router_reply, parse_session_report, plain_text, preview_from_partial,
                      router_system_prompt, router_user_message, session_averages,
                      estimate_seconds, feedback_prompt, next_ladder_target,
                      session_coverage, session_report_prompt, vocabulary_hint, parse_practice_log, practice_log_document,
                      practice_log_row, practice_log_rows)

PREP = """# Recruiter call — Example Co

**Role:** Backend Developer

## 1. Numbers (keep this in front of you)

| Item | Value |
| :--- | :--- |
| Expected monthly base | **RM9,000** |
| Notice period | 2 months |

### Salary script

1. Ask first: "What's the range?"
2. If asked first: "Around RM9,000."

## 2. Intro

> I'm a backend engineer at Acmepay.
> I build payment APIs in Go and PostgreSQL.

## 3. Likely questions

| She asks | You say |
| :--- | :--- |
| Why are you leaving? | "I want to own systems end to end." |
| Do you know Rust? | "Not in production. I use Go daily." |

## 5. Rescue phrases

- "Could you repeat that?"

## Do not say

Flagged phrases.

- "I own the whole platform" — overclaim
- `seven years`
"""

PROFILE = """## Education

BSc Computer Science, 2019.

## Questions

| Question | Answer |
| :--- | :--- |
| Are you open to relocation? | "Yes, within Malaysia." |
"""


def args(**over):
    base = dict(keywords=3, min_overlap=1, claude_model="haiku", coach_model="sonnet", claude_timeout=2,
                coach_timeout=5, no_claude=True, sessions=1, max_turns=4, draft_chars=200,
                practice_questions=3)
    base.update(over)
    return argparse.Namespace(**base)


class ParsePrepTests(unittest.TestCase):
    def setUp(self):
        self.cards = parse_prep(PREP, "prep.md")
        self.by_title = {c.title: c for c in self.cards}

    def test_label_value_table_header_is_not_shown(self):
        text = plain_text("| Item | Value |\n| :--- | :--- |\n| Salary | RM 1 |\n")
        self.assertEqual(text, "Salary — RM 1")
        wide = plain_text("| Co | Pay | Role |\n| --- | --- | --- |\n| A | 1 | x |\n")
        self.assertIn("Co — Pay — Role", wide)

    def test_unfilled_do_not_say_placeholder_is_not_an_avoid_phrase(self):
        cards = parse_prep("## Do not say\n\n- synergy\n- [fill: a phrase to avoid]\n")
        self.assertEqual(avoid_phrases(cards), ["synergy"])

    def test_short_separator_dashes_still_make_a_question_table(self):
        for sep in ("| :-- | :-- |", "| -- | -- |", "| :- | :- |"):
            cards = parse_prep(f"## Qs\n\n| Question | Answer |\n{sep}\n| Weakness? | I over-polish. |\n")
            self.assertEqual([(c.title, c.kind) for c in cards], [("Weakness?", "qa")], sep)

    def test_question_table_rows_become_qa_cards_with_unquoted_answers(self):
        card = self.by_title["Why are you leaving?"]
        self.assertEqual((card.kind, card.body, card.source), ("qa", "I want to own systems end to end.", "prep.md"))
        self.assertNotIn("Likely questions", self.by_title)

    def test_sections_and_subsections_are_separate_cards_without_markdown(self):
        numbers = self.by_title["Numbers (keep this in front of you)"]
        self.assertIn("Expected monthly base — RM9,000", numbers.body)
        self.assertNotIn("---", numbers.body)
        self.assertNotIn("Salary script", numbers.body)
        self.assertIn("Around RM9,000", self.by_title["Salary script"].body)

    def test_ids_are_unique_across_files_and_question_header_variants_work(self):
        cards = load_cards([("prep.md", PREP), ("profile.md", PROFILE)])
        ids = [c.id for c in cards]
        self.assertEqual(len(ids), len(set(ids)))
        reloc = next(c for c in cards if c.title == "Are you open to relocation?")
        self.assertEqual((reloc.kind, reloc.source, reloc.body), ("qa", "profile.md", "Yes, within Malaysia."))

    def test_plain_text_strips_links_and_code(self):
        self.assertEqual(plain_text("See [the form](x.md) and `make test`"), "See the form and make test")

    def test_vocabulary_hint_collects_names_within_limit(self):
        hint = vocabulary_hint(self.cards, 60)
        self.assertIn("Acmepay", hint)
        self.assertIn("PostgreSQL", hint)
        self.assertLessEqual(len(hint), 60)


class RoutingLogicTests(unittest.TestCase):
    def setUp(self):
        self.cards = parse_prep(PREP)
        self.rust = next(c for c in self.cards if c.title == "Do you know Rust?")

    def test_lexical_match(self):
        self.assertEqual(lexical_match("so why are you leaving", self.cards, 1).title, "Why are you leaving?")
        self.assertIsNone(lexical_match("nice weather today", self.cards, 2))

    def test_keywords_not_in_card_are_dropped(self):
        kept = grounded_keywords(["Go daily", "5 years Rust", "production"], self.rust, limit=3)
        self.assertEqual(kept, ["Go daily", "production"])
        self.assertEqual(grounded_keywords("Go", self.rust, limit=3), [])

    def test_draft_with_invented_number_is_dropped(self):
        self.assertEqual(grounded_draft("I expect around RM9,000.", self.cards, 200), "I expect around RM9,000.")
        self.assertIsNone(grounded_draft("I have 7 years of Go.", self.cards, 200))
        self.assertIsNone(grounded_draft("x" * 201, self.cards, 200))
        self.assertIsNone(grounded_draft(None, self.cards, 200))

    def test_router_reply_card_keywords_and_fences(self):
        r = parse_router_reply('```json\n{"question": true, "card": "%s", "keywords": ["Go daily", "Java"]}\n```'
                               % self.rust.id, self.cards, 3, 200)
        self.assertEqual((r.card, r.keywords, r.question, r.source), (self.rust, ["Go daily"], True, "claude"))

    def test_router_reply_draft_with_or_without_card(self):
        r = parse_router_reply('{"question": true, "card": null, "draft": "I build payment APIs in Go."}',
                               self.cards, 3, 200)
        self.assertEqual((r.card, r.draft), (None, "I build payment APIs in Go."))
        r = parse_router_reply('{"question": true, "card": "%s", "draft": "Not in production."}' % self.rust.id,
                               self.cards, 3, 200)
        self.assertEqual((r.card, r.draft), (self.rust, "Not in production."))
        r = parse_router_reply('{"question": false, "card": null, "draft": "hello"}', self.cards, 3, 200)
        self.assertIsNone(r.draft)

    def test_router_reply_junk_and_unknown_ids(self):
        self.assertIsNone(parse_router_reply("not json", self.cards, 3, 200))
        self.assertIsNone(parse_router_reply("[1]", self.cards, 3, 200))
        r = parse_router_reply('{"question": false, "card": "c99"}', self.cards, 3, 200)
        self.assertEqual((r.card, r.question), (None, False))

    def test_general_and_template_drafts_when_notes_lack_the_answer(self):
        cards = load_cards([("p.md", "## Gap\n\n> I asked [fill: did you?]\n\n## Stack\n\nKotlin daily.\n")])
        gap, stack = cards
        r = parse_router_reply('{"question": true, "card": null, "draft": "A 404 means not found.", '
                               '"draft_kind": "general"}', cards, 3, 300)
        self.assertEqual((r.draft, r.draft_kind), ("A 404 means not found.", "general"))
        r = parse_router_reply('{"question": true, "card": null, "draft": "I used it for 3 years.", '
                               '"draft_kind": "template"}', cards, 3, 300)
        self.assertIsNone(r.draft)  # a template may not carry a number the notes don't have
        r = parse_router_reply('{"question": true, "card": "%s", "draft": "I asked about ___, and ___.", '
                               '"draft_kind": "template"}' % gap.id, cards, 3, 300)
        self.assertEqual((r.draft, r.draft_kind), ("I asked about ___, and ___.", "template"))
        r = parse_router_reply('{"question": true, "card": "%s", "draft": "Kotlin daily since 2019.", '
                               '"draft_kind": "general"}' % stack.id, cards, 3, 300)
        self.assertIsNone(r.draft)  # with a card, "general" is treated as notes: 2019 is not in them

    def test_unconfirmed_card_only_yields_blanks(self):
        cards = load_cards([("p.md", "## Missed a deadline\n\n> `[fill: what was late]`\n")])
        r = parse_router_reply('{"question": true, "card": "%s", "draft": "I still need to confirm that.", '
                               '"draft_kind": "template"}' % cards[0].id, cards, 3, 300)
        self.assertIsNone(r.draft)
        r = parse_router_reply('{"question": true, "card": "%s", "draft": "Once ___ was late because ___.", '
                               '"draft_kind": "template"}' % cards[0].id, cards, 3, 300)
        self.assertEqual(r.draft, "Once ___ was late because ___.")

    def test_private_sections_stay_out_of_the_router_catalog(self):
        cards = load_cards([("p.md", "## Decision rule (private)\n\nOnly if not mainly PHP.\n\n"
                                     "## Notice period?\n\nOne month.\n")])
        prompt = router_system_prompt(cards, 3)
        self.assertNotIn("mainly PHP", prompt)
        self.assertIn("One month.", prompt)

    def test_draft_that_talks_about_the_notes_is_dropped(self):
        cards = load_cards([("p.md", "## Stack\n\nKotlin daily. A timeline of notes and files.\n")])
        for leak in ("I haven't described that in my notes.", "The notes cover users, not batches.",
                     "It's not in the catalog."):
            r = parse_router_reply('{"question": true, "card": null, "draft": "%s", "draft_kind": "template"}'
                                   % leak, cards, 3, 300)
            self.assertIsNone(r.draft, leak)
        r = parse_router_reply('{"question": true, "card": "%s", "draft": "A timeline of notes and files."}'
                               % cards[0].id, cards, 3, 300)
        self.assertEqual(r.draft, "A timeline of notes and files.")  # the word alone is fine

    def test_section_quotes_become_the_spoken_answer_and_gate_fill_drafts(self):
        md = ("## Story\n\n> [Status: Warning] old note\n> I built the flow.\n\n- **A:** detail `[fill: how]`\n\n"
              "## Gap\n\n> I asked [fill: did you?]\n")
        story, gap = load_cards([("b.md", md)])
        self.assertEqual(story.say, "I built the flow.")
        self.assertIn("[fill: how]", story.body)
        r = parse_router_reply('{"question": true, "card": "%s", "draft": "I built the flow."}' % story.id,
                               [story, gap], 3, 300)
        self.assertEqual(r.draft, "I built the flow.")  # the [fill] sits in the notes, not the answer
        r = parse_router_reply('{"question": true, "card": "%s", "draft": "I asked."}' % gap.id, [story, gap], 3, 300)
        self.assertIsNone(r.draft)

    def test_router_reply_keeps_non_question_verdict_and_skips_drafts_for_fill_cards(self):
        cards = load_cards([("p.md", "## Asked company?\n\n[fill: did you ask?]\n\n## Stack\n\nKotlin daily.\n")])
        fill, stack = cards
        r = parse_router_reply('{"question": false, "card": "%s", "keywords": []}' % stack.id, cards, 3, 300)
        self.assertEqual((r.card, r.question), (stack, False))
        r = parse_router_reply('{"question": true, "card": "%s", "draft": "I never asked."}' % fill.id, cards, 3, 300)
        self.assertEqual((r.card, r.question, r.draft), (fill, True, None))
        r = parse_router_reply('{"question": true, "card": "%s", "draft": "Kotlin daily."}' % stack.id, cards, 3, 300)
        self.assertEqual(r.draft, "Kotlin daily.")

    def test_system_prompt_carries_every_card_and_the_avoid_list(self):
        prompt = router_system_prompt(self.cards, 3)
        for card in self.cards:
            if card.title != "Do not say":
                self.assertIn(f"[{card.id}] {card.title}", prompt)
        self.assertNotIn("] Do not say", prompt)
        self.assertIn('"I own the whole platform"', prompt)
        self.assertIn("Do not think", prompt)
        self.assertIn("Bottom line first", prompt)
        self.assertIn("Say 'I' for what the candidate did", prompt)

    def test_live_draft_and_coach_share_the_spoken_style(self):
        from cue.core import FANCY_WORDS, SPOKEN_STYLE, feedback_prompt
        self.assertIn("plain international English", SPOKEN_STYLE)
        # The shared prompts carry no one's personal background.
        self.assertNotRegex(SPOKEN_STYLE.lower(), r"malaysian|chinese|mandarin")
        for word in ("leverage", "spearhead", "robust"):
            self.assertIn(word, FANCY_WORDS)
        self.assertIn(SPOKEN_STYLE, router_system_prompt(self.cards, 3))
        self.assertIn(SPOKEN_STYLE, feedback_prompt("Why leave?", self.cards[0], "um because"))

    def test_prompt_states_file_precedence_when_several_files(self):
        cards = load_cards([("call.md", PREP), ("general.md", PROFILE)])
        prompt = router_system_prompt(cards, 3)
        self.assertIn("most specific first: call.md, general.md", prompt)
        self.assertNotIn("fallback facts", prompt)
        cards = load_cards([("call.md", PREP), ("site (background)", PROFILE)])
        self.assertIn("tagged (background) are fallback facts", router_system_prompt(cards, 3))
        self.assertIn("(general.md) Are you open to relocation?", prompt)

    def test_avoid_phrases_block_drafts_and_keywords(self):
        self.assertEqual(avoid_phrases(self.cards), ["I own the whole platform", "seven years"])
        self.assertIsNone(grounded_draft("Honestly, I own the whole platform.", self.cards, 200,
                                         avoid_phrases(self.cards)))
        card = parse_prep("## Story\n\nI own the whole platform and Go.\n")[0]
        self.assertEqual(grounded_keywords(["own the whole platform", "Go"], card, 3, avoid=["own the whole platform"]),
                         ["Go"])
        r = parse_router_reply('{"question": true, "card": null, "draft": "I have Seven Years of Go."}',
                               self.cards, 3, 200)
        self.assertIsNone(r.draft)

    def test_drafts_with_fill_placeholders_are_dropped(self):
        self.assertIsNone(grounded_draft("The result was [fill: outcome].", self.cards, 200))

    def test_user_message_carries_recent_lines(self):
        self.assertEqual(router_user_message("why?", []), "JUST SAID: why?")
        msg = router_user_message("why?", ["Tell me a trade-off  [matched: X]"])
        self.assertTrue(msg.startswith("RECENT LINES (oldest first):\n- Tell me a trade-off"))
        self.assertTrue(msg.endswith("JUST SAID: why?"))

    def test_preview_from_streaming_reply(self):
        rust = self.rust
        self.assertIsNone(preview_from_partial('{"question": true, "card": "c', self.cards, 3))
        p = preview_from_partial('{"question": true, "card": "%s", "keywords": ["Go da' % rust.id, self.cards, 3)
        self.assertEqual((p.card, p.keywords), (rust, []))
        p = preview_from_partial('{"question": true, "card": "%s", "keywords": ["Go daily", "Java"], "dr'
                                 % rust.id, self.cards, 3)
        self.assertEqual(p.keywords, ["Go daily"])
        self.assertIsNone(preview_from_partial('{"question": false, "card": "%s"' % rust.id, self.cards, 3))
        self.assertIsNone(preview_from_partial('{"card": "%s"' % rust.id, self.cards, 3))

    def test_practice_and_feedback_parsing(self):
        qs = parse_practice_questions('{"questions": [{"q": "Why leave?", "card": "%s"}, {"q": "Hobbies?", '
                                      '"card": "c99"}, {"q": ""}]}' % self.rust.id, self.cards)
        self.assertEqual(qs, [{"q": "Why leave?", "card": self.rust.id}, {"q": "Hobbies?", "card": None}])
        fb = parse_feedback('{"score": 11, "good": "clear", "missed": ["Go", 3], "better": "Say Go."}')
        self.assertEqual((fb["score"], fb["good"], fb["missed"], fb["better"]), (None, ["clear"], ["Go"], "Say Go."))
        self.assertEqual(parse_feedback("oops")["missed"], [])

    def test_coverage_intent_and_evidence_are_parsed(self):
        fb = parse_feedback(json.dumps({
            "score": 6, "scores": {"content": 7, "coverage": 4.5, "vibes": 9},
            "intent": " Collaboration and ownership ", "evidence_hit": ["A real example", 3],
            "evidence_missing": ["The result", "Your own action"], "followups": ["What did you do?", "x", "y"]}))
        self.assertEqual(fb["scores"], {"content": 7, "coverage": 4.5})
        self.assertEqual(fb["intent"], "Collaboration and ownership")
        self.assertEqual((fb["evidence_hit"], fb["evidence_missing"]), (["A real example"], ["The result", "Your own action"]))
        self.assertEqual(len(fb["followups"]), 2)
        self.assertEqual(parse_feedback("oops")["intent"], "")

    def test_feedback_prompt_names_intent_and_evidence_anchors(self):
        prompt = feedback_prompt("Why leave?", None, "I want growth.")
        for word in ("INTENT", "evidence_missing", "evidence (30%)", "no relevant example"):
            self.assertIn(word, prompt)

    def test_session_averages_include_coverage(self):
        avg = session_averages([{"score": 6, "scores": {"coverage": 4}}, {"score": 8, "scores": {"coverage": 7}}])
        self.assertEqual(avg["scores"], {"coverage": 5.5})

    def test_feedback_categories_star_and_rewrites(self):
        fb = parse_feedback(json.dumps({
            "score": 6.7, "scores": {"structure": 6, "fluency": 5.5, "content": "8", "vibes": 9},
            "improve": ["Lead with the result"], "star_missing": ["Result", "Why", "Mood"],
            "rewrites": [{"said": "I will weigh its value", "natural": "I weigh the value first."}, {"said": "x"}],
            "phrases": ["The main challenge was..."]}))
        self.assertEqual(fb["score"], 6.5)
        self.assertEqual(fb["scores"], {"structure": 6, "fluency": 5.5})
        self.assertEqual(fb["star_missing"], ["Result", "Why"])
        self.assertEqual(fb["rewrites"], [{"said": "I will weigh its value", "natural": "I weigh the value first."}])
        self.assertEqual(fb["phrases"], ["The main challenge was..."])

    def test_session_report_uses_local_averages(self):
        log = [{"score": 7, "scores": {"structure": 6, "fluency": 5}}, {"score": 6, "scores": {"structure": 7}},
               {"score": None, "scores": {}}]
        avg = session_averages(log)
        self.assertEqual(avg, {"overall": 6.5, "scores": {"structure": 6.5, "fluency": 5}, "answers": 3, "seconds": None})
        r = parse_session_report(json.dumps({
            "overall": 9.5, "verdict": "Needs improvement",
            "weaknesses": [{"title": "Structure", "why": "No result", "practice": "STAR"}, {"why": "no title"}],
            "daily_plan": [{"skill": "Fluency", "practice": "10 min"}], "next_questions": ["Q1", "Q2"]}), avg)
        self.assertEqual(r["overall"], 6.5)  # the model cannot override the computed score
        self.assertEqual([w["title"] for w in r["weaknesses"]], ["Structure"])
        self.assertEqual(r["next_questions"], ["Q1", "Q2"])
        self.assertEqual(parse_session_report("junk", avg)["weaknesses"], [])

    def test_length_ladder_and_timing_in_feedback_prompt(self):
        self.assertEqual([next_ladder_target(None), next_ladder_target(30), next_ladder_target(60),
                          next_ladder_target(90)], [30, 60, 90, None])
        self.assertEqual(estimate_seconds(" ".join(["word"] * 150)), 60)
        prompt = feedback_prompt("Why leave?", None, "Growth.", seconds=48, target=30)
        self.assertIn("about 48 s spoken; the candidate was aiming for 30 s", prompt)
        self.assertNotIn("LENGTH", feedback_prompt("Why leave?", None, "Growth."))

    def test_session_averages_seconds_and_coverage(self):
        log = [{"question": "Q1", "card": "a", "card_title": "Story A", "score": 6, "seconds": 40},
               {"question": "Q2", "card": "a", "card_title": "Story A", "score": 7, "seconds": 61},
               {"question": "Q3", "card": None, "card_title": None, "score": 5},
               {"question": "Q3", "card": None, "card_title": None, "score": 5}]
        self.assertEqual(session_averages(log)["seconds"], 50)
        self.assertEqual(session_coverage(log), {"gaps": ["Q3"], "reused": [{"title": "Story A", "count": 2}]})

    def test_practice_log_round_trip_keeps_scores_only(self):
        report = {"answers": 3, "overall": 6.5, "scores": {"structure": 6, "fluency": 7.5}, "seconds": 52,
                  "weaknesses": [{"title": "No result"}, {"title": "Too long | rambling"}]}
        row = practice_log_row("2026-11-26 21:00", report)
        doc = practice_log_document([row])
        self.assertTrue(doc.startswith("# Interview practice log\n"))
        self.assertEqual(practice_log_rows(doc), [row])
        [h] = parse_practice_log(doc)
        self.assertEqual(h, {"date": "2026-11-26 21:00", "answers": 3, "overall": 6.5,
                             "scores": {"structure": 6, "fluency": 7.5}, "seconds": 52,
                             "weakest": ["No result", "Too long / rambling"]})
        prompt = session_report_prompt([{"question": "Q", "answer": "A", "score": 6, "seconds": 40, "target": 30}],
                                       session_averages([]), [h])
        self.assertIn("EARLIER SESSIONS", prompt)
        self.assertIn("LENGTH: 40 s (target 30 s)", prompt)
        self.assertIn('"trend"', prompt)

    def test_more_cues_are_grounded_and_skip_the_draft(self):
        cards = load_cards([("p.md", "## Stack\n\nKotlin daily. Cut build time to 4 minutes.\n")])
        r = parse_router_reply(json.dumps({
            "question": True, "card": cards[0].id, "draft": "I use Kotlin daily.",
            "more": ["Cut build time to 4 minutes", "Cut build time to 9 minutes", "i use kotlin daily",
                     "a b c d e f g h i j k l m n o", "My notes say more"]}), cards, 3, 300)
        self.assertEqual(r.more, ["Cut build time to 4 minutes"])
        self.assertEqual(grounded_more("x", cards, 3), [])
        r = parse_router_reply('{"question": false, "card": null, "more": ["Kotlin daily"]}', cards, 3, 300)
        self.assertEqual(r.more, [])




class FakeSession:
    instances: list = []

    def __init__(self, fail_warmup=False, reply='{"question": false, "card": null}'):
        self.turns, self.limit, self.dead, self.replaced = 0, 0, False, False
        self.fail_warmup, self.reply = fail_warmup, reply
        FakeSession.instances.append(self)

    def ask(self, text, timeout, on_text=None):
        if self.dead:
            raise RuntimeError("closed")
        if self.fail_warmup and text == engine.WARMUP_LINE:
            raise RuntimeError("login required")
        self.turns += 1
        if on_text:  # stream the reply in two pieces, like stream-json deltas
            on_text(self.reply[: len(self.reply) // 2])
            on_text(self.reply)
        return self.reply

    def close(self):
        self.dead = True


def wait_for(cond, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if cond():
            return True
        time.sleep(0.01)
    return False


class PoolTests(unittest.TestCase):
    def setUp(self):
        FakeSession.instances = []

    def test_sessions_recycle_before_limit_without_gaps(self):
        pool = engine.ClaudePool(FakeSession, size=1, max_turns=4)
        self.assertTrue(wait_for(lambda: pool.ready() == 1))
        for _ in range(30):
            pool.ask("hi", timeout=2)
        self.assertGreater(len(FakeSession.instances), 2)
        self.assertTrue(all(s.turns <= s.limit for s in FakeSession.instances))
        self.assertFalse(pool.broken)

    def test_pool_reports_broken_when_every_spawn_fails(self):
        with mock.patch.object(engine.time, "sleep"):
            pool = engine.ClaudePool(lambda: FakeSession(fail_warmup=True), size=2, max_turns=4)
            self.assertTrue(wait_for(lambda: pool.broken))
        with self.assertRaises(RuntimeError):
            pool.ask("hi", timeout=1)

    def test_router_uses_pool_and_falls_back_to_keywords(self):
        cards = parse_prep(PREP)
        router = engine.Router(cards, args())
        rust = next(c for c in cards if c.title == "Do you know Rust?")
        router.pool = engine.ClaudePool(
            lambda: FakeSession(reply=json.dumps({"question": True, "card": rust.id, "keywords": ["Go daily"]})),
            size=1, max_turns=10)
        self.assertTrue(router.wait_ready(3))
        r = router.route("you know rust?")
        self.assertEqual((r.card, r.keywords, r.source), (rust, ["Go daily"], "claude"))
        previews = []
        r = router.route("you know rust?", ["Tell me about your stack"], on_preview=previews.append)
        self.assertEqual(previews[-1].card, rust)
        router.pool = engine.ClaudePool(lambda: FakeSession(reply="garbage"), size=1, max_turns=10)
        router.wait_ready(3)
        r = router.route("why are you leaving")
        self.assertEqual((r.card.title, r.source), ("Why are you leaving?", "keyword"))
        garbage = [x for x in FakeSession.instances if x.reply == "garbage"]
        self.assertTrue(any(x.dead and x.turns == 2 for x in garbage))  # off-format session retired
        self.assertTrue(wait_for(lambda: router.pool.ready() == 1))      # and replaced

    def test_session_command_pins_effort_and_disables_tools(self):
        with mock.patch.object(engine.subprocess, "Popen") as popen:
            popen.return_value.stdout = iter([])
            engine.ClaudeSession("/bin/claude", "haiku", "SYS", "/tmp", effort="low")
        cmd = popen.call_args.args[0]
        self.assertEqual(cmd[cmd.index("--effort") + 1], "low")
        self.assertEqual(cmd[cmd.index("--tools") + 1], "")
        self.assertIn("--include-partial-messages", cmd)


class HubTests(unittest.TestCase):
    def setUp(self):
        self.hub = engine.Hub(parse_prep(PREP), [], history_size=3)

    def test_late_result_for_older_line_does_not_replace_newer_card(self):
        card = self.hub.cards[0]
        old, new = self.hub.heard("old", 10), self.hub.heard("new", 10)
        self.hub.resolved(new, RouteResult(card=card, question=True), 5)
        self.hub.resolved(old, RouteResult(card=self.hub.cards[1], question=True), 5)
        self.assertEqual(self.hub.current["heard"], "new")
        self.assertEqual(old["result"]["card"]["id"], self.hub.cards[1].id)

    def test_non_question_keeps_previous_card_and_history_is_capped(self):
        first = self.hub.heard("q", None)
        self.hub.resolved(first, RouteResult(card=self.hub.cards[0], question=True), 5)
        chatter = self.hub.heard("okay great", None)
        self.hub.resolved(chatter, RouteResult(), 5)
        self.assertEqual(self.hub.current["heard"], "q")
        own_answer = self.hub.heard("I built the approval flow", None)
        self.hub.resolved(own_answer, RouteResult(card=self.hub.cards[1], question=False), 5)
        self.assertEqual(self.hub.current["heard"], "q")
        for i in range(5):
            self.hub.heard(f"x{i}", None)
        self.assertEqual(len(self.hub.history), 3)

    def test_preview_shows_card_then_final_replaces_it(self):
        card = self.hub.cards[0]
        item = self.hub.heard("q", 10)
        self.hub.preview(item, RouteResult(card=card, question=True), 300)
        self.assertTrue(self.hub.current["result"]["pending"])
        self.assertEqual(item["card_ms"], 300)
        self.hub.resolved(item, RouteResult(card=card, draft="Say this.", question=True), 900)
        self.assertNotIn("pending", self.hub.current["result"])
        self.hub.preview(item, RouteResult(card=self.hub.cards[1]), 950)  # late preview after final: ignored
        self.assertEqual(self.hub.current["result"]["draft"], "Say this.")

    def test_context_before_lists_older_lines_oldest_first_with_matches(self):
        a = self.hub.heard("Tell me about a trade-off", None)
        self.hub.resolved(a, RouteResult(card=self.hub.cards[0], question=True), 5)
        b = self.hub.heard("why that", None)
        c = self.hub.heard("and then?", None)
        ctx = self.hub.context_before(c, 4)
        self.assertEqual(ctx, [f"Tell me about a trade-off  [matched: {self.hub.cards[0].title}]", "why that"])
        self.assertEqual(self.hub.context_before(b, 1), [ctx[0]])

    def test_subscriber_gets_snapshot_then_updates(self):
        q = self.hub.subscribe()
        self.assertEqual(json.loads(q.get_nowait())["status"], "starting")
        self.hub.publish(status="listening")
        self.assertEqual(json.loads(q.get_nowait())["status"], "listening")


if __name__ == "__main__":
    unittest.main()
