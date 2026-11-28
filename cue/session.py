"""One user's session: the notes they sent, the cards built from them, a Claude router and a practice coach.

Everything is in memory. Closing a session (or letting it idle out) stops its Claude processes.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import threading
import time

from .core import avoid_phrases, clean_utterance, is_avoid_card, is_private_card, load_cards, session_averages
from .engine import Hub, Practice, PracticeConflict, Router, claude_once, log
from .resume import resume_bullets, resume_prompt, resume_suggestions
from .scoring import RUBRIC

DEFAULTS = dict(live_provider="claude", groq_model="openai/gpt-oss-120b", claude_model="haiku", effort="low", coach_model="sonnet", sessions=1, max_turns=25,
                claude_timeout=8.0, coach_timeout=60.0, no_claude=False, keywords=3, draft_chars=420,
                min_overlap=2, startup_timeout=120.0, practice_questions=12, history=12, hold_seconds=10.0,
                context_lines=4)
PINS = ("numbers", "rescue")
RESUME_FOCUS = {
    "relevance": "Lead with the contribution relevant to the work.",
    "competency": "Make the method or judgment already stated more visible.",
    "evidence": "Make the existing scope, ownership, or result explicit.",
    "clarity": "Make the original action and outcome easier to read.",
}


def make_args(**overrides) -> argparse.Namespace:
    return argparse.Namespace(**{**DEFAULTS, **overrides})


class NoCards(ValueError):
    pass


class Session:
    def __init__(self, docs: list[tuple[str, str]], args: argparse.Namespace, role: str = "") -> None:
        cards = load_cards(docs)
        if not cards:
            raise NoCards("no cards found: use ## headings and/or a | Question | Answer | table")
        self.args = args
        self.cards = cards
        self.resume_lock = threading.Lock()
        pinned = [c for c in cards if c.kind == "section" and not is_private_card(c)
                  and any(p in c.title.lower() for p in PINS)]
        self.hub = Hub(cards, pinned, args.history)
        self.hub.hold_ms = round(args.hold_seconds * 1000)
        self.router = Router(cards, args)
        self.practice = Practice(self.hub, cards, args, self.router.workdir, role)
        self.hub.publish(status="warming up…" if self.router.pool else "typing mode (keyword match only)")
        self.touched = time.monotonic()
        self.closed = False
        threading.Thread(target=self._warm, daemon=True).start()

    def _warm(self) -> None:
        if not self.router.pool:
            return
        ready = self.router.wait_ready(self.args.startup_timeout)
        if not self.closed:
            self.hub.publish(status="typing mode" if ready else "typing mode (Claude not ready: keyword match)")

    def touch(self) -> None:
        self.touched = time.monotonic()

    def cards_json(self) -> dict:
        hub = self.hub
        return {"cards": [{**c.to_json(), "private": is_private_card(c)} for c in hub.cards if not is_avoid_card(c)],
                "pinned": [c.id for c in hub.pinned], "avoid": avoid_phrases(hub.cards),
                "scoring_enabled": not self.args.no_claude,
                "rubric": {key: {"weight": weight, "criterion": criterion, "anchors": anchors}
                           for key, (weight, criterion, anchors) in RUBRIC.items()}}

    def suggest_resume(self, markdown: str) -> list[dict]:
        if self.args.no_claude:
            raise PracticeConflict("Résumé suggestions are disabled on this host.")
        bullets = resume_bullets(markdown)
        if not bullets:
            raise ValueError("No eligible bullets found. Try single-line Markdown bullets under a public heading.")
        if not self.resume_lock.acquire(blocking=False):
            raise PracticeConflict("Résumé suggestions are already being generated.")
        try:
            with self.hub._lock:
                if self.closed:
                    raise PracticeConflict("The session expired. Start a new session and try again.")
                focus = session_averages(self.hub.practice["log"]).get("priority")
            try:
                reply = claude_once(resume_prompt(bullets, RESUME_FOCUS.get(focus, "")), self.args.coach_model,
                                    self.args.coach_timeout, self.router.workdir)
            except (subprocess.SubprocessError, OSError, RuntimeError, KeyError, ValueError) as exc:
                log(f"Résumé review failed: {type(exc).__name__}")
                raise RuntimeError("Résumé suggestions are unavailable. Please retry.") from exc
            if self.closed:
                raise PracticeConflict("The session expired. Start a new session and try again.")
            suggestions = resume_suggestions(reply, bullets)
            if suggestions is None:
                raise RuntimeError("The coach returned an invalid résumé review. Please retry.")
            return suggestions
        finally:
            self.resume_lock.release()

    def ask(self, raw: str) -> None:
        text = clean_utterance(raw)
        if not text:
            return
        if self.hub.mode == "practice":
            self.practice.add(text)
            return
        item = self.hub.heard(text, None)
        threading.Thread(target=self._route, args=(item,), daemon=True).start()

    def _route(self, item: dict) -> None:
        t0 = time.monotonic()
        elapsed = lambda: round((time.monotonic() - t0) * 1000)  # noqa: E731
        result = self.router.route(item["heard"], self.hub.context_before(item, self.args.context_lines),
                                   on_preview=lambda r: self.hub.preview(item, r, elapsed()))
        self.hub.resolved(item, result, elapsed())

    def act(self, action: str, body: str) -> bool:
        """Page buttons. Returns False for an unknown action."""
        with self.hub._lock:
            if self.closed:
                raise PracticeConflict("The session expired. Start a new session and try again.")
            return self._act(action, body)

    def _act(self, action: str, body: str) -> bool:
        hub, practice = self.hub, self.practice
        question_id, answer = None, body.strip()
        if action in ("practice/next", "practice/listen", "practice/done") and answer.startswith("{"):
            try:
                payload = json.loads(body)
            except json.JSONDecodeError as exc:
                raise PracticeConflict("Invalid practice submission.") from exc
            question_id, answer = payload.get("question_id"), payload.get("answer", "")
            if type(question_id) is not int or not isinstance(answer, str):
                raise PracticeConflict("Invalid practice submission.")
        if action == "ask":
            self.ask(body)
        elif action == "mode/live":
            hub.publish(mode="live", practice={**hub.practice, "collecting": False})
        elif action == "mode/practice":
            hub.publish(mode="practice", partial="")
            if hub.practice["question"] and not hub.practice["feedback"]:
                practice.listen()
        elif action == "practice/next":
            practice.next(question_id)
        elif action == "practice/listen":
            practice.listen(question_id)
        elif action == "practice/done":
            practice.done(answer or None, question_id)
        elif action == "practice/report":
            practice.report()
        elif action == "practice/reset":
            practice.reset()
        elif action == "practice/ladder":
            practice.ladder()
        else:
            return False
        return True

    def close(self) -> None:
        with self.hub._lock:
            if self.closed:
                return
            self.closed = self.practice.closed = True
            self.hub.publish()
        self.router.close()
        shutil.rmtree(self.router.workdir, ignore_errors=True)
        log("session closed")
