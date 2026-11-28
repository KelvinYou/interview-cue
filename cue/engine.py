"""Per-session engine: Claude router (Haiku), practice coach (Sonnet), and the state the page shows.

Typing-only: no microphone or Whisper. Notes arrive from the browser and live in memory.
"""
from __future__ import annotations

import argparse
import json
import queue
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import time

from .core import (Card, RouteResult, clean_utterance, feedback_prompt, lexical_match, parse_feedback,
                   parse_practice_questions, parse_router_reply, parse_session_report, session_averages,
                   session_report_prompt, practice_questions_prompt, preview_from_partial, router_system_prompt,
                   router_user_message, _json_object, LADDER, estimate_seconds, next_ladder_target,
                   session_coverage, shareable_cards, is_avoid_card)
from .groq import GroqPool, api_key as groq_api_key

CLAUDE_FLAGS = ["--tools", "", "--strict-mcp-config", "--disable-slash-commands",
                "--no-session-persistence", "--setting-sources", ""]
WARMUP_LINE = "(call connected)"


def log(msg: str) -> None:
    print(f"[interview-cue] {msg}", file=sys.stderr, flush=True)


class ClaudeSession:
    """One long-lived `claude -p` in stream-json mode: ~0.7 s per answer instead of ~3 s per process."""

    def __init__(self, exe: str, model: str, system: str, cwd: str, effort: str = "low") -> None:
        # effort is explicit: left to the environment, adaptive thinking can triple time to first token
        cmd = [exe, "-p", "--model", model, "--effort", effort, *CLAUDE_FLAGS, "--system-prompt", system,
               "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
               "--include-partial-messages"]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, text=True, bufsize=1, cwd=cwd)
        self.lines: queue.Queue = queue.Queue()
        self.turns = 0
        self.limit = 0  # set by the pool
        self.replaced = False
        self.dead = False
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self) -> None:
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            self.lines.put(line)
        self.lines.put(None)

    def ask(self, text: str, timeout: float, on_text=None) -> str:
        """Send one line; on_text(text_so_far) is called as the reply streams in."""
        if self.dead:
            raise RuntimeError("claude session closed")
        msg = {"type": "user", "message": {"role": "user", "content": text}}
        try:
            assert self.proc.stdin is not None
            self.proc.stdin.write(json.dumps(msg) + "\n")
            self.proc.stdin.flush()
        except (OSError, ValueError) as exc:
            self.close()
            raise RuntimeError(f"claude session write failed: {exc}") from exc
        deadline = time.monotonic() + timeout
        streamed = ""
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self.close()
                raise TimeoutError(f"claude took over {timeout:.0f}s")
            try:
                line = self.lines.get(timeout=remaining)
            except queue.Empty:
                continue
            if line is None:
                self.close()
                raise RuntimeError("claude session exited")
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue
            if data.get("type") == "stream_event" and on_text is not None:
                delta = (data.get("event") or {}).get("delta") or {}
                if delta.get("type") == "text_delta":
                    streamed += delta.get("text", "")
                    try:
                        on_text(streamed)
                    except Exception as exc:  # noqa: BLE001 — a display callback must not kill the session
                        log(f"preview callback failed: {type(exc).__name__}")
            if data.get("type") == "result":
                self.turns += 1
                if data.get("is_error"):
                    raise RuntimeError(str(data.get("result") or "claude returned an error")[:200])
                return data.get("result") or ""

    def close(self) -> None:
        self.dead = True
        try:
            if self.proc.stdin:
                self.proc.stdin.close()
        except OSError:
            pass
        if self.proc.poll() is None:
            self.proc.terminate()


class ClaudePool:
    """Warm sessions handed out one request at a time; recycled after max_turns to bound history."""

    def __init__(self, factory, size: int, max_turns: int, spawn_retries: int = 3) -> None:
        self.factory, self.max_turns, self.spawn_retries = factory, max_turns, spawn_retries
        self.idle: queue.Queue = queue.Queue()
        self.alive = 0     # warmed sessions, idle or busy
        self.pending = 0   # sessions still starting
        self._lock = threading.Lock()
        self._all: list[ClaudeSession] = []
        for _ in range(size):
            self._spawn()

    @property
    def broken(self) -> bool:
        with self._lock:
            return self.alive == 0 and self.pending == 0

    def _spawn(self) -> None:
        with self._lock:
            self.pending += 1

        def run() -> None:
            try:
                for attempt in range(self.spawn_retries):
                    session = self.factory()
                    # jitter so sessions do not all recycle (and pay start-up) on the same line
                    session.limit = self.max_turns + random.randint(0, max(1, self.max_turns // 2))
                    with self._lock:
                        self._all = [s for s in self._all if not s.dead] + [session]
                    try:
                        session.ask(WARMUP_LINE, timeout=60)
                        with self._lock:
                            self.alive += 1
                        self.idle.put(session)
                        return
                    except (RuntimeError, TimeoutError) as exc:
                        log(f"Claude warm-up failed ({attempt + 1}/{self.spawn_retries}): {type(exc).__name__}")
                        session.close()
                        time.sleep(1 + attempt)
            finally:
                with self._lock:
                    self.pending -= 1
        threading.Thread(target=run, daemon=True).start()

    def ready(self) -> int:
        return self.idle.qsize()

    def ask(self, text: str, timeout: float, on_text=None, valid=None) -> str:
        """valid(reply) -> False retires that session: a session that went off-format once may again."""
        if self.broken:
            raise RuntimeError("claude unavailable")
        try:
            session = self.idle.get(timeout=timeout)
        except queue.Empty as exc:
            raise TimeoutError("no free claude session") from exc
        try:
            reply = session.ask(text, timeout, on_text)
            if valid is not None and not valid(reply):
                session.close()
            return reply
        finally:
            if not session.replaced and (session.dead or session.turns >= session.limit - 3):
                session.replaced = True  # start the successor while this one still serves
                self._spawn()
            if session.dead or session.turns >= session.limit:
                session.close()
                with self._lock:
                    self.alive -= 1
            else:
                self.idle.put(session)

    def close(self) -> None:
        with self._lock:
            for s in self._all:
                s.close()


def claude_once(prompt: str, model: str, timeout: float, cwd: str, effort: str = "medium") -> str:
    """Single stateless call, for slow non-live work (practice questions, feedback, eval sets)."""
    exe = shutil.which("claude")
    if not exe:
        raise RuntimeError("claude CLI not found")
    cmd = [exe, "-p", "--model", model, "--effort", effort, *CLAUDE_FLAGS, "--system-prompt",
           "Reply with JSON only, no prose.", "--output-format", "json"]
    done = subprocess.run(cmd, input=prompt, capture_output=True, text=True, cwd=cwd, timeout=timeout, check=True)
    return json.loads(done.stdout)["result"]


class Router:
    def __init__(self, cards: list[Card], args: argparse.Namespace) -> None:
        self.cards, self.args = shareable_cards(cards), args
        self.matchable = [c for c in self.cards if not is_avoid_card(c)]
        self.workdir = tempfile.mkdtemp(prefix="interview-cue-")  # no project CLAUDE.md here
        self.pool: ClaudePool | GroqPool | None = None
        provider = getattr(args, "live_provider", "claude")
        if provider == "groq":
            self.pool = GroqPool(args.groq_model, router_system_prompt(self.cards, args.keywords), groq_api_key())
            return
        exe = None if args.no_claude else shutil.which("claude")
        if exe:
            system = router_system_prompt(self.cards, args.keywords)
            self.pool = ClaudePool(lambda: ClaudeSession(exe, args.claude_model, system, self.workdir, args.effort),
                                   args.sessions, args.max_turns)

    def route(self, utterance: str, context: list[str] | None = None, on_preview=None) -> RouteResult:
        """on_preview(RouteResult) fires as soon as the streamed reply names a card, before the draft."""
        if self.pool:
            shown: dict = {}

            def on_text(text: str) -> None:
                preview = preview_from_partial(text, self.cards, self.args.keywords)
                key = preview and (preview.card.id, tuple(preview.keywords))
                if preview and on_preview and key != shown.get("key"):
                    shown["key"] = key
                    on_preview(preview)
            try:
                reply = self.pool.ask(router_user_message(utterance, context or []), self.args.claude_timeout, on_text,
                                      valid=lambda r: _json_object(r) is not None)
                result = parse_router_reply(reply, self.cards, self.args.keywords, self.args.draft_chars)
                if result is not None:
                    return result
                log("unusable Claude reply")
            except (RuntimeError, TimeoutError, OSError) as exc:
                log(f"Model router failed, using keyword match ({type(exc).__name__}: {exc})")
        card = lexical_match(utterance, self.matchable, self.args.min_overlap)
        return RouteResult(card=card, question=card is not None, source="keyword" if card else "none")

    def wait_ready(self, timeout: float) -> bool:
        if not self.pool:
            return True
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.pool.ready() >= 1 or self.pool.broken:
                return not self.pool.broken
            time.sleep(0.2)
        return False

    def close(self) -> None:
        if self.pool:
            self.pool.close()



class Hub:
    """Everything the page shows, pushed as one JSON snapshot per change over SSE."""

    def __init__(self, cards: list[Card], pinned: list[Card], history_size: int) -> None:
        self.cards, self.pinned, self.history_size = cards, pinned, history_size
        self.hold_ms = 0  # page keeps a card this long before a newer question replaces it
        self.by_id = {c.id: c for c in cards}
        self.status = "starting"
        self.paused = False
        self.mode = "live"
        self.partial = ""
        self.history: list[dict] = []
        self.current: dict | None = None
        self.practice: dict = {"question": None, "question_id": 0, "card": None, "answer": "", "collecting": False,
                               "feedback": None, "busy": False, "asked": 0,
                               "log": [], "report": None, "reporting": False,
                               # length ladder: target seconds for this answer (None = free length)
                               "ladder": False, "target": None, "started_at": None, "seconds": None,
                               "history": []}  # earlier sessions from the practice log, oldest first
        self._clients: list[queue.Queue] = []
        self._lock = threading.RLock()
        self._seq = 0

    def snapshot(self) -> dict:
        return {"status": self.status, "paused": self.paused, "mode": self.mode, "partial": self.partial,
                "hold_ms": self.hold_ms,
                "current": self.current, "history": self.history, "practice": self.practice}

    def publish(self, **changes) -> None:
        with self._lock:
            for key, value in changes.items():
                setattr(self, key, value)
            payload = json.dumps(self.snapshot())
            for q in self._clients:
                q.put(payload)

    def heard(self, text: str, stt_ms: int | None) -> dict:
        with self._lock:
            self._seq += 1
            item = {"seq": self._seq, "at": time.strftime("%H:%M:%S"), "heard": text, "result": None,
                    "stt_ms": stt_ms, "card_ms": None, "route_ms": None}
            self.history = ([item] + self.history)[: self.history_size]
            self.publish(partial="")
            return item

    def context_before(self, item: dict, n: int) -> list[str]:
        """The n lines heard before item, oldest first, each with the card it matched."""
        with self._lock:
            older = [h for h in self.history if h["seq"] < item["seq"]][:n]
        lines = []
        for h in reversed(older):
            card = (h["result"] or {}).get("card")
            lines.append(f'{h["heard"]}' + (f'  [matched: {card["title"]}]' if card else ""))
        return lines

    def preview(self, item: dict, result: RouteResult, card_ms: int) -> None:
        """Card named mid-stream: show it now, the drafted answer follows."""
        with self._lock:
            if item["route_ms"] is not None:
                return
            item["result"] = {**result.to_json(), "pending": True}
            item["card_ms"] = item.get("card_ms") or card_ms
            if not (self.current is not None and self.current["seq"] > item["seq"]):
                self.current = item
            self.publish()

    def resolved(self, item: dict, result: RouteResult, route_ms: int) -> None:
        with self._lock:
            item["result"], item["route_ms"] = result.to_json(), route_ms
            newer_shown = self.current is not None and self.current["seq"] > item["seq"]
            # Only a question replaces the card on screen: the candidate's own answers and the
            # interviewer's remarks still match cards, and swapping on them makes the view jump.
            if result.question and not newer_shown:
                self.current = item
            self.publish()

    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue()
        with self._lock:
            self._clients.append(q)
            q.put(json.dumps(self.snapshot()))
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self._lock:
            if q in self._clients:
                self._clients.remove(q)



class PracticeConflict(ValueError):
    pass


class Practice:
    """Practice transitions run under the hub lock, including model completions."""

    def __init__(self, hub: Hub, cards: list[Card], args: argparse.Namespace, workdir: str,
                 role: str = "") -> None:
        self.hub, self.args, self.workdir, self.role = hub, args, workdir, role
        self.cards = [c for c in shareable_cards(cards) if not is_avoid_card(c)]
        self.by_id = {c.id: c for c in self.cards}
        self.bank = [{"q": c.title, "card": c.id} for c in self.cards if c.kind == "qa"]
        random.shuffle(self.bank)
        self.generated = False
        self.generating = False
        self.upcoming: list[dict] = []
        self.epoch = 0
        self.closed = False

    def _update(self, **changes) -> None:
        self.hub.publish(practice={**self.hub.practice, **changes})

    def ladder(self) -> None:
        p = self.hub.practice
        on = not p["ladder"]
        self._update(ladder=on, target=(LADDER[0] if on and p["question"] and not p["feedback"] else None))

    def _generate(self) -> None:
        questions = []
        try:
            reply = claude_once(practice_questions_prompt(self.cards, self.args.practice_questions, self.role),
                                self.args.coach_model, self.args.coach_timeout, self.workdir)
            questions = parse_practice_questions(reply, self.cards)
            random.shuffle(questions)
        except (subprocess.SubprocessError, OSError, RuntimeError, KeyError, ValueError) as exc:
            log(f"Practice question generation failed: {type(exc).__name__}")
        with self.hub._lock:
            self.generating = False
            if not self.closed:
                existing = {item["q"].casefold() for item in self.bank}
                self.bank.extend(q for q in questions if q["q"].casefold() not in existing)

    def next(self, question_id: int | None = None) -> None:
        self._check_question(question_id)
        if not self.generated and self.cards and not self.args.no_claude and shutil.which("claude"):
            self.generated = self.generating = True
            threading.Thread(target=self._generate, daemon=True).start()
        p = dict(self.hub.practice)
        rung = next_ladder_target(p["target"]) if p["ladder"] and p["target"] and p["feedback"] else None
        if not rung:
            if self.upcoming:
                item = self.upcoming.pop(0)
            elif self.bank:
                item = self.bank[p["asked"] % len(self.bank)]
            elif self.generating:
                raise PracticeConflict("Practice questions are being prepared. Try again in a moment.")
            else:
                raise PracticeConflict("No practice questions yet. Add a public Question / Answer table to your notes.")
            p.update(question=item["q"], card=item["card"])
        p.update(answer="", collecting=False, feedback=None, busy=False, started_at=None, seconds=None,
                 target=rung or (LADDER[0] if p["ladder"] else None),
                 question_id=p["question_id"] + 1, asked=p["asked"] + (0 if rung else 1))
        self.hub.publish(mode="practice", practice=p)

    def _check_question(self, question_id: int | None) -> None:
        if question_id is not None and self.hub.practice["question_id"] != question_id:
            raise PracticeConflict("The practice question changed. Check the current question and try again.")

    def listen(self, question_id: int | None = None) -> None:
        self._check_question(question_id)
        p = self.hub.practice
        if self.hub.mode == "practice" and p["question"] and not (p["collecting"] or p["busy"] or p["feedback"]):
            self._update(collecting=True, started_at=int(time.time() * 1000))

    def add(self, text: str) -> None:
        p = self.hub.practice
        if p["collecting"]:
            self._update(answer=(p["answer"] + " " + text).strip())

    def done(self, typed: str | None, question_id: int | None = None) -> None:
        self._check_question(question_id)
        p = dict(self.hub.practice)
        if self.hub.mode != "practice" or not p["question"]:
            raise PracticeConflict("Start a practice question first.")
        if p["busy"] or (p["feedback"] and not p["feedback"].get("error")):
            raise PracticeConflict("This answer was already submitted.")
        answer = (typed or p["answer"]).strip()
        if not answer:
            raise PracticeConflict("Type an answer before submitting.")
        if len(answer) > 15000:
            raise PracticeConflict("Keep your practice answer under 15,000 characters.")
        seconds = estimate_seconds(answer)
        if self.args.no_claude:
            self._update(answer=answer, seconds=seconds, collecting=False,
                         feedback={"notice": "Answer recorded. AI scoring is disabled on this host."})
            return
        self._update(collecting=False, answer=answer, busy=True, seconds=seconds, feedback=None)
        card = self.by_id.get(p["card"])
        epoch = self.epoch

        def run() -> None:
            try:
                prompt = feedback_prompt(p["question"], card, answer, seconds, p["target"], self.role)
                reply = claude_once(prompt, self.args.coach_model, self.args.coach_timeout, self.workdir)
                feedback = parse_feedback(reply, answer)
            except (subprocess.SubprocessError, OSError, RuntimeError, KeyError, ValueError) as exc:
                log(f"Practice coaching failed: {type(exc).__name__}")
                feedback = {"error": "The coach is unavailable. Please retry your answer."}
            with self.hub._lock:
                cur = self.hub.practice
                if self.closed or self.epoch != epoch or cur["question_id"] != p["question_id"]:
                    return
                entries = cur["log"]
                if not feedback.get("error"):
                    entry = {"question": p["question"], "answer": answer, "card": p["card"],
                             "card_title": card.title if card else None, "seconds": seconds, "target": p["target"],
                             **{key: feedback[key] for key in ("score", "scores", "ratings", "scoring", "improve")}}
                    entries = entries + [entry]
                self._update(feedback=feedback, busy=False, log=entries)
        threading.Thread(target=run, daemon=True).start()

    def report(self) -> None:
        p = self.hub.practice
        if self.args.no_claude or p["reporting"] or not p["log"]:
            return
        entries = list(p["log"])
        averages = session_averages(entries)
        epoch = self.epoch
        self._update(reporting=True, collecting=False)

        def run() -> None:
            try:
                prompt = session_report_prompt(entries, averages, role=self.role)
                reply = claude_once(prompt, self.args.coach_model, self.args.coach_timeout * 2, self.workdir)
                report = parse_session_report(reply, averages)
            except (subprocess.SubprocessError, OSError, RuntimeError, KeyError, ValueError) as exc:
                log(f"Practice report failed: {type(exc).__name__}")
                report = {**parse_session_report(None, averages), "error": "The coach is unavailable. Please retry the report."}
            report.update(session_coverage(entries))
            with self.hub._lock:
                if self.closed or self.epoch != epoch:
                    return
                self.upcoming = [{"q": q, "card": None} for q in report["next_questions"]]
                self._update(report=report, reporting=False)
        threading.Thread(target=run, daemon=True).start()

    def reset(self) -> None:
        self.epoch += 1
        self._update(log=[], report=None, reporting=False, busy=False, collecting=False, feedback=None,
                     question=None, card=None, answer="", started_at=None, seconds=None, target=None,
                     asked=0, question_id=self.hub.practice["question_id"] + 1)
