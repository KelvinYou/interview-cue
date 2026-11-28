import io
import json
import os
import unittest
import urllib.error
from unittest import mock

from cue import engine, groq
from cue.core import parse_prep
from tests.test_core import PREP, args


def sse(*pieces):
    lines = [f'data: {json.dumps({"choices": [{"delta": {"content": p}}]})}\n'.encode() for p in pieces]
    return lines + [b"\n", b"data: [DONE]\n"]


class FakeResponse(list):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class StreamTests(unittest.TestCase):
    def test_joins_content_deltas_and_reports_progress(self):
        seen = []
        lines = [b": keep-alive\n", b'data: {"choices": [{"delta": {"role": "assistant"}}]}\n', *sse('{"a"', ": 1}")]
        self.assertEqual(groq.stream_text(lines, seen.append), '{"a": 1}')
        self.assertEqual(seen, ['{"a"', '{"a": 1}'])

    def test_stream_error_raises(self):
        with self.assertRaises(RuntimeError):
            groq.stream_text([b'data: {"error": {"message": "rate limited"}}\n'])


class GroqPoolTests(unittest.TestCase):
    def test_request_carries_system_prompt_key_and_low_reasoning(self):
        sent = {}

        def opener(request, timeout):
            sent["body"], sent["auth"] = json.loads(request.data), request.get_header("Authorization")
            return FakeResponse(sse("ok"))
        pool = groq.GroqPool("openai/gpt-oss-120b", "SYS", "k1", opener)
        self.assertEqual(pool.ask("hi", timeout=2), "ok")
        self.assertEqual(sent["auth"], "Bearer k1")
        self.assertEqual([m["content"] for m in sent["body"]["messages"]], ["SYS", "hi"])
        self.assertEqual(sent["body"]["reasoning_effort"], "low")
        self.assertTrue(sent["body"]["stream"])

    def test_quota_error_becomes_runtime_error(self):
        def opener(request, timeout):
            raise urllib.error.HTTPError(groq.API_URL, 429, "Too Many Requests", {}, io.BytesIO())
        with self.assertRaisesRegex(RuntimeError, "429"):
            groq.GroqPool("m", "SYS", "k", opener).ask("hi", timeout=2)

    def test_missing_key_is_reported(self):
        with mock.patch.dict(os.environ, {groq.KEY_ENV: ""}):
            with self.assertRaisesRegex(RuntimeError, groq.KEY_ENV):
                groq.api_key()


class RouterTests(unittest.TestCase):
    def test_router_uses_groq_and_falls_back_to_keywords_on_quota(self):
        cards = parse_prep(PREP)
        rust = next(c for c in cards if c.title == "Do you know Rust?")
        with mock.patch.dict(os.environ, {groq.KEY_ENV: "k"}):
            router = engine.Router(cards, args(live_provider="groq", groq_model="m"))
        self.assertIsInstance(router.pool, groq.GroqPool)
        self.assertTrue(router.wait_ready(1))
        reply = json.dumps({"question": True, "card": rust.id, "keywords": ["Go daily"]})
        router.pool.opener = lambda request, timeout: FakeResponse(sse(reply[:10], reply[10:]))
        previews = []
        r = router.route("you know rust?", on_preview=previews.append)
        self.assertEqual((r.card, r.keywords), (rust, ["Go daily"]))
        self.assertEqual(previews[-1].card, rust)

        def quota(request, timeout):
            raise urllib.error.HTTPError(groq.API_URL, 429, "Too Many Requests", {}, io.BytesIO())
        router.pool.opener = quota
        r = router.route("why are you leaving")
        self.assertEqual((r.card.title, r.source), ("Why are you leaving?", "keyword"))


if __name__ == "__main__":
    unittest.main()
