"""Tests for server.py: access key, per-visitor sessions, limits."""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import server  # noqa: E402
from cue.session import make_args  # noqa: E402

NOTE = """## Tell me about yourself

> I am a developer.

## Questions

| Question | Answer |
| :--- | :--- |
| Why are you leaving your current job? | "More ownership." |
"""
KEY = "secret-key"


class ServerTests(unittest.TestCase):
    def setUp(self):
        opts = argparse.Namespace(max_sessions=2, idle_minutes=45)
        self.registry = server.Registry(opts, make_args(no_claude=True, min_overlap=1))
        self.httpd = server.Server(("127.0.0.1", 0), server.make_handler(self.registry, KEY))
        self.httpd.daemon_threads = True
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def tearDown(self):
        self.registry.close_all()
        self.httpd.shutdown()
        self.httpd.server_close()

    def call(self, method, path, body=None, key=KEY):
        url = self.base + path + (f"?k={key}" if key is not None else "")
        req = urllib.request.Request(url, data=body.encode() if body is not None else None, method=method)
        try:
            with urllib.request.urlopen(req, timeout=5) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as exc:
            with exc:
                return exc.code, exc.read()

    def create(self, text=NOTE):
        status, body = self.call("POST", "/api/session", json.dumps({"docs": [{"name": "a.md", "text": text}]}))
        return status, json.loads(body)

    def test_page_is_open_but_the_api_needs_the_key(self):
        self.assertEqual(self.call("GET", "/", key=None)[0], 200)
        self.assertEqual(self.call("GET", "/api/health", key=None)[0], 403)
        self.assertEqual(self.call("GET", "/api/health", key="wrong")[0], 403)
        self.assertEqual(self.call("POST", "/api/session", "{}", key="wrong")[0], 403)
        self.assertEqual(self.call("GET", "/api/health")[0], 200)

    def test_astryx_theme_files_are_served_and_nothing_else(self):
        status, body = self.call("GET", "/astryx/theme.css", key=None)
        self.assertEqual(status, 200)
        self.assertIn(b"data-astryx-theme", body)
        self.assertEqual(self.call("GET", "/astryx/fonts/figtree-latin-400-normal.woff2", key=None)[0], 200)
        for path in ("/astryx/README.md", "/astryx/../server.py", "/astryx/%2e%2e/server.py", "/astryx/nope.css"):
            self.assertEqual(self.call("GET", path, key=None)[0], 404, path)

    def test_session_builds_cards_from_the_notes_it_was_sent(self):
        status, made = self.create()
        self.assertEqual((status, made["cards"]), (200, 2))
        status, body = self.call("GET", f"/api/{made['sid']}/cards")
        titles = [c["title"] for c in json.loads(body)["cards"]]
        self.assertEqual(titles, ["Tell me about yourself", "Why are you leaving your current job?"])

    def test_sessions_do_not_share_cards_or_questions(self):
        _, a = self.create()
        _, b = self.create("## Other topic\n\n> Only in B.\n")
        self.call("POST", f"/api/{a['sid']}/ask", "why are you leaving your current job")
        deadline = time.time() + 3
        while time.time() < deadline and not self.registry.get(a["sid"]).hub.history[:1] or \
                self.registry.get(a["sid"]).hub.history[0]["route_ms"] is None:
            time.sleep(0.05)
        self.assertEqual(len(self.registry.get(a["sid"]).hub.history), 1)
        self.assertEqual(self.registry.get(b["sid"]).hub.history, [])
        titles_b = [c["title"] for c in json.loads(self.call("GET", f"/api/{b['sid']}/cards")[1])["cards"]]
        self.assertEqual(titles_b, ["Other topic"])

    def test_state_polling_returns_the_snapshot_and_needs_the_key(self):
        _, made = self.create()
        self.call("POST", f"/api/{made['sid']}/ask", "why are you leaving your current job")
        deadline = time.time() + 3
        while time.time() < deadline:
            status, body = self.call("GET", f"/api/{made['sid']}/state")
            snap = json.loads(body)
            if snap["history"] and snap["history"][0]["route_ms"] is not None:
                break
            time.sleep(0.05)
        self.assertEqual(status, 200)
        self.assertEqual(snap["history"][0]["heard"], "why are you leaving your current job")
        self.assertEqual(self.call("GET", f"/api/{made['sid']}/state", key="wrong")[0], 403)
        self.assertEqual(self.call("GET", "/api/nope/state")[0], 404)

    def test_bad_notes_are_rejected_with_a_reason(self):
        self.assertEqual(self.call("POST", "/api/session", "{nope")[0], 400)
        self.assertEqual(self.call("POST", "/api/session", json.dumps({"docs": []}))[0], 400)
        status, err = self.create("plain text with no headings")
        self.assertEqual(status, 400)
        self.assertIn("no cards", err["error"])
        self.assertEqual(self.registry.sessions, {})

    def test_the_host_limits_open_sessions(self):
        self.assertEqual(self.create()[0], 200)
        self.assertEqual(self.create()[0], 200)
        status, err = self.create()
        self.assertEqual(status, 503)
        self.assertIn("busy", err["error"])

    def test_unknown_and_closed_sessions_are_404(self):
        self.assertEqual(self.call("GET", "/api/nope/cards")[0], 404)
        _, made = self.create()
        self.assertEqual(self.call("POST", f"/api/{made['sid']}/practice/nonsense")[0], 404)
        self.assertEqual(self.call("POST", f"/api/{made['sid']}/close")[0], 204)
        self.assertEqual(self.call("GET", f"/api/{made['sid']}/cards")[0], 404)

    def test_idle_sessions_are_reaped(self):
        _, made = self.create()
        self.registry.sessions[made["sid"]].touched = time.monotonic() - 10_000
        limit = self.registry.args.idle_minutes * 60
        stale = [sid for sid, s in self.registry.sessions.items() if time.monotonic() - s.touched > limit]
        for sid in stale:
            self.registry.close(sid)
        self.assertEqual(self.registry.sessions, {})

    def test_unused_browser_connections_leave_no_traceback(self):
        import io
        from contextlib import redirect_stderr
        for exc in (OSError(57, "Socket is not connected"), ConnectionResetError(), BrokenPipeError()):
            buf = io.StringIO()
            try:
                raise exc
            except OSError:
                with redirect_stderr(buf):
                    self.httpd.handle_error(None, ("10.0.0.2", 1))
            self.assertEqual(buf.getvalue(), "")
        buf = io.StringIO()
        try:
            raise ValueError("a real bug")
        except ValueError:
            with redirect_stderr(buf):
                self.httpd.handle_error(None, ("10.0.0.2", 1))
        self.assertIn("a real bug", buf.getvalue())

    def test_share_link_uses_wifi_not_the_vpn_tunnel(self):
        sample = (
            "lo0: flags=8049<UP,LOOPBACK> mtu 16384\n\tinet 127.0.0.1 netmask 0xff000000\n"
            "en0: flags=8863<UP,BROADCAST> mtu 1500\n\tether aa:bb\n\tinet 192.168.9.183 netmask 0xfffffc00 broadcast 192.168.11.255\n"
            "awdl0: flags=8943<UP> mtu 1500\n\tinet6 fe80::1\n"
            "utun4: flags=8051<UP,POINTOPOINT> mtu 1400\n\tinet 10.9.16.64 --> 10.9.16.64 netmask 0xffffffff\n"
            "en5: flags=8863<UP> mtu 1500\n\tinet 169.254.3.4 netmask 0xffff0000\n")
        self.assertEqual(server.parse_ifconfig(sample), [("en0", "192.168.9.183")])

    def test_oversized_body_is_refused(self):
        old = server.MAX_BODY
        server.MAX_BODY = 100
        try:
            self.assertEqual(self.call("POST", "/api/session", "x" * 500)[0], 413)
        finally:
            server.MAX_BODY = old

    def test_notes_are_not_written_to_disk(self):
        marker = "UNIQUE-MARKER-9f3a"
        self.create(NOTE + f"\n## {marker}\n\n> text\n")
        for path in ROOT.rglob("*"):
            if path.is_file() and ".git" not in path.parts and path.suffix in {".md", ".txt", ".json", ".log"}:
                self.assertNotIn(marker, path.read_text(errors="ignore"), path)


if __name__ == "__main__":
    unittest.main()
