#!/usr/bin/env python3
"""Interview Cue host: serves the page on the local network and runs Claude for each visitor's session.

    python3 server.py                 # prints the link to share on this Wi-Fi

Notes never touch this machine's disk: the page keeps them in the visitor's browser and sends them
here in memory when a session starts. The host's own `claude` login drafts the answers.
"""
from __future__ import annotations

import argparse
import errno
import hmac
import json
import queue
import secrets
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from cue.engine import PracticeConflict  # noqa: E402
from cue.groq import api_key as groq_api_key  # noqa: E402
from cue.session import NoCards, Session, make_args  # noqa: E402

PAGE = ROOT / "web" / "index.html"
# Vendored Astryx theme: served by exact file name only, so no request can reach outside the folder.
ASSET_TYPES = {".css": "text/css; charset=utf-8", ".woff2": "font/woff2", ".txt": "text/plain; charset=utf-8"}
ASSETS = {p.relative_to(ROOT / "web").as_posix(): p for p in (ROOT / "web" / "astryx").rglob("*")
          if p.is_file() and p.suffix in ASSET_TYPES}
KEY_FILE = ROOT / ".cue-key"
MAX_BODY = 4 * 1024 * 1024
MAX_DOCS, MAX_DOC_CHARS = 40, 1_000_000


class Registry:
    def __init__(self, args: argparse.Namespace, cue_args) -> None:
        self.args, self.cue_args = args, cue_args
        self.sessions: dict[str, Session] = {}
        self.lock = threading.Lock()

    def create(self, docs: list[tuple[str, str]], role: str = "") -> tuple[str, Session]:
        with self.lock:
            if len(self.sessions) >= self.args.max_sessions:
                raise RuntimeError(f"host is busy ({self.args.max_sessions} sessions open); try again in a few minutes")
            session = Session(docs, self.cue_args, role)
            sid = secrets.token_urlsafe(9)
            self.sessions[sid] = session
            return sid, session

    def get(self, sid: str) -> Session | None:
        with self.lock:
            session = self.sessions.get(sid)
        if session:
            session.touch()
        return session

    def close(self, sid: str) -> None:
        with self.lock:
            session = self.sessions.pop(sid, None)
        if session:
            session.close()

    def reap(self) -> None:
        limit = self.args.idle_minutes * 60
        while True:
            time.sleep(30)
            with self.lock:
                stale = [sid for sid, s in self.sessions.items() if time.monotonic() - s.touched > limit]
            for sid in stale:
                self.close(sid)

    def close_all(self) -> None:
        for sid in list(self.sessions):
            self.close(sid)


def parse_object(raw: str) -> dict:
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("Send a JSON object.")
    return data


def parse_docs(data: dict) -> list[tuple[str, str]]:
    docs = data.get("docs")
    if not isinstance(docs, list) or not docs:
        raise ValueError("send at least one note")
    if len(docs) > MAX_DOCS:
        raise ValueError(f"at most {MAX_DOCS} notes per session")
    out = []
    for d in docs:
        if not isinstance(d, dict):
            raise ValueError("Each note must be a JSON object.")
        name, text = str(d.get("name", "note.md"))[:120], d.get("text", "")
        if not isinstance(text, str) or not text.strip():
            continue
        if len(text) > MAX_DOC_CHARS:
            raise ValueError(f"{name} is too long")
        out.append((name, text))
    if not out:
        raise ValueError("the notes are empty")
    return out


def make_handler(registry: Registry, key: str):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):  # nothing is logged: no questions, answers or notes
            pass

        def _send(self, code: int, body: bytes = b"", ctype: str = "text/plain; charset=utf-8",
                  cache: str = "no-store") -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache)
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj) -> None:
            self._send(code, json.dumps(obj).encode(), "application/json")

        def _route(self) -> tuple[list[str], dict] | None:
            """Path parts and query, or None after answering 403 for a wrong key."""
            url = urlsplit(self.path)
            query = parse_qs(url.query)
            parts = [p for p in url.path.split("/") if p]
            if parts[:1] == ["api"]:
                given = (query.get("k") or [""])[0]
                if not hmac.compare_digest(given.encode(), key.encode()):
                    self._json(403, {"error": "wrong or missing key: open the link the host printed"})
                    return None
            return parts, query

        def do_GET(self):
            routed = self._route()
            if routed is None:
                return
            parts, _ = routed
            if not parts:
                self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif parts[0] == "astryx":
                asset = ASSETS.get("/".join(parts))
                if asset is None:
                    self._send(404, b"not found")
                else:
                    self._send(200, asset.read_bytes(), ASSET_TYPES[asset.suffix], "public, max-age=86400")
            elif parts == ["api", "health"]:
                self._json(200, {"sessions": len(registry.sessions), "max": registry.args.max_sessions})
            elif len(parts) == 3 and parts[0] == "api" and parts[2] in ("cards", "events", "state"):
                session = registry.get(parts[1])
                if session is None:
                    self._json(404, {"error": "session expired"})
                elif parts[2] == "cards":
                    self._json(200, session.cards_json())
                elif parts[2] == "state":  # polling fallback for proxies that buffer the event stream
                    session.touch()
                    with session.hub._lock:  # items change under this lock while a route resolves
                        snapshot = json.loads(json.dumps(session.hub.snapshot()))
                    self._json(200, snapshot)
                else:
                    self._events(session)
            else:
                self._send(404, b"not found")

        def _events(self, session: Session) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            q = session.hub.subscribe()
            try:
                while not session.closed:
                    try:
                        snapshot = q.get(timeout=15)
                        if session.closed:
                            break
                        self.wfile.write(f"data: {snapshot}\n\n".encode())
                    except queue.Empty:
                        self.wfile.write(b": ping\n\n")
                    self.wfile.flush()
                    session.touch()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            finally:
                session.hub.unsubscribe(q)

        def do_POST(self):
            routed = self._route()
            if routed is None:
                return
            parts, _ = routed
            try:
                length = int(self.headers.get("Content-Length", "0") or 0)
            except ValueError:
                length = -1
            if length < 0:
                self._json(400, {"error": "Invalid request length."})
                return
            if length > MAX_BODY:
                self._json(413, {"error": "too much text"})
                return
            raw = self.rfile.read(length).decode("utf-8", "replace") if length else ""
            if parts == ["api", "session"]:
                try:
                    data = parse_object(raw)
                    role = data.get("role", "")
                    if not isinstance(role, str) or len(role) > 4000:
                        raise ValueError("Keep role context under 4,000 characters.")
                    sid, session = registry.create(parse_docs(data), role.strip())
                except (ValueError, NoCards) as exc:
                    self._json(400, {"error": str(exc)})
                except RuntimeError as exc:
                    self._json(503, {"error": str(exc)})
                else:
                    self._json(200, {"sid": sid, "cards": len(session.cards)})
                return
            if len(parts) >= 3 and parts[0] == "api":
                sid, action = parts[1], "/".join(parts[2:])
                if action == "close":
                    registry.close(sid)
                    self._send(204)
                    return
                session = registry.get(sid)
                if session is None:
                    self._json(404, {"error": "session expired"})
                else:
                    try:
                        if action == "resume/suggest":
                            markdown = parse_object(raw).get("markdown")
                            if not isinstance(markdown, str) or not markdown.strip() or len(markdown) > 60_000:
                                raise ValueError("Choose a Markdown résumé under 60,000 characters.")
                            self._json(200, {"suggestions": session.suggest_resume(markdown)})
                        elif session.act(action, raw):
                            self._send(204)
                        else:
                            self._send(404, b"not found")
                    except PracticeConflict as exc:
                        self._json(409, {"error": str(exc)})
                    except ValueError as exc:
                        self._json(400, {"error": str(exc)})
                    except RuntimeError as exc:
                        self._json(503, {"error": str(exc)})
                return
            self._send(404, b"not found")

    return Handler


class Server(ThreadingHTTPServer):
    daemon_threads = True
    DROPPED = (errno.ENOTCONN, errno.EPIPE, errno.ECONNRESET, errno.ECONNABORTED)

    def handle_error(self, request, client_address) -> None:
        """Browsers open spare connections and close them unused; that is not an error worth a traceback."""
        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionError, TimeoutError)) or (isinstance(exc, OSError) and exc.errno in self.DROPPED):
            return
        super().handle_error(request, client_address)


LAN_NAMES = ("en", "eth", "wlan", "wl")  # Wi-Fi and Ethernet; never VPN tunnels (utun, tun, ppp), bridges or loopback


def parse_ifconfig(text: str) -> list[tuple[str, str]]:
    """(interface, IPv4) for Wi-Fi and Ethernet, from `ifconfig` output."""
    found, name = [], ""
    for line in text.splitlines():
        if line and not line[0].isspace() and ":" in line:
            name = line.split(":", 1)[0]
        elif line.strip().startswith("inet ") and name.startswith(LAN_NAMES):
            ip = line.split()[1]
            if not ip.startswith(("127.", "169.254.")):
                found.append((name, ip))
    return found


def lan_addresses() -> list[tuple[str, str]]:
    """Addresses other devices on this Wi-Fi can reach, Wi-Fi first. A company VPN often owns the default
    route, so the usual 'which interface reaches the internet' trick would hand out the VPN address."""
    try:
        out = subprocess.run(["ifconfig"], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        out = ""
    found = parse_ifconfig(out)
    return sorted(found, key=lambda x: x[0] != "en0")


def load_key(explicit: str | None) -> str:
    if explicit:
        return explicit
    if KEY_FILE.is_file() and KEY_FILE.read_text().strip():
        return KEY_FILE.read_text().strip()
    key = secrets.token_urlsafe(12)
    KEY_FILE.write_text(key + "\n")
    KEY_FILE.chmod(0o600)
    return key


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="0.0.0.0", help="0.0.0.0 shares on the local network; 127.0.0.1 only this machine")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--key", help="access key (default: random, saved in .cue-key so the link stays the same)")
    ap.add_argument("--max-sessions", type=int, default=3)
    ap.add_argument("--idle-minutes", type=float, default=45)
    ap.add_argument("--claude-model", default="haiku", help="live cue cards")
    ap.add_argument("--coach-model", default="sonnet", help="practice coaching, questions and gap questions")
    ap.add_argument("--live-provider", choices=("claude", "groq"), default="claude",
                    help="live cue cards: the host's claude login, or Groq's free API (needs GROQ_API_KEY)")
    ap.add_argument("--groq-model", default="openai/gpt-oss-120b", help="live cue cards with --live-provider groq")
    ap.add_argument("--no-claude", action="store_true", help="keyword matching only (offline)")
    args = ap.parse_args(argv)
    if args.live_provider == "groq":
        try:
            groq_api_key()
        except RuntimeError as exc:
            ap.error(str(exc))

    key = load_key(args.key)
    cue_args = make_args(claude_model=args.claude_model, coach_model=args.coach_model, no_claude=args.no_claude,
                         live_provider=args.live_provider, groq_model=args.groq_model)
    registry = Registry(args, cue_args)
    threading.Thread(target=registry.reap, daemon=True).start()
    server = Server((args.host, args.port), make_handler(registry, key))
    if args.host == "0.0.0.0":
        found = lan_addresses()
        if found:
            print(f"[interview-cue] share this link on the same Wi-Fi:  http://{found[0][1]}:{args.port}/?k={key}", flush=True)
            for name, ip in found[1:]:
                print(f"[interview-cue] other address ({name}):  http://{ip}:{args.port}/?k={key}", flush=True)
        else:
            print(f"[interview-cue] no Wi-Fi address found; this computer only:  http://127.0.0.1:{args.port}/?k={key}", flush=True)
    else:
        print(f"[interview-cue] open  http://{args.host}:{args.port}/?k={key}", flush=True)
    live = f"Groq {args.groq_model}" if args.live_provider == "groq" else args.claude_model
    print(f"[interview-cue] {live} for cue cards, {args.coach_model} for coaching; up to {args.max_sessions} "
          f"sessions; notes stay in each visitor's browser (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        registry.close_all()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
