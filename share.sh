#!/usr/bin/env bash
# Share Interview Cue over HTTPS through a Cloudflare quick tunnel (no account needed).
# The host serves only 127.0.0.1; the tunnel is the one way in, and the access key still applies.
# Anyone with the link uses this computer's claude quota. Ctrl+C stops both.
set -euo pipefail
cd "$(dirname "$0")"
PORT="${PORT:-8765}"
command -v cloudflared >/dev/null || { echo "install cloudflared first: brew install cloudflared" >&2; exit 1; }

log="$(mktemp -t interview-cue-tunnel)"
python3 server.py --host 127.0.0.1 --port "$PORT" "$@" &
server=$!
cloudflared tunnel --no-autoupdate --url "http://127.0.0.1:$PORT" >"$log" 2>&1 &
tunnel=$!
trap 'kill $server $tunnel 2>/dev/null; rm -f "$log"' EXIT INT TERM

url=""
for _ in $(seq 60); do
  url="$(grep -oE 'https://[a-z0-9-]+\.trycloudflare\.com' "$log" | head -1 || true)"
  [ -n "$url" ] && [ -s .cue-key ] && break
  sleep 1
done
[ -n "$url" ] || { echo "tunnel did not start; log:" >&2; cat "$log" >&2; exit 1; }
echo "[interview-cue] share this HTTPS link:  $url/?k=$(tr -d '[:space:]' < .cue-key)"
wait $server
