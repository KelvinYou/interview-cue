"""Measure live card matching against hand-labelled cases.

    python3 -m cue.eval CASES.eval.yaml NOTES.md [NOTES.md ...] [--live-provider groq]

Each case: say (the line heard), optional context (earlier lines), expect (a card title, "draft",
null, or a list of acceptable answers), optional forbid (phrases a draft must never contain).
YAML case files need PyYAML; JSON files need nothing.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .core import case_passes, forbidden_hits, latency_summary, load_cards
from .session import DEFAULTS, make_args


def load_cases(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        data = json.loads(text)
    else:
        try:
            import yaml
        except ImportError as exc:
            raise SystemExit("YAML cases need PyYAML (pip install pyyaml), or convert the file to JSON") from exc
        data = yaml.safe_load(text)
    cases = data.get("cases") if isinstance(data, dict) else data
    if not isinstance(cases, list) or not all(isinstance(c, dict) and c.get("say") for c in cases):
        raise SystemExit(f"{path}: expected a list of cases, each with a 'say' line")
    return cases


def run(cases: list[dict], router) -> dict:
    rows, latencies = [], []
    for case in cases:
        start = time.monotonic()
        result = router.route(case["say"], [str(line) for line in case.get("context") or []])
        ms = (time.monotonic() - start) * 1000
        latencies.append(ms)
        rows.append({"say": case["say"], "expect": case.get("expect"), "passed": case_passes(case.get("expect"), result),
                     "forbidden": forbidden_hits(case.get("forbid"), result), "source": result.source,
                     "got": result.card.title if result.card else ("draft" if result.draft else None), "ms": round(ms)})
    passed = sum(r["passed"] for r in rows)
    return {"cases": len(rows), "passed": passed, "hit_rate": round(passed / len(rows), 3) if rows else 0.0,
            "forbidden": sum(bool(r["forbidden"]) for r in rows),
            "fallbacks": sum(r["source"] != "claude" for r in rows),
            "latency_ms": latency_summary(latencies), "rows": rows}


def report(summary: dict, label: str) -> str:
    lines = [f"{label}: {summary['passed']}/{summary['cases']} passed ({summary['hit_rate']:.0%}), "
             f"{summary['forbidden']} with forbidden phrases, {summary['fallbacks']} fell back to keywords",
             f"latency ms: {summary['latency_ms']}"]
    for r in summary["rows"]:
        if not r["passed"] or r["forbidden"]:
            why = f"forbidden {r['forbidden']}" if r["forbidden"] else f"got {r['got']!r}"
            lines.append(f"  FAIL [{r['source']}, {r['ms']} ms] {r['say']!r}: {why}; expected {r['expect']!r}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cases", type=Path)
    ap.add_argument("notes", type=Path, nargs="+", help="Markdown notes, as imported into the app")
    ap.add_argument("--live-provider", choices=("claude", "groq"), default="claude")
    ap.add_argument("--claude-model", default=DEFAULTS["claude_model"])
    ap.add_argument("--groq-model", default=DEFAULTS["groq_model"])
    ap.add_argument("--timeout", type=float, default=15.0, help="seconds per case before keyword fallback")
    ap.add_argument("--json", type=Path, help="also write the full result here")
    args = ap.parse_args(argv)

    from .engine import Router  # imported late so --help works without a model backend
    cards = load_cards([(p.name, p.read_text(encoding="utf-8")) for p in args.notes])
    cue_args = make_args(live_provider=args.live_provider, claude_model=args.claude_model,
                         groq_model=args.groq_model, claude_timeout=args.timeout)
    router = Router(cards, cue_args)
    try:
        if not router.pool:
            raise SystemExit("no model backend: install and log in to the claude CLI, or use --live-provider groq")
        if not router.wait_ready(cue_args.startup_timeout):
            raise SystemExit("model backend did not start")
        summary = run(load_cases(args.cases), router)
    finally:
        router.close()
    model = args.groq_model if args.live_provider == "groq" else args.claude_model
    print(report(summary, f"{args.live_provider} {model}"))
    if args.json:
        args.json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
