"""Track Markdown heading visibility for notes and résumé input."""
from __future__ import annotations

import re

PRIVATE_HEADING = re.compile(r"\bprivate\b", re.IGNORECASE)
HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.*)")
FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)")


def markdown_lines(markdown: str, *, skip_frontmatter: bool = False):
    """Yield line number, line, heading match, privacy, and fenced/frontmatter state."""
    lines = markdown.split("\n")
    private: list[int] = []
    fence = ""
    in_frontmatter = skip_frontmatter and lines[0].lstrip("\ufeff").strip() == "---"
    for index, line in enumerate(lines):
        if in_frontmatter:
            if index and line.strip() in ("---", "..."):
                in_frontmatter = False
            continue
        if marker := FENCE.match(line):
            run, suffix = marker.groups()
            if not fence:
                fence = run
            elif run.startswith(fence) and not suffix.strip():
                fence = ""
            yield index, line, None, bool(private), True
            continue
        heading = HEADING.match(line) if not fence else None
        if heading:
            level = len(heading[1])
            private = [parent for parent in private if parent < level]
            if PRIVATE_HEADING.search(heading[2]):
                private.append(level)
        yield index, line, heading, bool(private), bool(fence)
