# Interview Cue

Cue cards and mock interviews from your own notes. One host computer runs Claude; each person opens a link on the same Wi-Fi and keeps their notes in their own browser.

## Run it (host computer)

Needs Python 3.10+ (no packages to install) and the [`claude` CLI](https://claude.com/claude-code), logged in.

```sh
python3 server.py
```

It prints a link such as `http://192.168.1.20:8765/?k=…`. Send that link to anyone on the same Wi-Fi. The key in the link is saved in `.cue-key`, so the link stays the same after a restart. Keep the host awake while it is in use.

Options: `--port`, `--max-sessions` (default 3), `--idle-minutes` (default 45), `--claude-model` (default `haiku`, live cue cards), `--coach-model` (default `sonnet`, Practice and résumé review), `--host 127.0.0.1` (this computer only), `--no-claude` (keyword matching and typed practice without AI scoring).

### Share beyond your Wi-Fi

```sh
brew install cloudflared   # once
./share.sh                 # takes the same options as server.py
```

It serves the host on `127.0.0.1` only and opens a Cloudflare quick tunnel (no account), then prints an `https://….trycloudflare.com/?k=…` link. The link changes on every start, the host must stay on, and everyone with it uses the host's Claude quota. Quick tunnels hold back the live event stream, so the page switches to polling after five seconds without an update.

### Free live cue cards with Groq

Live cue cards can run on [Groq](https://console.groq.com/keys)'s free API instead of the host's Claude quota. Practice and résumé review still use `claude`.

```sh
export GROQ_API_KEY=...   # free key from console.groq.com/keys
python3 server.py --live-provider groq
```

`--groq-model` picks the model (default `openai/gpt-oss-120b`). When the free quota runs out (HTTP 429), cards fall back to keyword matching until it resets.

## Use it (visitor)

1. Open the link. **Try it with a sample candidate** starts a session with a filled-in fictional profile, so you can see Practice and Live without writing anything; it is not saved.
2. For your own prep, **Start from a template** (general or HR), upload `.md` notes, or write a blank note. Replace each `[fill: …]` with your facts.
3. Optionally paste the job description, then **Start practising**. **Practice** asks a question, scores your typed answer out of 100 and shows what to improve first, with the full breakdown folded below. **Live interview** is for the real call: type a few words of the question and your prepared answer appears.
4. In **Résumé**, choose a Markdown résumé (download the template, or try the sample). Optionally request suggestions, which lead each bullet with the action, result and method already stated, and select the ones to keep. **Save as PDF** prints the previewed sheet: one column, dates on the left, extractable text in reading order, no ligatures, and a one-page check. Everything happens in the browser; only the bullets go to the AI, and only when you ask for suggestions.
5. Download your notes (**Download all**) now and then.

Notes format: `##` headings become cards. A two-column table whose first column is "Question" gives one card per row. Use `>` for what you would say aloud, `[fill: …]` for gaps, and a "Do not say" section for phrases to avoid. Sections under a Markdown `#` heading containing "private", including child sections and question rows, are available for manual reference and excluded from Claude prompts.

## Practice scoring

Practice identifies whether a question is behavioral, situational, technical, motivational, or other. It rates four criteria using five defined levels. **How answers are scored** shows the anchors in the app.

| Criterion | Weight | What earns credit |
| :--- | ---: | :--- |
| Relevance | 25% | Answering the actual question and its constraints |
| Job competency | 35% | Demonstrating the skill, judgment, or knowledge being tested |
| Evidence | 30% | Supporting the answer with concrete actions, reasoning, outcomes, or checks appropriate to the question |
| Clarity | 10% | Making the written answer easy to follow |

Interview Cue checks quoted excerpts against the typed answer and calculates the total from the weighted levels. An incomplete or unverifiable scorecard can be retried. The report averages scored answers and highlights the criterion with the most weighted points to recover. Estimated duration is coaching feedback. The rubric is for practice and has no hiring cutoff. The approach draws on [HireVue's evidence-linked scoring](https://www.hirevue.com/solutions/ai-interviewer), [SHL's question rating guides](https://support.shl.com/category.html?c=10_91_13_18_145_&hl=en), and [OPM's behavioral rating anchors](https://www.opm.gov/frequently-asked-questions/assessment-policy-faq/structured-interviews/how-do-i-develop-a-customized-rating-scale-for-structured-interviews/). Interview Cue defines its own weights.

Résumé review considers eligible single-line bullets. Suggestions cite the original bullet, and changed numbers are rejected. Review wording for factual meaning before approving changes.

## Where things live

- **Notes:** the visitor's browser (IndexedDB). The host holds them in memory while a session is open and never writes them to disk or logs them.
- **Claude:** the host's own `claude` login. Practice sends the typed answers, shareable context, and optional role description for coaching. Résumé review sends eligible bullets outside private sections. Anyone with the link uses the host's account quota, so share it only with people you trust.
- **Groq (only with `--live-provider groq`):** live cue cards send the shareable cards and what you type in Live to Groq under the host's key. Sections marked private stay out, as with Claude.
- **Why no microphone yet:** browsers allow the microphone and folder picker only on HTTPS or `localhost`, and this serves plain `http://` on the local network.

## Layout

| Path | Holds |
| :--- | :--- |
| `server.py` | HTTP host: access key, sessions, limits |
| `cue/session.py` | One visitor's session (cards, router, practice) |
| `cue/engine.py` | Claude router and coach, state shown on the page |
| `cue/groq.py` | Optional Groq backend for live cue cards |
| `cue/eval.py` | `python3 -m cue.eval CASES.eval.yaml NOTES.md…`: hit rate, forbidden phrases and latency of live cards (`--live-provider groq` to compare; YAML needs PyYAML) |
| `cue/core.py` | Notes parsing, routing, grounding, prompts |
| `cue/scoring.py` | Practice rubric, exact-quote checks, weighted scores |
| `cue/resume.py` | Eligible Markdown bullets and validated review suggestions |
| `web/index.html` | Notes library, live cards, Practice, and résumé review |
| `tests/` | `python3 -m unittest discover -s tests -t .` |
