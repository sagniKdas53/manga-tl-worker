<!-- gitnexus:start -->
# GitNexus — Code Intelligence

This project is indexed by GitNexus as **manga-tl-worker** (2550 symbols, 5584 relationships, 217 execution flows).

> Index stale? Run `node .gitnexus/run.cjs analyze --index-only` from the project root — it auto-selects an available runner. No `.gitnexus/run.cjs` yet? Bootstrap with `npx`, `bunx`, or `pnpm dlx` — e.g. `bunx gitnexus@latest analyze` (npm 11 npx crash; #1939).

## Always Do

- **MUST run impact before editing.** Use `impact({target: "symbolName", direction: "upstream"})` or `node .gitnexus/run.cjs impact "symbolName" --direction upstream --repo .`; report callers, processes, and risk. Never substitute grep for graph analysis.
- **MUST analyze graph changes before committing.** Use `detect_changes({scope: "all"})` (MCP) or `node .gitnexus/run.cjs detect-changes --scope all --repo .` (CLI fallback). `partial: true` or `truncated: true` is not a clean check — a zero means unseen, not unaffected; re-run it. For regression review: `detect_changes({scope: "compare", base_ref: "main"})` or `node .gitnexus/run.cjs detect-changes --scope compare --base-ref "main" --repo .`.
- MUST warn on HIGH/CRITICAL `risk` pre-edit; never use `riskSharedAxes` to waive a HIGH/CRITICAL `risk` warning. Compare File/symbol: MCP File omits axes; Graph-RAG expands File.
- **MUST treat `risk: UNKNOWN` as unresolved, not as low.** An empty caller set is not evidence the symbol is unused — it can also mean the callers are not resolvable by the index (plain-object property access, dynamic dispatch, cross-language calls). `impact` pairs `UNKNOWN` with a `riskNote` saying so. Confirm with a text search before treating the symbol as safe to change or delete; do not proceed on the strength of a zero.
- **MUST use `query({search_query: "concept"})` for concepts/flows, `context({name: "symbolName"})` for a named symbol, or `impact` for blast radius, on read-only callers, dependencies, imports, or execution flow.** Graph first; text search only for empty/`UNKNOWN`/literals.
- For security review, `explain({target: "fileOrSymbol"})` lists taint findings (source→sink flows; needs `analyze --pdg`).

## Never Do

- NEVER edit a function, class, or method before MCP/CLI impact analysis.
- NEVER ignore HIGH or CRITICAL risk warnings from impact analysis, and never read `UNKNOWN` as an all-clear — it means the walk could not answer, which is the one verdict that requires confirming by other means.
- NEVER rename symbols with find-and-replace — use `rename` which understands the call graph.
- NEVER commit before MCP/CLI graph change analysis.

## Resources

| Resource | Use for |
| --- | --- |
| `gitnexus://repo/manga-tl-worker/context` | Codebase overview, check index freshness |
| `gitnexus://repo/manga-tl-worker/clusters` | All functional areas |
| `gitnexus://repo/manga-tl-worker/processes` | All execution flows |
| `gitnexus://repo/manga-tl-worker/process/{name}` | Step-by-step execution trace |

## CLI

| Task | Read this skill file |
| --- | --- |
| Understand architecture / "How does X work?" | `.claude/skills/gitnexus-exploring/SKILL.md` |
| Blast radius / "What breaks if I change X?" | `.claude/skills/gitnexus-impact-analysis/SKILL.md` |
| Trace bugs / "Why is X failing?" | `.claude/skills/gitnexus-debugging/SKILL.md` |
| Rename / extract / split / refactor | `.claude/skills/gitnexus-refactoring/SKILL.md` |
| Tools, resources, schema reference | `.claude/skills/gitnexus-guide/SKILL.md` |
| Index, status, clean, wiki CLI commands | `.claude/skills/gitnexus-cli/SKILL.md` |

<!-- gitnexus:end -->
## This repo is a submodule

`manga-tl-worker` is a git submodule of **manga-tl** (`manga-library`), mounted at `worker/`. It is
indexed **separately and on purpose**: the parent's `detect_changes()` runs `git diff` in the parent,
which sees this repo only as a pointer and reports `changed_count: 0` for any change made here.

- **For changes in this repo, run `detect_changes({repo: "manga-tl-worker"})`** — not the parent's.
- `impact()` resolves worker symbols from either index, but only this one carries the worker's
  execution flows.
- Commit here first and **push before** bumping the parent's pointer, or the parent references a
  commit nobody can fetch.

## No page text in the repo

This repo is public, and the test pages are copyrighted (some adult). Never copy a page's words into
code, tests, comments or commit messages, not even as a note next to coordinates. Tests need positions,
lengths and scripts, not words: use made-up text (`こんにちは`, `あ` × n) or plain filler of the same
length and script. Japanese on lines that cite a page (`sampleNN`, `test p5`, `ch. 4 p. 54`, …) is such
filler since 2026-11-10: sequential kana and simple kanji (`あいうえお…`, `一二三…`), so splits and joins
still agree, and only the geometry is real. Never swap characters one-for-one with a fixed table: the
repeats survive and the text can be decoded.

## Gates

Four, all required. Source lives at `src/worker/`, not the repo root (`app.py` is the exception).

```bash
cd worker
../.venv/bin/python -m ruff check --fix . && ../.venv/bin/python -m ruff format .   # before the final run
../.venv/bin/python -m ruff check .
../.venv/bin/python -m ruff format --check .
../.venv/bin/python -m pyright .
../.venv/bin/python -m pytest -q
```

The `.venv` is at the **parent** repo root (Python 3.13.12), not in here. Baseline: **473 passed**.

Tests load `tests/test_providers.json` via `conftest.py`'s `PROVIDERS_CONFIG`, **not**
`../config/providers.json` — check the fixture carries a key before assuming behaviour is broken.

## Python Environment & Package Standards

- **NEVER** run `pip install` or `python -m pip install` globally, with `sudo`, or with `--user`.
- Always declare new dependencies in `requirements.txt` or `pyproject.toml`.
- Bootstrap the root `.venv` once, then install dependencies using `uv`:
  ```bash
  cd ..
  uv venv --python 3.13 .venv
  uv pip install -r worker/requirements.txt --python ./.venv/bin/python
  ```
- Use `uvx` for one-off tool runs or invoke tools directly from `../.venv/bin/`.
