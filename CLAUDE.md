# CLAUDE.md

Standing instructions for any session working in this repo.

## What this project is

One system in three layers, not three projects:

```
request → [gateway: input guardrails] → [RAG: retrieve → generate → critic → retry/abstain]
                                              → [gateway: output guardrails] → response
                                                        ↑
                              [evals: golden set replayed through the whole stack on every PR]
```

The critic in the RAG loop, the groundedness check in the gateway, and the
faithfulness metric in the eval harness are **the same evaluator in three modes** —
corrective, blocking, and offline scoring. One `evaluate(claim, evidence, policy)`
interface, three call sites. Preserve that; it is the spine of the design.

## Project notes live outside this repo

`D:\project-notes\` holds three files. **They are not in git and must never be
copied into this repo** — this repo goes public eventually, and public means the
entire history and every branch.

| File | When to update |
|---|---|
| `devlog.md` | Every session, before wrapping up. Append-only, newest at the bottom. What changed, what broke, what got tried and abandoned, which commit or PR it landed in. |
| `decisions.md` | Whenever a tradeoff is resolved. Decision, options rejected and why, what it cost, how you'd know it was wrong. |
| `interview-notes.md` | Whenever an eval run produces numbers — straight into the metrics table with commit and date. Distil the rest roughly weekly. |

Do this without being asked. If a session ends without touching `devlog.md`, that
session is lost context.

## Workflow

- `main` is protected. Work on a branch, merge via PR — the Phase 5 CI gate exists
  to block merges, so there has to be a merge to block.
- Branch names: `feat/…`, `fix/…`, `chore/…`, `docs/…`.
- Never commit `.env`, API keys, or anything from `D:\project-notes`.
- **Commit locally, never push.** Stage and commit as work completes, then stop and
  say what is ready. The user reviews the diff in VS Code and pushes themselves.
  Do not run `git push` — not for feature branches, not "just this once".
- The user merges their own PRs.
- **Commit messages carry no co-author or attribution trailers.** No
  `Co-Authored-By:`, no tool footers. The repository owner is the sole author of
  record on every commit.

## Conventions

- Python 3.12, `src/` layout, venv at `.venv`.
- All model access goes through `llm_reliability.llm.LLMClient`. Never import the
  `anthropic` SDK outside `llm/anthropic_client.py`.
- Model IDs come from config, never hardcoded at a call site.
- `LLM_MODE` defaults to `fake`: a fresh checkout runs and its tests pass with no
  API key and no spend. Keep it that way — tests must never require network.
- Every `LLMResponse` carries usage *and* cost. Don't add a call path that skips them.
- Heavy dependencies arrive in the phase that needs them, so each PR shows which
  dependency bought which capability.

## Phases

| Phase | Content | Status |
|---|---|---|
| 0 | Scaffold: config, provider interface, fake client, cassettes | in progress |
| 1 | Baseline RAG — deliberately linear, no critic | |
| 2 | Golden dataset + eval harness → **baseline numbers** | |
| 3 | LangGraph self-healing loop → measure the delta | |
| 4 | Guardrails gateway | |
| 5 | CI gate + dashboard | |
| 6 | Judge validation, dataset to 100+, README | |

Phase 2 comes before Phase 3 deliberately: the headline claim is a before/after
delta, and that only exists if the baseline was measured before the critic existed.

## Open questions

- **Corpus is not chosen.** Leading candidate is SEC 10-K filings (4–5 companies ×
  2–3 years, same sector). The criterion that decides it is contamination: the corpus
  must contain facts the model does *not* already know, or the hallucination metric
  measures nothing and fails in the flattering direction. Settle it with the
  20-questions-per-candidate test described in `decisions.md` #6.
