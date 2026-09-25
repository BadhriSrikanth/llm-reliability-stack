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

`D:\project-notes\` holds the three files below, plus any build guides written along
the way. **They are not in git and must never be copied into this repo** — this repo
goes public eventually, and public means the entire history and every branch.

| File | When to update |
|---|---|
| `devlog.md` | Every session, before wrapping up. Append-only, newest at the bottom. What changed, what broke, what got tried and abandoned, which commit or PR it landed in. |
| `decisions.md` | Whenever a tradeoff is resolved. Decision, options rejected and why, what it cost, how you'd know it was wrong. |
| `interview-notes.md` | Whenever an eval run produces numbers — straight into the metrics table with commit and date. Distil the rest roughly weekly. |

Do this without being asked. If a session ends without touching `devlog.md`, that
session is lost context.

## How a phase starts

Do not begin building a phase on a general go-ahead. Three steps, stopping after each:

1. **Scope it.** What the phase is, what it produces, why it exists — plain language, no
   jargon without explaining it, no code. Include what is deliberately *not* in scope.
2. **Write the manual walkthrough.** What the user would do to build it themselves: the
   steps in order, the tools needed, the decisions they would face, and the traps. Written
   so they could follow it without help.
3. **Discuss, then agree the first step.** Only then write code.

Within a phase, work in reviewable pieces and stop to report rather than completing several
sub-phases in one stretch. The point is that the user shapes the work while it is being
done, not after.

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
| 0 | Scaffold: config, provider interface, fake client, cassettes | done — PR #1 |
| 1 | Baseline RAG — deliberately linear, no critic | done — PR #2, 12 filings, 5,040 chunks |
| 2a | Golden dataset + retrieval eval → **baseline numbers** | done — PR #3, 40 questions, recall@5 0.23 |
| 2c | Retrieval: reranking, routing, per-document search | done — recall@5 **0.57**, MRR **0.438** |
| 2b | Answer-quality metrics: hallucination, relevancy, abstention | **in progress** — contamination measured, golden set needs rebuilding first |
| 3 | LangGraph self-healing loop → measure the delta | |
| 4 | Guardrails gateway | |
| 5 | CI gate + dashboard | |
| 6 | Judge validation, dataset to 100+, README | |

2c ran before 2b because it needs no API calls. Everything free is now spent: 2b, the
contamination check and judge validation all require credits.

Phase 2 comes before Phase 3 deliberately: the headline claim is a before/after
delta, and that only exists if the baseline was measured before the critic existed.

**The first API spend is not the baseline.** Order: one deliberate smoke-test call
against the real client, then the contamination check, then the 2b baseline. Running
the baseline first risks a flattering number on a contaminated set with no way to
tell. The whole of 2b costs a few dollars — it was deferred far longer than its price
justified.

## Open questions

- **The golden set must be rebuilt before any answer-quality baseline.** Contamination is
  now measured (below): **15 of 30 answerable questions are unusable**, leaving 15. New
  questions must come from the January 2026 filings and use line items that moved **more
  than 2%** year over year, so a wrong-year answer fails the grader. Costco cannot be used
  at all. Until that is done, a hallucination number would rest on 15 questions across
  three categories.
- **`--no-context-header` is built and has never been run.** Every reranking run scored the
  chunk's provenance header along with its text, so whether the header helps is an open
  question, not a result. A flag's existence tends to imply someone tested both sides.
- **The golden set is thin, and now thinner.** 40 questions, 30 answerable, minus 15
  contaminated. One question moves a category a long way. Widening past 100 is Phase 6;
  doing it *after* the contamination check was the right call — 60 more questions would
  have been hand-labelled into a set that needed rebuilding anyway.
- **q005 cannot be graded by figure matching.** Target's cost of sales as first reported
  (77,736) and as restated (77,828) are 0.1% apart, inside the exact tolerance, so one
  rounded answer matches both. Reword it around the *fact* of the restatement, or drop it.
- **"unanswerable, answered" over-counts.** The contamination report flags any dollar
  figure in an answer, including context offered while declining. It does not affect
  exclusions, but read the answers before using that count for anything.
- **Fiscal-year names disagree across the corpus.** Target and Kroger label a fiscal year
  by its *starting* calendar year, so `KR-10K-2026` is Kroger's "fiscal 2025"; Walmart and
  Costco match our `doc_id`. Walmart's fiscal 2026 and Kroger's fiscal 2025 are the same
  period. Every golden question is phrased by period-end date to sidestep this — which
  means the router's offset handling is exercised by unit tests and **never by the metric**.

## Settled by measurement — do not relitigate

- **The model's knowledge boundary runs straight through the corpus.** Measured 2026-09-14,
  40 questions x 3 runs, no documents, 120/120 valid, $2.11. `claude-opus-5` knows the
  Walmart/Target/Kroger years ending **Jan–Feb 2025 and earlier**, and **Costco's August
  2025** year-end; it does **not** know the years ending **January 2026**. Every partially
  contaminated question is the same shape — the 2024 half known exactly, the 2026 half
  unknown — and every question that survived is a January 2026 figure. Consequences:
  usable questions must come from `WMT-10K-2026`, `TGT-10K-2026`, `KR-10K-2026`, and
  **Costco is unusable** until a filing after the boundary exists.
- **Contamination is not only memorisation.** It is anything the model can produce without
  retrieval. It derived Kroger's 53-week year from the fiscal calendar, and extrapolated
  Walmart's FY2026 revenue from guidance to within 0.44%. Both count.
- **A figure-matching grader cannot separate adjacent years on a flat line item.** 8 of the
  15 exclusions matched on the *previous* year's figure. Those questions stay excluded, not
  because the model remembers them but because the Phase 2b grader uses the same tolerance:
  a no-retrieval answer quoting last year passes, and so would a pipeline that retrieved
  the wrong year's filing. Pick line items that move more than 2% a year.

- **The real client works.** `anthropic_client.py` called the API for the first time on
  2026-09-01: `claude-opus-5` returned the expected text, `stop_reason` `end_turn`, 43 in /
  8 out, $0.000415, 2.6s. The account accepts the `server-side-fallback-2026-07-01` beta,
  so the client did **not** degrade to the plain endpoint — meaning the `BadRequestError`
  handler that would have masked a malformed request never fired. Cost estimation returns a
  non-zero figure and the returned model id matches config. Latency is ~2.6s of largely
  fixed per-call overhead, which is what a two-call critic loop will pay twice.

- **Retrieval is no longer the bottleneck it was.** Phase 2c took unfiltered `recall_any@5`
  from 0.23 to 0.57 and MRR from 0.130 to 0.438, in three measured steps: cross-encoder
  reranking (ordering), routing (which filings), per-document search with a round-robin
  merge (coverage). Do not tune retrieval further without a number showing it is the
  binding constraint; the marginal return has visibly flattened.
- **A bi-encoder cannot fix ranking here.** `"operating income"` ↔ `"net cash provided by
  operating activities"` scores 0.834 against 0.675 for a genuinely correct pair, and
  MiniLM makes the same mistake bge does. Top-5 similarity spread was 0.012–0.024. The fix
  was a cross-encoder, and it worked. Swapping the embedder is not a live option.
- **The eval's oracle pass is *not* a ceiling.** It filters to the filings holding the
  answer but still runs one search across them, so routed retrieval beats it (`any@5` 0.57
  vs 0.50). Perfect document knowledge was never the limit — single-query search was. Read
  any older "0.90 ceiling" claim in that light.
- **Reranking and merging have a required order.** Rerank *within* each filing, then merge
  round-robin. Reranking the merged list lets the cross-encoder re-sort by score and
  rebuilds the imbalance the merge exists to prevent; merging by score does the same. Both
  failures look like "the change did nothing".
