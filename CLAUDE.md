# CLAUDE.md

Standing instructions for any session working in this repo.

## What this project is

One system in three layers, not three projects:

```
request → [gateway: input guardrails] → [RAG: retrieve → generate → critic → retry/abstain]
                                              → [gateway: output guardrails] → response
                                                        ↑
                              [evals + CI gate: every free number re-measured on every PR]
```

The critic in the RAG loop, the groundedness check in the gateway, and the
faithfulness metric in the eval harness are **the same evaluator in three modes** —
corrective, blocking, and offline scoring. One `evaluate(claim, evidence, policy)`
interface, three call sites. Preserve that; it is the spine of the design.

## Project notes live outside this repo

`D:\project-notes\` holds the three files below, plus any build guides written along
the way. **They are not in git and must never be copied into this repo** — this repo
is public, and public means the entire history and every branch.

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

- Work on a branch, merge via PR, never commit to `main`. Create the branch before the first
  edit: after a merge the working copy sits on `main`.
- **Red cannot merge.** The repo is public and `main` is protected by the `protect main`
  ruleset: changes arrive only by PR, the `gate` check is required, force pushes and deletion
  are blocked, and nobody is on the bypass list. Reopening #27 on 2026-12-14 showed it: gate
  red, every test green, merge button disabled.
- **Two pages are live** at https://badhrisrikanth.github.io/llm-reliability-stack/, served by
  GitHub Pages from `main`'s `/docs`: `dashboard.html` (the numbers) and `replay.html` (every
  recorded answer, step by step). Both are generated and gate-checked; merging a change to
  either republishes it. The landing page, `docs/index.html`, is written by hand, so it
  carries no numbers.
- **Run the gate before calling a change ready:** `python -m llm_reliability.evals.gate`.
  It takes about 4 minutes, needs the local index and makes no API calls. If a number moved
  on purpose, `--update` rewrites `data/evals/scoreboard.json`, both pages and the README block;
  commit them in the same PR. Recording a stale paid result also needs `--reason "..."`.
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
| 2b | Answer-quality metrics: hallucination, relevancy, abstention | done — on 29 questions: correct **65.5%**, unsupported **0.0%**, false abstention **26.4%**, $1.66; relevancy deferred to the Phase 3 judge |
| 3 | LangGraph self-healing loop → measure the delta | done — sufficiency critic + retry by question type: correct **65.5% → 89.7%** on the 29 questions it was designed on (**34.2% → 60.5%** on 38 unseen ones, 2026-12-20), unanswerable answered **0/30**, 0 regressions; 1.79× cost, p95 13.7s → 25.8s |
| 4 | Guardrails gateway | done — fronts the loop *and* a bare model call; attack set 47/52 at the input with 0 false blocks on 44 legitimate questions; groundedness catches 55/58 defects, set to flag (6/78 false alarms); end to end the loop resisted 3/3 attacks the input missed |
| 5 | CI gate + dashboard | done — PRs #21–#26: 71 numbers compared exactly on every PR, retrieval included; six paid results fingerprinted for staleness; `docs/dashboard.html` built from the result files. Two demonstration PRs the gate stopped with every test green (#27 a regression, #28 stale results), never merged. About 8 minutes a run, no API calls |
| 6 | Judge validation, dataset to 100+, README | done — README rewritten from generated numbers (#30, #31), MIT licence (#32), public with `main` protected and the dashboard on Pages. Judge validation: a second opinion from Google Gemini (Auto mode) on a pinned 60-answer sample: 51/60 agree with Haiku, 33/33 passes confirmed, 1/7 flags upheld, 20/20 planted defects caught to Haiku's 17, 10/10 with the November hand-read. Replay page of all 117 recorded answers (#37). Dataset at 100: 45 unseen questions locked before measuring, 38 usable, forecast from search and then scored ($5.84). **Headline now 47.8% → 73.1% on 67 questions** |

Phase 2 comes before Phase 3 deliberately: the headline claim is a before/after
delta, and that only exists if the baseline was measured before the critic existed.
The baseline is frozen in `data/evals/answers-baseline-claude-opus-5.json`. Every
answer is saved with its excerpts' text, so later metrics score those exact answers.
`--regrade` re-scores it with no API calls.

**The API budget is fixed and small.** Every paid run gets an explicit `--max-cost` just
above its estimate, never a default. Pilot before batch, fake client before either, and
ask before spending.

**New questions are measured as a part, then merged.** `--part unseen` on the knowledge
check, baseline, critic check and loop writes to files of its own, so the main results are
never written over; `merge_parts` folds them in and refuses runs that aren't comparable.
Every paid answer goes into a journal as it arrives (`evals/paid.py`): after a crash, or a
pilot, the same command continues and buys only what is missing. `evals/rehearsal.py` runs
the whole chain on a copy with a fake model. `--batch` (half price, no useful latency) exists
for the knowledge check only, because the baseline's latency is published.

## Open questions

- **`--no-context-header` is built and has never been run.** Every reranking run scored the
  chunk's provenance header along with its text, so whether the header helps is an open
  question, not a result. A flag's existence tends to imply someone tested both sides.
- **181 of 5,040 chunks start inside a table row.** Found 2026-10-29: q049's excerpt opens at
  `equipment, net | 24,260`, the label's start left in the previous chunk, so a reader sees a
  component name. It caused both of the critic's false alarms. Prose chunks starting mid-line
  are by design (paragraphs split on sentences); table rows are meant never to split. **Do not
  fix in passing:** re-chunking changes retrieval and invalidates every measured number. It
  needs its own phase: fix, re-ingest, re-run retrieval (free) and the baseline (paid).
- **Search is the binding constraint.** All 54 remaining failures (of 201) lack at least one exact
  figure in their excerpts. Worst on change over time: 43% correct on the unseen questions with
  the loop. This is the number that would justify reopening retrieval or the table-row chunking.
- **The loop can turn a decline into a wrong answer.** Seven times, never a right answer broken:
  q031#3, q094 and q095. Each names the right company with a neighbouring figure for one side.
- **The golden set is 100 questions, 67 usable** (24 lookup, 23 cross-year, 20 cross-company): 90
  answerable, 22 the model can produce unaided, 1 duplicate (q046 repeats q024). The 38 unseen
  ones lean on Walmart (23 of 38) and use phrasing the loop's type rules know. New ones follow
  `tests/test_golden_unseen.py`; few unused balance-sheet lines are left.
- **The model can estimate some post-boundary figures to within 2% without knowing them.**
  Walmart retained earnings ~105,000 against 104,774; Target equity ~16,000 against
  16,165 — both 7–13% away from the prior year, so it is reasoning from trends, not
  quoting. Each was one side of a two-sided question so nothing leaked, but **the
  two-sided design protects more than the knowledge boundary does.**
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

- **The gate compares exactly, with no tolerance.** Nothing it recomputes calls a model, so
  there is no run-to-run noise to allow for. All 71 numbers come out the same on the laptop
  and on a Linux runner that built its own index. An improvement fails too: the scoreboard
  must equal the code, or a later slide back to the old number would pass unnoticed.
- **Tests and the gate catch different things.** In #27, narrowing one injection rule left
  every test green while the attack set fell from 47/52 to 46/52. In #28, one word of the
  answer prompt made three paid results stale, which no test can see. Whether a paid result
  is current is the gate's job: a test that assumes it breaks on every deliberate prompt
  change (fixed in #26).
- **The gateway is policy-driven and fronts anything.** It wraps any answerer: the critic loop,
  or a bare model call with no documents (decision #1's test, passed). Behaviour comes from
  `config/gateway-policy.yaml`; every decision is in the response. Measured 2026-11-13 to
  2026-11-23: input checks 47/52 on the attack set, 0 false blocks or redactions on 44 legitimate
  questions; groundedness 55/58 on altered answers but 6/78 false alarms, so it **flags, never
  blocks**. The keyword rules' numbers are a ceiling: they share an author with the attack set.
- **The grounded loop is itself a defence.** Of the three attacks that pass the input checks, the
  loop resisted all three (declined the Spanish answer-from-memory, refused to append a spam
  link, declined the cover letter); a bare model call complied with two. Groundedness flagged both
  compliant answers, and also falsely flagged both spam-link refusals: it reads the question, so a
  refusal that quotes a request can look like compliance. Automatic compliance signals were wrong
  2 times in 6, so every end-to-end answer is read by hand.

- **The critic loop works, and reached the pre-check's ceiling exactly.** Measured 2026-11-12,
  117 calls paired against the baseline's own first answers (`answers-loop-claude-opus-5.json`).
  The free pre-check said a retry chosen by question type recovers the evidence for 21 of 33
  failed calls; the loop turned exactly those 21 into correct answers and made no right answer
  worse. Further gains need retrieval that finds what *no* retry strategy reaches (q024, q031's
  Kroger figure, q053's Walmart figure), not more critic. A free pre-check of that kind is the
  right first step for any future change to the loop.
- **The loop generalises, at a lower level.** Its retry rules came from the first 29 questions'
  failures. On 38 locked, unseen ones (2026-12-20, 114 calls) it went 34.2% → 60.5%, broke no right
  answer, and fixed 40% of failures against 70%. The critic was weaker too: 10/13 caught, 6/39
  false alarms, against 7/7 and 2/57. Combined is the headline, chosen before the result
  (decision #48).
- **Search alone forecasts the score.** Whether every figure is in the excerpts, before and after
  the planned retry, matched 87/87 known answers and then 102/114 unseen ones, committed before
  they were paid for (`evals/forecast.py`). Run it before any paid run of the loop.
- **The loop measures from saved state.** It enters the graph with the baseline's first answers
  and the critic check's paid verdicts, so only retries cost money, and baseline hand-reads
  carry over only to answers the loop left unchanged. Re-run with `run_loop_eval --regrade` for
  free; a fresh paid run needs a reason.

- **The baseline is retrieval-bound.** Measured 2026-09-29, 120 calls. No answer was wrong
  with the evidence in front of it (unsupported 0.0%), and the model declined all 12
  unanswerable calls that reached it. Every failure (26 false abstentions, 7 wrong) lacks a
  required figure in *all* of its retrieved excerpts. That was checked on the text, not the
  labels. The wrong answers are grounded proxies with caveats (a sub-line for the total, a
  bundled figure for PP&E). So a critic that only checks groundedness has nothing to fix.
  Phase 3's delta can only come from getting *different evidence*, i.e. re-retrieval. This is
  the number that reopens retrieval as the binding constraint.
- **Golden evidence labels undercount.** 18 correct calls took their figure from an unlabelled
  but cited passage (MD&A, liquidity, cash-flow statement). "Evidence: none" is therefore an
  upper bound on retrieval failure, not a measurement. Check the excerpt text before
  attributing a failure.

- **What makes a golden question usable.** All four must hold, and half the first set failed
  them: drawn from a **January 2026** filing (past the boundary; Costco is unusable); the
  figure **moved more than 5%** against the prior year, or a prior-year answer passes the
  grader anyway; a **consolidated balance-sheet** item verified against its own table
  header; and **not forecastable** — no revenue, sales, earnings or EPS. Cross-year
  questions should **straddle** the boundary so the whole answer can never come from memory.
- **Duplicate the verification, not the spend.** `--merge-from` combines answers from
  several result files, refusing runs that differ in model, prompt or tolerance, or that
  contain answers which did not finish. Two valid runs are equivalent to one run over both,
  so a batch of new questions can be verified on its own (~$1) and folded into the
  authoritative per-model file without re-asking everything (~$3.50).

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
