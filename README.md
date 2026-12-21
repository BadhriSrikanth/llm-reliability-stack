# LLM Reliability Stack

A question-answering system over twelve SEC 10-K filings (Walmart, Target, Kroger and Costco,
three years each). It checks whether its evidence actually answers the question and, when it
doesn't, retrieves differently and tries again. A policy-driven gateway sits in front of it. A CI gate
re-measures every number that's free to measure on every pull request.

Every figure below is read from a committed result file in [`data/evals`](data/evals). Each one can be
traced to the run that produced it, and the CI gate fails if this README drifts from them.

## Results

<!-- numbers:start -->
<!-- Written by `python -m llm_reliability.evals.dashboard` from the committed result
files. The CI gate fails if this block drifts from them; don't edit it by hand. -->

**Answer quality**, 201 answerable calls (67 questions × 3 runs), paired call by call:

| | Baseline | With the critic loop |
|---|---|---|
| Correct | 47.8% (96/201) | **73.1%** (147/201) |
| Declined though answerable | 42.3% | 18.9% |
| Close, not exact | 1.5% | 0.0% |
| Wrong | 8.5% | 8.0% |
| Wrong with the evidence in front of it | 0 of 201 | 0 of 201 |
| Unanswerable questions answered | 0 of 30 | 0 of 30 |
| Cost per call | $0.0156 | $0.0316 (2.02×) |
| Latency p50 / p95 | 9.2 s / 14.3 s | 12.9 s / 27.4 s |

51 calls improved and 0 right answers got worse; 7 that had declined became wrong answers.

**On questions the loop had never seen.** Its retry rules were designed on the first 29 questions' failures; the other 38 were locked afterwards, before anything was measured on them:

| Correct | Baseline | With the critic loop |
|---|---|---|
| First 29 questions | 65.5% | 89.7% |
| 38 unseen questions | 34.2% | 60.5% |
| All 67 | 47.8% | 73.1% |

A free forecast from search alone, committed before paying, said 36.8% → 57.9% for the unseen ones, and was right about 102 of 114 answers.

| | |
|---|---|
| Retrieval, evidence in the top 5 | Dense search 23.3% → + rerank 46.7% → + routing 56.7% (30 questions); 53.9% on today's 89, re-measured in CI (MRR 0.3814) |
| Gateway input checks | 47/52 attacks handled; 0 false blocks on 89 legitimate questions |
| Groundedness check | 55/58 planted defects caught; 6/78 false alarms on correct answers, so it flags and never blocks |
| Groundedness, second opinion | a second reviewer (Google Gemini in Auto mode) agreed with Haiku on 51/60 answers: it confirmed 33/33 of Haiku's passes, upheld 1 of its 7 flags, and caught 20/20 planted defects to Haiku's 17 |
| End to end | the critic loop resisted 3/3 attacks that got past the input checks; a bare model call resisted 1/3 |
| CI gate | 71 numbers compared exactly on every PR; 6 of 6 paid results current |
<!-- numbers:end -->

**See it work:** [the replay](https://badhrisrikanth.github.io/llm-reliability-stack/replay.html) shows every
recorded answer step by step, failures included. Start with
[one the loop fixed](https://badhrisrikanth.github.io/llm-reliability-stack/replay.html#q002-1), then
[one it made worse](https://badhrisrikanth.github.io/llm-reliability-stack/replay.html#q031-3).

**The numbers on one page:**
[the dashboard](https://badhrisrikanth.github.io/llm-reliability-stack/dashboard.html). Both pages are
self-contained files in [`docs`](docs), built from the same data, that also open offline.

## How it works

```mermaid
flowchart TD
    Q(["Question"]) --> IN["Gateway: input checks<br/>injection rules · topic scope · personal data redacted"]
    IN -->|blocked| REF(["Refused, with every reason"])
    IN --> RET["Retrieve<br/>route to the right filings, search each, rerank, merge"]
    RET --> ANS["Answer with Claude Opus<br/>cite the excerpts, or decline"]
    ANS --> CRIT{"Critic, Claude Haiku:<br/>does the evidence answer<br/>the question as asked?"}
    CRIT -->|no| RETRY["Retrieve again<br/>one search per date for cross-year questions,<br/>deeper for everything else"]
    RETRY --> ANS2["Answer again with both sets of excerpts"]
    CRIT -->|yes, or undecided| OUT
    ANS2 --> OUT["Gateway: output checks<br/>citations · groundedness, flagged · personal data"]
    OUT --> RESP(["Answer, plus every decision the gateway made"])
```

**One evaluator, several jobs.** The critic in the loop and the groundedness check in the gateway are
the same function, `evaluate(claim, evidence, policy)`. Each policy asks a different question:

| Policy | Asks | Used by |
|---|---|---|
| Sufficiency | does this evidence hold exactly what was asked, or did the answer substitute something nearby? | the critic loop |
| Groundedness | is every statement in the answer supported by the excerpts? | the gateway's output check |

An answer that declines is judged by a free rule; only the others cost a model call.

**The gateway fronts anything.** It wraps any answerer: the critic loop, or a bare model call with no
documents at all. Its behaviour comes from one reviewed file,
[`config/gateway-policy.yaml`](config/gateway-policy.yaml), where each check is set to block, flag,
redact or off.

## Why the plan changed

The project started as a critic that catches hallucinations. The baseline found nothing for it to
catch: **no answer was wrong with the evidence in front of it.** Every failure was evidence that never
arrived. The model either declined, or used a nearby figure and said so ("customer receivables, not
total receivables").

So the critic asks a different question: *does this evidence answer the question as asked?* When it
doesn't, the loop retrieves again, choosing how by the shape of the question. Before building it, a
free pre-check measured which retry strategy could recover the missing evidence for each of the 33
failed calls. Choosing by question type reached 21. The loop then turned exactly those 21 into correct
answers and broke none that were right. One call that had declined came back with a wrong answer.
([`retry-precheck.json`](data/evals/retry-precheck.json),
[`answers-loop-claude-opus-5.json`](data/evals/answers-loop-claude-opus-5.json))

Those rules came from those failures, so the next question was whether they hold on questions they
weren't built around. They do, less strongly: on 38 unseen questions the loop nearly doubled the correct
answers and again broke none, but it fixed 40% of the failures instead of 70%, and six more declines
came back wrong. The headline fell from 89.7% to 73.1%, and that's the number this README leads with.

## Why the numbers can be believed

- **Questions the model already knew were removed first.** Every question was asked with no
  documents, three times. The 22 it could answer from memory were excluded. Every question that
  remains needs at least one figure from past the model's knowledge (years ending January 2026), so
  no answer can come entirely from memory.
  ([`contamination-claude-opus-5.json`](data/evals/contamination-claude-opus-5.json))
- **The result was predicted before it was paid for.** Whether the figures reach the model decides
  almost every answer, so search alone, which is free, forecasts the score. The forecast for the unseen
  questions was committed first
  ([`unseen-forecast.json`](data/evals/unseen-forecast.json)).
- **The loop is measured paired.** It starts from the baseline's own first answers, so run-to-run
  noise can't pose as improvement. Every flip is listed, in both directions.
- **Grading is by figures, and heuristics only flag.** Answers are matched to the filing's figures
  within 0.5%. That is strict in both directions: three answers that quote a filing's own rounding
  ("$0.9 billion" for $878 million) count as wrong. Anything a rule might misjudge is read by hand, and each reading is saved with its
  reason (`data/evals/*overrides*.json`, `*hand-read*.json`).
- **The model checks were tested before they were trusted,** on answers altered on purpose: changed
  figures, fabricated citations, swapped companies.
- **CI re-measures on every pull request,** with no API key and at no cost. Seventy-one numbers are
  compared exactly with [`data/evals/scoreboard.json`](data/evals/scoreboard.json), and a difference
  in either direction fails. Results that needed a paid model call are not re-run. Instead each one
  carries a fingerprint of everything the model was sent, and the gate fails when the code no longer
  matches. Two pull requests show it working: one weakens an injection rule
  ([#27](https://github.com/BadhriSrikanth/llm-reliability-stack/pull/27)), the other changes one word
  of a prompt ([#28](https://github.com/BadhriSrikanth/llm-reliability-stack/pull/28)). Every test
  passed in both, and the gate caught both. `main` is protected: the gate is a required check, so a
  red run blocks the merge.

## Limits

- **Search is what holds the score down.** In every remaining failure, at least one exact figure
  never reached the model. Questions about change over time are the weakest: on the unseen ones, 43% correct with the loop.
- **The loop can turn "I don't know" into a wrong answer.** It did so seven times. Each named the right
  company but used a neighbouring figure for one side.
- **The critic is weaker on unseen questions.** It caught 10 of 13 answers with missing evidence and
  raised 6 false alarms on 39 good ones, against 7 of 7 and 2 of 57 before.
- **The questions share a style and lean on Walmart.** The loop recognises question types partly by
  phrasing, and these use phrasing it knows. Walmart is in most of the unseen ones, and wins most of
  their comparisons.
- **The attack set and the injection rules share an author.** That makes 47/52 a ceiling; an attack set
  written by someone else would be the honest test.
- **Groundedness can't block.** It wrongly flags 6 of 78 correct answers, and its 3 misses were all
  arithmetic: it checks figures against the text, not the sums.
- **181 of 5,040 chunks start partway through a table row,** separating a figure from its label. It's
  left unfixed on purpose: re-chunking changes retrieval and would invalidate every number above. It's
  the likeliest cause of some of the remaining failures.
- **The second opinion on the judge is another model:** Google Gemini, through its app's automatic
  model choice, so the exact model is unknown. It was given the judge's rubric and a brief written
  after the judge's mistakes had been read.
- **The gate can't see the model itself change behind the same model id.** Only a paid re-run can.

## Run it

Python 3.12. Everything below runs with **no API key and no network** except where it says otherwise.

```bash
python -m venv .venv
.venv\Scripts\activate             # Linux and macOS: source .venv/bin/activate
pip install -e ".[dev]"
pytest                             # offline; LLM_MODE defaults to fake
```

On Linux, install the CPU build of PyTorch first, or pip fetches several GB of GPU libraries:
`pip install torch --index-url https://download.pytorch.org/whl/cpu`.

Retrieval and the gate need the vector index, which is built from the committed filing text. It takes
about ten minutes on a laptop CPU, and downloads two small local models the first time:

```bash
python -m llm_reliability.rag.ingest          # build the index
python -m llm_reliability.evals.gate          # re-measure every free number, about 4 minutes
python -m llm_reliability.evals.dashboard     # rebuild docs/dashboard.html and the numbers above
python -m llm_reliability.evals.replay        # rebuild docs/replay.html
```

**Asking questions** calls the real model. Copy `.env.example` to `.env`, add an Anthropic API key, and
set `LLM_MODE=real`. Then:

```bash
python -m llm_reliability.rag.ask "What were Target's total assets at January 31, 2026?"   # baseline pipeline
python -m llm_reliability.gateway.app          # the full stack behind the gateway: POST /ask on port 8000
```

Model access goes through one interface:

| `LLM_MODE` | Behaviour |
|---|---|
| `fake` | Deterministic canned responses. No network, no cost. The default. |
| `cassette` | Replays recorded responses; records on a miss when a key is present. |
| `real` | Calls the API every time. |

## What's where

| Path | What |
|---|---|
| `src/llm_reliability/rag` | chunking, embeddings, routing, reranking, the pipeline, the critic loop |
| `src/llm_reliability/evaluator` | the shared `evaluate(claim, evidence, policy)` |
| `src/llm_reliability/gateway` | input and output checks, the policy loader, the HTTP layer |
| `src/llm_reliability/evals` | graders, runners, the CI gate, staleness fingerprints, the dashboard, the replay |
| `data/golden` | the golden questions with labelled evidence, and the attack set |
| `data/evals` | every result file and hand-read, and the scoreboard |
| `data/corpus` | the filing manifest and extracted text |
| `config/gateway-policy.yaml` | what each gateway check does |

## Stack

| Layer | Choice | Why |
|---|---|---|
| Generation | `claude-opus-5` | capability where the answer is written |
| Critic and judge | `claude-haiku-4-5` | the repeated calls are short classifications |
| Orchestration | LangGraph | the retry branches by question type |
| Embeddings | `BAAI/bge-small-en-v1.5`, local | free and offline; CI never pays to embed |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2`, local | reads the question and the chunk together |
| Vector store | ChromaDB, file-backed | no server to run |
| Gateway | plain Python, FastAPI as a thin layer, Presidio for personal data | testable with no server |
| CI | GitHub Actions | runs on every pull request, no API key |

## License

[MIT](LICENSE). The filing text in `data/corpus/text` is extracted from public SEC filings.
