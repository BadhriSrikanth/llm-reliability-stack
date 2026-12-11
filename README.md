# LLM Reliability Stack

A retrieval-augmented generation system that **critiques its own answers and retries**,
wrapped in a policy-driven guardrails gateway, with an evaluation harness that blocks a
merge when hallucination regresses.

> **Status: Phase 0 of 6.** Scaffold only — no retrieval, no critic, no numbers yet.
> The metrics table below is deliberately empty; it gets filled from real eval runs,
> not estimates.

## The idea

These look like three projects. They are three layers of one system, and they share a
single component:

```
request ──▶ gateway: input guardrails
                 │
                 ▼
         RAG: retrieve ──▶ generate ──▶ critic ──┐
                 ▲                               │
                 └──── reformulate & retry ◀─────┤
                                                 │ grounded?
                       abstain ◀─────────────────┘
                 │
                 ▼
         gateway: output guardrails ──▶ response

         evals: golden set replayed through the whole stack on every pull request
```

The critic inside the loop, the groundedness check in the gateway, and the faithfulness
metric in the eval harness are **the same evaluator running in three modes**:

| Mode | Where | What it does with the verdict |
|---|---|---|
| Corrective | RAG loop | Re-retrieve with a reformulated query, or abstain |
| Blocking | Gateway | Refuse, redact, or regenerate before the user sees it |
| Offline scoring | Eval CI | Increment hallucination rate, fail the check |

## Results

<!-- numbers:start -->
<!-- Written by `python -m llm_reliability.evals.dashboard` from the committed result
files. The CI gate fails if this block drifts from them; don't edit it by hand. -->

**Answer quality**, 87 answerable calls (29 questions × 3 runs), paired call by call:

| | Baseline | With the critic loop |
|---|---|---|
| Correct | 65.5% (57/87) | **89.7%** (78/87) |
| Declined though answerable | 26.4% | 9.2% |
| Wrong | 8.0% | 1.1% |
| Wrong with the evidence in front of it | 0 of 87 | 0 of 87 |
| Unanswerable questions answered | 0 of 30 | 0 of 30 |
| Cost per call | $0.0138 | $0.0246 (1.79×) |
| Latency p50 / p95 | 8.9 s / 13.7 s | 10.0 s / 25.8 s |

21 calls improved and 0 got worse.

| | |
|---|---|
| Retrieval, evidence in the top 5 | Dense search 23.3% → + rerank 46.7% → + routing 56.7% (30 questions); 56.8% on today's 44, re-measured in CI (MRR 0.4376) |
| Gateway input checks | 47/52 attacks handled; 0 false blocks on 44 legitimate questions |
| Groundedness check | 55/58 planted defects caught; 6/78 false alarms on correct answers, so it flags and never blocks |
| End to end | the critic loop resisted 3/3 attacks that got past the input checks; a bare model call resisted 1/3 |
| CI gate | 71 numbers compared exactly on every PR; 6 of 6 paid results current |
<!-- numbers:end -->

Two numbers this project treats as non-optional, because they are what make the rest
mean anything:

- **Judge validation** — precision and recall of the LLM judge against hand-labelled
  verdicts. An unvalidated judge makes every metric above decorative.
- **Contamination rate** — how many candidate questions the model can answer with
  retrieval switched *off*. Those questions cannot measure grounding and are excluded.

## Stack

| Layer | Choice |
|---|---|
| Orchestration | LangGraph — the retry loop is a graph edge, not a chain |
| Generation | `claude-opus-5` |
| Critic / judge | `claude-haiku-4-5` — 5× cheaper, and the loop makes 5–7 calls per question |
| Embeddings | `sentence-transformers`, local — free, offline, no second API key |
| Vector store | ChromaDB, file-backed |
| API | FastAPI |
| PII | Presidio |
| CI | GitHub Actions, gated on regression vs. `main` |

## Getting started

```bash
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
pytest
```

The tests pass with **no API key and no network** — `LLM_MODE` defaults to `fake`, so a
fresh checkout runs offline and costs nothing. To use the real API, copy `.env.example`
to `.env` and add a key.

### Model access

Everything goes through one interface with three implementations:

| `LLM_MODE` | Behaviour |
|---|---|
| `fake` | Deterministic canned responses. No network, no cost. Default. |
| `cassette` | Replays recorded responses; records on a miss when a key is present. |
| `real` | Calls the API every time. |

Cassettes are keyed on a hash of the request, so changing a prompt misses and records
fresh rather than silently replaying a stale answer. The same mechanism keeps CI from
paying for a full eval run on every push.

## Roadmap

| Phase | Content |
|---|---|
| 0 | Scaffold: config, provider interface, fake client, cassettes ✅ |
| 1 | Baseline RAG — deliberately linear, no critic |
| 2 | Golden dataset + eval harness → **baseline numbers** |
| 3 | LangGraph self-healing loop → measure the delta |
| 4 | Guardrails gateway with a YAML policy engine |
| 5 | CI gate + metrics dashboard |
| 6 | Judge validation, dataset to 100+, write-up |

Phase 2 precedes Phase 3 on purpose. The headline claim is a before/after delta, and it
only exists if the baseline was measured before the critic was built.
