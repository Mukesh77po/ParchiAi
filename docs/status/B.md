# Person B status

## Round 1 — complete locally on `b/r1`

- Authored the v1.0 reimbursement policy corpus, city tiers, and 53-fact registry.
- Added the 40-question evaluation set (not frozen) and scoring rubric.
- Implemented SQLite conversational memory with entity carry-over, required-slot
  clarification helpers, persistent turns, and injected summary regeneration.
- Added corpus/eval validators and B-owned memory tests.
- Validation: `python scripts/check_corpus.py`, `python scripts/validate_eval.py`,
  and `python -m pytest -q` passed (17 tests). The make executable is unavailable
  in this Windows environment; the Makefile's test command was run directly.
- At R1 completion, policy/eval review remained pending and the eval was not
  frozen; the approved checksum was added in Round 3.

See `docs/handoff/B_r1.md` for APIs, command output, and the review checkpoint.

## Round 2 — complete locally on `b/r2`

- Implemented scoped semantic cache with SQLite/cosine and optional Redis paths,
  entity-aware rewrites, injectable RAG pipeline, FastAPI endpoints, and the
  Streamlit chat/evidence shell.
- Added process-restart fake gate story, cache/rewrite/API/pipeline tests, and
  launcher. `python -m pytest -q`: 48 passed; fake gate: 9/9 passed.
- Streamlit launched against the fake API; AppTest confirmed the baseline and
  optimized cost-comparison metrics. The test-only tariff is explicitly
  non-reportable; product prices remain TBD.
- `make` is unavailable in this environment; acceptance commands were run
  directly. Real-stage/live gate remains dependent on Person A's stage modules
  and human-supplied model/pricing configuration.

See `docs/handoff/B_r2.md` for endpoint contracts, shadow semantics, commands,
and remaining integration requests.

## Round 3 — complete locally on `b/r3`

- Implemented frozen-set `run_eval.py`, ablation summaries, cache-threshold
  sweep, TBD-safe report/write-up generation, Evidence panels, demo prewarm, and
  updated `README.md` / `DEMO.md`.
- With human authorization, froze the reviewed eval file at SHA-256
  `a1e34ba14aa32e99ce18b4c769cbcc009d41f4dc0e9d2126f7e2cf15c9bba72b`.
- The requested five-item FakeLLM smoke run works, but its 0/5 deterministic
  score is test-only and is not product accuracy evidence. Pricing remains
  placeholder; report costs stay TBD.
- `python -m pytest -q`: 83 passed after final-merge fixes. Eval validation
  verified the frozen hash.
  Report and Evidence smoke checks produced TBD values for missing full runs.
- `make` remains unavailable in this Windows environment; ran target commands
  directly. Full live/replay `eval-all` and reportable measurements are deferred
  to the final merge when human pricing/model inputs and recordings are ready.
- The approved eval hash is recorded in `data/eval/FROZEN.sha256`. Limited-run
  FakeLLM eval artifacts were removed; the final cost report/write-up are
  committed with costs and product metrics as `TBD`.
- Final-merge fixes warm local models at real API startup and expose per-profile
  metrics in `out/eval_summary.json` for reconciliation and scale tooling.

See `docs/handoff/B_r3.md` for command outputs, output schemas, and remaining
final-merge steps.

## Home page and Groq follow-up

- Added an English Home-first workspace with a central question card, starter
  prompts, compact left navigation, and a right employee-profile/explainer rail.
  Its product differentiation is described as design intent, not a competitor
  benchmark.
- Added the Groq OpenAI-compatible environment path and provider readiness
  reporting without exposing secrets. Sourced `openai/gpt-oss-120b` list rates
  from official Groq docs ($0.33/M input, $0.17/M cached input, $0.71/M output);
  the RBI/FBIL USD-INR reference rate is configured. Local compute, host,
  ingestion, and remaining benchmark allocations remain TBD, so full product
  cost is still not reportable.
- Added clearly labelled INR Groq API cost per turn and over the current
  five-turn block; a scope note distinguishes it from full product cost.
- Evidence now auto-refreshes recent provider usage every 10 seconds and shows
  separate cost-by-model, token-volume, and latency charts plus a per-model call
  table. It omits cached/Tier-0/Fake answers from provider-call plots.
- Added privacy-safe `/ledger/usage` aggregates for configured provider model
  IDs, provider-reported tokens, reportable token charges, route, and latency;
  raw questions/session IDs are omitted. Unpriced token usage remains visible
  while its monetary cost is shown as TBD, never zero.
- Fixed plural “meals” intent carry-over so a hotel-cap follow-up switches to the
  meal policy, with a deterministic slot-based rewrite for “What about meals?”.
- Added friendly handling for “Hello, how are you?” and an exact-source,
  deterministic answer for the weekend hotel rule.
- Validation: `mingw32-make test` — 162 passed; greeting, hotel-to-meal
  follow-up, and weekend rule regressions passed.
- Evidence AppTest passed with no Streamlit exceptions; `py_compile` and
  `git diff --check` passed.
- Conversation input now uses Streamlit's native bottom-pinned chat composer;
  the existing transcript keeps each user question immediately before its answer.
- Rewrote the README with setup, demo, architecture, evidence caveats, and
  deployment guidance; it explicitly warns that Render Free cannot persist the
  app's SQLite/Chroma state.
- Live R2 development check: restartable Groq gate passed 9/9. Frozen v1
  retrieval is 38/40 at recall@3 (95%; two misses). Live v1 dev deterministic
  answer checks were 6/40 baseline_mid and 12/40 optimized; these are far below
  the 90% bar and are not held-out product accuracy.
- On those same 40 v1 dev conversations, configured Groq-token charges were
  ₹0.769376 baseline_mid versus ₹0.498862 optimized (35.2% lower; token-only).
  Full product cost is still TBD; do not compare this dev subtotal to the R1
  per-five-turn projection or claim product savings.

See `docs/handoff/B_r4_home_groq.md` for setup and remaining pricing/model review.
