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
- Human review of policy correctness and evaluation questions remains required;
  `data/eval/FROZEN.sha256` has intentionally not been created.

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
