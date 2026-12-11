# Person A status

## Round 1 — merged

- Bootstrap was pushed to `main` as `3982025`; A's Round 1 commit was `b7dd27f`.
- Implemented recorded OpenAI-compatible chat, replay/offline behavior, local
  embeddings, SQLite cost ledger, ingestion, persistent Chroma retrieval, local
  reranking, and mini fixtures.
- Round 1 fixture validation passed: 13 tests, idempotent six-chunk build, and
  recall@3/recall@10 of 100%.

## Round 2 — complete locally on `a/r2`

- Implemented context assembly/compression, explicit rules-based routing,
  recorded LLM generation, numeric/citation grounding with one large-model
  retry, refusal behavior, CLI, ledger audit, and escalation report.
- `mingw32-make test`: 33 passed.
- `policypilot.ask` with the real v1.0 Chroma index and `FakeLLM` answered the
  L3 Tier-1 hotel cap under baseline and optimized; input-token estimates were
  2,694 and 900 respectively. Three corpus gaps were refused.
- Ledger audit passed for 50 stage rows across five turns. Pricing remains
  placeholder/TBD, so those costs are not reportable.

See `docs/handoff/A_r2.md` for APIs, exact validation output, open issues, and
REQUESTS for pipeline integration.

## Round 3 — complete locally on `a/r3`; live proof blocked

- Added API load measurement, stepped monthly scale modelling, deck-claim
  reconciliation, definition-of-done checks, and the `make measure`/`make record`
  targets.
- `mingw32-make test`: 70 passed.
- Ran a 200-query-per-concurrency `STAGES=fake` diagnostic at concurrency 1/4/8.
  It completed without HTTP failures, but is explicitly test-only and did not
  update `config/pricing.yaml`.
- `scale_model.py` ran with approved assumptions (20 conversations/employee/mo,
  70% utilization) but has no reportable ledger costs or real-mode throughput;
  projections remain TBD. Deck reconciliation marked the unfrozen-eval claim as
  diverging. Definition-of-done reports 2/14 checks passed.
- Offline replay was attempted without network access and failed 4/9 gate
  checks because `out/recordings/` contains no model recordings. Published
  prices/model IDs remain TBD and no live provider credentials are configured.

See `docs/handoff/A_r3.md` for measured diagnostic values, blockers, and
human/B follow-up requests.

## Post-merge Windows integration fix

- `integrate.py` now supports direct Python execution without GNU Make, and
  `mingw32-make integrate-3` is recognized on this Windows host.
- Added `.env` loading for local runtime configuration and actionable API
  unavailable guidance from the infrastructure measurement command.
- Revalidation: 85 tests passed; fake API gate passed 9/9. The integration
  workflow reaches measurement and stops because the API is not running. Start
  it with `mingw32-make run` before running integration in a second terminal.
