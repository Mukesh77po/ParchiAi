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
