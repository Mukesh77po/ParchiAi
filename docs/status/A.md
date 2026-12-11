# Person A status

## Round 1 — complete locally on `a/r1`

- Bootstrap was pushed to `main` as `3982025`.
- Implemented recorded OpenAI-compatible chat, replay/offline behavior, local
  embedding wrapper with an explicit deterministic fixture fallback, SQLite
  cost ledger, ingestion, persistent Chroma retrieval, and local reranking.
- Added six-section mini corpus, fact registry, six-question eval fixture, and
  A-owned tests.
- Validation: `mingw32-make test` passed (13 tests); fixture index rebuilt
  twice with six chunks both times; fixture retrieval achieved recall@3 and
  recall@10 of 100%.
- Pricing remains TBD. Cost exports are blocked and displayed cost data is not
  reportable until prices and the baseline model rationale are supplied.

See `docs/handoff/A_r1.md` for APIs, commands, outputs, and open issues.
