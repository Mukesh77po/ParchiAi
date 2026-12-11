# Person B — Round 2 handoff

## Built

- `ParchiAi.cache`: semantic lookup/store with the frozen function signatures.
  Scope is exactly policy version, stack profile, grade, city tier, and intent
  bucket. SQLite persists vectors/answers and computes cosine similarity in
  process; a reachable Redis server is used when configured, with silent SQLite
  fallback. Every lookup records hit/miss, best similarity, configured
  threshold, backend, and latency. `cache_similarity` on the scope supports
  profile thresholds and sweeps.
- `ParchiAi.rewrite`: rewrites only follow-ups (`turn_count > 1`) or elliptical
  questions, via `llm.chat(model="small", max_tokens=60)`. It receives the
  current utterance and entity slots, not transcript history. Failure, empty,
  uncertain, or oversized output falls back to the raw query.
- `ParchiAi.pipeline.run_turn(...)`: ordered injectable pipeline; clarifies
  missing slots, bypasses cache on follow-ups/exceptions/refusals, refuses on
  low retrieval confidence or failed verification, persists normal turns, and
  finalizes the ledger after summary costs. `shadow=True` uses a shadow-tagged
  ledger but does not touch session state or cache.
- `ParchiAi.api`: `POST /chat`, `POST /shadow`, `GET /session/{id}`,
  `GET /ledger/summary`, and `GET /health`. Startup enforces the pricing guard.
- Added `app/streamlit_app.py` and `app/launch.py`; the UI has the employee
  selector, citations, stage-cost bar, badges, replay/placeholder notices,
  profile comparison, and four empty Evidence panels. `make run` starts API and
  UI through the launcher.
- Added `scripts/gate_check.py --llm fake`, shared backend tests, rewrite tests,
  pipeline/API tests, and a clearly marked test-only tariff for accounting
  plumbing. Do not use test-fixture costs in reports or claims.

## API and shadow behavior

- `POST /chat` accepts `session_id?`, `message`, `employee_id`, `grade`,
  `home_city`, `profile?`, and `policy_version`. Profile defaults to `PROFILE`
  or `optimized`. New sessions default to L3/Bengaluru from the request model.
- `POST /shadow` accepts `session_id`, `message`, `profile?`, and optional
  `shadow_profile`. It defaults to the other of baseline/optimized and rejects
  missing sessions or identical profiles. Its response has `shadow: true`.
- Shadow rows are persisted with `shadow=1`; standard ledger totals exclude
  them. Shadow execution bypasses cache lookup/store and does not append turns,
  update session `last_seen`, or regenerate the rolling summary.
- Cache backend configuration: `PARCHIAI_CACHE_BACKEND=auto|sqlite|redis`,
  optional `REDIS_URL`, `PARCHIAI_CACHE_DB`, and `CACHE_SIMILARITY_THRESHOLD`.
  Pipeline reads the profile threshold in `config/settings.yaml`.
- Storage overrides for test/deployment: `PARCHIAI_SESSION_DB`,
  `PARCHIAI_LEDGER_DB`, and `PARCHIAI_PRICING_PATH`.

## Checks run

`python -m pytest -q`

```text
................................................                         [100%]
48 passed, 1 warning
```

The one warning is Chroma's third-party deprecation warning.

`python scripts/gate_check.py --llm fake`

```text
PASS API starts with pricing guard
PASS 1. context stored: Mumbai / L3 / 3 nights
PASS 2. hotel cap grounded
PASS 3. meal follow-up carries entities
PASS 4. weekend condition
PASS 5. pet travel refused
PASS restart survives stored context
PASS non-shadow stage ledger complete
PASS cost greater than zero
Gate result: 9/9 checks passed
```

The positive-cost gate uses `tests/b_pricing_fixture.yaml`, explicitly marked
`test_only`; it checks ledger plumbing only and is never a reportable product
cost.

Streamlit was launched using `python app/launch.py` with the test-only fixture.
The chat rendered in the browser and Streamlit AppTest confirmed both
`optimized (normal)` and `baseline (shadow)` cost metrics after enabling the
comparison. `make` is unavailable on this Windows PATH, so the test target body
was run directly with `python -m pytest -q`.

## Run commands

PowerShell development setup:

```powershell
$env:ALLOW_PLACEHOLDER_PRICING = "1"
$env:STAGES = "fake"
python scripts/gate_check.py --llm fake
python app/launch.py
```

Use `--llm live` or `--llm replay` to exercise the real-stage modes when the A
stages, model configuration, keys, and recordings are ready. For production
pricing, do not set `PARCHIAI_PRICING_PATH` to the test fixture.

## Open integration items

- Pricing and model identity remain TBD. The test-only tariff is not a
  substitute for human-approved published list prices.
- The 40-question eval remains unfrozen pending the human policy/eval review.
- Round 1 real-corpus retrieval was previously measured below target at 31/40
  (77.5%) using the deterministic hash embedding fallback; no eval questions
  were tuned in Round 2.
- The live pipeline still depends on the A-owned `context.py`, `route.py`,
  `generate.py`, and `verify.py` implementations. The fake gate is not evidence
  that the real model path passed.

## REQUESTS

- Person A: complete/validate the real context, routing, generation, and
  verification stages and address the retrieval-recall gap against the reviewed
  corpus/eval set before the live Round 2 gate.
- Both engineers: review and approve the corpus/eval set before creating
  `data/eval/FROZEN.sha256`.
