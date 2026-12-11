# Person A — Round 3 handoff

## Built

- `scripts/measure_infra.py` sends exactly 200 mixed eval prompts at
  concurrency 1, 4, and 8. It writes `out/infra_measured.json` with requests
  per hour, p50/p95/first-request latency, system CPU/memory, optional API
  process CPU/RSS, profile throughput, errors, mode, and reportability.
  `--start-api` starts an isolated fake/test-tariff API for diagnostics.
  `--write-config` is the only path that changes
  `infra.measured_queries_per_hour`; it refuses test/fake runs.
- The module docstring quotes the report formulas:
  `infra_alloc = host_hourly_usd / measured_queries_per_hour` and
  `ingestion_alloc = ingestion_usd_total / assumed_corpus_queries_lifetime`.
- `scripts/scale_model.py` builds explicitly labelled MODELLED 1k/10k/100k
  scenarios. Host counts use `ceil(volume / (qph * 730 * utilization))`,
  monthly infrastructure is stepped by host count, and product costs remove
  per-turn `infra_alloc` before adding host costs. It uses the approved
  assumptions of 20 conversations/employee/month and 70% utilization. Missing
  or placeholder inputs remain `TBD`.
- `docs/deck_claims.yaml` contains only the Round 1 values supplied in the
  prompt. `scripts/reconcile_deck.py` compares them to `out/` evidence, emits
  CONFIRMED/DIVERGES/TBD and exact replacement sentences, and writes
  `out/deck_reconciliation.md`. The current unfrozen 40-question set causes the
  “frozen set” statement to DIVERGE.
- `scripts/definition_of_done.py` checks the requested proof artifacts and
  writes `out/definition_of_done.json`.
- `make measure`, `make record`, and convenience scale/reconcile/DoD targets
  were added to A-owned `make/a.mk`. `scripts/integrate.py` now selects
  `make` or `mingw32-make`.
- Exposed explicit `warm_embedding_model()` and `warm_reranker()` hooks. Their
  caches ensure each model loads at most once per process. Person B’s API
  lifespan still needs to invoke them for eager startup warming.

## Validation and observed outputs

`mingw32-make test`:

```text
......................................................................       [100%]
70 passed, 2 warnings
```

Load test was run using `--start-api`, `STAGES=fake`, and
`tests/b_pricing_fixture.yaml` (test-only tariff). All requests returned
successfully; these diagnostic values are not product throughput and were not
written into pricing:

```text
concurrency=1 success=200/200 qph=13889.71 p50=27113.80ms p95=49062.20ms
concurrency=4 success=200/200 qph=24268.07 p50=14273.85ms p95=27696.52ms
concurrency=8 success=200/200 qph=22783.61 p50=14424.54ms p95=29679.46ms
CPU/memory metrics: psutil
Measurement status: TEST/PLACEHOLDER — NOT REPORTABLE
```

The JSON records first-request latency, CPU and memory as well; all values are
from a fake pipeline/test-only tariff. `config_updated` is false and
`config/pricing.yaml` was not changed.

`scale_model.py` ran with `MODELLED — INPUTS TBD/NOT REPORTABLE`; all monthly
cost and host-count fields are `TBD`. The approved assumptions are 20
conversations per employee per month and 70% utilization. The local database
has no reportable baseline/optimized five-turn costs and the infrastructure
measurement is fake.

`reconcile_deck.py` ran: baseline/optimized costs, savings, monthly cost, cache
rate, small-model handle rate, and accuracy are `TBD`. It flags the frozen
40-question sentence as `DIVERGES`: the file contains 40 authored questions,
but `data/eval/FROZEN.sha256` is absent. Suggested replacement:

> The authored set contains 40 questions but is not frozen; accuracy claims remain TBD.

`definition_of_done.py` ran and returned **2/14** checks passed: prototype and
deck reconciliation artifact. Remaining proof artifacts (live gate, report,
ablation, cache curve, replay, and eval evidence) are not present on merged
Round 2 `main`.

Offline replay was explicitly tested with `python scripts/gate_check.py
--llm replay` (the script sets both `OFFLINE=1` and `REPLAY=1`):

```text
PASS API starts with pricing guard
PASS 1. context stored: Mumbai / L3 / 3 nights
FAIL 2. hotel cap grounded
FAIL 3. meal follow-up carries entities
FAIL 4. weekend condition
PASS 5. pet travel refused
PASS restart survives stored context
FAIL non-shadow stage ledger complete
FAIL cost greater than zero: test-only fixture tariff; not reportable
Gate result: 4/9 checks passed
```

No network request was made. The repo has no live model recordings, so a
successful replay cannot be claimed.

`definition_of_done.py` ran and reported **2/14** checks passed (prototype and
deck reconciliation artifact); the missing eval, gate, ablation, replay, and
report artifacts are listed as failures in its output. The generated artifacts
under `out/` are local; final reports should be committed at the final merge.

## Not completed / blockers

- `docs/handoff/merge_r2.md` was not present on merged `main`; B’s
  `docs/handoff/B_r2.md` REQUESTS were reviewed.
- B requested retrieval recall work. The last measured deterministic-hash
  fallback result was 31/40 (77.5%). I did not tune against the still-unfrozen
  eval set. Sentence Transformers is not installed locally, and policy/eval
  review is pending.
- `make record` was not run: product prices, model IDs/rationale, live API
  credentials, and frozen eval approval are missing. `out/recordings/` contains
  no model recordings, so `OFFLINE=1 REPLAY=1` cannot yet demonstrate the full
  story.
- The API now has warm-up hooks available, but the API lifecycle is B-owned and
  does not call them. Cold-start latencies above are fake-mode diagnostics, not
  local-model cold-start measurements.
- Reviewed `app/streamlit_app.py`: request failures use `st.error` with an
  exception type/message; no traceback renderer is used.

## Post-merge Windows run follow-up

- `scripts/integrate.py` now accepts `--no-make` and executes the Round 3 Python
  targets directly when GNU Make is unavailable. It also auto-detects
  `mingw32-make`; `make/a.mk` passes selected `LLM`/`JUDGE` modes through.
- `measure_infra.py` now gives a direct “API unavailable” message and tells the
  operator to start it with `mingw32-make run`; test-only measurement remains
  available through `python scripts/measure_infra.py --start-api`.
- `ParchiAi.config` loads simple `.env` entries without overriding environment
  variables, so the launcher can consume local provider settings without
  committing secrets.
- Revalidation after the fix: `mingw32-make test` passed 85 tests. The
  test-only API gate passed 9/9. `mingw32-make integrate-3` now selects the
  installed MinGW make and reaches `measure`, then stops clearly because no API
  server is running. No reportable/live integration was claimed.

## REQUESTS

- Person B: call `llm.warm_embedding_model()` and `rerank.warm_reranker()` from
  API startup when `STAGES=real`; ensure the Round 3 eval artifacts expose
  profile cost/accuracy/cache/small-model metrics for the reconciliation and
  scale scripts. Preserve test-only tariff labels.
- Both engineers/human: review policies/eval and freeze the 40 questions before
  retrieval tuning or accuracy reporting.
- Human: supply approved published prices, USD/INR, chosen baseline model and
  rationale, plus local `.env` provider settings before live recording/replay.
- Operator: start the API/UI in one terminal (`mingw32-make run`) before
  `mingw32-make integrate-3` in another; use `python scripts/integrate.py 3
  --no-make` on machines without either GNU Make executable.
