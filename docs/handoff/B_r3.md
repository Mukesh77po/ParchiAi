# Person B — Round 3 handoff

## Built

- Added `data/eval/FROZEN.sha256` only after human approval of the current policy
  corpus and all 40 questions. SHA-256:
  `a1e34ba14aa32e99ce18b4c769cbcc009d41f4dc0e9d2126f7e2cf15c9bba72b`.
- Implemented `scripts/run_eval.py`: verifies the checksum before pipeline
  answers, supports deterministic `--limit`, profiles/ablations, temperature 0,
  fixed seed, per-question deterministic scoring, optional free-text-only judge,
  and separate `out/judge_cost.json` accounting. Modified-eval override is
  recorded in the output.
- Added `scripts/ablate.py`, `scripts/cache_curve.py`, and
  `scripts/make_report.py`. Missing numbers remain `TBD`; test FakeLLM results
  are explicitly not product accuracy/cost evidence. Report money uses
  `fmt_money()`.
- Filled the four Streamlit Evidence panels from `out/` artifacts; added
  `scripts/demo_prewarm.py`, an 8-line setup section/architecture/reproduction
  command in `README.md`, and the 12-step `DEMO.md`.
- Addressed the A R2 pipeline requests already present on merged `main`:
  `resolve_profile(...)` is applied, `no_cache` is covered by a zero-hit/store
  regression test, and low-confidence/nearest-section signals are forwarded
  into `PromptBundle.meta` for verification. No A-owned files were edited.
- `docs/handoff/merge_r2.md` was not present on merged `main`; reviewed the
  addressed requests in `docs/handoff/A_r2.md` instead.

## Checks run

`python -m pytest -q`

```text
82 passed, 1 warning
```

The warning is Chroma's third-party deprecation warning.

`python scripts/check_corpus.py; python scripts/validate_eval.py`

```text
Corpus check passed: 13 policy files, 14 numbered sections, 53 registry facts.
Eval validation passed: 40 questions (...); 8 paraphrase pairs.
Eval checksum verified: a1e34ba14aa32e99ce18b4c769cbcc009d41f4dc0e9d2126f7e2cf15c9bba72b
```

`ALLOW_PLACEHOLDER_PRICING=1 python scripts/run_eval.py --profile optimized --limit 5`

```text
Eval completed: 5 questions, 0 deterministic-correct, accuracy=0.0%
PLACEHOLDER PRICING — NOT REPORTABLE
Eval hash: a1e34ba14aa32e99ce18b4c769cbcc009d41f4dc0e9d2126f7e2cf15c9bba72b (frozen=True)
```

This is a FakeLLM smoke test only; the 0/5 result is not product accuracy.
No full live/replay eval was run because list prices and provider configuration
remain TBD.

`ALLOW_PLACEHOLDER_PRICING=1 python scripts/cache_curve.py --limit 5 --llm fake`

```text
0.85–0.99: hit rate TBD (no paraphrase questions); accuracy on hits TBD (no cache hits)
```

The limit contains no paraphrase items; the output correctly labels the curve
metrics TBD.

`python scripts/ablate.py` and `python scripts/make_report.py`

```text
no_cache/no_rerank/no_router/no_compression/full_history: marginal saving TBD; accuracy delta TBD
Wrote out/cost_report.md
baseline_mid mean per evaluated conversation: TBD
baseline_frontier mean per evaluated conversation: TBD
optimized mean per evaluated conversation: TBD
Accuracy delta (optimized − baseline_mid): TBD
PLACEHOLDER PRICING — NOT REPORTABLE
```

Streamlit AppTest verified the Chat/Evidence tabs, out-file tables, and
placeholder notice render. `make` is unavailable here; direct Python commands
were run instead.

## Output and reproduction behavior

- `out/eval_<profile>.json`: per-question answer/citations, deterministic
  correctness checks, optional free-text quality result, stage/token details,
  and frozen-eval provenance. Cost fields are `TBD` when pricing is placeholder
  or the run is FakeLLM.
- `out/judge_cost.json`: judge token/cost aggregation, with
  `ledger_included: false`.
- `out/eval_summary.json`: cross-profile cost/accuracy/cache/small-model metrics
  for reconciliation. Live/replay runs append product stage rows to
  `out/ledger.sqlite`; fake-mode values stay non-reportable.
- Optimized evaluation also writes `out/eval_answers.jsonl` and
  `out/quality_report.json`; limited/fake output is marked non-reportable. Gate
  and replay drivers persist `out/gate_check.json` and `out/reproduce.json` for
  the definition-of-done checker.
- `out/ablation.json`, `out/cache_curve.json`, and `out/cache_curve.svg`:
  marginal ablations and threshold sweep. Cache hit-rate caveat is limited to
  paraphrase pairs; fake-run accuracy-on-hits remains TBD.
- `python scripts/make_report.py`: writes `out/cost_report.md` and generated
  `WRITEUP.md`. Five-turn costs are derived only from reportable ledger sessions
  with exactly five turn indices. Do not treat a mean over eval questions as a
  measured five-turn conversation.
- `make reproduce` uses recorded offline requests; `make reproduce-live` is for
  the final live run. Full `make eval-all` has not been run locally.
- The FakeLLM/placeholder smoke outputs were removed after validation and are
  not committed. Final-merge evidence should be regenerated and then committed.

## Final-merge open items

- Prices, USD/INR, baseline model rationale, and infrastructure throughput are
  still TBD; no reportable product costs or savings are claimed.
- Retrieval recall previously measured 31/40 (77.5%) with the hash-embedding
  fallback. Rerun against the frozen set with the approved production embedder.
- The local FakeLLM smoke score is not representative of production accuracy.
- Generated `out/` reports from the smoke run are not final evidence; rerun
  `eval-all`, cache curve, report, and reconciliation at the final merge.

## REQUESTS

- Both engineers: retain the human-approved frozen set; do not alter it without
  explicit approval and a documented override.
- Person A: supply/confirm published pricing, baseline model rationale, and
  measured infrastructure inputs before reportable full runs.
