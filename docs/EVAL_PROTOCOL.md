# Evaluation Protocol — v1 development and v2 held-out test

## Fixed product cost budget

- Team-declared budget: **₹1.00 ($0.011) per five-turn product conversation**,
  equivalent to **₹0.20 ($0.0021) per turn**. This target is fixed and must not
  be changed in response to measured results.
- The target is read from `cost_budget_inr` in `config/pricing.yaml`. It is an
  all-in product cost target; judge and evaluation costs are excluded.
- The repository's five-turn cost definition is retained: use ledger
  conversations with exactly five user turns, then compute the mean and its
  bootstrap interval across eligible conversations. The scripted five-turn
  demo story is also reported separately as a reproducible example; it does
  not replace the across-conversation estimate.

## Prompt 6 dev selection rule (declared before dev runs)

- Use the fixed seed `2026` and generation temperature `0.0` for every dev
  operating point. Only complete `live` or `replay` dev results may select a
  configuration; `fake` output is diagnostic and cannot be a finalist.
- Select the configuration with the lowest mean product cost per dev
  evaluation conversation among those whose accuracy is both at least 90%
  absolute and at least **baseline_mid dev accuracy − 2 percentage points**.
- Resolve an exact mean-cost tie by choosing the configuration with the higher
  lower endpoint of its 95% Wilson accuracy interval. If no configuration
  satisfies both accuracy thresholds, record that no configuration qualifies;
  do not relax the rule.
- The selection uses the reported dev conversation mean cost; the separate
  five-turn KPI continues to use the repository's eligible exactly-five-turn
  ledger sessions defined above.

### Planned operating points

The grid is fixed in `config/settings.yaml`: `baseline_frontier`,
`baseline_mid`, `mid_rerank`, `mid_cache`, `router_only`, `router_rerank`,
`router_rerank_compression`, `small_only`, `optimized`,
`optimized_no_cache`, `optimized_no_tier0`, `optimized_topk3`, and
`optimized_topk5`. `small_only` has no escalation and is a lower-bound point.

## Current state and provenance

- The original `data/eval/questions.jsonl` (v1, 40 questions) existed and was
  run before v2 existed. It is **development data forever**; use it only for
  tuning and development checks.
- The v2 gold template exists, but no independent A/B transcriptions have been
  completed. Therefore v2 questions have **not** been generated, reviewed, or
  frozen, and no v2 evaluation has been run.
- The required v2 provenance statement, to be completed after the humans do
  the work, is: **“v2 was generated from the reconciled human gold table and
  fact registry, not from pipeline outputs; it was frozen after human review
  and before its first run.”** Record the freeze hash and approval date beside
  the final report. Do not use this statement as a completed historical claim
  until those steps have actually happened.

## 1. Independent gold transcription

1. Read `data/eval/gold_tables.yaml`, which is a locator-only template. Every
   entry has an ID, source file, section, keys, and `value: TBD`. The template
   includes registry facts, numeric tables/rules, city-tier rows, and
   policy-coverage candidates.
2. Make independent copies named
   `data/eval/gold_tables.A.yaml` and `data/eval/gold_tables.B.yaml`. Two humans
   transcribe from the policy prose separately. Do not copy values from the
   fact registry, v1 expected answers, parser output, LLM output, or pipeline
   answers. Keep YAML types consistent: numbers as numbers, policy labels as
   strings, and multi-field rules as mappings.
3. Run `python scripts/check_gold.py`. It lists every differing/missing field
   and writes no agreed file if there is a disagreement or any unresolved
   value. When the transcriptions agree and are complete, it writes
   `data/eval/gold_tables.yaml` with their hashes and `status: agreed`.
4. Resolve all disagreements by returning to the policy text; never average or
   silently choose one transcription.

## 2. Draft questions and human review

Only after Step 1 succeeds:

1. Run `python scripts/gen_eval_v2.py`. It reads only the reconciled gold table
   and `fact_registry.yaml`; it does not inspect pipeline outputs or make model
   calls. Wording is deterministic and templated. The script writes a draft,
   not a freeze.
2. The expected answer carries `gold_values`, keyed by `source_fact_ids`.
   `scripts/validate_eval.py --version v2` proves each value equals the agreed
   gold value; that equality check does **not** replace human semantic review.
3. Two humans review all 80 questions and expected answers for correctness,
   clarity, coverage, answer phrasing, citations, profile context, and
   non-duplication. Resolve issues before any v2 run.
4. v2 composition (80 questions total):

   | Type | Total | Dev | Test |
   |---|---:|---:|---:|
   | `single_turn` fact lookup | 26 | 7 | 19 |
   | `multi_turn` follow-up | 18 | 4 | 14 |
   | `clarification` | 8 | 2 | 6 |
   | `out_of_policy` | 6 | 2 | 4 |
   | `paraphrase` variants | 12 | 3 | 9 |
   | `exception` / edge | 10 | 2 | 8 |
   | **Total** | **80** | **20** | **60** |

   Each of the 12 paraphrase variants links to a source question among the
   single-turn questions; both members must be in the same split. The v2
   validator also rejects exact normalized test-question text appearing in
   dev.
5. Run `python scripts/validate_eval.py --version v2`. After both humans approve
   the content and validator passes, a human creates
   `data/eval/FROZEN_v2.sha256`. The generator and validator never write a
   freeze. The hash must be verified before the first v2 run.

## 3. Split use and test guard

- v1 questions are always dev. v2 dev supports prompt, retrieval, routing,
  threshold, and chunking development. Never tune on v2 test.
- The default `run_eval.py` path is v1 dev. To run v2 dev, select the v2 file
  and `--split dev`.
- A test run requires the v2 file, its human-approved freeze, a full split
  (no `--limit`), `--split test --final`, and `--llm live` or `--llm replay`.
- Test use is one time per profile. Each accepted test run appends one JSONL
  record to `out/test_split_runs.log` containing UTC timestamp, profile,
  current git SHA, and `--final`. Refused attempts are not recorded as runs.
- Reports and the Evidence tab display the number of logged test runs. Preserve
  the log with final artifacts.

## 4. Statistical reporting

- **Accuracy and proportions:** report the numerator, denominator, and 95%
  Wilson score interval. This includes overall accuracy, type accuracy,
  groundedness, refusal/clarification correctness, cache rates, and other
  accuracy-like proportions. Fake-run numbers are test diagnostics, not
  product claims.
- **Baseline comparisons:** pair by identical question ID. Report optimized
  minus baseline accuracy with a paired percentile bootstrap interval (10,000
  resamples, seed 2026). Report exact two-sided McNemar as a secondary check.
  Never compare unpaired profile averages as the accuracy delta.
- **Cost per conversation:** report a percentile bootstrap interval over whole
  conversations (10,000 resamples, seed 2026). Baseline/optimized cost
  differences resample matched question IDs together. Five-turn ledger
  conversation costs use bootstrap resampling over eligible five-turn sessions.
  Modelled scale costs carry intervals from resampled measured product costs;
  fixed host-capacity assumptions are stated separately.
- The plain-language explanation in `make_report.py` and Evidence says that a
  Wilson interval is a plausible range for accuracy under repeated samples,
  while a bootstrap interval shows uncertainty in the mean conversation cost
  by resampling conversations. Paired intervals preserve the same question
  pairing in both profiles.
- Missing, mismatched, unfrozen, fake, or unpriced data stays `TBD`; no interval
  is fabricated. Judge cost stays outside the product ledger.

## 5. Traces and failure analysis

Each question record in `out/eval_<profile>.json` preserves the question,
expected values, final answer, retrieved chunk IDs/locations, reranked
IDs/locations, route (`small`/`large`/`cache`), cache hit, and verifier outcome.
`scripts/failure_analysis.py` is for dev reports only and assigns one primary
failure category: `retrieval_miss`, `rerank_drop`, `generation_error`,
`verify_false_reject`, `wrong_route`, `cache_false_hit`, `false_refusal`,
`false_answer`, or `clarification_error`. `tier0_error` is intentionally not
implemented yet. The generated Markdown includes counts and representative
examples; category precedence is deterministic.

## Reproduction commands

```powershell
python scripts/check_gold.py
python scripts/gen_eval_v2.py
python scripts/validate_eval.py --version v2
python scripts/run_eval.py --split dev --eval data/eval/questions_v2.jsonl --profile optimized
# After reviewed freeze only:
python scripts/run_eval.py --split test --final --profile baseline_mid --llm live --judge live
python scripts/run_eval.py --split test --final --profile baseline_frontier --llm live --judge live
python scripts/run_eval.py --split test --final --profile optimized --llm live --judge live
python scripts/failure_analysis.py --report out/eval_optimized.json
python scripts/make_report.py
```

The first three commands intentionally stop at the human-transcription gate
until both gold copies are complete and reconciled.
