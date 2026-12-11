# Person A — Round 2 handoff

## Built

- `ParchiAi.context.assemble(profile, entities, summary, history, chunks, ledger)`
  assembles the fixed instruction, compact entity block, rolling summary,
  history window, and `[filename.md §section]` evidence in that order.
  Optimized mode drops chunks with >80% token-set duplication and truncates
  only at sentence boundaries to the configured context budget. Baseline keeps
  full history and all supplied chunks. `PromptBundle.meta` and the context
  stage log contain `context_tokens`, `chunks_in`, `chunks_used`, and
  `dropped_for_duplication`; durable aggregate-only records go to
  `out/context_metrics.jsonl` (no prompt text is stored).
- `ParchiAi.route.decide(profile, signals) -> RouteDecision` defaults optimized
  to `small`, uses `large` for an explicit escalation signal, and writes
  signal/model decisions to `out/routing_events.jsonl` without saving user
  question text. Signal names:
  `rerank_top_score_below_0.45`, `conflicting_numbers_across_chunks`,
  `exception_or_override_intent`, `multiple_policy_domains`,
  `first_turn_no_resolved_entities`, `failed_grounding_check`.
- `ParchiAi.generate.generate(bundle, model_ref, ledger) -> GenResult` sends
  requests through `llm.py`, applies the profile output-token cap, and records
  provider tokens. The stable system prefix is prompt-cache eligible; cached
  tokens/savings are logged separately, with monetary savings left TBD unless
  the provider's cached-input list rate is configured.
  `configure_generator(llm)` supports deterministic test injection.
- `ParchiAi.verify.check(answer, bundle, ledger) -> VerifyResult` validates
  numbers, conditions, and citations against assembled evidence; allows
  arithmetic only when operands are present and the calculation is shown.
  Failed grounding calls the router with `failed_grounding_check`, retries once
  on `large`, then returns the retrieved excerpt verbatim with “Please confirm
  with HR.” Low retrieval confidence refuses with nearest sections.
- `ParchiAi.config.resolve_profile(profile, disable=...)` applies the five
  ablations. `--disable` and `DISABLE`/`PARCHIAI_DISABLE` environment switches
  are supported by the A-owned CLI.
- `python -m policypilot.ask "…" --profile optimized --grade L3 --city Mumbai`
  is available through the new compatibility entry point. It supports
  `--fake`, session/index/database options, prints citations, stage costs,
  input tokens, and placeholder-pricing notices.
- `scripts/audit_ledger.py` recomputes row/summary charges, checks all ten
  stages and token sources, and excludes shadow rows from conversation totals.
  `scripts/escalation_report.py` reports logged signal counts and model mix.

## Validation and observed output

`make` is unavailable in this Windows environment; the Makefile test target
was run with the installed GNU Make-compatible executable:

```text
> mingw32-make test
python -m pytest -q
.................................                                        [100%]
33 passed, 2 warnings
```

With the real `data/policies/v1.0` index and `STAGES=fake`:

```text
optimized: [03_accommodation.md §3.2], generate input tokens 900, model small
baseline:  [03_accommodation.md §3.2], generate input tokens 2694, model large
```

The three unresolved corpus topics (pet travel, unlisted Mysuru tier, traffic
fine) each returned `Not covered in the current policy (v1.0)` with nearest
sections and no generated model answer.

Ledger audit on those five turns:

```text
Ledger audit passed: 50 stage rows across 5 turns.
Estimated-token rows: 2/50 = 4.0%
PLACEHOLDER PRICING — NOT REPORTABLE
Conversation totals: TBD
```

Commands:

```powershell
mingw32-make test
$env:ALLOW_PLACEHOLDER_PRICING = "1"
$env:STAGES = "fake"
python scripts/build_index.py --policies-dir data/policies/v1.0
python -m policypilot.ask "What is the Tier-1 hotel cap per night for an L3 employee?" --profile optimized --grade L3 --city Mumbai --fake
python -m policypilot.ask "What is the Tier-1 hotel cap per night for an L3 employee?" --profile baseline --grade L3 --city Mumbai --fake
python scripts/audit_ledger.py --db out/r2_final_ledger.sqlite
python scripts/escalation_report.py
```

## Open issues

- Pricing, USD/INR, baseline model rationale, host throughput, and local model
  compute rates remain TBD. The CLI checks used the explicitly allowed
  placeholder mode; all displayed costs were TBD, not measured savings.
- The answer-path acceptance used `FakeLLM` (per the offline test contract), not
  a live provider. `sentence-transformers` and `tiktoken` are absent locally;
  the current real-corpus index and test token counts used deterministic hash
  embeddings and estimated tokenization.
- Real-corpus retrieval check on this fallback embedding measured recall@3
  31/40 (77.5%), below the 90% target. This needs a real local embedding model
  and retrieval tuning, and must be rerun against the same frozen eval after
  human approval.
- `data/eval/questions.jsonl` is still not frozen; policy and eval review is
  required before any tuning or scoring.

## REQUESTS

- Person B: have the pipeline consume `resolve_profile(...)` for the disable
  switches, ensure `no_cache` produces zero cache hits, and propagate retrieval
  low-confidence/nearest-section signals to `PromptBundle.meta` so the A-owned
  verifier can refuse consistently. No B-owned files were edited here.
