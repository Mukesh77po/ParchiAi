# Person A — Round 1 handoff

## Built

- `ParchiAi.llm.LLMClient.chat(...)` calls an OpenAI-compatible
  `/chat/completions` endpoint, retries retryable failures with exponential
  backoff, preserves provider usage, and flags estimated token usage when the
  provider omits it. Successful calls are stored by canonical request SHA-256
  in `out/recordings/`; `REPLAY=1` serves the matching recording and
  `OFFLINE=1` rejects live chat requests. `FakeLLM` is deterministic and has no
  network path.
- `ParchiAi.llm.embed(texts, model=None)` uses local Sentence Transformers
  when installed; in lightweight/offline fixture environments it uses a
  deterministic local hash-vector fallback. The fallback is identified in the
  ingestion cost metadata.
- `ParchiAi.ledger.TurnLedger` persists frozen-schema rows in SQLite. Use
  `record(...)` for one of the ten stages, `infra_alloc()` and
  `ingestion_alloc()` for configured allocations, `finalize()` for the single
  summary row, `totals()` for non-shadow turn totals, and `export_csv(path)`
  for guarded CSV output. Placeholder pricing blocks report/export.
- `ParchiAi.ingest.split_policy_file(path, ...)` produces heading-aware chunks;
  `ParchiAi.ingest.ingest(policies_dir, ...)` replaces/upserts the requested
  policy-version collection in persistent Chroma and writes
  `out/ingestion_cost.json`.
- `ParchiAi.retrieve.retrieve(query, policy_version, top_k, ledger)` filters by
  policy version, hybrid-ranks Chroma results, returns no chunks below the
  0.35 confidence floor, and records the low-confidence signal on the ledger.
  `configure_retriever(persist_dir)` selects an index for checks/tests.
- `ParchiAi.rerank.rerank(query, chunks, keep, ledger)` passes through when
  disabled and otherwise uses one cached local cross-encoder instance, with a
  deterministic lexical fallback if unavailable.
- Fixtures: `tests/fixtures/mini_policies/`, `mini_registry.yaml`, and
  `mini_eval.jsonl`.

## Commands and observed output

`make` is not on this Windows PATH. The installed GNU Make-compatible command
is `mingw32-make`; this runs the same Makefile target:

```text
> mingw32-make test
python -m pytest -q
.............                                                            [100%]
13 passed, 2 warnings
```

Index build was run twice:

```text
Built policies_v1_0: 6 chunks
Ingestion infrastructure cost: TBD (host hourly rate is TBD)
Embedding tokens: 446
...
Built policies_v1_0: 6 chunks
Ingestion infrastructure cost: TBD (host hourly rate is TBD)
Embedding tokens: 446
...
```

Fixture retrieval check:

```text
Questions evaluated: 6
Recall@3: 6/6 = 100.0%
Recall@10: 6/6 = 100.0%
```

Commands:

```powershell
mingw32-make test
python scripts/build_index.py --policies-dir tests/fixtures/mini_policies
python scripts/retrieval_check.py --policies-dir tests/fixtures/mini_policies `
  --registry tests/fixtures/mini_registry.yaml --eval tests/fixtures/mini_eval.jsonl
```

## Open issues

- All list prices, USD/INR, host throughput, local inference prices, and
  `baseline_model_rationale` remain `TBD` by design. Reports must not be
  generated as reportable until a human supplies them.
- This environment does not have `sentence-transformers` or `tiktoken`
  installed. Fixture indexing used the deterministic hash-vector fallback and
  estimated token counting; model-quality claims cannot be inferred from this
  fixture check.
- The corpus/eval acceptance still needs to be run against Person B's real
  policy corpus and frozen evaluation set after merge.

## REQUESTS

- None to Person B for Round 1.
