# Round 3 merge-fix record

## Commit

- `merge-fix: complete round 3 evidence integration`

## Minimal integration fixes

- The real-stage FastAPI lifespan now invokes the existing A-owned embedding
  and reranker warm-up hooks. Hook failures are logged and do not block startup.
- `run_eval.py` writes cross-profile `out/eval_summary.json` metrics consumed by
  deck reconciliation. Live/replay runs write product stage rows to
  `out/ledger.sqlite`; FakeLLM metrics remain non-reportable.
- Optimized evaluation also writes answer JSONL and a quality artifact. Limited
  or fake runs are explicitly marked non-reportable. Gate and replay scripts
  persist proof files consumed by the definition-of-done check.
- API startup in `STAGES=real` invokes A's cached embedding and reranker warm-up
  hooks; failures are logged and don't prevent fallback startup.
- The definition-of-done checker accepts clarification turns without factual
  citations and requires a reportable quality artifact.
- Cache sweep output includes the selected threshold key. The report identifies
  allocation assumptions and uses ledger sessions with exactly five turns for
  five-turn cost; absent reportable evidence remains TBD.
- Updated the A-owned `tests/a_r3.py` reconciliation expectation: the human
  approved and frozen 40-question set is now `CONFIRMED`, not `DIVERGES`.

## Validation and blockers

- `python -m pytest -q`: 83 passed, 1 third-party Chroma deprecation warning.
- `check_corpus.py` and `validate_eval.py` pass, and the frozen checksum matches.
- `make integrate-3` could not run because `make` is not installed.
  `python scripts/integrate.py 3` selects `make` and fails on the same missing
  executable at `make measure`.
- A five-question FakeLLM smoke run returned 0/5 deterministic-correct and is
  not reportable; its generated files were removed rather than committed.
- Product `eval-all`, reconciliation with reportable evidence, offline replay,
  and definition-of-done remain blocked by TBD published prices, missing model
  credentials/recordings, and no reportable live infrastructure measurement.
