# Person B — Round 1 handoff

## Built

- Added the 12 numbered policy documents in `data/policies/v1.0/`, including
  `CHANGELOG.md`. Each policy section is 150–400 words. The three deliberately
  unresolved gaps are pet travel, a city absent from the tier list, and traffic
  fines.
- Added `data/policies/v1.0/city_tiers.yaml` and `data/policies/fact_registry.yaml`
  with 53 policy-backed facts.
- Authored exactly 40 eval questions in the required type mix, plus
  `data/eval/rubric.md`. Paraphrase items point to eight distinct source questions.
  The set has not been frozen and must be reviewed by both people first.
- Implemented `ParchiAi.memory` using the required SQLite `sessions` and `turns`
  schemas. Operations open and close their own connections, so state survives a
  restart. Entities use rule-based city, tier, amount, nights, and category
  extraction; explicit new slots win and absent slots inherit the last persisted
  entity state. The employee grade comes from the session/profile.
- Added corpus/eval validators and memory tests for carry-over, merge semantics,
  one-question clarification, summary cadence/cap, and persistence.

## Memory API

```python
create_session(session_id=None, employee_id="demo-employee", grade="L2",
               home_city="Bengaluru", policy_version="v1.0", db_path=DB_PATH)
load_session(session_id, db_path=DB_PATH) -> dict | None
update_entities(session_id, message, profile=None, db_path=DB_PATH) -> dict
required_slots(intent, entities=None) -> list[str]
clarification_question(intent, entities=None) -> str | None
append_turn(session_id, role, content, turn_index=None,
            resolved_entities=None, retrieved_chunk_ids=None, answer=None,
            cost_inr=None, db_path=DB_PATH) -> dict
maybe_resummarize(session_or_id, summarizer, db_path=DB_PATH) -> str | None
recent_turns(session_id, limit=6, db_path=DB_PATH) -> list[dict]
```

`required_slots` lists missing slots; `clarification_question` returns one
question for the first missing slot. `maybe_resummarize` invokes the injected
one-argument callable only on each third user turn and stores a summary limited
to 180 tokenizer tokens (tiktoken when installed, deterministic fallback
otherwise). `update_entities` does not write a turn by itself; persist the
returned slots with `append_turn`.

## Checks run

`python scripts/check_corpus.py`

```text
Corpus check passed: 13 policy files, 14 numbered sections, 53 registry facts.
```

`python scripts/validate_eval.py`

```text
Eval validation passed: 40 questions (single_turn=12, multi_turn=8, clarification=4, out_of_policy=3, paraphrase=8, exception=5); 8 paraphrase pairs.
Evaluation set is not frozen; human review is still required.
```

`python -m pytest -q`

```text
.................                                                        [100%]
17 passed, 1 warning
```

`make` and `mingw32-make` are not available in this environment, so the `test`
target body (`python -m pytest -q`) was run directly. Chroma emitted one
third-party deprecation warning. No model/network calls are required for these
tests.

## Human review / open issues

- Both engineers should review all policy files and verify every INR figure,
  grade/tier rule, approval boundary, and the three intended policy gaps.
- Both engineers should review all 40 evaluation questions and their expected
  facts/citations. Only after approval should the eval checksum be created.

## REQUESTS

- Person A: no code changes requested. Please review the policy facts and corpus
  with Person B before freezing the eval set.

## Commands

```powershell
python scripts/check_corpus.py
python scripts/validate_eval.py
python -m pytest -q
```
