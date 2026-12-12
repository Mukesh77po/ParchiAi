# ParchiAi Round 4 Addendum

## Mode

Round 4 is single-person. The master’s file-ownership table (§5) and
concurrency workflow (§6) are suspended: you may edit any file, and you work on
one branch per prompt (`r4/pN`), merged into `main` after acceptance. All other
master rules still apply, especially: no invented numbers, list-price
accounting, everything through `llm.py`, ₹ first with ($) in brackets, no
secrets in git, no agent frameworks.

Start every prompt by inspecting, not assuming. The repo already exists. Read
`docs/status/*`, `docs/handoff/*`, `git log`, and run `make test` before editing.
Extend what exists; do not rebuild it. The frozen contract in `types.py` changes
only where a prompt says "approved change", and then only by adding
backward-compatible fields with defaults.

## New rules for Round 4

1. **Eval integrity.** `questions.jsonl` (v1, 40 questions) stays untouched. It
   has been run and used for tuning, so from now on it counts as dev data. New
   questions go in `data/eval/questions_v2.jsonl`, authored from independent
   gold data before any v2 run, with a split field (`dev` or `test`). Tuning
   (thresholds, routing, prompts, chunking) uses dev only. The test split is
   run once per profile, at the end (Prompt 6), through a guarded flag that
   logs every use. Write all of this in `docs/EVAL_PROTOCOL.md`.
2. **Honesty about order.** The protocol file must state plainly that v1 was run
   before v2 existed, that v2 was generated from gold tables and not from
   pipeline outputs, and that v2 was frozen before its first run.
3. **Statistics are mandatory.** Every accuracy figure in a report carries a
   95% interval. Every baseline-versus-optimized comparison uses a paired
   method. Every cost figure per conversation carries a bootstrap interval.
4. **Model ladder (confirm these ids on your accounts).** small =
   `claude-haiku-5-5`; large and baseline_mid = `claude-sonnet-5-5`;
   baseline_frontier = `claude-opus-5-5`. Judge = a different model family
   (default `gemini-3.8-flash`); judge cost is tracked separately and never
   added to the product ledger. Reasoning/thinking tokens count as output
   tokens, so set the lowest reasoning setting for the generation models (check
   the provider docs for the parameter name) and record the setting in
   `pricing.yaml`.
5. **Prices are dated.** Every price in `pricing.yaml` has `retrieved_from` and
   `retrieved_on`. The app refuses to report numbers while any price is `TBD`.
6. **Status.** Keep `docs/status/R4.md` updated at the end of every prompt:
   what is done, commands, open issues, and what is skipped on purpose.
