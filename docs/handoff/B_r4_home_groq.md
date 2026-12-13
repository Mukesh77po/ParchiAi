# Person B — home page and Groq follow-up handoff

## Built

- Added an English Home page with a centered policy-assistant prompt, starter
  questions, a clear path to a new conversation, and navigation to
  Conversation/Evidence.
- Applied the supplied minimal workspace structure: left navigation, central
  assistant card, and right employee-profile/differentiator cards, with a cool
  white/navy palette and coral highlight.
- Kept grade, home city, answer optimization, and comparison controls in the
  compact sidebar profile section.
- Added Groq OpenAI-compatible routing through `GROQ_BASE_URL`,
  `GROQ_API_KEY`, and `GROQ_MODEL` (optional small/large model IDs).
  API health reports configuration readiness without revealing credentials.
- Sourced Groq `openai/gpt-oss-120b` list rates from the official model page:
  $0.33/M input, $0.17/M cached input, and $0.71/M output (retrieved 2026-12-13).
  Configured the RBI/FBIL USD-INR reference rate of ₹92.7024 per USD for
  2026-12-11. Local-compute/infra/ingestion allocations and a distinct frontier
  baseline remain TBD, so full product costs are still non-reportable.
- Added a clearly labeled INR Groq API cost per turn and for the
  current five-turn block when provider usage and INR conversion are available.
  This model-only amount excludes all local and infrastructure allocations; the full
  conversation total stays unavailable until those prices are supplied.
- Added privacy-safe `GET /ledger/usage` and Evidence charts that auto-refresh
  every 10 seconds: per-model INR token cost, input/output tokens, and turn
  latency, plus a recent per-model call table. The endpoint omits session IDs
  and user messages; it maps ledger model keys to configured provider IDs.
- Token counts remain visible when rates are unavailable, but cost becomes
  `TBD` rather than a misleading zero. Full product cost remains distinct from
  the Groq-only token charge. Saved evaluation plots appear only when the
  corresponding evidence is reportable.
- Replaced the in-flow Conversation text form with Streamlit's native
  bottom-pinned chat composer; questions and answers remain in chronological
  user/assistant pairs.
- Replaced the short placeholder README with project setup, provider-key
  handling, demo steps, validation evidence, limitations, and hosting guidance.
  It recommends a persistent-volume deployment rather than Render Free.

## Groq token-cost calculation

For `openai/gpt-oss-120b`, Groq's sourced rates are $0.33/M uncached input,
$0.17/M cached input, and $0.71/M output. With the configured RBI/FBIL reference
rate of ₹92.7024/USD, the model-only turn charge is:

```text
₹92.7024 × ((input_tokens - cached_input_tokens) × 0.33
             + cached_input_tokens × 0.17
             + output_tokens × 0.71) / 1,000,000
```

The UI adds provider-reported model-token charges across the current five turns.
This is not the full product cost: embedding, reranking, host, and ingestion
allocations remain TBD.
- Chat now displays provider-reported Groq API cost in INR per turn and as a
  rolling five-turn subtotal when usage/rates are available. A nearby note
  clarifies that this is the Groq charge only; the full product total remains
  unavailable until local and infrastructure allocations are priced.
- Fixed follow-up intent parsing for plural “meals” and added a deterministic
  employee-slot rewrite so “What about meals?” after a hotel lookup asks the
  meal-per-diem policy question instead of carrying the prior hotel intent.
- Expanded friendly handling to cover polite greetings such as “Hello, how are
  you?” and added an exact-source response for the documented weekend hotel rule,
  avoiding an unsupported model expansion.

## Validation

- `mingw32-make test`: 162 passed, 2 third-party warnings.
- Evidence-page AppTest: no Streamlit exceptions; `py_compile` and
  `git diff --check` passed.
- Streamlit AppTest: Home-first navigation, employee controls, and
  Start-conversation transition passed with no exceptions.
- Browser smoke: Home → new conversation → hotel-cap answer with citation and
  Trust Mode evidence passed under Fake stages.
- Regression test: hotel-cap turn followed by “What about meals?” resolves to
  `04_meals.md §4.1` and the L3 Tier-1 ₹1,600 full-day meal per diem.
- Weekend hotel exception answer now quotes the exact §3.2 condition and
  pre-booking approval from retrieved evidence; Groq is not called for this
  already-explicit rule.
- Mocked Groq adapter tests verify the Groq-compatible endpoint, bearer auth,
  model selection, provider-reported usage, and that the key is absent from
  recordings.
- `py_compile` and `git diff --check` passed.

## Round 2 live development checks (not PPT-ready product claims)

- With a rotated local `.env` key and `STAGES=real`, `scripts/gate_check.py`
  passed 9/9 against an isolated built v1.0 index, including restart survival,
  citations, and the policy-silence refusal. Its test-only cost wording should
  not be treated as a reportable cost.
- `check_corpus.py`: 13 policy files, 14 numbered sections, 53 registry facts.
  `validate_eval.py --version v1 --require-frozen`: 40 questions and frozen
  checksum verified.
- Isolated retrieval check: recall@3 38/40 (95%), recall@10 38/40 (95%);
  Q22 and Q24 missed. The checker exits nonzero because it requires 100%, though
  this exceeds the project’s 90% recall@3 target.
- Live `run_eval.py` v1 development split, 40 question sequences / 49 user
  turns per profile, `--judge none`:
  - `baseline_mid`: deterministic-correct 6/40 (15.0%); provider-token charges
    ₹0.769376 ($0.008299).
  - `optimized`: deterministic-correct 12/40 (30.0%); provider-token charges
    ₹0.498862 ($0.005381).
  - Token-only delta: ₹0.270514 ($0.002918), 35.2% lower for optimized;
    input tokens 19,317 → 9,405, output tokens 2,711 → 3,208.
  - These are development-set Groq-token subtotals, not five-turn averages or
    full product costs. Evaluation output marks pricing non-reportable because
    local retrieval, host, and ingestion allocations are TBD. The answer score
    remains far below the 90% floor; do not claim cost savings without caveat.
- `audit_ledger.py` passed for both isolated eval ledgers: 588 stage rows across
  49 turns each; zero estimated-token rows. No held-out test was consumed.

## Groq setup

Copy `.env.example` to `.env`; configure `GROQ_API_KEY` and an account-valid
`GROQ_MODEL`. Set `GROQ_BASE_URL=https://api.groq.com/openai/v1`. Keep `STAGES=fake` for the local preview. For
live provider calls set `STAGES=real`; placeholder pricing also requires
`ALLOW_PLACEHOLDER_PRICING=1` and must remain visibly non-reportable.

Added a local `GET /v1/models` discovery route to avoid 404s from model-list
clients. It lists only configured model IDs and never returns credentials.
Chat requests still use this app's `/chat` route; Groq model calls use the
separate remote `GROQ_BASE_URL=https://api.groq.com/openai/v1`.

## REQUESTS

- Human/Person A: verify embedding/reranker/host/ingestion allocations and the
  frontier baseline model before any end-to-end product-cost claim.
- Person A: investigate live verifier false positives on valid general-policy
  text (e.g. Q01/Q02 were rejected as embedded instructions) and live
  grounding-retry refusals on in-policy questions before the answer-quality
  score is used for a submission claim.
- The first Groq key posted in chat was considered compromised and must be
  revoked. Subsequent live checks used a rotated key loaded only from local
  `.env`; no key value is recorded in the repo or recordings.
