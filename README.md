# ParchiAi

**Policy-grounded reimbursement Q&A with conversation memory, citations, and a per-stage cost ledger.**

Built for the CodeRed ’26 prototype round, Galent PS 01 (Startup Track). Team TECHVANTA.

ParchiAi answers employee reimbursement questions from a versioned policy corpus. Every answer cites the policy section it came from, and questions the policy does not cover are refused instead of guessed. Conversation context is stored in SQLite and survives an API restart. Each answer is logged to a cost ledger so you can see what it cost, stage by stage.

---

## Evidence status

This is a development prototype, and the numbers below are **not final product results**. They come from the frozen v1 development set (40 questions), which has also been used for tuning, so it is not a held-out test.

| Measure (40 dev scenarios) | `baseline_mid` | `optimized` |
|---|---|---|
| Deterministic answer score | 15% | 30% |
| Groq token charge | ₹0.7694 ($0.008299) | ₹0.4989 ($0.005381) |

USD values are the ledger's provider-priced token totals. INR uses the
configured ₹92.7024/USD reference rate in `config/pricing.yaml`.

What this does and does not show:

- Both accuracy scores are **below the 90% target**. The optimized profile scored higher than the baseline, but neither is good enough to claim.
- The token charge is **35.2% lower** for `optimized`. That is **token cost only**. Local compute, hosting, and ingestion are not priced yet, so this is not a full-product cost saving.
- Do not compare this with the Round 1 deck’s projected 86% reduction. That figure was a projection from assumed prices, and this run does not confirm it.
- The configured `small` and `large` model aliases both point to `openai/gpt-oss-120b`. Savings here come from skipping model calls (exact local lookups) and shorter context, **not** from routing to a cheaper model.
- Retrieval is not the main problem: 38 of 40 expected sections appear in the top 3 results (95%; questions Q22 and Q24 missed). Retrieval recall is not answer accuracy.

Anything not measured is shown as `TBD` rather than estimated.

---

## What it does

- **Chat and Evidence pages** in Streamlit. The composer stays at the bottom and answers appear in chronological order.
- **Employee context.** A demo persona (grade and home city) is carried into follow-up questions. There is no login.
- **Exact local lookups** for hotel caps and meal per diems, answered from structured policy tables without a model call.
- **Retrieval.** Versioned Chroma index, local embeddings, and a cross-encoder reranker.
- **Verifier and refusal path.** A conservative check on citations and grounding, falling back to a refusal.
- **Optional semantic cache**, scoped by policy version, profile, and employee.
- **Cost ledger.** Provider-reported Groq token usage, priced in INR, with a ten-stage breakdown. The Evidence page refreshes from the ledger.
- **FastAPI backend** with SQLite sessions and ledger. Redis is optional.

## How a question is answered

```mermaid
flowchart LR
    U[Browser] --> S[Streamlit chat and Evidence]
    S --> A[FastAPI: /chat /shadow /session /ledger /health]
    A --> M[(SQLite: sessions and cost ledger)]
    A --> T0[Tier-0 policy-table lookup]
    A --> C[Cache: Redis or SQLite fallback]
    A --> R[Chroma retrieval]
    R --> K[Local reranker]
    K --> X[Context and router]
    X --> L[Groq-compatible LLM]
    L --> V[Citation and grounding verifier]
    V --> A
```

1. **Load the session** and the employee profile (grade, city, stored entities).
2. **Local shortcuts:** exact table lookups (Tier-0) and the optional semantic cache can answer without a model call.
3. **Retrieve** candidate policy chunks from Chroma, then **rerank** them locally.
4. **Assemble context** and route to the model.
5. **Generate** an answer with the LLM.
6. **Verify** citations and grounding. If the policy does not support the answer, the system **refuses**.
7. **Persist** the turn and write the cost rows to the ledger.

The ledger records ten stages: `embed_query`, `cache_lookup`, `rewrite`, `retrieve`, `rerank`, `context_compress`, `generate`, `verify`, `infra_alloc`, and `ingestion_alloc`. Local compute, infrastructure, and ingestion prices are still `TBD`, which is why full-cost totals are not reportable yet.

---

## Quick start

### 1. Install

Windows (PowerShell), from the repository root:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

macOS or Linux:

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip && python -m pip install -r requirements.txt
cp .env.example .env
```

### 2. Configure `.env`

| Variable | Purpose |
|---|---|
| `STAGES` | `fake` for an interface check with no provider, `real` for live calls |
| `PARCHIAI_PROVIDER` | `groq` |
| `GROQ_BASE_URL` | `https://api.groq.com/openai/v1` |
| `GROQ_API_KEY` | your key (never commit it) |
| `GROQ_MODEL` | `openai/gpt-oss-120b` |
| `ALLOW_PLACEHOLDER_PRICING` | set to `1` while local-compute and infra prices are `TBD` |
| `PARCHIAI_API_URL` | where the frontend finds the API (needed in deployment) |

While placeholder pricing is on, the app shows a **non-reportable** warning. Keep that warning visible and do not use test-fixture tariffs for product claims.

For a quick look at the interface with no provider, set `STAGES=fake`.

### 3. Build the index and run

```powershell
python scripts/build_index.py
mingw32-make run
```

On macOS or Linux use `make run`. If `make` is unavailable, run `python app/launch.py`.

- App: <http://localhost:8501>
- API health: <http://localhost:8000/health>

Index building uses local embedding dependencies and does not call Groq.

---

## Suggested demo

Set the profile to **L3 / Bengaluru**, then ask:

| # | Question | What to check |
|---|---|---|
| 1 | `What is the hotel cap for L3 in Bengaluru?` | A specific cap with a policy citation; may be answered locally |
| 2 | `What about meals?` | The follow-up resolves to L3 / Bengaluru from stored context |
| 3 | `Can I stay an extra hotel night over the weekend if it saves airfare?` | A conditional answer tied to the policy, with a citation |
| 4 | `What is the reimbursement rule for pet travel?` | A clean refusal, not an invented rule |

Then open **Evidence** to show recent provider-reported model calls, tokens, token charges, and latency. Greetings and exact table lookups may be handled locally, so they will not appear as Groq calls.

---

## Tests and evaluation

```powershell
mingw32-make test
python scripts/check_corpus.py
python scripts/validate_eval.py --version v1 --require-frozen
```

A live baseline-versus-optimized development comparison on the frozen v1 set. Real provider calls can incur charges:

```powershell
python scripts/run_eval.py --profile baseline_mid --llm live --judge none
python scripts/run_eval.py --profile optimized --llm live --judge none
```

The LLM judge is disabled in these commands. A full evaluation also needs an approved baseline frontier model, reportable prices, and a held-out test set.

Last recorded checks:

- Corpus validator: 13 policy files, 53 registry facts.
- Index build: 27 Chroma chunks and 76 structured policy lookup facts.
- Retrieval check: 38 of 40 expected sections in the top 3.
- Restartable live prototype gate: 9 of 9 checks passed.
- Automated suite: 162 tests passed at the time of the last README update.

For limitations and provenance see `docs/handoff/B_r4_home_groq.md`, `docs/status/B.md`, and the generated files in `out/`.

---

## Repository map

| Path | Contents |
|---|---|
| `app/` | Streamlit chat and Evidence pages, `launch.py` |
| `scripts/` | index build, corpus and eval validators, evaluation runner |
| `data/policies/` | the versioned fictional policy corpus |
| `docs/` | status and handoff notes |
| `out/` | generated evaluation outputs and reports |
| `Makefile`, `requirements.txt`, `.env.example` | build, dependencies, config template |

---

## Security and privacy

- There is no authentication. The employee profile is a demo persona.
- Use fictional data only. The policy corpus is invented and no real employee data is involved.
- Keep API keys in `.env` locally and in the host’s secret settings in deployment. Never commit them or paste them into issues, slides, or chat.
- Set a provider spend limit before sharing a public URL.

## Deployment

There is no deployment manifest in this repository yet. For the current Streamlit, FastAPI, and local Chroma/SQLite design, use a **paid Render deployment with a persistent disk**: a public Streamlit service and a private API service. Put the Chroma and database paths under the disk mount, and point `PARCHIAI_API_URL` at the API’s internal service address.

Render’s free tier has ephemeral storage and cannot attach a persistent disk, so sessions, the ledger, and the index would not reliably survive restarts or sleep. Vercel Python functions also use temporary filesystem storage, so local SQLite is unsuitable there without a storage redesign. Check each provider’s current terms before choosing.

---

## Next steps

1. Configure a genuinely cheaper `small` model so routing can show real savings, and keep the stronger model as `large`.
2. Price local compute, hosting, and ingestion so a full cost comparison becomes reportable.
3. Find why answer scores are low when retrieval recall is 95%: classify failures into retrieval, generation, verifier, and scoring strictness, then fix the biggest category.
4. Add a held-out test split, run it once, and report accuracy with confidence intervals.
5. Fix the two retrieval misses (Q22, Q24).

## License

No license has been added yet.
