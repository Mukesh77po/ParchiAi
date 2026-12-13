# ParchiAi

**Policy-grounded reimbursement Q&A with conversation memory, citations, and a
per-stage cost ledger.** Built for the CodeRed ’26 / Galent PS 01 prototype.

ParchiAi answers employee reimbursement questions from the versioned policy
corpus in `data/policies/`. The demo persona uses a grade and home city rather
than authentication. Answers cite policy sections; unsupported questions are
refused. Follow-up context is stored in SQLite and survives an API restart.

> **Evidence status:** the current v1 development run is not a final product
> result. Its deterministic answer score was 30% optimized versus 15% for
> `baseline_mid`, below the 90% target. Groq-token charges were 35.2% lower in
> that run, but local compute, hosting, and ingestion are not priced. Do not
> describe this as a full-product cost saving or as the Round 1 projected 86%.

## Prototype features

- Streamlit chat and Evidence pages; the conversation composer stays at the
  bottom while questions and answers appear in chronological order.
- Employee grade/city context carried into follow-up questions.
- Local structured lookups for exact hotel caps and meal per diems.
- Versioned Chroma retrieval, local embeddings, cross-encoder reranking, and a
  conservative verifier/refusal path.
- Optional semantic cache with policy/profile/employee scope.
- FastAPI backend, SQLite session memory and cost ledger; Redis is optional.
- Provider-reported Groq token usage and token-only INR cost. The Evidence
  charts refresh from the ledger; they do not represent full infrastructure
  cost.

## Architecture

```text
Browser
  └─ Streamlit chat / Evidence
       └─ FastAPI (/chat, /shadow, /session, /ledger, /health)
            ├─ SQLite: persisted sessions and ten-stage cost ledger
            ├─ Cache: Redis when configured, SQLite fallback
            ├─ Tier-0 policy-table lookup
            └─ Chroma retrieval → local reranker → context/router
                 → Groq-compatible LLM → citation/grounding verifier
```

The current configured `small` and `large` model aliases both use
`openai/gpt-oss-120b`. Routing can skip model calls for exact local lookups, but
the current configuration does **not** demonstrate savings from a distinct,
cheaper small model.

## Local setup

### 1. Install

From the repository root:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

### 2. Configure the runtime

For a no-provider interface check, set `STAGES=fake` in local `.env`.
For Groq-backed requests, configure these values in `.env`:

```dotenv
PARCHIAI_PROVIDER=groq
GROQ_BASE_URL=https://api.groq.com/openai/v1
GROQ_API_KEY=your_rotated_key
GROQ_MODEL=openai/gpt-oss-120b
STAGES=real
ALLOW_PLACEHOLDER_PRICING=1
```

Never commit `.env` or paste API keys into GitHub, the PPT, or chat. Because
local-compute and infrastructure prices are still TBD, the placeholder-pricing
override is required for the prototype and the app must continue to show its
non-reportable warning. Do not use test-fixture tariffs for product claims.

### 3. Build the policy index and start the app

```powershell
python scripts/build_index.py
mingw32-make run
```

If `mingw32-make` is unavailable, run `python app/launch.py`. Open
`http://localhost:8501`; the API health endpoint is `http://localhost:8000/health`.
Index building uses local embedding dependencies; it does not require a Groq
call.

## Suggested demo

Set the employee profile to **L3 / Bengaluru**, then ask:

1. `What is the hotel cap for L3 in Bengaluru?`
2. `What about meals?`
3. `Can I stay an extra hotel night over the weekend if it saves airfare?`
4. `What is the reimbursement rule for pet travel?`

Verify the citations and refusal in the conversation. Open **Evidence** to show
recent provider-reported model calls, tokens, token charges, and latency. Simple
greetings and exact policy-table lookups may be handled locally and therefore
may not appear as Groq calls.

## Tests and evidence

Run the automated suite and source/evaluation validators:

```powershell
mingw32-make test
python scripts/check_corpus.py
python scripts/validate_eval.py --version v1 --require-frozen
```

For a live baseline/optimized development comparison, use the frozen v1 set and
remember that real provider calls can incur charges:

```powershell
python scripts/run_eval.py --profile baseline_mid --llm live --judge none
python scripts/run_eval.py --profile optimized --llm live --judge none
```

The separate LLM judge is disabled in these commands. v1 is a development set,
not a held-out final test. A full evaluation must also use an approved baseline
frontier model and reportable prices. Current local/infra/ingestion allocations
are TBD, so full product-cost totals and savings remain non-reportable.

Current checked evidence:

- Corpus validator: 13 policy files, 53 registry facts.
- Index build: 27 Chroma chunks and 76 structured policy lookup facts.
- Retrieval check: 38/40 expected sections in the top 3 (95%); Q22 and Q24
  missed. Retrieval recall is not answer accuracy.
- Live v1 development run: 15% deterministic correctness for `baseline_mid`,
  30% for `optimized`; both are below target.
- Groq-token charges over those 40 development scenarios: ₹0.769376 for
  `baseline_mid`, ₹0.498862 for `optimized` (35.2% lower). This is token cost
  only, not a five-turn or full-product cost comparison.
- Restartable live prototype gate: 9/9 checks passed. Automated suite: 162
  tests passed at the time of this README update.

See `docs/handoff/B_r4_home_groq.md`, `docs/status/B.md`, and generated files in
`out/` for limitations and detailed provenance. Missing or unreportable
measurements must remain `TBD`.

## Deployment status

There is no deployment manifest in this repository yet. For the current
Streamlit + FastAPI + local Chroma/SQLite design, use a **paid Render deployment
with a persistent disk**: a public Streamlit service and a private API service.
Set the API's Chroma/database paths under the disk mount, and configure the
frontend's `PARCHIAI_API_URL` to the API's internal service address.

Render Free has ephemeral storage and cannot attach a persistent disk, so it
cannot guarantee session/ledger/index survival across restarts or sleep. Vercel
Python Functions also use temporary, non-persistent filesystem storage, so
local SQLite is not suitable there without a storage redesign. The app has no
login; use fictional demo data only, keep the API key in the hosting provider's
secret settings, and set a provider spend limit before sharing a public URL.
