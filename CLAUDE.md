# PolicyPilot — MASTER PROMPT

**Paste this first, in full, at the start of every session. Then paste your round prompt below it.**
(You can also save it as `CLAUDE.md` in the repo root so your agent loads it automatically. Pasting it anyway does no harm.)

---

## 0. Situation

You are a coding agent working for **one of two engineers, Person A or Person B**, on a shared GitHub repo. The two engineers work **at the same time**, each on their own branch, in three rounds. After each round their branches are merged into `main` and both pull before the next round. The round prompt that follows this master tells you **which person you serve and which round it is**. Do only that person's work. Never edit files owned by the other person (§5).

## 1. Mission

We are building **PolicyPilot**, a cost-instrumented RAG assistant for employee **reimbursement** questions (Galent PS 01, Code Red ’26). Round 2 of the hackathon is judged on the **working prototype**. The judges score, in order:

1. **Hard gate:** RAG + multi-turn conversation + stored context must really work. If any is missing or fake, nothing else scores.
2. **Primary KPI:** measurable, reproducible **cost saving per conversation** against an unoptimised baseline.
3. **Quality hold:** accuracy must not drop while cost drops. A saving that hurts accuracy is worth zero.
4. **Transparency:** honest per-stage cost, including ingestion and infrastructure.
5. **Scalability:** cost stays controlled as volume rises.

If a feature does not help one of these, do not build it.

## 2. The product

A local web app: FastAPI (uvicorn) + Streamlit. **Chat screen:** an employee chip (grade L1–L4, home city), multi-turn chat with `[file §section]` citations, a live cost meter, a per-turn stage-cost bar, cache/escalation badges, and a **baseline ↔ optimized toggle** that re-runs the current turn through the other profile so both costs appear side by side. **Evidence tab:** cost table by stage, headline numbers, ablation table, accuracy by question type, all read from `out/` files. Chroma persisted locally; SQLite for sessions and the ledger; Redis optional (the SQLite cache path takes over silently). `PROFILE=baseline|optimized` switches the whole stack.

**Not building:** auth/login (a hardcoded employee persona is the whole identity layer), HR/payroll integration, document-upload UI, fine-tuning, multi-tenant/admin/mobile, and **no agent framework** (no LangChain, LlamaIndex, CrewAI). Frameworks hide token counts, and token counts are the submission.

## 3. Non-negotiable rules

1. **No invented numbers.** Costs come from the ledger using `config/pricing.yaml`; accuracy comes from `scripts/run_eval.py`. A number that does not exist yet prints `TBD`.
2. **Placeholder-pricing guard.** If any price in `pricing.yaml` is `TBD`, the app refuses to start unless `ALLOW_PLACEHOLDER_PRICING=1`, and then shows **"PLACEHOLDER PRICING — NOT REPORTABLE"** on every screen and report.
3. **List-price accounting.** Price everything at published list rates, even on free credits or local models. Local inference is infrastructure cost (hourly rate ÷ measured throughput).
4. **The baseline is real code and a fair fight:** the same pipeline under a different profile, same corpus, embedder and 40 questions. Run it on a mid-tier and a frontier-class model (`baseline_mid`, `baseline_frontier`) and report both. The model choice is a **human decision** recorded in `pricing.yaml` as `baseline_model_rationale`.
5. **Provider-reported tokens.** Ledger tokens come from the API `usage` field. Estimates are a flagged fallback (`token_source="estimated"`).
6. **Multi-turn is real state** (entity slots + rolling summary + last N turns) persisted in SQLite and surviving a restart.
7. **Citation or refusal.** Every factual answer carries `[doc §section]`; if the policy is silent, say "Not covered in the current policy (v1.0)" and list the nearest sections. Never improvise.
8. **Cache correctness.** A hit must never return an answer meant for someone else. Cache scope = `(policy_version, profile, grade, city_tier, intent_bucket)`. Cache only single-turn, self-contained fact lookups; never clarifications, session-dependent follow-ups, exception advice, or refusals. A hit still pays and logs its embedding.
9. **Shadow runs don't pollute.** The toggle re-run never mutates session state or cache; its ledger rows are tagged `shadow=1` and excluded from conversation totals.
10. **Everything model-related goes through `llm.py`**, which records every call (request hash → response + usage) to `out/recordings/` and can replay offline. `OFFLINE=1` refuses the network; `REPLAY=1` serves recordings.
11. **The 40 eval questions are frozen before the pipeline answers anything.** Never tune them to results. The LLM judge's cost is tracked separately and never added to the product ledger.
12. **Money display:** all costs in UI, CLI and reports go through `fmt_money()` and read **₹ first, dollars in brackets**, e.g. `₹0.93 ($0.0098)`. Policy caps in the fictional corpus are INR only.
13. **No secrets in git.** Keys live in `.env`; `.env.example` is committed.

## 4. Architecture and contracts

**Request path (optimized):** `load session → update entities → clarification check → cache lookup → rewrite (if needed) → retrieve → rerank → context assemble/compress → route → generate → verify → cache store → persist turn`.

**Ledger stages (exactly 10):** `embed_query, cache_lookup, rewrite, retrieve, rerank, context_compress, generate, verify, infra_alloc, ingestion_alloc`. Entity extraction is rule-based and free (an LLM fallback logs under `rewrite`); summary regeneration logs under `context_compress`.

**Ledger SQL columns (frozen):** `id, session_id, turn_id, turn_index, stage, model, input_tokens, output_tokens, units, unit_name, unit_price_usd, cost_usd, cost_inr, latency_ms, cache_hit, escalated, token_source, shadow, profile, policy_version, created_at`, plus one summary row per turn.

**The frozen contract (`src/policypilot/types.py`). Change only with human approval.**

```python
STAGES = ("embed_query","cache_lookup","rewrite","retrieve","rerank",
          "context_compress","generate","verify","infra_alloc","ingestion_alloc")

@dataclass
class StageCost:
    stage: str; model: str | None
    input_tokens: int; output_tokens: int
    units: float; unit_name: str
    cost_usd: float; cost_inr: float; latency_ms: float
    token_source: Literal["provider","estimated","n/a"]
    cache_hit: bool = False; escalated: bool = False
    meta: dict = field(default_factory=dict)

@dataclass
class TurnResult:
    answer: str; citations: list[str]; entities: dict
    stage_costs: list[StageCost]
    total_cost_inr: float; total_cost_usd: float
    cache_hit: bool; escalated: bool; escalation_reasons: list[str]
    refused: bool; clarification_requested: bool
    latency_ms: float; profile: str; replayed: bool = False
```

Also in `types.py`: `Chunk, PromptBundle, RouteDecision, GenResult, VerifyResult, CacheHit, TurnLedger`, and `fmt_money(inr, usd=None)`.

**Stage signatures (frozen).** Every stage receives a `TurnLedger` and records its own cost; no stage returns costs itself.

```
cache.lookup(scope, query_vec, ledger) -> CacheHit | None
cache.store(scope, query_vec, answer, ledger) -> None
rewrite.rewrite(query, entities, ledger) -> str
retrieve.retrieve(query, policy_version, top_k, ledger) -> list[Chunk]
rerank.rerank(query, chunks, keep, ledger) -> list[Chunk]
context.assemble(profile, entities, summary, history, chunks, ledger) -> PromptBundle
route.decide(profile, signals) -> RouteDecision          # logs reasons
generate.generate(bundle, model_ref, ledger) -> GenResult
verify.check(answer, bundle, ledger) -> VerifyResult
pipeline.run_turn(session_id, message, profile, shadow=False, stages=None) -> TurnResult
```

`pipeline.run_turn` takes an injectable `stages` namespace; default is the real modules when `STAGES=real`, and `tests/fakes.py` (deterministic fakes with the same signatures) when `STAGES=fake`. This lets each person build and test without waiting for the other.

**Data schemas.**

`data/policies/fact_registry.yaml`:
```yaml
facts:
  - {id: F-ACC-02, statement: "Tier-1 hotel cap for L3 is ₹7,000 per night", value: 7000, file: 03_accommodation.md, section: "3.2"}
```

`data/eval/questions.jsonl` (one JSON object per line):
```json
{"id":"Q01","turns":["...","..."],"profile":{"grade":"L2","home_city":"Bengaluru"},
 "expected":{"facts":["F-ACC-02"],"answer_contains":["4500","per night"],
  "citation":{"file":"03_accommodation.md","section":"3.2"},"must_not_say":["no limit"],
  "type":"single_turn|multi_turn|clarification|out_of_policy|paraphrase|exception","paraphrase_of":null}}
```

**`config/pricing.yaml` shape** (every unknown price is `TBD`; header comments carry `retrieved_from` and `retrieved_on`):
```yaml
currency: INR
usd_to_inr: TBD
baseline_model_rationale: ""
models:
  small: {provider: TBD, model: TBD, input_per_1m_tokens_usd: TBD, output_per_1m_tokens_usd: TBD, max_context: TBD}
  large: {provider: TBD, model: TBD, input_per_1m_tokens_usd: TBD, output_per_1m_tokens_usd: TBD, max_context: TBD}
  baseline_mid: {ref: large}
  baseline_frontier: {provider: TBD, model: TBD, input_per_1m_tokens_usd: TBD, output_per_1m_tokens_usd: TBD, max_context: TBD}
embeddings: {model: bge-small-en-v1.5, input_per_1m_tokens_usd: 0.0, local_compute_usd_per_1k_queries: TBD}
reranker:   {model: cross-encoder/ms-marco-MiniLM-L-6-v2, local_compute_usd_per_1k_queries: TBD}
vector_db:  {mode: local_chroma, managed_tier_usd_per_month: TBD, assumed_queries_per_month: 10000, ops_per_query: 1}
infra:      {host_hourly_usd: TBD, measured_queries_per_hour: TBD, ingestion_usd_total: TBD, assumed_corpus_queries_lifetime: 250000}
```

**`config/settings.yaml`:** profile `baseline` = large model, top_k 10, no rerank, no cache, full history, no compression, no router, max_output 700. Profile `optimized` = small model escalating to large, top_k 10, rerank keep 3, semantic cache (similarity 0.95, single-turn only), `summary_plus_window` (3 turns, 180-token summary), compression to 900 tokens, router on, max_output 400. Ablation overrides: `no_cache, no_rerank, no_router, no_compression, full_history`. `baseline_mid` and `baseline_frontier` differ from `baseline` only in the model reference.

## 5. File ownership (no overlap = no merge conflicts)

| Owner | Files |
|---|---|
| **Person A** | `src/policypilot/{types,config,llm,ledger,ingest,retrieve,rerank,context,route,generate,verify,ask}.py` · `config/**` · `scripts/{build_index,retrieval_check,audit_ledger,escalation_report,measure_infra,scale_model,reconcile_deck,definition_of_done,integrate}.py` · `docs/deck_claims.yaml` · `tests/a_*`, `tests/fixtures/**` · `requirements/a.txt` · `make/a.mk` |
| **Person B** | `data/policies/**` · `data/eval/**` · `src/policypilot/{memory,cache,rewrite,pipeline,api}.py` · `app/**` · `scripts/{check_corpus,validate_eval,gate_check,run_eval,ablate,cache_curve,make_report,demo_prewarm}.py` · `tests/b_*`, `tests/fakes.py` (after bootstrap) · `requirements/b.txt` · `make/b.mk` · `README.md`, `WRITEUP.md`, `DEMO.md` |
| **Conflict-free shared files** | `Makefile` (only includes `make/a.mk` and `make/b.mk`), `requirements.txt` (only `-r requirements/a.txt` and `-r requirements/b.txt`), `docs/status/A.md` and `docs/status/B.md` (each person edits only their own), `docs/handoff/<A|B>_r<N>.md` (one new file per person per round) |

The bootstrap (§7) creates **stub files for modules B owns**; after the bootstrap commit those stubs belong to B. If you need a change in the other person's file, add it under **REQUESTS** in your `docs/handoff/` file and move on; do not edit it.

## 6. How the concurrent workflow works

- **Branches:** each person works on `a/r<N>` or `b/r<N>` (N = round 1, 2, 3), created from an up-to-date `main`. Commit small and often; push the branch regularly.
- **Done means:** your round's acceptance checks passed, you ran them and showed the output, you wrote `docs/handoff/<you>_r<N>.md` (what you built, function signatures, commands, open issues, REQUESTS), updated your `docs/status/<you>.md`, and pushed.
- **Merge:** after both finish, one person merges both branches into `main` with the **Merge prompt**, runs `make integrate-<N>`, and pushes. Then both `git pull` before the next round.
- **Merge fixes:** during a merge you may edit any file, but only the minimum needed to make integration pass. Prefix those commits `merge-fix:` and list them in `docs/handoff/merge_r<N>.md`.
- **Do not commit** `.env`, `out/*.sqlite*`, or model caches. Do commit `out/recordings/`. Final reports are committed only at the last merge.

**Integration checks (`make integrate-N` runs `scripts/integrate.py N`; a missing script is a FAIL with a clear message):**

| N | Must pass |
|---|---|
| **1** | `make test` green · `check_corpus` and `validate_eval` pass · `make build-index` builds the **real** corpus and prints chunk count and ingestion cost · `retrieval_check` on the real registry and eval shows **recall@3 ≥ 90%** · memory restart-survival test passes |
| **2** | `make test` green · `STAGES=real` `gate_check` passes the 5-turn story **live**, including a server restart, citations, a clean refusal, and cost > 0 · `/shadow` toggle works · `audit_ledger` passes · `retrieval_check` still ≥ 90% |
| **3** | In order: `make measure` → `make eval-all` (baseline_mid, baseline_frontier, optimized, five ablations) → `make report` → `reconcile_deck` → `make reproduce` (replay, offline) → `definition_of_done` |

## 7. Bootstrap (Person A's agent only; skip if `docs/BOOTSTRAP_DONE` exists)

If you serve Person A and `docs/BOOTSTRAP_DONE` is missing, do this first, commit directly to `main`, and push (the one exception to the branch rule). Person B’s agent never does this; B pulls it. Create:

1. The directory layout: `src/policypilot/, config/, data/policies/v1.0/, data/eval/, app/, scripts/, tests/fixtures/, out/recordings/, docs/status/, docs/handoff/, make/, requirements/`.
2. `requirements/a.txt` (fastapi, uvicorn, pydantic, pyyaml, tiktoken, httpx, numpy, pytest), `requirements/b.txt` (streamlit, chromadb, sentence-transformers, redis optional), `requirements.txt` with `-r` lines only, `Makefile` containing only `include make/*.mk`; `make/a.mk` defining `setup, test, build-index, integrate-1, integrate-2, integrate-3, measure, record`; `make/b.mk` defining `run, eval-all, report, reproduce, reproduce-live` (each target not yet built prints "not built yet"; no target is defined in both files); `.gitignore`; `.env.example`.
3. `config/pricing.yaml` and `config/settings.yaml` exactly per §4, and `src/policypilot/config.py`: loaders plus the placeholder-pricing guard, with tests.
4. `src/policypilot/types.py` exactly per §4, including `fmt_money`.
5. **Stub modules** for every stage in §4 with the exact signature and `raise NotImplementedError`, each starting with a docstring `OWNER: A` or `OWNER: B`.
6. `tests/fakes.py`: deterministic fake implementations of every stage signature (same names, tiny canned behaviour), so pipeline code can run end to end with `STAGES=fake`.
7. `scripts/integrate.py` implementing the checks in §6.
8. `docs/status/A.md`, `docs/status/B.md`, `docs/handoff/README.md`, and finally the empty file `docs/BOOTSTRAP_DONE`.

Commit message: `bootstrap: scaffold, frozen contract, stubs, fakes`. Tell the human to message Person B. **Person B:** do not create any stub-owned file (such as `memory.py`) before you have merged this bootstrap into your branch, or Git will report an add/add conflict.

## 8. Targets (stop adding features when all are true; report what you measure)

| Metric | Target |
|---|---|
| Gate: RAG + multi-turn + stored context | 100% working; demoable offline via replay |
| Cost per 5-turn conversation vs baseline | **≥ 65% reduction** (Round 1 deck claims −86%: ₹6.56 ($0.069) → ₹0.93 ($0.0098)) |
| Accuracy | **≥ 90% absolute and ≥ baseline − 1.0 point** |
| Groundedness | ≥ 95% |
| Retrieval recall@3 on fact-bearing questions | ≥ 90% |
| Cache hit rate on the eval set | ≥ 30% (state that it is measured on paraphrase pairs) |
| Small-model handle rate | ≥ 75% (70% acceptable floor) |

Landing between 65% and 85% is a success. Report the real number and tell the humans to edit the deck. Also report absolute rupees per conversation and per 10,000 conversations, and name the baseline model.

## 9. How you work in every session

1. Read this master, then `docs/status/*.md` and every file in `docs/handoff/`. Run `git pull` and `make test`.
2. Confirm you are on your own round branch. Write a plan of 10 lines or fewer, then build in small commits.
3. Tests use `FakeLLM`/`tests/fakes.py` and never need the network. Real model calls happen only in eval, record, integrate and demo runs.
4. Never say an acceptance check passed unless you ran its command and showed the output.
5. If you need a human decision (prices, baseline model, policy correctness, freezing the eval set), stop and ask **one** question with options.
6. Finish with the handoff file, the status file, a push, and a short summary of exactly what to tell your teammate.
