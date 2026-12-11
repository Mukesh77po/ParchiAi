# ParchiAi cost and quality report

> **PLACEHOLDER PRICING — NOT REPORTABLE.** Pricing is incomplete; product costs are TBD.

## Executive summary

| Profile | Model | Measured five-turn cost | Accuracy |
|---|---|---:|---:|
| baseline_mid | TBD | TBD | TBD |
| baseline_frontier | TBD | TBD | TBD |
| optimized | TBD | TBD | TBD |

- **Five-turn optimized conversation:** TBD
- **Saving vs baseline_mid:** TBD
- **Optimized cost per 10,000 five-turn conversations:** TBD
- **Groundedness:** TBD
- **Correct refusals (out-of-policy items):** TBD
- **Correct clarifications:** TBD
- **Cache hit rate (paraphrase pairs only):** TBD
- **Small-model handle rate:** TBD
- **Estimated-token share:** TBD (no frozen live/replay run)

Mean per-evaluation-question cost is not a measured five-turn conversation cost. The five-turn value remains TBD unless a reportable `out/ledger.sqlite` contains a conversation with exactly five turns for that profile.

### Mean cost per evaluated question (not the five-turn KPI)

| Profile | Mean evaluated-question cost |
|---|---:|
| baseline_mid | TBD |
| baseline_frontier | TBD |
| optimized | TBD |

## Stage costs (optimized)

| Stage | Mean cost | Why it is present |
|---|---:|---|
| embed_query | TBD | Computes a query vector for retrieval and semantic matching. |
| cache_lookup | TBD | Checks for a safe, same-scope reusable fact answer. |
| rewrite | TBD | Makes elliptical follow-ups explicit using stored entity slots. |
| retrieve | TBD | Finds policy passages for the answer. |
| rerank | TBD | Moves the most relevant retrieved passages to the top. |
| context_compress | TBD | Builds bounded context and periodically refreshes memory. |
| generate | TBD | Produces the policy-grounded response. |
| verify | TBD | Checks factual claims and citations against the evidence. |
| infra_alloc | TBD | Allocates measured host cost to this conversation. |
| ingestion_alloc | TBD | Amortizes policy-ingestion cost across assumed corpus use. |

## Ablation waterfall

| Ablation | Marginal saving vs optimized | Accuracy delta |
|---|---:|---:|
| no_cache | TBD | TBD |
| no_rerank | TBD | TBD |
| no_router | TBD | TBD |
| no_compression | TBD | TBD |
| full_history | TBD | TBD |

## Accuracy by question type (optimized)

| Type | Accuracy |
|---|---:|
| single_turn | TBD |
| multi_turn | TBD |
| clarification | TBD |
| out_of_policy | TBD |
| paraphrase | TBD |
| exception | TBD |

## Semantic cache curve

TBD — no cache curve output.

The cache statistic is measured only on questions labelled `paraphrase`, not estimated general production traffic.

## Infrastructure, scale, and allocation assumptions

- Ingestion/host allocation inputs: TBD — `out/infra_measured.json` is absent.
- Scale projection: MODELLED — label=MODELLED, generated_at=2026-12-11T16:13:11.131535+00:00, reportable=False, status=MODELLED — INPUTS TBD/NOT REPORTABLE, assumptions={'conversations_per_employee_per_month': 20.0, 'host_utilization': 0.7, 'hours_per_month': 730.0, 'monthly_capacity_formula': 'measured_queries_per_hour * hours_per_month * utilization', 'hosts_formula': 'ceil(monthly_conversations / monthly_capacity_per_host), minimum 1', 'product_cost_excludes_stage': 'infra_alloc (host infrastructure is added as stepped hosts)', 'ingestion_alloc_included': True, 'throughput_source': 'C:\\Users\\Admin\\OneDrive\\Desktop\\ParchiAi\\out\\infra_measured.json', 'ledger_source': 'C:\\Users\\Admin\\OneDrive\\Desktop\\ParchiAi\\out\\ledger.sqlite', 'pricing_source': 'C:\\Users\\Admin\\OneDrive\\Desktop\\ParchiAi\\config\\pricing.yaml', 'baseline_model': 'TBD'}, scenarios={'baseline': {'source_profile': 'TBD', 'measured_product_cost_per_conversation': 'TBD', 'measured_queries_per_hour': 'TBD', 'volumes': [{'monthly_conversations': 1000, 'employees_at_assumption': 50, 'queries_per_hour_per_host': 'TBD', 'monthly_capacity_per_host': 'TBD', 'hosts_needed': 'TBD', 'infrastructure_cost_usd': 'TBD', 'product_cost_usd': 'TBD', 'monthly_cost_usd': 'TBD', 'monthly_cost_inr': 'TBD', 'cost_per_conversation_usd': 'TBD', 'cost_per_conversation_inr': 'TBD'}, {'monthly_conversations': 10000, 'employees_at_assumption': 500, 'queries_per_hour_per_host': 'TBD', 'monthly_capacity_per_host': 'TBD', 'hosts_needed': 'TBD', 'infrastructure_cost_usd': 'TBD', 'product_cost_usd': 'TBD', 'monthly_cost_usd': 'TBD', 'monthly_cost_inr': 'TBD', 'cost_per_conversation_usd': 'TBD', 'cost_per_conversation_inr': 'TBD'}, {'monthly_conversations': 100000, 'employees_at_assumption': 5000, 'queries_per_hour_per_host': 'TBD', 'monthly_capacity_per_host': 'TBD', 'hosts_needed': 'TBD', 'infrastructure_cost_usd': 'TBD', 'product_cost_usd': 'TBD', 'monthly_cost_usd': 'TBD', 'monthly_cost_inr': 'TBD', 'cost_per_conversation_usd': 'TBD', 'cost_per_conversation_inr': 'TBD'}]}, 'optimized': {'source_profile': 'optimized', 'measured_product_cost_per_conversation': {'cost_usd': 0.0001244, 'cost_inr': 0.009952}, 'measured_queries_per_hour': 'TBD', 'volumes': [{'monthly_conversations': 1000, 'employees_at_assumption': 50, 'queries_per_hour_per_host': 'TBD', 'monthly_capacity_per_host': 'TBD', 'hosts_needed': 'TBD', 'infrastructure_cost_usd': 'TBD', 'product_cost_usd': 'TBD', 'monthly_cost_usd': 'TBD', 'monthly_cost_inr': 'TBD', 'cost_per_conversation_usd': 'TBD', 'cost_per_conversation_inr': 'TBD'}, {'monthly_conversations': 10000, 'employees_at_assumption': 500, 'queries_per_hour_per_host': 'TBD', 'monthly_capacity_per_host': 'TBD', 'hosts_needed': 'TBD', 'infrastructure_cost_usd': 'TBD', 'product_cost_usd': 'TBD', 'monthly_cost_usd': 'TBD', 'monthly_cost_inr': 'TBD', 'cost_per_conversation_usd': 'TBD', 'cost_per_conversation_inr': 'TBD'}, {'monthly_conversations': 100000, 'employees_at_assumption': 5000, 'queries_per_hour_per_host': 'TBD', 'monthly_capacity_per_host': 'TBD', 'hosts_needed': 'TBD', 'infrastructure_cost_usd': 'TBD', 'product_cost_usd': 'TBD', 'monthly_cost_usd': 'TBD', 'monthly_cost_inr': 'TBD', 'cost_per_conversation_usd': 'TBD', 'cost_per_conversation_inr': 'TBD'}]}}
- Cost allocation: host hourly rate ÷ measured queries/hour; ingestion total ÷ assumed corpus lifetime; report only when both configured inputs are available.

## Model and evaluation provenance

- Baseline mid model: TBD
- Baseline frontier model: TBD
- Human-recorded baseline model rationale: TBD
- Eval frozen: True
- Accuracy is shown only for live/replay runs on the frozen set; FakeLLM runs remain test-only.
- Judge costs are kept separately in `out/judge_cost.json` and are never added to product ledger totals.

## Limitations

- Pricing, FX, and infrastructure inputs still TBD where configuration is incomplete.
- Retrieval and model quality are environment-dependent; do not transfer hash-embedding or FakeLLM measurements to live-model claims.
- Not counted unless present in the ledger: TBD (no frozen live/replay run) of recorded model tokens were estimated.
- At 10× volume, local compute/host throughput and cache hit rate must be remeasured; scale output is labelled MODELLED, not measured.
