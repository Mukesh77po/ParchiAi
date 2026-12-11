# ParchiAi write-up

This write-up is generated from `out/` evaluation and report artifacts. No result is hand-entered.

## Technique → mechanism → measured impact → accuracy cost

- **Semantic cache:** scoped by policy version, profile, grade, city tier, and intent; reuses only self-contained answers. Measured marginal ₹ impact: TBD. Accuracy cost: shown by the cache curve only when a reportable frozen run exists; otherwise TBD.
- **Rewrite and memory:** rule-based entity carry-over plus bounded standalone-query rewrite. Five-turn cost: TBD; accuracy cost: accuracy TBD pending frozen live/replay evaluation.
- **Reranking and compression:** select and bound evidence before generation. Marginal ablation evidence:
- no_cache | TBD | TBD
- no_rerank | TBD | TBD
- no_router | TBD | TBD
- no_compression | TBD | TBD
- full_history | TBD | TBD

Current cost status: pricing TBD; no product cost claims. Baseline model rationale: TBD.
