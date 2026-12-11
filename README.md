# ParchiAi

## Setup (8 lines)
1. Install Python dependencies: `python -m pip install -r requirements.txt`
2. Copy `.env.example` to `.env` and configure the OpenAI-compatible provider.
3. Review `config/pricing.yaml`; prices marked `TBD` are not reportable.
4. For local placeholder-only development, set `ALLOW_PLACEHOLDER_PRICING=1`.
5. Build the local policy index: `python scripts/build_index.py`
6. Start the API and Streamlit UI: `make run`
7. Open the Streamlit URL printed by the launcher.
8. Run `make reproduce` to replay available recordings and regenerate evidence.

## Architecture

```text
Employee browser
    │
    ├── Streamlit chat / Evidence
    │          │ HTTP
    └──────────▼
       FastAPI (/chat, /shadow, /session, /ledger, /health)
          ├── SQLite sessions + ten-stage ledger
          ├── scoped Redis cache (SQLite/cosine fallback)
          └── retrieval → rerank → context → route → llm.py → verify
                         ▲
              persisted local Chroma
```

`PROFILE=baseline|optimized` selects the stack. Evaluation, cost, and evidence
claims are generated from `out/` files; missing prices or runs remain `TBD`.
The `tests/b_pricing_fixture.yaml` rates are test-only and must never be used
for product reports.
