# Supply Chain AI — Agentic Inventory & Procurement Control Tower

An end-to-end Agentic AI supply-chain platform that forecasts retail demand uncertainty, detects stockout/overstock/supplier risks with numeric evidence, and drafts policy-grounded procurement actions for human approval.

- **Live Control Tower:** https://supply-chain-ai-zu09.onrender.com/
- **Swagger API Docs:** https://supply-chain-ai-zu09.onrender.com/docs

## Architecture

```text
Walmart M5 Demand (CA_1, CA_2, 201 SKUs, 730 days) + Seeded ERP Sim (SEED=42)
        │
        ▼
Neon PostgreSQL (+ pgvector) ◄──► Upstash Redis Cache (with memory fallback)
        │
        ├──► Global XGBoost Quantiles (P10 / P50 / P90) + SHAP
        ├──► Deterministic Risk Engine (STOCKOUT, OVERSTOCK, SUPPLIER_RISK, OVER_ORDER)
        └──► LangGraph Agent + RAG (pgvector search_docs) + Guardrails ──► PENDING_APPROVAL Queue
        │
        ▼
FastAPI REST API + 7-Tab Bootstrap/Chart.js Control Tower & AI Copilot (Render)
```

## AI Safety & Guardrails
- **Human-in-the-Loop:** AI drafts only (`PENDING_APPROVAL`); nothing is ordered automatically.
- **Read-Only Data Access:** Agent tools only `SELECT` operational data; `scripts/setup_db_roles.py` provisions an `agent_reader` Postgres role blocking `UPDATE` on `inventory_snapshots`.
- **Output & Injection Defense:** Pydantic schema validation, max order cap (`<= 500`), numeric evidence grounding, prompt-injection stripping, `MOCK_LLM` CI mode, and deterministic template fallback.

## Quickstart (Local)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt -r requirements-dev.txt
cp .env.example .env.dev
ruff check .
pytest -q
uvicorn app.main:app --reload
```

## Documentation & Limits
- [Dataset Documentation](docs/dataset.md) — Demand & prices come from real Walmart M5 data; inventory snapshots, suppliers, purchase orders, and 5% anomalies are simulated (`SEED=42`).