# NovaCloud AI — Q3 Architecture & SLA Notes

## Inference Stack
NovaCloud AI runs its core `inference-api` across three regions: `us-east`, `eu-west`, and `ap-south`.
All production services must meet our Tier-1 SLA targets:
- **p99 latency**: strictly under **120 ms**
- **Availability**: 99.95% monthly uptime

## Agentic RAG Migration
In Q3, the platform team began migrating single-pass RAG pipelines to LangGraph-based agentic workflows.
Key architectural decisions:
1. Use ChromaDB for internal engineering docs and postmortems.
2. Route structured cost and latency metrics to the SQLite `deployments` table.
3. Enforce a hard per-query cost cap of $0.05 and a maximum of 8 graph steps.
