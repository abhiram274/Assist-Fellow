# Incident Postmortem — INC-204 (October eu-west Outage)

## Summary
On October 14, `inference-api` in `eu-west` experienced a 4.5-hour degradation with p99 latency spiking above 420 ms.

## Root Cause
An unindexed vector-store batch job saturated memory on the shared `eu-west` node, causing OOM restarts and cascading retries from the RAG gateway.

## Action Items
1. Move vector ingestion to an isolated worker queue.
2. Enforce retry caps (`max_retries_per_subquery = 2`) in the Agentic RAG gateway.
3. Monitor `eu-west` monthly spend and latency weekly via the `deployments` database.
