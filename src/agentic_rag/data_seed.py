"""Seed sample documents and SQLite database for the NovaCloud AI demo domain."""

import sqlite3
from pathlib import Path
from agentic_rag.config import settings

SAMPLE_DOCS: dict[str, str] = {
    "q3_architecture_notes.md": """# NovaCloud AI — Q3 Architecture & SLA Notes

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
""",
    "vendor_policy.md": """# NovaCloud AI — Cloud & Vendor Compliance Policy

## Regional Spend Caps
To prevent runaway GPU and API bills, finance enforces the following monthly infrastructure caps per region:
- `us-east`: max **$15,000 / month**
- `eu-west`: max **$10,000 / month**
- `ap-south`: max **$8,000 / month**

Any service or region exceeding its monthly cap requires a VP Engineering sign-off and immediate cost optimization review.

## Approved Model Providers
- **Google Gemini** (`gemini-2.5-flash` for routing/grading, `gemini-2.5-pro` for complex synthesis)
- **Anthropic Claude** (approved for Tier-2 internal tools)
- Unapproved external endpoints are prohibited for customer PII.
""",
    "incident_postmortem_oct.md": """# Incident Postmortem — INC-204 (October eu-west Outage)

## Summary
On October 14, `inference-api` in `eu-west` experienced a 4.5-hour degradation with p99 latency spiking above 420 ms.

## Root Cause
An unindexed vector-store batch job saturated memory on the shared `eu-west` node, causing OOM restarts and cascading retries from the RAG gateway.

## Action Items
1. Move vector ingestion to an isolated worker queue.
2. Enforce retry caps (`max_retries_per_subquery = 2`) in the Agentic RAG gateway.
3. Monitor `eu-west` monthly spend and latency weekly via the `deployments` database.
""",
}


def seed_documents(docs_dir: Path | None = None) -> list[Path]:
    """Write sample markdown documents to disk if they don't exist."""
    target_dir = docs_dir or settings.docs_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for filename, content in SAMPLE_DOCS.items():
        path = target_dir / filename
        path.write_text(content.strip() + "\n", encoding="utf-8")
        written.append(path)
    return written


def seed_database(db_path: Path | None = None) -> Path:
    """Create and populate the sample SQLite database."""
    target_db = db_path or settings.sqlite_path
    target_db.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(target_db)
    try:
        cur = conn.cursor()
        cur.executescript(
            """
            DROP TABLE IF EXISTS deployments;
            DROP TABLE IF EXISTS vendors;
            DROP TABLE IF EXISTS incidents;

            CREATE TABLE deployments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                service_name TEXT NOT NULL,
                region TEXT NOT NULL,
                monthly_cost_usd REAL NOT NULL,
                p99_latency_ms REAL NOT NULL,
                status TEXT NOT NULL
            );

            CREATE TABLE vendors (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                vendor_name TEXT NOT NULL,
                category TEXT NOT NULL,
                annual_contract_usd REAL NOT NULL,
                compliance_tier TEXT NOT NULL
            );

            CREATE TABLE incidents (
                incident_id TEXT PRIMARY KEY,
                service_name TEXT NOT NULL,
                region TEXT NOT NULL,
                severity TEXT NOT NULL,
                resolved_hours REAL NOT NULL
            );
            """
        )

        cur.executemany(
            "INSERT INTO deployments (service_name, region, monthly_cost_usd, p99_latency_ms, status) VALUES (?, ?, ?, ?, ?)",
            [
                ("inference-api", "us-east", 12400.0, 95.0, "healthy"),
                ("inference-api", "eu-west", 11800.0, 145.0, "degraded"),
                ("inference-api", "ap-south", 6200.0, 108.0, "healthy"),
                ("rag-gateway", "us-east", 2100.0, 82.0, "healthy"),
                ("rag-gateway", "eu-west", 1500.0, 88.0, "healthy"),
            ],
        )

        cur.executemany(
            "INSERT INTO vendors (vendor_name, category, annual_contract_usd, compliance_tier) VALUES (?, ?, ?, ?)",
            [
                ("Google Gemini", "LLM Provider", 48000.0, "Tier-1"),
                ("Tavily", "Web Search API", 6000.0, "Tier-2"),
                ("Chroma", "Vector DB", 0.0, "Self-Hosted"),
            ],
        )

        cur.executemany(
            "INSERT INTO incidents (incident_id, service_name, region, severity, resolved_hours) VALUES (?, ?, ?, ?, ?)",
            [
                ("INC-204", "inference-api", "eu-west", "SEV-1", 4.5),
                ("INC-198", "rag-gateway", "us-east", "SEV-3", 1.0),
            ],
        )

        conn.commit()
    finally:
        conn.close()

    return target_db


def seed_all() -> None:
    """Seed both sample documents and SQLite database."""
    seed_documents()
    seed_database()


if __name__ == "__main__":
    seed_all()
    print(f"Seeded docs in {settings.docs_dir} and SQLite DB at {settings.sqlite_path}")
