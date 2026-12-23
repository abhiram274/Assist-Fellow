"""Read-only SQLite query tool for structured company metrics."""

import re
import sqlite3
from pathlib import Path
from agentic_rag.config import settings
from agentic_rag.schemas import EvidenceItem

FORBIDDEN_SQL_PATTERN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|ATTACH|DETACH|PRAGMA)\b",
    re.IGNORECASE,
)


def get_schema_summary(db_path: Path | None = None) -> str:
    """Return a readable summary of all tables and columns in SQLite."""
    target_db = db_path or settings.sqlite_path
    if not target_db.exists():
        return "Database not found. Run data_seed.seed_all() first."

    conn = sqlite3.connect(target_db)
    try:
        cur = conn.cursor()
        tables = cur.execute(
            "SELECT name, sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
        return "\n\n".join(f"Table `{name}`:\n{ddl}" for name, ddl in tables)
    finally:
        conn.close()


def execute_readonly_sql(
    sql: str, sub_question_id: str = "sq_1", db_path: Path | None = None
) -> list[EvidenceItem]:
    """Validate and execute a read-only SELECT query against SQLite."""
    cleaned = sql.strip().rstrip(";")
    if not cleaned.lower().startswith("select"):
        raise ValueError("Only SELECT queries are permitted.")
    if FORBIDDEN_SQL_PATTERN.search(cleaned):
        raise ValueError("Forbidden SQL keyword detected; read-only SELECT only.")

    target_db = db_path or settings.sqlite_path
    conn = sqlite3.connect(f"file:{target_db}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(cleaned).fetchall()
        if not rows:
            content = "Query returned 0 rows."
        else:
            dict_rows = [dict(r) for r in rows[:25]]
            content = "\n".join(str(r) for r in dict_rows)
        return [
            EvidenceItem(
                sub_question_id=sub_question_id,
                source="sql_db",
                query_used=cleaned,
                content=content,
                citation=f"sqlite://{target_db.name} ({len(rows)} rows)",
                metadata={"row_count": len(rows)},
            )
        ]
    finally:
        conn.close()
