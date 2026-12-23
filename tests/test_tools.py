"""Tests for retrieval tools (vector DB, SQLite, web search)."""

import pytest
from agentic_rag.data_seed import seed_documents, seed_database
from agentic_rag.tools.vector_store import index_documents, search_documents
from agentic_rag.tools.sql_tool import get_schema_summary, execute_readonly_sql
from agentic_rag.tools.web_search import search_web


def test_seed_and_vector_search(tmp_path, monkeypatch):
    docs_dir = tmp_path / "docs"
    chroma_dir = tmp_path / "chroma"
    monkeypatch.setattr("agentic_rag.tools.vector_store.settings.docs_dir", docs_dir)
    monkeypatch.setattr("agentic_rag.tools.vector_store.settings.chroma_dir", chroma_dir)

    written = seed_documents(docs_dir)
    assert len(written) == 3

    chunk_count = index_documents(docs_dir)
    assert chunk_count >= 3

    results = search_documents("What is the p99 latency SLA target?", top_k=2)
    assert len(results) == 2
    assert any("120" in r.content for r in results)
    assert all(r.source == "vector_db" for r in results)


def test_seed_and_sql_tool(tmp_path):
    db_path = tmp_path / "test.db"
    seed_database(db_path)

    schema = get_schema_summary(db_path)
    assert "deployments" in schema
    assert "vendors" in schema

    rows = execute_readonly_sql(
        "SELECT service_name, region, monthly_cost_usd FROM deployments WHERE region = 'eu-west'",
        db_path=db_path,
    )
    assert len(rows) == 1
    assert rows[0].source == "sql_db"
    assert "inference-api" in rows[0].content

    with pytest.raises(ValueError, match="Only SELECT"):
        execute_readonly_sql("DROP TABLE deployments", db_path=db_path)


def test_web_search_unconfigured(monkeypatch):
    monkeypatch.setattr("agentic_rag.tools.web_search.settings.tavily_api_key", "")
    results = search_web("Gemini 2.5 Flash pricing")
    assert len(results) == 1
    assert results[0].source == "web_search"
    assert results[0].metadata.get("configured") is False
