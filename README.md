# Agentic RAG Research Assistant

An **Agentic RAG** system built with **LangGraph**, **Google Gemini (`gemini-2.5-flash-lite`)**, **Pydantic**, **ChromaDB**, **Tavily**, and **SQLite**.

Instead of a single-pass vector lookup, the agent:
1. **Plans & Routes**: Decomposes complex questions into atomic sub-questions and routes each to `vector_db` (internal docs), `sql_db` (structured metrics), or `web_search` (live web).
2. **Retrieves & Grades**: Evaluates retrieved evidence quality; if evidence is weak, it rewrites the query and retries retrieval.
3. **Synthesizes with Citations**: Combines multi-source evidence into one cited answer and prints a full step-by-step execution trace.
4. **Enforces Guardrails**: Caps steps, tokens, and USD cost per query.
5. **Benchmarks Against Baseline**: Compares multi-hop accuracy, steps, retries, latency, and cost against a simple single-pass RAG baseline.

## Architecture

```
START -> plan -> retrieve -> grade --(weak & retries left)--> retrieve
                    |          |
                    |          +--(sufficient / done)------> synthesize -> END
                    +--(budget exceeded)-------------------> synthesize -> END
```

## Quickstart

```powershell
# 1. Activate virtual environment
.\.venv\Scripts\Activate.ps1

# 2. Seed sample docs & SQLite database
python -m agentic_rag.cli --seed

# 3. Ask a multi-hop question with trace output
python -m agentic_rag.cli "Which NovaCloud region has the highest monthly deployment cost, and does it violate our spend cap?"

# 4. Run Agentic RAG vs. Single-Pass Baseline evaluation
python -m agentic_rag.cli --eval
```

## Interview Talking Point

> *"For multi-hop questions the agent beat single-pass RAG, but it cost more and had higher latency, so I added step, token, and cost limits and only route to the agent when the question needs multi-source reasoning."*
