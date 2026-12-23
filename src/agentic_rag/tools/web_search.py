"""Tavily web search tool with graceful handling when API key is not set."""

from tavily import TavilyClient
from agentic_rag.config import settings
from agentic_rag.schemas import EvidenceItem


def search_web(
    query: str, sub_question_id: str = "sq_1", max_results: int = 3
) -> list[EvidenceItem]:
    """Search the web using Tavily and return structured EvidenceItem objects."""
    api_key = settings.tavily_api_key.strip()
    if not api_key or api_key == "your_tavily_api_key_here":
        return [
            EvidenceItem(
                sub_question_id=sub_question_id,
                source="web_search",
                query_used=query,
                content=(
                    "TAVILY_API_KEY is not configured in .env. "
                    "Add a free Tavily API key from https://tavily.com to enable live web search."
                ),
                citation="web_search://unconfigured",
                metadata={"configured": False},
            )
        ]

    client = TavilyClient(api_key=api_key)
    response = client.search(query=query, max_results=max_results)
    results = response.get("results", [])

    items: list[EvidenceItem] = []
    for res in results:
        title = res.get("title", "Web Result")
        url = res.get("url", "unknown_url")
        content = res.get("content", "")
        items.append(
            EvidenceItem(
                sub_question_id=sub_question_id,
                source="web_search",
                query_used=query,
                content=f"{title}\n{content}".strip(),
                citation=url,
                metadata={"title": title, "score": res.get("score")},
            )
        )
    return items
