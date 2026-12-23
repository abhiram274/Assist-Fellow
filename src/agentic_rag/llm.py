"""LLM factory and token/cost accounting helpers for Gemini."""

from typing import Any
from langchain_google_genai import ChatGoogleGenerativeAI
from agentic_rag.config import settings

# Approximate per-1M-token USD pricing for budget tracking
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.0-flash": (0.10, 0.40),
    "gemini-2.0-flash-lite": (0.075, 0.30),
}


def get_llm(temperature: float = 0.0) -> ChatGoogleGenerativeAI:
    """Return a configured ChatGoogleGenerativeAI instance."""
    if not settings.google_api_key or settings.google_api_key == "your_gemini_api_key_here":
        raise ValueError(
            "GOOGLE_API_KEY is not set. Copy .env.example to .env and add your Gemini API key."
        )
    return ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        google_api_key=settings.google_api_key,
        temperature=temperature,
    )


def extract_tokens_and_cost(
    raw_message: Any, model: str | None = None
) -> tuple[int, float]:
    """Extract total tokens and estimated USD cost from a LangChain AIMessage."""
    usage = getattr(raw_message, "usage_metadata", None) or {}
    input_tokens = int(usage.get("input_tokens", 0) or 0)
    output_tokens = int(usage.get("output_tokens", 0) or 0)
    total_tokens = int(usage.get("total_tokens", input_tokens + output_tokens) or 0)

    model_name = model or settings.gemini_model
    in_price, out_price = MODEL_PRICING_PER_1M.get(model_name, (0.15, 0.60))
    cost_usd = (input_tokens / 1_000_000) * in_price + (
        output_tokens / 1_000_000
    ) * out_price
    return total_tokens, round(cost_usd, 6)
