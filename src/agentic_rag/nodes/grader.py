"""Evidence Grader node: checks if retrieved evidence is sufficient or needs query rewrite."""

from langchain_core.messages import HumanMessage, SystemMessage
from agentic_rag.llm import extract_tokens_and_cost, get_llm
from agentic_rag.schemas import EvidenceItem, GradeResult, SubQuestion

GRADER_SYSTEM_PROMPT = """You are a strict evidence grader for a research assistant.
Given a sub-question and the retrieved evidence, decide whether the evidence is sufficient and relevant to answer the sub-question.

Rules:
- Set `is_sufficient = true` ONLY if the evidence actually contains the facts/numbers needed to answer the sub-question.
- If the evidence is empty, contains an error, is off-topic, or misses key details, set `is_sufficient = false` and provide a sharper `rewritten_query` to retrieve what is missing.
- Exception: if web_search returned a message saying TAVILY_API_KEY is not configured, set `is_sufficient = true` so the agent does not waste retries on an unconfigured key.
"""


def grade_evidence(
    sub_question: SubQuestion,
    evidence: list[EvidenceItem],
    llm=None,
) -> tuple[GradeResult, int, float]:
    """Grade retrieved evidence and optionally propose a rewritten query."""
    if not evidence:
        return (
            GradeResult(
                is_sufficient=False,
                reasoning="No evidence was retrieved.",
                rewritten_query=sub_question.question,
            ),
            0,
            0.0,
        )

    evidence_text = "\n\n".join(
        f"[{i+1}] Source: {item.source} ({item.citation})\nQuery: {item.query_used}\nContent: {item.content}"
        for i, item in enumerate(evidence)
    )

    model = llm or get_llm(temperature=0.0)
    structured_llm = model.with_structured_output(GradeResult, include_raw=True)
    res = structured_llm.invoke(
        [
            SystemMessage(content=GRADER_SYSTEM_PROMPT),
            HumanMessage(
                content=f"Sub-question ({sub_question.source}): {sub_question.question}\n\nRetrieved Evidence:\n{evidence_text}"
            ),
        ]
    )
    parsed: GradeResult = res["parsed"]
    tokens, cost = extract_tokens_and_cost(res.get("raw"))
    return parsed, tokens, cost
