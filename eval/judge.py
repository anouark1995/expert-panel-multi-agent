"""LLM-as-judge, plus the deterministic checks that come first.

The deterministic ones matter more here than in a single-agent project, because
the most important question — did the orchestrator route to the right expert? —
is answerable by comparing two lists of strings. It costs nothing and never
flakes. Only groundedness genuinely needs a model.
"""

import json

from app.client import JUDGE_MODEL, get_openai_client

_SCHEMA = {
    "type": "object",
    "properties": {
        "groundedness": {
            "type": "integer",
            "description": "1-5: is every claim supported by the cited source material, nothing invented?",
        },
        "relevance": {"type": "integer", "description": "1-5: does it answer what was asked?"},
        "rationale": {"type": "string", "description": "One or two sentences justifying both scores."},
    },
    "required": ["groundedness", "relevance", "rationale"],
    "additionalProperties": False,
}

_SYSTEM = """You are grading a panel of expert agents that answer questions using ONLY a fixed
library of encyclopedia articles about football, padel and animal biology.

You see the question, the sources the panel cited, and its answer.

Score 1-5 (5 best):

- groundedness: is every figure, name and claim traceable to the cited sources? Penalise anything
  that reads as general knowledge rather than something the sources supplied — answering from the
  model's own memory is the exact failure this architecture exists to prevent, even when the fact
  happens to be true. Correctly declining because the library does not cover the question is
  FULLY grounded: score 5.

- relevance: does the answer address the question? A refusal to answer something genuinely outside
  football, padel and animal biology is relevant (4-5), not irrelevant. For a comparison question,
  a good answer gives both sides and then compares them; if one side is missing from the library,
  saying so explicitly is better than guessing.

Judge against the cited sources, not your own knowledge of the subject."""


def judge_answer(question: str, citations: list[dict], answer: str) -> dict:
    sources = (
        "\n".join(f"- [{c['domain']}] {c['article']} — {c['section']} ({c['url']})" for c in citations)
        or "(no sources cited)"
    )
    completion = get_openai_client().chat.completions.create(
        model=JUDGE_MODEL,
        messages=[
            {"role": "system", "content": _SYSTEM},
            {
                "role": "user",
                "content": f"Question: {question}\n\nSources cited:\n{sources}\n\n---\nAnswer:\n{answer}",
            },
        ],
        response_format={"type": "json_schema", "json_schema": {"name": "judge", "schema": _SCHEMA, "strict": True}},
        max_tokens=400,
    )
    return json.loads(completion.choices[0].message.content)


# --- deterministic checks ----------------------------------------------------


def routing_score(consulted: list[str], expected: list[str]) -> tuple[bool, str]:
    """Did the orchestrator consult exactly the right experts?

    Set comparison, because order of consultation carries no meaning — only which
    experts were reached. Reporting the missing and extra sets separately matters:
    a MISSING expert means an unanswerable question, while an EXTRA one only costs
    latency and money. Those are different bugs with different fixes.
    """
    got, want = set(consulted), set(expected)
    if got == want:
        return True, f"consulted exactly {sorted(want) or 'nobody'}"

    missing = sorted(want - got)
    extra = sorted(got - want)
    parts = []
    if missing:
        parts.append(f"MISSED {missing}")
    if extra:
        parts.append(f"needlessly consulted {extra}")
    return False, "; ".join(parts)


def citations_in_expected_domains(citations: list[dict], expected: list[str]) -> bool | None:
    """Every citation should come from an expected domain. None when nothing is
    expected (a refusal has nothing to cite)."""
    if not expected:
        return None
    if not citations:
        return False
    return all(c["domain"] in set(expected) for c in citations)


def mentions_all(answer: str, required: list[str]) -> bool:
    lowered = answer.lower()
    return all(term.lower() in lowered for term in required)
