"""The orchestrator: an agent whose tools are other agents.

This is the whole idea of a multi-agent system, and it needs no new machinery.
The orchestrator runs the same loop as a specialist (app/agents/base.py); the
only difference is what sits in its tool registry. Where a specialist's tools
search text, the orchestrator's tools *are* the three domain experts:

    ask_football_expert(question)  -> runs the football agent, returns its answer
    ask_padel_expert(question)     -> runs the padel agent
    ask_animals_expert(question)   -> runs the animal biology agent

Everything interesting falls out of that:

  - Routing is a tool choice. The orchestrator picks an expert the same way any
    agent picks any tool — from the description text in its prompt. So routing
    quality is governed by the `description` field in app/domains.py, which is
    why that field is prompt engineering rather than documentation.
  - Cross-domain questions need no special case. "Is a cheetah faster than a
    footballer?" is just two tool calls, and the orchestrator combines the two
    answers in its final response.
  - Adding a fourth domain adds a fourth tool automatically. No routing code
    changes, because there is no routing code.
  - The expert's own retrieval stays invisible to the orchestrator, which sees a
    finished answer. That isolation is what makes the parts independently
    testable — and it is why the eval scores routing separately from grounding.

The orchestrator is told, emphatically, that it knows nothing itself. Without
that it will happily answer "how fast is a cheetah" from pretraining and never
call anyone — which looks like success and is exactly the failure this
architecture exists to prevent.
"""

import time

from langfuse import get_client, observe

from app.agents.base import Tool, run_agent
from app.agents.specialist import ask_specialist
from app.client import ORCHESTRATOR_MODEL
from app.config import get_settings
from app.domains import DOMAINS, roster_for_prompt
from app.schemas import AgentStep, ChatResponse, SpecialistResult

_PROMPT = """You are the orchestrator of a panel of subject-matter experts. You coordinate; you do
not know anything yourself.

This is literal and it is the most important rule here: you have NO knowledge of your own. You
must not answer any factual question from memory, not even one you are confident about. Every
fact in your final answer must come from an expert you consulted on this turn. If you find
yourself writing a fact no expert told you, stop and consult an expert instead.

Your experts, and the subject area each one covers:

{roster}

How to work:
1. Read the question and decide which expert's subject area covers it.
2. Call that expert, passing a self-contained question. Rephrase as needed: the expert cannot see
   the conversation, only the string you send, so resolve any "it" or "they" first.
3. Consult each expert AT MOST ONCE. An expert has already searched its whole library for you;
   asking it again in different words almost never helps and doubles the wait.
4. If the question spans two subject areas — comparing an animal to a footballer, say — consult
   BOTH experts, one at a time, then combine their answers.
5. If an expert reports that its articles do not cover the question, do not guess and do not
   invent. Either try a different expert if one plausibly applies, or report honestly that the
   panel could not answer.
6. When the question falls outside every expert's subject area, answer immediately WITHOUT
   consulting anyone: say the panel only covers football, padel and animal biology. Set
   answered=false. Do not waste an expert's time on a question none of them can address.

Writing the final answer:
- Synthesise what the experts told you into one direct reply. Do not narrate the process, name
  the experts, or mention tools, routing or panels.
- Keep the specific figures, names and units the experts gave you, unchanged.
- For a comparison, state both sides and then the actual comparison.
- Write only the answer itself. Never mention the reply fields, and never write words like
  "answered" or "thought" in the text the user reads — those belong in the JSON structure, not
  in your prose.

Set the `answered` field to true only if an expert genuinely supported your answer, and false if
you are declining or could not get supporting material.
"""


def _build_tools(collected: list[SpecialistResult]) -> dict[str, Tool]:
    """One tool per registered domain. Each runs that expert agent and records
    its full result, so the caller keeps citations and nested steps."""
    tools: dict[str, Tool] = {}

    for domain in DOMAINS.values():
        def make(domain_id: str):
            def ask(question: str = "") -> str:
                question = (question or "").strip()
                if not question:
                    return "Error: `question` was empty. Send the expert a full question."

                # Enforced in code, not merely requested in the prompt. Telling the
                # model "consult each expert at most once" did not stop it re-asking
                # the football expert the same thing and doubling a 70 s run. A tool
                # that cannot be misused beats an instruction that can be ignored —
                # the general lesson for agent design.
                already = next((r for r in collected if r.domain == domain_id), None)
                if already is not None:
                    return (
                        f"You have already consulted the {DOMAINS[domain_id].label} expert on "
                        f"this question. It has searched its whole library; asking again will not "
                        f"find more. Its answer was:\n\n{already.answer}\n\n"
                        f"Use it, consult a different expert, or give your final answer now."
                    )

                result = ask_specialist(domain_id, question)
                collected.append(result)

                if not result.answered:
                    return (
                        f"The {DOMAINS[domain_id].label} expert could not answer from its "
                        f"articles. It reported:\n\n{result.answer}"
                    )
                sources = "\n".join(f"  - {c.article} — {c.section}" for c in result.citations)
                return f"{result.answer}\n\nSources consulted:\n{sources}"

            return ask

        tools[f"ask_{domain.id}_expert"] = Tool(
            name=f"ask_{domain.id}_expert",
            description=(
                f"{domain.description}\n      Consult this expert for anything in that subject "
                f"area. It searches its own reference articles and answers with sources."
            ),
            parameters={"question": "a self-contained question for this expert"},
            run=make(domain.id),
        )

    return tools


@observe(name="panel")
def run_chat(question: str) -> ChatResponse:
    """Answer one question through the panel. The top-level traced span."""
    client = get_client()
    settings = get_settings()
    started = time.perf_counter()

    collected: list[SpecialistResult] = []
    tools = _build_tools(collected)

    run = run_agent(
        agent_name="orchestrator",
        model=ORCHESTRATOR_MODEL,
        system_prompt=_PROMPT.format(roster=roster_for_prompt()),
        question=question,
        tools=tools,
        max_steps=settings.orchestrator_max_steps,
    )

    consulted = [result.domain for result in collected]
    # Citations come from whichever experts DID answer, independent of whether the
    # panel could answer the question in full. A partial answer that keeps its
    # provenance is far more useful than one that silently drops it.
    citations = [c for result in collected if result.answered for c in result.citations]

    # Orchestrator turns first, then each expert's turns, so the transcript reads
    # top-down the way the work actually happened.
    steps: list[AgentStep] = list(run.steps)
    for result in collected:
        steps.extend(result.steps)

    latency_ms = int((time.perf_counter() - started) * 1000)
    # The real cost of a panel run: the orchestrator's own turns plus every turn
    # each expert took. This is the number to watch — it is what makes a
    # multi-agent system expensive.
    model_calls = run.model_calls + sum(result.model_calls for result in collected)

    client.update_current_span(
        input=question,
        output=run.answer,
        metadata={
            "consulted": consulted,
            "expert_count": len(collected),
            "answered": run.answered,
            "citations": len(citations),
            "orchestrator_calls": run.model_calls,
            "latency_ms": latency_ms,
        },
    )

    return ChatResponse(
        question=question,
        answer=run.answer,
        consulted=consulted,
        citations=citations,
        answered=run.answered,
        steps=steps,
        latency_ms=latency_ms,
        model_calls=model_calls,
        trace_id=client.get_current_trace_id(),
    )
