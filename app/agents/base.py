"""The agent loop. One implementation, used at both levels of this system.

    while steps remain:
        ask the model what to do next
        if it asked for a tool:  run it, append the result, loop
        if it gave an answer:    stop

That is the whole of what an agent is. Every framework you will meet is this plus
retries, schemas and telemetry. Because the loop is generic over its tool
registry, the *same* function drives a specialist whose tools search Wikipedia
chunks and an orchestrator whose tools are other agents. A multi-agent system is
not a new mechanism — it is this loop with agents in the registry.

Tools are described to the model as TEXT in its system prompt (see Tool.render)
and it replies with JSON naming one. We do not use the provider's native
`tools=` parameter, because doing the parsing by hand once makes every
tool-calling API legible afterwards.

Three details are load-bearing, and each is a bug you would otherwise hit:

  1. The transcript grows. Each observation is appended to `messages`, so the
     model sees what it has already learned. Drop that and the agent re-runs the
     same search forever, because from its point of view it never ran it.
  2. There is a hard step cap. A model that never emits a final answer would
     otherwise spend your budget. At the cap we force one final answer.
  3. Tool failures return as TEXT, never raised. An exception kills the loop; a
     message the model can read ("no such tool, here are the real ones") lets it
     correct itself on the next turn, which it usually does.
"""

import json
from dataclasses import dataclass
from typing import Any, Callable

from langfuse import get_client, observe

from app.client import get_openai_client
from app.config import get_settings
from app.schemas import AgentStep


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, str]
    run: Callable[..., str]

    def render(self) -> str:
        """How the model learns this tool exists: plain text in the prompt."""
        params = "\n".join(f"      - {k}: {v}" for k,
                           v in self.parameters.items())
        return f"  {self.name}\n    {self.description}\n    parameters:\n{params}"


def render_tools(tools: dict[str, Tool]) -> str:
    return "\n\n".join(tool.render() for tool in tools.values())


def _schema(tool_names: list[str]) -> dict:
    """The reply contract.

    `tool_input` is a JSON-encoded STRING rather than a nested object because
    strict schema mode requires every object's properties to be declared up
    front, and each tool takes different arguments. Encoding them as a string is
    the standard way around that — and it is what the native tool-calling APIs
    do internally.
    """
    return {
        "type": "object",
        "properties": {
            "thought": {"type": "string", "description": "One sentence: what you are doing and why."},
            "tool": {"type": ["string", "null"], "enum": [*tool_names, None]},
            "tool_input": {"type": ["string", "null"], "description": "JSON-encoded arguments object."},
            "answer": {"type": ["string", "null"], "description": "Your final answer, or null if calling a tool."},
            "answered": {
                "type": ["boolean", "null"],
                "description": (
                    "When answering: true if the retrieved material genuinely supported your "
                    "answer, false if you are declining because it did not cover the question. "
                    "Be honest — this is how the system reports its own reliability."
                ),
            },
        },
        "required": ["thought", "tool", "tool_input", "answer", "answered"],
        "additionalProperties": False,
    }


def _parse_args(raw: str | None, tool: "Tool | None" = None) -> dict:
    """Turn the model's `tool_input` into keyword arguments, liberally.

    The schema asks for a JSON-encoded object. Models frequently send the bare
    value instead — `"cheetah top speed"` rather than `"{\"query\": \"cheetah top
    speed\"}"`. Strict parsing turns that into `{}`, the tool runs with no
    arguments, and the agent burns turns searching for nothing. We hit exactly
    that: three empty searches in a row before the model happened to comply.

    So: accept an object, accept a double-encoded object, and accept a bare
    scalar by binding it to the tool's first parameter. This forgiveness is
    precisely what a provider's native tool-calling API does for you, and
    rebuilding it here is the clearest lesson in the file — be strict in what you
    emit, liberal in what you accept.
    """
    if raw is None:
        return {}

    parsed: object = raw
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return {}
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            parsed = text                      # a bare, unquoted value

    # A double-encoded object arrives as a string containing JSON.
    if isinstance(parsed, str):
        try:
            inner = json.loads(parsed)
            if isinstance(inner, dict):
                return inner
        except json.JSONDecodeError:
            pass

    if isinstance(parsed, dict):
        return parsed

    # A bare scalar: bind it to the tool's first declared parameter.
    if tool and tool.parameters:
        return {next(iter(tool.parameters)): parsed}
    return {}


def execute(tools: dict[str, Tool], name: str, arguments: dict) -> str:
    """Run a tool. Every failure comes back as readable text, never an exception."""
    tool = tools.get(name)
    if tool is None:
        return f"Error: no tool named {name!r}. Available: {', '.join(tools)}."
    try:
        return tool.run(**arguments)
    except TypeError as exc:
        return f"Error: bad arguments for {name}: {exc}. Expected keys: {list(tool.parameters)}."
    except Exception as exc:  # noqa: BLE001
        return f"Error running {name}: {type(exc).__name__}: {exc}"


@dataclass
class AgentRun:
    answer: str
    answered: bool
    steps: list[AgentStep]
    model_calls: int


def run_agent(
    *,
    agent_name: str,
    model: str,
    system_prompt: str,
    question: str,
    tools: dict[str, Tool],
    max_steps: int,
    on_observation: Callable[[str, str, dict], None] | None = None,
) -> AgentRun:
    """Drive one agent to a final answer.

    `on_observation(tool_name, observation, arguments)` is called after each tool
    run, which is how the caller collects side information — citations scraped
    from search results, which experts were consulted — without the loop needing
    to know what any particular tool means.
    """
    client = get_client()
    tool_names = list(tools)
    schema = _schema(tool_names)

    messages: list[dict] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question},
    ]
    steps: list[AgentStep] = []
    model_calls = 0
    answer, answered = "", False

    @observe(name=f"{agent_name}_decide", as_type="generation")
    def decide() -> dict:
        """One model call. Returns a decision dict, never raises.

        Structured outputs can come back EMPTY. For reasoning models, reasoning
        tokens count against `max_completion_tokens`, so as the transcript grows
        a long deliberation can consume the whole budget and leave no content —
        `finish_reason="length"` with an empty string. Parsing that blindly
        raises JSONDecodeError and kills the run: our first clean eval lost a
        case to exactly this ("Item 1 failed: Expecting value: line 1 column 1").

        So: try once, retry once with a bigger budget, then degrade to a
        terminal decision rather than taking the whole run down. An agent that
        gives up cleanly is infinitely better than one that raises.
        """
        for budget in (6000, 12000):
            completion = get_openai_client().chat.completions.create(
                model=model,
                messages=messages,
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": "agent_step", "schema": schema, "strict": True},
                },
                reasoning_effort=get_settings().reasoning_effort,
                max_completion_tokens=budget,
            )
            choice = completion.choices[0]
            content = (choice.message.content or "").strip()
            if content:
                try:
                    return json.loads(content)
                except json.JSONDecodeError:
                    pass  # truncated mid-object; retry with more room

        return {
            "thought": "the model returned no parseable decision (token budget exhausted)",
            "tool": None,
            "answer": "",
            "answered": False,
            "tool_input": None,
        }

    for step_number in range(1, max_steps + 1):
        decision = decide()
        model_calls += 1
        thought = decision.get("thought") or ""

        # --- the model chose to answer: done ------------------------------
        if not decision.get("tool"):
            answer = decision.get("answer") or ""
            answered = bool(decision.get("answered"))
            steps.append(AgentStep(agent=agent_name,
                         step=step_number, thought=thought, is_final=True))
            break

        # --- the model chose a tool: run it, feed the result back ---------
        tool_name = decision["tool"]
        arguments = _parse_args(decision.get(
            "tool_input"), tools.get(tool_name))

        # as_type="tool" makes these render as tool calls in the Langfuse tree,
        # so a run reads as a sequence of actions rather than anonymous spans.
        with client.start_as_current_observation(name=tool_name, as_type="tool") as span:
            observation = execute(tools, tool_name, arguments)
            span.update(input=arguments, output=observation[:2000])

        if on_observation:
            on_observation(tool_name, observation, arguments)

        steps.append(
            AgentStep(
                agent=agent_name,
                step=step_number,
                thought=thought,
                tool=tool_name,
                tool_input=arguments,
                observation=observation[:1200],
            )
        )

        # This append is the loop's memory. Without it the agent is amnesiac.
        messages.append({"role": "assistant", "content": json.dumps(decision)})
        messages.append(
            {"role": "user", "content": f"Result of {tool_name}:\n\n{observation}"})
    else:
        # Cap reached with no final answer. Ask once more, no tools available.
        messages.append(
            {
                "role": "user",
                "content": (
                    "You have run out of tool calls. Answer now using only what you have already "
                    "found, or say plainly that the material does not cover the question."
                ),
            }
        )
        final = decide()
        model_calls += 1
        answer = final.get(
            "answer") or "I ran out of steps before finding an answer."
        answered = bool(final.get("answered"))
        steps.append(
            AgentStep(agent=agent_name, step=max_steps + 1,
                      thought="step limit reached", is_final=True)
        )

    return AgentRun(answer=answer, answered=answered, steps=steps, model_calls=model_calls)
