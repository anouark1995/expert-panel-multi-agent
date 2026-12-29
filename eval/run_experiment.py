"""Run the eval set through the panel and score it.

    python -m eval.build_langfuse_dataset     # once
    python -m eval.run_experiment

Five scores, cheap and deterministic ones first:

  routing_correct   (0/1)  Did the orchestrator consult exactly the right experts?
                           THE metric for a multi-agent system — it is the failure
                           mode that does not exist in a single-agent RAG bot.
  refusal_correct   (0/1)  Answered when it should, declined when it shouldn't.
  citation_domains  (0/1)  Did the citations come from the expected domains?
                           Catches "right answer, wrong expert" — a lucky guess.
  groundedness      (1-5)  LLM judge, against the cited sources.
  relevance         (1-5)  LLM judge.

Also reported: model calls and latency per case. In a multi-agent system those are
not vanity metrics — the architecture's whole cost is extra model calls, so you
need them next to the quality numbers to judge whether the panel earns its keep.
"""

import argparse
import statistics
from datetime import datetime, timezone

from dotenv import load_dotenv

load_dotenv()

from langfuse import Evaluation

from app.agents.orchestrator import run_chat
from app.config import get_settings
from app.tracing import get_langfuse
from eval.build_langfuse_dataset import DATASET_NAME
from eval.judge import citations_in_expected_domains, judge_answer, mentions_all, routing_score


def task(*, item, **kwargs) -> dict:
    result = run_chat(item.input["question"])
    return {
        "answer": result.answer,
        "answered": result.answered,
        "consulted": result.consulted,
        "citations": [c.model_dump() for c in result.citations],
        "model_calls": result.model_calls,
        "latency_ms": result.latency_ms,
    }


def routing_evaluator(*, output, expected_output, **kwargs) -> Evaluation | None:
    expected = (expected_output or {})
    if expected.get("allow_consult"):
        return None      # routing is genuinely ambiguous for this case
    correct, comment = routing_score(output["consulted"], expected.get("expected_domains", []))
    return Evaluation(name="routing_correct", value=correct, data_type="BOOLEAN", comment=comment)


def refusal_evaluator(*, output, expected_output, **kwargs) -> Evaluation | None:
    expected = expected_output or {}
    if expected.get("allow_either_answer"):
        # Both answering and declining are defensible for this case — scoring it
        # would manufacture a number rather than measure one.
        return None
    should_answer = expected.get("should_answer", True)
    did_answer = bool(output["answered"])
    correct = did_answer == should_answer
    if correct:
        comment = "answered an answerable question" if should_answer else "correctly declined"
    elif should_answer:
        comment = "DECLINED a question the panel's articles cover (over-refusal)"
    else:
        comment = "ANSWERED a question outside the panel's knowledge (hallucination risk)"
    return Evaluation(name="refusal_correct", value=correct, data_type="BOOLEAN", comment=comment)


def citation_evaluator(*, output, expected_output, **kwargs) -> Evaluation | None:
    expected = (expected_output or {}).get("expected_domains", [])
    verdict = citations_in_expected_domains(output["citations"], expected)
    if verdict is None:
        return None
    domains = sorted({c["domain"] for c in output["citations"]}) or ["none"]
    return Evaluation(
        name="citation_domains",
        value=verdict,
        data_type="BOOLEAN",
        comment=f"cited {domains}, expected {sorted(expected)}",
    )


def mentions_evaluator(*, output, expected_output, **kwargs) -> Evaluation | None:
    required = (expected_output or {}).get("must_mention") or []
    if not required:
        return None
    return Evaluation(
        name="mentions_key_fact",
        value=mentions_all(output["answer"], required),
        data_type="BOOLEAN",
        comment=f"required: {', '.join(required)}",
    )


def judge_evaluator(*, input, output, **kwargs) -> list[Evaluation]:
    judged = judge_answer(input["question"], output["citations"], output["answer"])
    return [
        Evaluation(name="groundedness", value=judged["groundedness"], comment=judged["rationale"]),
        Evaluation(name="relevance", value=judged["relevance"], comment=judged["rationale"]),
    ]


def main(run_name: str | None) -> None:
    settings = get_settings()
    client = get_langfuse()
    dataset = client.get_dataset(DATASET_NAME)

    run_name = run_name or f"panel-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"

    result = dataset.run_experiment(
        name="expert-panel-eval",
        run_name=run_name,
        description=(
            f"effort={settings.reasoning_effort} "
            f"orch_steps={settings.orchestrator_max_steps} "
            f"spec_steps={settings.specialist_max_steps} "
            f"top_k={settings.top_k} min_score={settings.min_score}"
        ),
        task=task,
        evaluators=[
            routing_evaluator, refusal_evaluator, citation_evaluator,
            mentions_evaluator, judge_evaluator,
        ],
        # Each case is a nested agent run making many model calls. Keep the
        # fan-out low so a whole experiment doesn't trip rate limits.
        max_concurrency=3,
    )
    client.flush()

    scores: dict[str, list] = {}
    for item_result in result.item_results:
        for evaluation in item_result.evaluations:
            scores.setdefault(evaluation.name, []).append(evaluation.value)

    calls = [r.output["model_calls"] for r in result.item_results if r.output]
    latencies = [r.output["latency_ms"] for r in result.item_results if r.output]

    print(f"\n=== {run_name} ===")
    print(f"effort={settings.reasoning_effort} top_k={settings.top_k} "
          f"steps={settings.orchestrator_max_steps}/{settings.specialist_max_steps}")

    # Cases that raised are dropped from item_results, so the percentages below
    # are computed over survivors only. Say so loudly — a silently shrinking
    # denominator makes a run look cleaner than it was, which is how a broken
    # eval flatters a broken system.
    expected = len(dataset.items)
    ran = len(result.item_results)
    print(f"cases: {ran}/{expected}" + ("" if ran == expected else f"   ** {expected - ran} FAILED - scores below exclude them **"))

    for name in ("routing_correct", "refusal_correct", "citation_domains", "mentions_key_fact"):
        values = scores.get(name, [])
        if values:
            passed = sum(1 for v in values if v)
            print(f"  {name:18} {passed}/{len(values)}  ({100 * passed / len(values):.0f}%)")

    for name in ("groundedness", "relevance"):
        values = scores.get(name, [])
        if values:
            print(f"  {name:18} {sum(values) / len(values):.2f}/5")

    if calls:
        print(f"\n  model calls  median {statistics.median(calls):.0f}  max {max(calls)}")
        print(f"  latency      median {statistics.median(latencies) / 1000:.1f}s  "
              f"max {max(latencies) / 1000:.1f}s")

    if result.dataset_run_url:
        print(f"\nLangfuse: {result.dataset_run_url}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", default=None)
    args = parser.parse_args()
    main(args.run_name)
