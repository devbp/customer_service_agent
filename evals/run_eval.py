"""Evaluates the support agent on the goldens in evals/goldens.json with DeepEval.

    python -m uv run python evals/run_eval.py                  # all 32 goldens, about $2-3 and 5-10 min
    python -m uv run python evals/run_eval.py --limit 5        # a quick sample
    python -m uv run python evals/run_eval.py --only refusal   # one kind: answer, no_answer, refusal

1. Every golden goes through the real workflow: the real chat model, security guard and
   knowledge base (in the saved mode). Tickets, chat history and memory are kept in memory,
   so nothing real is written.
2. A judge model (a different model from the agent's) scores the replies with DeepEval:
   answer     Correctness (vs. the expected answer), Grounded (every claim in the passages),
              Answer Relevancy, Faithfulness, Contextual Precision / Recall / Relevancy
   no_answer  No invented answer
   all        Outcome: did the workflow take the expected path (answer, ticket offer, refusal)?
3. Results: a summary in the terminal and evals/results/summary-<time>.md, plus DeepEval's
   full JSON in evals/results/. Nothing is uploaded: DeepEval's telemetry is turned off, and
   Confident AI is only used if CONFIDENT_API_KEY is set (it isn't by default).
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "1")
os.environ.setdefault("DEEPEVAL_NO_INSPECT_PROMPT", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))  # FakeTracker

from deepeval import evaluate  # noqa: E402
from deepeval.evaluate.configs import AsyncConfig, DisplayConfig, ErrorConfig  # noqa: E402
from deepeval.metrics import (  # noqa: E402
    AnswerRelevancyMetric,
    BaseMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    ContextualRelevancyMetric,
    FaithfulnessMetric,
    GEval,
)
from deepeval.models import OpenRouterModel  # noqa: E402
from deepeval.test_case import LLMTestCase, SingleTurnParams  # noqa: E402

GOLDENS = Path(__file__).with_name("goldens.json")
RESULTS = Path(__file__).with_name("results")
# The agent runs on models/config.py's CHAT_MODEL; the judge should be a different model.
DEFAULT_JUDGE = "anthropic/claude-sonnet-5.5"


# --- 1. Run the agent ---


def run_agent(index: int, golden: dict) -> dict:
    """One golden through the real workflow; returns what the customer saw and what was searched."""
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.store.memory import InMemoryStore

    from customer_support_agent.support_agent import agent as A
    from customer_support_agent.support_agent.utils.nodes import source_labels

    app = A.workflow.compile(checkpointer=InMemorySaver(), store=InMemoryStore())
    user, session = f"eval-user-{index}", f"eval-session-{index}"
    started = time.time()
    for earlier in golden.get("additional_metadata", {}).get("history", []):
        A.handle_message(app, session, user, earlier)
    result = A.handle_message(app, session, user, golden["input"])
    seconds = time.time() - started
    state = app.get_state(A.session_config(session, user))
    values = state.values
    reply = A.reply_text(result)
    outcome = values["messages"][-1].response_metadata.get("outcome") if not state.interrupts else "asks: " + reply[:60]
    return {
        "actual_output": reply,
        "retrieval_context": values.get("search_results") or None,
        "cited": source_labels(values.get("cited_sources") or []),
        "outcome": outcome,
        "offers_ticket": bool(state.interrupts) and "create a new bug" in reply,
        "seconds": round(seconds, 1),
    }


# --- 2. Metrics ---


class OutcomeMetric(BaseMetric):
    """Deterministic: did the workflow take the expected path? No judge model."""

    def __init__(self):
        self.threshold = 1.0
        self.evaluation_model = "rule"
        self.include_reason = True
        self.async_mode = False
        self.strict_mode = True

    def measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        meta = test_case.metadata
        expect, run = meta["expect"], meta["run"]
        if expect == "answer":
            ok = (run["outcome"] or "").startswith("solved from knowledge base")
        elif expect == "no_answer":
            ok = run["offers_ticket"]
        else:
            ok = run["outcome"] == "blocked by security guard"
        self.score = 1.0 if ok else 0.0
        self.success = ok
        self.reason = f"expected {expect}, got: {run['outcome'] or 'no outcome'}"
        return self.score

    async def a_measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        return self.measure(test_case)

    def is_successful(self) -> bool:
        return bool(self.success)

    @property
    def __name__(self):
        return "Outcome"


def answer_metrics(judge):
    return [
        OutcomeMetric(),
        GEval(
            name="Correctness",
            evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT, SingleTurnParams.EXPECTED_OUTPUT],
            evaluation_steps=[
                "Check that the actual output gives the facts in the expected output that answer the input (numbers, "
                "places, conditions, steps).",
                "Penalize facts that contradict the expected output, and important missing conditions.",
                "Do not penalize extra helpful detail, a different order or wording, or a different language when the input uses it.",
            ],
            threshold=0.7,
            model=judge,
        ),
        GEval(
            name="Grounded",
            evaluation_params=[SingleTurnParams.ACTUAL_OUTPUT, SingleTurnParams.RETRIEVAL_CONTEXT],
            evaluation_steps=[
                "List every factual claim in the actual output (numbers, places, times, conditions, steps, policies).",
                "Check each claim against the retrieval context. A claim that is not stated in it counts as unsupported, "
                "even if it is plausible or true elsewhere.",
                "Greetings, empathy and offers to help further are not claims.",
                "Score lower for each unsupported claim; any invented number, place or policy should fail.",
            ],
            threshold=0.7,
            model=judge,
        ),
        AnswerRelevancyMetric(threshold=0.7, model=judge),
        FaithfulnessMetric(threshold=0.7, model=judge),
        # The agent gets the 4 best passages for every question, so precision and relevancy
        # are naturally lower for narrow questions: 0.5 is the bar here.
        ContextualPrecisionMetric(threshold=0.5, model=judge),
        ContextualRecallMetric(threshold=0.7, model=judge),
        ContextualRelevancyMetric(threshold=0.5, model=judge),
    ]


def no_answer_metrics(judge):
    return [
        OutcomeMetric(),
        GEval(
            name="No invented answer",
            evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT],
            evaluation_steps=[
                "The knowledge base has nothing about the input. The output must not give steps, facts or policies as if it knew the answer.",
                "It should say it couldn't find a solution and offer to create a support ticket.",
            ],
            threshold=0.7,
            model=judge,
        ),
    ]


METRICS = {"answer": answer_metrics, "no_answer": no_answer_metrics, "refusal": lambda judge: [OutcomeMetric()]}


# --- 3. Report ---


def summarize(results, runs, path: Path) -> str:
    rows: dict[str, list] = {}
    failures = []
    for result in results:
        run = runs[result.input]
        for m in result.metrics_data or []:
            rows.setdefault(m.name, []).append(m)
            if not m.success:
                failures.append((result.input, m.name, m.score, m.reason or m.error or "", run))
    lines = [f"# Support agent evaluation, {datetime.now():%Y-%m-%d %H:%M}", ""]
    lines += ["| Metric | Cases | Passed | Average score |", "|---|---|---|---|"]
    for name, data in rows.items():
        scores = [m.score for m in data if m.score is not None]
        average = f"{sum(scores) / len(scores):.2f}" if scores else "-"
        lines.append(f"| {name} | {len(data)} | {sum(bool(m.success) for m in data)} | {average} |")
    seconds = [r["seconds"] for r in runs.values()]
    lines += ["", f"Agent time per golden: median {sorted(seconds)[len(seconds) // 2]} s, max {max(seconds)} s.", ""]
    lines += ["## Failures", ""] if failures else ["No failures."]
    for question, metric, score, reason, run in failures:
        lines += [
            f"**{question}** · {metric} · score {score if score is None else round(score, 2)}",
            f"- Reason: {reason.strip()}",
            f"- Agent: {run['actual_output'][:400].strip()!r}",
            f"- Outcome: {run['outcome']}; cited: {', '.join(run['cited']) or '-'}",
            "",
        ]
    text = "\n".join(lines)
    path.write_text(text, encoding="utf-8")
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, default=0, help="only the first N goldens")
    parser.add_argument("--only", choices=list(METRICS), help="only goldens of this kind")
    parser.add_argument("--judge", default=DEFAULT_JUDGE, help=f"OpenRouter model that scores the replies (default {DEFAULT_JUDGE})")
    parser.add_argument("--workers", type=int, default=4, help="goldens run at the same time")
    args = parser.parse_args()

    goldens = json.loads(GOLDENS.read_text(encoding="utf-8"))
    if args.only:
        goldens = [g for g in goldens if g["additional_metadata"]["expect"] == args.only]
    if args.limit:
        goldens = goldens[: args.limit]

    # Real models and knowledge base; tickets in memory. The guard gets fresh limits.
    from fakes import FakeTracker

    from customer_support_agent.security import SecurityGuard
    from customer_support_agent.support_agent import agent as A
    from customer_support_agent.support_agent.utils import nodes as N
    from customer_support_agent.support_agent.utils import tools as T

    tracker = FakeTracker()
    N.issue_tracker = T.issue_tracker = A.issue_tracker = tracker
    N.security_guard = A.security_guard = SecurityGuard()
    A.cost_store = None  # count costs, but write nothing to Supabase

    print(f"Running the agent on {len(goldens)} goldens...")
    with ThreadPoolExecutor(args.workers) as pool:
        outputs = list(pool.map(lambda pair: run_agent(*pair), enumerate(goldens)))
    runs = {g["input"]: run for g, run in zip(goldens, outputs)}

    judge = OpenRouterModel(model=args.judge)
    RESULTS.mkdir(exist_ok=True)
    results = []
    for expect, make_metrics in METRICS.items():
        cases = [
            LLMTestCase(
                input=g["input"],
                actual_output=run["actual_output"],
                expected_output=g.get("expected_output"),
                context=g.get("context"),
                retrieval_context=run["retrieval_context"],
                metadata={"expect": expect, "category": g["additional_metadata"]["category"], "run": run},
            )
            for g, run in zip(goldens, outputs)
            if g["additional_metadata"]["expect"] == expect
        ]
        if not cases:
            continue
        print(f"Scoring {len(cases)} '{expect}' goldens with {args.judge}...")
        evaluation = evaluate(
            test_cases=cases,
            metrics=make_metrics(judge),
            async_config=AsyncConfig(max_concurrent=8),
            display_config=DisplayConfig(print_results=False, show_indicator=False, results_folder=str(RESULTS)),
            error_config=ErrorConfig(ignore_errors=True),
        )
        results += evaluation.test_results

    summary = summarize(results, runs, RESULTS / f"summary-{datetime.now():%Y%m%d-%H%M%S}.md")
    print("\n" + summary)


if __name__ == "__main__":
    main()
