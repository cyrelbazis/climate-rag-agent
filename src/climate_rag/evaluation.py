"""Evaluation on a golden set.

Two levels, deliberately separated:
- retrieval metrics (evidence recall, MRR): deterministic, free, no LLM involved;
- answer correctness: graded by an LLM-as-judge against a reference answer.
"""

import json
import re
import statistics
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from climate_rag.index import Retriever
from climate_rag.llm import LLMClient
from climate_rag.models import SearchResult
from climate_rag.rag import Answer, Assistant

PageRef = tuple[str, int]  # (source_id, page)


@dataclass(frozen=True)
class GoldenExample:
    id: str
    question: str
    reference_answer: str
    expected_pages: list[PageRef]  # empty when the corpus does not contain the answer


def load_golden_set(path: Path) -> list[GoldenExample]:
    examples = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            data = json.loads(line)
            data["expected_pages"] = [(source, page) for source, page in data["expected_pages"]]
            examples.append(GoldenExample(**data))
    return examples


# --- Retrieval metrics -------------------------------------------------------------------------


def evidence_recall(expected: Sequence[PageRef], retrieved: Sequence[SearchResult]) -> float:
    """Fraction of the expected pages found among the retrieved chunks."""
    pages = {(result.chunk.source_id, result.chunk.page) for result in retrieved}
    return sum(page in pages for page in expected) / len(expected)


def reciprocal_rank(expected: Sequence[PageRef], retrieved: Sequence[SearchResult]) -> float:
    """1 / rank of the first relevant chunk (0 if none): rewards putting evidence first."""
    for rank, result in enumerate(retrieved, start=1):
        if (result.chunk.source_id, result.chunk.page) in expected:
            return 1 / rank
    return 0.0


@dataclass(frozen=True)
class RetrievalScores:
    retriever: str
    k: int
    recall: float
    mrr: float


def evaluate_retrieval(
    retrievers: dict[str, Retriever], examples: Sequence[GoldenExample], k: int
) -> list[RetrievalScores]:
    """Compare retrievers (e.g. lexical baseline vs embeddings) on the answerable examples."""
    answerable = [example for example in examples if example.expected_pages]
    scores = []
    for name, retriever in retrievers.items():
        recalls, ranks = [], []
        for example in answerable:
            retrieved = retriever.retrieve(example.question, k)
            recalls.append(evidence_recall(example.expected_pages, retrieved))
            ranks.append(reciprocal_rank(example.expected_pages, retrieved))
        scores.append(RetrievalScores(name, k, statistics.mean(recalls), statistics.mean(ranks)))
    return scores


# --- Answer quality (LLM-as-judge) -------------------------------------------------------------

JUDGE_PROMPT = """\
You are grading an assistant that answers climate questions from documents.

Question: {question}
Reference answer: {reference}
Assistant answer: {answer}

Is the assistant answer correct and consistent with the reference? Rounding, different wording \
and extra correct details are fine; a wrong or missing key number is not. If the reference says \
the information is not available, the answer is correct only if it says so without inventing one.

Reply with JSON only: {{"correct": true or false, "reason": "<one short sentence>"}}"""

_JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)


class LLMJudge:
    def __init__(self, llm: LLMClient):
        self.llm = llm

    def grade(self, example: GoldenExample, answer: str) -> tuple[bool, str]:
        prompt = JUDGE_PROMPT.format(
            question=example.question, reference=example.reference_answer, answer=answer
        )
        response = self.llm.chat([{"role": "user", "content": prompt}])
        match = _JSON_OBJECT.search(response.content)
        try:
            verdict = json.loads(match.group(0)) if match else {}
        except json.JSONDecodeError:
            verdict = {}
        return bool(verdict.get("correct", False)), str(verdict.get("reason", response.content))


@dataclass(frozen=True)
class ExampleResult:
    example_id: str
    assistant: str
    correct: bool
    judge_reason: str
    evidence_recall: float | None  # None for unanswerable questions
    has_citation: bool
    llm_calls: int
    total_tokens: int
    latency_seconds: float
    answer: str


def evaluate_answers(
    assistants: Sequence[Assistant],
    examples: Sequence[GoldenExample],
    judge: LLMJudge,
    on_result: Callable[[ExampleResult], None] | None = None,
) -> list[ExampleResult]:
    results = []
    for example in examples:
        for assistant in assistants:
            answer = assistant.ask(example.question)
            correct, reason = judge.grade(example, answer.text)
            result = _to_result(example, assistant.name, answer, correct, reason)
            results.append(result)
            if on_result:
                on_result(result)
    return results


def _to_result(
    example: GoldenExample, assistant: str, answer: Answer, correct: bool, reason: str
) -> ExampleResult:
    recall = (
        evidence_recall(example.expected_pages, answer.sources) if example.expected_pages else None
    )
    return ExampleResult(
        example_id=example.id,
        assistant=assistant,
        correct=correct,
        judge_reason=reason,
        evidence_recall=recall,
        has_citation=bool(answer.cited_numbers),
        llm_calls=answer.usage.calls,
        total_tokens=answer.usage.total_tokens,
        latency_seconds=answer.latency_seconds,
        answer=answer.text,
    )


@dataclass(frozen=True)
class Summary:
    assistant: str
    n: int
    accuracy: float
    evidence_recall: float
    citation_rate: float
    avg_llm_calls: float
    avg_tokens: float
    avg_latency_seconds: float


def summarize(results: Sequence[ExampleResult]) -> list[Summary]:
    summaries = []
    for name in dict.fromkeys(result.assistant for result in results):
        rows = [result for result in results if result.assistant == name]
        recalls = [row.evidence_recall for row in rows if row.evidence_recall is not None]
        summaries.append(
            Summary(
                assistant=name,
                n=len(rows),
                accuracy=statistics.mean(row.correct for row in rows),
                evidence_recall=statistics.mean(recalls) if recalls else 0.0,
                citation_rate=statistics.mean(row.has_citation for row in rows),
                avg_llm_calls=statistics.mean(row.llm_calls for row in rows),
                avg_tokens=statistics.mean(row.total_tokens for row in rows),
                avg_latency_seconds=statistics.mean(row.latency_seconds for row in rows),
            )
        )
    return summaries


def save_results(results: Sequence[ExampleResult], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "summary": [asdict(summary) for summary in summarize(results)],
        "results": [asdict(result) for result in results],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
