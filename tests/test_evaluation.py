from pathlib import Path

import pytest

from climate_rag.evaluation import (
    GoldenExample,
    LLMJudge,
    evaluate_answers,
    evaluate_retrieval,
    evidence_recall,
    load_golden_set,
    reciprocal_rank,
    summarize,
)
from climate_rag.index import Retriever
from climate_rag.models import Chunk, SearchResult
from climate_rag.rag import SimpleRAG
from tests.fakes import FakeLLM, text_response


def results_for(*pages: tuple[str, int]) -> list[SearchResult]:
    return [SearchResult(Chunk(f"{s}:p{p}:c0", s, p, "text"), 1.0) for s, p in pages]


EXAMPLE = GoldenExample(
    id="footprint",
    question="What is the carbon footprint of France?",
    reference_answer="9 tonnes per person.",
    expected_pages=[("stats", 5)],
)


def test_evidence_recall_counts_expected_pages_found() -> None:
    expected = [("a", 1), ("b", 2)]

    assert evidence_recall(expected, results_for(("a", 1), ("c", 3))) == 0.5
    assert evidence_recall(expected, results_for(("b", 2), ("a", 1))) == 1.0


def test_reciprocal_rank_rewards_relevant_results_first() -> None:
    expected = [("a", 1)]

    assert reciprocal_rank(expected, results_for(("a", 1), ("c", 3))) == 1.0
    assert reciprocal_rank(expected, results_for(("c", 3), ("a", 1))) == 0.5
    assert reciprocal_rank(expected, results_for(("c", 3))) == 0.0


def test_retrieval_evaluation_on_the_toy_corpus(retriever: Retriever) -> None:
    [scores] = evaluate_retrieval({"hashing": retriever}, [EXAMPLE], k=2)

    assert scores.recall == 1.0
    assert scores.mrr == 1.0


@pytest.mark.parametrize(
    ("judge_output", "expected"),
    [
        ('{"correct": true, "reason": "Same number."}', True),
        ('```json\n{"correct": false, "reason": "Wrong number."}\n```', False),
        ("I cannot grade this.", False),
    ],
)
def test_judge_parses_its_verdict(judge_output: str, expected: bool) -> None:
    judge = LLMJudge(FakeLLM([text_response(judge_output)]))

    correct, _ = judge.grade(EXAMPLE, "9 t [1]")

    assert correct is expected


def test_end_to_end_answer_evaluation(retriever: Retriever) -> None:
    assistant = SimpleRAG(retriever, FakeLLM([text_response("9 t per person [1].")]), k=2)
    judge = LLMJudge(FakeLLM([text_response('{"correct": true, "reason": "ok"}')]))

    results = evaluate_answers([assistant], [EXAMPLE], judge)
    [summary] = summarize(results)

    assert summary.accuracy == 1.0
    assert summary.evidence_recall == 1.0
    assert summary.citation_rate == 1.0
    assert summary.avg_llm_calls == 1


def test_golden_set_is_well_formed() -> None:
    examples = load_golden_set(Path("eval/golden_set.jsonl"))

    assert len(examples) >= 15
    assert len({example.id for example in examples}) == len(examples)
    assert any(not example.expected_pages for example in examples)  # an unanswerable question
