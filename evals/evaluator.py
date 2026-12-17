"""Automated RAG evaluation harness measuring retrieval, citation quality, and abstention."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.models.schemas import QueryRequest
from app.services.query import QueryService


@dataclass(slots=True)
class EvalCaseResult:
    case_id: str
    query: str
    should_abstain: bool
    abstained: bool
    grounded: bool
    context_recall: float
    citation_precision: float
    term_recall: float
    citation_coverage: float
    faithfulness_score: float
    total_ms: float
    passed: bool


@dataclass(slots=True)
class EvalSummary:
    total_cases: int
    passed_cases: int
    answerable_grounded_rate: float
    abstention_accuracy: float
    avg_context_recall: float
    avg_citation_precision: float
    avg_term_recall: float
    avg_citation_coverage: float
    avg_faithfulness: float
    avg_latency_ms: float
    cases: list[EvalCaseResult]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_cases": self.total_cases,
            "passed_cases": self.passed_cases,
            "pass_rate": round(self.passed_cases / max(1, self.total_cases), 4),
            "answerable_grounded_rate": self.answerable_grounded_rate,
            "abstention_accuracy": self.abstention_accuracy,
            "avg_context_recall": self.avg_context_recall,
            "avg_citation_precision": self.avg_citation_precision,
            "avg_term_recall": self.avg_term_recall,
            "avg_citation_coverage": self.avg_citation_coverage,
            "avg_faithfulness": self.avg_faithfulness,
            "avg_latency_ms": self.avg_latency_ms,
            "cases": [
                {
                    "case_id": c.case_id,
                    "should_abstain": c.should_abstain,
                    "abstained": c.abstained,
                    "grounded": c.grounded,
                    "context_recall": c.context_recall,
                    "citation_precision": c.citation_precision,
                    "term_recall": c.term_recall,
                    "citation_coverage": c.citation_coverage,
                    "faithfulness_score": c.faithfulness_score,
                    "total_ms": c.total_ms,
                    "passed": c.passed,
                }
                for c in self.cases
            ],
        }


def load_eval_dataset(path: Path) -> list[dict[str, Any]]:
    return list(json.loads(path.read_text(encoding="utf-8")))


async def run_evaluation(
    query_service: QueryService,
    dataset: list[dict[str, Any]],
) -> EvalSummary:
    """Execute evaluation cases against QueryService and compute aggregate RAG metrics."""
    results: list[EvalCaseResult] = []

    for item in dataset:
        case_id = str(item["id"])
        query = str(item["query"])
        should_abstain = bool(item.get("should_abstain", False))
        expected_sources = {
            (str(src["filename"]), int(src["page_number"]))
            for src in item.get("expected_sources", [])
        }
        expected_terms = [str(term) for term in item.get("expected_terms", [])]

        response = await query_service.answer_query(
            QueryRequest(query=query, include_context=True),
            request_id=f"eval-{case_id}",
        )

        retrieved_pairs = {
            (chunk.filename, chunk.page_number)
            for chunk in (response.context_chunks or [])
        }
        cited_pairs = {
            (cit.filename, cit.page_number)
            for cit in response.citations
        }

        if expected_sources:
            context_recall = len(expected_sources & retrieved_pairs) / len(expected_sources)
            if cited_pairs:
                citation_precision = len(expected_sources & cited_pairs) / len(cited_pairs)
            else:
                citation_precision = 0.0
        else:
            context_recall = 1.0 if should_abstain else 0.0
            citation_precision = 1.0 if (should_abstain and not cited_pairs) else 0.0

        lower_answer = response.answer.lower()
        if expected_terms:
            matched = sum(1 for t in expected_terms if t.lower() in lower_answer)
            term_recall = matched / len(expected_terms)
        else:
            term_recall = 1.0 if should_abstain else 0.0

        if should_abstain:
            passed = response.abstained and not response.citations
        else:
            passed = (
                not response.abstained
                and response.grounded
                and context_recall > 0.0
                and citation_precision > 0.0
                and term_recall >= 0.5
            )

        results.append(
            EvalCaseResult(
                case_id=case_id,
                query=query,
                should_abstain=should_abstain,
                abstained=response.abstained,
                grounded=response.grounded,
                context_recall=round(context_recall, 4),
                citation_precision=round(citation_precision, 4),
                term_recall=round(term_recall, 4),
                citation_coverage=response.verification.citation_coverage,
                faithfulness_score=response.verification.faithfulness_score,
                total_ms=response.latency.total_ms,
                passed=passed,
            )
        )

    answerable = [r for r in results if not r.should_abstain]
    unanswerable = [r for r in results if r.should_abstain]

    return EvalSummary(
        total_cases=len(results),
        passed_cases=sum(1 for r in results if r.passed),
        answerable_grounded_rate=round(
            sum(1 for r in answerable if r.grounded and not r.abstained) / max(1, len(answerable)),
            4,
        ),
        abstention_accuracy=round(
            sum(1 for r in unanswerable if r.abstained and not r.grounded)
            / max(1, len(unanswerable)),
            4,
        ),
        avg_context_recall=round(
            sum(r.context_recall for r in answerable) / max(1, len(answerable)), 4
        ),
        avg_citation_precision=round(
            sum(r.citation_precision for r in answerable) / max(1, len(answerable)), 4
        ),
        avg_term_recall=round(
            sum(r.term_recall for r in answerable) / max(1, len(answerable)), 4
        ),
        avg_citation_coverage=round(
            sum(r.citation_coverage for r in answerable) / max(1, len(answerable)), 4
        ),
        avg_faithfulness=round(
            sum(r.faithfulness_score for r in answerable) / max(1, len(answerable)), 4
        ),
        avg_latency_ms=round(
            sum(r.total_ms for r in results) / max(1, len(results)), 2
        ),
        cases=results,
    )
