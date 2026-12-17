"""Strict post-generation citation parsing, faithfulness scoring, and abstention enforcement."""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.core.config import Settings
from app.models.schemas import Citation, VerificationReport
from app.rag.embeddings import tokenize_terms
from app.rag.prompts import INSUFFICIENT_EVIDENCE_MARKER
from app.rag.retriever import RankedChunk

# Matches `[1]`, `[1, 2]`, `[Source 1]`
_BRACKET_GROUP_RE = re.compile(r"\[(?:Source\s+)?(\d+(?:\s*,\s*\d+)*)\]")
_SINGLE_CIT_RE = re.compile(r"\[(\d+)\]")
_SENTENCE_BOUNDARY_RE = re.compile(
    r"(?<!^\d\.)(?<!\s\d\.)(?<!\b[A-Z]\.)(?<=[.!?])\s+(?=[A-Z0-9\"'(])"
)
_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?%?\b")


@dataclass(slots=True)
class VerifiedAnswer:
    """Result of strict citation verification and grounding checks."""

    answer: str
    citations: list[Citation]
    verification: VerificationReport


def _extract_quote_excerpt(chunk_text: str, reference_text: str, max_chars: int = 280) -> str:
    """Pick the most relevant sentence/window from chunk_text for the citation payload."""
    clean_chunk = re.sub(r"\s+", " ", chunk_text).strip()
    if len(clean_chunk) <= max_chars:
        return clean_chunk

    ref_terms = set(tokenize_terms(reference_text, remove_stopwords=True))
    sentences = re.split(r"(?<=[.!?])\s+", clean_chunk)
    best_sentence = clean_chunk[:max_chars].rsplit(" ", 1)[0] + "..."
    best_score = -1

    for sent in sentences:
        if len(sent) < 20:
            continue
        s_terms = set(tokenize_terms(sent, remove_stopwords=True))
        overlap = len(ref_terms & s_terms)
        if overlap > best_score:
            best_score = overlap
            best_sentence = sent

    if len(best_sentence) <= max_chars:
        return best_sentence
    return best_sentence[: max_chars - 3].rsplit(" ", 1)[0] + "..."


def _split_answer_sentences(answer: str) -> list[str]:
    """Split generated answer into sentences without breaking decimals or section numbers."""
    text = re.sub(r"\s+", " ", answer).strip()
    if not text:
        return []
    parts = _SENTENCE_BOUNDARY_RE.split(text)
    return [part.strip() for part in parts if part.strip()]


class CitationVerifier:
    """Validates inline `[n]` citations, strips hallucinated markers, and enforces grounding."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    @staticmethod
    def normalize_citations(text: str) -> str:
        """Expand `[1, 2]` or `[Source 1]` into canonical `[1][2]` markers."""

        def _replace(match: re.Match[str]) -> str:
            nums = [part.strip() for part in match.group(1).split(",") if part.strip().isdigit()]
            return "".join(f"[{num}]" for num in nums)

        return _BRACKET_GROUP_RE.sub(_replace, text)

    def build_abstention(self, warning: str | None = None) -> VerifiedAnswer:
        """Return a standardized strict abstention outcome."""
        warnings = [warning] if warning else []
        return VerifiedAnswer(
            answer=self._settings.abstention_message,
            citations=[],
            verification=VerificationReport(
                grounded=False,
                abstained=True,
                citation_coverage=0.0,
                faithfulness_score=0.0,
                valid_citation_ids=[],
                removed_invalid_citations=[],
                uncited_sentence_count=0,
                warnings=warnings,
            ),
        )

    def verify(
        self,
        raw_answer: str,
        chunks: list[RankedChunk],
        *,
        strict_citations: bool | None = None,
    ) -> VerifiedAnswer:
        """Verify LLM output against retrieved chunks and return enriched Citation objects."""
        strict = (
            self._settings.strict_citation_mode
            if strict_citations is None
            else strict_citations
        )

        cleaned = raw_answer.strip()
        if not cleaned or cleaned.upper().startswith(INSUFFICIENT_EVIDENCE_MARKER):
            reason = (
                cleaned.split(":", 1)[1].strip()
                if ":" in cleaned
                else "Model indicated insufficient context evidence."
            )
            return self.build_abstention(warning=reason or None)

        if not chunks:
            return self.build_abstention(warning="No retrieved chunks available to ground answer.")

        normalized = self.normalize_citations(cleaned)
        max_cid = len(chunks)
        removed_invalid: list[int] = []
        valid_ordered: list[int] = []
        seen_valid: set[int] = set()

        def _filter_marker(match: re.Match[str]) -> str:
            cid = int(match.group(1))
            if 1 <= cid <= max_cid:
                if cid not in seen_valid:
                    seen_valid.add(cid)
                    valid_ordered.append(cid)
                return match.group(0)
            if cid not in removed_invalid:
                removed_invalid.append(cid)
            return ""

        sanitized_answer = _SINGLE_CIT_RE.sub(_filter_marker, normalized)
        sanitized_answer = re.sub(r"[ \t]{2,}", " ", sanitized_answer)
        sanitized_answer = re.sub(r"\s+([.,!?;:])", r"\1", sanitized_answer).strip()

        warnings: list[str] = []
        if removed_invalid:
            warnings.append(
                f"Stripped hallucinated/out-of-range citation marker(s): {removed_invalid}"
            )

        sentences = _split_answer_sentences(sanitized_answer)
        substantive_sentences = [
            sent for sent in sentences if len(tokenize_terms(sent, remove_stopwords=False)) >= 4
        ]
        if not substantive_sentences and sentences:
            substantive_sentences = sentences

        cited_sentences_count = 0
        uncited_sentence_count = 0
        sentence_faithfulness: list[float] = []
        cid_to_citing_text: dict[int, list[str]] = {cid: [] for cid in valid_ordered}

        for sent in substantive_sentences:
            cids = [int(x) for x in _SINGLE_CIT_RE.findall(sent)]
            if not cids:
                uncited_sentence_count += 1
                continue
            cited_sentences_count += 1
            sent_plain = _SINGLE_CIT_RE.sub("", sent).strip()
            for cid in cids:
                cid_to_citing_text.setdefault(cid, []).append(sent_plain)

            # Check lexical + numeric grounding against the union of cited chunks
            cited_corpus = " ".join(chunks[cid - 1].text for cid in cids)
            sent_terms = set(tokenize_terms(sent_plain, remove_stopwords=True))
            corpus_terms = set(tokenize_terms(cited_corpus, remove_stopwords=True))
            if sent_terms:
                overlap_ratio = len(sent_terms & corpus_terms) / len(sent_terms)
            else:
                overlap_ratio = 1.0

            sent_nums = set(_NUMBER_RE.findall(sent_plain))
            corpus_nums = set(_NUMBER_RE.findall(cited_corpus))
            unverified_nums = sent_nums - corpus_nums
            if unverified_nums:
                warnings.append(
                    f"Sentence includes numeric token(s) {sorted(unverified_nums)} not verbatim in cited chunk(s)."
                )
                overlap_ratio *= 0.75

            sentence_faithfulness.append(min(1.0, overlap_ratio))

        total_sub = max(1, len(substantive_sentences))
        citation_coverage = round(cited_sentences_count / total_sub, 4)
        faithfulness_score = (
            round(sum(sentence_faithfulness) / len(sentence_faithfulness), 4)
            if sentence_faithfulness
            else 0.0
        )

        if uncited_sentence_count > 0:
            warnings.append(f"{uncited_sentence_count} sentence(s) lacked inline citations.")

        # Strict citation guardrail checks
        if strict:
            if self._settings.require_inline_citations and not valid_ordered:
                warnings.append(
                    "Strict citation guardrail blocked response: no valid inline citations were found."
                )
                return VerifiedAnswer(
                    answer=self._settings.abstention_message,
                    citations=[],
                    verification=VerificationReport(
                        grounded=False,
                        abstained=True,
                        citation_coverage=0.0,
                        faithfulness_score=0.0,
                        valid_citation_ids=[],
                        removed_invalid_citations=removed_invalid,
                        uncited_sentence_count=uncited_sentence_count,
                        warnings=warnings,
                    ),
                )
            if citation_coverage < 0.5:
                warnings.append(
                    f"Strict citation guardrail blocked response: citation coverage ({citation_coverage:.2f}) < 0.50."
                )
                return VerifiedAnswer(
                    answer=self._settings.abstention_message,
                    citations=[],
                    verification=VerificationReport(
                        grounded=False,
                        abstained=True,
                        citation_coverage=citation_coverage,
                        faithfulness_score=faithfulness_score,
                        valid_citation_ids=valid_ordered,
                        removed_invalid_citations=removed_invalid,
                        uncited_sentence_count=uncited_sentence_count,
                        warnings=warnings,
                    ),
                )
            if faithfulness_score < self._settings.min_faithfulness_score:
                warnings.append(
                    f"Strict citation guardrail blocked response: faithfulness score ({faithfulness_score:.2f}) "
                    f"< {self._settings.min_faithfulness_score:.2f}."
                )
                return VerifiedAnswer(
                    answer=self._settings.abstention_message,
                    citations=[],
                    verification=VerificationReport(
                        grounded=False,
                        abstained=True,
                        citation_coverage=citation_coverage,
                        faithfulness_score=faithfulness_score,
                        valid_citation_ids=valid_ordered,
                        removed_invalid_citations=removed_invalid,
                        uncited_sentence_count=uncited_sentence_count,
                        warnings=warnings,
                    ),
                )

        citations: list[Citation] = []
        for cid in valid_ordered:
            chunk = chunks[cid - 1]
            ref_text = " ".join(cid_to_citing_text.get(cid) or [sanitized_answer])
            citations.append(
                Citation(
                    citation_id=cid,
                    document_id=chunk.document_id,
                    filename=chunk.filename,
                    page_number=chunk.page_number,
                    chunk_index=chunk.chunk_index,
                    section_title=chunk.section_title,
                    score=chunk.score,
                    quote_excerpt=_extract_quote_excerpt(chunk.text, ref_text),
                    char_start=chunk.char_start,
                    char_end=chunk.char_end,
                )
            )

        grounded = bool(valid_ordered) and faithfulness_score >= self._settings.min_faithfulness_score
        return VerifiedAnswer(
            answer=sanitized_answer,
            citations=citations,
            verification=VerificationReport(
                grounded=grounded,
                abstained=False,
                citation_coverage=citation_coverage,
                faithfulness_score=faithfulness_score,
                valid_citation_ids=valid_ordered,
                removed_invalid_citations=removed_invalid,
                uncited_sentence_count=uncited_sentence_count,
                warnings=warnings,
            ),
        )
