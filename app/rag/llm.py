"""LangChain BaseChatModel providers: OpenAI-compatible ChatOpenAI and local grounded synthesizer."""

from __future__ import annotations

import asyncio
import re
from collections.abc import AsyncIterator, Iterator
from typing import Any

from langchain_core.callbacks import AsyncCallbackManagerForLLMRun, CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_openai import ChatOpenAI

from app.core.config import Settings
from app.core.exceptions import ProviderConfigurationError
from app.rag.embeddings import tokenize_terms
from app.rag.prompts import INSUFFICIENT_EVIDENCE_MARKER

_SOURCE_HEADER_RE = re.compile(r"^\[Source\s+(\d+)\s*\|[^\]]*\]\s*$", re.MULTILINE)
_QUESTION_RE = re.compile(r"<question>\s*(.*?)\s*</question>", re.DOTALL)
_CONTEXT_RE = re.compile(r"<context>\s*(.*?)\s*</context>", re.DOTALL)
_SENTENCE_SPLIT_RE = re.compile(r"(?<!^\d\.)(?<!\s\d\.)(?<=[.!?])\s+(?=[A-Z0-9\"'(])")
_NUMBERED_HEADING_LINE_RE = re.compile(r"^(?:\d+(?:\.\d+)*\.?\s+)[A-Z][^\n]{2,90}$")


def _stem_token(tok: str) -> str:
    """Lightweight suffix normalizer for local extractive term matching."""
    for suffix in ("tions", "ation", "tion", "ments", "ment", "ness", "ing", "ed", "es", "s"):
        if len(tok) > len(suffix) + 3 and tok.endswith(suffix):
            return tok[: -len(suffix)]
    return tok


def _match_query_terms(q_terms: set[str], s_terms: set[str]) -> set[str]:
    """Match sentence terms against query terms via exact, stem, and 5-char root prefix."""
    matched = set(q_terms & s_terms)
    q_stems = {_stem_token(t): t for t in q_terms}
    for st in s_terms:
        stem = _stem_token(st)
        if stem in q_stems:
            matched.add(q_stems[stem])
            continue
        if len(st) >= 6:
            for qt in q_terms:
                if len(qt) >= 6 and qt[:5] == st[:5]:
                    matched.add(qt)
    return matched


def _split_sentences(text: str) -> list[str]:
    """Split chunk prose into clean candidate sentences while separating standalone heading lines."""
    # Separate standalone heading lines (which PDF extractors often emit with a single newline)
    cleaned_lines: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            cleaned_lines.append("")
            continue
        if _NUMBERED_HEADING_LINE_RE.match(line) and not line.endswith("."):
            continue
        cleaned_lines.append(line)

    paragraphs = [
        re.sub(r"\s*\n+\s*", " ", para).strip()
        for para in re.split(r"\n\s*\n", "\n".join(cleaned_lines))
    ]
    sentences: list[str] = []
    for para in paragraphs:
        if not para:
            continue
        if len(para.split()) <= 10 and not para.endswith((".", "!", "?")):
            continue
        for part in _SENTENCE_SPLIT_RE.split(para):
            cleaned = part.strip()
            if len(cleaned) >= 15:
                sentences.append(cleaned)
    return sentences


class LocalGroundedChatModel(BaseChatModel):
    """Offline extractive grounded LangChain ChatModel for local dev and deterministic testing.

    Parses `[Source n | ...]` blocks from `<context>` and synthesizes a strictly cited answer
    from the highest-supporting sentences, or emits `INSUFFICIENT_EVIDENCE` when support is weak.
    """

    model_name: str = "local-extractive-grounded-v1"

    @property
    def _llm_type(self) -> str:
        return "local-extractive-grounded"

    @staticmethod
    def _extract_context_and_question(messages: list[BaseMessage]) -> tuple[dict[int, str], str]:
        full_human = "\n".join(
            str(msg.content) for msg in messages if getattr(msg, "type", "") == "human"
        )
        ctx_match = _CONTEXT_RE.search(full_human)
        q_match = _QUESTION_RE.search(full_human)
        context_text = ctx_match.group(1) if ctx_match else full_human
        question = q_match.group(1).strip() if q_match else ""

        sources: dict[int, str] = {}
        matches = list(_SOURCE_HEADER_RE.finditer(context_text))
        for i, match in enumerate(matches):
            src_id = int(match.group(1))
            start = match.end()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(context_text)
            sources[src_id] = context_text[start:end].strip()
        return sources, question

    def _synthesize_answer(self, messages: list[BaseMessage]) -> str:
        sources, question = self._extract_context_and_question(messages)
        if not sources or not question:
            return f"{INSUFFICIENT_EVIDENCE_MARKER}: No retrieved context was available to answer the question."

        q_terms = tokenize_terms(question, remove_stopwords=True)
        if not q_terms:
            q_terms = tokenize_terms(question, remove_stopwords=False)
        q_term_set = set(q_terms)
        q_bigrams = {(q_terms[i], q_terms[i + 1]) for i in range(len(q_terms) - 1)}

        scored_sentences: list[tuple[float, int, str, set[str]]] = []
        for src_id, body in sources.items():
            rank_bonus = 1.0 / (1.0 + 0.12 * (src_id - 1))
            for sent in _split_sentences(body):
                s_terms = tokenize_terms(sent, remove_stopwords=True)
                s_term_set = set(s_terms)
                if not s_term_set:
                    continue
                overlap = _match_query_terms(q_term_set, s_term_set)
                if not overlap:
                    continue

                s_bigrams = {(s_terms[i], s_terms[i + 1]) for i in range(len(s_terms) - 1)}
                bigram_hits = len(q_bigrams & s_bigrams)
                recall = len(overlap) / max(1, len(q_term_set))
                tech_hits = sum(1 for tok in overlap if any(ch.isdigit() for ch in tok) or len(tok) >= 7)
                score = (recall * 0.65 + min(1.0, bigram_hits * 0.25) + min(0.3, tech_hits * 0.1)) * rank_bonus
                scored_sentences.append((score, src_id, sent, overlap))

        if not scored_sentences:
            return (
                f"{INSUFFICIENT_EVIDENCE_MARKER}: The retrieved documents do not contain "
                "information matching the question."
            )

        scored_sentences.sort(key=lambda item: item[0], reverse=True)
        best_score, _, _, best_overlap = scored_sentences[0]

        min_required_terms = 2 if len(q_term_set) >= 3 else 1
        covered_query_terms: set[str] = set()
        selected: list[tuple[int, str]] = []
        seen_texts: set[str] = set()

        for score, src_id, sent, overlap in scored_sentences:
            adds_new_term = bool(overlap - covered_query_terms)
            min_ratio = 0.20 if adds_new_term else 0.45
            if selected and score < best_score * min_ratio:
                continue
            normalized_key = re.sub(r"\W+", "", sent.lower())[:90]
            if normalized_key in seen_texts:
                continue
            if not selected or adds_new_term or score >= 0.45:
                seen_texts.add(normalized_key)
                selected.append((src_id, sent))
                covered_query_terms |= overlap
            if len(selected) >= 3:
                break

        if len(covered_query_terms) < min_required_terms and best_score < 0.35:
            return (
                f"{INSUFFICIENT_EVIDENCE_MARKER}: The retrieved snippets lack sufficient specific "
                "evidence to support a strictly cited answer."
            )

        # If a specific non-stopword long/numeric term exists in query and none of the selected
        # passages match at least 35% of query terms, abstain safely.
        coverage_ratio = len(covered_query_terms) / max(1, len(q_term_set))
        if len(q_term_set) >= 4 and coverage_ratio < 0.34 and len(best_overlap) < 2:
            return (
                f"{INSUFFICIENT_EVIDENCE_MARKER}: Insufficient overlap between the question and "
                "available source passages."
            )

        cited_sentences: list[str] = []
        for src_id, sent in selected:
            clean_sent = sent.rstrip()
            if clean_sent.endswith((".", "!", "?")):
                cited_sentences.append(f"{clean_sent[:-1]} [{src_id}]{clean_sent[-1]}")
            else:
                cited_sentences.append(f"{clean_sent} [{src_id}].")

        return " ".join(cited_sentences)

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        content = self._synthesize_answer(messages)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=content))])

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        content = self._synthesize_answer(messages)
        for token in re.findall(r"\S+\s*", content):
            chunk = ChatGenerationChunk(message=AIMessageChunk(content=token))
            if run_manager:
                run_manager.on_llm_new_token(token)
            yield chunk

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        content = self._synthesize_answer(messages)
        for token in re.findall(r"\S+\s*", content):
            chunk = ChatGenerationChunk(message=AIMessageChunk(content=token))
            if run_manager:
                await run_manager.on_llm_new_token(token)
            yield chunk
            await asyncio.sleep(0)


def build_chat_model(settings: Settings) -> BaseChatModel:
    """Instantiate configured LangChain ChatModel ('local' or 'openai'-compatible)."""
    if settings.llm_provider == "local":
        return LocalGroundedChatModel()

    if not settings.openai_api_key and not settings.openai_base_url:
        raise ProviderConfigurationError(
            "LLM_PROVIDER='openai' requires OPENAI_API_KEY (or OPENAI_BASE_URL for compatible servers)."
        )

    kwargs: dict[str, Any] = {
        "model": settings.openai_chat_model,
        "api_key": settings.openai_api_key or "local-compatible",
        "temperature": settings.llm_temperature,
        "max_tokens": settings.llm_max_tokens,
        "timeout": settings.llm_timeout_seconds,
        "max_retries": 2,
    }
    if settings.openai_base_url:
        kwargs["base_url"] = settings.openai_base_url

    return ChatOpenAI(**kwargs)
