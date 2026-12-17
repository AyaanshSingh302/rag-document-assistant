"""Dense LangChain Embeddings and Sparse lexical vectorizers for hybrid Qdrant search."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter

import numpy as np
from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings

from app.core.config import Settings
from app.core.exceptions import ProviderConfigurationError

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*", re.IGNORECASE)

STOP_WORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "how",
        "in",
        "into",
        "is",
        "it",
        "its",
        "may",
        "might",
        "more",
        "must",
        "no",
        "not",
        "of",
        "on",
        "or",
        "our",
        "should",
        "such",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "to",
        "under",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
    }
)


def tokenize_terms(text: str, *, remove_stopwords: bool = True) -> list[str]:
    """Tokenize text into normalized lowercase alphanumeric/technical terms."""
    raw = [tok.lower() for tok in _TOKEN_RE.findall(text)]
    if not remove_stopwords:
        return raw
    return [tok for tok in raw if tok not in STOP_WORDS and len(tok) > 1]


def _hash_feature(feature: str) -> tuple[int, float]:
    """Hash a feature string deterministically to (index_64bit, sign)."""
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=16).digest()
    bucket = int.from_bytes(digest[:8], "little")
    sign = 1.0 if (digest[8] & 1) == 0 else -1.0
    return bucket, sign


class LocalHashEmbeddings(Embeddings):
    """Deterministic offline LangChain Embeddings using signed multi-granularity feature hashing.

    Combines word unigrams, word bigrams, and character 3-5 n-grams into an L2-normalized
    dense vector so local development, CI tests, and air-gapped environments run without API keys.
    """

    def __init__(self, dimensions: int = 384) -> None:
        self.dimensions = dimensions

    def _embed_single(self, text: str) -> list[float]:
        vec = np.zeros(self.dimensions, dtype=np.float32)
        tokens = tokenize_terms(text, remove_stopwords=True)
        if not tokens:
            tokens = tokenize_terms(text, remove_stopwords=False)
        if not tokens:
            return vec.tolist()

        counts = Counter(tokens)
        # 1. Sublinear TF-weighted unigrams
        for tok, freq in counts.items():
            weight = (1.0 + math.log(freq)) * (1.25 if any(ch.isdigit() for ch in tok) else 1.0)
            bucket, sign = _hash_feature(f"w:{tok}")
            vec[bucket % self.dimensions] += sign * weight

        # 2. Word bigrams for phrase sensitivity
        for i in range(len(tokens) - 1):
            bigram = f"bg:{tokens[i]}_{tokens[i + 1]}"
            bucket, sign = _hash_feature(bigram)
            vec[bucket % self.dimensions] += sign * 0.85

        # 3. Character n-grams for morphological resilience (encrypt / encryption)
        for tok in counts:
            if len(tok) >= 4:
                padded = f"^{tok}$"
                for n in (3, 4):
                    for j in range(len(padded) - n + 1):
                        gram = f"cg:{padded[j : j + n]}"
                        bucket, sign = _hash_feature(gram)
                        vec[bucket % self.dimensions] += sign * 0.25

        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        return vec.tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_single(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_single(text)


class SparseBM25Vectorizer:
    """Produces L2-normalized sparse lexical vectors for Qdrant's SparseVector index."""

    SPARSE_SPACE = (1 << 30) - 1  # Safe 30-bit unsigned index space for Qdrant

    def encode(self, text: str) -> tuple[list[int], list[float]]:
        tokens = tokenize_terms(text, remove_stopwords=True)
        if not tokens:
            tokens = tokenize_terms(text, remove_stopwords=False)
        if not tokens:
            return [], []

        counts = Counter(tokens)
        weights: dict[int, float] = {}

        for tok, freq in counts.items():
            # Heuristic specificity: longer & numeric/code tokens carry higher lexical weight
            specificity = 1.0 + min(len(tok), 14) / 14.0
            if any(ch.isdigit() for ch in tok) or "-" in tok or "_" in tok:
                specificity *= 1.35
            tf = 1.0 + math.log(freq)
            digest = hashlib.blake2b(f"sp:{tok}".encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest, "little") % self.SPARSE_SPACE
            weights[idx] = weights.get(idx, 0.0) + (tf * specificity)

        for i in range(len(tokens) - 1):
            bg = f"sp_bg:{tokens[i]}_{tokens[i + 1]}"
            digest = hashlib.blake2b(bg.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest, "little") % self.SPARSE_SPACE
            weights[idx] = weights.get(idx, 0.0) + 0.9

        norm = math.sqrt(sum(v * v for v in weights.values()))
        if norm <= 0.0:
            return [], []

        sorted_items = sorted(weights.items(), key=lambda pair: pair[0])
        indices = [idx for idx, _ in sorted_items]
        values = [round(val / norm, 6) for _, val in sorted_items]
        return indices, values

    def encode_batch(self, texts: list[str]) -> list[tuple[list[int], list[float]]]:
        return [self.encode(text) for text in texts]


def build_dense_embeddings(settings: Settings) -> tuple[Embeddings, int]:
    """Instantiate configured LangChain Embeddings provider and return (embedder, dimensions)."""
    if settings.embedding_provider == "local":
        return LocalHashEmbeddings(dimensions=settings.embedding_dimensions), settings.embedding_dimensions

    if not settings.openai_api_key and not settings.openai_base_url:
        raise ProviderConfigurationError(
            "EMBEDDING_PROVIDER='openai' requires OPENAI_API_KEY (or OPENAI_BASE_URL for local compatible servers)."
        )

    kwargs: dict[str, object] = {
        "model": settings.openai_embedding_model,
        "api_key": settings.openai_api_key or "local-compatible",
        "timeout": settings.llm_timeout_seconds,
    }
    if settings.openai_base_url:
        kwargs["base_url"] = settings.openai_base_url
    if settings.openai_embedding_model.startswith("text-embedding-3") and settings.embedding_dimensions:
        kwargs["dimensions"] = settings.embedding_dimensions

    embedder = OpenAIEmbeddings(**kwargs)  # type: ignore[arg-type]
    return embedder, settings.embedding_dimensions
