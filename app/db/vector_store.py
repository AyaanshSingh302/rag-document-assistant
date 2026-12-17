"""Qdrant vector store repository supporting dense + sparse hybrid indexing and metadata filtering."""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from typing import Any

from langchain_core.documents import Document
from qdrant_client import QdrantClient, models

from app.core.config import Settings
from app.core.exceptions import VectorStoreError
from app.models.schemas import ChunkPreview, MetadataFilter

logger = logging.getLogger(__name__)

_DISTANCE_MAP: dict[str, models.Distance] = {
    "cosine": models.Distance.COSINE,
    "dot": models.Distance.DOT,
    "euclid": models.Distance.EUCLID,
}


@dataclass(slots=True)
class VectorSearchHit:
    """Single point returned from Qdrant vector/sparse search."""

    point_id: str
    score: float
    payload: dict[str, Any]
    dense_vector: list[float] | None = None


class QdrantVectorRepository:
    """Manages Qdrant collection lifecycle, hybrid upserts, filtered queries, and deletions."""

    DENSE_VECTOR_NAME = "dense"
    SPARSE_VECTOR_NAME = "sparse"

    def __init__(self, settings: Settings, vector_size: int) -> None:
        self._settings = settings
        self._collection = settings.qdrant_collection_name
        self._vector_size = vector_size
        self._client = self._create_client(settings)
        self.ensure_collection(vector_size)

    @staticmethod
    def _create_client(settings: Settings) -> QdrantClient:
        try:
            if settings.qdrant_mode == "memory":
                return QdrantClient(":memory:")
            if settings.qdrant_mode == "local":
                settings.qdrant_path.mkdir(parents=True, exist_ok=True)
                return QdrantClient(path=str(settings.qdrant_path))
            return QdrantClient(
                url=settings.qdrant_url,
                api_key=settings.qdrant_api_key,
                timeout=30.0,
            )
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to initialize Qdrant client in '{settings.qdrant_mode}' mode: {exc}"
            ) from exc

    def ensure_collection(self, vector_size: int) -> None:
        """Create collection with named dense + sparse vectors if absent, and validate dimensions."""
        try:
            if not self._client.collection_exists(self._collection):
                distance = _DISTANCE_MAP[self._settings.qdrant_distance]
                self._client.create_collection(
                    collection_name=self._collection,
                    vectors_config={
                        self.DENSE_VECTOR_NAME: models.VectorParams(
                            size=vector_size,
                            distance=distance,
                        )
                    },
                    sparse_vectors_config={
                        self.SPARSE_VECTOR_NAME: models.SparseVectorParams()
                    },
                )
                logger.info(
                    "Created Qdrant collection",
                    extra={
                        "collection": self._collection,
                        "vector_size": vector_size,
                        "mode": self._settings.qdrant_mode,
                    },
                )
                return

            info = self._client.get_collection(self._collection)
            vectors_cfg = info.config.params.vectors
            existing_size: int | None = None
            if isinstance(vectors_cfg, dict) and self.DENSE_VECTOR_NAME in vectors_cfg:
                existing_size = vectors_cfg[self.DENSE_VECTOR_NAME].size
            elif hasattr(vectors_cfg, "size"):
                existing_size = vectors_cfg.size

            if existing_size is not None and existing_size != vector_size:
                raise VectorStoreError(
                    (
                        f"Qdrant collection '{self._collection}' expects dense vector dimension "
                        f"{existing_size}, but configured embedder produces {vector_size}. "
                        "Use a new QDRANT_COLLECTION_NAME or match EMBEDDING_DIMENSIONS."
                    ),
                    details={
                        "collection": self._collection,
                        "expected_dimension": existing_size,
                        "configured_dimension": vector_size,
                    },
                )
        except VectorStoreError:
            raise
        except Exception as exc:
            raise VectorStoreError(f"Failed to verify Qdrant collection: {exc}") from exc

    @staticmethod
    def build_point_id(document_id: str, chunk_index: int) -> str:
        """Deterministic UUID5 point ID so chunk upserts are idempotent."""
        return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{document_id}:{chunk_index}"))

    @staticmethod
    def build_filter(filters: MetadataFilter | None) -> models.Filter | None:
        """Convert API metadata filters into Qdrant Filter conditions."""
        if filters is None:
            return None

        must: list[models.Condition] = []
        if filters.document_ids:
            must.append(
                models.FieldCondition(
                    key="document_id",
                    match=models.MatchAny(any=filters.document_ids),
                )
            )
        if filters.filenames:
            must.append(
                models.FieldCondition(
                    key="filename",
                    match=models.MatchAny(any=filters.filenames),
                )
            )
        if filters.namespace:
            must.append(
                models.FieldCondition(
                    key="namespace",
                    match=models.MatchValue(value=filters.namespace),
                )
            )
        if filters.page_numbers:
            must.append(
                models.FieldCondition(
                    key="page_number",
                    match=models.MatchAny(any=filters.page_numbers),
                )
            )
        if filters.tags:
            for tag_key, tag_val in filters.tags.items():
                must.append(
                    models.FieldCondition(
                        key=f"tags.{tag_key}",
                        match=models.MatchValue(value=tag_val),
                    )
                )

        return models.Filter(must=must) if must else None

    def upsert_chunks(
        self,
        chunks: list[Document],
        dense_vectors: list[list[float]],
        sparse_vectors: list[tuple[list[int], list[float]]],
        *,
        batch_size: int = 64,
    ) -> int:
        """Index chunk payloads alongside dense and sparse vectors in Qdrant."""
        if not chunks:
            return 0
        if len(chunks) != len(dense_vectors) or len(chunks) != len(sparse_vectors):
            raise ValueError("Chunks, dense_vectors, and sparse_vectors lengths must match.")

        points: list[models.PointStruct] = []
        for chunk, dense, (sp_idx, sp_vals) in zip(chunks, dense_vectors, sparse_vectors, strict=True):
            meta = dict(chunk.metadata)
            document_id = str(meta["document_id"])
            chunk_index = int(meta["chunk_index"])
            point_id = self.build_point_id(document_id, chunk_index)
            payload = {
                "chunk_id": point_id,
                "document_id": document_id,
                "filename": str(meta["filename"]),
                "page_number": int(meta["page_number"]),
                "chunk_index": chunk_index,
                "char_start": int(meta["char_start"]),
                "char_end": int(meta["char_end"]),
                "section_title": meta.get("section_title"),
                "token_count": int(meta.get("token_count", 0)),
                "namespace": str(meta.get("namespace", "default")),
                "tags": dict(meta.get("tags") or {}),
                "sha256": str(meta.get("sha256", "")),
                "text": chunk.page_content,
            }
            points.append(
                models.PointStruct(
                    id=point_id,
                    vector={
                        self.DENSE_VECTOR_NAME: dense,
                        self.SPARSE_VECTOR_NAME: models.SparseVector(
                            indices=sp_idx,
                            values=sp_vals,
                        ),
                    },
                    payload=payload,
                )
            )

        try:
            for start in range(0, len(points), batch_size):
                self._client.upsert(
                    collection_name=self._collection,
                    points=points[start : start + batch_size],
                    wait=True,
                )
            return len(points)
        except Exception as exc:
            raise VectorStoreError(f"Failed to upsert chunks into Qdrant: {exc}") from exc

    def search_dense(
        self,
        query_vector: list[float],
        *,
        limit: int,
        filters: MetadataFilter | None = None,
        with_vectors: bool = True,
    ) -> list[VectorSearchHit]:
        """Execute dense semantic similarity search in Qdrant."""
        try:
            response = self._client.query_points(
                collection_name=self._collection,
                query=query_vector,
                using=self.DENSE_VECTOR_NAME,
                query_filter=self.build_filter(filters),
                limit=limit,
                with_payload=True,
                with_vectors=[self.DENSE_VECTOR_NAME] if with_vectors else False,
            )
            return self._parse_points(response.points)
        except Exception as exc:
            raise VectorStoreError(f"Qdrant dense search failed: {exc}") from exc

    def search_sparse(
        self,
        indices: list[int],
        values: list[float],
        *,
        limit: int,
        filters: MetadataFilter | None = None,
        with_vectors: bool = True,
    ) -> list[VectorSearchHit]:
        """Execute sparse lexical vector search in Qdrant."""
        if not indices:
            return []
        try:
            response = self._client.query_points(
                collection_name=self._collection,
                query=models.SparseVector(indices=indices, values=values),
                using=self.SPARSE_VECTOR_NAME,
                query_filter=self.build_filter(filters),
                limit=limit,
                with_payload=True,
                with_vectors=[self.DENSE_VECTOR_NAME] if with_vectors else False,
            )
            return self._parse_points(response.points)
        except Exception as exc:
            raise VectorStoreError(f"Qdrant sparse search failed: {exc}") from exc

    @classmethod
    def _parse_points(cls, points: list[models.ScoredPoint]) -> list[VectorSearchHit]:
        hits: list[VectorSearchHit] = []
        for point in points:
            dense_vec: list[float] | None = None
            if isinstance(point.vector, dict) and cls.DENSE_VECTOR_NAME in point.vector:
                raw_vec = point.vector[cls.DENSE_VECTOR_NAME]
                if isinstance(raw_vec, list):
                    dense_vec = [float(x) for x in raw_vec]
            hits.append(
                VectorSearchHit(
                    point_id=str(point.id),
                    score=float(point.score or 0.0),
                    payload=dict(point.payload or {}),
                    dense_vector=dense_vec,
                )
            )
        return hits

    def list_document_chunks(
        self,
        document_id: str,
        *,
        limit: int = 100,
        offset: int = 0,
    ) -> list[ChunkPreview]:
        """Retrieve stored chunks for a document ordered deterministically by chunk_index."""
        try:
            flt = models.Filter(
                must=[
                    models.FieldCondition(
                        key="document_id",
                        match=models.MatchValue(value=document_id),
                    )
                ]
            )
            previews: list[ChunkPreview] = []
            next_offset: Any = None
            while True:
                records, next_offset = self._client.scroll(
                    collection_name=self._collection,
                    scroll_filter=flt,
                    limit=256,
                    offset=next_offset,
                    with_payload=True,
                    with_vectors=False,
                )
                for pt in records:
                    if not pt.payload:
                        continue
                    previews.append(
                        ChunkPreview(
                            chunk_id=str(pt.id),
                            document_id=str(pt.payload["document_id"]),
                            filename=str(pt.payload["filename"]),
                            page_number=int(pt.payload["page_number"]),
                            chunk_index=int(pt.payload["chunk_index"]),
                            char_start=int(pt.payload["char_start"]),
                            char_end=int(pt.payload["char_end"]),
                            section_title=pt.payload.get("section_title"),
                            token_count=int(pt.payload.get("token_count", 0)),
                            text=str(pt.payload["text"]),
                            namespace=str(pt.payload.get("namespace", "default")),
                            tags=dict(pt.payload.get("tags") or {}),
                        )
                    )
                if next_offset is None or len(previews) >= 5000:
                    break
            previews.sort(key=lambda item: item.chunk_index)
            return previews[offset : offset + limit]
        except Exception as exc:
            raise VectorStoreError(f"Failed to list chunks for '{document_id}': {exc}") from exc

    def delete_document(self, document_id: str) -> None:
        """Delete all vector points belonging to document_id."""
        try:
            self._client.delete(
                collection_name=self._collection,
                points_selector=models.FilterSelector(
                    filter=models.Filter(
                        must=[
                            models.FieldCondition(
                                key="document_id",
                                match=models.MatchValue(value=document_id),
                            )
                        ]
                    )
                ),
                wait=True,
            )
        except Exception as exc:
            raise VectorStoreError(f"Failed to delete vectors for '{document_id}': {exc}") from exc

    def count_vectors(self) -> int:
        try:
            return int(self._client.count(collection_name=self._collection, exact=True).count)
        except Exception:
            return 0

    def ping(self) -> bool:
        try:
            return bool(self._client.collection_exists(self._collection))
        except Exception:
            return False

    def close(self) -> None:
        try:
            self._client.close()
        except Exception:
            pass
