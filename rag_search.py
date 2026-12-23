"""读取本地 RAG 索引，提供 BM25、向量与 RRF 混合检索。"""

from __future__ import annotations

import json
import pickle
import threading
from pathlib import Path
from typing import Any

import jieba

from build_rag import (
    BM25_FILE,
    CHROMA_DIR,
    CHUNKS_FILE,
    COLLECTION_NAME,
    MANIFEST_FILE,
)

RESULT_FIELDS = (
    "doc_id",
    "text",
    "report_id",
    "file_name",
    "page_start",
    "page_end",
    "score",
)


def tokenize(text: str) -> list[str]:
    """索引与查询共用的中文分词，忽略空白 token。"""
    return [token.strip() for token in jieba.lcut(text) if token.strip()]


def _result(item: dict[str, Any], score: float | None = None) -> dict[str, Any]:
    return {
        "doc_id": item["doc_id"],
        "text": item["text"],
        "report_id": item["report_id"],
        "file_name": item["file_name"],
        "page_start": item["page_start"],
        "page_end": item["page_end"],
        "score": float(item["score"] if score is None else score),
    }


def rrf_fuse(
    vector_results: list[dict[str, Any]],
    bm25_results: list[dict[str, Any]],
    top_k: int = 5,
    rrf_k: int = 60,
) -> list[dict[str, Any]]:
    """按两路名次计算 RRF；同分时以 doc_id 升序保证结果稳定。"""
    if top_k <= 0:
        return []
    if rrf_k <= 0:
        raise ValueError("rrf_k 必须大于 0")

    merged: dict[str, dict[str, Any]] = {}
    for source, rank_name in (
        (vector_results, "vector_rank"),
        (bm25_results, "bm25_rank"),
    ):
        for rank, item in enumerate(source, start=1):
            doc_id = item["doc_id"]
            entry = merged.setdefault(
                doc_id,
                {
                    "item": item,
                    "vector_rank": None,
                    "bm25_rank": None,
                    "rrf_score": 0.0,
                },
            )
            if entry[rank_name] is None:
                entry[rank_name] = rank
                entry["rrf_score"] += 1.0 / (rrf_k + rank)

    ordered = sorted(
        merged.values(),
        key=lambda entry: (-entry["rrf_score"], entry["item"]["doc_id"]),
    )[:top_k]
    results = []
    for entry in ordered:
        rrf_score = float(entry["rrf_score"])
        item = _result(entry["item"], score=rrf_score)
        item["bm25_rank"] = entry["bm25_rank"]
        item["vector_rank"] = entry["vector_rank"]
        item["rrf_score"] = rrf_score
        results.append(item)
    return results


def _load_embedding_model(model_name: str, revision: str) -> Any:
    from huggingface_hub import snapshot_download
    from sentence_transformers import SentenceTransformer

    model_path = snapshot_download(repo_id=model_name, revision=revision)
    return SentenceTransformer(model_path)


class RagSearcher:
    """只读检索器；嵌入模型在首次向量查询时加载并复用。"""

    def __init__(self, index_dir: str | Path = "data/rag") -> None:
        self.index_dir = Path(index_dir)
        manifest_path = self.index_dir / MANIFEST_FILE
        chunks_path = self.index_dir / CHUNKS_FILE
        bm25_path = self.index_dir / BM25_FILE
        if not all(path.is_file() for path in (manifest_path, chunks_path, bm25_path)):
            raise FileNotFoundError("RAG 索引不完整，请先运行 build_rag.py")

        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
        self._chunks = {chunk["doc_id"]: chunk for chunk in chunks}
        with bm25_path.open("rb") as file:
            bm25_payload = pickle.load(file)
        self._bm25 = bm25_payload["bm25"]
        self._bm25_doc_ids = bm25_payload["doc_ids"]

        import chromadb

        self._client = chromadb.PersistentClient(path=str(self.index_dir / CHROMA_DIR))
        self._collection = self._client.get_collection(
            self.manifest.get("collection_name", COLLECTION_NAME)
        )
        self._model: Any | None = None
        self._model_lock = threading.Lock()

    def _get_model(self) -> Any:
        if self._model is None:
            with self._model_lock:
                if self._model is None:
                    self._model = _load_embedding_model(
                        self.manifest["model_name"], self.manifest["model_revision"]
                    )
        return self._model

    def vector_search(self, query: str, top_k: int = 10) -> list[dict[str, Any]]:
        if top_k <= 0 or not query or not query.strip() or not self._chunks:
            return []
        count = self._collection.count()
        if count == 0:
            return []
        model = self._get_model()
        encoded = model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        embeddings = encoded.tolist() if hasattr(encoded, "tolist") else encoded
        raw = self._collection.query(
            query_embeddings=embeddings,
            n_results=min(top_k, count),
            include=["documents", "metadatas", "distances"],
        )
        results = []
        for doc_id, distance in zip(raw["ids"][0], raw["distances"][0], strict=True):
            chunk = self._chunks[doc_id]
            results.append(_result(chunk, score=1.0 - float(distance)))
        return results

    def bm25_search(self, query: str, top_k: int = 10) -> list[dict[str, Any]]:
        if top_k <= 0 or not query or not query.strip() or self._bm25 is None:
            return []
        query_tokens = tokenize(query)
        if not query_tokens:
            return []
        scores = self._bm25.get_scores(query_tokens)
        ranked = sorted(
            zip(self._bm25_doc_ids, scores, strict=True),
            key=lambda item: (-float(item[1]), item[0]),
        )
        return [
            _result(self._chunks[doc_id], score=float(score))
            for doc_id, score in ranked[:top_k]
        ]

    def search(
        self,
        query: str,
        method: str = "rrf",
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        if method not in {"bm25", "vector", "rrf"}:
            raise ValueError(f"不支持的检索方式：{method}")
        if method == "bm25":
            return self.bm25_search(query, top_k=top_k)
        if method == "vector":
            return self.vector_search(query, top_k=top_k)
        candidate_k = max(10, top_k)
        return rrf_fuse(
            self.vector_search(query, top_k=candidate_k),
            self.bm25_search(query, top_k=candidate_k),
            top_k=top_k,
        )
