"""供 Agent 调用的研报只读检索工具。"""

from __future__ import annotations

import threading
from typing import Any

from rag_search import RagSearcher

_SEARCHER: RagSearcher | None = None
_SEARCHER_LOCK = threading.Lock()


def get_searcher() -> RagSearcher:
    """延迟创建并复用检索器，避免重复加载索引和嵌入模型。"""
    global _SEARCHER
    if _SEARCHER is None:
        with _SEARCHER_LOCK:
            if _SEARCHER is None:
                _SEARCHER = RagSearcher()
    return _SEARCHER


def search_reports(query: str, retriever: str = "rrf") -> dict[str, Any]:
    """返回最多五条检索结果；失败信息不包含本机路径或堆栈。"""
    normalized_retriever = retriever.strip().lower() if isinstance(retriever, str) else retriever
    response: dict[str, Any] = {
        "query": query,
        "retriever": normalized_retriever,
        "results": [],
        "error": None,
    }
    if not isinstance(query, str) or not query.strip():
        response["error"] = {
            "code": "invalid_query",
            "message": "query 必须是非空字符串",
        }
        return response
    if normalized_retriever not in {"bm25", "vector", "rrf"}:
        response["error"] = {
            "code": "invalid_retriever",
            "message": "retriever 仅支持 bm25、vector、rrf",
        }
        return response
    try:
        response["results"] = get_searcher().search(
            query=query,
            method=normalized_retriever,
            top_k=5,
        )
    except Exception:
        response["error"] = {
            "code": "search_failed",
            "message": "研报检索失败，请确认索引已完整构建",
        }
    return response
