"""RRF、只读检索器与 Agent 工具协议的离线测试。"""

import json
import pickle
import sys
from types import SimpleNamespace

import pytest

import build_rag
import rag_search
import tools_rag
from rag_search import RagSearcher, rrf_fuse


def make_result(doc_id, score=1.0):
    return {
        "doc_id": doc_id,
        "text": f"text-{doc_id}",
        "report_id": doc_id.split("_")[0],
        "file_name": f"{doc_id.split('_')[0]}.pdf",
        "page_start": 1,
        "page_end": 2,
        "score": score,
    }


def test_rrf_hand_calculated_scores_and_missing_ranks():
    vector = [make_result("R01_C001"), make_result("R01_C002")]
    bm25 = [make_result("R01_C002"), make_result("R01_C003")]

    results = rrf_fuse(vector, bm25, top_k=3)

    assert [item["doc_id"] for item in results] == [
        "R01_C002",
        "R01_C001",
        "R01_C003",
    ]
    by_id = {item["doc_id"]: item for item in results}
    assert by_id["R01_C001"]["rrf_score"] == pytest.approx(1 / 61)
    assert by_id["R01_C002"]["rrf_score"] == pytest.approx(1 / 62 + 1 / 61)
    assert by_id["R01_C003"]["rrf_score"] == pytest.approx(1 / 62)
    assert by_id["R01_C001"]["vector_rank"] == 1
    assert by_id["R01_C001"]["bm25_rank"] is None
    assert by_id["R01_C003"]["vector_rank"] is None
    assert by_id["R01_C003"]["bm25_rank"] == 2
    for item in results:
        assert item["score"] == item["rrf_score"]


def test_rrf_empty_single_source_and_stable_tie_break():
    assert rrf_fuse([], []) == []
    assert rrf_fuse([make_result("R01_C001")], [], top_k=0) == []

    results = rrf_fuse([make_result("R02_C001")], [make_result("R01_C001")])
    assert [item["doc_id"] for item in results] == ["R01_C001", "R02_C001"]
    assert results[0]["rrf_score"] == results[1]["rrf_score"] == pytest.approx(1 / 61)


class FakeBM25:
    def __init__(self):
        self.queries = []

    def get_scores(self, tokens):
        self.queries.append(tokens)
        return [1.0, 3.0]


class FakeCollection:
    def __init__(self):
        self.query_calls = []

    def count(self):
        return 2

    def query(self, **kwargs):
        self.query_calls.append(kwargs)
        return {
            "ids": [["R01_C001", "R01_C002"]],
            "distances": [[0.1, 0.25]],
        }


class FakeChromaClient:
    def __init__(self, collection):
        self.collection = collection

    def get_collection(self, name):
        assert name == build_rag.COLLECTION_NAME
        return self.collection


class FakeModel:
    def __init__(self):
        self.encode_calls = []

    def encode(self, texts, **kwargs):
        self.encode_calls.append((texts, kwargs))
        return [[0.8, 0.6]]


def write_index(index_dir):
    chunks = []
    for index, text in enumerate(("苹果 基金", "债券 基金"), start=1):
        chunks.append(
            {
                "doc_id": f"R01_C{index:03d}",
                "report_id": "R01",
                "text": text,
                "file_name": "R01.pdf",
                "page_start": index,
                "page_end": index,
                "pages": [index],
                "chunk_index": index,
            }
        )
    (index_dir / "chunks.json").write_text(
        json.dumps(chunks, ensure_ascii=False), encoding="utf-8"
    )
    with (index_dir / "bm25.pkl").open("wb") as file:
        pickle.dump(
            {"doc_ids": [chunk["doc_id"] for chunk in chunks], "bm25": FakeBM25()},
            file,
        )
    manifest = {
        "model_name": "BAAI/bge-small-zh-v1.5",
        "model_revision": "commit123",
        "collection_name": build_rag.COLLECTION_NAME,
    }
    (index_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_persistent_reload_and_explicit_normalized_query_vector(tmp_path, monkeypatch):
    write_index(tmp_path)
    collection = FakeCollection()
    client = FakeChromaClient(collection)
    monkeypatch.setitem(
        sys.modules,
        "chromadb",
        SimpleNamespace(PersistentClient=lambda path: client),
    )
    model = FakeModel()
    model_loads = []

    def load_model(name, revision):
        model_loads.append((name, revision))
        return model

    monkeypatch.setattr(rag_search, "_load_embedding_model", load_model)

    first = RagSearcher(tmp_path)
    first_vector = first.vector_search("基金", top_k=2)
    first.vector_search("债券", top_k=2)
    assert len(model_loads) == 1
    assert model_loads[0] == ("BAAI/bge-small-zh-v1.5", "commit123")
    assert all(call[1]["normalize_embeddings"] is True for call in model.encode_calls)
    assert collection.query_calls[0]["query_embeddings"] == [[0.8, 0.6]]
    assert [item["score"] for item in first_vector] == [0.9, 0.75]
    assert first_vector[0]["file_name"] == "R01.pdf"
    assert str(tmp_path) not in json.dumps(first_vector, ensure_ascii=False)

    reloaded = RagSearcher(tmp_path)
    bm25_results = reloaded.bm25_search("基金", top_k=2)
    assert [item["doc_id"] for item in bm25_results] == ["R01_C002", "R01_C001"]
    assert [item["score"] for item in bm25_results] == [3.0, 1.0]
    assert reloaded.bm25_search("基金", top_k=2) == bm25_results
    assert reloaded.vector_search("基金", top_k=2) == first_vector
    assert len(model_loads) == 2


def test_search_rejects_unknown_method(tmp_path, monkeypatch):
    write_index(tmp_path)
    client = FakeChromaClient(FakeCollection())
    monkeypatch.setitem(
        sys.modules,
        "chromadb",
        SimpleNamespace(PersistentClient=lambda path: client),
    )
    searcher = RagSearcher(tmp_path)
    with pytest.raises(ValueError):
        searcher.search("基金", method="unknown")


def test_tool_protocol_empty_query_and_safe_error(monkeypatch):
    class FakeSearcher:
        def search(self, query, method, top_k):
            assert top_k == 5
            return [make_result("R01_C001")]

    monkeypatch.setattr(tools_rag, "_SEARCHER", FakeSearcher())
    success = tools_rag.search_reports("基金", "RRF")
    assert success == {
        "query": "基金",
        "retriever": "rrf",
        "results": [make_result("R01_C001")],
        "error": None,
    }
    assert tools_rag.search_reports("  ")["error"]["code"] == "invalid_query"
    assert tools_rag.search_reports("基金", "bad")["error"]["code"] == "invalid_retriever"

    class BrokenSearcher:
        def search(self, **kwargs):
            raise RuntimeError("/private/local/index failed")

    monkeypatch.setattr(tools_rag, "_SEARCHER", BrokenSearcher())
    failure = tools_rag.search_reports("基金")
    assert failure["results"] == []
    assert failure["error"]["code"] == "search_failed"
    assert "/private" not in json.dumps(failure)
