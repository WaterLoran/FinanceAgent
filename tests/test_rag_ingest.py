"""PDF 切块与索引构建的离线测试，不读取真实研报或下载模型。"""

import hashlib
import json

import pytest

import build_rag


def test_chunk_500_50_boundary_and_stable_ids():
    chunks = build_rag.chunk_document(["甲" * 501], "R01", "R01.pdf")

    assert [len(chunk["text"]) for chunk in chunks] == [500, 51]
    assert [chunk["doc_id"] for chunk in chunks] == ["R01_C001", "R01_C002"]
    assert [chunk["chunk_index"] for chunk in chunks] == [1, 2]
    assert chunks[0]["text"][-50:] == chunks[1]["text"][:50]
    assert chunks[0]["pages"] == chunks[1]["pages"] == [1]
    assert chunks == build_rag.chunk_document(["甲" * 501], "R01", "R01.pdf")


def test_exact_chunk_length_does_not_create_empty_or_duplicate_chunk():
    assert len(build_rag.chunk_document(["甲" * 500], "R01", "R01.pdf")) == 1
    assert len(build_rag.chunk_document(["甲" * 950], "R01", "R01.pdf")) == 2


@pytest.mark.parametrize("chunk_size,overlap", [(0, 0), (500, 500), (500, 501), (500, -1)])
def test_overlap_must_be_valid(chunk_size, overlap):
    with pytest.raises(ValueError):
        build_rag.chunk_document(["文本"], "R01", "R01.pdf", chunk_size, overlap)


def test_cross_page_chunk_keeps_page_provenance():
    chunks = build_rag.chunk_document(["甲" * 500, "乙" * 100], "R07", "R07.pdf")

    assert [chunk["doc_id"] for chunk in chunks] == ["R07_C001", "R07_C002"]
    assert chunks[0]["pages"] == [1]
    assert chunks[0]["page_start"] == chunks[0]["page_end"] == 1
    assert chunks[1]["pages"] == [1, 2]
    assert chunks[1]["page_start"] == 1
    assert chunks[1]["page_end"] == 2
    assert chunks[1]["text"].endswith("乙" * 100)


class NotFoundError(Exception):
    pass


class FakeCollection:
    def __init__(self):
        self.add_calls = []

    def add(self, **kwargs):
        self.add_calls.append(kwargs)


class FakeChromaClient:
    def __init__(self):
        self.collection = None
        self.collections = []
        self.delete_calls = 0

    def delete_collection(self, name):
        self.delete_calls += 1
        if self.collection is None:
            raise NotFoundError(name)
        self.collection = None

    def create_collection(self, name, metadata):
        assert name == build_rag.COLLECTION_NAME
        assert metadata == {"hnsw:space": "cosine"}
        self.collection = FakeCollection()
        self.collections.append(self.collection)
        return self.collection


class FakeModel:
    def __init__(self):
        self.encode_calls = []

    def encode(self, texts, **kwargs):
        self.encode_calls.append((list(texts), kwargs))
        return [[1.0, 0.0] for _ in texts]

    def get_sentence_embedding_dimension(self):
        return 2


def test_build_uses_explicit_vectors_and_rebuild_is_idempotent(tmp_path, monkeypatch):
    pdf_dir = tmp_path / "pdfs"
    output_dir = tmp_path / "rag"
    pdf_dir.mkdir()
    pdf_bytes = b"fake-pdf-for-hash"
    (pdf_dir / "R01.pdf").write_bytes(pdf_bytes)
    monkeypatch.setattr(build_rag, "_extract_pdf_pages", lambda path: ["甲" * 501])
    model = FakeModel()
    monkeypatch.setattr(build_rag, "_load_embedding_model", lambda name: (model, "commit123"))
    monkeypatch.setattr(
        build_rag,
        "_build_bm25_payload",
        lambda chunks: {"doc_ids": [c["doc_id"] for c in chunks], "bm25": None},
    )
    client = FakeChromaClient()
    monkeypatch.setattr(build_rag, "_get_chroma_client", lambda output: client)

    first = build_rag.build_index(pdf_dir, output_dir)
    second = build_rag.build_index(pdf_dir, output_dir)

    assert first == second
    assert first["model_revision"] == "commit123"
    assert first["embedding_dimension"] == 2
    assert first["normalize_embeddings"] is True
    assert first["chunk_size"] == 500
    assert first["overlap"] == 50
    assert first["inputs"][0]["sha256"] == hashlib.sha256(pdf_bytes).hexdigest()
    assert client.delete_calls == 2
    assert len(client.collections) == 2
    for collection in client.collections:
        call = collection.add_calls[0]
        assert call["ids"] == ["R01_C001", "R01_C002"]
        assert call["embeddings"] == [[1.0, 0.0], [1.0, 0.0]]
        assert call["documents"] == ["甲" * 500, "甲" * 51]
        assert call["metadatas"][1]["pages"] == "[1]"
    assert model.encode_calls[0][1]["normalize_embeddings"] is True
    chunks = json.loads((output_dir / "chunks.json").read_text(encoding="utf-8"))
    assert len(chunks) == 2
    assert (output_dir / "bm25.pkl").is_file()
    assert (output_dir / "manifest.json").is_file()
