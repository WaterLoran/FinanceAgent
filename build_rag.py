"""将研报 PDF 构建为 BM25 与 BGE 向量混合检索索引。"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
from pathlib import Path
from typing import Any

MODEL_NAME = "BAAI/bge-small-zh-v1.5"
COLLECTION_NAME = "financial_reports"
CHUNKS_FILE = "chunks.json"
BM25_FILE = "bm25.pkl"
MANIFEST_FILE = "manifest.json"
CHROMA_DIR = "chroma"
DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 50
BM25_CONFIG = {"k1": 1.5, "b": 0.75, "epsilon": 0.25}


def _validate_chunk_params(chunk_size: int, overlap: int) -> None:
    if chunk_size <= 0:
        raise ValueError("chunk_size 必须大于 0")
    if overlap < 0:
        raise ValueError("overlap 不能小于 0")
    if overlap >= chunk_size:
        raise ValueError("overlap 必须小于 chunk_size")


def chunk_document(
    page_texts: list[str],
    report_id: str,
    file_name: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[dict[str, Any]]:
    """按字符切块，并记录每个块实际覆盖的 PDF 页码（从 1 开始）。"""
    _validate_chunk_params(chunk_size, overlap)
    text_parts: list[str] = []
    char_pages: list[int] = []
    for page_number, page_text in enumerate(page_texts, start=1):
        if not page_text:
            continue
        if text_parts:
            text_parts.append("\n")
            char_pages.append(page_number)
        text_parts.append(page_text)
        char_pages.extend([page_number] * len(page_text))

    full_text = "".join(text_parts)
    chunks: list[dict[str, Any]] = []
    step = chunk_size - overlap
    for start in range(0, len(full_text), step):
        end = min(start + chunk_size, len(full_text))
        text = full_text[start:end]
        if text.strip():
            pages = sorted(set(char_pages[start:end]))
            chunk_index = len(chunks) + 1
            chunks.append(
                {
                    "doc_id": f"{report_id}_C{chunk_index:03d}",
                    "report_id": report_id,
                    "text": text,
                    "file_name": file_name,
                    "page_start": pages[0],
                    "page_end": pages[-1],
                    "pages": pages,
                    "chunk_index": chunk_index,
                }
            )
        if end == len(full_text):
            break
    return chunks


def _extract_pdf_pages(pdf_path: Path) -> list[str]:
    import pymupdf

    with pymupdf.open(pdf_path) as document:
        return [page.get_text("text") for page in document]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_embedding_model(model_name: str) -> tuple[Any, str]:
    from huggingface_hub import snapshot_download
    from sentence_transformers import SentenceTransformer

    model_path = snapshot_download(repo_id=model_name)
    model = SentenceTransformer(model_path)
    return model, Path(model_path).name


def _encode_chunks(model: Any, texts: list[str]) -> tuple[list[list[float]], int]:
    if not texts:
        dimension = int(model.get_sentence_embedding_dimension())
        return [], dimension
    encoded = model.encode(
        texts,
        batch_size=32,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    embeddings = encoded.tolist() if hasattr(encoded, "tolist") else encoded
    if not embeddings or not embeddings[0]:
        raise ValueError("嵌入模型未返回有效向量")
    dimension = len(embeddings[0])
    if any(len(vector) != dimension for vector in embeddings):
        raise ValueError("嵌入模型返回的向量维度不一致")
    return embeddings, dimension


def _build_bm25_payload(chunks: list[dict[str, Any]]) -> dict[str, Any]:
    from rank_bm25 import BM25Okapi

    from rag_search import tokenize

    tokenized_corpus = [tokenize(chunk["text"]) for chunk in chunks]
    bm25 = BM25Okapi(tokenized_corpus, **BM25_CONFIG) if tokenized_corpus else None
    return {
        "doc_ids": [chunk["doc_id"] for chunk in chunks],
        "tokenized_corpus": tokenized_corpus,
        "config": dict(BM25_CONFIG),
        "bm25": bm25,
    }


def _get_chroma_client(output_dir: Path) -> Any:
    import chromadb

    return chromadb.PersistentClient(path=str(output_dir / CHROMA_DIR))


def _rebuild_vector_collection(
    output_dir: Path,
    chunks: list[dict[str, Any]],
    embeddings: list[list[float]],
) -> None:
    client = _get_chroma_client(output_dir)
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception as error:
        if error.__class__.__name__ not in {"NotFoundError", "InvalidCollectionException"}:
            raise
    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    if not chunks:
        return
    metadatas = []
    for chunk in chunks:
        metadata = {
            key: chunk[key]
            for key in (
                "report_id",
                "file_name",
                "page_start",
                "page_end",
                "chunk_index",
            )
        }
        metadata["pages"] = json.dumps(chunk["pages"], ensure_ascii=False)
        metadatas.append(metadata)
    collection.add(
        ids=[chunk["doc_id"] for chunk in chunks],
        embeddings=embeddings,
        documents=[chunk["text"] for chunk in chunks],
        metadatas=metadatas,
    )


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def build_index(
    pdf_dir: str | Path = "data/pdfs",
    output_dir: str | Path = "data/rag",
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
    model_name: str = MODEL_NAME,
) -> dict[str, Any]:
    _validate_chunk_params(chunk_size, overlap)
    pdf_dir = Path(pdf_dir)
    output_dir = Path(output_dir)
    if not pdf_dir.is_dir():
        raise FileNotFoundError(f"PDF 目录不存在：{pdf_dir}")
    pdf_paths = sorted(
        (path for path in pdf_dir.iterdir() if path.is_file() and path.suffix.lower() == ".pdf"),
        key=lambda path: path.name,
    )
    if not pdf_paths:
        raise ValueError(f"PDF 目录中没有 PDF 文件：{pdf_dir}")

    all_chunks: list[dict[str, Any]] = []
    inputs: list[dict[str, Any]] = []
    seen_report_ids: set[str] = set()
    for pdf_path in pdf_paths:
        report_id = pdf_path.stem
        if report_id in seen_report_ids:
            raise ValueError(f"report_id 重复：{report_id}")
        seen_report_ids.add(report_id)
        page_texts = _extract_pdf_pages(pdf_path)
        all_chunks.extend(
            chunk_document(page_texts, report_id, pdf_path.name, chunk_size, overlap)
        )
        inputs.append({"file_name": pdf_path.name, "sha256": _sha256_file(pdf_path)})

    model, model_revision = _load_embedding_model(model_name)
    embeddings, dimension = _encode_chunks(model, [chunk["text"] for chunk in all_chunks])
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(output_dir / CHUNKS_FILE, all_chunks)
    bm25_payload = _build_bm25_payload(all_chunks)
    with (output_dir / BM25_FILE).open("wb") as file:
        pickle.dump(bm25_payload, file, protocol=pickle.HIGHEST_PROTOCOL)
    _rebuild_vector_collection(output_dir, all_chunks, embeddings)

    fingerprint_payload = {
        "inputs": inputs,
        "chunk_size": chunk_size,
        "overlap": overlap,
        "model_name": model_name,
        "model_revision": model_revision,
        "embedding_dimension": dimension,
        "normalize_embeddings": True,
        "bm25": BM25_CONFIG,
        "chunks": all_chunks,
    }
    fingerprint = hashlib.sha256(
        json.dumps(
            fingerprint_payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    manifest = {
        "inputs": inputs,
        "chunk_size": chunk_size,
        "overlap": overlap,
        "chunk_count": len(all_chunks),
        "model_name": model_name,
        "model_revision": model_revision,
        "embedding_dimension": dimension,
        "normalize_embeddings": True,
        "bm25": dict(BM25_CONFIG),
        "collection_name": COLLECTION_NAME,
        "index_fingerprint": fingerprint,
    }
    _write_json(output_dir / MANIFEST_FILE, manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="构建研报 BM25 + BGE 混合检索索引")
    parser.add_argument("--pdf-dir", default="data/pdfs", help="PDF 输入目录")
    parser.add_argument("--output-dir", default="data/rag", help="索引输出目录")
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--overlap", type=int, default=DEFAULT_CHUNK_OVERLAP)
    args = parser.parse_args()
    manifest = build_index(args.pdf_dir, args.output_dir, args.chunk_size, args.overlap)
    print(
        f"已构建 {manifest['chunk_count']} 个块，"
        f"index_fingerprint={manifest['index_fingerprint']}"
    )


if __name__ == "__main__":
    main()
