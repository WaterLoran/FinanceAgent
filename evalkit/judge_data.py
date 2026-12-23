"""Step 4 金标加载与零模型校验。"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from evalkit.judge_metrics import HALLUCINATION_TYPES

REQUIRED_FIELDS = {
    "id", "human_label", "hallucination_type", "premise", "hypothesis",
    "doc_id", "report_id", "file_name", "page_start", "page_end", "quote",
    "index_fingerprint", "gold_version", "required_premise_terms", "construction_note",
}


def load_gold(path: str | Path = "evals/step4_judge_gold.jsonl") -> list[dict]:
    records = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", "", text)


def validate_gold(
    records: list[dict], *, index_dir: str | Path = "data/rag"
) -> list[str]:
    problems: list[str] = []
    if len(records) != 50:
        problems.append(f"总数应为 50，实际 {len(records)}")
    ids = [record.get("id") for record in records]
    if len(ids) != len(set(ids)):
        problems.append("存在重复 id")
    pairs = [(record.get("premise"), record.get("hypothesis")) for record in records]
    if len(pairs) != len(set(pairs)):
        problems.append("存在重复 premise+hypothesis")
    labels = Counter(record.get("human_label") for record in records)
    if labels[True] != 25 or labels[False] != 25:
        problems.append(f"标签应为 25 true/25 false，实际 {dict(labels)}")
    negative_types = Counter(
        record.get("hallucination_type") for record in records if record.get("human_label") is False
    )
    expected = {"number": 7, "negation": 6, "condition_to_fact": 6, "scope": 6}
    if dict(negative_types) != expected:
        problems.append(f"幻觉类型应为 {expected}，实际 {dict(negative_types)}")
    for record in records:
        case_id = record.get("id", "<unknown>")
        missing = REQUIRED_FIELDS - record.keys()
        if missing:
            problems.append(f"{case_id} 缺字段 {sorted(missing)}")
        if not isinstance(record.get("human_label"), bool):
            problems.append(f"{case_id} human_label 不是 bool")
        kind = record.get("hallucination_type")
        if record.get("human_label") is True and kind != "none":
            problems.append(f"{case_id} 有支撑样本 hallucination_type 应为 none")
        if record.get("human_label") is False and kind not in HALLUCINATION_TYPES:
            problems.append(f"{case_id} 幻觉样本类型非法: {kind}")
        if record.get("gold_version") != "v2":
            problems.append(f"{case_id} gold_version 必须为 v2")
        terms = record.get("required_premise_terms")
        if not isinstance(terms, list) or not terms or not all(isinstance(term, str) for term in terms):
            problems.append(f"{case_id} required_premise_terms 必须是非空字符串列表")
        else:
            premise = normalize_text(record.get("premise", ""))
            missing_terms = [term for term in terms if normalize_text(term) not in premise]
            if missing_terms:
                problems.append(f"{case_id} premise 缺必要主体/时间/证据: {missing_terms}")

    directory = Path(index_dir)
    chunks = json.loads((directory / "chunks.json").read_text(encoding="utf-8"))
    by_id = {chunk["doc_id"]: chunk for chunk in chunks}
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    fingerprint = manifest.get("fingerprint") or manifest.get("index_fingerprint")
    for record in records:
        case_id = record.get("id", "<unknown>")
        chunk = by_id.get(record.get("doc_id"))
        if chunk is None:
            problems.append(f"{case_id} doc_id 不存在: {record.get('doc_id')}")
            continue
        if normalize_text(record.get("quote", "")) not in normalize_text(chunk["text"]):
            problems.append(f"{case_id} quote 无法在源 chunk 定位")
        if normalize_text(record.get("premise", "")) != normalize_text(record.get("quote", "")):
            problems.append(f"{case_id} premise 必须与真实 quote 一致")
        for key in ("report_id", "file_name", "page_start", "page_end"):
            if record.get(key) != chunk.get(key):
                problems.append(f"{case_id} {key} 与 chunk 不一致")
        if record.get("index_fingerprint") != fingerprint:
            problems.append(f"{case_id} 索引指纹不一致")
    return problems
