"""Step 3 RAG 用例校验与机械判分，不依赖模型、向量库或真实索引。"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

REQUIRED_CASE_FIELDS = (
    "id",
    "input",
    "tag",
    "grader",
    "expected_doc_ids",
    "expected_args",
)
EVIDENCE_FIELDS = (
    "doc_id",
    "quote",
    "report_id",
    "file_name",
    "page_start",
    "page_end",
)
DOC_ID_RE = re.compile(r"R\d{2}_C\d{3}")
BRACKET_RE = re.compile(r"\[([^\[\]]+)\]")
ABSTENTION_PHRASE = "资料中未提及"


def _location_error(path: str | Path, lineno: int | None = None) -> str:
    return f"{path}:{lineno}" if lineno is not None else str(path)


def _require_nonempty_string(value: Any, field: str, location: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{location} {field} 必须是非空字符串")


def _validate_evidence(evidence: Any, location: str) -> None:
    items = evidence if isinstance(evidence, list) else [evidence]
    if isinstance(evidence, list) and not evidence:
        return
    for index, item in enumerate(items):
        item_location = f"{location} evidence[{index}]"
        if not isinstance(item, dict):
            raise ValueError(f"{item_location} 必须是对象")
        missing = [field for field in EVIDENCE_FIELDS if field not in item]
        if missing:
            raise ValueError(f"{item_location} 缺字段: {', '.join(missing)}")
        for field in ("doc_id", "quote", "report_id", "file_name"):
            _require_nonempty_string(item[field], field, item_location)
        for field in ("page_start", "page_end"):
            value = item[field]
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{item_location} {field} 必须是正整数")
        if item["page_start"] > item["page_end"]:
            raise ValueError(f"{item_location} page_start 不能大于 page_end")


def load_rag_cases(path: str | Path) -> list[dict]:
    """读取 JSONL 并校验必填字段、字段类型、证据结构和 ID 唯一性。"""
    cases: list[dict] = []
    seen: set[str] = set()
    with Path(path).open(encoding="utf-8") as file:
        for lineno, raw_line in enumerate(file, start=1):
            if not raw_line.strip():
                continue
            location = _location_error(path, lineno)
            try:
                case = json.loads(raw_line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{location} 不是合法 JSON: {error.msg}") from error
            if not isinstance(case, dict):
                raise ValueError(f"{location} 每行必须是 JSON 对象")
            missing = [field for field in REQUIRED_CASE_FIELDS if field not in case]
            if missing:
                raise ValueError(f"{location} 缺字段: {', '.join(missing)}")
            for field in ("id", "input", "tag", "grader"):
                _require_nonempty_string(case[field], field, location)
            if case["id"] in seen:
                raise ValueError(f"{location} id 重复: {case['id']}")
            seen.add(case["id"])

            doc_ids = case["expected_doc_ids"]
            if not isinstance(doc_ids, list):
                raise ValueError(f"{location} expected_doc_ids 必须是字符串数组")
            for doc_id in doc_ids:
                _require_nonempty_string(doc_id, "expected_doc_ids 元素", location)
            if len(set(doc_ids)) != len(doc_ids):
                raise ValueError(f"{location} expected_doc_ids 不能含重复 ID")
            if case["expected_args"] is not None and not isinstance(case["expected_args"], dict):
                raise ValueError(f"{location} expected_args 必须是对象或 null")
            if "answerable" in case and not isinstance(case["answerable"], bool):
                raise ValueError(f"{location} answerable 必须是布尔值")
            expected_args = case["expected_args"] or {}
            if "answerable" in expected_args and not isinstance(expected_args["answerable"], bool):
                raise ValueError(f"{location} expected_args.answerable 必须是布尔值")
            if "evidence" in case:
                _validate_evidence(case["evidence"], location)
            cases.append(case)
    return cases


def _answerable_flag(case: dict) -> bool | None:
    if "answerable" in case:
        return case["answerable"]
    expected_args = case.get("expected_args")
    if isinstance(expected_args, dict) and "answerable" in expected_args:
        return expected_args["answerable"]
    label = f"{case.get('grader', '')} {case.get('tag', '')}".lower()
    if any(word in label for word in ("abstain", "abstention", "unanswerable", "拒答", "弃答", "不可回答")):
        return False
    if any(word in label for word in ("answerable", "可回答")):
        return True
    return None


def _is_abstention(case: dict) -> bool:
    flag = _answerable_flag(case)
    if flag is not None:
        return not flag
    return not case.get("expected_doc_ids")


def _normalize_whitespace(text: str) -> str:
    return "".join(text.split())


def validate_rag_cases(cases: list[dict], index_dir: str | Path = "data/rag") -> list[str]:
    """对照 chunks.json 检查 gold、原文证据与题目报告集中度。"""
    problems: list[str] = []
    for case in cases:
        case_id = case["id"]
        flag = _answerable_flag(case)
        doc_ids = case["expected_doc_ids"]
        if flag is True and not doc_ids:
            problems.append(f"{case_id}: answerable 题 expected_doc_ids 不能为空")
        if flag is False and doc_ids:
            problems.append(f"{case_id}: abstention 题 expected_doc_ids 必须为空")

    chunks_path = Path(index_dir) / "chunks.json"
    try:
        chunks_data = json.loads(chunks_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        return problems + [f"{chunks_path}: 无法读取 chunks.json: {error}"]
    if not isinstance(chunks_data, list):
        return problems + [f"{chunks_path}: 顶层必须是 chunk 数组"]

    chunks: dict[str, dict] = {}
    for index, chunk in enumerate(chunks_data):
        if not isinstance(chunk, dict) or not isinstance(chunk.get("doc_id"), str):
            problems.append(f"{chunks_path}[{index}]: chunk 缺少字符串 doc_id")
            continue
        doc_id = chunk["doc_id"]
        if doc_id in chunks:
            problems.append(f"{chunks_path}[{index}]: chunk doc_id 重复: {doc_id}")
            continue
        chunks[doc_id] = chunk

    for case in cases:
        case_id = case["id"]
        doc_ids = case["expected_doc_ids"]
        for doc_id in doc_ids:
            if doc_id not in chunks:
                problems.append(f"{case_id}: 未知 gold doc_id: {doc_id}")

        if "evidence" not in case:
            continue
        evidence_items = case["evidence"] if isinstance(case["evidence"], list) else [case["evidence"]]
        for evidence in evidence_items:
            doc_id = evidence["doc_id"]
            prefix = f"{case_id}: evidence[{doc_id}]"
            if doc_id not in doc_ids:
                problems.append(f"{prefix} 不在 expected_doc_ids 中")
            chunk = chunks.get(doc_id)
            if chunk is None:
                problems.append(f"{prefix} 对应 chunk 不存在")
                continue
            for field in ("report_id", "file_name", "page_start", "page_end"):
                if evidence[field] != chunk.get(field):
                    problems.append(
                        f"{prefix} {field} 与 chunk 不一致: "
                        f"evidence={evidence[field]!r}, chunk={chunk.get(field)!r}"
                    )
            chunk_text = chunk.get("text")
            if not isinstance(chunk_text, str) or _normalize_whitespace(evidence["quote"]) not in _normalize_whitespace(chunk_text):
                problems.append(f"{prefix} quote 未出现在对应 chunk text 中")

    answerable_cases = [case for case in cases if not _is_abstention(case)]
    if len(answerable_cases) >= 3:
        report_coverage: Counter[str] = Counter()
        for case in answerable_cases:
            reports = {
                chunks[doc_id].get("report_id")
                for doc_id in case["expected_doc_ids"]
                if doc_id in chunks and isinstance(chunks[doc_id].get("report_id"), str)
            }
            report_coverage.update(reports)
        if report_coverage:
            report_id, count = report_coverage.most_common(1)[0]
            ratio = count / len(answerable_cases)
            if ratio > 0.5:
                problems.append(
                    f"题目集中度: report_id={report_id} 覆盖 {count}/{len(answerable_cases)} "
                    f"道 answerable 题（{ratio:.1%}，超过 50%）"
                )
    return problems


def grade_retrieval_case(case: dict, results: list[dict]) -> dict:
    """按结果前 5 项计算至少一金命中、完整 gold 召回比例和 MRR。"""
    top_five = results[:5]
    retrieved_doc_ids = [item["doc_id"] for item in top_five]
    if _is_abstention(case):
        return {
            "correct": None,
            "note": "abstention/空 gold，不参与 Recall@5、full recall 与 MRR",
            "recall_at_5": None,
            "mrr": None,
            "full_recall": None,
            "first_relevant_rank": None,
            "retrieved_doc_ids": retrieved_doc_ids,
        }

    gold_ids = set(case["expected_doc_ids"])
    first_relevant_rank = next(
        (rank for rank, doc_id in enumerate(retrieved_doc_ids, start=1) if doc_id in gold_ids),
        None,
    )
    matched_gold = gold_ids.intersection(retrieved_doc_ids)
    recall_at_5 = float(first_relevant_rank is not None)
    full_recall = len(matched_gold) / len(gold_ids)
    mrr = 1.0 / first_relevant_rank if first_relevant_rank is not None else 0.0
    correct = bool(recall_at_5)
    if not retrieved_doc_ids:
        note = "检索结果为空，Top5 未命中 gold"
    elif correct:
        note = (
            f"Top5 命中 {len(matched_gold)}/{len(gold_ids)} 个不同 gold，"
            f"首个相关结果排名第 {first_relevant_rank}"
        )
    else:
        note = f"Top5 未命中 {len(gold_ids)} 个 gold"
    return {
        "correct": correct,
        "note": note,
        "recall_at_5": recall_at_5,
        "mrr": mrr,
        "full_recall": full_recall,
        "first_relevant_rank": first_relevant_rank,
        "retrieved_doc_ids": retrieved_doc_ids,
    }


def _trace_doc_ids(retrieval_trace: Any) -> list[str]:
    found: list[str] = []

    def visit(value: Any) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                if key == "doc_id" and isinstance(item, str):
                    if item not in found:
                        found.append(item)
                else:
                    visit(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                visit(item)

    visit(retrieval_trace)
    return found


def _unique(values: list[str]) -> list[str]:
    return list(dict.fromkeys(values))


def _is_plain_abstention(final_text: str) -> bool:
    normalized = re.sub(r"[\s，。！？；、,.!?;:：]", "", final_text)
    if not normalized.startswith(ABSTENTION_PHRASE):
        return False
    tail = normalized[len(ABSTENTION_PHRASE):]
    source = r"(?:(?:现有|上述|相关|检索到的)?(?:资料|信息))"
    inability = (
        rf"(?:因此|所以)?(?:{source}(?:不足|不够))?"
        rf"(?:无法|不能)(?:据此|根据{source})?"
        r"(?:作出|得出|给出)?(?:明确)?(?:回答|判断|结论)"
    )
    qualifier = r"(?:(?:该|相关)(?:信息|内容|资料))?"
    return re.fullmatch(rf"{qualifier}(?:{inability}|{source}(?:不足|不够))?", tail) is not None


def grade_generation_case(case: dict, run: Any) -> dict:
    """只检查引用来源和弃答措辞，不判断答案事实性或是否含幻觉。"""
    final_text = run.final_text or ""
    retrieved_doc_ids = _trace_doc_ids(run.retrieval_trace)
    retrieved = set(retrieved_doc_ids)
    bracket_tokens = [token.strip() for token in BRACKET_RE.findall(final_text)]
    citation_ids = _unique([token for token in bracket_tokens if DOC_ID_RE.fullmatch(token)])
    invalid_citation_ids = _unique([
        token for token in bracket_tokens
        if not DOC_ID_RE.fullmatch(token) or token not in retrieved
    ])
    abstention = _is_abstention(case)
    problems: list[str] = []
    if run.error:
        problems.append(f"运行错误: {run.error}")

    if abstention:
        if ABSTENTION_PHRASE not in final_text:
            problems.append("abstention 题未明确回答“资料中未提及”")
        elif not _is_plain_abstention(final_text):
            problems.append("abstention 题在拒答之外包含额外陈述，机械契约不允许编造结论")
        if bracket_tokens:
            problems.append("abstention 题不得附文档引用")
    else:
        valid_citations = [doc_id for doc_id in citation_ids if doc_id in retrieved]
        if not valid_citations:
            if not retrieved_doc_ids:
                problems.append("检索结果为空，answerable 题没有可用的当次检索引用")
            else:
                problems.append("answerable 题没有引用当次检索实际返回的 doc_id")
    if invalid_citation_ids:
        problems.append(f"无效或非当次返回的引用: {', '.join(invalid_citation_ids)}")

    correct = not problems
    boundary = "仅机械契约检查，不代表答案事实性正确，未做人工幻觉审计"
    if correct:
        if abstention:
            note = f"弃答措辞与无引用检查通过；{boundary}"
        else:
            note = f"引用均来自当次检索 trace；{boundary}"
    else:
        note = "；".join(problems) + f"；{boundary}"
    return {
        "correct": correct,
        "note": note,
        "citation_ids": citation_ids,
        "invalid_citation_ids": invalid_citation_ids,
        "citation_count": len(citation_ids),
        "retrieved_doc_ids": retrieved_doc_ids,
        "is_abstention": abstention,
    }


def retrieval_summary(records: list[dict]) -> dict:
    """只在有 gold、实际参与检索判分的记录上计算三个指标均值。"""
    graded = [
        record for record in records
        if record.get("recall_at_5") is not None
        and record.get("full_recall") is not None
        and record.get("mrr") is not None
    ]

    def mean(key: str) -> float:
        return sum(float(record[key]) for record in graded) / len(graded) if graded else 0.0

    return {
        "case_count": len(graded),
        "recall_at_5": mean("recall_at_5"),
        "full_recall": mean("full_recall"),
        "mrr": mean("mrr"),
    }
