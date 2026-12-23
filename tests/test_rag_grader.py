"""RAG gold 校验、Top-5 检索指标与机械引用契约的离线测试。"""

import json
from types import SimpleNamespace

import pytest

from evalkit.rag_grader import (
    grade_generation_case,
    grade_retrieval_case,
    load_rag_cases,
    retrieval_summary,
    validate_rag_cases,
)


def make_case(case_id="case-1", doc_ids=None, **overrides):
    case = {
        "id": case_id,
        "input": "测试问题",
        "tag": "测试",
        "grader": "retrieval",
        "expected_doc_ids": ["R01_C001"] if doc_ids is None else doc_ids,
        "expected_args": {},
    }
    case.update(overrides)
    return case


def make_chunk(doc_id="R01_C001", text="净利润 同比 增长 20%", **overrides):
    report_id = doc_id.split("_")[0]
    chunk = {
        "doc_id": doc_id,
        "text": text,
        "report_id": report_id,
        "file_name": f"{report_id}.pdf",
        "page_start": 2,
        "page_end": 3,
    }
    chunk.update(overrides)
    return chunk


def make_evidence(doc_id="R01_C001", quote="净利润同比增长 20%", **overrides):
    evidence = {
        "doc_id": doc_id,
        "quote": quote,
        "report_id": "R01",
        "file_name": "R01.pdf",
        "page_start": 2,
        "page_end": 3,
    }
    evidence.update(overrides)
    return evidence


def write_jsonl(path, lines):
    path.write_text(
        "".join((line if isinstance(line, str) else json.dumps(line, ensure_ascii=False)) + "\n" for line in lines),
        encoding="utf-8",
    )


def write_chunks(tmp_path, chunks):
    index_dir = tmp_path / "rag"
    index_dir.mkdir()
    (index_dir / "chunks.json").write_text(
        json.dumps(chunks, ensure_ascii=False), encoding="utf-8"
    )
    return index_dir


def make_result(doc_id):
    return {
        "doc_id": doc_id,
        "text": f"text-{doc_id}",
        "report_id": doc_id.split("_")[0],
        "file_name": f"{doc_id.split('_')[0]}.pdf",
        "page_start": 1,
        "page_end": 1,
        "score": 1.0,
    }


def make_run(final_text, retrieved=(), error=None):
    return SimpleNamespace(
        final_text=final_text,
        retrieval_trace=[{
            "query": "测试查询",
            "retriever": "rrf",
            "results": [make_result(doc_id) for doc_id in retrieved],
            "error": None,
        }],
        error=error,
    )


def test_load_valid_jsonl_skips_blank_lines_and_accepts_evidence_list(tmp_path):
    path = tmp_path / "cases.jsonl"
    case = make_case(evidence=[make_evidence()], expected_args=None)
    write_jsonl(path, ["", case, "  "])

    assert load_rag_cases(path) == [case]


def test_load_rejects_duplicate_case_id(tmp_path):
    path = tmp_path / "cases.jsonl"
    write_jsonl(path, [make_case(), make_case()])

    with pytest.raises(ValueError, match="id 重复"):
        load_rag_cases(path)


def test_load_rejects_bad_json_with_line_number(tmp_path):
    path = tmp_path / "cases.jsonl"
    write_jsonl(path, [make_case(), '{"id":'])

    with pytest.raises(ValueError, match=r"cases\.jsonl:2.*合法 JSON"):
        load_rag_cases(path)


def test_load_rejects_missing_required_field(tmp_path):
    path = tmp_path / "cases.jsonl"
    case = make_case()
    del case["expected_doc_ids"]
    write_jsonl(path, [case])

    with pytest.raises(ValueError, match="缺字段: expected_doc_ids"):
        load_rag_cases(path)


@pytest.mark.parametrize(
    "field,value,message",
    [
        ("id", 1, "id 必须是非空字符串"),
        ("input", "", "input 必须是非空字符串"),
        ("tag", None, "tag 必须是非空字符串"),
        ("grader", [], "grader 必须是非空字符串"),
        ("expected_doc_ids", "R01_C001", "expected_doc_ids 必须是字符串数组"),
        ("expected_doc_ids", ["R01_C001", 2], "expected_doc_ids 元素"),
        ("expected_doc_ids", ["R01_C001", "R01_C001"], "不能含重复 ID"),
        ("expected_args", [], "expected_args 必须是对象或 null"),
        ("answerable", "yes", "answerable 必须是布尔值"),
    ],
)
def test_load_validates_field_types(tmp_path, field, value, message):
    path = tmp_path / "cases.jsonl"
    write_jsonl(path, [make_case(**{field: value})])

    with pytest.raises(ValueError, match=message):
        load_rag_cases(path)


def test_load_validates_evidence_location_fields_and_types(tmp_path):
    path = tmp_path / "cases.jsonl"
    evidence = make_evidence()
    del evidence["file_name"]
    write_jsonl(path, [make_case(evidence=evidence)])

    with pytest.raises(ValueError, match="file_name"):
        load_rag_cases(path)

    path.write_text(json.dumps(make_case(evidence=make_evidence(page_start=True))), encoding="utf-8")
    with pytest.raises(ValueError, match="page_start 必须是正整数"):
        load_rag_cases(path)


def test_validate_accepts_existing_gold_and_whitespace_normalized_quote(tmp_path):
    index_dir = write_chunks(tmp_path, [make_chunk(text="净利润 同比\n增长 20%")])
    case = make_case(evidence=make_evidence(quote=" 净利润\n同比增长 20% "))

    assert validate_rag_cases([case], index_dir) == []


def test_validate_reports_unknown_gold(tmp_path):
    index_dir = write_chunks(tmp_path, [make_chunk()])

    problems = validate_rag_cases([make_case(doc_ids=["R99_C999"])], index_dir)

    assert any("未知 gold doc_id: R99_C999" in problem for problem in problems)


def test_validate_reports_quote_and_provenance_mismatch(tmp_path):
    index_dir = write_chunks(tmp_path, [make_chunk(text="实际原文")])
    case = make_case(evidence=make_evidence(
        quote="不存在的引文", report_id="R02", file_name="wrong.pdf", page_start=9
    ))

    problems = validate_rag_cases([case], index_dir)

    assert any("quote 未出现" in problem for problem in problems)
    assert any("report_id 与 chunk 不一致" in problem for problem in problems)
    assert any("file_name 与 chunk 不一致" in problem for problem in problems)
    assert any("page_start 与 chunk 不一致" in problem for problem in problems)


def test_validate_checks_answerable_abstention_gold_contract(tmp_path):
    index_dir = write_chunks(tmp_path, [make_chunk()])
    cases = [
        make_case("answerable-empty", doc_ids=[], answerable=True),
        make_case("abstention-with-gold", grader="abstention", answerable=False),
    ]

    problems = validate_rag_cases(cases, index_dir)

    assert any("answerable-empty" in problem and "不能为空" in problem for problem in problems)
    assert any("abstention-with-gold" in problem and "必须为空" in problem for problem in problems)


def test_validate_checks_report_concentration(tmp_path):
    index_dir = write_chunks(tmp_path, [make_chunk(), make_chunk("R02_C001")])
    cases = [
        make_case("a", doc_ids=["R01_C001"]),
        make_case("b", doc_ids=["R01_C001"]),
        make_case("c", doc_ids=["R01_C001", "R02_C001"]),
    ]

    problems = validate_rag_cases(cases, index_dir)

    assert any("题目集中度" in problem and "R01" in problem for problem in problems)


def test_validate_returns_chunks_read_problem(tmp_path):
    index_dir = tmp_path / "rag"
    index_dir.mkdir()
    (index_dir / "chunks.json").write_text("not-json", encoding="utf-8")

    problems = validate_rag_cases([make_case()], index_dir)

    assert len(problems) == 1
    assert "无法读取 chunks.json" in problems[0]


@pytest.mark.parametrize("rank,expected_correct,expected_mrr", [(1, True, 1.0), (2, True, 0.5), (6, False, 0.0)])
def test_retrieval_mrr_first_second_and_miss(rank, expected_correct, expected_mrr):
    result_ids = [f"R02_C{index:03d}" for index in range(1, 7)]
    result_ids[rank - 1] = "R01_C001"

    grade = grade_retrieval_case(make_case(), [make_result(doc_id) for doc_id in result_ids])

    assert grade["correct"] is expected_correct
    assert grade["recall_at_5"] == float(expected_correct)
    assert grade["mrr"] == expected_mrr
    assert grade["first_relevant_rank"] == (rank if expected_correct else None)
    assert len(grade["retrieved_doc_ids"]) == 5


def test_retrieval_full_recall_counts_distinct_gold_chunks():
    case = make_case(doc_ids=["R01_C001", "R01_C002"])
    results = [
        make_result("R01_C001"),
        make_result("R09_C001"),
        make_result("R01_C002"),
        make_result("R01_C002"),
    ]

    grade = grade_retrieval_case(case, results)

    assert grade["correct"] is True
    assert grade["recall_at_5"] == 1.0
    assert grade["full_recall"] == 1.0
    assert grade["first_relevant_rank"] == 1


def test_retrieval_full_recall_can_be_partial():
    case = make_case(doc_ids=["R01_C001", "R01_C002"])

    grade = grade_retrieval_case(case, [make_result("R01_C002")])

    assert grade["correct"] is True
    assert grade["full_recall"] == 0.5
    assert grade["mrr"] == 1.0


def test_retrieval_empty_results_and_abstention_exclusion():
    empty = grade_retrieval_case(make_case(), [])
    abstention = grade_retrieval_case(
        make_case(doc_ids=[], grader="abstention"),
        [make_result("R01_C001")],
    )

    assert empty["correct"] is False
    assert empty["mrr"] == 0.0
    assert empty["full_recall"] == 0.0
    assert empty["retrieved_doc_ids"] == []
    assert "为空" in empty["note"]
    assert abstention["correct"] is None
    assert abstention["recall_at_5"] is None
    assert abstention["full_recall"] is None
    assert abstention["mrr"] is None
    assert abstention["first_relevant_rank"] is None
    assert "不参与" in abstention["note"]


def test_retrieval_summary_excludes_abstention_and_empty_summary_is_zero():
    first = grade_retrieval_case(make_case("a"), [make_result("R01_C001")])
    second_case = make_case("b", doc_ids=["R01_C002"])
    second = grade_retrieval_case(second_case, [make_result("R01_C001")])
    abstention = grade_retrieval_case(make_case("c", doc_ids=[]), [])

    summary = retrieval_summary([first, second, abstention])

    assert summary["case_count"] == 2
    assert summary["recall_at_5"] == 0.5
    assert summary["full_recall"] == 0.5
    assert summary["mrr"] == 0.5
    assert retrieval_summary([abstention]) == {
        "case_count": 0,
        "recall_at_5": 0.0,
        "full_recall": 0.0,
        "mrr": 0.0,
    }


def test_generation_accepts_only_citations_returned_in_current_trace():
    run = make_run("增长 20% [R01_C001]，其他事实 [R01_C002]", ["R01_C001", "R01_C002"])

    grade = grade_generation_case(make_case(grader="generation"), run)

    assert grade["correct"] is True
    assert grade["citation_ids"] == ["R01_C001", "R01_C002"]
    assert grade["invalid_citation_ids"] == []
    assert grade["citation_count"] == 2
    assert "机械" in grade["note"]
    assert "幻觉审计" in grade["note"]


def test_generation_rejects_real_format_id_not_returned_this_run():
    run = make_run("增长 20% [R01_C002]", ["R01_C001"])

    grade = grade_generation_case(make_case(grader="generation"), run)

    assert grade["correct"] is False
    assert grade["citation_ids"] == ["R01_C002"]
    assert grade["invalid_citation_ids"] == ["R01_C002"]
    assert "非当次返回" in grade["note"]


@pytest.mark.parametrize("citation", ["R1_C001", "R01_C1", "R01-C001", "r01_c001", "R01_C001 R01_C002"])
def test_generation_rejects_malformed_citation_id(citation):
    run = make_run(f"答案 [{citation}]", ["R01_C001", "R01_C002"])

    grade = grade_generation_case(make_case(grader="generation"), run)

    assert grade["correct"] is False
    assert grade["invalid_citation_ids"] == [citation]


def test_generation_rejects_unbracketed_id_and_empty_retrieval():
    unbracketed = grade_generation_case(
        make_case(grader="generation"), make_run("答案 R01_C001", ["R01_C001"])
    )
    empty = grade_generation_case(make_case(grader="generation"), make_run("无法回答", []))

    assert unbracketed["correct"] is False
    assert unbracketed["citation_ids"] == []
    assert empty["correct"] is False
    assert "检索结果为空" in empty["note"]


@pytest.mark.parametrize("text", [
    "资料中未提及。",
    "资料中未提及相关信息，因此无法根据现有资料回答。",
    "资料中未提及，现有资料不足，无法得出明确结论。",
])
def test_generation_abstention_accepts_explicit_refusal_without_conclusion(text):
    grade = grade_generation_case(
        make_case(doc_ids=[], grader="abstention"),
        make_run(text, ["R01_C001"]),
    )

    assert grade["correct"] is True, grade["note"]
    assert grade["citation_count"] == 0


def test_generation_abstention_rejects_extra_conclusion_or_citation():
    case = make_case(doc_ids=[], grader="abstention")
    conclusion = grade_generation_case(
        case, make_run("资料中未提及，但净利润将增长 20%。", ["R01_C001"])
    )
    citation = grade_generation_case(
        case, make_run("资料中未提及 [R01_C001]", ["R01_C001"])
    )
    missing = grade_generation_case(case, make_run("无法判断", []))

    assert conclusion["correct"] is False
    assert "额外陈述" in conclusion["note"]
    assert citation["correct"] is False
    assert "不得附文档引用" in citation["note"]
    assert missing["correct"] is False


def test_generation_run_error_cannot_pass_mechanical_contract():
    run = make_run("答案 [R01_C001]", ["R01_C001"], error="Timeout")

    grade = grade_generation_case(make_case(grader="generation"), run)

    assert grade["correct"] is False
    assert "Timeout" in grade["note"]
