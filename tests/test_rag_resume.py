"""Step 3 断点续跑与汇总纯逻辑测试，不加载模型或真实索引。"""

import json

from evalkit.report import summarize
from eval_step3 import (
    cases_for_mode,
    citation_summary,
    collapse_records,
    pending_cases,
    records_for_cases,
    run_pending,
    scored_mean,
)


def _case(case_id: str, kind: str = "generation") -> dict:
    return {"id": case_id, "input": f"问题 {case_id}", "tag": kind, "grader": kind}


def _record(case_id: str, *, correct: bool = True, error: str | None = None,
            note: str = "完成", run_id: str = "run-test") -> dict:
    return {
        "run_id": run_id,
        "case_id": case_id,
        "input": f"问题 {case_id}",
        "tag": "generation",
        "grader": "generation",
        "correct": correct,
        "note": note,
        "model": "fake-model",
        "error": error,
        "latency_s": 0.1,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "finished_at": "2026-01-01T00:00:00",
    }


def test_error_is_pending_but_any_last_success_is_done():
    cases = [_case(case_id) for case_id in ("a", "b", "c", "d", "e")]
    records = [
        _record("a", correct=False, error="Timeout", note="第一次失败"),
        _record("b", note="已完成"),
        _record("c", correct=False, error="Timeout"),
        _record("c", note="重试成功"),
        _record("d", note="以前成功"),
        _record("d", correct=False, error="后续异常不应抹掉成功"),
    ]

    assert [case["id"] for case in pending_cases(cases, records)] == ["a", "e"]


def test_collapse_uses_last_success_or_latest_error_without_duplicates():
    records = [
        _record("a", correct=False, error="错误 1", note="旧错误"),
        _record("a", correct=False, error="错误 2", note="最新错误"),
        _record("b", correct=False, error="先失败"),
        _record("b", note="后成功"),
        _record("c", note="最后成功"),
        _record("c", correct=False, error="更晚失败"),
    ]

    collapsed = collapse_records(records)

    assert len(collapsed) == 3
    assert collapsed["a"]["note"] == "最新错误"
    assert collapsed["b"]["note"] == "后成功"
    assert collapsed["c"]["note"] == "最后成功"


def test_retry_appends_run_but_final_summary_counts_each_case_once(tmp_path):
    run_path = tmp_path / "run-test.jsonl"
    cases = [_case(case_id) for case_id in ("a", "b", "c")]
    existing = [
        _record("a", correct=False, error="临时错误", note="待重试"),
        _record("b", note="已成功"),
    ]
    run_path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in existing),
        encoding="utf-8",
    )
    pending = pending_cases(cases, existing)

    def fake_run(case):
        if case["id"] == "c":
            raise TimeoutError("模拟超时")
        return _record(case["id"], note="重试成功")

    fresh = run_pending(
        pending,
        run_id="run-test",
        model="fake-model",
        run_path=run_path,
        concurrency=2,
        worker=fake_run,
        extra={"retriever": "rrf"},
    )
    persisted = [
        json.loads(line)
        for line in run_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    records = records_for_cases(persisted, cases)
    summary = summarize(records)

    assert [case["id"] for case in pending] == ["a", "c"]
    assert len(fresh) == 2
    assert len(persisted) == 4  # 追加而非覆盖历史
    assert [record["case_id"] for record in records] == ["a", "b", "c"]
    assert records[0]["note"] == "重试成功"
    assert records[2]["error"].startswith("TimeoutError")
    assert summary["total"] == 3
    assert summary["correct"] == 2
    assert summary["error_case_ids"] == ["c"]


def test_shared_rag_gold_cases_are_selected_for_both_modes():
    gold_cases = [
        {
            **_case(f"rag-{index}", "rag"),
            "expected_doc_ids": [] if index % 5 == 0 else [f"R01_C{index:03d}"],
        }
        for index in range(40)
    ]
    generation_only = _case("generation-only", "generation")
    cases = [*gold_cases, generation_only]

    retrieval_cases = cases_for_mode(cases, retrieval_only=True)
    generation_cases = cases_for_mode(cases, retrieval_only=False)

    assert retrieval_cases == gold_cases
    assert generation_cases == cases
    assert len(generation_cases) == 41
    assert len(cases_for_mode(gold_cases, retrieval_only=False)) == 40


def test_retrieval_means_exclude_abstention_none_values():
    records = [
        {"recall_at_5": 1.0, "full_recall": 0.5, "mrr": 1.0},
        {"recall_at_5": 0.0, "full_recall": 1.0, "mrr": 0.0},
        {"correct": None, "recall_at_5": None, "full_recall": None, "mrr": None},
    ]

    assert scored_mean(records, "recall_at_5") == (0.5, 2)
    assert scored_mean(records, "full_recall") == (0.75, 2)
    assert scored_mean(records, "mrr") == (0.5, 2)
    assert scored_mean(records[2:], "mrr") == (None, 0)


def test_citation_summary_separates_answerable_and_abstention():
    records = [
        {"is_abstention": False, "citation_check_passed": True},
        {"is_abstention": False, "citation_check_passed": False},
        {"is_abstention": True, "correct": True, "citation_ids": [],
         "citation_check_passed": True},
        {"is_abstention": True, "correct": False, "citation_ids": [],
         "citation_check_passed": False},
    ]

    assert citation_summary(records) == {
        "answerable_passed": 1,
        "answerable_total": 2,
        "abstention_passed": 1,
        "abstention_total": 2,
    }


def test_run_pending_prints_neutral_mark_for_ungraded_abstention(tmp_path, capsys):
    case = _case("abstention", "rag")
    record = _record("abstention", correct=None, note="不参与检索指标")

    run_pending(
        [case],
        run_id="run-test",
        model="fake-model",
        run_path=tmp_path / "abstention.jsonl",
        concurrency=1,
        worker=lambda _: record,
        extra={"retriever": "rrf"},
    )

    assert "] - abstention " in capsys.readouterr().out
