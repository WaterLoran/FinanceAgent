from evalkit.quality_gate import assess_answer, degrade_answer, rewrite_feedback, split_claims
from judge import JudgeResult


TRACE = [{"results": [{"doc_id": "R1", "text": "公司收入同比增长 5%，预计明年延续。"}]}]


def fake_judge(verdict="Pass", error=None):
    return lambda premise, hypothesis: JudgeResult(
        strategy="B", verdict=verdict, evidence="公司收入同比增长 5%", error=error,
        prompt_tokens=2, completion_tokens=1,
    )


def test_sentence_split_keeps_citation():
    assert split_claims("收入增长 5%。[R1] 明年有望延续。[R1]") == [
        "收入增长 5%。[R1]", "明年有望延续。[R1]",
    ]


def test_pass_and_pure_refusal():
    passed = assess_answer("收入增长 5%。[R1]", TRACE, fake_judge())
    assert passed.status == "passed"
    skipped = assess_answer("资料中未提及", [], fake_judge("Fail"))
    assert skipped.status == "skipped" and not skipped.checks


def test_missing_citation_and_empty_evidence_do_not_pass():
    unknown = assess_answer("收入增长 5%。[UNKNOWN]", TRACE, fake_judge())
    assert unknown.status == "unverifiable"
    empty = assess_answer("收入增长 5%。", [], fake_judge())
    assert empty.status == "unverifiable"
    assert empty.checks[0].error


def test_judge_exception_is_not_passed():
    result = assess_answer("收入增长 5%。[R1]", TRACE, fake_judge(error="API down"))
    assert result.status == "unverifiable"
    degraded = degrade_answer("收入增长 5%。[R1]", result)
    assert "核验未完成" in degraded and "未将其视为质检通过" in degraded


def test_fail_feedback_and_degrade_preserve_supported_sentence():
    def judge(premise, hypothesis):
        verdict = "Fail" if "10%" in hypothesis else "Pass"
        return JudgeResult(strategy="B", verdict=verdict, evidence="5%", reason="数字不符")
    answer = "收入增长 5%。[R1]\n收入增长 10%。[R1]"
    result = assess_answer(answer, TRACE, judge)
    assert result.status == "failed"
    assert "收入增长 10%" in rewrite_feedback(result, 1)
    degraded = degrade_answer(answer, result)
    assert "收入增长 5%" in degraded and "收入增长 10%" not in degraded
    assert "未找到原文支撑" in degraded


FUND_EVIDENCE = [{
    "source": "fund_snapshot",
    "tool": "get_fund_by_code",
    "arguments": {"code": "000001"},
    "result": {"code": "000001", "return_1y": 0.05, "max_drawdown_1y": 0.03},
}]
PC_TRACE = [{"results": [{"doc_id": "R_PC", "text": "2026Q3全球PC出货量为6270万台"}]}]


def test_mixed_correct_fund_and_report_claims_use_respective_evidence():
    seen = []

    def judge(premise, hypothesis):
        seen.append((premise, hypothesis))
        if "基金" in hypothesis:
            assert "000001" in premise and "0.05" in premise
        else:
            assert "R_PC" not in hypothesis or "6270" in premise
        return JudgeResult(strategy="B", verdict="Pass")

    answer = "基金000001近一年收益率为5%。\n2026Q3全球PC出货量为6270万台。[R_PC]"
    result = assess_answer(answer, PC_TRACE, judge, FUND_EVIDENCE)

    assert result.status == "passed" and len(seen) == 2
    assert all(check.fund_evidence_used for check in result.checks)
    assert result.supplemental_evidence == FUND_EVIDENCE
    assert "基金快照结构化证据" in result.checks[0].premise


def test_wrong_fund_number_cannot_pass_with_report_evidence():
    def judge(premise, hypothesis):
        if "基金" in hypothesis and "10%" in hypothesis and "0.05" in premise:
            return JudgeResult(strategy="B", verdict="Fail", reason="基金收益数字不符")
        return JudgeResult(strategy="B", verdict="Pass")

    answer = "基金000001近一年收益率为10%。\n2026Q3全球PC出货量为6270万台。[R_PC]"
    result = assess_answer(answer, PC_TRACE, judge, FUND_EVIDENCE)

    assert result.status == "failed"
    assert result.checks[0].verdict == "Fail"
    assert result.checks[1].verdict == "Pass"
