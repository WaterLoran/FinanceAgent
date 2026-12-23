import json
from types import SimpleNamespace

import evalkit.integrated_agent as integrated
from judge import JudgeResult


def message(content=None, calls=None):
    payload = {"role": "assistant"}
    if content is not None:
        payload["content"] = content
    if calls is not None:
        payload["tool_calls"] = [
            {"id": call.id, "type": "function", "function": {
                "name": call.function.name, "arguments": call.function.arguments,
            }} for call in calls
        ]
    return SimpleNamespace(
        model_dump=lambda exclude_none=True: payload,
        content=content,
        tool_calls=calls,
    )


def call(name, arguments, call_id="c1"):
    return SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(name=name, arguments=json.dumps(arguments, ensure_ascii=False)),
    )


def response(msg):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=msg)],
        usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1, total_tokens=2),
    )


class FakeCompletions:
    def __init__(self, script):
        self.script = list(script)
        self.requests = []

    def create(self, **kwargs):
        self.requests.append(kwargs)
        return response(self.script.pop(0))


class FakeClient:
    def __init__(self, script):
        self.chat = SimpleNamespace(completions=FakeCompletions(script))


def run(script, monkeypatch, functions, judge_fn=None, **kwargs):
    client = FakeClient(script)
    monkeypatch.setattr(integrated, "OpenAI", lambda **kw: client)
    monkeypatch.setattr("evalkit.observability.enabled", lambda: False)
    result = integrated.run_integrated_agent(
        "测试", "系统", [], functions, model="fake", base_url="http://fake/v1",
        api_key="fake", judge_fn=judge_fn, **kwargs,
    )
    return result, client


def test_sop_route_skips_rag_quality_gate(monkeypatch):
    result, _ = run([
        message(calls=[call("filter_funds_sop", {"fund_type": "债券型"})]),
        message(content="查到 2 只基金"),
    ], monkeypatch, {"filter_funds_sop": lambda **kw: {"rows": [1, 2]}})
    assert result.tool_calls[0]["name"] == "filter_funds_sop"
    assert result.quality_status == "not_applicable"
    assert result.quality_attempts == 0


def test_sql_retry_and_guard_block_have_separate_semantics(monkeypatch):
    functions = {"run_readonly_sql": lambda sql: (
        {"error": "bad column", "retryable": True} if "bad" in sql
        else {"rows": [], "row_count": 0}
    )}
    result, _ = run([
        message(calls=[call("run_readonly_sql", {"sql": "bad"})]),
        message(calls=[call("run_readonly_sql", {"sql": "good"}, "c2")]),
        message(content="完成"),
    ], monkeypatch, functions)
    assert result.sql_retries == 1 and len(result.sql_attempts) == 2

    blocked, _ = run([
        message(calls=[call("run_readonly_sql", {"sql": "DELETE"})]),
        message(content="已拦截"),
    ], monkeypatch, {"run_readonly_sql": lambda sql: {"blocked": True, "retryable": False, "error": "blocked"}})
    assert blocked.guard_blocks == 1 and blocked.sql_retries == 0


def test_rag_trace_and_quality_pass(monkeypatch):
    evidence = {"results": [{"doc_id": "R1", "text": "收入增长 5%"}], "error": None}
    judged = []
    def judge(premise, hypothesis):
        judged.append((premise, hypothesis))
        return JudgeResult(strategy="B", verdict="Pass", evidence="收入增长 5%", prompt_tokens=2, completion_tokens=1)
    result, _ = run([
        message(calls=[call("search_reports", {"query": "收入"})]),
        message(content="收入增长 5%。[R1]"),
    ], monkeypatch, {"search_reports": lambda **kw: evidence}, judge_fn=judge)
    assert result.retrieval_trace[0]["results"] == evidence["results"]
    assert result.quality_status == "passed" and result.quality_attempts == 1
    assert result.judge_prompt_tokens == 2
    assert judged[0][0] == "收入增长 5%"


def test_fail_rewrite_then_pass(monkeypatch):
    evidence = {"results": [{"doc_id": "R1", "text": "收入增长 5%"}]}
    verdicts = iter(["Fail", "Pass"])
    result, _ = run([
        message(calls=[call("search_reports", {"query": "收入"})]),
        message(content="收入增长 10%。[R1]"),
        message(content="收入增长 5%。[R1]"),
    ], monkeypatch, {"search_reports": lambda **kw: evidence},
        judge_fn=lambda p, h: JudgeResult(strategy="B", verdict=next(verdicts), evidence="5%"))
    assert result.rewrite_count == 1 and result.quality_attempts == 2
    assert result.quality_status == "passed"
    assert any("原结论" in str(item) for item in result.messages)


def test_two_failed_rewrites_degrade(monkeypatch):
    evidence = {"results": [{"doc_id": "R1", "text": "收入增长 5%"}]}
    result, _ = run([
        message(calls=[call("search_reports", {"query": "收入"})]),
        message(content="收入增长 10%。[R1]"),
        message(content="收入增长 20%。[R1]"),
        message(content="收入增长 30%。[R1]"),
    ], monkeypatch, {"search_reports": lambda **kw: evidence},
        judge_fn=lambda p, h: JudgeResult(strategy="B", verdict="Fail", evidence="5%", reason="数字不符"))
    assert result.rewrite_count == 2 and result.quality_attempts == 3
    assert result.quality_status == "degraded"
    assert "30%" not in result.final_text and "未找到原文支撑" in result.final_text


def test_mixed_tools_keep_sql_and_retrieval_traces(monkeypatch):
    functions = {
        "run_readonly_sql": lambda sql: {"rows": [{"code": "000001"}], "row_count": 1},
        "search_reports": lambda **kw: {"results": [{"doc_id": "R1", "text": "行业增长"}]},
    }
    calls = [call("run_readonly_sql", {"sql": "SELECT 1"}, "sql"), call("search_reports", {"query": "行业"}, "rag")]
    seen = []

    def judge(premise, hypothesis):
        seen.append((premise, hypothesis))
        return JudgeResult(strategy="B", verdict="Pass")

    result, _ = run([
        message(calls=calls),
        message(content="基金代码为000001。\n行业增长。[R1]"),
    ], monkeypatch, functions, judge_fn=judge)
    assert len(result.sql_attempts) == 1 and len(result.retrieval_trace) == 1
    assert result.quality_status == "passed" and len(seen) == 2
    assert "000001" in seen[0][0] and "行业增长" in seen[1][0]
    assert result.supplemental_evidence[0]["result"]["rows"] == [{"code": "000001"}]
    assert result.quality_trace[0]["supplemental_evidence"] == result.supplemental_evidence


def test_round_cap_and_history(monkeypatch):
    history = [{"role": "system", "content": "系统"}, {"role": "user", "content": "旧"}]
    result, _ = run([
        message(calls=[call("get_fund_by_code", {"code": "1"}, "1")]),
        message(calls=[call("get_fund_by_code", {"code": "1"}, "2")]),
    ], monkeypatch, {"get_fund_by_code": lambda code: {"code": code}}, history=history, max_tool_rounds=2)
    assert "超过 2 轮" in result.error
    assert result.messages is history and result.messages[1]["content"] == "旧"
