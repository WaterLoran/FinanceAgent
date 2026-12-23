import json
from types import SimpleNamespace

import pytest

import judge


class FakeCompletions:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.kwargs = []

    def create(self, **kwargs):
        self.kwargs.append(kwargs)
        output = self.outputs.pop(0)
        if isinstance(output, Exception):
            raise output
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=output))],
            usage=SimpleNamespace(prompt_tokens=3, completion_tokens=2, total_tokens=5),
        )


class FakeClient:
    def __init__(self, outputs):
        self.chat = SimpleNamespace(completions=FakeCompletions(outputs))


def test_score_threshold_boundaries():
    assert judge.parse_score_response('{"score": 6, "reason": "x"}')[1] == "Pass"
    assert judge.parse_score_response('{"score": 5, "reason": "x"}')[1] == "Fail"


def test_binary_requires_evidence_before_verdict():
    raw = '{"evidence": "增长 5%", "verdict": "Pass", "reason": "一致"}'
    assert judge.parse_binary_response(raw)[:2] == ("增长 5%", "Pass")
    with pytest.raises(ValueError):
        judge.parse_binary_response('{"verdict": "Pass", "evidence": "增长 5%"}')
    with pytest.raises(ValueError):
        judge.parse_binary_response('{"evidence": "x", "verdict": "未知"}')
    with pytest.raises(ValueError):
        judge.parse_binary_response('Pass')


def test_judge_call_uses_explicit_connection_without_temperature():
    client = FakeClient(['{"evidence":"原文","verdict":"Pass","reason":"一致"}'])
    result = judge.judge_once(
        "前提", "结论", model="fake-model", base_url="http://fake/v1", client=client
    )
    assert result.verdict == "Pass"
    request = client.chat.completions.kwargs[0]
    assert request["model"] == "fake-model"
    assert "temperature" not in request
    assert "<premise>" in request["messages"][1]["content"]


def test_invalid_json_is_error_not_fail():
    result = judge.judge_once("p", "h", client=FakeClient(["不是 JSON"]))
    assert result.predicted_pass is None
    assert result.verdict is None
    assert "JSON" in result.error


def test_c_majority_and_reuses_first_vote():
    first = judge.JudgeResult(strategy="B", verdict="Pass", evidence="e", raw_response="first")
    client = FakeClient([
        '{"evidence":"e","verdict":"Fail"}',
        '{"evidence":"e","verdict":"Pass"}',
    ])
    result = judge.judge_entailment("p", "h", strategy="C", first_vote=first, client=client)
    assert result.verdict == "Pass"
    assert len(result.votes) == 3
    assert len(client.chat.completions.kwargs) == 2


def test_c_disagreement_and_errors_are_indeterminate():
    first = judge.JudgeResult(strategy="B", verdict="Pass")
    client = FakeClient(['{"evidence":"e","verdict":"Fail"}', RuntimeError("down")])
    result = judge.judge_entailment("p", "h", strategy="C", first_vote=first, client=client)
    assert result.verdict is None
    assert result.predicted_pass is None
    assert "无有效多数" in result.error


def test_cache_key_separates_repeat_prompt_and_case():
    kwargs = dict(strategy="B", prompt="p", model="m", base_url="u")
    key = judge.JudgeResponseCache.key("a", "b", repeat=0, case_id="c1", **kwargs)
    assert key != judge.JudgeResponseCache.key("a", "b", repeat=1, case_id="c1", **kwargs)
    assert key != judge.JudgeResponseCache.key("a", "b", repeat=0, case_id="c2", **kwargs)
    assert key != judge.JudgeResponseCache.key("a", "b", repeat=0, case_id="c1", **{**kwargs, "prompt": "p2"})


def test_native_cache_namespace_separates_gold_versions(monkeypatch):
    from eval_step4 import call_cached

    keys = []

    class Cache:
        def get(self, key):
            keys.append(key)
            return None

        def append(self, key, result):
            pass

    monkeypatch.setattr(
        "eval_step4.judge_once",
        lambda *args, **kwargs: judge.JudgeResult(strategy="B", verdict="Pass"),
    )
    base = {"id": "c1", "premise": "p", "hypothesis": "h"}
    call_cached({**base, "gold_version": "v1"}, strategy="B", repeat=0,
                model="m", base_url="http://fake", cache=Cache(), max_retries=1)
    call_cached({**base, "gold_version": "v2"}, strategy="B", repeat=0,
                model="m", base_url="http://fake", cache=Cache(), max_retries=1)
    assert len(keys) == 2 and keys[0] != keys[1]
