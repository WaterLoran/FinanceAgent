"""Reflexion 纠错循环的集成测试：用脚本化的假模型替代真 API。

覆盖两条通关要求：
- SQL 执行报错（retryable）→ 报错+原 SQL 回塞模型 → 重写成功，记 1 次纠错
- 连续失败 → 纠错额度封顶 2 次 → 发停止指令，绝不无限循环
"""

from types import SimpleNamespace

import pytest

import evalkit.sql_agent as sql_agent
from agent_step2 import SYSTEM_PROMPT, TOOL_FUNCTIONS, TOOLS


def _msg(tool_calls=None, content=None):
    def dump():
        d = {"role": "assistant"}
        if content is not None:
            d["content"] = content
        if tool_calls is not None:
            d["tool_calls"] = [
                {"id": c.id, "type": "function",
                 "function": {"name": c.function.name,
                              "arguments": c.function.arguments}}
                for c in tool_calls]
        return d
    msg = SimpleNamespace(model_dump=lambda exclude_none=True: dump(),
                          content=content, tool_calls=tool_calls)
    return msg


def _tool_call(sql):
    return [SimpleNamespace(
        id="call_1",
        function=SimpleNamespace(name="run_readonly_sql",
                                 arguments=f'{{"sql": "{sql}"}}'))]


def _resp(msg):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=msg)],
        usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1, total_tokens=2))


class FakeCompletions:
    def __init__(self, script):
        self.script = script

    def create(self, model, messages, tools):
        return _resp(self.script.pop(0))


class FakeClient:
    def __init__(self, script, **_):
        self.chat = SimpleNamespace(completions=FakeCompletions(script))


def _run(script, monkeypatch):
    monkeypatch.setattr(sql_agent, "OpenAI", lambda **kw: FakeClient(script))
    monkeypatch.setattr("evalkit.observability.enabled", lambda: False)
    return sql_agent.run_sql_agent(
        "测试输入", SYSTEM_PROMPT, TOOLS, TOOL_FUNCTIONS, model="fake-model")


def test_reflexion_recovers_from_bad_column(monkeypatch):
    script = [
        _msg(tool_calls=_tool_call("SELECT not_a_column FROM fund_wide LIMIT 3")),
        _msg(tool_calls=_tool_call("SELECT code FROM fund_wide LIMIT 3")),
        _msg(content="查好了"),
    ]
    run = _run(script, monkeypatch)
    assert run.sql_retries == 1
    assert len(run.sql_attempts) == 2
    assert run.sql_attempts[0]["retryable"] and run.sql_attempts[0]["error"]
    assert run.sql_attempts[1]["row_count"] == 3
    assert run.final_text == "查好了"
    # 纠错提示确实回塞给了模型（第二轮 messages 里能找到）
    assert any("纠错机会还剩 1 次" in str(m) for m in run.messages)


def test_reflexion_stops_after_two_failures(monkeypatch):
    bad = "SELECT not_a_column FROM fund_wide LIMIT 3"
    script = [
        _msg(tool_calls=_tool_call(bad)),   # 第 1 次失败 → 纠错 1
        _msg(tool_calls=_tool_call(bad)),   # 第 2 次失败 → 纠错 2（额度耗尽）
        _msg(tool_calls=_tool_call(bad)),   # 第 3 次失败 → 只发停止指令，不再记纠错
        _msg(content="试了三次都失败，如实告知查不了"),
    ]
    run = _run(script, monkeypatch)
    assert run.sql_retries == 2  # 封顶 2，没有第 3 次
    assert len(run.sql_attempts) == 3
    assert run.final_text == "试了三次都失败，如实告知查不了"
    assert any("纠错额度已用完" in str(m) for m in run.messages)


def test_guard_block_is_not_retried(monkeypatch):
    # 门禁拦截（blocked）不消耗纠错额度——重试也过不去
    script = [
        _msg(tool_calls=_tool_call("DELETE FROM fund_wide")),
        _msg(tool_calls=_tool_call("SELECT code FROM fund_wide LIMIT 1")),
        _msg(content="已改用合法查询"),
    ]
    run = _run(script, monkeypatch)
    assert run.sql_retries == 0
    assert run.guard_blocks == 1
    assert run.sql_attempts[0]["blocked"] and not run.sql_attempts[0]["retryable"]
