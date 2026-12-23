"""RAG Function Calling 循环测试：假模型与假检索工具，不访问模型或 Chroma。"""

import json
from types import SimpleNamespace

import evalkit.rag_agent as rag_agent


SYSTEM_PROMPT = "只能依据检索资料回答"
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_reports",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "retriever": {"type": "string", "default": "rrf"},
                },
                "required": ["query"],
            },
        },
    }
]


def _msg(tool_calls=None, content=None):
    def dump():
        data = {"role": "assistant"}
        if content is not None:
            data["content"] = content
        if tool_calls is not None:
            data["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.function.name,
                        "arguments": call.function.arguments,
                    },
                }
                for call in tool_calls
            ]
        return data

    return SimpleNamespace(
        model_dump=lambda exclude_none=True: dump(),
        content=content,
        tool_calls=tool_calls,
    )


def _call(arguments=None, *, name="search_reports", call_id="call_1"):
    if arguments is None:
        arguments = {"query": "测试查询"}
    if not isinstance(arguments, str):
        arguments = json.dumps(arguments, ensure_ascii=False)
    return SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(name=name, arguments=arguments),
    )


def _resp(msg):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=msg)],
        usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1, total_tokens=2),
    )


class FakeCompletions:
    def __init__(self, script):
        self.script = script
        self.requests = []

    def create(self, model, messages, tools):
        self.requests.append({
            "model": model,
            "messages": [dict(message) for message in messages],
            "tools": tools,
        })
        return _resp(self.script.pop(0))


class FakeClient:
    def __init__(self, script, **_):
        self.chat = SimpleNamespace(completions=FakeCompletions(script))


def _run(script, monkeypatch, tool_functions=None, history=None):
    client = FakeClient(script)
    monkeypatch.setattr(rag_agent, "OpenAI", lambda **kwargs: client)
    monkeypatch.setattr("evalkit.observability.enabled", lambda: False)
    run = rag_agent.run_rag_agent(
        "测试输入",
        SYSTEM_PROMPT,
        TOOLS,
        tool_functions or {"search_reports": lambda **kwargs: {"results": []}},
        model="fake-model",
        base_url="http://fake.local/v1",
        api_key="fake-key",
        history=history,
    )
    return run, client


def test_tool_result_is_returned_before_grounded_final_answer(monkeypatch):
    evidence = {
        "query": "回撤 指标",
        "retriever": "bm25",
        "results": [{"doc_id": "report-001", "content": "最大回撤为 12%"}],
    }
    script = [
        _msg(tool_calls=[_call({"query": "回撤 指标", "retriever": "bm25"})]),
        _msg(content="最大回撤为 12% [report-001]"),
    ]

    run, client = _run(script, monkeypatch, {"search_reports": lambda **kwargs: evidence})

    assert run.error is None
    assert run.final_text == "最大回撤为 12% [report-001]"
    assert run.tool_calls == [{
        "name": "search_reports",
        "arguments": {"query": "回撤 指标", "retriever": "bm25"},
    }]
    assert run.retrieval_trace == [{
        "query": "回撤 指标",
        "retriever": "bm25",
        "results": evidence["results"],
        "error": None,
    }]
    assert run.rounds == 2
    assert run.prompt_tokens == 2
    assert run.completion_tokens == 2
    tool_message = next(message for message in run.messages if message["role"] == "tool")
    assert json.loads(tool_message["content"]) == evidence
    assert client.chat.completions.requests[1]["messages"][-1] == tool_message


def test_empty_retrieval_is_passed_through_for_refusal(monkeypatch):
    empty_result = {"query": "不存在的主题", "retriever": "rrf", "results": []}
    script = [
        _msg(tool_calls=[_call({"query": "不存在的主题"})]),
        _msg(content="资料中未提及"),
    ]

    run, _ = _run(
        script,
        monkeypatch,
        {"search_reports": lambda **kwargs: empty_result},
    )

    assert run.final_text == "资料中未提及"
    assert run.error is None
    assert run.retrieval_trace[0]["retriever"] == "rrf"
    assert run.retrieval_trace[0]["results"] == []
    tool_message = next(message for message in run.messages if message["role"] == "tool")
    assert json.loads(tool_message["content"]) == empty_result


def test_invalid_tool_arguments_are_reported_without_calling_tool(monkeypatch):
    called = False

    def should_not_run(**kwargs):
        nonlocal called
        called = True
        return {"results": []}

    run, client = _run(
        [_msg(tool_calls=[_call('{"query":')])],
        monkeypatch,
        {"search_reports": should_not_run},
    )

    assert not called
    assert run.error.startswith("工具参数不是合法 JSON")
    assert run.tool_calls == [{
        "name": "search_reports",
        "arguments": None,
        "raw": '{"query":',
    }]
    assert run.retrieval_trace == []
    assert run.messages[-1]["role"] == "assistant"
    assert len(client.chat.completions.requests) == 1


def test_unknown_tool_error_is_returned_to_model(monkeypatch):
    script = [
        _msg(tool_calls=[_call(name="delete_reports")]),
        _msg(content="无法使用该工具"),
    ]

    run, client = _run(script, monkeypatch)

    assert run.error is None
    assert run.final_text == "无法使用该工具"
    tool_message = next(message for message in run.messages if message["role"] == "tool")
    assert json.loads(tool_message["content"]) == {"error": "未知工具 delete_reports"}
    assert client.chat.completions.requests[1]["messages"][-1] == tool_message


def test_tool_rounds_are_capped(monkeypatch):
    monkeypatch.setattr(rag_agent, "MAX_TOOL_ROUNDS", 2)
    script = [
        _msg(tool_calls=[_call(call_id="call_1")]),
        _msg(tool_calls=[_call(call_id="call_2")]),
    ]

    run, client = _run(script, monkeypatch)

    assert run.error == "超过 2 轮工具调用仍未给出最终回答"
    assert run.rounds == 2
    assert len(run.tool_calls) == 2
    assert len(run.retrieval_trace) == 2
    assert len(client.chat.completions.requests) == 2
    assert run.messages[-1]["role"] == "tool"


def test_retrieval_exception_is_isolated_and_traced(monkeypatch):
    def broken_search(query, retriever="rrf"):
        raise RuntimeError("index unavailable")

    script = [
        _msg(tool_calls=[_call({"query": "换种写法"})]),
        _msg(content="资料中未提及"),
    ]

    run, _ = _run(script, monkeypatch, {"search_reports": broken_search})

    assert run.error is None
    assert run.final_text == "资料中未提及"
    assert run.retrieval_trace == [{
        "query": "换种写法",
        "retriever": "rrf",
        "results": [],
        "error": "RuntimeError: index unavailable",
    }]
    tool_message = next(message for message in run.messages if message["role"] == "tool")
    assert json.loads(tool_message["content"]) == {"error": "RuntimeError: index unavailable"}


def test_history_is_continued_and_returned(monkeypatch):
    history = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "旧问题"},
        {"role": "assistant", "content": "旧回答"},
    ]

    run, client = _run([_msg(content="新回答")], monkeypatch, history=history)

    assert run.messages is history
    assert run.messages[-2:] == [
        {"role": "user", "content": "测试输入"},
        {"role": "assistant", "content": "新回答"},
    ]
    first_request_messages = client.chat.completions.requests[0]["messages"]
    assert first_request_messages[:3] == history[:3]
    assert first_request_messages[-1] == {"role": "user", "content": "测试输入"}
    assert sum(message["role"] == "system" for message in first_request_messages) == 1


def _run_with_connection(monkeypatch, **connection):
    client = FakeClient([_msg(content="完成")])
    client_kwargs = {}

    def fake_openai(**kwargs):
        client_kwargs.update(kwargs)
        return client

    monkeypatch.setattr(rag_agent, "OpenAI", fake_openai)
    monkeypatch.setattr("evalkit.observability.enabled", lambda: False)
    run = rag_agent.run_rag_agent(
        "测试输入",
        SYSTEM_PROMPT,
        TOOLS,
        {"search_reports": lambda **kwargs: {"results": []}},
        **connection,
    )
    return run, client, client_kwargs


def test_project_defaults_are_used_for_model_and_kimi_endpoint(monkeypatch):
    monkeypatch.delenv("RAG_MODEL", raising=False)
    monkeypatch.delenv("RAG_BASE_URL", raising=False)
    monkeypatch.setenv("KIMI_API_KEY", "real-kimi-key")

    run, client, client_kwargs = _run_with_connection(monkeypatch)

    assert run.final_text == "完成"
    assert client.chat.completions.requests[0]["model"] == rag_agent.DEFAULT_MODEL
    assert client_kwargs == {
        "api_key": "real-kimi-key",
        "base_url": rag_agent.KIMI_BASE_URL,
    }


def test_local_env_endpoint_uses_ollama_placeholder_without_kimi_key(monkeypatch):
    monkeypatch.setenv("RAG_MODEL", "local-model")
    monkeypatch.setenv("RAG_BASE_URL", "http://localhost:11434/v1")
    monkeypatch.delenv("KIMI_API_KEY", raising=False)

    run, client, client_kwargs = _run_with_connection(monkeypatch)

    assert run.error is None
    assert client.chat.completions.requests[0]["model"] == "local-model"
    assert client_kwargs == {
        "api_key": "ollama",
        "base_url": "http://localhost:11434/v1",
    }


def test_kimi_endpoint_requires_real_key(monkeypatch):
    monkeypatch.delenv("KIMI_API_KEY", raising=False)
    monkeypatch.setattr(
        rag_agent,
        "OpenAI",
        lambda **kwargs: (_ for _ in ()).throw(AssertionError("不应创建客户端")),
    )

    try:
        rag_agent.run_rag_agent(
            "测试输入",
            SYSTEM_PROMPT,
            TOOLS,
            {"search_reports": lambda **kwargs: {"results": []}},
            base_url=rag_agent.KIMI_BASE_URL,
        )
    except ValueError as e:
        assert "KIMI_API_KEY" in str(e)
        assert "Kimi 官方端点" in str(e)
    else:
        raise AssertionError("Kimi 官方端点缺少真实 Key 时应报错")
