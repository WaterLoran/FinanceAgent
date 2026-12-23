"""可观测性层：本地 Langfuse 集成（适配 langfuse SDK v5 的 OTel 架构）。

设计原则：未配置 LANGFUSE_* 环境变量时，这里的一切都是空操作，
评测流程完全不感知它的存在。

需要 .env 中配置：
    LANGFUSE_PUBLIC_KEY=pk-lf-...
    LANGFUSE_SECRET_KEY=sk-lf-...
    LANGFUSE_HOST=http://localhost:3000
"""

import os

from dotenv import load_dotenv

load_dotenv()

_state: dict = {"enabled": None, "client": None, "observed": None, "observed_agent": None}


def enabled() -> bool:
    if _state["enabled"] is None:
        configured = all(
            os.environ.get(k)
            for k in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY")
        ) and bool(_host())
        if configured:
            try:
                import langfuse  # noqa: F401
            except ImportError:
                print("提示：已配置 LANGFUSE_* 但未安装 langfuse，请运行 uv add langfuse")
                configured = False
        _state["enabled"] = configured
        if configured:
            print(f"Langfuse 观测已启用：{_host()}")
    return _state["enabled"]


def _host() -> str:
    """兼容 LANGFUSE_HOST 与 LANGFUSE_BASE_URL 两种写法。"""
    return os.environ.get("LANGFUSE_HOST") or os.environ.get("LANGFUSE_BASE_URL", "")


def _client():
    if _state["client"] is None:
        from langfuse import Langfuse

        _state["client"] = Langfuse(
            public_key=os.environ["LANGFUSE_PUBLIC_KEY"],
            secret_key=os.environ["LANGFUSE_SECRET_KEY"],
            host=_host(),
        )
    return _state["client"]


def _observed_fn():
    """@observe 装饰的包装函数：一次评测用例 = 一个 trace（懒加载，避免无条件引入 SDK）。"""
    if _state["observed"] is None:
        from langfuse import observe

        @observe(capture_input=False, capture_output=False)
        async def _run(case, run_id: str, fn, output_getter):
            client = _client()
            client.update_current_span(
                name=f"{case.id}｜{case.tag}",
                input={"input": case.input, "expected": case.expected},
                metadata={"run_id": run_id, "tag": case.tag},
            )
            try:
                result = await fn()
                output = output_getter()
                if output is not None:
                    client.update_current_span(output=output)
                return result
            finally:
                client.flush()

        _state["observed"] = _run
    return _state["observed"]


async def observe_case(case, run_id: str, fn, output_getter=lambda: None):
    """把一次用例的执行包成一个 trace；未启用时直接执行 fn。"""
    if not enabled():
        return await fn()
    return await _observed_fn()(case, run_id, fn, output_getter)


def _observed_agent_fn():
    """@observe 装饰的同步包装：一次 Agent 用例 = 一个 trace（Step 1 及以后）。

    按企业级埋点标准喂满 Traces 列表的过滤维度：
    trace tags / trace name / environment / session_id / user_id / metadata / prompt。
    """
    if _state["observed_agent"] is None:
        from langfuse import observe

        @observe(capture_input=False, capture_output=False)
        def _run(case, run_id: str, fn, output_getter, ctx):
            from langfuse import propagate_attributes

            client = _client()
            client.update_current_span(
                name=f"{case.id}｜{case.tag}",
                input={"input": case.input, "expected_args": case.expected_args},
                metadata={"run_id": run_id, "tag": case.tag, "grader": case.grader},
            )
            tags = list(dict.fromkeys(
                [run_id, case.tag, case.grader, ctx.get("model", ""),
                 ctx.get("step", "step1")]))
            try:
                with propagate_attributes(
                    tags=tags,
                    trace_name=f"{case.id}｜{case.tag}",
                    environment=ctx.get("environment", "eval"),
                    session_id=run_id,          # 一次评测 run = 一个 session，可按 run 聚合看
                    user_id=ctx.get("model"),   # 被测模型当 user，回答“这个 trace 是谁产的”
                    prompt=ctx.get("prompt_client"),  # 已注册的 Prompt 才能关联出 Prompt Name/Version
                    metadata={"run_id": run_id, **ctx.get("trace_metadata", {})},
                ):
                    result = fn()
                output = output_getter()
                if output is not None:
                    client.update_current_span(output=output)
                return result
            finally:
                client.flush()

        _state["observed_agent"] = _run
    return _state["observed_agent"]


def observe_agent_case(case, run_id: str, fn, output_getter=lambda: None, *, ctx=None):
    """同步版：包一次 Agent 用例（可能含多轮工具调用）为一个 trace；未启用时直接执行。

    ctx: {model, environment, prompt_name, trace_metadata}，填充 trace 级过滤维度。
    """
    if not enabled():
        return fn()
    return _observed_agent_fn()(case, run_id, fn, output_getter, ctx or {})


def observe_tool_call(name: str, arguments: dict, fn):
    """在 Agent trace 内把一次工具调用记录为 tool 类型的子 span。

    埋点故障只打印不抛出，绝不影响评测本身；fn 的异常原样向上抛。
    """
    if not enabled():
        return fn()
    try:
        cm = _client().start_as_current_observation(
            as_type="tool", name=f"tool:{name}", input=arguments)
        span = cm.__enter__()
    except Exception as e:
        print(f"langfuse tool span 创建失败（不影响评测）：{e}")
        return fn()
    error: Exception | None = None
    result = None
    try:
        result = fn()
    except Exception as e:  # fn 自身的异常：记下后原样上抛
        error = e
    try:
        if error is None:
            span.update(output=result)
        else:
            span.update(level="ERROR", status_message=str(error)[:200])
        cm.__exit__(type(error) if error else None, error, None)
    except Exception as e:
        print(f"langfuse tool span 关闭失败（不影响评测）：{e}")
    if error is not None:
        raise error
    return result


def mark_current_span(level: str | None = None, status_message: str = "") -> None:
    """给当前 trace 的根 span 标状态（如判分失败标 ERROR），未启用时为空操作。"""
    if not enabled():
        return
    _client().update_current_span(level=level, status_message=status_message)


def get_or_create_prompt(name: str, prompt_text: str):
    """在 Langfuse Prompt Management 里取或建 Prompt，让 generation 能关联 Prompt Name/Version。

    未启用时返回 None；Prompt 进管理后还带版本追踪，改 system prompt 即新版本。
    """
    if not enabled():
        return None
    client = _client()
    try:
        return client.get_prompt(name)
    except Exception:
        return client.create_prompt(name=name, prompt=prompt_text, labels=["production"])


def score_current_trace(name: str, value: float, comment: str = "") -> None:
    """把判分结果作为 score 挂到当前 trace 上，trace 与评测分数关联。"""
    if not enabled():
        return
    try:
        _client().score_current_trace(name=name, value=value, comment=comment)
    except Exception as e:
        print(f"langfuse 打分失败（不影响评测）：{e}")
