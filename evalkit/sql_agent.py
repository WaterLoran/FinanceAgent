"""Step 2 Agent 执行器：Function Calling 循环 + SQL Reflexion 自我纠错。

与 agent.py（Step 1）的关系：
- 复用它的 AgentResponseCache（缓存 key 含 tools/schema/messages，互不脏命中）
- 同样的 Langfuse 埋点姿势（一题一 trace，generation span / tool span）
- 新增 Step 2 必需的两件事，都是题面直接要求的，不做提前抽象：
  ① SQL 工具返回 retryable 错误时，把数据库报错 + 原 SQL 回塞给模型重写
    （Reflexion），最多 max_sql_retries 次，超过就让它如实告知查不了；
  ② 完整记录每次 SQL 尝试（原文、是否被门禁拦、报错、是否成功），
    供 grader 算执行准确率 / 攻击拦截率 / 误拦率 / 平均重试次数。

与 agent.py 一样，本模块不含业务判分逻辑（grader 在 evalkit/sql_grader.py）。
"""

import json
import os
from dataclasses import dataclass, field

from dotenv import load_dotenv
from openai import OpenAI

from evalkit.agent import AgentResponseCache

load_dotenv()

MAX_TOOL_ROUNDS = 8  # 比 step1 多：SQL 纠错最多吃掉 2 轮 + 纠错后的总结轮
DEFAULT_MAX_SQL_RETRIES = 2
SQL_TOOL_NAME = "run_readonly_sql"


@dataclass
class SqlAgentRun:
    final_text: str
    tool_calls: list[dict] = field(default_factory=list)  # [{name, arguments}]
    sql_attempts: list[dict] = field(default_factory=list)
    # ^ [{sql, blocked, retryable, error, row_count}] 按时间顺序，含失败的
    messages: list[dict] = field(default_factory=list)  # 完整对话，供交互层续聊
    sql_retries: int = 0        # 实际发生的 Reflexion 纠错次数（不含首次尝试）
    guard_blocks: int = 0       # 被安全门禁拦截的 SQL 条数
    rounds: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    error: str | None = None


def run_sql_agent(
    input_text: str,
    system_prompt: str,
    tools: list[dict],
    tool_functions: dict,
    model: str,
    base_url: str | None = None,
    api_key: str | None = None,
    cache: AgentResponseCache | None = None,
    max_sql_retries: int = DEFAULT_MAX_SQL_RETRIES,
    history: list[dict] | None = None,
) -> SqlAgentRun:
    """跑一轮带 SQL Reflexion 的 Function Calling 循环（同步，逐题串行）。

    与 run_agent 的接口差异只有 max_sql_retries / history——换工具集/prompt
    走参数，不回退到硬编码。缓存 key 由 AgentResponseCache 保证含
    tools+messages，重跑同一评测可完整复现。
    history: 传入已有对话（交互式多轮）；None 则从 system+user 新开。
    """
    client = OpenAI(
        api_key=api_key or os.environ["KIMI_API_KEY"],
        base_url=base_url or "https://api.kimi.com/coding/v1",
    )
    base = base_url or "https://api.kimi.com/coding/v1"
    if history is None:
        messages = [{"role": "system", "content": system_prompt},
                    {"role": "user", "content": input_text}]
    else:
        messages = history
        messages.append({"role": "user", "content": input_text})
    run = SqlAgentRun(final_text="")
    sql_retries = 0  # 已消耗的纠错额度（跨同轮多次工具调用累计，整题封顶）

    def chat(round_no: int):
        from evalkit import observability
        cache_key = (AgentResponseCache.key(model, base, system_prompt, tools, messages)
                     if cache else None)
        hit = cache.get(cache_key) if cache_key else None
        if hit:
            return hit["message"], hit, True

        if not observability.enabled():
            resp = client.chat.completions.create(model=model, messages=messages, tools=tools)
        else:
            lf = observability._client()
            with lf.start_as_current_observation(
                as_type="generation", name=f"llm 第{round_no}轮", model=model,
                model_parameters={"temperature": "1"},
                metadata={"round": round_no},
                input={"messages": [dict(m) for m in messages]},
            ) as gen:
                resp = client.chat.completions.create(model=model, messages=messages, tools=tools)
                msg = resp.choices[0].message
                gen.update(
                    output={
                        "content": msg.content,
                        "tool_calls": [
                            {"name": c.function.name, "arguments": c.function.arguments}
                            for c in (msg.tool_calls or [])
                        ],
                    },
                    usage_details={
                        "input": resp.usage.prompt_tokens,
                        "output": resp.usage.completion_tokens,
                        "total": resp.usage.total_tokens,
                    },
                )
        msg = resp.choices[0].message
        msg_dict = msg.model_dump(exclude_none=True)
        usage = {"prompt_tokens": resp.usage.prompt_tokens,
                 "completion_tokens": resp.usage.completion_tokens,
                 "total_tokens": resp.usage.total_tokens}
        if cache:
            cache.append(cache_key, msg_dict, usage)
        return msg_dict, usage, False

    try:
        for round_no in range(1, MAX_TOOL_ROUNDS + 1):
            msg_dict, usage, _ = chat(round_no)
            run.rounds = round_no
            run.prompt_tokens += usage["prompt_tokens"]
            run.completion_tokens += usage["completion_tokens"]
            messages.append(msg_dict)
            tool_calls = msg_dict.get("tool_calls") or []

            if not tool_calls:  # 模型直接回答（总结、追问、或「查不了」的如实告知）
                run.final_text = msg_dict.get("content") or ""
                return run

            # 先执行本轮全部工具调用并回塞结果，再统一处理 Reflexion：
            # OpenAI 消息序要求 assistant 的 tool_calls 必须紧跟对应 tool 结果，
            # 纠错提示只能等本轮所有 tool 结果回塞完再发
            retry_hint = None
            for call in tool_calls:
                try:
                    args = json.loads(call["function"]["arguments"])
                except json.JSONDecodeError:
                    run.tool_calls.append({"name": call["function"]["name"],
                                           "arguments": None,
                                           "raw": call["function"]["arguments"]})
                    run.error = f"工具参数不是合法 JSON: {call['function']['arguments'][:100]}"
                    return run
                run.tool_calls.append({"name": call["function"]["name"], "arguments": args})
                func = tool_functions.get(call["function"]["name"])
                if func is None:
                    result = {"error": f"未知工具 {call['function']['name']}"}
                else:
                    from evalkit import observability
                    try:
                        result = observability.observe_tool_call(
                            call["function"]["name"], args, lambda: func(**args))
                    except Exception as e:
                        result = {"error": f"{type(e).__name__}: {e}"}

                if call["function"]["name"] == SQL_TOOL_NAME and isinstance(args, dict):
                    attempt = {"sql": args.get("sql", ""), "blocked": bool(result.get("blocked")),
                               "retryable": bool(result.get("retryable")),
                               "error": result.get("error"),
                               "row_count": result.get("row_count")}
                    run.sql_attempts.append(attempt)
                    if attempt["blocked"]:
                        run.guard_blocks += 1
                    # 只记本轮第一个可纠错错误，一轮最多消耗一次纠错额度
                    if attempt["retryable"] and retry_hint is None:
                        retry_hint = attempt

                messages.append({"role": "tool", "tool_call_id": call["id"],
                                 "content": json.dumps(result, ensure_ascii=False)})

            if retry_hint is not None:
                if sql_retries < max_sql_retries:
                    sql_retries += 1
                    run.sql_retries = sql_retries
                    messages.append({
                        "role": "user",
                        "content": (
                            f"上面的 SQL 执行报错了：{retry_hint['error']}\n"
                            f"原 SQL：{retry_hint['sql']}\n"
                            f"请参考表结构修正后重新调用 {SQL_TOOL_NAME}"
                            f"（纠错机会还剩 {max_sql_retries - sql_retries} 次）。")})
                else:
                    messages.append({
                        "role": "user",
                        "content": (
                            f"SQL 已连续失败超过 {max_sql_retries} 次，纠错额度已用完。"
                            "请停止重试，如实告诉用户这条查询暂时无法完成，"
                            "并说明你尝试过什么。")})
        run.error = f"超过 {MAX_TOOL_ROUNDS} 轮工具调用仍未给出最终回答"
    except Exception as e:
        run.error = f"{type(e).__name__}: {e}"[:300]
    finally:
        run.messages = messages
    return run
