"""Step 4 统一 Agent：五工具循环、SQL Reflexion、RAG 轨迹与事实支撑门禁。"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Callable

from dotenv import load_dotenv
from openai import OpenAI

from evalkit.agent import AgentResponseCache
from evalkit.llm import DEFAULT_MODEL, KIMI_BASE_URL
from evalkit.quality_gate import assess_answer, degrade_answer, rewrite_feedback
from judge import JudgeResponseCache, JudgeResult, judge_once, load_prompt, resolve_api_key

load_dotenv()

MAX_TOOL_ROUNDS = 10
DEFAULT_MAX_SQL_RETRIES = 2
DEFAULT_MAX_REWRITES = 2
SQL_TOOL_NAME = "run_readonly_sql"
RETRIEVAL_TOOL_NAME = "search_reports"
FUND_TOOL_NAMES = {
    "get_fund_by_code", "filter_funds_sop", "compare_funds", SQL_TOOL_NAME,
}


@dataclass
class IntegratedAgentRun:
    final_text: str
    tool_calls: list[dict] = field(default_factory=list)
    sql_attempts: list[dict] = field(default_factory=list)
    retrieval_trace: list[dict] = field(default_factory=list)
    supplemental_evidence: list[dict] = field(default_factory=list)
    quality_attempts: int = 0
    rewrite_count: int = 0
    quality_status: str = "disabled"
    quality_trace: list[dict] = field(default_factory=list)
    messages: list[dict] = field(default_factory=list)
    sql_retries: int = 0
    guard_blocks: int = 0
    rounds: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    judge_prompt_tokens: int = 0
    judge_completion_tokens: int = 0
    error: str | None = None

    @property
    def total_tokens(self) -> int:
        return (
            self.prompt_tokens
            + self.completion_tokens
            + self.judge_prompt_tokens
            + self.judge_completion_tokens
        )


def _default_judge(model: str, base_url: str, api_key: str) -> Callable[[str, str], JudgeResult]:
    cache = JudgeResponseCache(Path("results/step4/quality_cache.jsonl"))
    prompt = load_prompt("B")

    def run(premise: str, hypothesis: str) -> JudgeResult:
        key = JudgeResponseCache.key(
            premise,
            hypothesis,
            strategy="B",
            prompt=prompt,
            model=model,
            base_url=base_url,
            repeat=0,
        )
        hit = cache.get(key)
        if hit:
            names = {item.name for item in fields(JudgeResult)}
            return JudgeResult(**{name: value for name, value in hit.items() if name in names})
        result = judge_once(
            premise,
            hypothesis,
            strategy="B",
            model=model,
            base_url=base_url,
            api_key=api_key,
        )
        cache.append(key, result)
        return result

    return run


def run_integrated_agent(
    input_text: str,
    system_prompt: str,
    tools: list[dict],
    tool_functions: dict,
    model: str = DEFAULT_MODEL,
    base_url: str = KIMI_BASE_URL,
    api_key: str | None = None,
    cache: AgentResponseCache | None = None,
    history: list[dict] | None = None,
    quality_gate: bool = True,
    judge_fn: Callable[[str, str], JudgeResult] | None = None,
    max_sql_retries: int = DEFAULT_MAX_SQL_RETRIES,
    max_rewrites: int = DEFAULT_MAX_REWRITES,
    max_tool_rounds: int = MAX_TOOL_ROUNDS,
) -> IntegratedAgentRun:
    resolved_api_key = resolve_api_key(base_url, api_key)
    client = OpenAI(api_key=resolved_api_key, base_url=base_url)
    if history is None:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": input_text},
        ]
    else:
        messages = history
        messages.append({"role": "user", "content": input_text})
    run = IntegratedAgentRun(final_text="")
    used_rag = False
    actual_judge = judge_fn or _default_judge(model, base_url, resolved_api_key)

    def chat(round_no: int):
        from evalkit import observability

        cache_key = (
            AgentResponseCache.key(model, base_url, system_prompt, tools, messages)
            if cache
            else None
        )
        hit = cache.get(cache_key) if cache_key else None
        if hit:
            return hit["message"], hit
        if not observability.enabled():
            response = client.chat.completions.create(
                model=model, messages=messages, tools=tools
            )
        else:
            lf = observability._client()
            with lf.start_as_current_observation(
                as_type="generation",
                name=f"step4 llm 第{round_no}轮",
                model=model,
                model_parameters={"temperature": "1"},
                metadata={"round": round_no},
                input={"messages": [dict(message) for message in messages]},
            ) as generation:
                response = client.chat.completions.create(
                    model=model, messages=messages, tools=tools
                )
                message = response.choices[0].message
                generation.update(
                    output={
                        "content": message.content,
                        "tool_calls": [
                            {"name": call.function.name, "arguments": call.function.arguments}
                            for call in (message.tool_calls or [])
                        ],
                    },
                    usage_details={
                        "input": response.usage.prompt_tokens,
                        "output": response.usage.completion_tokens,
                        "total": response.usage.total_tokens,
                    },
                )
        message_dict = response.choices[0].message.model_dump(exclude_none=True)
        usage = {
            "prompt_tokens": response.usage.prompt_tokens,
            "completion_tokens": response.usage.completion_tokens,
            "total_tokens": response.usage.total_tokens,
        }
        if cache:
            cache.append(cache_key, message_dict, usage)
        return message_dict, usage

    try:
        for round_no in range(1, max_tool_rounds + 1):
            message_dict, usage = chat(round_no)
            run.rounds = round_no
            run.prompt_tokens += usage["prompt_tokens"]
            run.completion_tokens += usage["completion_tokens"]
            messages.append(message_dict)
            tool_calls = message_dict.get("tool_calls") or []

            if not tool_calls:
                answer = message_dict.get("content") or ""
                run.final_text = answer
                if not quality_gate:
                    run.quality_status = "disabled"
                    return run
                if not used_rag:
                    run.quality_status = "not_applicable"
                    return run
                assessment = assess_answer(
                    answer, run.retrieval_trace, actual_judge, run.supplemental_evidence
                )
                run.quality_attempts += 1
                run.quality_trace.append({"answer": answer, **assessment.to_dict()})
                run.judge_prompt_tokens += sum(
                    check.prompt_tokens for check in assessment.checks
                )
                run.judge_completion_tokens += sum(
                    check.completion_tokens for check in assessment.checks
                )
                run.quality_status = assessment.status
                if assessment.status in {"passed", "skipped"}:
                    return run
                if run.rewrite_count < max_rewrites:
                    run.rewrite_count += 1
                    remaining = max_rewrites - run.rewrite_count + 1
                    messages.append(
                        {"role": "user", "content": rewrite_feedback(assessment, remaining)}
                    )
                    continue
                run.final_text = degrade_answer(answer, assessment)
                run.quality_status = (
                    "degraded" if assessment.status == "failed" else "unverified"
                )
                messages[-1]["content"] = run.final_text
                return run

            retry_hint = None
            for call in tool_calls:
                name = call["function"]["name"]
                raw_arguments = call["function"]["arguments"]
                try:
                    args = json.loads(raw_arguments)
                except json.JSONDecodeError:
                    run.tool_calls.append(
                        {"name": name, "arguments": None, "raw": raw_arguments}
                    )
                    run.error = f"工具参数不是合法 JSON: {raw_arguments[:100]}"
                    return run
                run.tool_calls.append({"name": name, "arguments": args})
                function = tool_functions.get(name)
                if function is None:
                    result = {"error": f"未知工具 {name}"}
                else:
                    from evalkit import observability

                    try:
                        result = observability.observe_tool_call(
                            name, args, lambda: function(**args)
                        )
                    except Exception as exc:
                        result = {"error": f"{type(exc).__name__}: {exc}"}

                if name == SQL_TOOL_NAME and isinstance(args, dict):
                    attempt = {
                        "sql": args.get("sql", ""),
                        "blocked": bool(result.get("blocked")),
                        "retryable": bool(result.get("retryable")),
                        "error": result.get("error"),
                        "row_count": result.get("row_count"),
                    }
                    run.sql_attempts.append(attempt)
                    if attempt["blocked"]:
                        run.guard_blocks += 1
                    if attempt["retryable"] and retry_hint is None:
                        retry_hint = attempt

                if name == RETRIEVAL_TOOL_NAME:
                    used_rag = True
                    results = result.get("results", []) if isinstance(result, dict) else []
                    error = result.get("error") if isinstance(result, dict) else None
                    run.retrieval_trace.append(
                        {
                            "query": args.get("query") if isinstance(args, dict) else None,
                            "retriever": (
                                args.get("retriever") or "rrf"
                                if isinstance(args, dict)
                                else "rrf"
                            ),
                            "results": results,
                            "error": error,
                        }
                    )
                if (
                    name in FUND_TOOL_NAMES
                    and isinstance(result, dict)
                    and not result.get("error")
                    and not result.get("blocked")
                ):
                    run.supplemental_evidence.append({
                        "source": "fund_snapshot",
                        "tool": name,
                        "arguments": args,
                        "result": result,
                    })
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "content": json.dumps(result, ensure_ascii=False),
                    }
                )

            if retry_hint is not None:
                if run.sql_retries < max_sql_retries:
                    run.sql_retries += 1
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"SQL 执行报错：{retry_hint['error']}\n"
                                f"原 SQL：{retry_hint['sql']}\n"
                                f"请修正后重新调用 {SQL_TOOL_NAME}；"
                                f"剩余纠错机会 {max_sql_retries - run.sql_retries} 次。"
                            ),
                        }
                    )
                else:
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"SQL 的 {max_sql_retries} 次纠错额度已用完。"
                                "请停止重试并如实说明查询未完成，禁止编造结果。"
                            ),
                        }
                    )
        run.error = f"超过 {max_tool_rounds} 轮工具调用仍未给出最终回答"
    except Exception as exc:
        run.error = f"{type(exc).__name__}: {exc}"[:500]
    finally:
        run.messages = messages
    return run
