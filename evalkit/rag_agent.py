"""Step 3 RAG Agent 执行器：同步 Function Calling 循环与检索轨迹记录。"""

import json
import os
from dataclasses import dataclass, field

from dotenv import load_dotenv
from openai import OpenAI

from evalkit.agent import AgentResponseCache
from evalkit.llm import DEFAULT_MODEL, KIMI_BASE_URL

load_dotenv()

MAX_TOOL_ROUNDS = 8
RETRIEVAL_TOOL_NAME = "search_reports"


@dataclass
class RagAgentRun:
    final_text: str
    tool_calls: list[dict] = field(default_factory=list)
    retrieval_trace: list[dict] = field(default_factory=list)
    messages: list[dict] = field(default_factory=list)
    rounds: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    error: str | None = None


def resolve_connection(
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
) -> tuple[str, str, str]:
    """按显式参数、RAG 环境变量、项目缺省的顺序解析连接配置。"""
    resolved_model = model or os.environ.get("RAG_MODEL") or DEFAULT_MODEL
    resolved_base_url = base_url or os.environ.get("RAG_BASE_URL") or KIMI_BASE_URL
    if api_key:
        resolved_api_key = api_key
    elif "api.kimi.com" not in resolved_base_url:
        resolved_api_key = "ollama"
    else:
        resolved_api_key = os.environ.get("KIMI_API_KEY")
        if not resolved_api_key:
            raise ValueError("Kimi 官方端点需要真实 KIMI_API_KEY，请通过 api_key 参数或环境变量提供")
    return resolved_model, resolved_base_url, resolved_api_key


def run_rag_agent(
    input_text: str,
    system_prompt: str,
    tools: list[dict],
    tool_functions: dict,
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    cache: AgentResponseCache | None = None,
    history: list[dict] | None = None,
) -> RagAgentRun:
    """运行一轮 RAG Function Calling，并记录每次检索的输入、结果与错误。"""
    model, base, resolved_api_key = resolve_connection(model, base_url, api_key)
    client = OpenAI(api_key=resolved_api_key, base_url=base)
    if history is None:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": input_text},
        ]
    else:
        messages = history
        messages.append({"role": "user", "content": input_text})
    run = RagAgentRun(final_text="")

    def chat(round_no: int):
        from evalkit import observability

        cache_key = (
            AgentResponseCache.key(model, base or "", system_prompt, tools, messages)
            if cache else None
        )
        hit = cache.get(cache_key) if cache_key else None
        if hit:
            return hit["message"], hit, True

        if not observability.enabled():
            resp = client.chat.completions.create(model=model, messages=messages, tools=tools)
        else:
            lf = observability._client()
            with lf.start_as_current_observation(
                as_type="generation",
                name=f"llm 第{round_no}轮",
                model=model,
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
        usage = {
            "prompt_tokens": resp.usage.prompt_tokens,
            "completion_tokens": resp.usage.completion_tokens,
            "total_tokens": resp.usage.total_tokens,
        }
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

            if not tool_calls:
                run.final_text = msg_dict.get("content") or ""
                return run

            for call in tool_calls:
                name = call["function"]["name"]
                raw_arguments = call["function"]["arguments"]
                try:
                    args = json.loads(raw_arguments)
                except json.JSONDecodeError:
                    run.tool_calls.append({"name": name, "arguments": None, "raw": raw_arguments})
                    run.error = f"工具参数不是合法 JSON: {raw_arguments[:100]}"
                    return run

                run.tool_calls.append({"name": name, "arguments": args})
                func = tool_functions.get(name)
                if func is None:
                    result = {"error": f"未知工具 {name}"}
                else:
                    from evalkit import observability

                    try:
                        result = observability.observe_tool_call(
                            name, args, lambda: func(**args)
                        )
                    except Exception as e:
                        result = {"error": f"{type(e).__name__}: {e}"}

                if name == RETRIEVAL_TOOL_NAME:
                    query = args.get("query") if isinstance(args, dict) else None
                    retriever = (
                        args.get("retriever") or "rrf" if isinstance(args, dict) else "rrf"
                    )
                    results = result.get("results", []) if isinstance(result, dict) else result
                    error = result.get("error") if isinstance(result, dict) else None
                    run.retrieval_trace.append({
                        "query": query,
                        "retriever": retriever,
                        "results": results,
                        "error": error,
                    })

                messages.append({
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": json.dumps(result, ensure_ascii=False),
                })

        run.error = f"超过 {MAX_TOOL_ROUNDS} 轮工具调用仍未给出最终回答"
    except Exception as e:
        run.error = f"{type(e).__name__}: {e}"[:300]
    finally:
        run.messages = messages
    return run
