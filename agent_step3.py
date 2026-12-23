"""agent_step3.py — 基于 search_reports 的交互式研究资料问答 Agent。

运行：RAG_MODEL=<model> RAG_BASE_URL=<url> uv run python agent_step3.py
也可用 --model / --base-url 参数覆盖环境变量。
"""

import argparse
import json
import os
from pathlib import Path

from pydantic import BaseModel, Field

from evalkit.rag_agent import resolve_connection, run_rag_agent
from tools_rag import search_reports

PROMPT_PATH = Path(__file__).resolve().parent / "prompts" / "step3_rag_system_v1.txt"
FALLBACK_SYSTEM_PROMPT = """你是一名基于研究资料回答问题的助手。回答只能依据 search_reports 工具返回的资料，不得使用常识、模型记忆或外部信息补充答案。
每个关键结论后必须紧跟真实返回的 doc_id 引用，将 doc_id 原值放入方括号，可连续引用多个 ID；不得创造、猜测或改写 ID。
资料不足时明确回答“资料中未提及”。可以改写查询再次检索，但不得根据常识补齐答案。"""

SYSTEM_PROMPT = (
    PROMPT_PATH.read_text(encoding="utf-8")
    if PROMPT_PATH.exists()
    else FALLBACK_SYSTEM_PROMPT
)


class SearchReportsParams(BaseModel):
    query: str = Field(description="用于检索研究资料的查询，可针对问题改写")
    retriever: str = Field(default="rrf", description="检索器名称，默认使用 rrf")


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_reports",
            "description": "检索研究资料，返回带 doc_id 的证据片段；回答只能依据这些资料。",
            "parameters": SearchReportsParams.model_json_schema(),
        },
    }
]

TOOL_FUNCTIONS = {"search_reports": search_reports}


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 3 研究资料 RAG Agent")
    parser.add_argument(
        "--model",
        default=os.environ.get("RAG_MODEL"),
        help="模型名，也可用 RAG_MODEL；缺省使用项目 DEFAULT_MODEL",
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("RAG_BASE_URL"),
        help="OpenAI 兼容端点，也可用 RAG_BASE_URL；缺省使用项目 KIMI_BASE_URL",
    )
    args = parser.parse_args()
    try:
        args.model, args.base_url, args.api_key = resolve_connection(args.model, args.base_url)
    except ValueError as e:
        parser.error(str(e))

    messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
    print("研究资料问答 Agent Step 3（输入 q 退出）")
    while True:
        try:
            user_text = input("你: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            break
        if user_text.lower() in {"q", "quit", "exit"}:
            break
        if not user_text:
            continue

        run = run_rag_agent(
            user_text,
            SYSTEM_PROMPT,
            TOOLS,
            TOOL_FUNCTIONS,
            model=args.model,
            base_url=args.base_url,
            api_key=args.api_key,
            history=messages,
        )
        messages = run.messages
        for call in run.tool_calls:
            call_args = json.dumps(call["arguments"], ensure_ascii=False)
            print(f"  调用工具 {call['name']}({call_args[:150]})")
        for trace in run.retrieval_trace:
            print(
                f"  检索 query={trace['query']!r} retriever={trace['retriever']!r} "
                f"结果数={len(trace['results'] or [])}"
            )
            if trace["error"]:
                print(f"  检索错误: {trace['error']}")
        if run.error:
            print(f"运行错误: {run.error}")
        print(f"\n{run.final_text}\n")


if __name__ == "__main__":
    main()
