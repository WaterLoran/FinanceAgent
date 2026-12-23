"""Step 4 统一金融 Agent：Step 1 SOP + Step 2 SQL + Step 3 RAG + 幻觉门禁。"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from agent_step2 import SCHEMA_DDL
from agent_step2 import TOOLS as FUND_SQL_TOOLS
from agent_step3 import TOOL_FUNCTIONS as RAG_FUNCTIONS
from agent_step3 import TOOLS as RAG_TOOLS
from agent_step2 import TOOL_FUNCTIONS as FUND_SQL_FUNCTIONS
from evalkit.agent import AgentResponseCache
from evalkit.integrated_agent import run_integrated_agent
from evalkit.llm import DEFAULT_MODEL, KIMI_BASE_URL
from evalkit.rag_agent import resolve_connection

PROMPT_PATH = Path("prompts/step4_unified_agent_system_v1.txt")
SYSTEM_PROMPT = PROMPT_PATH.read_text(encoding="utf-8").replace("{{schema_ddl}}", SCHEMA_DDL)
TOOLS = [*FUND_SQL_TOOLS, *RAG_TOOLS]
TOOL_FUNCTIONS = {**FUND_SQL_FUNCTIONS, **RAG_FUNCTIONS}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Step 4 统一金融 Agent")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--base-url", default=KIMI_BASE_URL)
    parser.add_argument("--no-quality-gate", action="store_true", help="关闭 RAG 事实支撑门禁")
    parser.add_argument("--input", help="只运行这一条输入；缺省进入多轮交互")
    parser.add_argument("--trace-path", help="将完整运行轨迹写入指定 JSON")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    try:
        model, base_url, api_key = resolve_connection(args.model, args.base_url)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    cache = AgentResponseCache(Path("results/step4/agent_cache.jsonl"))
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    def one_turn(user_text: str):
        nonlocal messages
        run = run_integrated_agent(
            user_text,
            SYSTEM_PROMPT,
            TOOLS,
            TOOL_FUNCTIONS,
            model=model,
            base_url=base_url,
            api_key=api_key,
            cache=cache,
            history=messages,
            quality_gate=not args.no_quality_gate,
        )
        messages = run.messages
        for call in run.tool_calls:
            print(f"工具 {call['name']}({json.dumps(call['arguments'], ensure_ascii=False)})")
        print(f"SQL 纠错={run.sql_retries}，门禁拦截={run.guard_blocks}，"
              f"质检={run.quality_status}，重写={run.rewrite_count}")
        print(run.final_text)
        if args.trace_path:
            path = Path(args.trace_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(
                    {**asdict(run), "total_tokens": run.total_tokens},
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
        return run

    if args.input:
        run = one_turn(args.input)
        if run.error:
            raise SystemExit(run.error)
        return

    print("统一金融 Agent Step 4（输入 q 退出）")
    while True:
        try:
            user_text = input("你: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if user_text.lower() in {"q", "quit", "exit"}:
            break
        if user_text:
            one_turn(user_text)


if __name__ == "__main__":
    main()
