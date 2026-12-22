"""Step 1 评测入口（薄组装层）：基金查询 Agent 的 Function Calling 评测。

所有逻辑在 evalkit/agent.py，这里只做：加载用例 → 跑 Agent → 判分 → 汇总。

运行：
  uv run python eval_step1.py                                # Kimi k2.8preview
  uv run python eval_step1.py --model qwen2.5:0.5b \
      --base-url http://localhost:11434/v1                   # 本地 Ollama（api_key 自动用占位值）
"""

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

from agent_step1 import SYSTEM_PROMPT, TOOL_FUNCTIONS, TOOLS
from evalkit.agent import grade_case, ground_truth_codes, load_agent_cases, run_agent
from evalkit.llm import DEFAULT_MODEL, KIMI_BASE_URL

EVAL_NAME = "step1"
CASES_FILE = "evals/step1_cases.jsonl"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Step 1 Agent 评测")
    p.add_argument("--model", default=DEFAULT_MODEL, help="模型名，默认 Kimi k2.8preview")
    p.add_argument("--base-url", default=KIMI_BASE_URL,
                   help="OpenAI 兼容端点，默认 Kimi；本地 Ollama 用 http://localhost:11434/v1")
    p.add_argument("--cases", default=CASES_FILE, help="评测集 jsonl 路径")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    is_ollama = "localhost" in args.base_url or "127.0.0.1" in args.base_url
    api_key = "ollama" if is_ollama else os.environ["KIMI_API_KEY"]

    cases = load_agent_cases(args.cases)
    safe_model = args.model.replace(":", "_")  # 文件名里不用冒号
    run_id = f"{datetime.now():%Y%m%d_%H%M%S}_{safe_model}"
    run_path = Path("results") / EVAL_NAME / f"{run_id}.jsonl"
    run_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"模型: {args.model}  端点: {args.base_url}  用例: {len(cases)} 题")

    records = []
    for i, case in enumerate(cases, 1):
        truth = ground_truth_codes(case.expected_args) if case.grader == "filter" else None
        box: dict = {}  # 在 trace 闭包里接收 run/grade，供 observe 的 output_getter 使用

        def work(case=case, truth=truth, box=box):
            run = run_agent(case.input, SYSTEM_PROMPT, TOOLS, TOOL_FUNCTIONS,
                            args.model, base_url=args.base_url, api_key=api_key)
            grade = grade_case(case, run, truth)
            box["run"], box["grade"] = run, grade
            # 判分结果挂到当前 trace 上（Langfuse 未启用时是空操作）
            from evalkit import observability
            observability.score_current_trace(
                "correct", 1.0 if grade["correct"] else 0.0, comment=grade["note"])
            return grade["correct"]

        from evalkit import observability
        observability.observe_agent_case(
            case, run_id, work,
            output_getter=lambda box=box: {
                "final_text": (box["run"].final_text or "")[:500],
                "tool_calls": box["run"].tool_calls,
                "note": box["grade"]["note"],
            } if box else None,
        )
        run, grade = box["run"], box["grade"]

        rec = {
            "run_id": run_id, "case_id": case.id, "input": case.input, "tag": case.tag,
            "grader": case.grader, "expected_args": case.expected_args,
            "truth_codes": sorted(truth) if truth is not None else None,
            # 模型实际传的参数，事后定位错在哪的关键证据
            "tool_calls": run.tool_calls,
            "final_text": run.final_text, **grade,
            "prompt_tokens": run.prompt_tokens, "completion_tokens": run.completion_tokens,
            "finished_at": datetime.now().isoformat(timespec="seconds"),
        }
        records.append(rec)
        with run_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        mark = "✓" if grade["correct"] else "✗"
        print(f"[{i:02d}/{len(cases)}] {mark} {case.id} ({case.tag}) {grade['note']}")

    # ---- 三个判分指标 ----
    n_ok = sum(r["correct"] for r in records)
    print(f"\n总通过率：{n_ok}/{len(records)} = {n_ok / len(records):.0%}")

    for tag, metric in [("条件筛选", "overlap"), ("条件筛选", "slot_ok"),
                        ("模糊需澄清", "slot_ok"), ("精确查单只", "slot_ok")]:
        subset = [r for r in records if r["tag"] == tag]
        if not subset:
            continue
        val = sum(bool(r[metric]) for r in subset) / len(subset)
        label = {"overlap": "① 结果集合重合率", "slot_ok": "② 槽位参数准确率"}[metric]
        if tag == "模糊需澄清":
            label = "③ 模糊题正确追问率"
        print(f"  {tag}｜{label}：{val:.0%}（{sum(bool(r[metric]) for r in subset)}/{len(subset)}）")

    wrong = [r for r in records if not r["correct"]]
    if wrong:
        print(f"\n失败案例（{len(wrong)} 条，错因已标注在每条 note 里）：")
        for r in wrong:
            layer = "模型传错参数" if r["grader"] == "filter" and not r["slot_ok"] else \
                    "数据查询不对" if r["grader"] == "filter" else "行为不符合预期"
            print(f"  {r['case_id']} [{layer}] {r['note'][:120]}")
    print(f"\n逐条明细（含模型 arguments）：{run_path}")


if __name__ == "__main__":
    main()
