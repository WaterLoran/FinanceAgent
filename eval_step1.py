"""Step 1 评测入口（薄组装层）：基金查询 Agent 的 Function Calling 评测。

所有逻辑在 evalkit/agent.py，这里只做：加载用例 → 跑 Agent → 判分 → 汇总。

运行：uv run python eval_step1.py
"""

import json
from datetime import datetime
from pathlib import Path

from agent_step1 import SYSTEM_PROMPT, TOOL_FUNCTIONS, TOOLS
from evalkit.agent import grade_case, ground_truth_codes, load_agent_cases, run_agent
from evalkit.llm import DEFAULT_MODEL

EVAL_NAME = "step1"
CASES_FILE = "evals/step1_cases.jsonl"


def main() -> None:
    cases = load_agent_cases(CASES_FILE)
    run_id = f"{datetime.now():%Y%m%d_%H%M%S}_{DEFAULT_MODEL}"
    run_path = Path("results") / EVAL_NAME / f"{run_id}.jsonl"
    run_path.parent.mkdir(parents=True, exist_ok=True)

    records = []
    for i, case in enumerate(cases, 1):
        truth = ground_truth_codes(case.expected_args) if case.grader == "filter" else None
        run = run_agent(case.input, SYSTEM_PROMPT, TOOLS, TOOL_FUNCTIONS, DEFAULT_MODEL)
        grade = grade_case(case, run, truth)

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
