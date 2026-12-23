"""Step 0 评测入口（薄组装层）。

所有逻辑在 evalkit/，这里只做：加载数据 → 配置执行器 → 跑 → 报告。

运行：uv run python eval_step0.py
"""

import argparse
from datetime import datetime
from pathlib import Path

from evalkit.datasets import load_cases
from evalkit.graders import ExactMatch
from evalkit.llm import DEFAULT_MODEL, load_system_prompt
from evalkit.report import (
    accuracy_by_run,
    diff_runs,
    load_run,
    previous_run,
    print_summary,
    summarize,
    write_markdown,
)
from evalkit.runner import ResponseCache, Runner

EVAL_NAME = "step0"
CASES_FILE = "evals/step0_cases.jsonl"


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 0 基础金融计算评测")
    parser.add_argument("--no-cache", action="store_true", help="禁用响应缓存，强制重新请求模型")
    args = parser.parse_args()

    cases = load_cases(CASES_FILE)
    run_id = f"step0_{datetime.now():%Y%m%d_%H%M%S}_{DEFAULT_MODEL}"
    run_path = Path("results") / EVAL_NAME / f"{run_id}.jsonl"

    runner = Runner(
        model=DEFAULT_MODEL,
        system_prompt=load_system_prompt(),
        run_id=run_id,
        concurrency=5,
        run_path=run_path,
        cache=None if args.no_cache else ResponseCache(),
    )
    records = runner.run(cases, grader=ExactMatch(normalize=True))

    summary = summarize(records)
    prev = previous_run(run_path)
    if prev:
        summary["vs_previous"] = diff_runs(load_run(prev), records)
        d = summary["vs_previous"]
        print(f"\n对比上一个 run（{d['previous_run']}）：")
        print(f"  回归（上次对这次错）：{d['newly_wrong'] or '无'}")
        print(f"  修复（上次错这次对）：{d['newly_right'] or '无'}")

    print_summary(summary)

    report_path = Path("reports") / f"{EVAL_NAME}_latest.md"
    write_markdown(summary, report_path)
    print(f"\n逐条明细：{run_path}")
    print(f"报告：{report_path}")

    print("\n历史 run 汇总（DuckDB）：")
    for row in accuracy_by_run():
        print(f"  {row['run_id']}  {row['correct']}/{row['cases']} = {row['accuracy'] * 100:.0f}%  tokens={row['total_tokens']}")


if __name__ == "__main__":
    main()
