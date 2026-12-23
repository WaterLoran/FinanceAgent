"""Step 1 评测入口（薄组装层）：基金查询 Agent 的 Function Calling 评测。

所有逻辑在 evalkit/agent.py，这里只做：加载用例 → 跑 Agent → 判分 → 汇总。

运行：
  uv run python eval_step1.py                                # Kimi k2.8preview
  uv run python eval_step1.py --model qwen2.5:0.5b \
      --base-url http://localhost:11434/v1                   # 本地 Ollama（api_key 自动用占位值）
  uv run python eval_step1.py --run-id <同前>                # 断点续跑：已完成题自动跳过
  uv run python eval_step1.py --no-cache                     # 禁用响应缓存（默认开）
  uv run python eval_step1.py --check-data                   # 体检基金快照 data/funds.duckdb

模型响应逐轮落盘缓存（results/cache.jsonl），重跑同一评测完整复现（temperature=1 下也一致）。
"""

import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path

from agent_step1 import SYSTEM_PROMPT, TOOL_FUNCTIONS, TOOLS
from evalkit.agent import grade_case, ground_truth_codes, load_agent_cases, run_agent
from evalkit.llm import DEFAULT_MODEL, KIMI_BASE_URL
from evalkit.report import (
    accuracy_by_run,
    diff_runs,
    load_run,
    previous_run,
    print_summary,
    summarize,
    write_markdown,
)

EVAL_NAME = "step1"
CASES_FILE = "evals/step1_cases.jsonl"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Step 1 Agent 评测")
    p.add_argument("--model", default=DEFAULT_MODEL, help="模型名，默认 Kimi k2.8preview")
    p.add_argument("--base-url", default=KIMI_BASE_URL,
                   help="OpenAI 兼容端点，默认 Kimi；本地 Ollama 用 http://localhost:11434/v1")
    p.add_argument("--cases", default=CASES_FILE, help="评测集 jsonl 路径")
    p.add_argument("--check-data", action="store_true",
                   help="只检查评测集对当前快照的健康度（代码是否存在/阈值是否有区分度），不调模型")
    p.add_argument("--update-baseline", action="store_true",
                   help="确认当前快照为新基准后，更新指纹基线文件")
    p.add_argument("--run-id", default=None,
                   help="指定 run_id 可断点续跑：同名 run 文件里已完成的题自动跳过；缺省为时间戳")
    p.add_argument("--no-cache", action="store_true",
                   help="禁用模型响应磁盘缓存（默认启用，缓存 key 含 tools/schema，换工具集不脏命中）")
    return p.parse_args()


BASELINE_FILE = Path("evals/step1_snapshot.json")


def check_baseline(baseline_file: Path = BASELINE_FILE) -> str:
    """对比当前快照指纹与基线：不一致说明考卷被换，历史分数不可直接比。返回当前指纹。"""
    from evalkit.agent import snapshot_fingerprint
    fp, meta = snapshot_fingerprint()
    if not baseline_file.exists():
        baseline_file.parent.mkdir(parents=True, exist_ok=True)
        baseline_file.write_text(json.dumps(
            {"fingerprint": fp, **meta}, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"首次运行，已建立快照基线指纹 {fp}（{meta.get('nav_end_date')}，{meta.get('fund_count')} 只）")
        return fp
    recorded = json.loads(baseline_file.read_text(encoding="utf-8"))
    if recorded["fingerprint"] != fp:
        print(f"⚠️  数据快照已变化（考卷被换了）：基线 {recorded['fingerprint']} "
              f"({recorded.get('nav_end_date')}) → 当前 {fp} ({meta.get('nav_end_date')})")
        print("    历史 run 的分数与新数据不可直接对比；确认新数据是有意重建后，用 --update-baseline 重建基线")
    else:
        print(f"快照指纹一致：{fp}")
    return fp


def check_data_health(cases) -> None:
    """逐题体检：精确查询的代码还在不在、筛选题在当前数据下有没有截断或退化。"""
    from evalkit.agent import count_matching_funds, ground_truth_codes
    from tools_fund import get_fund_by_code
    problems = 0
    for case in cases:
        if case.grader == "args":
            code = (case.expected_args or {}).get("code")
            if "error" in get_fund_by_code(code):
                print(f"  ✗ {case.id}: 代码 {code} 已不在快照里，精确查询题失效")
                problems += 1
        elif case.grader == "filter":
            expected = case.expected_args or {}
            n = len(ground_truth_codes(expected))
            total = count_matching_funds(expected)
            limit = min(max(int(expected.get("limit", 10)), 1), 100)
            flag = ""
            if n == 0 and case.id != "s1_f05":
                flag = "  ← 标准答案为空集（仅 s1_f05 允许刻意空集边界）"
                problems += 1
            elif total > limit:
                flag = f"  ← 满足条件共 {total} 只，超过工具 LIMIT={limit}，标准答案被截断"
                problems += 1
            suffix = "（刻意空集边界）" if case.id == "s1_f05" and n == 0 else ""
            print(f"  {'✓' if not flag else '?'} {case.id}: 标准答案 {n} 只{suffix}{flag}")
    print(f"\n{len(cases)} 题体检完，{problems} 题需要关注")


def main() -> None:
    args = parse_args()
    cases = load_agent_cases(args.cases)

    if args.check_data:
        check_data_health(cases)
        return

    snapshot_fp = check_baseline()
    if args.update_baseline:
        BASELINE_FILE.unlink(missing_ok=True)
        snapshot_fp = check_baseline()
        print("基线已更新")

    # system prompt 注册进 Langfuse Prompt Management，generation 才能挂上 Prompt Name/Version
    from evalkit import observability
    prompt_client = observability.get_or_create_prompt("step1_fund_agent_system_v1", SYSTEM_PROMPT)

    is_ollama = "localhost" in args.base_url or "127.0.0.1" in args.base_url
    api_key = "ollama" if is_ollama else os.environ["KIMI_API_KEY"]
    safe_model = args.model.replace(":", "_")  # 文件名里不用冒号
    run_id = args.run_id or f"step1_{datetime.now():%Y%m%d_%H%M%S}_{safe_model}"
    run_path = Path("results") / EVAL_NAME / f"{run_id}.jsonl"
    run_path.parent.mkdir(parents=True, exist_ok=True)

    # 断点续跑：run 文件里已有的题直接复用结果
    done: dict[str, dict] = {}
    if run_path.exists():
        for line in run_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done[rec["case_id"]] = rec

    from evalkit.agent import AgentResponseCache
    cache = None if args.no_cache else AgentResponseCache()

    print(f"模型: {args.model}  端点: {args.base_url}  用例: {len(cases)} 题"
          f"（已完成 {len(done)}，缓存{'关' if args.no_cache else '开'}）")

    records = list(done.values())
    for i, case in enumerate(cases, 1):
        if case.id in done:
            continue
        truth = ground_truth_codes(case.expected_args) if case.grader == "filter" else None
        box: dict = {}  # 在 trace 闭包里接收 run/grade，供 observe 的 output_getter 使用

        def work(case=case, truth=truth, box=box):
            started = time.perf_counter()
            run = run_agent(case.input, SYSTEM_PROMPT, TOOLS, TOOL_FUNCTIONS,
                            args.model, base_url=args.base_url, api_key=api_key,
                            cache=cache)
            box["latency_s"] = round(time.perf_counter() - started, 3)
            grade = grade_case(case, run, truth)
            box["run"], box["grade"] = run, grade
            # 判分结果挂到当前 trace 上；判错的 case 标 ERROR，UI 里可按 Status 过滤失败样例
            from evalkit import observability
            observability.score_current_trace(
                "correct", 1.0 if grade["correct"] else 0.0, comment=grade["note"])
            if run.error:
                observability.mark_current_span("ERROR", f"运行报错: {run.error}")
            elif not grade["correct"]:
                observability.mark_current_span("ERROR", grade["note"][:200])
            return grade["correct"]

        observability.observe_agent_case(
            case, run_id, work,
            output_getter=lambda box=box: {
                "final_text": (box["run"].final_text or "")[:500],
                "tool_calls": box["run"].tool_calls,
                "note": box["grade"]["note"],
            } if box else None,
            ctx={
                "model": args.model,
                "environment": "local-eval",
                "prompt_client": prompt_client,
                "trace_metadata": {"snapshot_fp": snapshot_fp, "cases_file": args.cases},
            },
        )
        run, grade = box["run"], box["grade"]

        rec = {
            "run_id": run_id, "case_id": case.id, "input": case.input, "tag": case.tag,
            "grader": case.grader, "expected_args": case.expected_args,
            "truth_codes": sorted(truth) if truth is not None else None,
            # 模型实际传的参数，事后定位错在哪的关键证据
            "tool_calls": run.tool_calls,
            "final_text": run.final_text, **grade,
            "model": args.model,
            "latency_s": box["latency_s"],
            "prompt_tokens": run.prompt_tokens, "completion_tokens": run.completion_tokens,
            "total_tokens": run.prompt_tokens + run.completion_tokens,
            "finished_at": datetime.now().isoformat(timespec="seconds"),
        }
        records.append(rec)
        with run_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        mark = "✓" if grade["correct"] else "✗"
        print(f"[{i:02d}/{len(cases)}] {mark} {case.id} ({case.tag}) {grade['note']}")

    # ---- 汇总 + 报告（通用部分走框架层 report.py，step1 专属三指标作为附加段落） ----
    n_ok = sum(r["correct"] for r in records)
    print(f"\n总通过率：{n_ok}/{len(records)} = {n_ok / len(records):.0%}")

    metric_rows = []
    for tag, metric in [("条件筛选", "overlap"), ("条件筛选", "slot_ok"),
                        ("模糊需澄清", "slot_ok"), ("精确查单只", "slot_ok")]:
        subset = [r for r in records if r["tag"] == tag]
        if not subset:
            continue
        ok = sum(bool(r[metric]) for r in subset)
        val = ok / len(subset)
        label = {"overlap": "① 结果集合重合率", "slot_ok": "② 槽位参数准确率"}[metric]
        if tag == "模糊需澄清":
            label = "③ 模糊题正确追问率"
        metric_rows.append((f"{label}（{tag}）", ok, len(subset), val))
        print(f"  {tag}｜{label}：{val:.0%}（{ok}/{len(subset)}）")

    wrong = [r for r in records if not r["correct"]]
    if wrong:
        print(f"\n失败案例（{len(wrong)} 条，错因已标注在每条 note 里）：")
        for r in wrong:
            layer = "模型传错参数" if r["grader"] == "filter" and not r["slot_ok"] else \
                    "数据查询不对" if r["grader"] == "filter" else "行为不符合预期"
            print(f"  {r['case_id']} [{layer}] {r['note'][:120]}")
    print(f"\n逐条明细（含模型 arguments）：{run_path}")

    summary = summarize(records)
    prev = previous_run(run_path)
    if prev:
        summary["vs_previous"] = diff_runs(load_run(prev), records)
        d = summary["vs_previous"]
        print(f"\n对比上一个 run（{d['previous_run']}）：")
        print(f"  回归（上次对这次错）：{d['newly_wrong'] or '无'}")
        print(f"  修复（上次错这次对）：{d['newly_right'] or '无'}")

    print_summary(summary)

    extra_md = "\n".join(
        ["## 三指标拆解（SOP 槽位填充）", "",
         "| 指标 | 数值 |", "|---|---|"] +
        [f"| {label} | {val * 100:.0f}%（{ok}/{total}） |"
         for label, ok, total, val in metric_rows])
    report_path = Path("reports") / f"{EVAL_NAME}_latest.md"
    write_markdown(summary, report_path, extra_md=extra_md)
    print(f"报告：{report_path}")

    print("\n历史 run 汇总（DuckDB，含 step0/step1 全部 run）：")
    for row in accuracy_by_run():
        print(f"  {row['run_id']}  {row['model']}  "
              f"{row['correct']}/{row['cases']} = {row['accuracy'] * 100:.0f}%  "
              f"tokens={row['total_tokens']}")


if __name__ == "__main__":
    main()
