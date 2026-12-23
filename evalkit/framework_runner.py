"""三框架统一执行、断点续跑和指标汇总；框架判定统一映射回 Step 4 口径。"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

from evalkit.judge_metrics import summarize_judgments
from judge import resolve_api_key


def _load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _completed(records: list[dict]) -> dict[str, dict]:
    latest, success = {}, {}
    for record in records:
        latest[record["id"]] = record
        if not record.get("error"):
            success[record["id"]] = record
    return {case_id: success.get(case_id, record) for case_id, record in latest.items()}


def _report(summary: dict) -> str:
    item = summary["metrics"]
    kappa = "N/A" if item["cohen_kappa"] is None else f"{item['cohen_kappa']:.4f}"
    fpr = "N/A" if item["FPR"] is None else f"{item['FPR']:.2%}"
    fnr = "N/A" if item["FNR"] is None else f"{item['FNR']:.2%}"
    accuracy = "N/A" if item["accuracy"] is None else f"{item['accuracy']:.2%}"
    lines = [
        f"# Step 4 {summary['framework']} 框架评测", "",
        f"- run：`{summary['run_id']}`；原始记录：`{summary['run_path']}`",
        f"- 框架版本：`{summary['framework_version']}`；模型：`{summary['model']}`；端点：`{summary['base_url']}`",
        f"- wall time：{summary['wall_time_s']:.2f}s；实际 API 调用：{item['api_calls']}；tokens：{item['total_tokens']}",
        "- 正类为幻觉；错误单列，不进入混淆矩阵。", "",
        "| 框架 | judged/error | TP/TN/FP/FN | 误杀率 FPR | 漏检率 FNR | Accuracy | Cohen Kappa |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| {summary['framework']} | {item['judged']}/{item['errors']} | "
        f"{item['TP']}/{item['TN']}/{item['FP']}/{item['FN']} | {fpr} | {fnr} | {accuracy} | {kappa} |",
        "", "## 四类幻觉漏检", "", "| 类型 | TP | FN | error | FNR |", "|---|---:|---:|---:|---:|",
    ]
    for kind, values in item["by_hallucination_type"].items():
        value = "N/A" if values["FNR"] is None else f"{values['FNR']:.2%}"
        lines.append(f"| {kind} | {values['TP']} | {values['FN']} | {values['errors']} | {value} |")
    if summary.get("extra"):
        lines.extend(["", "## 工程运行信息", "", "```json", json.dumps(summary["extra"], ensure_ascii=False, indent=2), "```"])
    return "\n".join(lines) + "\n"


def run_framework(args, cases: list[dict], run_id: str) -> tuple[list[dict], dict]:
    run_path = Path("results/step4") / f"{run_id}.jsonl"
    run_path.parent.mkdir(parents=True, exist_ok=True)
    existing = _load(run_path)
    done = _completed(existing)
    pending = [case for case in cases if case["id"] not in done or done[case["id"]].get("error")]
    api_key = resolve_api_key(args.base_url)
    started = time.perf_counter()
    extra = {}

    def append(record: dict) -> None:
        existing.append(record)
        done[record["id"]] = record
        with run_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

    if args.framework == "promptfoo":
        from evalkit.framework_promptfoo import run_cases
        fresh, extra = run_cases(
            pending, run_id=run_id, model=args.model, base_url=args.base_url,
            concurrency=args.concurrency, max_retries=args.max_retries,
        )
        for record in fresh:
            append({"run_id": run_id, **record,
                    "finished_at": datetime.now().isoformat(timespec="seconds")})
            print(f"promptfoo {record['id']} verdict={record.get('verdict')} error={record.get('error')}")
    else:
        if args.framework == "deepeval":
            from evalkit.framework_deepeval import run_case
        else:
            from evalkit.framework_ragas import run_case

        def worker(case: dict) -> dict:
            result = run_case(case, model=args.model, base_url=args.base_url, api_key=api_key)
            return {
                "run_id": run_id, "id": case["id"],
                "human_label": case["human_label"],
                "hallucination_type": case["hallucination_type"], "doc_id": case["doc_id"],
                **result, "finished_at": datetime.now().isoformat(timespec="seconds"),
            }

        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            futures = {pool.submit(worker, case): case for case in pending}
            for future in as_completed(futures):
                case = futures[future]
                try:
                    record = future.result()
                except Exception as exc:
                    record = {
                        "run_id": run_id, "id": case["id"],
                        "human_label": case["human_label"],
                        "hallucination_type": case["hallucination_type"],
                        "doc_id": case["doc_id"], "strategy": "B",
                        "framework": args.framework, "verdict": None,
                        "predicted_pass": None, "error": f"{type(exc).__name__}: {exc}"[:500],
                        "prompt_tokens": 0, "completion_tokens": 0,
                        "total_tokens": 0, "api_calls": 0, "latency_s": 0,
                    }
                append(record)
                print(f"{args.framework} {case['id']} verdict={record.get('verdict')} error={record.get('error')}")

    records = [done[case["id"]] for case in cases if case["id"] in done]
    metrics = summarize_judgments(records)
    charged_records = [record for record in existing if not record.get("repaired_from_raw")]
    summary = {
        "run_id": run_id, "run_path": str(run_path),
        "framework": args.framework,
        "framework_version": records[0].get("framework_version") if records else "unknown",
        "model": args.model, "base_url": args.base_url,
        "wall_time_s": round(time.perf_counter() - started, 3),
        "attempt_api_calls": sum(record.get("api_calls", 0) for record in charged_records),
        "attempt_total_tokens": sum(record.get("total_tokens", 0) for record in charged_records),
        "metrics": metrics, "extra": extra,
    }
    summary_path = Path("results/step4") / f"{run_id}_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    summary["report_markdown"] = _report(summary)
    return records, summary
