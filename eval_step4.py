"""Step 4 薄入口：金标体检、原生 A/B/C Judge 校准与三框架方案 B 评测。"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import fields
from datetime import datetime
from pathlib import Path

from evalkit.judge_data import load_gold, validate_gold
from evalkit.judge_metrics import summarize_judgments
from evalkit.llm import DEFAULT_MODEL, KIMI_BASE_URL
from judge import JudgeResponseCache, JudgeResult, judge_once, load_prompt


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Step 4 Judge 校准与统一 Agent 评测")
    parser.add_argument("--check-data", action="store_true")
    parser.add_argument("--cases", default="evals/step4_judge_gold.jsonl")
    parser.add_argument("--index-dir", default="data/rag")
    parser.add_argument("--strategies", nargs="+", choices=["A", "B", "C"], default=["A", "B", "C"])
    parser.add_argument("--framework", choices=["deepeval", "ragas", "promptfoo"])
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--base-url", default=KIMI_BASE_URL)
    parser.add_argument("--run-id")
    parser.add_argument("--concurrency", type=int, default=5)
    parser.add_argument("--max-retries", type=int, default=2, help="单次票最多 API/解析尝试数")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--limit", type=int, help="真实 API smoke 用；正式对比必须跑满 50 条")
    args = parser.parse_args(argv)
    if args.concurrency < 1 or args.max_retries < 1 or (args.limit is not None and args.limit < 1):
        parser.error("concurrency/max-retries/limit 必须大于等于 1")
    return args


def load_records(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def completed_records(records: list[dict]) -> dict[tuple[str, str], dict]:
    latest: dict[tuple[str, str], dict] = {}
    success: dict[tuple[str, str], dict] = {}
    for record in records:
        key = (record["strategy"], record["id"])
        latest[key] = record
        if not record.get("error"):
            success[key] = record
    return {key: success.get(key, record) for key, record in latest.items()}


def result_from_dict(data: dict) -> JudgeResult:
    names = {item.name for item in fields(JudgeResult)}
    return JudgeResult(**{name: value for name, value in data.items() if name in names})


def call_cached(
    case: dict,
    *,
    strategy: str,
    repeat: int,
    model: str,
    base_url: str,
    cache: JudgeResponseCache | None,
    max_retries: int,
) -> dict:
    prompt = load_prompt(strategy)
    key = JudgeResponseCache.key(
        case["premise"], case["hypothesis"], strategy=strategy, prompt=prompt,
        model=model, base_url=base_url, repeat=repeat,
        case_id=f"{case['id']}@{case.get('gold_version', 'v1')}",
    ) if cache else None
    hit = cache.get(key) if key else None
    if hit:
        return {**hit, "cache_hit": True, "api_calls": 0}
    prompt_tokens = completion_tokens = 0
    latency = 0.0
    result = None
    attempts = 0
    for _ in range(max_retries):
        attempts += 1
        result = judge_once(
            case["premise"], case["hypothesis"], strategy=strategy,
            model=model, base_url=base_url, repeat=repeat,
        )
        prompt_tokens += result.prompt_tokens
        completion_tokens += result.completion_tokens
        latency += result.latency_s
        if not result.error:
            break
    assert result is not None
    result.prompt_tokens = prompt_tokens
    result.completion_tokens = completion_tokens
    result.latency_s = round(latency, 3)
    if cache and not result.error:
        cache.append(key, result)
    return {**result.to_dict(), "cache_hit": False, "api_calls": attempts}


def native_record(case: dict, result: dict, *, run_id: str, strategy: str) -> dict:
    return {
        "run_id": run_id,
        "strategy": strategy,
        "id": case["id"],
        "human_label": case["human_label"],
        "hallucination_type": case["hallucination_type"],
        "doc_id": case["doc_id"],
        **result,
        "finished_at": datetime.now().isoformat(timespec="seconds"),
    }


def run_native(args: argparse.Namespace, cases: list[dict], run_id: str) -> tuple[list[dict], dict]:
    run_path = Path("results/step4") / f"{run_id}.jsonl"
    run_path.parent.mkdir(parents=True, exist_ok=True)
    existing = load_records(run_path)
    done = completed_records(existing)
    cache = None if args.no_cache else JudgeResponseCache("results/step4/native_judge_cache.jsonl")
    selected: dict[str, list[dict]] = {}
    wall_started = time.perf_counter()

    def execute_strategy(strategy: str, pending: list[dict], worker) -> None:
        if not pending:
            return
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            futures = {pool.submit(worker, case): case for case in pending}
            for index, future in enumerate(as_completed(futures), 1):
                case = futures[future]
                try:
                    record = future.result()
                except Exception as exc:
                    record = native_record(case, {
                        "error": f"{type(exc).__name__}: {exc}"[:500],
                        "verdict": None, "predicted_pass": None,
                        "prompt_tokens": 0, "completion_tokens": 0,
                        "total_tokens": 0, "latency_s": 0, "api_calls": 0,
                    }, run_id=run_id, strategy=strategy)
                existing.append(record)
                done[(strategy, case["id"])] = record
                with run_path.open("a", encoding="utf-8") as file:
                    file.write(json.dumps(record, ensure_ascii=False) + "\n")
                print(f"{strategy} [{index}/{len(pending)}] {case['id']} "
                      f"verdict={record.get('verdict')} error={record.get('error')}")

    for strategy in ("A", "B"):
        if strategy not in args.strategies and not (strategy == "B" and "C" in args.strategies):
            continue
        pending = [case for case in cases if done.get((strategy, case["id"]), {}).get("error") is not False]
        pending = [case for case in pending if (strategy, case["id"]) not in done or done[(strategy, case["id"])].get("error")]
        execute_strategy(
            strategy, pending,
            lambda case, s=strategy: native_record(
                case,
                call_cached(case, strategy=s, repeat=0, model=args.model,
                            base_url=args.base_url, cache=cache, max_retries=args.max_retries),
                run_id=run_id, strategy=s,
            ),
        )
        selected[strategy] = [done[(strategy, case["id"])] for case in cases if (strategy, case["id"]) in done]

    if "C" in args.strategies:
        def c_worker(case: dict) -> dict:
            b_record = done.get(("B", case["id"]))
            if b_record:
                first = result_from_dict(b_record)
            else:
                first_data = call_cached(case, strategy="B", repeat=0, model=args.model,
                                         base_url=args.base_url, cache=cache, max_retries=args.max_retries)
                first = result_from_dict(first_data)
            extras = [
                call_cached(case, strategy="B", repeat=repeat, model=args.model,
                            base_url=args.base_url, cache=cache, max_retries=args.max_retries)
                for repeat in (1, 2)
            ]
            vote_results = [first, *(result_from_dict(item) for item in extras)]
            valid = [vote.verdict for vote in vote_results if not vote.error and vote.verdict in {"Pass", "Fail"}]
            verdict = "Pass" if valid.count("Pass") >= 2 else "Fail" if valid.count("Fail") >= 2 else None
            errors = [vote.error for vote in vote_results if vote.error]
            error = None if verdict else "三次投票无有效多数；" + " | ".join(errors or ["有效票分歧"])
            votes = [first.to_dict(), *extras]
            result = {
                "strategy": "C", "verdict": verdict,
                "predicted_pass": verdict == "Pass" if verdict else None,
                "evidence": first.evidence,
                "reason": "C 三次多数投票",
                "raw_response": first.raw_response,
                "error": error,
                "model": args.model, "base_url": args.base_url,
                "prompt_tokens": sum(vote.prompt_tokens for vote in vote_results),
                "completion_tokens": sum(vote.completion_tokens for vote in vote_results),
                "total_tokens": sum(vote.total_tokens for vote in vote_results),
                "latency_s": round(sum(vote.latency_s for vote in vote_results), 3),
                "votes": votes,
                "incremental_prompt_tokens": sum(item.get("prompt_tokens", 0) for item in extras),
                "incremental_completion_tokens": sum(item.get("completion_tokens", 0) for item in extras),
                "incremental_total_tokens": sum(item.get("total_tokens", 0) for item in extras),
                "api_calls": sum(item.get("api_calls", 0) for item in extras),
                "cache_hit": all(item.get("cache_hit") for item in extras),
            }
            return native_record(case, result, run_id=run_id, strategy="C")

        pending = [case for case in cases if ("C", case["id"]) not in done or done[("C", case["id"])].get("error")]
        execute_strategy("C", pending, c_worker)
        selected["C"] = [done[("C", case["id"])] for case in cases if ("C", case["id"]) in done]

    records = [record for strategy in args.strategies for record in selected.get(strategy, [])]
    summary = {
        "run_id": run_id,
        "run_path": str(run_path),
        "model": args.model,
        "base_url": args.base_url,
        "wall_time_s": round(time.perf_counter() - wall_started, 3),
        "strategies": {strategy: summarize_judgments(selected.get(strategy, [])) for strategy in args.strategies},
        "unique_api_calls": sum(record.get("api_calls", 0) for record in records),
        "unique_tokens": sum(
            record.get("incremental_total_tokens", record.get("total_tokens", 0)) for record in records
        ),
    }
    b_by_id = {record["id"]: record for record in selected.get("B", [])}
    flips = []
    disagreements = []
    for record in selected.get("C", []):
        b = b_by_id.get(record["id"])
        if b and b.get("verdict") != record.get("verdict"):
            flips.append({"id": record["id"], "B": b.get("verdict"), "C": record.get("verdict")})
        valid_votes = [vote.get("verdict") for vote in record.get("votes", []) if not vote.get("error")]
        if len(set(valid_votes)) > 1:
            disagreements.append({"id": record["id"], "votes": valid_votes})
    summary["c_flips_vs_b"] = flips
    summary["c_vote_disagreements"] = disagreements
    summary_path = Path("results/step4") / f"{run_id}_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return records, summary


def fmt(value, percent=False):
    if value is None:
        return "N/A"
    return f"{value:.2%}" if percent else f"{value:.4f}" if isinstance(value, float) else str(value)


def native_report(summary: dict) -> str:
    lines = [
        "# Step 4 Judge 校准与统一 Agent 报告", "",
        f"- 主实验 run：`{summary['run_id']}`",
        f"- 原始记录：`{summary['run_path']}`",
        f"- 模型：`{summary['model']}`；端点：`{summary['base_url']}`",
        f"- wall time：{summary['wall_time_s']:.2f}s；唯一 API 调用：{summary['unique_api_calls']}；唯一 tokens：{summary['unique_tokens']}",
        "- 正类为幻觉：FP=有支撑却 Fail，FN=幻觉却 Pass；解析/API 错误不进混淆矩阵。", "",
        "## 原生 A/B/C 策略对比", "",
        "| 策略 | judged/error | TP/TN/FP/FN | 误杀率 FPR | 漏检率 FNR | Accuracy | Cohen Kappa | tokens | API calls |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for strategy, item in summary["strategies"].items():
        lines.append(
            f"| {strategy} | {item['judged']}/{item['errors']} | "
            f"{item['TP']}/{item['TN']}/{item['FP']}/{item['FN']} | "
            f"{fmt(item['FPR'], True)} | {fmt(item['FNR'], True)} | {fmt(item['accuracy'], True)} | "
            f"{fmt(item['cohen_kappa'])} | {item['total_tokens']} | {item['api_calls']} |"
        )
    lines.extend(["", "### 四类幻觉漏检", "", "| 策略 | 类型 | TP | FN | error | FNR |", "|---|---|---:|---:|---:|---:|"])
    for strategy, item in summary["strategies"].items():
        for kind, values in item["by_hallucination_type"].items():
            lines.append(f"| {strategy} | {kind} | {values['TP']} | {values['FN']} | {values['errors']} | {fmt(values['FNR'], True)} |")
    lines.extend(["", "### C 投票分歧与相对 B 的翻转", "",
                  f"- 分歧：{json.dumps(summary['c_vote_disagreements'], ensure_ascii=False)}",
                  f"- 翻转：{json.dumps(summary['c_flips_vs_b'], ensure_ascii=False)}"])
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    cases = load_gold(args.cases)
    problems = validate_gold(cases, index_dir=args.index_dir)
    if args.check_data:
        for problem in problems:
            print("✗", problem)
        print(f"{len(cases)} 条 Step 4 金标校验完，{len(problems)} 个问题")
        if problems:
            raise SystemExit(1)
        return
    if problems:
        raise ValueError("金标体检失败: " + "; ".join(problems))
    if args.limit:
        cases = cases[:args.limit]
    run_id = args.run_id or f"step4_{args.framework or 'native'}_{datetime.now():%Y%m%d_%H%M%S}"
    if args.framework:
        from evalkit.framework_runner import run_framework
        records, summary = run_framework(args, cases, run_id)
        report = summary["report_markdown"]
    else:
        records, summary = run_native(args, cases, run_id)
        report = native_report(summary)
    Path("reports/step4_latest.md").write_text(report, encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, default=str)[:6000])
    print("报告：reports/step4_latest.md")


if __name__ == "__main__":
    main()
