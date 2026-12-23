"""Promptfoo 0.128 CLI 适配器：echo 固定候选输出，OpenAI 兼容 Kimi 做 llm-rubric。"""

from __future__ import annotations

import json
import os
import subprocess
import time
from importlib.metadata import version
from pathlib import Path

import yaml


def _result_rows(payload: dict) -> list[dict]:
    results = payload.get("results", {})
    if isinstance(results, dict):
        return results.get("results") or results.get("rows") or []
    return results if isinstance(results, list) else []


def _tokens(grading: dict, row: dict) -> tuple[int, int, bool]:
    usage = grading.get("tokensUsed") or row.get("tokenUsage") or row.get("token_usage")
    if not isinstance(usage, dict):
        return 0, 0, False
    prompt = usage.get("prompt") or usage.get("prompt_tokens") or usage.get("input") or 0
    completion = usage.get("completion") or usage.get("completion_tokens") or usage.get("output") or 0
    total = usage.get("total") or usage.get("total_tokens")
    if total and not (prompt or completion):
        return int(total), 0, True
    return int(prompt), int(completion), True


def parse_output(payload: dict, cases: list[dict], raw_path: Path) -> list[dict]:
    by_pair = {(case["premise"], case["hypothesis"]): case for case in cases}
    records = []
    for index, row in enumerate(_result_rows(payload)):
        test_case = row.get("testCase") or row.get("test_case") or {}
        variables = row.get("vars") or test_case.get("vars") or {}
        pair = (variables.get("premise"), variables.get("hypothesis"))
        case = by_pair.get(pair)
        if case is None and index < len(cases):
            case = cases[index]
        if case is None:
            continue
        grading = row.get("gradingResult") or row.get("grading_result") or {}
        components = grading.get("componentResults") or []
        grader_error = any(
            (component.get("metadata") or {}).get("graderError") or component.get("error")
            for component in components
        )
        passed = grading.get("pass")
        # Promptfoo 把正常断言 Fail 的 reason 也复制到顶层 error；只有 graderError
        # 或缺失布尔判定才是 API/解析错误，不能把幻觉正类误判为无效记录。
        error = (row.get("error") or grading.get("reason")) if grader_error else None
        if not isinstance(passed, bool) and not error:
            error = row.get("error") or grading.get("error") or "Promptfoo 未返回布尔判定"
        verdict = None if error or not isinstance(passed, bool) else "Pass" if passed else "Fail"
        prompt_tokens, completion_tokens, usage_available = _tokens(grading, row)
        latency_ms = row.get("latencyMs") or row.get("latency_ms") or 0
        records.append({
            "id": case["id"],
            "human_label": case["human_label"],
            "hallucination_type": case["hallucination_type"],
            "doc_id": case["doc_id"],
            "framework": "promptfoo",
            "framework_version": "0.128.0",
            "strategy": "B",
            "verdict": verdict,
            "predicted_pass": None if verdict is None else verdict == "Pass",
            "evidence": grading.get("reason"),
            "reason": grading.get("reason"),
            "raw_response": {
                "output_file": str(raw_path),
                "score": row.get("score"),
                "named_scores": row.get("namedScores") or row.get("named_scores"),
                "success": row.get("success"),
            },
            "error": str(error)[:500] if error else None,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "token_usage_available": usage_available,
            "api_calls": 1 if grading or error else 0,
            "latency_s": round(float(latency_ms) / 1000, 3),
        })
    found = {record["id"] for record in records}
    for case in cases:
        if case["id"] not in found:
            records.append({
                "id": case["id"], "human_label": case["human_label"],
                "hallucination_type": case["hallucination_type"], "doc_id": case["doc_id"],
                "framework": "promptfoo", "framework_version": "0.128.0", "strategy": "B",
                "verdict": None, "predicted_pass": None,
                "error": "Promptfoo 导出中缺少该 case",
                "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
                "token_usage_available": False, "api_calls": 0, "latency_s": 0,
            })
    return records


def run_cases(
    cases: list[dict], *, run_id: str, model: str, base_url: str,
    concurrency: int = 4, max_retries: int = 2, **kwargs,
) -> tuple[list[dict], dict]:
    directory = Path("results/step4") / f"promptfoo_{run_id}"
    directory.mkdir(parents=True, exist_ok=True)
    tests_path = directory / "tests.yaml"
    tests_path.write_text(yaml.safe_dump([
        {
            "description": case["id"],
            "vars": {"premise": case["premise"], "hypothesis": case["hypothesis"]},
            "metadata": {
                "case_id": case["id"], "human_label": case["human_label"],
                "hallucination_type": case["hallucination_type"],
            },
        }
        for case in cases
    ], allow_unicode=True, sort_keys=False), encoding="utf-8")
    template = Path("evals/step4_promptfoo_config.yaml").read_text(encoding="utf-8")
    config = template.replace("{{model}}", model).replace("{{base_url}}", base_url).replace(
        "{{tests_file}}", tests_path.name
    ).replace("{{run_id}}", run_id)
    config_path = directory / "promptfooconfig.yaml"
    config_path.write_text(config, encoding="utf-8")
    started = time.perf_counter()
    latest: dict[str, dict] = {}
    histories: dict[str, list[dict]] = {case["id"]: [] for case in cases}
    raw_paths = []
    pending = cases
    for attempt in range(1, max_retries + 1):
        raw_path = directory / f"output_attempt_{attempt}.json"
        raw_paths.append(str(raw_path))
        command = [
            str(Path("node_modules/.bin/node").resolve()),
            str(Path("node_modules/promptfoo/dist/src/entrypoint.js").resolve()),
            "eval", "-c", str(config_path), "-o", str(raw_path),
            "--env-file", ".env", "--no-share", "--no-table", "--no-progress-bar",
            "--no-write", "-j", str(concurrency),
        ]
        env = dict(os.environ)
        env["PROMPTFOO_FAILED_TEST_EXIT_CODE"] = "0"
        env["PROMPTFOO_DISABLE_TELEMETRY"] = "1"
        completed = subprocess.run(
            command, text=True, capture_output=True, env=env, timeout=1800, check=False
        )
        (directory / f"cli_attempt_{attempt}.log").write_text(
            completed.stdout + "\n" + completed.stderr, encoding="utf-8"
        )
        if raw_path.exists():
            payload = json.loads(raw_path.read_text(encoding="utf-8"))
            records = parse_output(payload, pending, raw_path)
        else:
            records = [{
                "id": case["id"], "human_label": case["human_label"],
                "hallucination_type": case["hallucination_type"], "doc_id": case["doc_id"],
                "framework": "promptfoo", "framework_version": "0.128.0", "strategy": "B",
                "verdict": None, "predicted_pass": None,
                "error": f"Promptfoo 未生成输出，exit={completed.returncode}",
                "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
                "token_usage_available": False, "api_calls": 0, "latency_s": 0,
            } for case in pending]
        for record in records:
            histories[record["id"]].append(record)
            latest[record["id"]] = record
        pending = [case for case in pending if latest[case["id"]].get("error")]
        if not pending:
            break
    final_records = []
    for case in cases:
        history = histories[case["id"]]
        record = dict(latest[case["id"]])
        record["attempts"] = len(history)
        record["api_calls"] = sum(item.get("api_calls", 0) for item in history)
        record["prompt_tokens"] = sum(item.get("prompt_tokens", 0) for item in history)
        record["completion_tokens"] = sum(item.get("completion_tokens", 0) for item in history)
        record["total_tokens"] = record["prompt_tokens"] + record["completion_tokens"]
        record["latency_s"] = round(sum(item.get("latency_s", 0) for item in history), 3)
        final_records.append(record)
    return final_records, {
        "config_path": str(config_path), "raw_paths": raw_paths,
        "wall_time_s": round(time.perf_counter() - started, 3),
        "node_version": "22.22.2", "promptfoo_version": "0.128.0",
    }
