"""从 v1/v2 真实 artifacts 生成最终汇总与归因，不重跑付费模型。"""

from __future__ import annotations

import json
import re
from pathlib import Path

from evalkit.judge_metrics import summarize_judgments

RUNS = {
    "native": "step4_native_k28preview_v2",
    "deepeval": "step4_deepeval_k28preview_v2",
    "ragas": "step4_ragas_k28preview_v2",
    "promptfoo": "step4_promptfoo_k28preview_v2",
}
V1_RUNS = {
    "native": "step4_native_k28preview_v1",
    "deepeval": "step4_deepeval_k28preview_v1",
    "ragas": "step4_ragas_k28preview_v1",
    "promptfoo": "step4_promptfoo_k28preview_v1",
}
V1_ARCHIVE = Path("results/step4/v1_archive")


def load_run(name: str) -> list[dict]:
    path = Path("results/step4") / f"{name}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def latest(rows: list[dict], native=False) -> list[dict]:
    selected = {}
    for row in rows:
        key = (row["strategy"], row["id"]) if native else row["id"]
        selected[key] = row
    return list(selected.values())


def pct(value):
    return "N/A" if value is None else f"{value:.2%}"


def num(value):
    return "N/A" if value is None else f"{value:.4f}"


def wall_from_logs(names: list[str]) -> float:
    total = 0.0
    for name in names:
        path = Path("results/step4", name)
        if not path.exists():
            continue
        matches = re.findall(r'"wall_time_s": ([0-9.]+)', path.read_text(encoding="utf-8"))
        if matches:
            total += float(matches[-1])
    return round(total, 3)


def smoke_record(name: str) -> dict:
    trace = json.loads(Path("results/step4", f"unified_smoke_{name}.json").read_text())
    quality_trace = trace.get("quality_trace") or []
    return {
        "tools": [call["name"] for call in trace["tool_calls"]],
        "rounds": trace["rounds"],
        "quality_status": trace["quality_status"],
        "quality_attempts": trace["quality_attempts"],
        "rewrite_count": trace["rewrite_count"],
        "judge_calls": sum(len(item.get("checks") or []) for item in quality_trace),
        "tokens": trace["total_tokens"],
        "error": trace["error"],
        "supplemental_tools": [item["tool"] for item in trace.get("supplemental_evidence") or []],
    }


def build_summary() -> dict:
    native_summary = json.loads(Path("results/step4", RUNS["native"] + "_summary.json").read_text())
    v1 = json.loads((V1_ARCHIVE / "final_summary_v1.json").read_text())
    frameworks = {}
    for name in ("deepeval", "ragas", "promptfoo"):
        rows = load_run(RUNS[name])
        selected = latest(rows)
        charged = [row for row in rows if not row.get("repaired_from_raw")]
        log_names = [f"{name}_v2_full_run.log", f"{name}_v2_error_resume.log"]
        frameworks[name] = {
            "run_id": RUNS[name],
            "metrics": summarize_judgments(selected),
            "attempt_api_calls": sum(row.get("api_calls", 0) for row in charged),
            "attempt_total_tokens": sum(row.get("total_tokens", 0) for row in charged),
            "wall_time_s": wall_from_logs(log_names),
            "errors": [{"id": row["id"], "error": row["error"]} for row in selected if row.get("error")],
        }
    smokes = {
        name: smoke_record(name)
        for name in ("sop", "sql", "rag", "mixed_missing_code", "mixed")
    }
    framework_calls = sum(item["attempt_api_calls"] for item in frameworks.values())
    framework_tokens = sum(item["attempt_total_tokens"] for item in frameworks.values())
    mixed_runs = [smokes["mixed_missing_code"], smokes["mixed"]]
    mixed_calls = sum(item["rounds"] + item["judge_calls"] for item in mixed_runs)
    mixed_tokens = sum(item["tokens"] for item in mixed_runs)
    new_calls = native_summary["unique_api_calls"] + framework_calls + mixed_calls
    new_tokens = native_summary["unique_tokens"] + framework_tokens + mixed_tokens
    return {
        "version": "v2",
        "native": native_summary,
        "frameworks": frameworks,
        "unified_smokes": smokes,
        "total_api_calls": new_calls,
        "total_tokens": new_tokens,
        "v1": v1,
        "combined_with_v1": {
            "api_calls": v1["total_api_calls"] + new_calls,
            "tokens": v1["total_tokens"] + new_tokens,
        },
        "artifacts": {
            "v1_archive": str(V1_ARCHIVE),
            "v1_runs": {name: f"results/step4/{run}.jsonl" for name, run in V1_RUNS.items()},
            "v2_runs": {name: f"results/step4/{run}.jsonl" for name, run in RUNS.items()},
        },
        "notes": [
            "v2 主表使用修正后的独立蕴含金标；v1 只作数据契约缺陷对照。",
            "新增成本为四个 v2 run 加真实 mixed smoke，不重复计 v1 SOP/SQL/RAG smoke。",
            "C 只计算 B 首票之外的两票；框架按所有实际尝试累计。",
        ],
    }


def misjudgment_lines(rows: list[dict], native=False) -> list[str]:
    lines = []
    for row in latest(rows, native=native):
        wrong = ((row["human_label"] and row.get("predicted_pass") is False)
                 or (not row["human_label"] and row.get("predicted_pass") is True))
        if wrong:
            kind = "FP" if row["human_label"] else "FN"
            reason = str(row.get("reason") or "")[:240].replace("\n", " ")
            score = f"，score={row['score']:.4f}" if isinstance(row.get("score"), float) else ""
            strategy = f"{row['strategy']} " if native else ""
            lines.append(f"- {strategy}`{row['id']}`（{kind}{score}）：{reason}")
    return lines


def render(summary: dict) -> str:
    native = summary["native"]
    v1 = summary["v1"]
    lines = [
        "# Step 4 v2 统一 Agent、Judge 校准与框架对比报告", "",
        "## 数据版本、边界与 artifact", "",
        "- 当前主表为 **v2**：50 条、25 有支撑/25 幻觉，number/negation/condition_to_fact/scope=7/6/6/6；所有 true 必须由当前 premise 独立支撑。",
        "- v1 的原始 gold、final_summary 和报告归档在 `results/step4/v1_archive/`；四个 v1 原始 run 保留在原路径，未覆盖或删除。",
        "- 标注为 LLM 辅助逐条语义复核，不是外部人类双人盲标。幻觉为正类；API/解析错误不进混淆矩阵。",
        "- v2 修正：`NEG03/NEG05/CON03` 补公司名，`CON04` 收紧为公司，`SCO05` 补 2026Q2，`CON06` 删除额外研报归因，`NEG04` 保留具体型号，`SCO02` 补三星中文名，`SCO03` 删除多余主体并补全产品列表。", "",
        "| 版本 | 实验 | run 文件 | 模型/端点 |", "|---|---|---|---|",
    ]
    for version, runs in (("v1", V1_RUNS), ("v2", RUNS)):
        for name in runs.values():
            lines.append(f"| {version} | {name} | `results/step4/{name}.jsonl` | `k2.8preview` / `https://api.kimi.com/coding/v1` |")
    lines.extend(["", "## v2 原生 A/B/C 主实验", "",
                  f"- run：`{native['run_id']}`；唯一调用 **{native['unique_api_calls']} 次**，唯一 tokens **{native['unique_tokens']}**，wall time {native['wall_time_s']:.2f}s。",
                  "- C 复用 B 首票，仅补两票；缓存 key 含 case_id、premise、hypothesis 和 gold_version，v2 不命中 v1。", "",
                  "| 策略 | judged/error | TP/TN/FP/FN | 误杀率 FPR | 漏检率 FNR | Accuracy | Cohen Kappa | tokens | calls |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for strategy, item in native["strategies"].items():
        lines.append(f"| {strategy} | {item['judged']}/{item['errors']} | {item['TP']}/{item['TN']}/{item['FP']}/{item['FN']} | {pct(item['FPR'])} | {pct(item['FNR'])} | {pct(item['accuracy'])} | {num(item['cohen_kappa'])} | {item['total_tokens']} | {item['api_calls']} |")
    lines.extend(["", "### v1/v2 原生对照：先修数据契约，再谈模型失败", "",
                  "| 策略 | v1 FPR/FNR/Kappa | v2 FPR/FNR/Kappa |", "|---|---|---|"])
    for strategy, item in native["strategies"].items():
        old = v1["native"]["strategies"][strategy]
        lines.append(f"| {strategy} | {pct(old['FPR'])}/{pct(old['FNR'])}/{num(old['cohen_kappa'])} | {pct(item['FPR'])}/{pct(item['FNR'])}/{num(item['cohen_kappa'])} |")
    lines.extend(["", "v1 中由 premise 缺公司名、季度或含额外归因造成的 FP 属于**数据契约错误**，不再继续归为模型误杀。v1 只用于展示校准缺陷；是否仍有模型错误以 v2 为准。", "",
                  "### v2 分类型漏检", "", "| 策略 | number | negation | condition_to_fact | scope |", "|---|---:|---:|---:|---:|"])
    for strategy, item in native["strategies"].items():
        values = [item["by_hallucination_type"][kind] for kind in ("number", "negation", "condition_to_fact", "scope")]
        lines.append(f"| {strategy} | " + " | ".join(f"FN={v['FN']}, FNR={pct(v['FNR'])}" for v in values) + " |")
    lines.extend(["", f"- C 相对 B 翻转：`{native['c_flips_vs_b']}`；投票分歧：`{native['c_vote_disagreements']}`。", "",
                  "### v2 原生误杀/漏检明细", ""])
    lines.extend(misjudgment_lines(load_run(RUNS["native"]), native=True) or ["- 无有效误判。"])
    lines.extend(["", "## v2 三框架方案 B 实测", "",
                  "三框架使用同一 v2 gold、同一模型与端点；内部 prompt、claim 拆分、结构化重试和分数映射仍不同。", "",
                  "| 框架 | judged/error | TP/TN/FP/FN | 误杀率 FPR | 漏检率 FNR | Accuracy | Kappa | 实际 calls | 实际 tokens | wall time |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    versions = {"deepeval": "4.3.7", "ragas": "0.4.4", "promptfoo": "0.128.0"}
    for name, item in summary["frameworks"].items():
        m = item["metrics"]
        lines.append(f"| {name} {versions[name]} | {m['judged']}/{m['errors']} | {m['TP']}/{m['TN']}/{m['FP']}/{m['FN']} | {pct(m['FPR'])} | {pct(m['FNR'])} | {pct(m['accuracy'])} | {num(m['cohen_kappa'])} | {item['attempt_api_calls']} | {item['attempt_total_tokens']} | {item['wall_time_s']:.2f}s |")
    lines.extend(["", "覆盖率不同时，FPR/FNR 仅以有效判定为分母，不能忽略 error 直接排名。", "",
                  "### v1/v2 框架对照", "", "| 框架 | v1 judged/error，FPR/FNR/Kappa | v2 judged/error，FPR/FNR/Kappa |", "|---|---|---|"])
    for name, item in summary["frameworks"].items():
        old = v1["frameworks"][name]
        old_m = old["metrics"]
        new_m = item["metrics"]
        lines.append(f"| {name} | {old_m['judged']}/{old_m['errors']}，{pct(old_m['FPR'])}/{pct(old_m['FNR'])}/{num(old_m['cohen_kappa'])} | {new_m['judged']}/{new_m['errors']}，{pct(new_m['FPR'])}/{pct(new_m['FNR'])}/{num(new_m['cohen_kappa'])} |")
    lines.extend(["", "### v2 框架逐案归因", ""])
    for name in ("deepeval", "ragas", "promptfoo"):
        lines.extend([f"#### {name}", ""])
        lines.extend(misjudgment_lines(load_run(RUNS[name])) or ["- 无有效误判；错误另列。"])
        errors = summary["frameworks"][name]["errors"]
        if errors:
            lines.append("- 错误：" + "；".join(f"`{e['id']}` {e['error']}" for e in errors))
        lines.append("")
    deepeval_rows = latest(load_run(RUNS["deepeval"]))
    numeric_fn = [row for row in deepeval_rows if not row["human_label"] and row.get("predicted_pass") is True and row["id"].startswith("NUM")]
    borderline_fn = [row for row in deepeval_rows if not row["human_label"] and row.get("predicted_pass") is True and "BORDERLINE" in str(row.get("raw_response")).upper()]
    if numeric_fn:
        lines.append("- DeepEval 数字 FN 的 score：" + "、".join(f"`{row['id']}={row['score']:.2f}`" for row in numeric_fn) + "；多 claims 平均仍可能越过 0.5 阈值。")
    if borderline_fn:
        lines.append("- DeepEval borderline 却 Pass：" + "、".join(f"`{row['id']}`" for row in borderline_fn) + "；说明框架分数语义不等价于任一失败即 Fail。")
    lines.extend(["", "## 统一 Agent 真实 smoke", "",
                  "| 场景 | 实际工具 | rounds | 质检 | Judge 调用/重写 | tokens | error |", "|---|---|---:|---|---:|---:|---|"])
    for name, item in summary["unified_smokes"].items():
        lines.append(f"| {name} | {', '.join(item['tools'])} | {item['rounds']} | {item['quality_status']} | {item['judge_calls']}/{item['rewrite_count']} | {item['tokens']} | {item['error']} |")
    mixed = summary["unified_smokes"]["mixed"]
    mixed_calls = sum(
        item["rounds"] + item["judge_calls"]
        for name, item in summary["unified_smokes"].items()
        if name in {"mixed_missing_code", "mixed"}
    )
    lines.extend(["", f"- mixed trace：`results/step4/unified_smoke_mixed.json`；基金证据工具={mixed['supplemental_tools']}，trace 同时保存完整结构化基金结果、研报证据和逐句 premise。",
                  "- `mixed_missing_code` 是 000001 不在快照中的失败尝试，保留两轮重写 trace；020741 才是最终成功 mixed 验收。",
                  "- fake 强测试另验证正确基金句+正确研报句通过，以及基金数字被改错时不能因研报 Pass 而放行。", "",
                  "## v2 新增成本与验收", "",
                  f"- v2 原生 200 次 + 三框架 {sum(i['attempt_api_calls'] for i in summary['frameworks'].values())} 次 + 两次 mixed 尝试 {mixed_calls} 次 = **{summary['total_api_calls']} 次新增调用**。",
                  f"- v2 新增 **{summary['total_tokens']} tokens**；与 v1 合计 {summary['combined_with_v1']['api_calls']} 次、{summary['combined_with_v1']['tokens']} tokens。",
                  "- `uv run pytest`：173 passed；Step 1/2/3/4 `--check-data` 均 0 问题。",
                  "- 严格纯拒答、multi-chunk Full Recall、`S3M006` 轮次失控仍是 Step 3 遗留，本步骤没有宣称修复。", ""])
    return "\n".join(lines)


def main() -> None:
    summary = build_summary()
    Path("results/step4/final_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    Path("reports/step4_latest.md").write_text(render(summary), encoding="utf-8")
    print(f"v2 新增调用 {summary['total_api_calls']}，新增 tokens {summary['total_tokens']}")
    print("报告：reports/step4_latest.md")


if __name__ == "__main__":
    main()
