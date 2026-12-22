"""报告层：汇总单次 run、对比历史 run、DuckDB 跨 run 查询。"""

import json
from collections import defaultdict
from pathlib import Path


def summarize(records: list[dict]) -> dict:
    graded = [r for r in records if r.get("correct") is not None]
    correct = sum(1 for r in graded if r["correct"])
    errors = [r for r in records if r.get("error")]

    by_tag: dict[str, dict] = defaultdict(lambda: {"total": 0, "correct": 0})
    for r in graded:
        by_tag[r["tag"]]["total"] += 1
        by_tag[r["tag"]]["correct"] += int(r["correct"])

    return {
        "run_id": records[0]["run_id"] if records else "",
        "model": records[0]["model"] if records else "",
        "total": len(records),
        "graded": len(graded),
        "correct": correct,
        "accuracy": round(correct / len(graded), 4) if graded else None,
        "latency_s": round(sum(r["latency_s"] for r in records), 2),
        "total_tokens": sum(r["total_tokens"] for r in records),
        "wrong_case_ids": [r["case_id"] for r in graded if not r["correct"]],
        "error_case_ids": [r["case_id"] for r in errors],
        "by_tag": {
            tag: {**v, "accuracy": round(v["correct"] / v["total"], 4)}
            for tag, v in sorted(by_tag.items())
        },
    }


def print_summary(s: dict) -> None:
    print(f"\n===== {s['run_id']} =====")
    print(f"模型：{s['model']}  正确率：{s['correct']}/{s['graded']} = {s['accuracy'] * 100:.1f}%")
    print(f"耗时：{s['latency_s']}s  总 Token：{s['total_tokens']}")
    print(f"答错：{s['wrong_case_ids']}  异常：{s['error_case_ids']}")
    print("分标签：")
    for tag, v in s["by_tag"].items():
        print(f"  {tag:<8} {v['correct']}/{v['total']} = {v['accuracy'] * 100:.0f}%")


def write_markdown(s: dict, path: str | Path, extra_md: str | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# 评测报告 {s['run_id']}",
        "",
        f"- 模型：`{s['model']}`",
        f"- 正确率：**{s['correct']}/{s['graded']} = {s['accuracy'] * 100:.1f}%**",
        f"- 耗时：{s['latency_s']}s　总 Token：{s['total_tokens']}",
        f"- 答错题：{', '.join(s['wrong_case_ids']) or '无'}",
        f"- 异常题：{', '.join(s['error_case_ids']) or '无'}",
        "",
        "| 标签 | 正确/总数 | 正确率 |",
        "|---|---|---|",
    ]
    for tag, v in s["by_tag"].items():
        lines.append(f"| {tag} | {v['correct']}/{v['total']} | {v['accuracy'] * 100:.0f}% |")
    if extra_md:
        lines += ["", extra_md.rstrip("\n")]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_run(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def previous_run(current_path: str | Path) -> Path | None:
    """同目录下早于当前 run 的最新一个文件。"""
    current_path = Path(current_path)
    others = sorted(p for p in current_path.parent.glob("*.jsonl") if p != current_path)
    return others[-1] if others else None


def diff_runs(prev_records: list[dict], curr_records: list[dict]) -> dict:
    prev = {r["case_id"]: r.get("correct") for r in prev_records}
    curr = {r["case_id"]: r.get("correct") for r in curr_records}
    common = set(prev) & set(curr)
    return {
        "previous_run": prev_records[0]["run_id"] if prev_records else "",
        "newly_wrong": sorted(c for c in common if prev[c] and not curr[c]),
        "newly_right": sorted(c for c in common if not prev[c] and curr[c]),
    }


def accuracy_by_run(results_dir: str = "results") -> list[dict]:
    """DuckDB 直接 SQL 查询所有历史 run（results/*/*.jsonl），无需建库。"""
    import duckdb

    rel = duckdb.sql(
        f"select * from read_json_auto('{results_dir}/*/*.jsonl', "
        f"format='newline_delimited', union_by_name=true)"
    )
    result = duckdb.sql(
        """
        select run_id, coalesce(model, '(未记录)') as model,
               count(*) as cases,
               sum(case when correct then 1 else 0 end) as correct,
               round(avg(case when correct then 1.0 else 0.0 end), 4) as accuracy,
               sum(coalesce(total_tokens, 0)) as total_tokens
        from rel
        group by run_id, model
        order by run_id
        """
    )
    cols = [d[0] for d in result.description]
    return [dict(zip(cols, row)) for row in result.fetchall()]
