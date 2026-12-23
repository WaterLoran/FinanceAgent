"""Step 3 评测入口（薄组装层）：RAG 检索与生成评测。

检索模式不调用 LLM，生成模式复用 rag_agent、rag_grader 与 Langfuse。
运行：
  uv run python eval_step3.py --retrieval-only --retriever rrf
  uv run python eval_step3.py --run-id <同前>
  uv run python eval_step3.py --check-data
"""

import argparse
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from functools import wraps
from pathlib import Path
from types import SimpleNamespace

from evalkit.agent import AgentResponseCache
from evalkit.llm import DEFAULT_MODEL, KIMI_BASE_URL
from evalkit.report import diff_runs, load_run, print_summary, summarize, write_markdown

EVAL_NAME = "step3"
CASES_FILE = "evals/step3_rag_cases.jsonl"
INDEX_DIR = "data/rag"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Step 3 RAG 检索与生成评测")
    p.add_argument("--model", default=DEFAULT_MODEL, help="生成模式模型名")
    p.add_argument("--base-url", default=KIMI_BASE_URL,
                   help="OpenAI 兼容端点，默认 Kimi")
    p.add_argument("--cases", default=CASES_FILE, help="RAG 评测集 jsonl 路径")
    p.add_argument("--index-dir", default=INDEX_DIR, help="RAG 索引目录")
    p.add_argument("--retriever", choices=("bm25", "vector", "rrf"), default="rrf",
                   help="检索策略；检索模式使用所选策略，生成模式固定 RRF")
    p.add_argument("--retrieval-only", action="store_true",
                   help="只跑检索评测，不加载 Agent、不调用 LLM")
    p.add_argument("--check-data", action="store_true",
                   help="只校验评测集与索引，不调用模型")
    p.add_argument("--run-id", default=None,
                   help="指定 run_id 断点续跑；error 记录会在下次重试")
    p.add_argument("--no-cache", action="store_true", help="禁用生成模式响应缓存")
    p.add_argument("--concurrency", type=int, default=5, help="并行评测量，默认 5")
    args = p.parse_args(argv)
    if args.concurrency < 1:
        p.error("--concurrency 必须大于等于 1")
    return args


def case_kind(case: dict) -> str:
    """读取评测集的任务类型，兼容 grader/kind/type/task 字段。"""
    for key in ("grader", "kind", "type", "task"):
        value = str(case.get(key, "")).lower()
        if "retriev" in value:
            return "retrieval"
        if "generat" in value or "answer" in value:
            return "generation"
    if any(key in case for key in
           ("expected_doc_ids", "relevant_doc_ids", "gold_doc_ids")):
        return "retrieval"
    return "generation"


def cases_for_mode(cases: list[dict], *, retrieval_only: bool) -> list[dict]:
    """RAG gold 同题双用，不拆成检索、生成两份；其余类型仍按模式筛选。"""
    selected = []
    for case in cases:
        labels = " ".join(str(case.get(key, "")) for key in ("grader", "kind", "type", "task")).lower()
        shared_rag = "rag" in labels or any(
            key in case for key in ("expected_doc_ids", "relevant_doc_ids", "gold_doc_ids"))
        target = "retrieval" if retrieval_only else "generation"
        if shared_rag or case_kind(case) == target:
            selected.append(case)
    return selected


def case_input(case: dict) -> str:
    return case.get("input", case.get("query", ""))


def collapse_records(records: list[dict]) -> dict[str, dict]:
    """每题只保留最后成功记录；从未成功则保留最新记录（含最新错误）。"""
    latest: dict[str, dict] = {}
    last_success: dict[str, dict] = {}
    for record in records:
        case_id = record["case_id"]
        latest[case_id] = record
        if not record.get("error"):
            last_success[case_id] = record
    return {
        case_id: last_success.get(case_id, record)
        for case_id, record in latest.items()
    }


def records_for_cases(records: list[dict], cases: list[dict]) -> list[dict]:
    """按当前题序汇总，既不重复计题，也不混入同 run 文件里的其他考卷。"""
    selected = collapse_records(records)
    return [selected[case["id"]] for case in cases if case["id"] in selected]


def pending_cases(cases: list[dict], records: list[dict]) -> list[dict]:
    """只有无 error 的记录算完成；失败题在同 run-id 下重新执行。"""
    completed = {
        case_id for case_id, record in collapse_records(records).items()
        if not record.get("error")
    }
    return [case for case in cases if case["id"] not in completed]


def index_fingerprint(index_dir: str | Path) -> str:
    """直接采用索引构建器写入 manifest 的指纹，不在入口另算一套。"""
    directory = Path(index_dir)
    candidates = (directory / "manifest.json", directory / "index_manifest.json")
    path = next((path for path in candidates if path.exists()), candidates[0])
    manifest = json.loads(path.read_text(encoding="utf-8"))
    fingerprint = manifest.get("fingerprint") or manifest.get("index_fingerprint")
    if not fingerprint:
        raise ValueError(f"索引 manifest 缺少 fingerprint: {path}")
    return str(fingerprint)


def _error_record(case: dict, *, run_id: str, model: str,
                  error: str, latency_s: float, extra: dict) -> dict:
    return {
        "run_id": run_id,
        "case_id": case["id"],
        "input": case_input(case),
        "tag": case.get("tag", case_kind(case)),
        "grader": case.get("grader", case_kind(case)),
        "correct": False,
        "note": f"评测框架异常: {error}"[:200],
        "model": model,
        "error": error[:300],
        "latency_s": round(latency_s, 3),
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        **extra,
    }


def run_pending(pending: list[dict], *, run_id: str, model: str,
                run_path: Path, concurrency: int, worker, extra: dict) -> list[dict]:
    """并发执行，主线程独占追加 run 文件；单题异常落盘且不拖垮整轮。"""
    fresh: dict[str, dict] = {}
    if not pending:
        return []
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = {pool.submit(worker, case): case for case in pending}
        submitted_at = {future: time.perf_counter() for future in futures}
        for n, future in enumerate(as_completed(futures), 1):
            case = futures[future]
            try:
                record = future.result()
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                record = _error_record(
                    case, run_id=run_id, model=model, error=error,
                    latency_s=time.perf_counter() - submitted_at[future], extra=extra)
            fresh[case["id"]] = record
            with run_path.open("a", encoding="utf-8") as file:
                file.write(json.dumps(record, ensure_ascii=False) + "\n")
            correct = record.get("correct")
            mark = "-" if correct is None else ("✓" if correct else "✗")
            print(f"[{n:02d}/{len(pending)}] {mark} {case['id']} "
                  f"({case.get('tag', case_kind(case))}) {record['note'][:110]}")
    return [fresh[case["id"]] for case in pending]


def retrieved_doc_ids(retrieval_trace) -> list[str]:
    """从执行器记录的检索 trace 提取文档 ID，供机械引用检查使用。"""
    found: list[str] = []

    def visit(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if key in ("doc_id", "document_id") and item is not None:
                    doc_id = str(item)
                    if doc_id not in found:
                        found.append(doc_id)
                else:
                    visit(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                visit(item)

    visit(retrieval_trace)
    return found


def mechanical_citation_check(run) -> dict:
    """只核对检索文档 ID 是否出现在答案中，不判断陈述真实性。"""
    retrieved = retrieved_doc_ids(run.retrieval_trace)
    final_text = run.final_text or ""
    citation_ids = list(dict.fromkeys(re.findall(r"\[([^\[\]\s]+)\]", final_text)))
    cited = [doc_id for doc_id in retrieved if doc_id in citation_ids]
    invalid = [doc_id for doc_id in citation_ids if doc_id not in retrieved]
    return {
        "mode": "mechanical_doc_id_match",
        "retrieved_doc_ids": retrieved,
        "cited_doc_ids": cited,
        "invalid_cited_doc_ids": invalid,
        "has_retrieved_citation": bool(cited),
        "passed": bool(cited) and not invalid,
        "note": "仅机械核对 [doc_id] 引用，未做人工事实性或幻觉审计",
    }


def scored_mean(records: list[dict], key: str) -> tuple[float | None, int]:
    """只平均非 None 指标，并返回实际计分题数；abstention 不按零分计入。"""
    values = [float(record[key]) for record in records if record.get(key) is not None]
    return (sum(values) / len(values) if values else None), len(values)


def citation_summary(records: list[dict]) -> dict[str, int]:
    """answerable 看引用，abstention 看正确拒答，不把无引用拒答算失败。"""
    answerable = [record for record in records if record.get("is_abstention") is False]
    abstention = [record for record in records if record.get("is_abstention") is True]
    return {
        "answerable_passed": sum(bool(record.get("citation_check_passed")) for record in answerable),
        "answerable_total": len(answerable),
        "abstention_passed": sum(bool(record.get("correct")) for record in abstention),
        "abstention_total": len(abstention),
    }


def _write_report(records: list[dict], *, report_path: Path,
                  wall_time_s: float, extra_md: str) -> dict:
    summary = summarize(records)
    # 并发时逐题 latency 之和不是实际耗时，报告统一记录本轮 wall time。
    summary["latency_s"] = round(wall_time_s, 2)
    print_summary(summary)
    write_markdown(summary, report_path, extra_md=extra_md)
    print(f"报告：{report_path}")
    return summary


def _print_run_diff(run_path: Path, records: list[dict]) -> None:
    """对比最近一个历史 run；缓存文件不是 run，必须排除。"""
    candidates = [
        path for path in sorted(run_path.parent.glob("*.jsonl"))
        if path != run_path and not path.name.startswith("cache_")
    ]
    for path in reversed(candidates):
        try:
            previous = load_run(path)
        except (json.JSONDecodeError, OSError):
            continue
        if not previous or "case_id" not in previous[0]:
            continue
        diff = diff_runs(list(collapse_records(previous).values()), records)
        print(f"\n对比上一个 run（{diff['previous_run']}）：")
        print(f"  回归（上次对这次错）：{diff['newly_wrong'] or '无'}")
        print(f"  修复（上次错这次对）：{diff['newly_right'] or '无'}")
        return


def _load_searcher(index_dir: str):
    from rag_search import RagSearcher

    return RagSearcher(index_dir=index_dir)


def _retrieval_worker(case: dict, *, searcher, search_lock: threading.Lock,
                      retriever: str, grade_retrieval_case,
                      run_id: str, model: str, fingerprint: str) -> dict:
    started = time.perf_counter()
    with search_lock:
        results = searcher.search(case_input(case), method=retriever, top_k=5)
    grade = grade_retrieval_case(case, results)
    return {
        "run_id": run_id,
        "case_id": case["id"],
        "input": case_input(case),
        "tag": case.get("tag", "retrieval"),
        "grader": case.get("grader", "retrieval"),
        **grade,
        "model": model,
        "error": None,
        "retriever": retriever,
        "index_fingerprint": fingerprint,
        "retrieval_results": results,
        "latency_s": round(time.perf_counter() - started, 3),
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "finished_at": datetime.now().isoformat(timespec="seconds"),
    }


def _run_retrieval(cases: list[dict], args, *, run_id: str,
                   run_path: Path, fingerprint: str) -> tuple[list[dict], float]:
    from evalkit.rag_grader import grade_retrieval_case

    # 索引及向量模型在主线程只加载一次；worker 共享只读 searcher。
    searcher = _load_searcher(args.index_dir)
    if args.retriever in ("vector", "rrf"):
        searcher.vector_search("索引预热", top_k=1)
    search_lock = threading.Lock()
    model = f"retrieval:{args.retriever}"
    existing = load_run(run_path) if run_path.exists() else []
    pending = pending_cases(cases, existing)
    print(f"检索评测：{len(cases)} 题，策略 {args.retriever}，"
          f"待跑 {len(pending)}，并发 {args.concurrency}，零 LLM")
    started = time.perf_counter()
    fresh = run_pending(
        pending, run_id=run_id, model=model, run_path=run_path,
        concurrency=args.concurrency,
        worker=lambda case: _retrieval_worker(
            case, searcher=searcher, search_lock=search_lock,
            retriever=args.retriever, grade_retrieval_case=grade_retrieval_case,
            run_id=run_id, model=model, fingerprint=fingerprint),
        extra={"retriever": args.retriever, "index_fingerprint": fingerprint})
    wall_time_s = time.perf_counter() - started
    records = records_for_cases(existing + fresh, cases)
    return records, wall_time_s


def _generation_worker(case: dict, *, run_id: str, model: str,
                       base_url: str, api_key: str, cache, fingerprint: str,
                       cases_path: str, prompt_client, system_prompt: str,
                       tools: list[dict], tool_functions,
                       run_rag_agent, grade_generation_case) -> dict:
    from evalkit import observability

    observed_case = dict(case)
    observed_case.update({
        "input": case_input(case),
        "tag": case.get("tag", "generation"),
        "grader": case.get("grader", "generation"),
    })
    observed_case.setdefault("expected_args", None)
    ns_case = SimpleNamespace(**observed_case)
    box: dict = {}

    def work():
        started = time.perf_counter()
        run = run_rag_agent(
            case_input(case), system_prompt, tools, tool_functions, model,
            base_url=base_url, api_key=api_key, cache=cache)
        box["run"] = run
        box["latency_s"] = round(time.perf_counter() - started, 3)
        grade = grade_generation_case(case, run)
        citation_check = mechanical_citation_check(run)
        box["grade"] = grade
        box["citation_check"] = citation_check
        observability.score_current_trace(
            "correct", 1.0 if grade["correct"] else 0.0, comment=grade["note"])
        if run.error:
            observability.mark_current_span("ERROR", f"运行报错: {run.error}")
        elif not grade["correct"]:
            observability.mark_current_span("ERROR", grade["note"][:200])
        return grade["correct"]

    observability.observe_agent_case(
        ns_case, run_id, work,
        output_getter=lambda: {
            "final_text": (box["run"].final_text or "")[:500],
            "tool_calls": box["run"].tool_calls,
            "retrieval_trace": box["run"].retrieval_trace,
            "note": box["grade"]["note"],
            "citation_check": box["citation_check"],
        } if box else None,
        ctx={
            "model": model,
            "environment": "local-eval",
            "step": EVAL_NAME,
            "prompt_client": prompt_client,
            "trace_metadata": {
                "fingerprint": fingerprint,
                "retriever": "rrf",
                "cases": cases_path,
            },
        })
    run = box["run"]
    return {
        "run_id": run_id,
        "case_id": case["id"],
        "input": case_input(case),
        "tag": case.get("tag", "generation"),
        "grader": case.get("grader", "generation"),
        "final_text": run.final_text,
        "tool_calls": run.tool_calls,
        "retrieval_trace": run.retrieval_trace,
        "rounds": run.rounds,
        **box["grade"],
        "citation_check": box["citation_check"],
        "citation_check_passed": (
            box["grade"]["correct"] if box["grade"].get("is_abstention")
            else box["citation_check"]["passed"]
        ),
        "model": model,
        "error": run.error,
        "retriever": "rrf",
        "index_fingerprint": fingerprint,
        "latency_s": box["latency_s"],
        "prompt_tokens": run.prompt_tokens,
        "completion_tokens": run.completion_tokens,
        "total_tokens": run.prompt_tokens + run.completion_tokens,
        "finished_at": datetime.now().isoformat(timespec="seconds"),
    }


def _load_generation_components(index_dir: str) -> dict:
    """主线程加载 Agent 接口和共享 searcher，工具调用统一串行保护。"""
    from agent_step3 import SYSTEM_PROMPT, TOOL_FUNCTIONS, TOOLS
    from evalkit.rag_agent import run_rag_agent
    from evalkit.rag_grader import grade_generation_case
    import tools_rag
    from tools_rag import search_reports

    searcher = _load_searcher(index_dir)
    searcher.vector_search("索引预热", top_k=1)
    original_get_searcher = tools_rag.get_searcher
    search_lock = threading.Lock()
    tool_functions = dict(TOOL_FUNCTIONS)
    if "search_reports" in tool_functions:
        @wraps(search_reports)
        def locked_rrf_search(query: str, retriever: str = "rrf"):
            del retriever  # 生成评测固定 RRF，模型不能切换考卷策略。
            with search_lock:
                # 工具没有 searcher 参数，仅在调用期间注入入口选定的实例。
                tools_rag.get_searcher = lambda: searcher
                try:
                    return search_reports(query=query, retriever="rrf")
                finally:
                    tools_rag.get_searcher = original_get_searcher

        tool_functions["search_reports"] = locked_rrf_search
    return {
        "system_prompt": SYSTEM_PROMPT,
        "tools": TOOLS,
        "tool_functions": tool_functions,
        "run_rag_agent": run_rag_agent,
        "grade_generation_case": grade_generation_case,
    }


def _run_generation(cases: list[dict], args, *, run_id: str,
                    run_path: Path, fingerprint: str) -> tuple[list[dict], float]:
    from evalkit import observability

    components = _load_generation_components(args.index_dir)
    prompt_client = observability.get_or_create_prompt(
        "step3_rag_agent_system_v1", components["system_prompt"])
    is_local = "api.kimi.com" not in args.base_url
    api_key = "ollama" if is_local else os.environ["KIMI_API_KEY"]
    cache = None if args.no_cache else AgentResponseCache(
        path=Path("results/step3") / f"cache_{fingerprint}.jsonl")
    existing = load_run(run_path) if run_path.exists() else []
    pending = pending_cases(cases, existing)
    print(f"生成评测：{len(cases)} 题，模型 {args.model}，固定 RRF，"
          f"待跑 {len(pending)}，缓存{'关' if args.no_cache else '开'}，"
          f"并发 {args.concurrency}")
    started = time.perf_counter()
    fresh = run_pending(
        pending, run_id=run_id, model=args.model, run_path=run_path,
        concurrency=args.concurrency,
        worker=lambda case: _generation_worker(
            case, run_id=run_id, model=args.model, base_url=args.base_url,
            api_key=api_key, cache=cache, fingerprint=fingerprint,
            cases_path=args.cases, prompt_client=prompt_client,
            system_prompt=components["system_prompt"], tools=components["tools"],
            tool_functions=components["tool_functions"],
            run_rag_agent=components["run_rag_agent"],
            grade_generation_case=components["grade_generation_case"]),
        extra={"retriever": "rrf", "index_fingerprint": fingerprint})
    wall_time_s = time.perf_counter() - started
    records = records_for_cases(existing + fresh, cases)
    return records, wall_time_s


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    from evalkit.rag_grader import load_rag_cases, validate_rag_cases

    all_cases = load_rag_cases(args.cases)
    if args.check_data:
        problems = validate_rag_cases(all_cases, index_dir=args.index_dir)
        for problem in problems:
            print(f"  ✗ {problem}")
        print(f"\n{len(all_cases)} 题校验完，{len(problems)} 个问题")
        if problems:
            raise SystemExit(1)
        return

    cases = cases_for_mode(all_cases, retrieval_only=args.retrieval_only)
    if not cases:
        mode = "检索" if args.retrieval_only else "生成"
        raise ValueError(f"评测集没有{mode}用例: {args.cases}")
    fingerprint = index_fingerprint(args.index_dir)
    safe_model = args.model.replace(":", "_")
    suffix = f"retrieval_{args.retriever}" if args.retrieval_only else safe_model
    run_id = args.run_id or f"{datetime.now():%Y%m%d_%H%M%S}_{suffix}"
    run_path = Path("results") / EVAL_NAME / f"{run_id}.jsonl"
    run_path.parent.mkdir(parents=True, exist_ok=True)

    if args.retrieval_only:
        records, wall_time_s = _run_retrieval(
            cases, args, run_id=run_id, run_path=run_path, fingerprint=fingerprint)
        recall_at_5, recall_count = scored_mean(records, "recall_at_5")
        full_recall, full_recall_count = scored_mean(records, "full_recall")
        mrr, mrr_count = scored_mean(records, "mrr")
        recall_text = "N/A" if recall_at_5 is None else f"{recall_at_5:.1%}"
        full_recall_text = "N/A" if full_recall is None else f"{full_recall:.1%}"
        mrr_text = "N/A" if mrr is None else f"{mrr:.4f}"
        print(f"\n本轮实际 wall time：{wall_time_s:.1f}s")
        print(f"Recall@5（至少中一个）：{recall_text}（计分 {recall_count}/{len(records)}）")
        print(f"Full recall：{full_recall_text}（计分 {full_recall_count}/{len(records)}）  "
              f"MRR：{mrr_text}（计分 {mrr_count}/{len(records)}）")
        print(f"逐条明细：{run_path}")
        _print_run_diff(run_path, records)
        extra_md = "\n".join([
            "## Step 3 检索指标", "",
            f"- 索引指纹：`{fingerprint}`",
            f"- 检索策略：`{args.retriever}`（top_k=5，零 LLM）",
            "- 计分口径：abstention 的 None 指标排除，不按零分计入。",
            f"- 实际 wall time：{wall_time_s:.2f}s（不是并发逐题耗时之和）", "",
            "| 指标 | 数值 | 实际计分题数 | 总题数 |", "|---|---|---|---|",
            f"| Recall@5（至少中一个） | {recall_text} | {recall_count} | {len(records)} |",
            f"| Full recall | {full_recall_text} | {full_recall_count} | {len(records)} |",
            f"| MRR | {mrr_text} | {mrr_count} | {len(records)} |",
        ])
        report_path = Path("reports") / f"step3_{args.retriever}_latest.md"
    else:
        records, wall_time_s = _run_generation(
            cases, args, run_id=run_id, run_path=run_path, fingerprint=fingerprint)
        citations = citation_summary(records)
        print(f"\n本轮实际 wall time：{wall_time_s:.1f}s")
        print(f"Answerable 机械引用检查：{citations['answerable_passed']}/"
              f"{citations['answerable_total']}")
        print(f"Abstention 正确拒答：{citations['abstention_passed']}/"
              f"{citations['abstention_total']}（无引用不扣分）")
        print("注意：这只是文档 ID 机械核对，不是人工事实性或幻觉审计。")
        print(f"逐条明细：{run_path}")
        _print_run_diff(run_path, records)
        extra_md = "\n".join([
            "## Step 3 生成评测", "",
            f"- 索引指纹：`{fingerprint}`",
            "- 检索策略：`rrf`",
            f"- 实际 wall time：{wall_time_s:.2f}s（不是并发逐题耗时之和）",
            f"- Answerable 机械引用检查：{citations['answerable_passed']}/{citations['answerable_total']}",
            f"- Abstention 正确拒答：{citations['abstention_passed']}/{citations['abstention_total']}（无引用不扣分）",
            "- 边界：仅机械核对文档 ID 是否出现，不代表人工事实性核查，也未宣称完成幻觉审计。",
        ])
        report_path = Path("reports") / "step3_latest.md"

    _write_report(records, report_path=report_path,
                  wall_time_s=wall_time_s, extra_md=extra_md)


if __name__ == "__main__":
    main()
