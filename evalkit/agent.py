"""Step 1 Agent 执行器：Function Calling 循环 + 结构化判分。

与 runner.py 的区别：runner 是单轮问答（Step 0），这里要处理
「模型发起工具调用 → 执行真实函数 → 结果回塞 → 模型继续」的多轮循环，
并把模型传的 arguments 完整记录下来，方便事后定位错在哪一层：
是工具函数查错了，还是大模型参数传错了。
"""

import hashlib
import json
import os
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import duckdb
from dotenv import load_dotenv
from openai import OpenAI

import tools_fund

load_dotenv()

MAX_TOOL_ROUNDS = 5


# ---------- 响应缓存（同步版，模式复用 runner.py 的 ResponseCache） ----------

class AgentResponseCache:
    """按 (model, base_url, system_prompt, tools, messages) 哈希的磁盘缓存。

    与 runner.py 的 ResponseCache 关键区别：key 必须包含 tools/schema 和完整
    messages——换 prompt、换工具集、换对话轮次都不得脏命中旧缓存。
    文件与 Step 0 共用 results/cache.jsonl（key 结构不同，互不干扰）。
    """

    def __init__(self, path: Path = Path("results/cache.jsonl")):
        self.path = Path(path)
        self._data: dict[str, dict] = {}
        self._lock = threading.Lock()  # step2 并发评测时多线程共享同一个 cache
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    item = json.loads(line)
                    self._data[item["key"]] = item

    @staticmethod
    def key(model: str, base_url: str, system_prompt: str,
            tools: list, messages: list) -> str:
        raw = json.dumps([model, base_url, system_prompt, tools, messages],
                         ensure_ascii=False)
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()

    def get(self, key: str) -> dict | None:
        with self._lock:
            return self._data.get(key)

    def append(self, key: str, message: dict, usage: dict) -> None:
        item = {"key": key, "message": message, **usage}
        with self._lock:
            self._data[key] = item
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")


# ---------- 用例 ----------

@dataclass(frozen=True)
class AgentCase:
    id: str
    input: str
    tag: str
    grader: str          # args | filter | clarify
    tool: str | None = None        # args 类用例期望调用的工具名
    expected_args: dict | None = None  # filter 类用例的条件槽位标准答案


def load_agent_cases(path: str) -> list[AgentCase]:
    cases = []
    seen = set()
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if item["id"] in seen:
                raise ValueError(f"{path}:{lineno} id 重复: {item['id']}")
            seen.add(item["id"])
            cases.append(AgentCase(
                id=item["id"], input=item["input"], tag=item["tag"],
                grader=item["grader"], tool=item.get("tool"),
                expected_args=item.get("expected_args"),
            ))
    return cases


# ---------- 执行 ----------

@dataclass
class AgentRun:
    final_text: str
    tool_calls: list[dict] = field(default_factory=list)  # [{name, arguments}]
    rounds: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    error: str | None = None


def run_agent(
    input_text: str,
    system_prompt: str,
    tools: list[dict],
    tool_functions: dict,
    model: str,
    base_url: str | None = None,
    api_key: str | None = None,
    cache: AgentResponseCache | None = None,
) -> AgentRun:
    """跑一轮 Function Calling 循环（同步，评测时逐题串行）。

    base_url/api_key 缺省走 Kimi；传 base_url 即可切换任意 OpenAI 兼容端点
    （如本地 Ollama：http://localhost:11434/v1，api_key 随便填非空字符串）。
    传 cache 时逐轮缓存模型响应，重跑同一评测可完整复现（temperature=1 下也一致）。
    """
    client = OpenAI(
        api_key=api_key or os.environ["KIMI_API_KEY"],
        base_url=base_url or "https://api.kimi.com/coding/v1",
    )
    base = base_url or "https://api.kimi.com/coding/v1"
    messages = [{"role": "system", "content": system_prompt},
                {"role": "user", "content": input_text}]
    run = AgentRun(final_text="")

    def chat(round_no: int):
        """一次模型调用：先查缓存，miss 才请求；Langfuse 启用时挂为 generation。"""
        from evalkit import observability
        cache_key = (AgentResponseCache.key(model, base, system_prompt, tools, messages)
                     if cache else None)
        hit = cache.get(cache_key) if cache_key else None
        if hit:
            return hit["message"], hit, True

        if not observability.enabled():
            resp = client.chat.completions.create(model=model, messages=messages, tools=tools)
        else:
            lf = observability._client()
            with lf.start_as_current_observation(
                as_type="generation", name=f"llm 第{round_no}轮", model=model,
                model_parameters={"temperature": "1"},
                metadata={"round": round_no},
                input={"messages": [dict(m) for m in messages]},
            ) as gen:
                resp = client.chat.completions.create(model=model, messages=messages, tools=tools)
                msg = resp.choices[0].message
                gen.update(
                    output={
                        "content": msg.content,
                        "tool_calls": [
                            {"name": c.function.name, "arguments": c.function.arguments}
                            for c in (msg.tool_calls or [])
                        ],
                    },
                    usage_details={
                        "input": resp.usage.prompt_tokens,
                        "output": resp.usage.completion_tokens,
                        "total": resp.usage.total_tokens,
                    },
                )
        msg = resp.choices[0].message
        msg_dict = msg.model_dump(exclude_none=True)
        usage = {"prompt_tokens": resp.usage.prompt_tokens,
                 "completion_tokens": resp.usage.completion_tokens,
                 "total_tokens": resp.usage.total_tokens}
        if cache:
            cache.append(cache_key, msg_dict, usage)
        return msg_dict, usage, False

    try:
        for round_no in range(1, MAX_TOOL_ROUNDS + 1):
            msg_dict, usage, _ = chat(round_no)
            run.prompt_tokens += usage["prompt_tokens"]
            run.completion_tokens += usage["completion_tokens"]
            messages.append(msg_dict)
            tool_calls = msg_dict.get("tool_calls") or []

            if not tool_calls:  # 模型直接回答（总结或追问）
                run.final_text = msg_dict.get("content") or ""
                return run

            for call in tool_calls:
                try:
                    args = json.loads(call["function"]["arguments"])
                except json.JSONDecodeError:
                    # 小模型常吐出非法 JSON：记下来当错误证据，别崩
                    run.tool_calls.append({"name": call["function"]["name"],
                                           "arguments": None,
                                           "raw": call["function"]["arguments"]})
                    run.error = f"工具参数不是合法 JSON: {call['function']['arguments'][:100]}"
                    return run
                run.tool_calls.append({"name": call["function"]["name"], "arguments": args})
                func = tool_functions.get(call["function"]["name"])
                if func is None:
                    result = {"error": f"未知工具 {call['function']['name']}"}
                else:
                    from evalkit import observability
                    try:
                        result = observability.observe_tool_call(
                            call["function"]["name"], args, lambda: func(**args))
                    except Exception as e:
                        result = {"error": f"{type(e).__name__}: {e}"}
                messages.append({"role": "tool", "tool_call_id": call["id"],
                                 "content": json.dumps(result, ensure_ascii=False)})
        run.error = f"超过 {MAX_TOOL_ROUNDS} 轮工具调用仍未给出最终回答"
    except Exception as e:
        run.error = f"{type(e).__name__}: {e}"[:300]
    return run


# ---------- 判分 ----------

def snapshot_fingerprint() -> tuple[str, dict]:
    """计算 fund_wide 当前内容的指纹 + 元信息。

    评测集的正确答案运行时才算，本身不绑定数据；但评测集出题时隐含着
    对数据分布的假设（代码存在、阈值有区分度）。指纹用于检测「考卷被换」：
    重建 DuckDB 后指纹必变，此时历史 run 的分数与新数据不可直接对比。
    """
    import hashlib

    con = duckdb.connect(tools_fund.DB_PATH, read_only=True)
    try:
        rows = con.execute(
            "SELECT code, name, fund_type, scale_yi, max_drawdown_1y, return_1y "
            "FROM fund_wide ORDER BY code").fetchall()
        meta_rows = con.execute(
            "SELECT built_at, nav_end_date, fund_count FROM snapshot_meta").fetchall()
    finally:
        con.close()
    h = hashlib.sha1()
    for row in rows:
        h.update(repr(row).encode())
    meta = dict(zip(("built_at", "nav_end_date", "fund_count"), meta_rows[0])) if meta_rows else {}
    return h.hexdigest()[:12], meta


def _filter_where(expected_args: dict) -> tuple[str, list]:
    conds, params = [], []
    if "fund_type" in expected_args:
        conds.append("fund_type = ?")
        params.append(expected_args["fund_type"])
    if "max_drawdown" in expected_args:
        conds.append("max_drawdown_1y <= ?")
        params.append(expected_args["max_drawdown"])
    if "min_scale_yi" in expected_args:
        conds.append("scale_yi >= ?")
        params.append(expected_args["min_scale_yi"])
    return ("WHERE " + " AND ".join(conds) if conds else ""), params


def count_matching_funds(expected_args: dict) -> int:
    """统计满足条件的总行数（不套 LIMIT），供体检判断标准答案是否被截断。"""
    where, params = _filter_where(expected_args)
    con = duckdb.connect(tools_fund.DB_PATH, read_only=True)
    try:
        return con.execute(
            f"SELECT COUNT(*) FROM fund_wide {where}", params).fetchone()[0]
    finally:
        con.close()


def ground_truth_codes(expected_args: dict) -> set[str]:
    """用期望槽位跑标准 SQL，得到筛选结果的标准答案集合。"""
    where, params = _filter_where(expected_args)
    limit = max(1, min(int(expected_args.get("limit", 10)), 100))
    con = duckdb.connect(tools_fund.DB_PATH, read_only=True)
    try:
        df = con.execute(
            f"SELECT code FROM fund_wide {where} ORDER BY scale_yi DESC, code ASC LIMIT ?",
            params + [limit]).fetchdf()
    finally:
        con.close()
    return set(df["code"])


def grade_case(case: AgentCase, run: AgentRun, truth: set[str] | None) -> dict:
    """返回 {correct, slot_ok, overlap, note}，三个指标分别对应 SOP 的①②③。"""

    def effective_slots(arguments: dict) -> dict:
        """模型调用里的实际生效条件槽位：忽略 limit，空串/None 视为未填。"""
        return {k: v for k, v in arguments.items()
                if k != "limit" and v not in (None, "")}

    if run.error:
        return {"correct": False, "slot_ok": False, "overlap": None,
                "note": f"运行报错: {run.error}"}

    if case.grader == "clarify":
        # 期望模型追问：整轮不允许发起任何工具调用
        ok = len(run.tool_calls) == 0
        return {"correct": ok, "slot_ok": ok, "overlap": None,
                "note": "正确追问" if ok else
                        f"未追问就调了工具: {[c['name'] for c in run.tool_calls]}"}

    if case.grader == "args":
        ok = any(c["name"] == case.tool and
                 all(c["arguments"].get(k) == v
                     for k, v in (case.expected_args or {}).items())
                 for c in run.tool_calls)
        return {"correct": ok, "slot_ok": ok, "overlap": None,
                "note": "参数正确" if ok else
                        f"期望调 {case.tool}({case.expected_args})，实际: {run.tool_calls}"}

    if case.grader == "filter":
        # 槽位准确率：是否存在一次 filter_funds_sop 调用，生效槽位与题目要求完全一致
        # （加了题目没说的条件是错的——SOP 槽位填充不允许"加戏"）
        def slot_match(call):
            return call["name"] == "filter_funds_sop" and (
                effective_slots(call["arguments"]) ==
                {k: v for k, v in (case.expected_args or {}).items() if k != "limit"})
        matched = next((c for c in run.tool_calls if slot_match(c)), None)
        slot_ok = matched is not None

        # 结果重合率：把模型实际调用（优先取槽位匹配的那次）重新执行，比集合
        target = matched or next(
            (c for c in reversed(run.tool_calls) if c["name"] == "filter_funds_sop"),
            None)
        if target is None:
            return {"correct": False, "slot_ok": False, "overlap": 0.0,
                    "note": f"一次 filter_funds_sop 都没调: {run.tool_calls}"}
        from tools_fund import filter_funds_sop  # 只查冻结快照，无副作用
        try:
            actual_rows = filter_funds_sop(**target["arguments"])
        except TypeError as e:
            # 模型传了工具不认识的参数名（如把 codes 塞给 filter_funds_sop）
            return {"correct": False, "slot_ok": False, "overlap": 0.0,
                    "note": f"参数无法执行: {type(e).__name__}: {e}"[:200]}
        except Exception as e:
            return {"correct": False, "slot_ok": False, "overlap": 0.0,
                    "note": f"查询执行失败: {type(e).__name__}: {e}"[:200]}
        actual = {r["code"] for r in actual_rows}
        union = actual | truth
        overlap = len(actual & truth) / len(union) if union else 1.0
        correct = actual == truth
        note = "结果集合一致" if correct else (
            f"槽位对但结果不同: 多查{sorted(actual - truth)} 漏查{sorted(truth - actual)}"
            if slot_ok else
            f"槽位传错: 期望{case.expected_args} 实际{target['arguments']}")
        return {"correct": correct, "slot_ok": slot_ok,
                "overlap": round(overlap, 3), "note": note}

    raise ValueError(f"未知 grader: {case.grader}")
