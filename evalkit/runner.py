"""执行器：异步并发调用模型，逐条落盘，支持断点续跑与响应缓存。"""

import asyncio
import hashlib
import json
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from evalkit import observability
from evalkit.datasets import Case
from evalkit.graders import Grader
from evalkit.llm import ask_llm_async

DEFAULT_CACHE_PATH = Path("results/cache.jsonl")


@dataclass
class CaseResult:
    run_id: str
    case_id: str
    input: str
    expected: str
    tag: str
    model: str
    model_output: str | None
    correct: bool | None
    latency_s: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cached: bool
    error: str | None
    finished_at: str


class ResponseCache:
    """按 (model, system_prompt, input) 哈希的磁盘缓存，命中就不再调 API。"""

    def __init__(self, path: Path = DEFAULT_CACHE_PATH):
        self.path = Path(path)
        self._data: dict[str, dict] = {}
        self._lock = asyncio.Lock()
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    item = json.loads(line)
                    self._data[item["key"]] = item

    @staticmethod
    def key(model: str, system_prompt: str, question: str) -> str:
        raw = json.dumps([model, system_prompt, question], ensure_ascii=False)
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()

    def get(self, key: str) -> dict | None:
        return self._data.get(key)

    async def append(self, key: str, content: str, usage) -> None:
        item = {
            "key": key,
            "content": content,
            "prompt_tokens": usage.prompt_tokens,
            "completion_tokens": usage.completion_tokens,
            "total_tokens": usage.total_tokens,
        }
        async with self._lock:
            self._data[key] = item
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")


class Runner:
    """调用模型并产出 CaseResult。grader 可选——不传就只记录原始输出，可事后补判。"""

    def __init__(
        self,
        model: str,
        system_prompt: str = "",
        run_id: str = "",
        concurrency: int = 5,
        run_path: Path | None = None,
        cache: ResponseCache | None = None,
    ):
        self.model = model
        self.system_prompt = system_prompt
        self.run_id = run_id
        self.concurrency = concurrency
        self.run_path = Path(run_path) if run_path else None
        self.cache = cache
        self._sem = asyncio.Semaphore(concurrency)
        self._file_lock = asyncio.Lock()

    def run(self, cases: list[Case], grader: Grader | None = None) -> list[dict]:
        """返回全部用例的结果（含续跑时已完成的），每条为 CaseResult 的字典形式。"""
        return asyncio.run(self._run_all(cases, grader))

    async def _run_all(self, cases: list[Case], grader: Grader | None) -> list[dict]:
        done: dict[str, dict] = {}
        if self.run_path and self.run_path.exists():
            for line in self.run_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    done[rec["case_id"]] = rec

        todo = [c for c in cases if c.id not in done]
        if todo:
            print(f"本轮需执行 {len(todo)} 题（已完成 {len(done)} 题）")
            async with asyncio.TaskGroup() as tg:
                tasks = {tg.create_task(self._run_one(c, grader)): c for c in todo}
            for task, case in tasks.items():
                done[case.id] = asdict(await task)
        else:
            print("所有用例均已完成，无需调用模型")

        return [done[c.id] for c in cases if c.id in done]

    async def _run_one(self, case: Case, grader: Grader | None) -> CaseResult:
        async with self._sem:
            t0 = time.perf_counter()
            cached, error = False, None
            correct = None
            content, p_tok, c_tok, total_tok = None, 0, 0, 0

            async def work() -> None:
                nonlocal cached, error, correct, content, p_tok, c_tok, total_tok
                key = ResponseCache.key(self.model, self.system_prompt, case.input)
                hit = self.cache.get(key) if self.cache else None
                if hit:
                    cached = True
                    content = hit["content"]
                    p_tok, c_tok, total_tok = hit["prompt_tokens"], hit["completion_tokens"], hit["total_tokens"]
                else:
                    try:
                        content, usage = await ask_llm_async(case.input, self.system_prompt, self.model)
                        p_tok, c_tok, total_tok = usage.prompt_tokens, usage.completion_tokens, usage.total_tokens
                        if self.cache:
                            await self.cache.append(key, content, usage)
                    except Exception as e:
                        error = f"{type(e).__name__}: {e}"[:200]

                if grader and error is None:
                    try:
                        correct = grader.grade(case.expected, content)
                        observability.score_current_trace(
                            "correct",
                            1.0 if correct else 0.0,
                            comment=f"expected={case.expected}｜output={content}",
                        )
                    except Exception as e:
                        error = f"grader: {type(e).__name__}: {e}"[:200]

            await observability.observe_case(case, self.run_id, work, output_getter=lambda: content)
            latency = time.perf_counter() - t0

            rec = CaseResult(
                run_id=self.run_id,
                case_id=case.id,
                input=case.input,
                expected=case.expected,
                tag=case.tag,
                model=self.model,
                model_output=content,
                correct=correct,
                latency_s=round(latency, 3),
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                total_tokens=total_tok,
                cached=cached,
                error=error,
                finished_at=datetime.now().isoformat(timespec="seconds"),
            )
            if self.run_path:
                async with self._file_lock:
                    self.run_path.parent.mkdir(parents=True, exist_ok=True)
                    with self.run_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")
            return rec
