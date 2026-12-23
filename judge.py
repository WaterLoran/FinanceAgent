"""Step 4 事实支撑 Judge：严格结构化解析、三策略与可选磁盘缓存。"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

from evalkit.llm import DEFAULT_MODEL, KIMI_BASE_URL

load_dotenv()

PROMPT_PATHS = {
    "A": Path("prompts/step4_judge_score_v1.txt"),
    "B": Path("prompts/step4_judge_binary_v1.txt"),
    "C": Path("prompts/step4_judge_binary_v1.txt"),
}


@dataclass
class JudgeResult:
    strategy: str
    verdict: str | None = None
    score: int | None = None
    evidence: str | None = None
    reason: str | None = None
    raw_response: str | None = None
    error: str | None = None
    model: str = DEFAULT_MODEL
    base_url: str = KIMI_BASE_URL
    repeat: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0
    votes: list[dict[str, Any]] = field(default_factory=list)

    @property
    def predicted_pass(self) -> bool | None:
        if self.error or self.verdict not in {"Pass", "Fail"}:
            return None
        return self.verdict == "Pass"

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "predicted_pass": self.predicted_pass,
            "total_tokens": self.total_tokens,
        }


def load_prompt(strategy: str) -> str:
    if strategy not in PROMPT_PATHS:
        raise ValueError(f"未知 Judge 策略: {strategy}")
    return PROMPT_PATHS[strategy].read_text(encoding="utf-8")


def _strict_json(raw: str) -> dict[str, Any]:
    if not isinstance(raw, str) or not raw.strip().startswith("{") or not raw.strip().endswith("}"):
        raise ValueError("输出不是纯 JSON 对象")
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError("JSON 顶层不是对象")
    return value


def parse_score_response(raw: str) -> tuple[int, str, str | None]:
    data = _strict_json(raw)
    score = data.get("score")
    if isinstance(score, bool) or not isinstance(score, int) or not 1 <= score <= 10:
        raise ValueError("score 必须是 1~10 的整数")
    reason = data.get("reason")
    if reason is not None and not isinstance(reason, str):
        raise ValueError("reason 必须是字符串")
    return score, "Pass" if score >= 6 else "Fail", reason


def parse_binary_response(raw: str) -> tuple[str, str, str | None]:
    data = _strict_json(raw)
    keys = list(data)
    if not keys or keys[0] != "evidence" or "verdict" not in keys:
        raise ValueError("JSON 必须先给 evidence，再给 verdict")
    if keys.index("verdict") < keys.index("evidence"):
        raise ValueError("verdict 不得先于 evidence")
    evidence = data["evidence"]
    verdict = data["verdict"]
    reason = data.get("reason")
    if not isinstance(evidence, str) or not evidence.strip():
        raise ValueError("evidence 必须是非空字符串")
    if verdict not in {"Pass", "Fail"}:
        raise ValueError("verdict 仅允许 Pass/Fail")
    if reason is not None and not isinstance(reason, str):
        raise ValueError("reason 必须是字符串")
    return evidence, verdict, reason


def resolve_api_key(base_url: str, api_key: str | None = None) -> str:
    if api_key:
        return api_key
    if "api.kimi.com" not in base_url:
        return "ollama"
    key = os.environ.get("KIMI_API_KEY")
    if not key:
        raise ValueError("Kimi 官方端点需要 KIMI_API_KEY")
    return key


def _usage(response: Any) -> tuple[int, int]:
    usage = getattr(response, "usage", None)
    return (
        int(getattr(usage, "prompt_tokens", 0) or 0),
        int(getattr(usage, "completion_tokens", 0) or 0),
    )


def judge_once(
    premise: str,
    hypothesis: str,
    *,
    strategy: str = "B",
    model: str = DEFAULT_MODEL,
    base_url: str = KIMI_BASE_URL,
    api_key: str | None = None,
    repeat: int = 0,
    client: Any | None = None,
) -> JudgeResult:
    """执行 A 或 B 的一次原始调用；API 与解析错误均只写 error。"""
    actual_strategy = strategy
    if strategy == "C":
        actual_strategy = "B"
    result = JudgeResult(
        strategy=actual_strategy, model=model, base_url=base_url, repeat=repeat
    )
    started = time.perf_counter()
    try:
        prompt = load_prompt(actual_strategy)
        request_messages = [
            {"role": "system", "content": prompt},
            {
                "role": "user",
                "content": (
                    f"<premise>\n{premise}\n</premise>\n"
                    f"<hypothesis>\n{hypothesis}\n</hypothesis>"
                ),
            },
        ]
        actual_client = client or OpenAI(
            api_key=resolve_api_key(base_url, api_key), base_url=base_url
        )
        response = actual_client.chat.completions.create(
            model=model, messages=request_messages
        )
        raw = response.choices[0].message.content
        result.raw_response = raw
        result.prompt_tokens, result.completion_tokens = _usage(response)
        if actual_strategy == "A":
            result.score, result.verdict, result.reason = parse_score_response(raw)
        else:
            result.evidence, result.verdict, result.reason = parse_binary_response(raw)
    except Exception as exc:
        result.error = f"{type(exc).__name__}: {exc}"[:500]
    finally:
        result.latency_s = round(time.perf_counter() - started, 3)
    return result


def judge_entailment(
    premise: str,
    hypothesis: str,
    *,
    strategy: str = "B",
    model: str = DEFAULT_MODEL,
    base_url: str = KIMI_BASE_URL,
    api_key: str | None = None,
    first_vote: JudgeResult | None = None,
    client: Any | None = None,
) -> JudgeResult:
    """执行 A/B/C；C 复用 first_vote，只补两票并严格检查多数。"""
    if strategy in {"A", "B"}:
        return judge_once(
            premise,
            hypothesis,
            strategy=strategy,
            model=model,
            base_url=base_url,
            api_key=api_key,
            client=client,
        )
    if strategy != "C":
        raise ValueError(f"未知 Judge 策略: {strategy}")
    started = time.perf_counter()
    votes = [
        first_vote
        or judge_once(
            premise,
            hypothesis,
            strategy="B",
            model=model,
            base_url=base_url,
            api_key=api_key,
            repeat=0,
            client=client,
        )
    ]
    for repeat in (1, 2):
        votes.append(
            judge_once(
                premise,
                hypothesis,
                strategy="B",
                model=model,
                base_url=base_url,
                api_key=api_key,
                repeat=repeat,
                client=client,
            )
        )
    valid = [vote.verdict for vote in votes if not vote.error and vote.verdict in {"Pass", "Fail"}]
    pass_count = valid.count("Pass")
    fail_count = valid.count("Fail")
    verdict = "Pass" if pass_count >= 2 else "Fail" if fail_count >= 2 else None
    errors = [vote.error for vote in votes if vote.error]
    result = JudgeResult(
        strategy="C",
        verdict=verdict,
        evidence=votes[0].evidence,
        reason="; ".join(vote.reason or "" for vote in votes if vote.reason),
        raw_response=votes[0].raw_response,
        model=model,
        base_url=base_url,
        prompt_tokens=sum(vote.prompt_tokens for vote in votes),
        completion_tokens=sum(vote.completion_tokens for vote in votes),
        votes=[vote.to_dict() for vote in votes],
    )
    if verdict is None:
        result.error = (
            "三次投票无有效多数；"
            + (" | ".join(errors) if errors else "有效票分歧")
        )[:500]
    result.latency_s = round(time.perf_counter() - started, 3)
    return result


def check_entailment(premise: str, hypothesis: str) -> bool:
    """用默认 Kimi B 策略返回支撑关系；异常明确抛出，绝不默认放行。"""
    result = judge_entailment(premise, hypothesis, strategy="B")
    if result.predicted_pass is None:
        raise RuntimeError(result.error or "Judge 未给出有效判定")
    return result.predicted_pass


class JudgeResponseCache:
    """线程安全磁盘缓存；key 包含数据、prompt、模型、端点、策略和票号。"""

    def __init__(self, path: str | Path = "results/step4/judge_cache.jsonl"):
        self.path = Path(path)
        self._data: dict[str, dict] = {}
        self._lock = threading.Lock()
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    item = json.loads(line)
                    self._data[item["key"]] = item["result"]

    @staticmethod
    def key(
        premise: str,
        hypothesis: str,
        *,
        strategy: str,
        prompt: str,
        model: str,
        base_url: str,
        repeat: int,
        case_id: str | None = None,
    ) -> str:
        payload = json.dumps(
            [case_id, premise, hypothesis, strategy, prompt, model, base_url, repeat],
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def get(self, key: str) -> dict | None:
        with self._lock:
            return self._data.get(key)

    def append(self, key: str, result: JudgeResult) -> None:
        if result.error:
            return
        item = {"key": key, "result": result.to_dict()}
        with self._lock:
            self._data[key] = item["result"]
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as file:
                file.write(json.dumps(item, ensure_ascii=False) + "\n")
