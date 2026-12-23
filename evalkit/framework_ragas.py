"""Ragas 0.4 DiscreteMetric 适配器；不依赖已删除的 AspectCritic。"""

from __future__ import annotations

import time
from importlib.metadata import version

from openai import OpenAI

from judge import load_prompt


class CountingOpenAI(OpenAI):
    def post(self, *args, **kwargs):
        self.calls = getattr(self, "calls", 0) + 1
        response = super().post(*args, **kwargs)
        usage = getattr(response, "usage", None)
        self.prompt_tokens = getattr(self, "prompt_tokens", 0) + int(getattr(usage, "prompt_tokens", 0) or 0)
        self.completion_tokens = getattr(self, "completion_tokens", 0) + int(getattr(usage, "completion_tokens", 0) or 0)
        return response


def run_case(case: dict, *, model: str, base_url: str, api_key: str, **kwargs) -> dict:
    from ragas.llms import llm_factory
    from ragas.metrics import DiscreteMetric

    started = time.perf_counter()
    client = CountingOpenAI(api_key=api_key, base_url=base_url)
    try:
        llm = llm_factory(model, client=client, temperature=1, top_p=0.95)
        static_prompt = load_prompt("B").replace("{", "{{").replace("}", "}}")
        prompt = static_prompt + (
            "\n\n输入如下：\n<premise>\n{premise}\n</premise>\n"
            "<hypothesis>\n{hypothesis}\n</hypothesis>\n"
            "结构化输出的 reason 必须先写证据，再解释结论；value 只能是 Pass 或 Fail。"
        )
        metric = DiscreteMetric(
            name="step4_evidence_first_entailment",
            allowed_values=["Pass", "Fail"],
            prompt=prompt,
        )
        result = metric.score(
            llm=llm, premise=case["premise"], hypothesis=case["hypothesis"]
        )
        verdict = result.value
        if verdict not in {"Pass", "Fail"}:
            raise ValueError(f"Ragas 返回非法离散值: {verdict}")
        return {
            "framework": "ragas", "framework_version": version("ragas"),
            "strategy": "B", "verdict": verdict,
            "predicted_pass": verdict == "Pass",
            "evidence": getattr(result, "reason", None),
            "reason": getattr(result, "reason", None),
            "raw_response": result.traces,
            "error": None,
            "prompt_tokens": getattr(client, "prompt_tokens", 0),
            "completion_tokens": getattr(client, "completion_tokens", 0),
            "total_tokens": getattr(client, "prompt_tokens", 0) + getattr(client, "completion_tokens", 0),
            "api_calls": getattr(client, "calls", 0),
            "latency_s": round(time.perf_counter() - started, 3),
        }
    except Exception as exc:
        prompt_tokens = getattr(client, "prompt_tokens", 0)
        completion_tokens = getattr(client, "completion_tokens", 0)
        return {
            "framework": "ragas", "framework_version": version("ragas"),
            "strategy": "B", "verdict": None, "predicted_pass": None,
            "error": f"{type(exc).__name__}: {exc}"[:500],
            "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "api_calls": getattr(client, "calls", 0),
            "latency_s": round(time.perf_counter() - started, 3),
        }
