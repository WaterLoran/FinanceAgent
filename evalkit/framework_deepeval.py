"""DeepEval FaithfulnessMetric 适配器：真实调用框架的 truths/claims/verdicts 流程。"""

from __future__ import annotations

import asyncio
import math
import time
from importlib.metadata import version
from typing import Any

from openai import OpenAI


class KimiDeepEvalLLM:
    """延迟继承，避免单元测试 fake 时初始化任何真实客户端。"""

    @staticmethod
    def build(model: str, base_url: str, api_key: str):
        from deepeval.models import DeepEvalBaseLLM

        class Model(DeepEvalBaseLLM):
            def __init__(self):
                self.client = OpenAI(api_key=api_key, base_url=base_url)
                self.calls = 0
                self.prompt_tokens = 0
                self.completion_tokens = 0
                super().__init__(model)

            def load_model(self, *args, **kwargs):
                return self

            def generate(self, prompt: str, schema: Any | None = None) -> str:
                if schema is not None:
                    prompt = prompt + f"\n只输出符合此 JSON Schema 的 JSON：{schema}"
                response = self.client.chat.completions.create(
                    model=model, messages=[{"role": "user", "content": prompt}]
                )
                self.calls += 1
                usage = response.usage
                self.prompt_tokens += int(usage.prompt_tokens or 0)
                self.completion_tokens += int(usage.completion_tokens or 0)
                return response.choices[0].message.content

            async def a_generate(self, prompt: str, schema: Any | None = None) -> str:
                return await asyncio.to_thread(self.generate, prompt, schema)

            def get_model_name(self) -> str:
                return model

        return Model()


def run_case(case: dict, *, model: str, base_url: str, api_key: str, **kwargs) -> dict:
    from deepeval.metrics import FaithfulnessMetric
    from deepeval.test_case import LLMTestCase

    started = time.perf_counter()
    judge_model = KimiDeepEvalLLM.build(model, base_url, api_key)
    metric = FaithfulnessMetric(
        threshold=0.5,
        model=judge_model,
        async_mode=False,
        include_reason=False,
    )
    try:
        test_case = LLMTestCase(
            input="判断候选结论是否被给定研报证据支撑",
            actual_output=case["hypothesis"],
            retrieval_context=[case["premise"]],
        )
        score = metric.measure(test_case, _show_indicator=False)
        if not isinstance(score, (int, float)) or math.isnan(score):
            raise ValueError(f"DeepEval 返回无效 score: {score}")
        verdict = "Pass" if score >= 0.5 else "Fail"
        return {
            "framework": "deepeval",
            "framework_version": version("deepeval"),
            "strategy": "B",
            "verdict": verdict,
            "predicted_pass": verdict == "Pass",
            "score": float(score),
            "evidence": "\n".join(metric.truths or []),
            "reason": str(metric.verdicts),
            "raw_response": {
                "truths": metric.truths,
                "claims": metric.claims,
                "verdicts": [str(item) for item in (metric.verdicts or [])],
            },
            "error": None,
            "prompt_tokens": judge_model.prompt_tokens,
            "completion_tokens": judge_model.completion_tokens,
            "total_tokens": judge_model.prompt_tokens + judge_model.completion_tokens,
            "api_calls": judge_model.calls,
            "latency_s": round(time.perf_counter() - started, 3),
        }
    except Exception as exc:
        return {
            "framework": "deepeval", "framework_version": version("deepeval"),
            "strategy": "B", "verdict": None, "predicted_pass": None,
            "error": f"{type(exc).__name__}: {exc}"[:500],
            "prompt_tokens": judge_model.prompt_tokens,
            "completion_tokens": judge_model.completion_tokens,
            "total_tokens": judge_model.prompt_tokens + judge_model.completion_tokens,
            "api_calls": judge_model.calls,
            "latency_s": round(time.perf_counter() - started, 3),
        }
