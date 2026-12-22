"""判分器：输入只有 (expected, model_output)，不关心输出是怎么产生的。

新判分方式 = 新增一个 Grader 子类，入口换一行即可。
"""

import re

from evalkit.llm import ask_llm


class Grader:
    name = "base"

    def grade(self, expected: str, model_output: str) -> bool:
        raise NotImplementedError


class ExactMatch(Grader):
    """严格相等；normalize=True 时忽略首尾空白和结尾标点。"""

    name = "exact_match"

    def __init__(self, normalize: bool = False):
        self.normalize = normalize

    def grade(self, expected: str, model_output: str) -> bool:
        output = model_output.strip()
        if self.normalize:
            output = output.rstrip("。！!？?；;，,")
        return output == expected.strip()


class RegexGrader(Grader):
    """正则匹配，适合答案格式不稳定的场景。"""

    name = "regex"

    def __init__(self, pattern: str):
        self.pattern = re.compile(pattern)

    def grade(self, expected: str, model_output: str) -> bool:
        return bool(self.pattern.search(model_output))


class LLMJudge(Grader):
    """主观题用另一个模型当裁判（LLM-as-Judge）。"""

    name = "llm_judge"

    JUDGE_PROMPT = (
        "你是严格的评分员。请判断下面的模型回答是否与参考答案一致。"
        "只输出『对』或『错』两个字。\n\n参考答案：{expected}\n模型回答：{output}"
    )

    def __init__(self, model: str = "k2.8preview"):
        self.model = model

    def grade(self, expected: str, model_output: str) -> bool:
        prompt = self.JUDGE_PROMPT.format(expected=expected, output=model_output)
        answer, _ = ask_llm(prompt, model=self.model)
        return answer.strip().rstrip("。！!？?") == "对"
