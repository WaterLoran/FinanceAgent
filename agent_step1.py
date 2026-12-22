"""agent_step1.py — Function Calling 四步循环的交互式基金查询 Agent。

四步：
  ① 把 3 个工具的 JSON Schema（由 pydantic 模型生成）通过 tools 参数传给模型
  ② 模型不执行代码，只返回 tool_calls（调哪个函数 + 参数 JSON）
  ③ 本脚本真正执行对应的 Python 函数
  ④ 把执行结果作为 role="tool" 消息塞回对话，让模型总结成人话

运行：uv run python agent_step1.py
"""

import json
import os

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field

import tools_fund

load_dotenv()

MODEL = "k2.8preview"
MAX_TOOL_ROUNDS = 5  # 一轮对话里最多连续处理 5 次工具调用，防死循环

SYSTEM_PROMPT = """你是一名公募基金查询助手，数据来自一张冻结的快照宽表 fund_wide。

你可以调用 3 个工具：
- get_fund_by_code: 按 6 位基金代码查单只基金的全部指标。
- filter_funds_sop: 按条件筛选基金，支持 fund_type（基金类型）、
  max_drawdown（可接受的最大回撤，正数小数，0.05 代表 5%）、
  min_scale_yi（最低规模，单位亿元，10 代表 10 亿）三个条件槽位。
- compare_funds: 对比多只基金的全部指标。

单位与口径（必须严格遵守）：
- 规模单位是亿元；回撤和收益率是小数（5% 写作 0.05，不要写成 5）。
- 「回撤小于 5%」应传 max_drawdown=0.05；「规模大于 10 亿」应传 min_scale_yi=10。

重要规则：
- 用户的需求模糊、缺少必要条件时（比如只说「推荐点稳健的基金」却没说
  能接受多大回撤），必须先向用户追问具体数值，禁止猜一个参数直接调工具。
- 拿到工具结果后，用中文把关键指标总结给用户，金额、百分比换算成人话。"""


# ---- ① 工具参数的 pydantic 模型：类型校验 + 转 JSON Schema 给模型看 ----

class GetFundByCodeParams(BaseModel):
    code: str = Field(description="基金代码，6 位字符串，如 '000001'")


class FilterFundsSopParams(BaseModel):
    fund_type: str | None = Field(
        default=None, description="基金类型，如 '债券型'/'混合型'/'股票型'；不填表示不限类型")
    max_drawdown: float | None = Field(
        default=None,
        description="可接受的最大回撤，正数小数（0.05 代表回撤不超过 5%）；不填表示不限回撤")
    min_scale_yi: float | None = Field(
        default=None, description="最低规模，单位亿元（10 代表规模 10 亿以上）；不填表示不限规模")
    limit: int = Field(default=10, description="最多返回几条，默认 10")


class CompareFundsParams(BaseModel):
    codes: list[str] = Field(description="要对比的基金代码列表，如 ['000001', '110022']")


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_fund_by_code",
            "description": "按基金代码查询单只基金的全部指标（类型、规模、近一年回撤、近一年收益）。",
            "parameters": GetFundByCodeParams.model_json_schema(),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "filter_funds_sop",
            "description": "按条件筛选基金：可指定基金类型、最大回撤上限、最低规模。"
                           "这是固定 SQL 模板的槽位填充，适合「找回撤小于 X% 的债券基金」"
                           "「规模 10 亿以上的基金」这类筛选需求。",
            "parameters": FilterFundsSopParams.model_json_schema(),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compare_funds",
            "description": "对比多只基金的全部指标，按传入代码顺序返回，适合「这几只基金哪个更稳」。",
            "parameters": CompareFundsParams.model_json_schema(),
        },
    },
]

TOOL_FUNCTIONS = {
    "get_fund_by_code": tools_fund.get_fund_by_code,
    "filter_funds_sop": tools_fund.filter_funds_sop,
    "compare_funds": tools_fund.compare_funds,
}

client = OpenAI(api_key=os.environ["KIMI_API_KEY"], base_url="https://api.kimi.com/coding/v1")


def run_one_turn(messages: list[dict], user_text: str) -> None:
    """处理一轮用户输入：可能包含多轮 模型发起工具调用 → 执行 → 回塞结果。"""
    messages.append({"role": "user", "content": user_text})
    for _ in range(MAX_TOOL_ROUNDS):
        resp = client.chat.completions.create(
            model=MODEL, messages=messages, tools=TOOLS
        )
        msg = resp.choices[0].message
        messages.append(msg.model_dump(exclude_none=True))

        # 模型没发起工具调用 → 这就是最终回答（可能是追问，也可能是总结）
        if not msg.tool_calls:
            print(f"\n🤖 {msg.content}\n")
            return

        # ② 模型返回 tool_calls；③ 我们真正执行函数
        for call in msg.tool_calls:
            func = TOOL_FUNCTIONS[call.function.name]
            args = json.loads(call.function.arguments)
            print(f"  🔧 调用工具 {call.function.name}({json.dumps(args, ensure_ascii=False)})")
            result = func(**args)
            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": json.dumps(result, ensure_ascii=False),
            })
    messages.append({"role": "user", "content": "请根据工具结果直接给出总结。"})
    resp = client.chat.completions.create(model=MODEL, messages=messages)
    print(f"\n🤖 {resp.choices[0].message.content}\n")


def main() -> None:
    messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
    print("基金查询 Agent（输入 q 退出）。例：帮我找回撤小于 5% 的债券基金")
    while True:
        try:
            user_text = input("你: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            break
        if user_text.lower() in {"q", "quit", "exit"}:
            break
        if not user_text:
            continue
        run_one_turn(messages, user_text)


if __name__ == "__main__":
    main()
