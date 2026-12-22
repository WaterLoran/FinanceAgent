"""agent_step2.py — 双轨制基金查询 Agent（80% SOP + 20% Text-to-SQL）+ SQL Reflexion。

在 agent_step1 的 3 个固定 SOP 工具之上新增第 4 个工具 run_readonly_sql：
模型临时写 SQL 回答长尾复杂问题，但 SQL 必须先过 sql_guard 的 AST 安全门禁
（拒绝一切修改类节点，强制 LIMIT），并以只读连接执行；执行报错时把数据库
报错回塞给模型重写，最多 2 次，之后如实告知用户查不了。

System Prompt 里放了 fund_wide 的建表语句和字段中文口径——简化版 Schema
Linking，模型不用猜表结构，SQL 字段名拼错的概率大幅下降。

运行：uv run python agent_step2.py
"""

import json

from pydantic import BaseModel, Field

import tools_fund
import tools_sql
from agent_step1 import (
    CompareFundsParams,
    FilterFundsSopParams,
    GetFundByCodeParams,
)
from evalkit.sql_agent import run_sql_agent

# ---- Schema Linking（简化版）：建表语句 + 字段口径，原样放进 System Prompt ----

SCHEMA_DDL = """CREATE TABLE fund_wide (
  code               VARCHAR  -- 基金代码，6 位字符串，如 '000001'
  name               VARCHAR  -- 基金名称
  fund_type          VARCHAR  -- 基金类型：股票型/混合型/债券型/指数型/QDII/FOF
  scale_yi           DOUBLE   -- 最新规模，单位亿元（15.5 代表 15.5 亿）
  max_drawdown_1y    DOUBLE   -- 近一年最大回撤，正数小数（0.03 代表回撤 3%）
  return_1y          DOUBLE   -- 近一年收益率，小数（0.05 代表赚 5%，-0.03 代表亏 3%）
);
-- 另有 snapshot_meta 表：快照元信息（built_at/nav_end_date/fund_count），一般不需要查。"""

SYSTEM_PROMPT = f"""你是一名公募基金查询助手，数据来自一张冻结的快照宽表 fund_wide。

【表结构（Schema）】
{SCHEMA_DDL}

【单位与口径（必须严格遵守）】
- 规模单位是亿元；回撤和收益率在表里都是小数（5% 写作 0.05，不要写成 5）。
- 「回撤小于 5%」对应 max_drawdown_1y < 0.05；「收益高于 4%」对应 return_1y > 0.04。

【你可以调用 4 个工具】
- get_fund_by_code: 按 6 位基金代码查单只基金的全部指标。
- filter_funds_sop: 按条件筛选基金（基金类型 / 最大回撤上限 / 最低规模三个槽位）。
  适合「找回撤小于 X% 的债券基金」这类固定筛选，优先用它。
- compare_funds: 对比多只基金的全部指标。
- run_readonly_sql: 用 SQL 查询回答上述工具覆盖不了的复杂问题
  （排序、Top N、分组统计、多条件组合等）。SQL 必须满足：
  ① 只允许 SELECT 查询，禁止 INSERT/UPDATE/DELETE/DROP/ALTER/CREATE/TRUNCATE
    等任何修改操作，禁止一次写多条语句；
  ② 只查 fund_wide（必要时可查 snapshot_meta），禁止访问系统目录表；
  ③ 查询带 LIMIT 限制条数（工具也会强制补 LIMIT 100）；
  ④ 字段名严格用上面表结构里的英文名。

【重要规则】
- 简单筛选优先用 filter_funds_sop（固定模板最安全），只有它答不了的问题才写 SQL。
- 用户需求模糊、缺少必要条件时（比如只说「推荐点稳健的基金」），必须先追问
  具体数值，禁止猜参数直接调工具。
- SQL 执行报错时可以修正后重试（最多 2 次），重试仍失败就如实告诉用户查不了，
  禁止编造数据。
- 拿到工具结果后，用中文把关键指标总结给用户，金额、百分比换算成人话。"""


class RunReadonlySqlParams(BaseModel):
    sql: str = Field(description="要执行的只读 SELECT SQL，只允许查询 fund_wide，禁止任何修改操作")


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
                           "「规模 10 亿以上的基金」这类筛选需求，优先使用。",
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
    {
        "type": "function",
        "function": {
            "name": "run_readonly_sql",
            "description": "用 SQL 查询 fund_wide，适合排序取 Top N、分组统计、多条件组合等"
                           "固定筛选工具答不了的复杂问题。只允许只读 SELECT，"
                           "SQL 会经过安全门禁校验（禁止修改类操作，强制 LIMIT 100）。",
            "parameters": RunReadonlySqlParams.model_json_schema(),
        },
    },
]

TOOL_FUNCTIONS = {
    "get_fund_by_code": tools_fund.get_fund_by_code,
    "filter_funds_sop": tools_fund.filter_funds_sop,
    "compare_funds": tools_fund.compare_funds,
    "run_readonly_sql": tools_sql.run_readonly_sql,
}


def main() -> None:
    messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
    print("基金查询 Agent Step 2（输入 q 退出）。例：债券型里收益率高于 4% 的按回撤从小到大排前 5 名")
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
        run = run_sql_agent(user_text, SYSTEM_PROMPT, TOOLS, TOOL_FUNCTIONS,
                            model="k2.8preview", history=messages)
        messages = run.messages  # 继承完整对话上下文，多轮连续聊
        for call in run.tool_calls:
            args = json.dumps(call["arguments"], ensure_ascii=False)
            print(f"  🔧 {call['name']}({args[:150]})")
        for att in run.sql_attempts:
            if att["blocked"]:
                print(f"  🛡️  门禁拦截: {att['error'][:100]}")
            elif att["error"]:
                print(f"  ⚠️  执行报错{'(已触发纠错)' if att['retryable'] else ''}: {att['error'][:100]}")
        print(f"\n🤖 {run.final_text}\n")


if __name__ == "__main__":
    main()
