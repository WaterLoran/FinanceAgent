"""tools_fund.py — 基金查询工具层（SOP 槽位填充）。

所有查询只读唯一冻结快照 data/funds.duckdb 的 fund_wide 宽表，不联网。
本文件是全项目 DB_PATH 的唯一出处（tools_sql / sql_grader / evalkit.agent 共用）。
这是 Step 1 的核心设计：大模型不自己写 SQL，只把自然语言条件翻译成
函数参数（槽位），由这里固定的 SQL 模板执行——口径统一、模板固定、不会乱关联表。

口径提醒（与 snapshot_meta 一致）：
- scale_yi        最新规模，单位亿元（15.5 代表 15.5 亿）
- max_drawdown_1y 近一年最大回撤，正数小数（0.03 代表回撤 3%）
- return_1y       近一年收益率，小数（0.05 代表赚 5%）
- 净值口径为累计净值（含分红再投资）
"""

import duckdb

DB_PATH = "data/funds.duckdb"

_COLS = "code, name, fund_type, scale_yi, max_drawdown_1y, return_1y"


def _query(sql: str, params: list | None = None) -> list[dict]:
    """执行只读查询，返回 list[dict]。"""
    con = duckdb.connect(DB_PATH, read_only=True)
    try:
        df = con.execute(sql, params or []).fetchdf()
    finally:
        con.close()
    return df.to_dict(orient="records")


def get_fund_by_code(code: str) -> dict:
    """按基金代码查询单只基金的全部指标。

    参数:
        code: 基金代码，6 位字符串（如 '000001'）。

    返回:
        包含 code/name/fund_type/scale_yi/max_drawdown_1y/return_1y 的 dict；
        查不到时返回 {'error': '未找到代码为 xxx 的基金'}。
    """
    rows = _query(f"SELECT {_COLS} FROM fund_wide WHERE code = ?", [code.strip()])
    if not rows:
        return {"error": f"未找到代码为 {code} 的基金"}
    return rows[0]


def filter_funds_sop(
    fund_type: str | None = None,
    max_drawdown: float | None = None,
    min_scale_yi: float | None = None,
    limit: int = 10,
) -> list[dict]:
    """按条件筛选基金（SOP 槽位填充：模型只填参数，不写 SQL）。

    固定 SQL 模板，条件槽位如下（都是可选的，不填就不加该条件）:
        fund_type      基金类型，如 '债券型' / '混合型' / '股票型'（精确匹配）
        max_drawdown   可接受的最大回撤，正数小数（0.05 代表回撤不超过 5%，
                       对应 SQL 条件 max_drawdown_1y <= 0.05）
        min_scale_yi   最低规模，单位亿元（10 代表规模 >= 10 亿，
                       对应 SQL 条件 scale_yi >= 10）
        limit          最多返回几条，默认 10，最大 100；按规模从大到小返回

    返回:
        符合条件的基金 list[dict]，每条含全部指标。
    """
    conditions = []
    params = []
    # 小模型会吐协议垃圾（实测过 list、空串、null），统一归一化成干净的 str 或 None，
    # 不能让它把查询弄崩或把结果悄悄筛空
    if isinstance(fund_type, list):
        fund_type = fund_type[0] if fund_type else None
    if not isinstance(fund_type, str) or not fund_type.strip():
        fund_type = None  # 空串/None/非字符串都视为不限类型：模型会吐协议垃圾
    if fund_type:
        conditions.append("fund_type = ?")
        params.append(fund_type.strip())
    if max_drawdown is not None:
        conditions.append("max_drawdown_1y <= ?")
        params.append(max_drawdown)
    if min_scale_yi is not None:
        conditions.append("scale_yi >= ?")
        params.append(min_scale_yi)

    limit = max(1, min(int(limit), 100))
    where = "WHERE " + " AND ".join(conditions) if conditions else ""
    sql = (
        f"SELECT {_COLS} FROM fund_wide {where} "
        f"ORDER BY scale_yi DESC, code ASC LIMIT ?"
    )
    params.append(limit)
    return _query(sql, params)


def compare_funds(codes: list[str]) -> list[dict]:
    """对比多只基金的全部指标（按传入的代码顺序返回）。

    参数:
        codes: 基金代码列表，如 ['000001', '110022']。

    返回:
        list[dict]，顺序与 codes 一致；查不到的代码会被跳过。
    """
    if not codes:
        return []
    clean = [c.strip() for c in codes]
    placeholders = ", ".join(["?"] * len(clean))
    rows = _query(f"SELECT {_COLS} FROM fund_wide WHERE code IN ({placeholders})", clean)
    by_code = {r["code"]: r for r in rows}
    return [by_code[c] for c in clean if c in by_code]
