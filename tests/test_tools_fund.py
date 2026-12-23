"""filter_funds_sop 的单元测试：与手写标准 SQL 比对筛选结果集合。

不经过大模型。如果这里挂了，说明是工具函数写错了；
如果这里全对而 Agent 评测挂，说明是大模型参数传错了。

运行：uv run pytest tests/ -v
"""

import duckdb
import pytest

import tools_fund
from tools_fund import filter_funds_sop


def reference_filter(
    fund_type: str | None = None,
    max_drawdown: float | None = None,
    min_scale_yi: float | None = None,
    limit: int = 10,
) -> set[str]:
    """手写标准 SQL，独立实现，充当 ground truth。

    刻意用 f-string 拼条件（与 tools_fund 的参数化写法走不同代码路径），
    两边都查同一张冻结快照，比的就是「槽位填充逻辑」本身对不对。
    """
    conds = []
    if fund_type is not None:
        conds.append(f"fund_type = '{fund_type}'")
    if max_drawdown is not None:
        conds.append(f"max_drawdown_1y <= {max_drawdown}")
    if min_scale_yi is not None:
        conds.append(f"scale_yi >= {min_scale_yi}")
    where = " WHERE " + " AND ".join(conds) if conds else ""
    limit = max(1, min(int(limit), 100))
    con = duckdb.connect(tools_fund.DB_PATH, read_only=True)
    try:
        df = con.execute(
            f"SELECT code FROM fund_wide{where} ORDER BY scale_yi DESC, code ASC LIMIT {limit}"
        ).fetchdf()
    finally:
        con.close()
    return set(df["code"])


# (id, fund_type, max_drawdown, min_scale_yi, limit)
CASES = [
    # —— 单条件：基金类型 ×6 ——
    ("type_股票型", "股票型", None, None, 10),
    ("type_混合型", "混合型", None, None, 10),
    ("type_债券型", "债券型", None, None, 10),
    ("type_指数型", "指数型", None, None, 10),
    ("type_QDII", "QDII", None, None, 10),
    ("type_FOF", "FOF", None, None, 10),
    # —— 单条件：回撤阈值 ×4 ——
    ("dd_1pct", None, 0.01, None, 10),
    ("dd_5pct", None, 0.05, None, 10),
    ("dd_20pct", None, 0.2, None, 10),
    ("dd_100pct", None, 1.0, None, 10),  # 恒真条件，应返回全部
    # —— 单条件：规模阈值 ×4 ——
    ("scale_1yi", None, None, 1, 10),
    ("scale_5yi", None, None, 5, 10),
    ("scale_30yi", None, None, 30, 10),
    ("scale_10000yi", None, None, 10000, 10),  # 无人满足，应为空集
    # —— 组合条件 ×4 ——
    ("bond_dd5pct", "债券型", 0.05, None, 10),
    ("mix_dd20pct", "混合型", 0.2, None, 10),
    ("stock_scale3yi", "股票型", None, 3, 10),
    ("dd10pct_scale10yi", None, 0.1, 10, 10),
    # —— 全条件 ×1 ——
    ("mix_dd30_scale5", "混合型", 0.3, 5, 10),
    # —— 无条件 / limit 边界 ×3 ——
    ("all_default_limit", None, None, None, 10),
    ("all_limit3", None, None, None, 3),
    ("all_limit500_clamp", None, None, None, 500),  # 应被钳制到 100
]


@pytest.mark.parametrize("cid,fund_type,max_drawdown,min_scale_yi,limit", CASES)
def test_filter_matches_reference_sql(cid, fund_type, max_drawdown, min_scale_yi, limit):
    actual = filter_funds_sop(
        fund_type=fund_type,
        max_drawdown=max_drawdown,
        min_scale_yi=min_scale_yi,
        limit=limit,
    )
    expected = reference_filter(fund_type, max_drawdown, min_scale_yi, limit)

    actual_codes = {r["code"] for r in actual}
    assert actual_codes == expected, (
        f"{cid}: 工具结果 {sorted(actual_codes)} != 标准SQL {sorted(expected)}"
    )
    # 返回的行必须带全字段
    if actual:
        assert set(actual[0].keys()) == {
            "code", "name", "fund_type", "scale_yi", "max_drawdown_1y", "return_1y",
        }


def test_limit_clamped_to_100():
    """limit 超过 100 应被钳制（返回不超过 100 条且不报错）。"""
    rows = filter_funds_sop(limit=9999)
    assert len(rows) <= 100


def test_order_by_scale_desc():
    """结果必须按规模从大到小排（limit 截断依赖这个顺序，集合比对测不出来）。"""
    rows = filter_funds_sop()
    scales = [r["scale_yi"] for r in rows]
    assert scales == sorted(scales, reverse=True)


def test_empty_string_fund_type_means_no_filter():
    """模型可能传 fund_type=""（空串），应视为不限类型而不是筛出空集。"""
    assert {r["code"] for r in filter_funds_sop(fund_type="")} == \
           {r["code"] for r in filter_funds_sop()}


@pytest.mark.parametrize("junk", [[], 123, 5.5, ["  "], "  "])
def test_junk_fund_type_normalized(junk):
    """空 list / 非字符串 / 纯空白等协议垃圾都不得让查询崩溃或改变语义。"""
    assert {r["code"] for r in filter_funds_sop(fund_type=junk)} == \
           {r["code"] for r in filter_funds_sop()}


def test_list_fund_type_takes_first_element():
    """模型把 fund_type 包成 list（实测出现过），应取出第一个有效值。"""
    assert {r["code"] for r in filter_funds_sop(fund_type=["债券型"])} == \
           {r["code"] for r in filter_funds_sop(fund_type="债券型")}
