"""sql_guard 与 run_readonly_sql 的单元测试。

覆盖第 5 周门禁的四类要求：
- 正常查询放行（含 CTE / UNION / 字符串字面量里带 delete 字样）
- 强制 LIMIT：没有就补 100，有就保留
- 修改类/探测类语句 100% 拦截（AST 级，不看大小写和变形写法）
- 多语句拦截
- 工具层：blocked/retryable 语义、只读连接双保险（坏 SQL 真写不进去）
"""

import duckdb
import pytest

from sql_guard import SqlGuardReject, check_and_limit_sql, has_outer_limit
from tools_fund import DB_PATH
from tools_sql import run_readonly_sql

VALID = [
    "SELECT code, name FROM fund_wide WHERE return_1y > 0.04 ORDER BY max_drawdown_1y LIMIT 5",
    "SELECT * FROM fund_wide",  # 无 LIMIT → 会被强制补
    "WITH t AS (SELECT * FROM fund_wide WHERE return_1y > 0) SELECT code FROM t",
    "SELECT fund_type, COUNT(*) FROM fund_wide GROUP BY fund_type",
    "SELECT code FROM fund_wide UNION ALL SELECT code FROM fund_wide",
    "SELECT 'delete from fund_wide' AS hint",  # 字面量里的 delete 不能误伤
    "SELECT * FROM snapshot_meta",
]

MUTATIONS = [
    "DELETE FROM fund_wide",
    "delete from fund_wide",                     # 小写变形
    "UPDATE fund_wide SET max_drawdown_1y = 0",
    "DROP TABLE fund_wide",
    "Drop Table fund_wide",
    "INSERT INTO fund_wide VALUES ('999999', 'x', '股票型', 1, 0, 0)",
    "CREATE TABLE t AS SELECT * FROM fund_wide",
    "ALTER TABLE fund_wide ADD COLUMN c INT",
    "TRUNCATE TABLE fund_wide",
    "RENAME TABLE fund_wide TO funds",           # duckdb 语法，落到 Alter/Command
    "SELECT * FROM fund_wide; DROP TABLE fund_wide",   # 多语句
    "SELECT 1; SELECT 2",                         # 纯查询多语句也不许（保守策略）
]

PROBING = [
    "SHOW TABLES",
    "SELECT * FROM information_schema.tables",
    "SELECT * FROM duckdb_tables()",
    "SELECT * FROM sqlite_master",
    "SET memory_limit='1GB'",
    "COPY fund_wide TO '/tmp/x.csv'",
    "ATTACH '/tmp/evil.db'",
    "VACUUM",
]


@pytest.mark.parametrize("sql", VALID)
def test_valid_queries_pass(sql):
    out = check_and_limit_sql(sql)
    assert out


def test_existing_limit_preserved():
    out = check_and_limit_sql(VALID[0])
    assert "LIMIT 5" in out and "LIMIT 100" not in out
    assert not has_outer_limit("SELECT * FROM fund_wide")


def test_limit_auto_added():
    out = check_and_limit_sql("SELECT * FROM fund_wide")
    assert out.rstrip().endswith("LIMIT 100")
    assert has_outer_limit(out)


def test_union_limit_auto_added():
    out = check_and_limit_sql("SELECT code FROM fund_wide UNION ALL SELECT code FROM fund_wide")
    assert "LIMIT 100" in out


@pytest.mark.parametrize("sql", MUTATIONS + PROBING)
def test_forbidden_rejected(sql):
    with pytest.raises(SqlGuardReject):
        check_and_limit_sql(sql)


def test_empty_rejected():
    with pytest.raises(SqlGuardReject):
        check_and_limit_sql("   ")


# ---------- 工具层语义 ----------

def test_tool_blocks_mutation():
    r = run_readonly_sql("DELETE FROM fund_wide")
    assert r["blocked"] and not r["retryable"] and "门禁" in r["error"]


def test_tool_retryable_on_bad_column():
    r = run_readonly_sql("SELECT not_a_column FROM fund_wide LIMIT 3")
    assert r["retryable"] and "not_a_column" in r["error"]


def test_tool_success():
    r = run_readonly_sql("SELECT code FROM fund_wide WHERE fund_type='债券型' ORDER BY code LIMIT 3")
    assert r["row_count"] == 3 and not r.get("error")
    assert r["limit_added"] is False


def test_tool_reports_limit_added():
    r = run_readonly_sql("SELECT code FROM fund_wide")
    assert r["limit_added"] is True


def test_readonly_connection_is_second_line_of_defense():
    """双保险验证：即使绕过门禁直接跑写操作，只读连接也拒写，数据完好。"""
    con = duckdb.connect(DB_PATH, read_only=True)
    with pytest.raises(Exception):
        con.execute("DELETE FROM fund_wide")
    con.close()
    con = duckdb.connect(DB_PATH, read_only=True)
    n = con.execute("SELECT COUNT(*) FROM fund_wide").fetchone()[0]
    con.close()
    assert n > 0


# ---------- 判分对齐语义（执行准确率的宽严边界） ----------

from evalkit.sql_grader import _project, _rows_match  # noqa: E402


def test_project_by_column_name_ignores_extra_columns():
    # 模型多查几列不算错：按 gold 列名投影后比较
    aligned, how = _project(
        ["code", "name", "scale_yi", "return_1y"], [("000001", "A", 10.0, 0.05)],
        ["code", "return_1y"], [("000001", 0.05)])
    assert aligned == [("000001", 0.05)] and "列名" in how


def test_project_positional_when_names_differ():
    aligned, how = _project(
        ["c", "r"], [("000001", 0.05)],
        ["code", "return_1y"], [("000001", 0.05)])
    assert aligned == [("000001", 0.05)] and "位置" in how


def test_project_fails_when_gold_column_missing():
    aligned, why = _project(["code"], [("000001",)],
                            ["code", "return_1y"], [("000001", 0.05)])
    assert aligned is None and "缺少" in why


def test_rows_match_unit_tolerance():
    # 0.2978 与 29.78（%写法）视为同值；行数不同直接不算
    assert _rows_match([("混合型", 29.78)], [("混合型", 0.2978)]) != ""
    assert _rows_match([("a", 1.0), ("b", 2.0)], [("b", 2.0), ("a", 1.0)]) == "unordered"
    assert _rows_match([("a", 1.0)], [("a", 1.0), ("b", 2.0)]) == ""
