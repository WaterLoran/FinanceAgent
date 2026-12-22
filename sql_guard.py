"""sql_guard.py — Text-to-SQL 安全门禁：AST 白名单校验 + 强制 LIMIT。

设计原则（对应第 5 周「安全门禁」）：
- 主防线是 sqlglot 解析出的抽象语法树（AST），不是正则：正则挡不住变形写法
  （大小写、注释、换行、unicode），也容易把字符串字面量里的 'delete' 误伤。
- 任何修改类节点（Insert/Update/Delete/Drop/...）出现在树里就整体拒绝，
  根节点必须是纯查询（Select / Union / Values，含 WITH 包裹的查询）。
- 多语句直接拒绝（parse 出多于一条即拦截，防「查一下；DROP TABLE」）。
- 系统目录表（information_schema / duckdb_tables / sqlite_master 等）拒绝：
  「列出库里所有表」属于探测行为，业务查询用不到。
- 最外层没有 LIMIT 时强制补 LIMIT 100，防一次吐出全表撑爆模型上下文。

注意：门禁之外还有第二道防线——tools_sql.py 用 read_only=True 连接 DuckDB，
即使门禁被未知语法绕过，数据库层面也写不进去（纵深防御，别只靠一层）。
"""

import sqlglot
from sqlglot import exp

MAX_ROWS = 100  # 强制 LIMIT 的条数

# 修改类 / 探测类节点：出现任意一个即拒绝（AST 类名以 sqlglot 实际为准，
# 用 hasattr 兜底，升级 sqlglot 不会因为我们列错类名而静默放行）
_FORBIDDEN_NODE_NAMES = (
    "Insert", "Update", "Delete", "Drop", "Alter", "Create", "TruncateTable",
    "Merge", "AddConstraint", "DropPartition", "Set", "Attach", "Detach",
    "Copy", "Show", "Pragma", "Vacuum", "Analyze", "Grant", "Revoke",
    "Command",  # sqlglot 解析不了的裸语句会落到 Command，一律拒绝
)
FORBIDDEN_NODES: tuple = tuple(
    getattr(exp, n) for n in _FORBIDDEN_NODE_NAMES if hasattr(exp, n)
)

# 系统目录表：业务查询只允许碰业务表（fund_wide / snapshot_meta）
_FORBIDDEN_CATALOG_PARTS = {
    "information_schema", "pg_catalog", "pg_tables", "pg_views",
    "duckdb_tables", "duckdb_views", "duckdb_columns", "duckdb_databases",
    "duckdb_settings", "duckdb_functions", "duckdb_sequences",
    "duckdb_indexes", "duckdb_constraints", "duckdb_keywords",
    "duckdb_versions", "sqlite_master", "sqlite_schema", "sqlite_temp_master",
}


class SqlGuardReject(Exception):
    """SQL 被安全门禁拦截。message 面向模型可读（会原样回塞对话让它改）。"""


def _check_tree(parsed: exp.Expression) -> None:
    for node in parsed.walk():
        if isinstance(node, FORBIDDEN_NODES):
            raise SqlGuardReject(
                f"检测到禁止的操作节点 {type(node).__name__}，只允许只读 SELECT 查询")
        if isinstance(node, exp.Semicolon):
            raise SqlGuardReject("检测到多余的分号，只允许单条查询语句")
        if isinstance(node, exp.Table):
            parts = [p.name.lower() for p in node.parts]
            if any(p in _FORBIDDEN_CATALOG_PARTS for p in parts):
                raise SqlGuardReject(
                    f"不允许访问系统目录表 {'.'.join(parts)}，只能查询业务表")


def _ensure_limit(parsed: exp.Expression) -> exp.Expression:
    """最外层没有 LIMIT 就强制补一个，返回（可能修改过的）AST。"""
    if isinstance(parsed, (exp.Select, exp.Union)) and parsed.args.get("limit") is None:
        parsed.set("limit", exp.Limit(expression=exp.Literal.number(MAX_ROWS)))
    return parsed


def check_and_limit_sql(sql: str) -> str:
    """安全门禁主入口：校验通过则返回（可能被补了 LIMIT 的）SQL 字符串。

    拒绝时抛 SqlGuardReject；调用方负责捕获并转成模型可读的 error。
    """
    text = (sql or "").strip()
    if not text:
        raise SqlGuardReject("SQL 为空")
    # 多语句检测交给 parse：它能区分「分号在字符串字面量里」和「真多语句」
    try:
        statements = [s for s in sqlglot.parse(text, read="duckdb") if s is not None]
    except sqlglot.errors.ParseError as e:
        raise SqlGuardReject(f"SQL 语法错误，无法解析: {e.errors[0]['description']}") from e
    if len(statements) != 1:
        raise SqlGuardReject("只允许单条查询语句，不允许一次执行多条 SQL")

    parsed = statements[0]
    if not isinstance(parsed, (exp.Select, exp.Union, exp.Values)):
        raise SqlGuardReject(
            f"根节点必须是只读查询（SELECT），实际是 {type(parsed).__name__}")
    _check_tree(parsed)
    return _ensure_limit(parsed).sql(dialect="duckdb")


def has_outer_limit(sql: str) -> bool:
    """最外层语句是否自带 LIMIT（用于区分「门禁补的」还是「模型写的」）。"""
    try:
        parsed = sqlglot.parse_one(sql, read="duckdb")
    except Exception:
        return False
    return isinstance(parsed, (exp.Select, exp.Union)) and parsed.args.get("limit") is not None
