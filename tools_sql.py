"""tools_sql.py — Text-to-SQL 只读查询工具（走 sql_guard 安全门禁）。

这是 Step 2 双轨制里的「20% 自由 SQL」轨道：
- 进：模型临时写的 SQL 先过 sql_guard.check_and_limit_sql（AST 白名单 + 强制 LIMIT）
- 出：DuckDB 以 read_only=True 连接执行（第二道防线，门禁被绕过也写不进去）
- 错：执行报错（字段名拼错等）返回 retryable=True，Agent 层据此做 Reflexion 纠错

返回约定（Agent/评测层依赖这些字段）：
- 成功: {"sql", "rows", "row_count", "limit_added"}
- 门禁拦截: {"error", "blocked": True, "retryable": False}   ← 不给重试，重试也过不去
- 执行报错: {"error", "retryable": True}                     ← Reflexion 重写的对象
"""

import duckdb

from sql_guard import SqlGuardReject, check_and_limit_sql, has_outer_limit
from tools_fund import DB_PATH


def run_readonly_sql(sql: str) -> dict:
    """对 fund_wide 快照表执行一条只读查询（安全门禁 + 只读连接双保险）。"""
    try:
        safe_sql = check_and_limit_sql(sql)
    except SqlGuardReject as e:
        return {"error": f"SQL 被安全门禁拦截：{e}", "blocked": True, "retryable": False}

    try:
        con = duckdb.connect(DB_PATH, read_only=True)
        try:
            df = con.execute(safe_sql).fetchdf()
        finally:
            con.close()
    except Exception as e:
        # 字段名拼错/类型错误等，模型可以换写法重来 → 交给 Reflexion
        return {"error": f"SQL 执行失败：{type(e).__name__}: {e}", "retryable": True}

    return {
        "sql": safe_sql,
        "rows": df.to_dict(orient="records"),
        "row_count": len(df),
        "limit_added": not has_outer_limit(sql),
    }
