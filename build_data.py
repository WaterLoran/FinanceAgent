"""build_data.py — 拉取公募基金数据，构建本地 DuckDB 宽表 fund_wide。

用法：
  uv run python build_data.py    # 默认 6 类 × 50 取样 -> data/funds.duckdb（约 277-300 只）

产物：唯一基金快照 data/funds.duckdb，表 fund_wide，字段：
  code               基金代码（字符串，如 '000001'）
  name               基金名称
  fund_type          基金类型（如 '债券型' / '混合型' / '股票型'）
  scale_yi           最新规模（亿元，数字）
  max_drawdown_1y    近一年最大回撤（正数小数，0.03 代表回撤 3%）
  return_1y          近一年收益率（小数，0.05 代表赚 5%）

净值口径：累计净值（取自 fund_open_fund_info_em 的「累计净值走势」）。
累计净值含分红再投资，比单位净值更适合算收益率与回撤。

这张表是冻结的数据快照：评测只查这张表，不在测试过程中重新联网拉数据。
重建会改变考卷分布，需重跑 eval_step1.py --check-data 与 eval_step2.py --check-data，
并用 eval_step1.py --update-baseline 重建基线指纹。
"""

import argparse
import time
from datetime import datetime
from pathlib import Path

import akshare as ak
import duckdb
import pandas as pd

DATA_DIR = Path("data")

# 每个类型取前 SAMPLE_SPAN 名里均匀分布的 funds_per_type 只，
# 避免取到的全是同类里收益最高的（回撤数值会挤在一起，没法做筛选测试）。
FUND_TYPES = ["股票型", "混合型", "债券型", "指数型", "QDII", "FOF"]
REQUEST_SLEEP = 0.5  # 秒，避免打爆接口


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="构建 fund_wide 冻结快照")
    p.add_argument("--per-type", type=int, default=50,
                   help="每个基金类型均匀取样几只，默认 50（6 类 × 50 约 277-300 只）")
    p.add_argument("--sample-span", type=int, default=500,
                   help="均匀取样的头部排名跨度，默认 500")
    p.add_argument("--output", default=str(DATA_DIR / "funds.duckdb"),
                   help="输出 DuckDB 文件路径，默认 data/funds.duckdb（冻结考卷，慎覆盖）")
    p.add_argument("--sleep", type=float, default=REQUEST_SLEEP,
                   help="相邻基金请求间隔秒数，默认 0.5")
    return p.parse_args()


def pick_funds(fund_type: str, per_type: int, sample_span: int) -> list[tuple[str, str]]:
    """从某类型的排行列表里均匀挑出 per_type 只 (代码, 名称)。"""
    df = ak.fund_open_fund_rank_em(symbol=fund_type)
    head = df.head(sample_span)
    step = max(len(head) // per_type, 1)
    picked = head.iloc[::step].head(per_type)
    return list(zip(picked["基金代码"], picked["基金简称"]))


def fetch_nav(code: str) -> pd.DataFrame:
    """拉取单只基金的累计净值走势（净值日期 / 累计净值）。"""
    nav = ak.fund_open_fund_info_em(symbol=code, indicator="累计净值走势")
    nav["净值日期"] = pd.to_datetime(nav["净值日期"])
    nav = nav.dropna(subset=["累计净值"]).sort_values("净值日期")
    window = nav[nav["净值日期"] >= nav["净值日期"].max() - pd.Timedelta(days=365)]
    if len(window) < 2:
        raise ValueError("近一年净值数据不足")
    return window


def compute_metrics(nav: pd.DataFrame) -> tuple[float, float]:
    """由累计净值序列算（近一年收益率, 近一年最大回撤）。回撤为正数小数。"""
    values = nav["累计净值"].astype(float).reset_index(drop=True)
    total_return = values.iloc[-1] / values.iloc[0] - 1
    running_max = values.cummax()
    drawdowns = 1 - values / running_max
    max_drawdown = float(drawdowns.max())
    return float(total_return), max_drawdown


def fetch_scale_yi(code: str) -> float:
    """从雪球接口取最新规模，解析成亿元数字（'29.19亿' -> 29.19）。"""
    info = ak.fund_individual_basic_info_xq(symbol=code)
    row = info[info["item"] == "最新规模"]
    if row.empty:
        raise ValueError("未找到最新规模")
    text = str(row["value"].iloc[0]).strip()
    if text.endswith("亿"):
        return float(text[:-1])
    if text.endswith("万"):
        return float(text[:-1]) / 1e4
    return float(text) / 1e8  # 纯数字按元处理


def main() -> None:
    args = parse_args()
    db_path = Path(args.output)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    nav_dates = []
    for fund_type in FUND_TYPES:
        funds = pick_funds(fund_type, args.per_type, args.sample_span)
        print(f"[{fund_type}] 取样 {len(funds)} 只")
        for code, name in funds:
            try:
                nav = fetch_nav(code)
                nav_dates.append(nav["净值日期"].max().strftime("%Y-%m-%d"))
                return_1y, max_drawdown = compute_metrics(nav)
                scale_yi = fetch_scale_yi(code)
            except Exception as e:  # 接口抽风就跳过这只，不中断整批
                print(f"  跳过 {code}: {e}")
                continue
            rows.append({
                "code": code,
                "name": name,
                "fund_type": fund_type,
                "scale_yi": round(scale_yi, 2),
                "max_drawdown_1y": round(max_drawdown, 4),
                "return_1y": round(return_1y, 4),
            })
            print(f"  {code} {name} 规模{scale_yi:.1f}亿 回撤{max_drawdown:.2%} 收益{return_1y:.2%}")
            time.sleep(args.sleep)

    df = pd.DataFrame(rows)
    con = duckdb.connect(db_path)
    con.execute("CREATE OR REPLACE TABLE fund_wide AS SELECT * FROM df")

    # 记录快照元信息，方便事后确认数据口径（尤其 fund_wide 本身不带日期字段）
    nav_end = max(nav_dates)
    con.execute("""CREATE OR REPLACE TABLE snapshot_meta (
        built_at VARCHAR, nav_end_date VARCHAR, fund_count BIGINT,
        metric_window VARCHAR, nav_caliber VARCHAR, scale_as_of VARCHAR, source VARCHAR
    )""")
    con.execute("INSERT INTO snapshot_meta VALUES (?, ?, ?, ?, ?, ?, ?)", [
        datetime.now().isoformat(timespec="seconds"),
        nav_end,
        len(df),
        "近一年（nav_end_date 往前 365 天）",
        "累计净值（含分红再投资）",
        "构建当日接口返回的最新规模，无单独截止日期",
        "akshare: fund_open_fund_rank_em / fund_open_fund_info_em / fund_individual_basic_info_xq",
    ])
    con.close()
    print(f"\n共 {len(df)} 只基金 -> {db_path} 表 fund_wide（净值截至 {nav_end}）")


if __name__ == "__main__":
    main()
