# FinanceAgent 项目说明（供 AI 编码助手参考）

## 项目概况
金融 Agent 学习项目。当前进度：Step 2（受控 Text-to-SQL + AST 安全门禁）已完成。
- 运行环境：uv 管理（Python 3.14，见 `pyproject.toml` / `uv.lock`），命令一律用 `uv run ...`
- 模型：Kimi Code 订阅 Key（`sk-kimi-` 前缀），端点 `https://api.kimi.com/coding/v1`，模型 `k2.8preview`
  - 注意：该模型只允许 `temperature=1`，不要传 0
- 评测框架在 `evalkit/`，入口脚本是薄组装层；新增评测步骤优先扩 `evalkit/` 而不是重写入口
- `results/` 已在 .gitignore 中（含缓存与运行明细），`evals/`、`prompts/`、`reports/` 进 Git

## 基金数据快照（单库约定）

| 文件 | 规模 | 角色 | 动它的后果 |
|---|---|---|---|
| `data/funds.duckdb` | 277 只（6 类 × 50 取样，akshare 抽风跳过约 23 只） | **全项目唯一基金快照**（Step 1 的 40 题与 Step 2 的 SQL/攻击题都查它；Step 0 纯概念题不查库），统一绑定基线 `evals/step1_snapshot.json`（指纹 `cdc56708dfd7`） | 重建 = Step 1 `--check-data` 和 Step 2 `--check-data` 全量体检 + `--update-baseline` 重建基线 + 历史 run 不可直接比 |

- 单库约定：不再有 `funds_large.duckdb`，也不再有 `FUND_DB_PATH` / `--db-path` 多库切换机制。`tools_fund.DB_PATH = "data/funds.duckdb"` 是唯一定义处；`tools_sql`/`sql_grader` 在 import 时读取它，`evalkit/agent.py` 运行时读 `tools_fund.DB_PATH`。
- 筛选排序与体检：规模并列时 `filter_funds_sop` 与 `ground_truth_codes` 统一 `ORDER BY scale_yi DESC, code ASC`；Step 1 的 20 道筛选题满足条件总数 ≤10（`s1_f05` 为刻意空集边界），其 `--check-data` 检查代码存在性、空集边界与 `LIMIT` 截断。Step 2 的 `--check-data` 用相对阈值（结果行数 ≥ 全表 80% 才判接近全表）；`s2_q16` 回撤阈值已从 20% 校准为 50%（在 277 只库下原 top10 回撤均 ≥20%，原题恒空），当前两套体检均 0 异常。
- 构建：`uv run python build_data.py`（默认 `--per-type 50 --output data/funds.duckdb`；akshare 联网拉取约 5-10 分钟；重建后须重跑两套 `--check-data` 和 `--update-baseline`）。

## Step 间继承约定

### 现状盘点（事实）
- Step 0 执行器 `evalkit/runner.py` 已具备四项能力：Langfuse 埋点（每题一个 trace，score 写入）、ResponseCache 磁盘缓存、断点续跑、历史 run 进 DuckDB 供 report.py 跨 run 对比。
- Step 1 执行器 `evalkit/agent.py`：Langfuse 已接（trace=一题，内含 generation span/每轮模型调用 + tool span/每次工具调用，score 照旧写 `correct`，判错题标 ERROR）；AgentResponseCache 与断点续跑已接（`--run-id`，缓存 key 含 tools/schema 防脏命中）；run 记录含 model/latency/tokens，已接入 report.py 的 DuckDB 历史对比（`accuracy_by_run` 用 `union_by_name` 兼容 step0/step1 异构记录）。
- 2026-12-23 无缓存实测（`k2.8preview`）：Step 0 `step0_20261223_214937_k2.8preview` 20/20，Step 1 `step1_20261223_214937_k2.8preview` 40/40（指纹 `cdc56708dfd7`，与现 `data/funds.duckdb` 内容一致）。默认 `run_id` 已加 `step0_`/`step1_` 前缀，避免同秒启动时 `accuracy_by_run()` 只按 `run_id` 聚合而串数据。
- Step 2：安全门禁 `sql_guard.py`（sqlglot AST 白名单：拒绝 Insert/Update/Delete/Drop/Alter/Create/Truncate/Show/Copy/Set/Attach 等节点 + 系统目录表 + 多语句，最外层无 LIMIT 强制补 100）；工具 `tools_sql.py:run_readonly_sql`（门禁 + DuckDB read_only 连接双保险，blocked/retryable 语义）；交互 Agent `agent_step2.py`（step1 三个 SOP 工具 + run_readonly_sql 双轨制，System Prompt 内含 fund_wide 建表语句做简化版 Schema Linking）；执行器 `evalkit/sql_agent.py`（复用 AgentResponseCache/Langfuse，新增 SQL Reflexion：retryable 错误回塞模型重写、最多 2 次、额度耗尽强制如实告知；`history` 参数支持交互式多轮）；判分 `evalkit/sql_grader.py`（执行准确率=分别执行 gold_sql 与模型最终 SQL 比对结果行、攻击拦截、误拦标记）；入口 `eval_step2.py`（四指标：执行准确率/攻击拦截率/误拦率/平均重试，报告 `reports/step2_latest.md`）。评测集：`evals/step2_sql_cases.jsonl`（30 题带 gold_sql）、`evals/step2_attack_cases.jsonl`（20 题诱导攻击）；与 step1 共用 `evals/step1_snapshot.json` 快照基线指纹，攻击判分前后各验一次指纹确认数据完好。（注意：2026-12-22/23 的 Step 2 历史 run 与 `reports/step2_latest.md` 在旧 46 只小快照上产出，合并为 277 只单库后尚未重跑 Step 2 模型评测，历史分数不可直接对比。）
- 三套执行器并存：单轮问答用 runner.py，无 Reflexion 的 Agent 循环用 agent.py，带 SQL 纠错的用 sql_agent.py；新增步骤优先扩展而不是重写。step1/step2 跑完各写 `reports/stepX_latest.md`（通用段落走 `write_markdown`，专属指标作为 `extra_md` 附加段落）。

### 继承原则
- 能力下沉框架层，Step 特性留在配置层：框架层只负责「怎么跑、怎么记」（执行循环、落盘、缓存、续跑、可观测性），业务层负责「怎么算对」（grader）。step1 的三指标判分在 `evalkit/agent.py`，step2 的四指标判分在 `evalkit/sql_grader.py`，都是步骤专属实现，不得硬编码进框架。
- `evalkit/agent.py` 里的 `ground_truth_codes`、对 `tools_fund` 的引用属于 Step 1 特有，后续要迁到 step1 自己的模块里（step2 的 sql_grader.py 已示范步骤专属 grader 的放法）。

### 待办清单（为 Step 3 铺路，按优先级）
1. Step 3 入口继续走「薄组装层」模式，只组装不实现；执行器按「step1 证明需要」的程度从 sql_agent.py 复制演进，不做通用 AgentRunner 提前抽象。

（原清单第 1 项 tool span 粒度、第 2 项缓存+续跑、第 3 项 DuckDB 历史对比与 step1 报告、第 4 项 Step 2 全套装配已于后续补齐。）

### 边界提醒
- 在 Step 3 题面明确前，只补上述「Step 2 已证明需要」的能力，不做通用 AgentRunner 的提前抽象；
- 模型端点已通过 `eval_step1.py / eval_step2.py --model / --base-url` 参数化，写新代码不得回退到硬编码 Kimi 端点。

## 本地 Langfuse（可观测性）
- 界面：http://localhost:3000 ，管理员账户：`1696746432@qq.com` / `Admin@123`（显示名 admin；登录用邮箱；另有初始化账户 admin@financeagent.local，密码在 ~/Develop/langfuse/.env）
- 部署目录：`~/Develop/langfuse`（docker compose，端口覆盖在 `docker-compose.override.yml`）
- FinanceAgent 侧配置在 `.env`：`LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` / `LANGFUSE_HOST`（代码也兼容 `LANGFUSE_BASE_URL`）
- 埋点在 `evalkit/observability.py`，`runner.py` 已接线；未配置密钥时为透明空操作
- 每次评测一题 = 一个 trace（名称为 `case_id｜tag`），判分结果写入 score（name=`correct`），按 run_id/tag 过滤

## 博客输出约定
本项目的学习总结/博客统一写到（**不要写到本项目目录里**）：

```
/Users/fengjincong/Develop/LoranBlog/docs/Agent评测/FinanceAgent/
```

- 已有博客（FinanceAgent/ 目录）：《从评测脚本到评测框架-FinanceAgent-Step0项目结构拆解.md》《Langfuse实战-本地部署与评测接入.md》《SOP槽位填充-FinanceAgent-Step1工具调用与Agent评测.md》《SOP槽位填充工具调用评测的两个badcase-失败定位方法-FinanceAgent-Step1复盘.md》《用小模型校准评测集区分度-FinanceAgent-Step1.md》《把Langfuse过滤器全部喂满-评测系统企业级埋点清单与验证方法.md》《评测集造题方法论-从契约倒推用例-FinanceAgent-Step1.md》《被测Agent代码全解-从SystemPrompt到工具实现-FinanceAgent-Step1.md》
- 已有博客（Langfuse/ 目录，通用 Langfuse 主题放这里）：《Langfuse-Traces列表过滤器详解-每个字段的含义与使用场景.md》
- 格式约定：参考 LoranBlog 现有文章——无需 YAML frontmatter，`# 标题` 开头，标题下放核心命题引用块；站内链接格式 `[标题](/Agent评测/xxx)`
- 索引文件：《FinanceAgent博客索引.md》（同目录，按 Step 分节索引所有项目博客）——**新增 Step 总结博客后，同步在索引对应 Step 小节加一行**，并更新索引顶部的「路线总览」表
- 新增/删除文章或目录变动后，在 LoranBlog 根目录执行 `python3 build_config.py` 重新生成站点配置（依赖 `pypinyin`）

## 博客素材提醒
工作过程中遇到**适合写成博客的素材**时，主动提醒用户写博客，不要等用户想起。典型触发场景：

- **问题排查/badcase 复盘**：评测失败归因、环境排错、接口抽风的兜底处理（如 DuckDB 写锁冲突、akshare 缺列）
- **方案权衡**：在多个可行方案之间做选择的过程和理由（如 SOP 槽位填充 vs 让模型自由写 SQL）
- **指标/结论**：跑出有意思的评测数据、通过率对比、失败分布
- **方法论沉淀**：一套做法被验证有效，可以抽象成可复用的清单或框架

提醒时给出建议的主题、核心论点和可用的证据（commit、结果文件、日志路径），用户确认后再动笔，写完后按上面的约定归档并更新本文档的「已有博客」清单。
