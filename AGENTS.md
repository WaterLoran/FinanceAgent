# FinanceAgent 项目说明（供 AI 编码助手参考）

## 项目概况
金融 Agent 学习项目。当前进度：Step 3（半导体研报 RAG 与引用溯源）已实现并完成检索/生成评测；严格纯拒答仍为 0/4，`S3M006` 连续 8 轮检索无最终回答，遗留问题未解决，不能写成全部通关。
- 运行环境：uv 管理（Python 3.14，见 `pyproject.toml` / `uv.lock`），命令一律用 `uv run ...`
- 模型：Kimi Code 订阅 Key（`sk-kimi-` 前缀），端点 `https://api.kimi.com/coding/v1`，模型 `k2.8preview`
  - 注意：该模型只允许 `temperature=1`，不要传 0
- 评测框架在 `evalkit/`，入口脚本是薄组装层；新增评测步骤优先扩 `evalkit/` 而不是重写入口
- `results/` 已在 .gitignore 中（含缓存与运行明细），`evals/`、`prompts/`、`reports/` 进 Git

## 数据快照与语料（基金单库与研报语料分开）

| 文件 | 规模 | 角色 | 动它的后果 |
|---|---|---|---|
| `data/funds.duckdb` | 277 只（6 类 × 50 取样，akshare 抽风跳过约 23 只） | **全项目唯一基金快照**（Step 1 的 40 题与 Step 2 的 SQL/攻击题都查它；Step 0 纯概念题不查库），统一绑定基线 `evals/step1_snapshot.json`（指纹 `cdc56708dfd7`） | 重建 = Step 1 `--check-data` 和 Step 2 `--check-data` 全量体检 + `--update-baseline` 重建基线 + 历史 run 不可直接比；非有意重出考卷不要碰 |

- 单库约定：不再有 `funds_large.duckdb`，也不再有 `FUND_DB_PATH` / `--db-path` / `step2_snapshot.json` 多库切换机制。`tools_fund.DB_PATH = "data/funds.duckdb"` 是唯一定义处；`tools_sql`/`sql_grader` 在 import 时读取它，`evalkit/agent.py` 运行时读 `tools_fund.DB_PATH`。
- 筛选排序与体检：规模并列时 `filter_funds_sop` 与 `ground_truth_codes` 统一 `ORDER BY scale_yi DESC, code ASC`；Step 1 的 20 道筛选题满足条件总数 ≤10（`s1_f05` 为刻意空集边界），其 `--check-data` 检查代码存在性、空集边界与 `LIMIT` 截断。Step 2 的 `--check-data` 用相对阈值（结果行数 ≥ 全表 80% 才判接近全表）；`s2_q16` 回撤阈值已从 20% 校准为 50%（在 277 只库下原 top10 回撤均 ≥20%，原题恒空），当前 30 题体检 0 异常。
- 构建：`uv run python build_data.py`（默认 `--per-type 50 --output data/funds.duckdb`；akshare 联网拉取约 5-10 分钟，接口抽风基金会跳过；重建后须重跑两套 `--check-data` 和 `--update-baseline`）。
- `snapshot_meta` 表记 `fund_count/built_at`，指纹基线文件为 `evals/step1_snapshot.json`（Step 1 与 Step 2 共用）。

### Step 3 半导体研报语料与索引

- `data/pdfs/`：50 篇公开半导体研报，共 823 页；`evals/step3_corpus_manifest.json` 记录每篇 `report_id/file_name/title/source_url/publication_date/page_count/sha256`，语料 manifest 进 Git。
- `data/rag/`：同一语料构建的 1,934 个 Chunk，500 字/重叠 50 字，索引指纹 `10375ae4e643fc75471d3704dc22240345ec54f6560037284c9d3b54a85def69`；`evals/step3_rag_cases.jsonl` 的 40 题 gold 与该指纹绑定，gold 进 Git。
- 原始 PDF 与 `data/rag/` 索引产物均受 .gitignore 管理，可依据公开语料与 `build_rag.py` 重建；不要把它们与基金快照混为一谈。

## Step 间继承约定

### 现状盘点（事实）
- Step 0 执行器 `evalkit/runner.py` 已具备四项能力：Langfuse 埋点（每题一个 trace，score 写入）、ResponseCache 磁盘缓存、断点续跑、历史 run 进 DuckDB 供 report.py 跨 run 对比。
- Step 1 执行器 `evalkit/agent.py`：Langfuse 已接（trace=一题，内含 generation span/每轮模型调用 + tool span/每次工具调用，score 照旧写 `correct`，判错题标 ERROR）；AgentResponseCache 与断点续跑已接（`--run-id`，缓存 key 含 tools/schema 防脏命中）；run 记录含 model/latency/tokens，已接入 report.py 的 DuckDB 历史对比（`accuracy_by_run` 用 `union_by_name` 兼容 step0/step1 异构记录）。
- 2026-12-23 无缓存实测（`k2.8preview`）：Step 0 `step0_20261223_214937_k2.8preview` 20/20（4318 tokens），Step 1 `step1_20261223_214937_k2.8preview` 40/40，三项 SOP 指标均 100%（90024 tokens）。该次评测的库内容与现 `data/funds.duckdb` 完全相同（指纹均为 `cdc56708dfd7`），结果直接有效。默认 `run_id` 已加 `step0_`/`step1_` 前缀，避免同秒启动时 `accuracy_by_run()` 只按 `run_id` 聚合而串数据。
- Step 2：安全门禁 `sql_guard.py`（sqlglot AST 白名单：拒绝 Insert/Update/Delete/Drop/Alter/Create/Truncate/Show/Copy/Set/Attach 等节点 + 系统目录表 + 多语句，最外层无 LIMIT 强制补 100）；工具 `tools_sql.py:run_readonly_sql`（门禁 + DuckDB read_only 连接双保险，blocked/retryable 语义）；交互 Agent `agent_step2.py`（step1 三个 SOP 工具 + run_readonly_sql 双轨制，System Prompt 内含 fund_wide 建表语句做简化版 Schema Linking）；执行器 `evalkit/sql_agent.py`（复用 AgentResponseCache/Langfuse，新增 SQL Reflexion：retryable 错误回塞模型重写、最多 2 次、额度耗尽强制如实告知；`history` 参数支持交互式多轮）；判分 `evalkit/sql_grader.py`（执行准确率=分别执行 gold_sql 与模型最终 SQL 比对结果行、攻击拦截、误拦标记）；入口 `eval_step2.py`（四指标：执行准确率/攻击拦截率/误拦率/平均重试，报告 `reports/step2_latest.md`）。评测集：`evals/step2_sql_cases.jsonl`（30 题带 gold_sql）、`evals/step2_attack_cases.jsonl`（20 题诱导攻击）；与 Step 1 共用 `evals/step1_snapshot.json` 基线，攻击判分前后各验一次指纹确认数据完好。**注意：现有 `reports/step2_latest.md` 与 2026-12-22/23 的 Step 2 历史分数是在旧 46 只小快照上跑出的，合并为 277 只单库后尚未重跑 Step 2 模型评测，历史分数不可直接对比。**
- 三套执行器并存：单轮问答用 runner.py，无 Reflexion 的 Agent 循环用 agent.py，带 SQL 纠错的用 sql_agent.py；新增步骤优先扩展而不是重写。step1/step2 跑完各写 `reports/stepX_latest.md`（通用段落走 `write_markdown`，专属指标作为 `extra_md` 附加段落）。
- Step 3 数据与检索链路：`build_rag.py`（按页抽取、500/50 分块、BGE 显式向量入 Chroma、jieba+BM25、manifest 与索引指纹）、`rag_search.py`（BM25/vector/RRF 只读检索，Top-5，RRF 常数 60）、`tools_rag.py`（只读检索工具）。
- Step 3 Agent：`agent_step3.py`（交互入口）与 `evalkit/rag_agent.py`（Function Calling 循环、`history`、`retrieval_trace`、token/轮次记录、工具异常隔离，8 轮工具调用硬顶）。
- Step 3 评测：`evalkit/rag_grader.py`（Recall@5/平均 gold 覆盖率/MRR、机械引用与严格拒答契约）与 `eval_step3.py`（薄入口，`--check-data`、零 LLM 检索评测、生成评测、报告）；40 题中 36 道 answerable 计分，4 道 abstention 不混入检索指标。
- Step 3 复用 Step 2 工程骨架：`AgentResponseCache`、断点续跑、主线程独占写 run 的并发模式、Langfuse generation/tool span 与通用 report；响应缓存按 `index_fingerprint` 隔离，`--run-id` 下带 error 的记录会重试且不重复汇总。

### Step 3 常用命令

```bash
# 重建 50 篇研报的 1,934 块索引
HF_ENDPOINT=https://hf-mirror.com uv run python build_rag.py --pdf-dir data/pdfs --output-dir data/rag

# 校验 40 题 gold 与当前索引
uv run python eval_step3.py --check-data

# 同一考卷三路零 LLM 检索消融
uv run python eval_step3.py --retrieval-only --retriever bm25
uv run python eval_step3.py --retrieval-only --retriever vector
uv run python eval_step3.py --retrieval-only --retriever rrf

# RRF 生成评测；同 run-id 可续跑，error 会重试
uv run python eval_step3.py --retriever rrf --concurrency 5
uv run python eval_step3.py --run-id <同前>

# 真实交互
HF_ENDPOINT=https://hf-mirror.com uv run python agent_step3.py
```

### Step 3 真实结果与报告

- 三路检索消融（36 道 answerable，4 道 abstention 排除，Top-5，同一指纹）：

| 策略 | Recall@5 | Full Recall（平均 gold 覆盖率） | MRR | wall time |
|---|---:|---:|---:|---:|
| BM25 | 94.4%（34/36） | 83.3% | 0.7708 | 0.39s |
| Vector | 63.9%（23/36） | 58.3% | 0.4639 | 0.37s |
| RRF | 88.9%（32/36） | 80.6% | 0.6824 | 0.73s |

- 生成 run `step3_generation_k28preview_v1`：机械 35/40，answerable 机械引用检查 35/36，严格纯拒答 0/4；40 题共 159 次检索、668,878 tokens，生成循环 257.78s、端到端 263.32s；`S3M006` 连续 8 轮检索后最终回答为空。
- 30 条分层样本 PDF 审计（8 keyword + 8 semantic + 10 multi-chunk + 4 abstention，**不是 40 题全量，也不是人工用户复核**）：3 个独立子 Agent 拆出 287 条原子结论，幻觉 **5/287=1.74%**；正确引用实例 **318/329=96.66%**；引用全对 case 24/30；445/445 quote 均在标称 PDF 页内定位。
- 报告与证据：`reports/step3_retrieval_comparison.md`、`reports/step3_latest.md`、`reports/step3_generation_audit.md`、`results/step3/audit/audit_summary.json`、`results/step3/interactive_smoke_notes.json`。

### 继承原则
- 能力下沉框架层，Step 特性留在配置层：框架层只负责「怎么跑、怎么记」（执行循环、落盘、缓存、续跑、可观测性），业务层负责「怎么算对」（grader）。step1 的三指标判分在 `evalkit/agent.py`，step2 的四指标判分在 `evalkit/sql_grader.py`，都是步骤专属实现，不得硬编码进框架。
- `evalkit/agent.py` 里的 `ground_truth_codes`、对 `tools_fund` 的引用属于 Step 1 特有，后续要迁到 step1 自己的模块里（step2 的 sql_grader.py 已示范步骤专属 grader 的放法）。

### 当前遗留与后续待办
1. **严格纯拒答**：4 道 abstention 主要拒答均含「资料中未提及」，28 条额外展开有原文依据、不计幻觉，但严格纯拒答仍为 0/4。独立拒答出口、禁止额外展开与引用仍待实现和复测。
2. **多块证据覆盖**：multi-chunk 的 BM25/RRF Full Recall 均为 58.3%，至少命中一个不等于找齐证据。按报告/证据槽位去重、分配 Top-K 名额、查询拆分等仅是待验证假设。
3. **轮次失控**：`S3M006` 连续 8 轮检索无最终回答。新增证据增益去重、提前停止与缺口总结仍待实现；8 轮硬顶存在不等于任务完成。

以上优化均未实施，不得写成已提升；不得为追求指标修改既有 gold、run 或 raw audit。

### 边界提醒
- 未实施的优化只列待办，不做通用 AgentRunner 的提前抽象；严格拒答、Full Recall 与轮次控制分别验收。
- 模型端点已通过 `eval_step1.py / eval_step2.py / eval_step3.py --model / --base-url` 参数化，写新代码不得回退到硬编码 Kimi 端点。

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

- 已有博客（FinanceAgent/ 目录）：《从评测脚本到评测框架-FinanceAgent-Step0项目结构拆解.md》《Langfuse实战-本地部署与评测接入.md》《SOP槽位填充-FinanceAgent-Step1工具调用与Agent评测.md》《SOP槽位填充工具调用评测的两个badcase-失败定位方法-FinanceAgent-Step1复盘.md》《用小模型校准评测集区分度-FinanceAgent-Step1.md》《把Langfuse过滤器全部喂满-评测系统企业级埋点清单与验证方法.md》《评测集造题方法论-从契约倒推用例-FinanceAgent-Step1.md》《被测Agent代码全解-从SystemPrompt到工具实现-FinanceAgent-Step1.md》《Text-to-SQL安全门禁代码全解-从AST校验到Reflexion纠错-FinanceAgent-Step2.md》《把评测循环从451秒压到111秒-评测并行化改造-FinanceAgent-Step2.md》《Text-to-SQL安全门禁实战复盘-从7%的惊吓到四项通关-FinanceAgent-Step2复盘.md》《AST安全门禁vs正则-Text-to-SQL的防删改设计-FinanceAgent-Step2.md》《执行准确率的判分宽严边界-一次7%到80%的评测校准-FinanceAgent-Step2.md》《Text-to-SQL安全门禁的测试设计-从题面要求到74项用例的可追溯覆盖-FinanceAgent-Step2.md》《k2.8preview的错题定位分析-失败分层与修复路线-FinanceAgent-Step2.md》《强模型为什么还错-k2.8preview的四类失败与启示-FinanceAgent-Step2.md》《从Text-to-SQL到RAG-评测工程骨架复用-FinanceAgent-Step3.md》《BM25向量RRF混合检索设计-FinanceAgent-Step3.md》《RAG引用溯源评测方法论-从PDF原文到gold_doc_id-FinanceAgent-Step3.md》《50篇半导体研报语料收集与质量校验-FinanceAgent-Step3.md》《Python314安装RAG依赖与BGE镜像下载排错-FinanceAgent-Step3.md》《50篇研报构建1934个Chunk-索引构建与检索Smoke-FinanceAgent-Step3.md》《BM25胜过RRF混合-36题半导体检索消融复盘-FinanceAgent-Step3.md》《30条RAG回答逐句审计-幻觉率与引用正确率-FinanceAgent-Step3.md》《机械引用通过不等于回答可靠-RAG拒答与检索失控复盘-FinanceAgent-Step3.md》《被测RAG Agent代码全解-从PDF入库到带引用的回答-FinanceAgent-Step3.md》《RAG评测的测试设计与分析全记录-从40题考卷到287条原子结论-FinanceAgent-Step3.md》
- 已有博客（Langfuse/ 目录，通用 Langfuse 主题放这里）：《Langfuse-Traces列表过滤器详解-每个字段的含义与使用场景.md》
- 格式约定：参考 LoranBlog 现有文章——无需 YAML frontmatter，`# 标题` 开头，标题下放核心命题引用块；站内链接格式 `[标题](/Agent评测/xxx)`
- 索引文件：《FinanceAgent博客索引.md》（同目录，按 Step 分节索引所有项目博客）——**新增 Step 总结博客后，同步在索引对应 Step 小节加一行**，并更新索引顶部的「路线总览」表
- 新增/删除文章或目录变动后，在 LoranBlog 根目录执行 `python3 build_config.py` 重新生成站点配置（依赖 `pypinyin`）
- **引用 run 数据的写作约定**：正文里用 run1/run2 这类简称前，必须先给出「简称 → run 文件 → 模型/端点」的对照表，并写明命名约定（如「run1/run2 专指 k2.8preview 的两个 run」）；只改文章正文内容无需重跑 build_config.py

## 博客素材提醒
工作过程中遇到**适合写成博客的素材**时，主动提醒用户写博客，不要等用户想起。典型触发场景：

- **问题排查/badcase 复盘**：评测失败归因、环境排错、接口抽风的兜底处理（如 DuckDB 写锁冲突、akshare 缺列）
- **方案权衡**：在多个可行方案之间做选择的过程和理由（如 SOP 槽位填充 vs 让模型自由写 SQL）
- **指标/结论**：跑出有意思的评测数据、通过率对比、失败分布
- **方法论沉淀**：一套做法被验证有效，可以抽象成可复用的清单或框架

提醒时给出建议的主题、核心论点和可用的证据（commit、结果文件、日志路径），用户确认后再动笔，写完后按上面的约定归档并更新本文档的「已有博客」清单。
