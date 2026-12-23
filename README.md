# FinanceAgent

金融 Agent 学习项目，当前已完成 Step 0–4 的实现与评测。Step 4 将 Step 1 SOP、Step 2 受控 Text-to-SQL、Step 3 半导体研报 RAG 集成到同一被测 Agent，并增加事实支撑 Judge、最多两次幻觉反馈重写及最终降级。

## 快速开始

```bash
uv sync                    # 还原 Python 3.14 环境（见 uv.lock）
# 在 .env 中填入 KIMI_API_KEY（sk-kimi- 开头的 Kimi Code 订阅 Key）
uv run python eval_step0.py
uv run python eval_step1.py --check-data
uv run python eval_step2.py --check-data
uv run python eval_step3.py --check-data
uv run python eval_step4.py --check-data
uv run pytest
```

默认模型为 `k2.8preview`，端点为 `https://api.kimi.com/coding/v1`；该端点只允许 `temperature=1`，不要传 0。基金快照、RAG 索引和既有 gold 不应在日常评测中重建。

## Step 4：统一 Agent

```bash
# 多轮交互；可用 --no-quality-gate 关闭 RAG 幻觉门禁
HF_ENDPOINT=https://hf-mirror.com uv run python agent_step4.py

# 单条真实 smoke，并保存完整轨迹
uv run python agent_step4.py \
  --input '帮我找回撤小于5%的债券基金，最多3只' \
  --trace-path results/step4/unified_smoke_sop.json

HF_ENDPOINT=https://hf-mirror.com uv run python agent_step4.py \
  --input '2026Q3全球PC出货量是多少？请依据研报回答' \
  --trace-path results/step4/unified_smoke_rag.json
```

统一 Agent 暴露 `get_fund_by_code`、`filter_funds_sop`、`compare_funds`、`run_readonly_sql`、`search_reports` 五个工具。SQL blocked 不消耗纠错额度，retryable 最多两次；RAG Judge 最多重写两次，异常和空证据不会默认放行。混合回答会同时提供完整基金结构化结果与研报证据，质量 trace 位于 `results/step4/unified_smoke_mixed.json`（基金代码 020741 + PC 出货量，双句均 Pass）。

## Step 4：Judge 校准与三框架实测

```bash
# 原生 A（1~10 分）/ B（evidence 先行二元）/ C（B 三次投票）
# C 复用 B 首票，50 条正常唯一调用共 200 次；同 run-id 可续跑
uv run python eval_step4.py --run-id step4_native_k28preview_v2 --concurrency 5

# 三框架分别执行同一 gold 的方案 B，成功记录续跑不重复调用
uv run python eval_step4.py --framework deepeval --run-id step4_deepeval_k28preview_v2
uv run python eval_step4.py --framework ragas --run-id step4_ragas_k28preview_v2
uv run python eval_step4.py --framework promptfoo --run-id step4_promptfoo_k28preview_v2

# 只从真实 artifact 重建最终汇总，不调用模型
uv run python -m evalkit.step4_report
```

Python 依赖由 uv 管理。Promptfoo 还需要固定 Node 依赖：

```bash
npm install
./node_modules/.bin/node node_modules/promptfoo/dist/src/entrypoint.js --version
```

项目固定 Promptfoo 0.128.0 与 Node 22.22.2，因为系统 Node 22.22.0 不满足该 Promptfoo 版本的运行时要求。

## 真实结果与边界

- 当前主结果为 **v2**：原生 A/B/C 均 50/50 正确，FPR=0、FNR=0、Kappa=1.00；C 没有翻转 B。
- DeepEval 4.3.7：50 有效/0 错误，FNR=40%、Accuracy=80%、Kappa=0.6000。
- Ragas 0.4.4：50 有效/0 错误，FPR=0、FNR=0、Kappa=1.00。
- Promptfoo 0.128.0：47 有效/3 grader 错误，FPR=4%、FNR=0、Accuracy=97.87%、Kappa=0.9574。
- v2 新增 520 次调用、415,207 tokens（含两次 mixed 尝试）；与 v1 合计 1,084 次、849,750 tokens。详见 `results/step4/final_summary.json` 和 `reports/step4_latest.md`。
- v1 gold/final_summary/report 归档于 `results/step4/v1_archive/`，原始 run 未覆盖。v1 主体/时间 FP 是数据契约错误，不能继续归为模型失败；v2 为当前唯一主表。
- 50 条金标为 LLM 辅助逐条复核，不是外部人类双人盲标。Step 3 的严格纯拒答、multi-chunk Full Recall、`S3M006` 轮次失控仍未解决。

## 项目结构

- `evalkit/`：可复用评测框架与各 Step 专用执行/判分模块。
- `agent_step4.py`：统一 Agent 薄装配层；`evalkit/integrated_agent.py`：五工具组合执行器。
- `judge.py`：`check_entailment(premise, hypothesis)`、A/B/C Judge 与磁盘缓存。
- `evalkit/quality_gate.py`：逐句支撑检查、重写反馈和最终降级。
- `evals/step4_judge_gold.jsonl`：50 条真实 chunk 金标；`build_step4_gold.py`：可复现构造器。
- `eval_step4.py`：原生与三框架薄入口；`evals/step4_promptfoo_config.yaml`：Promptfoo 固定配置模板。
- `evals/`、`prompts/`、`reports/`：版本化数据、提示词与报告；`results/`：缓存、run 和真实 trace（Git 忽略）。
