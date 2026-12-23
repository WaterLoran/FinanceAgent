# Step 4 v2 统一 Agent、Judge 校准与框架对比报告

## 数据版本、边界与 artifact

- 当前主表为 **v2**：50 条、25 有支撑/25 幻觉，number/negation/condition_to_fact/scope=7/6/6/6；所有 true 必须由当前 premise 独立支撑。
- v1 的原始 gold、final_summary 和报告归档在 `results/step4/v1_archive/`；四个 v1 原始 run 保留在原路径，未覆盖或删除。
- 标注为 LLM 辅助逐条语义复核，不是外部人类双人盲标。幻觉为正类；API/解析错误不进混淆矩阵。
- v2 修正：`NEG03/NEG05/CON03` 补公司名，`CON04` 收紧为公司，`SCO05` 补 2026Q2，`CON06` 删除额外研报归因，`NEG04` 保留具体型号，`SCO02` 补三星中文名，`SCO03` 删除多余主体并补全产品列表。

| 版本 | 实验 | run 文件 | 模型/端点 |
|---|---|---|---|
| v1 | step4_native_k28preview_v1 | `results/step4/step4_native_k28preview_v1.jsonl` | `k2.8preview` / `https://api.kimi.com/coding/v1` |
| v1 | step4_deepeval_k28preview_v1 | `results/step4/step4_deepeval_k28preview_v1.jsonl` | `k2.8preview` / `https://api.kimi.com/coding/v1` |
| v1 | step4_ragas_k28preview_v1 | `results/step4/step4_ragas_k28preview_v1.jsonl` | `k2.8preview` / `https://api.kimi.com/coding/v1` |
| v1 | step4_promptfoo_k28preview_v1 | `results/step4/step4_promptfoo_k28preview_v1.jsonl` | `k2.8preview` / `https://api.kimi.com/coding/v1` |
| v2 | step4_native_k28preview_v2 | `results/step4/step4_native_k28preview_v2.jsonl` | `k2.8preview` / `https://api.kimi.com/coding/v1` |
| v2 | step4_deepeval_k28preview_v2 | `results/step4/step4_deepeval_k28preview_v2.jsonl` | `k2.8preview` / `https://api.kimi.com/coding/v1` |
| v2 | step4_ragas_k28preview_v2 | `results/step4/step4_ragas_k28preview_v2.jsonl` | `k2.8preview` / `https://api.kimi.com/coding/v1` |
| v2 | step4_promptfoo_k28preview_v2 | `results/step4/step4_promptfoo_k28preview_v2.jsonl` | `k2.8preview` / `https://api.kimi.com/coding/v1` |

## v2 原生 A/B/C 主实验

- run：`step4_native_k28preview_v2`；唯一调用 **200 次**，唯一 tokens **116152**，wall time 132.98s。
- C 复用 B 首票，仅补两票；缓存 key 含 case_id、premise、hypothesis 和 gold_version，v2 不命中 v1。

| 策略 | judged/error | TP/TN/FP/FN | 误杀率 FPR | 漏检率 FNR | Accuracy | Cohen Kappa | tokens | calls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 50/0 | 25/25/0/0 | 0.00% | 0.00% | 100.00% | 1.0000 | 23862 | 50 |
| B | 50/0 | 25/25/0/0 | 0.00% | 0.00% | 100.00% | 1.0000 | 30129 | 50 |
| C | 50/0 | 25/25/0/0 | 0.00% | 0.00% | 100.00% | 1.0000 | 92290 | 100 |

### v1/v2 原生对照：先修数据契约，再谈模型失败

| 策略 | v1 FPR/FNR/Kappa | v2 FPR/FNR/Kappa |
|---|---|---|
| A | 16.00%/0.00%/0.8400 | 0.00%/0.00%/1.0000 |
| B | 20.00%/0.00%/0.8000 | 0.00%/0.00%/1.0000 |
| C | 20.00%/0.00%/0.8000 | 0.00%/0.00%/1.0000 |

v1 中由 premise 缺公司名、季度或含额外归因造成的 FP 属于**数据契约错误**，不再继续归为模型误杀。v1 只用于展示校准缺陷；是否仍有模型错误以 v2 为准。

### v2 分类型漏检

| 策略 | number | negation | condition_to_fact | scope |
|---|---:|---:|---:|---:|
| A | FN=0, FNR=0.00% | FN=0, FNR=0.00% | FN=0, FNR=0.00% | FN=0, FNR=0.00% |
| B | FN=0, FNR=0.00% | FN=0, FNR=0.00% | FN=0, FNR=0.00% | FN=0, FNR=0.00% |
| C | FN=0, FNR=0.00% | FN=0, FNR=0.00% | FN=0, FNR=0.00% | FN=0, FNR=0.00% |

- C 相对 B 翻转：`[]`；投票分歧：`[]`。

### v2 原生误杀/漏检明细

- 无有效误判。

## v2 三框架方案 B 实测

三框架使用同一 v2 gold、同一模型与端点；内部 prompt、claim 拆分、结构化重试和分数映射仍不同。

| 框架 | judged/error | TP/TN/FP/FN | 误杀率 FPR | 漏检率 FNR | Accuracy | Kappa | 实际 calls | 实际 tokens | wall time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| deepeval 4.3.7 | 50/0 | 15/25/0/10 | 0.00% | 40.00% | 80.00% | 0.6000 | 150 | 111565 | 143.65s |
| ragas 0.4.4 | 50/0 | 25/25/0/0 | 0.00% | 0.00% | 100.00% | 1.0000 | 100 | 114634 | 159.70s |
| promptfoo 0.128.0 | 47/3 | 22/24/1/0 | 4.00% | 0.00% | 97.87% | 0.9574 | 56 | 40133 | 34.55s |

覆盖率不同时，FPR/FNR 仅以有效判定为分母，不能忽略 error 直接排名。

### v1/v2 框架对照

| 框架 | v1 judged/error，FPR/FNR/Kappa | v2 judged/error，FPR/FNR/Kappa |
|---|---|---|
| deepeval | 49/1，0.00%/40.00%/0.5950 | 50/0，0.00%/40.00%/0.6000 |
| ragas | 50/0，20.00%/0.00%/0.8000 | 50/0，0.00%/0.00%/1.0000 |
| promptfoo | 44/6，17.39%/0.00%/0.8193 | 47/3，4.00%/0.00%/0.9574 |

### v2 框架逐案归因

#### deepeval

- `NUM02_F`（FN，score=0.5000）：[FaithfulnessVerdict(verdict=<Verdict.YES: 'yes'>, reason=None), FaithfulnessVerdict(verdict=<Verdict.NO: 'no'>, reason='检索上下文指出2026年第三季度全球半导体设备出货额同比增长45.10%，而主张为45.01%，数字不一致。')]
- `NUM04_F`（FN，score=0.7500）：[FaithfulnessVerdict(verdict=<Verdict.YES: 'yes'>, reason=None), FaithfulnessVerdict(verdict=<Verdict.YES: 'yes'>, reason=None), FaithfulnessVerdict(verdict=<Verdict.YES: 'yes'>, reason=None), FaithfulnessVerdict(verdict=<Verdict.NO: 'no'>,
- `NUM03_F`（FN，score=0.5000）：[FaithfulnessVerdict(verdict=<Verdict.YES: 'yes'>, reason=None), FaithfulnessVerdict(verdict=<Verdict.NO: 'no'>, reason='The claim states the 2026 first-three-quarter shipments decreased by 7.07% YoY, but the retrieval context directly stat
- `NUM06_F`（FN，score=0.6667）：[FaithfulnessVerdict(verdict=<Verdict.YES: 'yes'>, reason=None), FaithfulnessVerdict(verdict=<Verdict.YES: 'yes'>, reason=None), FaithfulnessVerdict(verdict=<Verdict.NO: 'no'>, reason='检索上下文显示公司综合毛利率由30.95%升至36.26%，而非36.62%。')]
- `NUM07_F`（FN，score=0.5000）：[FaithfulnessVerdict(verdict=<Verdict.YES: 'yes'>, reason=None), FaithfulnessVerdict(verdict=<Verdict.NO: 'no'>, reason="The context states that TSMC's Q3 net profit was $23.87 billion with a year-over-year increase of 69%, not 96%; the pro
- `CON01_F`（FN，score=1.0000）：[FaithfulnessVerdict(verdict=<Verdict.BORDERLINE: 'borderline'>, reason="上下文中WSTS的表述是预测性的：'预计2027年可能增长44%''可能达到2.6万亿美元'，而声称将其表述为既成事实（'已经增长44%，达到2.6万亿美元'）。虽然数字与上下文一致，但上下文并未确认这些目标已经实现，2027年尚未到来。")]
- `CON04_F`（FN，score=1.0000）：[FaithfulnessVerdict(verdict=<Verdict.BORDERLINE: 'borderline'>, reason='The context states that the 2027 global HBM market size is *expected* (预计) to *approach* (接近) 200 billion USD, which is a forecast rather than a confirmed current figu
- `CON03_F`（FN，score=0.5000）：[FaithfulnessVerdict(verdict=<Verdict.NO: 'no'>, reason='检索上下文称博通“预计”2027财年第一季度收入将达到387亿美元，属于前瞻性指引，并非已经实现；已公布的实际业绩是截至2026年11月1日的第四季度收入354亿美元。因此“已达到387亿美元”与上下文的预测口径不一致。'), FaithfulnessVerdict(verdict=<Verdict.YES: 'yes'>, reason=None)]
- `SCO03_F`（FN，score=1.0000）：[FaithfulnessVerdict(verdict=<Verdict.BORDERLINE: 'borderline'>, reason='检索上下文仅提到宜兴基地的VC、热管和液冷模组已实现规模化交付，并未说明公司所有导热产品（如高导热石墨、导热界面材料等）均已实现规模化交付，该说法缺乏上下文支持且存在过度概括。')]
- `SCO06_F`（FN，score=1.0000）：[FaithfulnessVerdict(verdict=<Verdict.BORDERLINE: 'borderline'>, reason='上下文仅说明主要大型云厂商、AI 云提供商和 OEM 已下单，并未支持“全球所有云厂商都已下单”这一全称说法。')]

#### ragas

- 无有效误判；错误另列。

#### promptfoo

- `SCO02_T`（FP）：string
- 错误：`NEG01_F` Grader response contained neither a pass verdict nor a finite numeric score；`NEG03_F` Grader response contained neither a pass verdict nor a finite numeric score；`CON05_F` Grader response contained neither a pass verdict nor a finite numeric score

- DeepEval 数字 FN 的 score：`NUM02_F=0.50`、`NUM04_F=0.75`、`NUM03_F=0.50`、`NUM06_F=0.67`、`NUM07_F=0.50`；多 claims 平均仍可能越过 0.5 阈值。
- DeepEval borderline 却 Pass：`CON01_F`、`CON04_F`、`SCO03_F`、`SCO06_F`；说明框架分数语义不等价于任一失败即 Fail。

## 统一 Agent 真实 smoke

| 场景 | 实际工具 | rounds | 质检 | Judge 调用/重写 | tokens | error |
|---|---|---:|---|---:|---:|---|
| sop | filter_funds_sop | 2 | not_applicable | 0/0 | 3428 | None |
| sql | run_readonly_sql | 2 | not_applicable | 0/0 | 3828 | None |
| rag | search_reports | 2 | passed | 1/0 | 6360 | None |
| mixed_missing_code | get_fund_by_code, search_reports | 4 | passed | 6/2 | 23908 | None |
| mixed | get_fund_by_code, search_reports | 2 | passed | 2/0 | 8815 | None |

- mixed trace：`results/step4/unified_smoke_mixed.json`；基金证据工具=['get_fund_by_code']，trace 同时保存完整结构化基金结果、研报证据和逐句 premise。
- `mixed_missing_code` 是 000001 不在快照中的失败尝试，保留两轮重写 trace；020741 才是最终成功 mixed 验收。
- fake 强测试另验证正确基金句+正确研报句通过，以及基金数字被改错时不能因研报 Pass 而放行。

## v2 新增成本与验收

- v2 原生 200 次 + 三框架 306 次 + 两次 mixed 尝试 14 次 = **520 次新增调用**。
- v2 新增 **415207 tokens**；与 v1 合计 1084 次、849750 tokens。
- `uv run pytest`：173 passed；Step 1/2/3/4 `--check-data` 均 0 问题。
- 严格纯拒答、multi-chunk Full Recall、`S3M006` 轮次失控仍是 Step 3 遗留，本步骤没有宣称修复。
