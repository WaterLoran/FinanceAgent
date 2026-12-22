# FinanceAgent

金融 Agent 学习项目。当前进度：Step 0（最小评测 demo）已完成。

## 快速开始

```bash
uv sync                    # 还原环境（Python 3.14，见 uv.lock）
# 在 .env 中填入 KIMI_API_KEY（sk-kimi- 开头的 Kimi Code 订阅 Key）
uv run python eval_step0.py
```

## 项目结构

- `evalkit/` — 可复用评测框架（datasets / llm / graders / runner / report），单向流水线解耦
- `evals/` — 评测数据集（jsonl）
- `prompts/` — 带版本的 prompt 资产
- `eval_step0.py` — 薄入口，只做组装
- 详细设计见博客：[从评测脚本到评测框架](/Agent评测/FinanceAgent/)
