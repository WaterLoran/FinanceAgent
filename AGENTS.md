# FinanceAgent 项目说明（供 AI 编码助手参考）

## 项目概况
金融 Agent 学习项目。当前进度：Step 0（最小评测脚本）已完成。
- 运行环境：uv 管理（Python 3.14，见 `pyproject.toml` / `uv.lock`），命令一律用 `uv run ...`
- 模型：Kimi Code 订阅 Key（`sk-kimi-` 前缀），端点 `https://api.kimi.com/coding/v1`，模型 `k2.8preview`
  - 注意：该模型只允许 `temperature=1`，不要传 0
- 评测框架在 `evalkit/`，入口脚本是薄组装层；新增评测步骤优先扩 `evalkit/` 而不是重写入口
- `results/` 已在 .gitignore 中（含缓存与运行明细），`evals/`、`prompts/`、`reports/` 进 Git

## 博客输出约定
本项目的学习总结/博客统一写到（**不要写到本项目目录里**）：

```
/Users/fengjincong/Develop/LoranBlog/docs/Agent评测/FinanceAgent/
```

- 已有博客：《从评测脚本到评测框架-FinanceAgent-Step0项目结构拆解.md》
- 格式约定：参考 LoranBlog 现有文章——无需 YAML frontmatter，`# 标题` 开头，标题下放核心命题引用块；站内链接格式 `[标题](/Agent评测/xxx)`
- 新增/删除文章或目录变动后，在 LoranBlog 根目录执行 `python3 build_config.py` 重新生成站点配置（依赖 `pypinyin`）
