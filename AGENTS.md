# FinanceAgent 项目说明（供 AI 编码助手参考）

## 项目概况
金融 Agent 学习项目。当前进度：Step 0（最小评测脚本）已完成。
- 运行环境：uv 管理（Python 3.14，见 `pyproject.toml` / `uv.lock`），命令一律用 `uv run ...`
- 模型：Kimi Code 订阅 Key（`sk-kimi-` 前缀），端点 `https://api.kimi.com/coding/v1`，模型 `k2.8preview`
  - 注意：该模型只允许 `temperature=1`，不要传 0
- 评测框架在 `evalkit/`，入口脚本是薄组装层；新增评测步骤优先扩 `evalkit/` 而不是重写入口
- `results/` 已在 .gitignore 中（含缓存与运行明细），`evals/`、`prompts/`、`reports/` 进 Git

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

- 已有博客：《从评测脚本到评测框架-FinanceAgent-Step0项目结构拆解.md》《Langfuse实战-本地部署与评测接入.md》
- 格式约定：参考 LoranBlog 现有文章——无需 YAML frontmatter，`# 标题` 开头，标题下放核心命题引用块；站内链接格式 `[标题](/Agent评测/xxx)`
- 新增/删除文章或目录变动后，在 LoranBlog 根目录执行 `python3 build_config.py` 重新生成站点配置（依赖 `pypinyin`）
