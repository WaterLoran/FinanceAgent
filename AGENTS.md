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

- 已有博客（FinanceAgent/ 目录）：《从评测脚本到评测框架-FinanceAgent-Step0项目结构拆解.md》《Langfuse实战-本地部署与评测接入.md》《SOP槽位填充-FinanceAgent-Step1工具调用与Agent评测.md》《SOP槽位填充工具调用评测的两个badcase-失败定位方法-FinanceAgent-Step1复盘.md》《用小模型校准评测集区分度-FinanceAgent-Step1.md》
- 已有博客（Langfuse/ 目录，通用 Langfuse 主题放这里）：《Langfuse-Traces列表过滤器详解-每个字段的含义与使用场景.md》
- 格式约定：参考 LoranBlog 现有文章——无需 YAML frontmatter，`# 标题` 开头，标题下放核心命题引用块；站内链接格式 `[标题](/Agent评测/xxx)`
- 新增/删除文章或目录变动后，在 LoranBlog 根目录执行 `python3 build_config.py` 重新生成站点配置（依赖 `pypinyin`）

## 博客素材提醒
工作过程中遇到**适合写成博客的素材**时，主动提醒用户写博客，不要等用户想起。典型触发场景：

- **问题排查/badcase 复盘**：评测失败归因、环境排错、接口抽风的兜底处理（如 DuckDB 写锁冲突、akshare 缺列）
- **方案权衡**：在多个可行方案之间做选择的过程和理由（如 SOP 槽位填充 vs 让模型自由写 SQL）
- **指标/结论**：跑出有意思的评测数据、通过率对比、失败分布
- **方法论沉淀**：一套做法被验证有效，可以抽象成可复用的清单或框架

提醒时给出建议的主题、核心论点和可用的证据（commit、结果文件、日志路径），用户确认后再动笔，写完后按上面的约定归档并更新本文档的「已有博客」清单。
