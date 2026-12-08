# 源码学习路线

| 顺序 | 内容 | 入口 |
|---|---|---|
| 1 | 路由、Schema、CRUD、分页与事务 | `app/routes.py`、`app/schemas.py`、`app/services/tasks.py` |
| 2 | Function Calling、注册表、权限、校验、防重及终止 | `OpenAIChat.complete`、`Agent.call_model`、`Agent.execute_tools`、`ToolExecutor.execute` |
| 3 | 切片、Embedding、余弦相似度、原子更新 | `split_text`、`KnowledgeService.search`、`KnowledgeService.update` |
| 4 | 历史截断、运行状态与执行凭证 | `recent_messages`、`RunStore.start`、`RunStore.finish` |
| 5 | 确定性直建、事务回执、失败分型 | `parse_direct_task`、`ToolExecutor._create_or_reuse`、`task_outcome` |
| 6 | 公开搜索授权、供应商校验与引用 | `Agent._load_web_sources`、`TavilySearch.search`、`RunStore._tool_effects` |
| 7 | Mock 业务评测与结果复现 | `scripts/evaluate_tasks.py`、`docs/EVALUATION_REPORT.md` |

[独立编码练习](../practice/README.md) · [面试问题](INTERVIEW_QUESTIONS.md)
