# KnowPilot 项目协作

- 当前目录是 KnowPilot，使用 Python 3.12。所有开发、演示和练习围绕此目录，FlowPilot 属于另一个项目。
- 运行数据库使用 PostgreSQL 和 pgvector。用 `uv sync` 安装依赖，使用 `uv run alembic`、`uv run pytest` 和 `uv run ruff`。
- 主应用采用同步 SQLAlchemy Session。保持模型调用、Embedding 请求与数据库事务的边界清晰。工具复用业务 Service，写入权限由请求和服务端检查决定。
- 自动化测试以确定性 Mock 为主，真实模型评测独立运行。汇报验证时注明运行模式、命令、实际结果和阻塞条件。
- MVP 验收后进入源码教学。通过 `docs/INTERVIEW_MAP.md` 定位真实代码，每次围绕一个小问题展开。练习由用户独立编码，辅以签名、测试及逐级提示。
