# KnowPilot MVP 进度

## 完整 RAG 演示资料（2026-12-09）

- 新增 `examples/knowledge/` 中 20 篇虚构公司资料，17250 字符，按当前规则生成 29 个片段。包含现行报销和住宿规则、已废止的旧版、未批准草案、驻场延期例外、采购资产及人事/研发/运维场景。
- 页面与新对话欢迎区可逐篇导入整套资料，显示进度；固定来源名支持串行重复导入与中断续传，不删除其他文档。手动改动默认保留，CLI 的 `--update` 可显式恢复样本；未修改文档在索引配置变化时重新索引。
- 新增只读资料目录接口 `/demo-knowledge/documents`。导入使用既有文档上传、分片、Embedding 和写库链路，没有预埋检索结果。
- 新增 `scripts.seed_knowledge`、12 个问题/16 项证据的 `scripts.evaluate_rag`，以及 `docs/RAG_DEMO.md` 的人工核对答案。候选片段短语覆盖率与生成答案质量分开报告，不声称已测出线上指标。
- 测试模式为确定性 MockEmbedding + SQLite，验证上传、分片正文、来源、重复导入、修改保留、向量失败续传及重建索引；SQLite 不验证 pgvector 运算。评测报告的缺失证据统计用 HTTP MockTransport 验证。
- `UV_CACHE_DIR=/tmp/knowpilot-uv-cache NO_PROXY=localhost,127.0.0.1 uv run --offline python -m pytest -q tests/test_demo_knowledge.py tests/test_multiturn.py tests/test_recovery.py tests/test_streaming.py tests/test_task_workflow.py --tb=short`：58 passed，1 skipped（PostgreSQL 不可连接）。
- 全套 `uv run --offline python -m pytest -q --tb=no`（同上环境变量）：67 passed，1 skipped，2 failed，5 errors。7 个未通过项依赖当前环境不能连接的 PostgreSQL。
- Ruff、修改 Python 文件格式、`node --check app/web/workspace.js` 与 `git diff --check` 均通过。
- 实际运行 `uv run --offline python -m scripts.seed_knowledge`：连接本机服务被环境以 `Operation not permitted` 拒绝，没有完成运行数据库导入。真实 Embedding 检索覆盖与真实模型回答尚未验收；启动后可点击页面导入或运行脚本完成。

## 开发计划

1. 搭建 Python、Compose 和 Alembic，落地七张数据表。
2. 实现任务 CRUD、文档上传和 CRUD，以及 pgvector 检索。
3. 接通模型适配器、LangGraph 循环、会话和执行轨迹。
4. 运行 Ruff、数据库迁移、pytest、分模式评测和 HTTP 端到端演示。
5. 整理架构、数据库关系、API、源码学习路线和练习，交付后进入教学阶段。

## 验收记录

开发进行中。

### Mac 工作区恢复（2026-12-02）

在已有核心源码的基础上重建了初始迁移、README、架构及学习文档、示例数据、HTTP 演示与冒烟测试。此前 Linux 临时工作区的压缩包及原始测试、评测报告未能取回。

- Ruff 检查和格式检查通过。
- Alembic 生成离线 SQL，包含七张业务表及 Alembic 版本表。
- 本地用缓存依赖运行了 OpenAPI、分片与 Mock 向量测试，三项通过。
- Docker daemon 未连接，Mac 上的在线迁移与三个数据库测试待运行。依赖下载超时，尚未生成锁文件。
- 上一轮 Linux 的 39 项 pytest、18 项 Mock 评测与 HTTP 演示结果属于当时的版本。真实模型联调待配置凭证。

### KnowPilot 2.0 首批交付（2026-12-08）

- 审计确认旧版会覆盖资料待办的有效失败解释，工具批次也可能在模型读取检索证据前尝试写入。改动前执行 12 项测试，8 项通过，4 项因当前环境无法连接 PostgreSQL 而失败。
- 对话增加直接建待办。支持截止日期、结构化业务结果、检索失败分型、部分成功、执行进度、工具回执恢复。请求 UUID、会话锁和工具写入事务共同保证相同请求能够安全重放。
- 接入 Tavily 公开搜索。用户确认本轮搜索词后才发送，供应商设置持久化。联网来源保留 URL、证据片段及时间；引用通过本轮回执校验。
- 向量请求失败时尝试原有关键词检索。有结果时展示降级状态，仍无结果时保留向量故障。增加待办业务 Mock 评测和可复现脚本。
- SQL 生成、Ruff、JavaScript 语法检查通过。pytest 共 32 项，28 项通过，4 项 PostgreSQL 测试受当前环境的连接限制。在线迁移同样受限。现有服务的浏览器连接尝试超时。真实模型证据判断、在线 Tavily 结果和向量检索质量仍需真实环境验收。
- 后续阶段包括 BM25、HNSW、Rerank、真实 SSE、长期记忆、MCP 和完整消融实验。[本轮评测记录](docs/EVALUATION_REPORT.md)

### 知识库优先的自动补查（2026-12-08）

- 常规问答优先查询内部知识库。公开问题在本地正常未命中后，服务端用本轮的简短搜索词自动补查。内部事项、个人日程、可能包含凭证的查询以及本地检索异常均留在本地流程。
- 对话内移除了联网按钮与搜索词弹窗。设置里填写 Tavily 凭证即可启用公开补查。内部文档与公开网页分组展示，模型没有采用的候选来源单独标识。
- 当前验证结果为 pytest 37 项通过，4 项 PostgreSQL 集成因当前环境连接失败。11 个 Mock 业务场景重复运行 55 次均符合预期。Ruff 和 JavaScript 语法检查通过。公开补查的真实网络请求尚未联调。

### 端到端流式、多轮上下文与 Run 恢复（2026-12-08）

- 模型供应商新增真正的流式补全，聚合文本、Tool Calling 分片和末尾 Token 用量；Mock 只用于确定性测试，同时走相同聚合链。
- 新增按 Run ID 隔离的 `RunEventBroker`。SSE 推送 `text_delta`、`text_reset`、`tool_started`、`tool_finished`、`progress`、`error`、`done`、`heartbeat`，支持事件回放和断线后数据库终态兜底。
- 前端发送后立即建立助手占位，只追加服务端增量；工具轮文本会被撤回，最终回答以持久化结果为准。
- 多轮对话：直接建待办模式可读取同会话历史但写权限只取当前请求；普通问答移除强制 RAG 正则；知识库弱命中且回答未使用证据时，公开问题按证据强度补查网页；知识库未命中的正常回答不再被无条件覆盖。
- Run 增加租约、心跳与 `interrupted` 终态。启动时遗留 running 自动收尾；同一 `request_id` 可恢复中断 Run；写工具和最终提交校验租约；恢复时按旧回执复用已创建待办。
- Alembic 新增 `20261208_0003_run_leases`，已升级开发库和测试库。

验证命令与结果：

- `uv run python -m pytest -q`：62 passed。
- `uv run ruff check app tests alembic scripts`：通过。
- 本机 `NO_PROXY` 含 `[::1]` 会触发 httpx 0.29 解析缺陷，测试时使用 `NO_PROXY=localhost,127.0.0.1` 或清空该变量；该问题在本次改动前即可复现，与业务代码无关。
- 真实模型（SiliconFlow `deepseek-ai/DeepSeek-V4.1-Flash`）流式验收：500 字请求收到 503 个 `text_delta`，首增量 1.33s，完整响应 10.42s，完成事件 10.69s，Token 用量 1126/526/1652，HTTP 回答与 `done` 一致。
- 真实多轮：第一轮记录随机数 7319，第二轮准确回答 7319；后端重启后再次复述仍为 7319；另一会话未泄漏该数字。
- 真实历史待办：上一轮只记录“明天买苹果”，下一轮直接建待办创建 `#4「买苹果」（2026-12-09）`。
- 普通问候工具调用为空，回答未被知识库兜底覆盖；公开实时查询触发 `search_knowledge` 后自动 `search_web`，返回真实候选网页。
- 故障注入（真实 `kill -9` uvicorn）：运行中的 Run 重启后为 `interrupted`，SSE 返回 `error` + `done`；原会话新请求成功。
- 同一 `request_id` 中断重试：恢复原 Run ID 41，状态 `completed`，该 Run 只有 user/assistant 两条消息。
- 已提交待办后强杀：Run 42 恢复为 `interrupted`；同请求重试复用任务 #5，重试前后“买苹果”任务 ID 均为 `[4, 5]`、任务总数均为 5，无重复写入。
- 未解决问题：本次真实联网查询成功取得候选网页，但模型没有给出可核验的 `[W编号]` 引用，最终按引用校验规则返回候选来源提示；联网答案采纳率仍受模型与搜索片段质量影响。启动恢复默认本机单实例；多实例共享同一数据库时需额外实例级心跳，避免一个实例接管另一个实例的运行。

### 失败轮次导致多轮上下文丢失修复（2026-12-09）

- 定位：页面消息查询包含失败轮次，但模型上下文只选 completed，或已有成功 create_task 回执且已结束的轮次。首轮超时且尚未写入时，原始需求被过滤，第二轮“继续”无法引用第一轮任务。
- 修复：最近 N 轮历史改为包含 completed、failed、max_steps、interrupted，保留用户原文和已保存回复；当前 running 轮次不重复加入，继续保留会话隔离与历史窗口限制。无最终回复的中断轮次补充状态，并从已提交回执恢复真实待办编号，避免误判任务尚未创建。
- 提示词明确历史用于解析省略和指代，失败不等于需求不存在，权限仍只取本轮请求。前端问答模式不继承上一轮写权限；继续创建需选对应创建模式。
- 新增 8 项回归：首轮超时后问答/直接创建、四种终态的历史窗口及会话隔离、中断但已提交待办的回执恢复、真实 OpenAI SDK 序列化与流式接口发送历史。先在旧逻辑上复现 5 项失败，再修复。
- 验证模式：SQLite 隔离数据库 + 确定性 Chat 替身；OpenAI SDK 使用 HTTP MockTransport 注入超时并检查实际请求 JSON，不调用外部模型。
- 验证命令：`UV_CACHE_DIR=/tmp/knowpilot-uv-cache NO_PROXY=localhost,127.0.0.1 uv run --offline python -m pytest -q --tb=short`。全套结果：62 passed，1 skipped，2 failed，5 errors。未通过的 7 项与跳过的 1 项均依赖 PostgreSQL；当前执行环境连接 `127.0.0.1:55432` 被拒绝，提示 Operation not permitted。不能据此声称 PostgreSQL 或真实模型已通过验收。
