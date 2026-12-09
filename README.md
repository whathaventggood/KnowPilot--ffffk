# KnowPilot

KnowPilot 是本地单用户知识库与待办助手。上传制度、流程和操作说明后，可以提问、查看引用，或者把资料里的要求转成待办。

## 本地启动

先启动 Docker Desktop，再在项目目录执行以下命令。

```bash
uv sync --python 3.12
docker compose up -d --wait db
uv run alembic upgrade head
uv run uvicorn app.main:create_app --factory --host 127.0.0.1 --port 8000
```

打开 [KnowPilot 工作台](http://127.0.0.1:8000/)。网页与 API 由同一个 FastAPI 进程提供。Docker Compose 负责 PostgreSQL 和 pgvector。

| 页面 | 怎么用 |
|---|---|
| 对话 | 选择「问答」「直接建待办」或「依据资料建待办」。对话区显示创建结果、截止日期、失败原因和补救入口。 |
| 知识库 | 上传 UTF-8 的 `.txt`、`.md` 或 `.markdown`，也可以粘贴正文。支持查看、编辑、删除和单独测试检索。 |
| 待办 | 查看和筛选待处理、进行中、已完成的记录。支持手动创建、编辑和删除。 |
| 模型设置 | 配置对话模型、向量模型，以及公开补查使用的百度千帆凭证。保存后新请求立即使用。 |

试跑一轮时，可以在「知识库」或新对话欢迎区点击「导入演示知识库」，逐篇导入 20 篇虚构公司资料，覆盖报销、差旅、采购、入职、权限和研发流程，包含现行制度、旧版、草案及例外条款。支持重复导入、中断后继续，并默认保留手动修改。页面提供「跨文档差旅问答」和「依据延期规则建待办」示例。右侧展开执行轨迹，可查看真实检索片段与创建回执。复杂问答需要接入真实对话模型，默认 Mock 仅按固定脚本验证流程。

终端可用 `uv run python -m scripts.seed_knowledge` 导入同一套资料；用 `uv run python -m scripts.evaluate_rag --top-k 10` 检查 12 个问题的候选证据覆盖情况。[完整 RAG 演示与预期答案](docs/RAG_DEMO.md)

直接建待办可输入「2027 年 1 月 1 日买苹果」。这类明确请求直接写入待办，无需模型或知识库。相对日期按 `KNOWPILOT_TIME_ZONE` 解析，默认 `Asia/Shanghai`。复杂或有歧义的请求交给对话模型提取或澄清；该模式可以读取同一会话此前的对话来补全用户已说明的事项，但写权限始终只取当前请求。

### 联网补查

查资料时先检索内部知识库。未命中或召回的片段无法提供依据时，符合公开补查条件的问题会自动查询公开网页。内部事项、含认证信息的内容、知识库检索失败时，仅返回本地检索情况。选「依据资料建待办」时，如果本轮已经给出了明确的待办事项及所需信息，可以直接创建。

发送消息后，工作台立即建立助手消息占位，并通过 SSE 接收真实的文本增量、工具开始、工具结束、运行完成、错误和心跳事件。文本由模型流式分片直接追加，不使用前端定时器模拟。工具调用轮的过程文本会先撤回，只有最终回答会持久化和展示。

在「模型设置 → 公开搜索凭证」填写百度千帆 API Key，点击「测试搜索服务」，通过后保存。百度搜索只收到本轮提取的简短搜索词。答案会区分内部知识库与公开网页，网页引用包含标题、链接、来源域名、证据片段和检索日期。基于公开资料创建的待办可从本轮答案和轨迹查看引用。[百度搜索接口文档](https://cloud.baidu.com/doc/qianfan-api/s/Jmwbl4qxs)

API 客户端可以在创建 Run 时提供 UUID `request_id`。同一会话重发同一请求会得到已有运行；若上一轮已被异常中断，则会恢复同一个 Run。连接中断后可通过 `GET /conversations/{conversation_id}/runs/by-request/{request_id}` 查询结果，或订阅其 `/events` SSE。用户明确发起另一项同名待办时使用新的 UUID。

### 流式输出与异常恢复

- `GET /conversations/{conversation_id}/runs/by-request/{request_id}/events` 按 Run 隔离推送 `text_delta`、`text_reset`、`tool_started`、`tool_finished`、`progress`、`error`、`done` 和 `heartbeat`。
- 运行中通过租约与后台心跳续期。进程异常退出后，新进程启动会把遗留 `running` 收尾为 `interrupted`，会话不再永久阻塞。
- 同一 `request_id` 重试中断的 Run 会恢复执行；已提交的工具回执和待办按恢复规则复用，不重复写入。
- 刷新页面后，中断的 Run 会在对应消息下显示原因；若它仍是最近一次运行，可直接「安全重试并恢复本 Run」。
- 租约失效的旧执行者在写工具和最终提交前会被拒绝，不能覆盖新执行者。

## 接入硅基流动

1. 在「模型设置」点击「填入硅基流动配置」。国内站 Base URL 为 `https://api.siliconflow.cn/v1`。
2. 粘贴 API Key，填写支持 **Function Calling** 的对话模型完整 ID。对话模型要能调用工具才能检索知识库或创建待办。
3. 向量模型可用预填的 `BAAI/bge-large-zh-v1.5`。同一 Base URL 下可复用对话密钥，也可独立填写。
4. 点「测试连接」，分别确认工具调用和向量输出，再点「保存配置」。旧文档出现「索引待更新」时，点击「重建索引」后就能用当前向量模型检索。

[硅基流动快速上手](https://docs.siliconflow.cn/docs/userguide/quickstart) · [Function Calling](https://docs.siliconflow.cn/docs/userguide/guides/function-calling)

网页只显示密钥是否已设置。通过页面保存的配置会覆盖 `.env` 中的模型配置，写入本地 `.knowpilot-models.json`，文件权限为 `0600`。使用真实模型时，对话与相关检索片段会发给已配置的对话服务，文档片段和检索词会发给向量服务。项目面向单用户本机运行，默认绑定 `127.0.0.1`。

终端演示可用 `uv run python -m scripts.demo`。[Swagger API 文档](http://127.0.0.1:8000/docs)

## 对照源码

- 任务路由与 CRUD 在 `app/routes.py` 和 `app/services/tasks.py`。
- Agent 主循环与工具表在 `app/agent/graph.py` 和 `app/agent/tools.py`。
- 文档分片与混合检索在 `app/services/knowledge.py`。pgvector 余弦检索与正文关键词检索分别排序，再用 RRF 合并去重。关键词可以召回低于向量阈值的片段。
- 会话和运行轨迹在 `app/services/conversations.py` 和 `app/agent/store.py`。

PostgreSQL 集成测试使用 Compose 初始化的 `knowpilot_test` 数据库。首次运行或新增迁移时，先升级测试库。

```bash
KNOWPILOT_DATABASE_URL=postgresql+psycopg://knowpilot:knowpilot@127.0.0.1:55432/knowpilot_test uv run alembic upgrade head
uv run python -m pytest -q
```

可单独运行 `uv run python -m pytest -q tests/test_streaming.py tests/test_multiturn.py tests/test_recovery.py` 验证流式、多轮与恢复用例。用 `uv run python -m scripts.evaluate_tasks --repeat 5` 输出可复现的 Mock 评测结果。[验证记录](PROGRESS.md)

[架构与 ER 图](docs/ARCHITECTURE.md) · [源码学习路线](docs/INTERVIEW_MAP.md)
# KnowPilot--ffffk
