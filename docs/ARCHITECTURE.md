# 架构与数据库

```mermaid
flowchart TD
    API["FastAPI"] --> Agent["LangGraph"]
    API --> Service["业务 Service"]
    Agent --> Chat["聊天模型"]
    Agent --> Service
    Agent --> DB["PostgreSQL"]
    Service --> Embedding["向量模型"]
    Service --> DB
```

```mermaid
erDiagram
    DOCUMENTS ||--o{ DOCUMENT_CHUNKS : contains
    CONVERSATIONS ||--o{ AGENT_RUNS : starts
    AGENT_RUNS ||--o{ MESSAGES : owns
    AGENT_RUNS ||--o{ AGENT_STEPS : records
```

| 表 | 职责 |
|---|---|
| documents | 文档正文、来源与版本 |
| document_chunks | 按文档保存片段和向量 |
| tasks | 独立待办资源，包含可选截止日期。创建工具在轨迹中记录任务编号 |
| conversations | 对话容器 |
| agent_runs | 一次运行的状态、写权限、用量、提交标识和业务结果 |
| messages | 用户与助手历史 |
| agent_steps | 模型和工具的参数、结果、耗时、错误 |

文档更新先读版本，再生成向量，最后锁行校验版本并更新文档及片段。创建任务和工具成功回执在一个事务内提交。

明确的直接建待办请求跳过模型与检索，走同一个创建工具。依资料创建时，服务端要求待办引用来自模型在先前步骤收到的真实检索结果。引用是否支持事项由模型判断，服务端确认引用存在和写入权限。

运行状态与业务结果分别记录。模型总结超时后，系统从已提交的工具回执恢复待办 ID。提交 UUID 在同一会话内唯一，复用 UUID 时还会核对请求内容。执行工具时在 Run 行锁下复用相同的成功业务写入。

本地检索正常未命中时，服务端可用本轮消息中的简短公开查询词自动补查。联网工具只由服务端触发，知识库文档和对话历史留在应用的检索及模型流程内。网页回执与本地回执独立记录，回答中区分内部文档引用、公开网页引用和未采用的候选来源。
