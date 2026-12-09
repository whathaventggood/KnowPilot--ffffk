# 架构与数据库

```mermaid
flowchart TD
    API["FastAPI"] --> Agent["LangGraph"]
    API --> Service["业务 Service"]
    API --> SSE["RunEventBroker / SSE"]
    Agent --> Chat["聊天模型（流式）"]
    Agent --> Service
    Agent --> Events["Run 事件通道"]
    Events --> SSE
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
| agent_runs | 一次运行的状态、写权限、用量、提交标识、业务结果、租约与心跳 |
| messages | 用户与助手历史 |
| agent_steps | 模型和工具的参数、结果、耗时、错误 |

文档更新先读版本，再生成向量，最后锁行校验版本并更新文档及片段。创建任务和工具成功回执在一个事务内提交。

明确的直接建待办请求跳过模型与检索，走同一个创建工具。依资料创建时，服务端要求待办引用来自模型在先前步骤收到的真实检索结果。引用是否支持事项由模型判断，服务端确认引用存在和写入权限。

运行状态与业务结果分别记录。模型总结超时后，系统从已提交的工具回执恢复待办 ID。提交 UUID 在同一会话内唯一，复用 UUID 时还会核对请求内容。执行工具时在 Run 行锁下复用相同的成功业务写入。

模型调用使用真正的流式补全。供应商增量在 Agent 线程中聚合文本、工具调用分片和 Token 用量，并发布到按 Run ID 隔离的事件通道；SSE 只消费该通道，附带终态数据库兜底。工具调用轮的过程文本会发送撤回事件，最终回答只有在引用校验和业务结果落库后才持久化。

Run 持有带过期时间的租约，执行期间后台心跳续期。启动时新进程把遗留 `running` 收尾为 `interrupted`；同一 `request_id` 重试会恢复中断的 Run。写工具在 Run 行锁内校验租约持有者，最终提交也校验租约，防止旧执行者继续写入。恢复执行按旧回执复用待办，避免重复创建。

模型上下文由 `recent_messages` 按同一会话最近 `history_turns` 个终态轮次组装，默认 6 轮，设为 0 时关闭历史。`completed`、`failed`、`max_steps` 和 `interrupted` 都保留用户原始消息与已保存的助手回复；运行中或正在恢复的当前轮不加入历史。按轮次恢复正序，避免失败轮丢失或把当前用户消息重复加入。中断时若没有最终回复，则根据已提交的创建工具回执补充执行状态和真实待办编号，不能把无回复视为无写入。历史用于解析“继续”等省略表达，写权限始终取当前请求；问答模式不会继承上一轮的写权限。该补充仅用于模型上下文，不改写历史消息表。

本地检索正常未命中时，服务端可用本轮消息中的简短公开查询词自动补查。联网工具只由服务端触发，知识库文档和对话历史留在应用的检索及模型流程内。网页回执与本地回执独立记录，回答中区分内部文档引用、公开网页引用和未采用的候选来源。
