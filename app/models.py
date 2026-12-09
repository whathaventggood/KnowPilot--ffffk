from datetime import date, datetime
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    ForeignKey,
    Identity,
    Index,
    String,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.db import Base, Vector

JSON_VALUE = JSON(none_as_null=True).with_variant(JSONB(none_as_null=True), "postgresql")


class Document(Base):
    # 文档正文和元数据。revision 用于检查并发更新，embedding_profile 标识当前索引所用模型。
    __tablename__ = "documents"
    __table_args__ = (
        CheckConstraint("length(trim(title)) > 0", name="title_nonblank"),
        CheckConstraint("format IN ('text', 'markdown')", name="format"),
        CheckConstraint("revision >= 1", name="revision"),
    )

    id: Mapped[int] = mapped_column(Identity(), primary_key=True)
    title: Mapped[str] = mapped_column(String(160))
    content: Mapped[str] = mapped_column(Text)
    format: Mapped[str] = mapped_column(String(12))
    source_name: Mapped[str | None] = mapped_column(String(255))
    embedding_profile: Mapped[str] = mapped_column(String(64), index=True)
    revision: Mapped[int] = mapped_column(server_default=text("1"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


class DocumentChunk(Base):
    # 独立存储可检索片段。文档 ID 加片段序号唯一，文档删除时由外键级联清理。
    __tablename__ = "document_chunks"
    __table_args__ = (
        UniqueConstraint("document_id", "chunk_index"),
        CheckConstraint("chunk_index >= 0", name="chunk_index"),
    )

    id: Mapped[int] = mapped_column(Identity(), primary_key=True)
    document_id: Mapped[int] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"))
    chunk_index: Mapped[int]
    content: Mapped[str] = mapped_column(Text)
    embedding: Mapped[list[float]] = mapped_column(Vector())


class Task(Base):
    # 独立的业务待办表。数据库校验状态，状态与 ID 的联合索引支持按状态列出任务。
    __tablename__ = "tasks"
    __table_args__ = (
        CheckConstraint("length(trim(title)) > 0", name="title_nonblank"),
        CheckConstraint("status IN ('pending', 'in_progress', 'completed')", name="status"),
        Index("ix_tasks_status_id", "status", "id"),
    )

    id: Mapped[int] = mapped_column(Identity(), primary_key=True)
    title: Mapped[str] = mapped_column(String(160))
    description: Mapped[str] = mapped_column(Text, server_default=text("''"))
    status: Mapped[str] = mapped_column(String(16), server_default=text("'pending'"))
    due_on: Mapped[date | None] = mapped_column(Date)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


class Conversation(Base):
    # 会话是多个 Run 的容器。删除会话会沿外键清理所属运行记录。
    __tablename__ = "conversations"
    __table_args__ = (CheckConstraint("length(trim(title)) > 0", name="title_nonblank"),)

    id: Mapped[int] = mapped_column(Identity(), primary_key=True)
    title: Mapped[str] = mapped_column(String(160))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


RUNNING = text("status = 'running'")


class AgentRun(Base):
    # 一条用户请求对应一次 Run。部分唯一索引保证同一会话最多有一条 running 记录。
    __tablename__ = "agent_runs"
    __table_args__ = (
        UniqueConstraint("conversation_id", "request_id", name="uq_agent_runs_request"),
        CheckConstraint(
            "status IN ('running', 'completed', 'failed', 'max_steps', 'interrupted')",
            name="status",
        ),
        CheckConstraint("(status = 'running') = (ended_at IS NULL)", name="ended_at"),
        Index("ix_agent_runs_conversation_status_id", "conversation_id", "status", "id"),
        Index("ix_agent_runs_status_lease", "status", "lease_expires_at"),
        Index(
            "uq_agent_runs_running_conversation",
            "conversation_id",
            unique=True,
            postgresql_where=RUNNING,
            sqlite_where=RUNNING,
        ),
    )

    id: Mapped[int] = mapped_column(Identity(), primary_key=True)
    conversation_id: Mapped[int] = mapped_column(ForeignKey("conversations.id", ondelete="CASCADE"))
    status: Mapped[str] = mapped_column(String(16))
    allow_write: Mapped[bool] = mapped_column(Boolean)
    intent: Mapped[str | None] = mapped_column(String(16))
    request_id: Mapped[str | None] = mapped_column(String(36))
    request_fingerprint: Mapped[str | None] = mapped_column(String(64))
    task_outcome: Mapped[dict[str, Any] | None] = mapped_column(JSON_VALUE)
    error: Mapped[dict[str, str] | None] = mapped_column(JSON_VALUE)
    token_usage: Mapped[dict[str, int] | None] = mapped_column(JSON_VALUE)
    lease_owner: Mapped[str | None] = mapped_column(String(64))
    lease_expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    heartbeat_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class Message(Base):
    # 持久化一轮对话的用户消息和助手消息。每个 Run 的同一角色至多出现一次。
    __tablename__ = "messages"
    __table_args__ = (
        UniqueConstraint("run_id", "role"),
        CheckConstraint("role IN ('user', 'assistant')", name="role"),
    )

    id: Mapped[int] = mapped_column(Identity(), primary_key=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("agent_runs.id", ondelete="CASCADE"))
    role: Mapped[str] = mapped_column(String(12))
    content: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class AgentStep(Base):
    # 记录某次模型或工具调用。同一 Run 中序号唯一，工具调用身份也受唯一约束。
    __tablename__ = "agent_steps"
    __table_args__ = (
        UniqueConstraint("run_id", "sequence", name="uq_agent_steps_run_sequence"),
        UniqueConstraint("run_id", "call_key", name="uq_agent_steps_run_call"),
        CheckConstraint("kind IN ('model', 'tool')", name="kind"),
        CheckConstraint("status IN ('succeeded', 'failed', 'rejected')", name="status"),
        CheckConstraint("sequence >= 1", name="sequence"),
        CheckConstraint("duration_ms >= 0", name="duration"),
        CheckConstraint(
            "(kind = 'tool') = (call_key IS NOT NULL AND fingerprint IS NOT NULL)",
            name="tool_identity",
        ),
    )

    id: Mapped[int] = mapped_column(Identity(), primary_key=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("agent_runs.id", ondelete="CASCADE"))
    sequence: Mapped[int]
    kind: Mapped[str] = mapped_column(String(8))
    status: Mapped[str] = mapped_column(String(12))
    # Provider IDs are stored redacted. The original ID lives only in the model messages.
    tool_call_id: Mapped[str | None] = mapped_column(String(256))
    call_key: Mapped[str | None] = mapped_column(String(64))
    fingerprint: Mapped[str | None] = mapped_column(String(64))
    tool_name: Mapped[str | None] = mapped_column(String(96))
    arguments: Mapped[dict[str, Any] | None] = mapped_column(JSON_VALUE)
    result: Mapped[dict[str, Any] | None] = mapped_column(JSON_VALUE)
    error: Mapped[dict[str, Any] | None] = mapped_column(JSON_VALUE)
    token_usage: Mapped[dict[str, int] | None] = mapped_column(JSON_VALUE)
    duration_ms: Mapped[int]
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
