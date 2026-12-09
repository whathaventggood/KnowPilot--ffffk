from datetime import UTC, date, datetime
from typing import Annotated, Any, ClassVar, Literal, Self
from uuid import UUID

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StrictBool,
    StringConstraints,
    field_validator,
    model_validator,
)

MAX_DOCUMENT_CHARS = 60_000
TaskStatus = Literal["pending", "in_progress", "completed"]
DocumentFormat = Literal["text", "markdown"]
RunStatus = Literal["running", "completed", "failed", "max_steps", "interrupted"]
RunIntent = Literal["answer", "direct_task", "knowledge_task"]
RecordId = Annotated[int, Field(ge=1, le=2_147_483_647)]


def _no_nul(value: str) -> str:
    # 数据库文本字段拒绝 NUL，其他非法 Unicode 也在进入存储前拦截。
    if "\x00" in value:
        raise ValueError("Text must not contain NUL characters")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError("Text must be valid UTF-8") from None
    return value


def _nonblank(value: str) -> str:
    # 拒绝全空白正文，同时保留原正文的空格和换行。
    if not value.strip():
        raise ValueError("Text must contain a non-whitespace character")
    return _no_nul(value)


Title = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=160),
    AfterValidator(_no_nul),
]
Description = Annotated[str, StringConstraints(max_length=2000), AfterValidator(_no_nul)]
DocumentText = Annotated[
    str, StringConstraints(min_length=1, max_length=MAX_DOCUMENT_CHARS), AfterValidator(_nonblank)
]
SearchQuery = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=1000),
    AfterValidator(_no_nul),
]
WebQuery = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=2, max_length=300),
    AfterValidator(_no_nul),
]
UserMessage = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=4000),
    AfterValidator(_no_nul),
]


class Input(BaseModel):
    # 输入 Schema 在进入业务代码前校验字段，多传的字段会被拒绝。
    model_config = ConfigDict(extra="forbid")


class PartialUpdate(Input):
    nullable_fields: ClassVar[frozenset[str]] = frozenset()

    @model_validator(mode="after")
    def validate_changes(self) -> Self:
        # 区分省略字段和显式传 null。允许仅修改指定字段，拒绝空请求和 null。
        if not self.model_fields_set:
            raise ValueError("Supply at least one field to update")
        for field in sorted(self.model_fields_set):
            if getattr(self, field) is None and field not in self.nullable_fields:
                raise ValueError(f"{field} cannot be null")
        return self


class ReadModel(BaseModel):
    # 允许 model_validate 直接读取 ORM 对象属性，生成脱离 Session 的响应数据。
    model_config = ConfigDict(from_attributes=True)


class Page[T](BaseModel):
    # 各类列表共用的分页结构。T 表示当前列表中的资源类型。
    items: list[T]
    limit: int
    offset: int


def _calendar_date(value: Any) -> date:
    if type(value) is date:
        return value
    if isinstance(value, str) and len(value) == 10:
        parsed = date.fromisoformat(value)
        if parsed.isoformat() == value:
            return parsed
    raise ValueError("Use a calendar date in YYYY-MM-DD format")


DueDate = Annotated[date, BeforeValidator(_calendar_date)]


class TaskCreate(Input):
    title: Title
    description: Description = ""
    status: TaskStatus = "pending"
    due_on: DueDate | None = None


class TaskUpdate(PartialUpdate):
    nullable_fields = frozenset({"due_on"})

    title: Title | None = None
    description: Description | None = None
    status: TaskStatus | None = None
    due_on: DueDate | None = None


class TaskRead(ReadModel):
    id: int
    title: str
    description: str
    status: TaskStatus
    created_at: datetime
    updated_at: datetime
    due_on: date | None = None


class DocumentCreate(Input):
    title: Title
    content: DocumentText
    format: DocumentFormat = "text"


class DocumentUpdate(PartialUpdate):
    title: Title | None = None
    content: DocumentText | None = None
    format: DocumentFormat | None = None


class DocumentSummary(ReadModel):
    # 列表接口使用轻量字段，详情接口所用的 DocumentRead 另外包含正文。
    id: int
    title: str
    format: DocumentFormat
    source_name: str | None
    revision: int
    needs_reindex: bool = False
    created_at: datetime
    updated_at: datetime


class DocumentRead(DocumentSummary):
    content: str


class Citation(BaseModel):
    # 引用定位到文档 ID、版本和片段号。KnowledgeHit 额外携带检索片段与相似度。
    citation: str
    document_id: int
    title: str
    source_name: str | None
    chunk_index: int
    revision: int


class KnowledgeHit(Citation):
    excerpt: str
    similarity: float | None


class WebCitation(BaseModel):
    citation: str
    title: str
    url: str
    domain: str
    excerpt: str
    retrieved_at: datetime
    published_at: str | None = None


class ConversationCreate(Input):
    title: Title = "新会话"


class ConversationRead(ReadModel):
    id: int
    title: str
    created_at: datetime


class MessageRead(ReadModel):
    id: int
    run_id: int
    role: Literal["user", "assistant"]
    content: str
    created_at: datetime


class RunCreate(Input):
    # 写权限默认关闭。StrictBool 只接受真正的布尔值，字符串 true 也会被拒绝。
    message: UserMessage
    allow_write: StrictBool = False
    intent: RunIntent | None = None
    request_id: UUID | None = None
    web_query: WebQuery | None = Field(
        default=None, description="旧客户端公开检索词，仅用于本地未命中后的补查"
    )

    @model_validator(mode="after")
    def check_web_intent(self) -> Self:
        if self.web_query is not None and self.intent not in {"answer", "knowledge_task"}:
            raise ValueError("Web search requires answer or knowledge_task mode")
        return self


class CreatedTask(BaseModel):
    id: int
    title: str
    due_on: date | None = None


class TaskFailure(BaseModel):
    stage: Literal["intent", "retrieval", "evidence", "model", "tool", "database", "agent"]
    code: str
    reason: str
    retryable: bool = False
    fields: list[str] = Field(default_factory=list)
    task_title: str | None = None


class TaskOutcome(BaseModel):
    status: Literal["created", "not_created", "partial"]
    tasks: list[CreatedTask] = Field(default_factory=list)
    failures: list[TaskFailure] = Field(default_factory=list)
    notices: list[str] = Field(default_factory=list)
    available_actions: list[
        Literal["retry", "add_documents", "direct_task", "edit_request", "web_search"]
    ] = Field(default_factory=list)


class RunProgress(BaseModel):
    sequence: int
    kind: Literal["model", "tool"]
    tool_name: str | None
    status: Literal["succeeded", "failed", "rejected"]


class RunRead(ReadModel):
    # 对外展示运行状态、用户可见答案及根据执行回执确认的引用与任务。
    id: int
    conversation_id: int
    status: RunStatus
    allow_write: bool
    error: dict[str, str] | None
    token_usage: dict[str, int] | None
    created_at: datetime
    ended_at: datetime | None
    answer: str | None = None
    citations: list[Citation] = Field(default_factory=list)
    knowledge_candidates: list[Citation] = Field(default_factory=list)
    web_citations: list[WebCitation] = Field(default_factory=list)
    web_candidates: list[WebCitation] = Field(default_factory=list)
    created_task_ids: list[int] = Field(default_factory=list)
    intent: RunIntent | None = None
    request_id: UUID | None = None
    task_outcome: TaskOutcome | None = None
    latest_step: RunProgress | None = None

    @field_validator("created_at", "ended_at")
    @classmethod
    def utc_timestamp(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


class StepRead(ReadModel):
    id: int
    run_id: int
    sequence: int
    kind: Literal["model", "tool"]
    status: Literal["succeeded", "failed", "rejected"]
    tool_call_id: str | None
    tool_name: str | None
    arguments: dict[str, Any] | None
    result: dict[str, Any] | None
    error: dict[str, Any] | None
    token_usage: dict[str, int] | None
    duration_ms: int
    created_at: datetime
